from common      import *
from models      import *
from dataset     import *
from labels      import *
from config_file import *
from procedures  import train, validate

from timm.data.mixup import Mixup
from timm.loss import LabelSmoothingCrossEntropy, SoftTargetCrossEntropy

class NormModel(nn.Module):
    def __init__(self, config, n_embedding, activation, norm_scale = 8):
        super().__init__()
        self.model = timm.create_model(**config)
        # Extract all layers except global pooling and the last classifier
        self.features = nn.Sequential(*list(self.model.children())[:-2])  # Remove global pooling and classifier

        if "efficientnet" in config["model_name"]:
            self.in_features = self.model.classifier.in_features
            self.model.classifier = nn.Identity()
        elif "resnet" in config["model_name"] or "resnext" in config["model_name"]:       
            self.in_features = self.model.fc.in_features
            self.model.fc = nn.Identity()
        else:
            self.in_features = self.model.head.fc.in_features
            self.model.head.fc = nn.Identity()

        self.activation  = activation
        self.n_embedding = n_embedding

        self.upsize_conv   = nn.Conv2d(self.in_features, self.in_features * norm_scale, kernel_size = (1, 1), stride = 1)
        self.downsize_conv = nn.Conv2d(self.in_features * norm_scale, self.in_features, kernel_size = (1, 1), stride = 1)

        self.global_pool = self.model.global_pool
        self.latent_proj = nn.Linear(self.in_features, self.n_embedding)
        self.output_proj = nn.Linear(self.n_embedding, config["num_classes"])
        
    def forward(self, x, norm_distil = False):
        x = self.features(x)

        y = self.upsize_conv(x)
        x = self.downsize_conv(y)

        x = self.global_pool(x)

        if self.n_embedding == self.in_features:
            x = self.output_proj(x)
        else:
            x = self.activation(self.latent_proj(x))
            x = self.output_proj(x)

        if norm_distil:
            return x, y
        else:
            return x

def train_norm(student, teacher, loader, optimizer, scheduler, criterion, epoch, scaler, config):
    teacher_outputs = {}
    teacher.model.layer4.register_forward_hook(get_activation('teacher_outputs', teacher_outputs))
    
    student.train()
    teacher.eval()

    losses    = AverageMeter()
    top1_accs = AverageMeter()
    top5_accs = AverageMeter()

    labels_, outputs_ = [], []
    start = end = time.time()
    for batch, (images, labels) in enumerate(loader):
        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        if scaler is not None:
            with torch.cuda.amp.autocast():
                student_logits, student_maps = student(images, norm_distil = True)
        else:
            student_logits, student_maps = student(images, norm_distil = True)

        top1_acc, top5_acc = accuracy(student_logits, labels, topk = (1, 5))

        with torch.no_grad():
            with torch.cuda.amp.autocast():
                teacher_logits = teacher(images)

            teacher_maps = teacher_outputs["teacher_outputs"]
    
        if scaler is not None:
            with torch.cuda.amp.autocast():
                loss = criterion(student_logits, labels, student_maps, teacher_maps) / config["accumulation"]
            scaler.scale(loss).backward()
        else:
            loss = criterion(student_logits, labels, student_maps, teacher_maps) / config["accumulation"]
            loss.backward()

        if ((batch + 1) % config["accumulation"] == 0) or (batch + 1 == len(loader)):
            if scaler is not None:
                scaler.step(optimizer)
                optimizer.zero_grad()
                scaler.update()
            else:
                optimizer.step()
                optimizer.zero_grad()

            if scheduler is not None: scheduler.step()

        losses.update(RD(loss.item()), images.shape[0])
        top1_accs.update(RD(top1_acc.item()), images.shape[0])
        top5_accs.update(RD(top5_acc.item()), images.shape[0])
        
        labels_.extend(labels.detach().cpu().numpy())
        outputs_.extend(student_logits.detach().cpu().numpy())

        end = time.time()
        if USE_WANDB: 
            wandb.log({"train_avg_acc@1": top1_accs.average, "train_avg_acc@5" : top5_accs.average, \
                        "train_avg_loss": losses.average, "lr": optimizer.param_groups[0]['lr']})

        if (batch + 1) % PRINT_FREQ == 0 or (batch + 1) == len(loader):
            message = f"[T] E/B: [{epoch + 1}][{batch + 1}/{len(loader)}], " + \
                      f"{time_since(start, float(batch + 1) / len(loader))}, " + \
                      f"Acc@1: {top1_accs.value:.3f}({top1_accs.average:.3f}), " + \
                      f"Acc@5: {top5_accs.value:.3f}({top5_accs.average:.3f}), " + \
                      f"Loss: {losses.value:.3f}({losses.average:.3f}), LR: {optimizer.param_groups[0]['lr']:.6f}"
            
            print(message)
        
    epoch_outputs = torch.as_tensor(np.array(outputs_), dtype = torch.float32)
    epoch_labels  = torch.as_tensor(np.array(labels_))

    epoch_top1_acc, epoch_top5_acc = accuracy(epoch_outputs, epoch_labels, topk = (1, 5))
    
    
    if USE_WANDB: wandb.log({"train_epoch_acc@1": epoch_top1_acc, "train_epoch_acc@5" : epoch_top5_acc})
    free_gpu_memory(DEVICE)
    return epoch_top1_acc.item()


def get_activation(name, out_dict):
    def hook(model, input, output):
        out_dict[name] = output.detach()
    return hook

class KnowledgeDistillationLoss(nn.Module):
    def __init__(self, feature_map_loss, alpha = 10):
        super(KnowledgeDistillationLoss, self).__init__()
        self.feature_map_loss = feature_map_loss
        self.alpha            = alpha

    def forward(self, logits, labels, student_maps, teacher_maps):
        _, C_t, _, _ = teacher_maps.shape
        _, C_s, _, _ = student_maps.shape

        norm_scale = C_s // C_t
        norm_loss = torch.zeros([1], device = DEVICE, requires_grad = True)
        for window_size in range(norm_scale):
            lower, upper = window_size * C_t, (window_size + 1) * C_t
            student_features = student_maps[:, lower : upper, :, :]
            norm_loss = norm_loss + self.feature_map_loss(teacher_maps, student_features)

        cross_entropy = nn.CrossEntropyLoss()
        ce_loss = cross_entropy(logits, labels)

        return ce_loss + self.alpha * norm_loss

def run():
    CFG = config
    print(f"CFG: {CFG}")
    seed_everything(SEED)

    trainloader, testloader = get_dataloaders_advanced(CFG)
    mixup_fn = None if CFG["use_mixup"] == False else Mixup(**CFG['mixup_param'])
    
    NORM_SCALE = CFG["norm_scale"]    
    student = NormModel(CFG["expert"], CFG["n_embedding"], CFG["activation"], norm_scale = NORM_SCALE)
    student.to(DEVICE)

    teacher = IntermediateModel(CFG["expert_t"], CFG["n_embedding"], CFG["activation"])
    teacher.load_state_dict(torch.load(f"./weights/experts/stage-1/{CFG['dataset']}/exp-6-identity-2048.pt"))
    teacher.to(DEVICE)
    teacher.eval()

    criterion_kd = KnowledgeDistillationLoss(
        feature_map_loss = CFG["feature_map_loss"],
        alpha            = CFG["norm_alpha"]
    )

    optimizer   = get_optimizer(student.parameters(), CFG)
    scheduler   = get_scheduler(optimizer, CFG)
    v_criterion = nn.CrossEntropyLoss(label_smoothing = CFG["label_smoothing"])
    scaler      = torch.cuda.amp.GradScaler()
    
    if USE_WANDB: 
        wandb.init(project = f"{CFG['dataset']}-Training", name = RUN_NAME, config = CFG)

    best_model, best_accuracy, best_epoch = None, 0, None
    for epoch in range(CFG["epochs"]):
        tic = time.time()
        train_top1_acc = train_norm(student, teacher, trainloader, optimizer, scheduler, criterion_kd, epoch, scaler, CFG)
        valid_top1_acc = validate(student, testloader, v_criterion, CFG)

        if valid_top1_acc > best_accuracy:
            best_model    = copy.deepcopy(student)
            best_accuracy = np.round(valid_top1_acc, 3)
            best_epoch    = epoch

        if train_top1_acc - valid_top1_acc > 10.0:
            print("Early stopping condition...")
            break

        toc = time.time()
        print(f"Epoch time: {(toc - tic)}'s")

    if USE_WANDB: 
        PATH_TO_SAVED_MODEL = f"./weights/students/stage-6/{CFG['dataset']}/"
        os.makedirs(PATH_TO_SAVED_MODEL, exist_ok = True)
        torch.save(best_model.state_dict(), f"{PATH_TO_SAVED_MODEL}/{RUN_NAME}_epoch_{best_epoch}_acc@1_{best_accuracy}.pt")
        wandb.finish()

if __name__ == "__main__":
    run()