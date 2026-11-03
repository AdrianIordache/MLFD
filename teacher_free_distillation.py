from common      import *
from models      import *
from dataset     import *
from labels      import *
from config_file import *
from procedures  import train, validate

import torch.nn.functional as F
from timm.data.mixup import Mixup
from timm.loss import LabelSmoothingCrossEntropy, SoftTargetCrossEntropy

def train_tffd(student, loader, optimizer, scheduler, criterion, free_distillation_loss, epoch, scaler, config):
    features = {}
    student.model.blocks[4].register_forward_hook(get_activation('f1', features))
    student.model.blocks[5].register_forward_hook(get_activation('f2', features))
    student.model.blocks[6].register_forward_hook(get_activation('f3', features))

    student.train()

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
                logits = student(images)
        else:
            logits = student(images)

        top1_acc, top5_acc = accuracy(logits, labels, topk = (1, 5))

        f1 = features["f1"]
        f2 = features["f2"]
        f3 = features["f3"]

        if scaler is not None:
            with torch.cuda.amp.autocast():
                loss = (criterion(logits, labels) + free_distillation_loss(f1, f2, f3)) / config["accumulation"]
            scaler.scale(loss).backward()
        else:
            loss = (criterion(logits, labels) + free_distillation_loss(f1, f2, f3)) / config["accumulation"]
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
        outputs_.extend(logits.detach().cpu().numpy())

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

class TfFD(nn.Module):
  '''
  Teacher-free Feature Distillation
  https://github.com/lliai/Teacher-free-Distillation
  '''
  def __init__(self, lambda_intra, lambda_inter):
    super(TfFD, self).__init__()
    self.lambda_intra = lambda_intra
    self.lambda_inter = lambda_inter
    
  def forward(self, f1, f2, f3):
    loss = (self.intra_fd(f1)+self.intra_fd(f2)+self.intra_fd(f3))*self.lambda_intra
    loss += (self.inter_fd(f1,f2)+self.inter_fd(f2,f3)+self.inter_fd(f1,f3))*self.lambda_intra
    return loss

  def intra_fd(self, f_s):
    sorted_s, indices_s = torch.sort(F.normalize(f_s, p=2, dim=(2,3)).mean([0, 2, 3]), dim=0, descending=True)
    f_s = torch.index_select(f_s, 1, indices_s)
    intra_fd_loss = F.mse_loss(f_s[:, 0:f_s.shape[1]//2, :, :], f_s[:, f_s.shape[1]//2: f_s.shape[1], :, :])
    return intra_fd_loss
    
  def inter_fd(self, f_s, f_t):
    s_C, t_C, s_H, t_H = f_s.shape[1], f_t.shape[1], f_s.shape[2], f_t.shape[2]
    if s_H > t_H:
      f_s = F.adaptive_avg_pool2d(f_s, (t_H, t_H))
    elif s_H < t_H:
      f_t = F.adaptive_avg_pool2d(f_t, (s_H, s_H))
    else:
      pass
    inter_fd_loss = F.mse_loss(f_s[:, 0:min(s_C,t_C), :, :], f_t[:, 0:min(s_C,t_C), :, :].detach())
    return inter_fd_loss 

def run():
    CFG = config
    print(f"CFG: {CFG}")
    seed_everything(SEED)

    trainloader, testloader = get_dataloaders_advanced(CFG)
    mixup_fn = None if CFG["use_mixup"] == False else Mixup(**CFG['mixup_param']) 

    student = ExpertModel(CFG["expert"], CFG["n_embedding"], CFG["activation"])
    student.to(DEVICE)
    student.eval()

    free_distillation_loss = TfFD(
        lambda_intra = CFG["lambda_intra"], 
        lambda_inter = CFG["lambda_inter"]
    )

    optimizer   = get_optimizer(student.parameters(), CFG)
    scheduler   = get_scheduler(optimizer, CFG)
    t_criterion = nn.CrossEntropyLoss(label_smoothing = CFG["label_smoothing"])
    v_criterion = nn.CrossEntropyLoss(label_smoothing = CFG["label_smoothing"])
    scaler      = torch.cuda.amp.GradScaler()
    
    if USE_WANDB: 
        wandb.init(project = f"{CFG['dataset']}-Training", name = RUN_NAME, config = CFG)

    best_model, best_accuracy, best_epoch = None, 0, None
    for epoch in range(CFG["epochs"]):
        tic = time.time()
        train_top1_acc = train_tffd(student, trainloader, optimizer, scheduler, t_criterion, free_distillation_loss, epoch, scaler, CFG)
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
        PATH_TO_SAVED_MODEL = f"./weights/students/stage-7/{CFG['dataset']}/"
        os.makedirs(PATH_TO_SAVED_MODEL, exist_ok = True)
        torch.save(best_model.state_dict(), f"{PATH_TO_SAVED_MODEL}/{RUN_NAME}_epoch_{best_epoch}_acc@1_{best_accuracy}.pt")
        wandb.finish()

if __name__ == "__main__":
    run()