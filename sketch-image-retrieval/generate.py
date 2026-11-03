import os
import sys
from tqdm import tqdm
from sklearn.preprocessing import LabelEncoder

sys.path.append("./../")
from common import *
from models import *

CFG = dict(
    VOC = dict(
        model_name  = "resnet18",
        num_classes = 16,
        pretrained  = False,
    ),

    COCO = dict(
        model_name  = "tf_efficientnet_b0",
        num_classes = 16,
        pretrained  = False,
    ),

    AfricanWildlife = dict(
        model_name  = "seresnext26t_32x4d",
        num_classes = 16,
        pretrained  = False,
    ),

    loader = dict(
        batch_size     = 1,
        shuffle        = False, 
        num_workers    = 4,
        pin_memory     = True,
        sampler        = sampler, 
        worker_init_fn = seed_worker, 
        drop_last      = False
    ),


    n_embedding = 2048, # 2048, 768 
    activation  = nn.Identity(),
    image_size = 224, # 224, 256
    print_freq = 10
)

class QuickDrawDataset(Dataset):
    def __init__(self, data, transform = None):
        super().__init__()
        self.data      = data
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        image_path = self.data["path"].values[idx]
        is_test    = self.data["is_test"].values[idx]
        label      = self.data["label"].values[idx]
        classs     = self.data["class"].values[idx]

        image  = cv2.imread(image_path)
        classs = torch.tensor(classs)

        if self.transform:
            image = self.transform(image)

        return image_path, image, classs, label, is_test

def get_activation(name, out_dict):
    def hook(model, input, output):
        out_dict[name] = output.detach()
    return hook

if __name__ == "__main__":
    DATASET = "AfricanWildlife" # "CIFAR100"
    transforms = T.Compose([
        T.ToPILImage(),
        T.Resize((CFG["image_size"], CFG["image_size"])),
        T.ToTensor(),
        T.Normalize(CIFAR_MEANS, CIFAR_STDS)
    ])

    PATH_TO_EXPERT = "../object_detections/weights/experts/stage-1/AfricanWildlife/exp-1-baseline-grid2_epoch_289_iacc_0.951.pt"
    # "../object_detections/weights/experts/stage-1/AfricanWildlife/exp-1-baseline-grid2_epoch_289_iacc_0.951.pt"
    # "../object_detections/weights/experts/stage-1/COCO/exp-1-baseline-grid2_epoch_24_iacc_0.974.pt"
    # "../object_detections/weights/experts/stage-1/VOC/exp-1-baseline-grid2_epoch_245_acc@1_0.944.pt"
    # "../weights/experts/stage-1/TinyImageNet/exp-9-identity-2048.pt"
    # "../weights/experts/stage-1/CIFAR100/exp-6-identity-2048.pt"
    # "../weights/experts/stage-1/ImageNetSketch/exp-6-identity-2048.pt"
    PATH_TO_STUDENT = "../object_detections/weights/students/stage-1/AfricanWildlife/exp-3-student-grid2_epoch_270_iacc_0.982.pt"
    # "../object_detections/weights/students/stage-1/AfricanWildlife/exp-3-student-grid2_epoch_270_iacc_0.982.pt"
    # "../object_detections/weights/students/stage-1/COCO/exp-3-student-grid2_epoch_18_iacc_0.972.pt"
    # "../object_detections/weights/students/stage-1/VOC/exp-5-student-grid2_epoch_273_iacc_0.89.pt"
    # "../weights/students/stage-2/TinyImageNet/exp-18-multi-dist-base_epoch_199_acc@1_0.517.pt"
    # "../weights/students/stage-2/CIFAR100/exp-21-multi-dist-base_epoch_164_acc@1_0.623.pt"
    # "../weights/students/stage-2/ImageNetSketch/exp-15-multi-dist-base_epoch_196_acc@1_0.613.pt"

    images = pd.read_csv("../datasets/SketchyDatabase/images.csv")
    sketch = pd.read_csv("../datasets/SketchyDatabase/sketches.csv")

    images_dataset = QuickDrawDataset(images, transforms)
    sketch_dataset = QuickDrawDataset(sketch, transforms)

    images_loader = DataLoader(images_dataset, **CFG['loader'])
    sketch_loader = DataLoader(sketch_dataset, **CFG['loader'])

    student = ExpertModel(CFG[f"{DATASET}"], CFG["n_embedding"], CFG["activation"]).to(DEVICE)
    student.load_state_dict(torch.load(PATH_TO_STUDENT))
    student.eval()

    expert = ExpertModel(CFG[f"{DATASET}"], CFG["n_embedding"], CFG["activation"]).to(DEVICE)
    expert.load_state_dict(torch.load(PATH_TO_EXPERT))
    expert.eval()

    # expert.intermediate.register_forward_hook(get_activation('embedding',  expert_outputs))
    # student.intermediate.register_forward_hook(get_activation('embedding',  student_outputs))

    dtype = np.dtype([
        ('path', 'U256'),             # Unicode string up to 256 chars
        ('label','U256'),             # Unicode string up to 256 chars
        ('class', 'i4'),              # 32-bit integer
        ('is_test', 'i4'),            # 32-bit integer
        ('embedding', 'f4', (2048,))  # 2048-dim float32 array
    ])

    for model_type, model in [("expert", expert), ("student", student)]:
        outputs = {}

        model.model.register_forward_hook(get_activation(f'{model_type}_embedding', outputs))
        for (mode, loader) in [("images", images_loader), ("sketch", sketch_loader)]:
            data = np.empty(len(loader), dtype = dtype)

            for batch_idx, (path, image, classs, label, is_test) in enumerate(tqdm(loader)):
                image  = image.to(DEVICE)
                classs = classs.item()

                data[batch_idx]['label']    = label[0]
                data[batch_idx]['class']    = classs
                data[batch_idx]['path']     = path[0]
                data[batch_idx]['is_test']  = is_test
                
                with torch.no_grad():
                    _ = model(image)
                
                embedding = outputs[f'{model_type}_embedding'].cpu().detach().squeeze(0).numpy()
                data[batch_idx]['embedding'] = embedding


            PATH_TO_EMBEDDINGS = f"./embeddings/SketchyDatabase/{DATASET}/" 
            os.makedirs(PATH_TO_EMBEDDINGS, exist_ok = True)

            np.save(f"{PATH_TO_EMBEDDINGS}/{mode}_{model_type}_embeddings.npy", data)
