import os
import sys
import ast
import torch
from tqdm import tqdm
import torch.nn.functional as F

sys.path.append("./../")
from common import *
from models import *

from evaluate import evaluation_metrics

class CrossDomainPairDataset(Dataset):
    def __init__(self, images, sketches):
        self.images   = images
        self.sketches = sketches

        self.image_class_to_indices  = self._build_class_index(self.images["class"])
        self.sketch_class_to_indices = self._build_class_index(self.sketches["class"])

        self.classes = list(set(self.images["class"].tolist()) & set(self.sketches["class"].tolist()))

    def _build_class_index(self, labels):
        from collections import defaultdict
        class_to_indices = defaultdict(list)
        for idx, label in enumerate(labels):
            class_to_indices[label.item()].append(idx)
        return class_to_indices

    def __len__(self):
        return 1000000  # or define a number of steps per epoch

    def __getitem__(self, idx):
        if random.random() < 0.5:
            # Positive pair (same class)
            cls        = random.choice(self.classes)
            image_idx  = random.choice(self.image_class_to_indices[cls])
            sketch_idx = random.choice(self.sketch_class_to_indices[cls])
            loss_label = torch.tensor(1.0, dtype = torch.float32)
        else:
            # Negative pair (different class)
            cls1, cls2 = random.sample(self.classes, 2)
            image_idx  = random.choice(self.image_class_to_indices[cls1])
            sketch_idx = random.choice(self.sketch_class_to_indices[cls2])
            loss_label = torch.tensor(0.0, dtype = torch.float32)


        image_embedding  = self.images["embedding"][image_idx]
        image_label      = self.images["class"][image_idx]

        sketch_embedding = self.sketches["embedding"][sketch_idx]
        sketch_label     = self.sketches["class"][sketch_idx]

        return image_embedding, sketch_embedding, loss_label

class EmbeddingProjector(nn.Module):
    def __init__(self, input_dim, output_dim = 256):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.ReLU(),
            nn.Linear(512, output_dim)
        )

    def forward(self, x):
        return self.model(x)

class ContrastiveLoss(nn.Module):
    def __init__(self, margin=1.0):
        super(ContrastiveLoss, self).__init__()
        self.margin = margin

    def forward(self, embed_1, embed_2, label):
        euclidean_distance = F.pairwise_distance(embed_1, embed_2)

        # Contrastive loss formula
        loss = torch.mean(
            label * torch.pow(euclidean_distance, 2) +
            (1 - label) * torch.pow(torch.clamp(self.margin - euclidean_distance, min=0.0), 2)
        )

        return loss

def train(model, loader, test_data, criterion, optimizer, epochs=100, key = "expert"):
    model.train()
    experimet = {}
    for epoch in range(epochs):
        total_loss = 0
        for batch_ix, (img_embs, skt_embs, loss_label) in enumerate(loader):
            img_embs, skt_embs, loss_label = img_embs.to(DEVICE), skt_embs.to(DEVICE), loss_label.to(DEVICE)

            img_proj = model(img_embs)
            skt_proj = model(skt_embs)

            loss = criterion(img_proj, skt_proj, loss_label)
            loss.backward()
            
            optimizer.step()
            optimizer.zero_grad()            
            total_loss += loss.item()

        print(f"[E: {epoch}/{epochs}] Loss: {total_loss / len(loader):.4f}")
        
        if epoch < 10 or epoch % 5 == 0 or epoch == epochs - 1: 
            metrics = eval(model, test_data, epoch)
            experimet[f"[{key}][E:{epoch}]"] = metrics

    return experimet

def eval(model, test_data, epoch):
    model.eval()

    (images, sketch) = test_data
    img_embeds = torch.tensor(images["embedding"], dtype=torch.float).to(DEVICE)
    img_labels = torch.tensor(images["class"],     dtype=torch.float).to(DEVICE)

    skt_embeds = torch.tensor(sketch["embedding"], dtype=torch.float).to(DEVICE)
    skt_labels = torch.tensor(sketch["class"],     dtype=torch.float).to(DEVICE)

    with torch.no_grad():
        img_projs = model(img_embeds)
        skt_projs = model(skt_embeds)

    metrics = evaluation_metrics(img_projs, img_labels, skt_projs, skt_labels)
    print(f"[E:{epoch}]: {metrics}")
    return metrics

if __name__ == "__main__":
    LR       = 1e-5
    EPOCHS   = 100
    # MODEL    = "student"
    # DATASET  = "ImageNetSketch"

    for DATASET in ["VOC"]: # , "COCO", "AfricanWildlife"]: #["ImageNetSketch", "CIFAR100", "TinyImageNet"]:
        for MODEL in ["expert", "student"]:
            print(f"Current Model: {MODEL}, Current Dataset: {DATASET}")
            total_images = np.load(f"./embeddings/SketchyDatabase/{DATASET}/images_{MODEL}_embeddings.npy", mmap_mode='r')
            total_sketch = np.load(f"./embeddings/SketchyDatabase/{DATASET}/sketch_{MODEL}_embeddings.npy", mmap_mode='r')

            train_images = total_images[total_images["is_test"] == 0]
            train_sketch = total_sketch[total_sketch["is_test"] == 0]

            test_images = total_images[total_images["is_test"] == 1]
            test_sketch = total_sketch[total_sketch["is_test"] == 1]

            trainset    = CrossDomainPairDataset(train_images, train_sketch)
            trainloader = DataLoader(trainset, batch_size = 1024, shuffle = True)

            model     = EmbeddingProjector(2048).to(DEVICE)
            criterion = ContrastiveLoss(margin = 1)
            optimizer = torch.optim.AdamW(model.parameters(), lr = LR)

            experiments = train(model, trainloader, (test_images, test_sketch), criterion, optimizer, epochs = EPOCHS, key = MODEL)

            experiments = pd.DataFrame.from_dict(experiments, orient = "index")
            experiments.index.name = "epoch"  
            experiments.to_csv(f"finetune-{MODEL}-{DATASET}.csv")
            display(experiments)