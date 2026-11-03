import os
import sys
import ast
import torch
from tqdm import tqdm
import torch.nn.functional as F

sys.path.append("./../")
from common import *
from models import *

def topk_accuracy(img_embeds, img_labels, skt_embeds, skt_labels, sim=None, k=1):
    sim_matrix = sim
    if sim_matrix is None:
        img_embeds = F.normalize(img_embeds, dim=1)
        skt_embeds = F.normalize(skt_embeds, dim=1)
        sim_matrix = torch.matmul(skt_embeds, img_embeds.T)

    topk = sim_matrix.topk(k, dim=1).indices  # top-k indices from image set

    correct = 0
    for i, sketch_label in enumerate(skt_labels):
        topk_labels = img_labels[topk[i]]
        correct += (topk_labels == sketch_label).any().item()

    return RD(correct / len(skt_labels))

def precision_recall_k(img_embeds, img_labels, skt_embeds, skt_labels, sim=None, k=5):
    sim_matrix = sim
    if sim_matrix is None:
        img_embeds = F.normalize(img_embeds, dim=1)
        skt_embeds = F.normalize(skt_embeds, dim=1)
        sim_matrix = torch.matmul(skt_embeds, img_embeds.T)

    topk = sim_matrix.topk(k, dim=1).indices

    precision_list, recall_list = [], []
    for i, sketch_label in enumerate(skt_labels):
        topk_labels    = img_labels[topk[i]]

        relevant       = (topk_labels == sketch_label).sum().item()
        total_relevant = (img_labels  == sketch_label).sum().item()

        precision = relevant / k
        recall    = relevant / total_relevant if total_relevant > 0 else 0.0

        precision_list.append(precision)
        recall_list.append(recall)

    return RD(sum(precision_list) / len(precision_list)), RD(sum(recall_list) / len(recall_list))

def mean_average_precision(img_embeds, img_labels, skt_embeds, skt_labels, sim=None):
    sim_matrix = sim
    if sim_matrix is None:
        img_embeds = F.normalize(img_embeds, dim=1)
        skt_embeds = F.normalize(skt_embeds, dim=1)
        sim_matrix = torch.matmul(skt_embeds, img_embeds.T)

    average_precisions = []

    for i, sketch_label in enumerate(skt_labels):
        similarities = sim_matrix[i]
        sorted_indices = similarities.argsort(descending=True)
        sorted_labels = img_labels[sorted_indices]

        correct = 0
        precision_sum = 0
        for rank, label in enumerate(sorted_labels, 1):
            if label == sketch_label:
                correct += 1
                precision_sum += correct / rank

        if correct > 0:
            average_precisions.append(precision_sum / correct)
        else:
            average_precisions.append(0.0)

    return RD(sum(average_precisions) / len(average_precisions))

def NDCG(img_embeds, img_labels, skt_embeds, skt_labels, sim=None, k=10):
    sim_matrix = sim
    if sim_matrix is None:
        img_embeds = F.normalize(img_embeds, dim=1)
        skt_embeds = F.normalize(skt_embeds, dim=1)
        sim_matrix = torch.matmul(skt_embeds, img_embeds.T)

    ndcg_scores = []

    for i, sketch_label in enumerate(skt_labels):
        similarities = sim_matrix[i]  # [N_img]
        sorted_indices = similarities.argsort(descending=True)[:k]
        topk_labels = img_labels[sorted_indices]

        # Relevance: 1 if label matches, else 0
        relevance = (topk_labels == sketch_label).float()

        # DCG
        discounts = torch.log2(torch.arange(2, k + 2).float()).to(relevance.device)
        dcg = (relevance / discounts).sum()

        # IDCG: Ideal DCG based on total relevant items
        num_relevant = (img_labels == sketch_label).sum().item()
        ideal_k = min(num_relevant, k)

        if ideal_k == 0:
            ndcg = 0.0
        else:
            idcg = (1.0 / torch.log2(torch.arange(2, ideal_k + 2).float())).sum()
            ndcg = dcg / idcg

        ndcg_scores.append(ndcg.item())

    return RD(sum(ndcg_scores) / len(ndcg_scores))

def evaluation_metrics(img_embeds, img_labels, skt_embeds, skt_labels):
    img_embeds = F.normalize(img_embeds, dim=1)
    skt_embeds = F.normalize(skt_embeds, dim=1)
    sim_matrix = torch.matmul(skt_embeds, img_embeds.T)

    metrics = {}
    for k in [1, 5, 10]:
        accuracy_k = topk_accuracy(img_embeds, img_labels, skt_embeds, skt_labels, sim = sim_matrix, k = k)
        precision_k, recall_k = precision_recall_k(img_embeds, img_labels, skt_embeds, skt_labels, sim = sim_matrix, k = k)
        ndcg_k = NDCG(img_embeds, img_labels, skt_embeds, skt_labels, sim = sim_matrix, k = k)    
        
        metrics[f"accuracy@{k}"]  = accuracy_k
        metrics[f"precision@{k}"] = precision_k
        metrics[f"recall@{k}"]    = recall_k
        metrics[f"ndcg@{k}"]      = ndcg_k

    # mAP = mean_average_precision(img_embeds, img_labels, skt_embeds, skt_labels, sim = sim_matrix)
    # metrics["mAP"] = mAP
    return metrics

if __name__ == "__main__":
    DATASET = "AfricanWildlife" # "TinyImageNet"
    experiments = {}
    for MODEL in ["expert", "student"]:
        total_images = np.load(f"./embeddings/SketchyDatabase/{DATASET}/images_{MODEL}_embeddings.npy", mmap_mode='r')
        total_sketch = np.load(f"./embeddings/SketchyDatabase/{DATASET}/sketch_{MODEL}_embeddings.npy", mmap_mode='r')

        test_images  = total_images[total_images["is_test"] == 1]
        test_sketch  = total_sketch[total_sketch["is_test"] == 1]

        for (mode, images, sketch) in [("complete", total_images, total_sketch), ("test", test_images, test_sketch)]:
            key = f"{MODEL}-{mode}-data-{sketch.shape[0]}-skt-{images.shape[0]}-img"
            print(key)

            torch_img_embeds = torch.tensor(images["embedding"], dtype=torch.float).to(DEVICE)
            torch_img_labels = torch.tensor(images["class"],     dtype=torch.float).to(DEVICE)
            
            torch_skt_embeds = torch.tensor(sketch["embedding"], dtype=torch.float).to(DEVICE)
            torch_skt_labels = torch.tensor(sketch["class"],     dtype=torch.float).to(DEVICE)
            
            metrics = evaluation_metrics(torch_img_embeds, torch_img_labels, torch_skt_embeds, torch_skt_labels)
            experiments[key] = metrics

    experiments = pd.DataFrame.from_dict(experiments, orient = "index")
    experiments.index.name = "experiment"  
    experiments.to_csv(f"baseline-{DATASET}.csv")
    display(experiments)



