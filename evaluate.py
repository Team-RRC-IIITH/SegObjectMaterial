import torch
from torch.utils.data import DataLoader
import argparse
import tomli as tomllib
import numpy as np
import os
from sklearn.metrics import confusion_matrix
import sys
from tqdm import tqdm

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from utils.dataset import SerializedTensorDataset
from src.fusion_classifier import MaterialClassificationHead

def compute_metrics(conf_matrix):
    """
    Compute class wise accuracy, mean accuracy (mAcc), and mean IoU (mIoU)
    from a confusion matrix  
    """
    # Class wise accuracy: True Positives / (True Positives + False Negatives)
    # diagonal elements divided by row sums
    row_sums = conf_matrix.sum(axis=1)
    
    class_acc = np.zeros(conf_matrix.shape[0])
    valid_rows = row_sums > 0
    class_acc[valid_rows] = np.diag(conf_matrix)[valid_rows] / row_sums[valid_rows]
    
    mAcc = np.mean(class_acc[valid_rows]) 
    
    # class wise IoU: True Positives / (True Positives + False Positives + False Negatives)
    # diagonal elements / (row sums + col sums - diagonal elements)
    col_sums = conf_matrix.sum(axis=0)
    denominator = row_sums + col_sums - np.diag(conf_matrix)
    
    class_iou = np.zeros(conf_matrix.shape[0])
    valid_iou = denominator > 0
    class_iou[valid_iou] = np.diag(conf_matrix)[valid_iou] / denominator[valid_iou]
    
    mIoU = np.mean(class_iou[valid_iou])
    
    return class_acc, mAcc, mIoU

def evaluate(config_path, cache_dir, dataset_name):
    print(f"Loading configuration from: {config_path}")
    with open(config_path, "rb") as f:
        config = tomllib.load(f)
        
    print(f"Loading cached tensors for {dataset_name} from: {cache_dir}")
    try:
        full_dataset = SerializedTensorDataset(cache_dir=cache_dir)
    except Exception as e:
         print(f"Error loading dataset: {e}")
         print("Ensure you have run run_serialization.py for the FMD dataset first.")
         return
     
    total_size = len(full_dataset)
    train_size = int(total_size * config["training"]["train_ratio"])
    val_size = total_size - train_size
    
    generator = torch.Generator().manual_seed(42)
    _, eval_dataset = torch.utils.data.random_split(full_dataset, [train_size, val_size], generator= generator)
     
    eval_loader = DataLoader(eval_dataset, 
                             batch_size=config["training"]["batch_size"], 
                             shuffle=False)
    
    print("Initializing Model...")
    
    num_classes = config["model"]["num_classes"]
    
    model = MaterialClassificationHead(
        vision_dim=config["model"]["vision_dim"],
        language_dim=config["model"]["language_dim"],
        num_classes=num_classes
    ).cuda()
    
    ckpt_path = config["inference"]["checkpoint_path"]
    print(f"Loading weights from: {ckpt_path}")

    if os.path.exists(ckpt_path):
        model.load_state_dict(torch.load(ckpt_path))
    else:
        print(f"Warning: Checkpoint not found at {ckpt_path}.")
        
    model.eval()
    
    all_preds = []
    all_labels = []
    
    print(f"Running Evaluation over {len(eval_dataset)} samples...")
    
    with torch.no_grad():
        for vis_features, lang_features, labels in tqdm(eval_loader, desc=f"Evaluating {dataset_name}"):
            vis_features, lang_features = vis_features.cuda(), lang_features.cuda()
            logits = model(vis_features, lang_features)
            preds = torch.argmax(logits, dim=-1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())
            
    labels_range = np.arange(num_classes)
    conf_matrix = confusion_matrix(all_labels, all_preds, labels=labels_range)
    
    class_acc, mAcc, mIoU = compute_metrics(conf_matrix)
    
    print("\n" + "="*50)
    print(f"Evaluation Results on {dataset_name}")
    print("="*50)
    print(f"Overall mIoU: {mIoU:.4f}")
    print(f"Overall mAcc: {mAcc:.4f}")
    print(f"Formatted Output (mIoU|mAcc): {mIoU:.2f}|{mAcc:.2f}")
    print("-" * 50)
    print("Class-wise Accuracy:")
    
    # If FMD, use known classes for printing
    if num_classes == 10:
        fmd_classes = ["fabric", "foliage", "glass", "leather", "metal", 
                      "paper", "plastic", "stone", "water", "wood"]
        for idx, acc in enumerate(class_acc):
            print(f"{fmd_classes[idx]:>10}: {acc:.2f}")
    else:
         for idx, acc in enumerate(class_acc):
            print(f"Class {idx:>2}: {acc:.2f}")
    print("="*50)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate dual-stream model on cached datasets.")
    parser.add_argument("--config", type=str, default="config/config.toml")
    parser.add_argument("--cache_dir", type=str, required=True, help="Path to the tensor_cache_dir for the target evaluation dataset.")
    parser.add_argument("--dataset_name", type=str, default="FMD", help="Name of the dataset being evaluated (e.g., FMD, DMS)")
    
    args = parser.parse_args()
    evaluate(args.config, args.cache_dir, args.dataset_name)