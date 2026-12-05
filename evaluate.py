import torch
from torch.utils.data import DataLoader, Subset
import argparse
import json
import tomli as tomllib
import numpy as np
import os
from sklearn.metrics import confusion_matrix
import sys
from tqdm import tqdm

import matplotlib
matplotlib.use("Agg")  # headless server: no display available
import matplotlib.pyplot as plt
import seaborn as sns

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from utils.dataset import SerializedTensorDataset, stratified_group_split
from src.fusion_classifier import load_fusion_head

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

    return class_acc, class_iou, mAcc, mIoU


def resolve_eval_split(full_dataset, config, ckpt_path, split_mode, seed):
    """
    Select the evaluation subset.

    Priority:
      1. The split manifest written next to the checkpoint by train_latest_models.py
         -- guarantees we score exactly the images that were held out.
      2. Re-derive the stratified/grouped split with the same seed.
      3. Legacy random_split, for checkpoints produced by the raw train.py.

    Getting this wrong means evaluating on images the model trained on, so the
    chosen path is always printed.
    """
    manifest_path = os.path.splitext(ckpt_path)[0] + ".split.json"

    if split_mode == "auto" and os.path.exists(manifest_path):
        with open(manifest_path, "r") as f:
            manifest = json.load(f)
        val_groups = set(manifest["val_groups"])
        groups = full_dataset.get_groups()
        val_idx = np.where(np.isin(groups, list(val_groups)))[0]
        print(f"[Split] Using held-out images recorded in {os.path.basename(manifest_path)} "
              f"({len(val_groups)} images -> {len(val_idx)} samples)")
        return Subset(full_dataset, val_idx)

    if split_mode in ("auto", "stratified_group"):
        _, val_idx = stratified_group_split(
            full_dataset, val_ratio=config["training"]["val_ratio"], seed=seed
        )
        print(f"[Split] Re-derived stratified/image-grouped split (seed={seed}) "
              f"-> {len(val_idx)} samples")
        return Subset(full_dataset, val_idx)

    # Legacy path: reproduces the raw train.py random_split for its checkpoints
    total_size = len(full_dataset)
    train_size = int(total_size * config["training"]["train_ratio"])
    val_size = total_size - train_size
    generator = torch.Generator().manual_seed(seed)
    _, eval_dataset = torch.utils.data.random_split(
        full_dataset, [train_size, val_size], generator=generator
    )
    print(f"[Split] Legacy random_split (seed={seed}) -> {len(eval_dataset)} samples. "
          f"NOTE: this split is not image-grouped, so it may share source images with training.")
    return eval_dataset


def plot_confusion_matrix(conf_matrix, class_names, dataset_name, output_dir, out_name=None):
    """Row-normalised confusion heatmap -- surfaces systematic material confusions."""
    os.makedirs(output_dir, exist_ok=True)

    row_sums = conf_matrix.sum(axis=1, keepdims=True)
    normalised = np.divide(
        conf_matrix, row_sums, out=np.zeros_like(conf_matrix, dtype=float), where=row_sums > 0
    )

    n = len(class_names)
    fig_size = max(8, min(28, n * 0.45))
    plt.figure(figsize=(fig_size, fig_size * 0.85))

    sns.heatmap(
        normalised,
        xticklabels=class_names,
        yticklabels=class_names,
        cmap="viridis",
        vmin=0.0,
        vmax=1.0,
        square=True,
        cbar_kws={"label": "Fraction of true class"},
        annot=(n <= 15),
        fmt=".2f",
    )
    plt.xlabel("Predicted material")
    plt.ylabel("True material")
    plt.title(f"{dataset_name}: row-normalised confusion matrix")
    plt.xticks(rotation=90)
    plt.yticks(rotation=0)
    plt.tight_layout()

    out_path = os.path.join(output_dir, f"{out_name or dataset_name}_confusion_matrix.png")
    plt.savefig(out_path, dpi=200)
    plt.close()

    return out_path


def load_class_names(classes_path, num_classes):
    """Class names from a {"names": [...]} JSON, else numeric placeholders."""
    if classes_path and os.path.exists(classes_path):
        with open(classes_path, "r") as f:
            names = json.load(f)["names"]
        if len(names) >= num_classes:
            return names[:num_classes]
        print(f"[Warning] {classes_path} lists {len(names)} names for {num_classes} classes.")
        return names + [f"class_{i}" for i in range(len(names), num_classes)]

    if num_classes == 10:
        # FMD's canonical ordering
        return ["fabric", "foliage", "glass", "leather", "metal",
                "paper", "plastic", "stone", "water", "wood"]

    return [f"class_{i}" for i in range(num_classes)]


DATASET_LABELS = {"apple_dms": "DMS", "FMD": "FMD"}


def evaluate(config_path, cache_dir, dataset_name, classes_path, fusion_type,
             split_mode, seed, output_dir, output_name=None):
    print(f"Loading configuration from: {config_path}")
    with open(config_path, "rb") as f:
        config = tomllib.load(f)

    # Outputs are named after the CONFIG, because the config is what names the
    # checkpoint. Naming them after --dataset_name alone let every head's DMS
    # eval write the same DMS_metrics.json, so evaluating LMF silently replaced
    # the gated result.
    if dataset_name is None:
        dataset_name = DATASET_LABELS.get(config["data"].get("dataset_type"), "dataset")
    output_name = output_name or (
        f"{dataset_name}_{os.path.splitext(os.path.basename(config_path))[0]}")

    print(f"Loading cached tensors for {dataset_name} from: {cache_dir}")
    try:
        full_dataset = SerializedTensorDataset(cache_dir=cache_dir)
    except Exception as e:
         print(f"Error loading dataset: {e}")
         print("Ensure you have run the matching serialization script for this dataset first.")
         return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_classes = config["model"]["num_classes"]
    ckpt_path = config["inference"]["checkpoint_path"]

    eval_dataset = resolve_eval_split(full_dataset, config, ckpt_path, split_mode, seed)

    eval_loader = DataLoader(eval_dataset,
                             batch_size=config["training"]["batch_size"],
                             shuffle=False)

    print("Initializing Model...")

    print(f"Loading weights from: {ckpt_path}")
    if not os.path.exists(ckpt_path):
        raise SystemExit(f"Checkpoint not found at {ckpt_path} -- nothing to evaluate.")
    # Head type is read from the checkpoint's own keys, so an MLP checkpoint
    # evaluates correctly without remembering to pass --fusion mlp.
    model, detected = load_fusion_head(
        ckpt_path,
        vision_dim=config["model"]["vision_dim"],
        language_dim=config["model"]["language_dim"],
        num_classes=num_classes,
        device=device,
        fusion_type=fusion_type,
    )
    fusion_type = detected
    print(f"Fusion head: {detected} (detected from checkpoint)")

    model.eval()

    all_preds = []
    all_labels = []

    print(f"Running Evaluation over {len(eval_dataset)} samples...")

    with torch.no_grad():
        for vis_features, lang_features, labels in tqdm(eval_loader, desc=f"Evaluating {dataset_name}"):
            vis_features, lang_features = vis_features.to(device), lang_features.to(device)
            logits = model(vis_features, lang_features)
            preds = torch.argmax(logits, dim=-1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())

    labels_range = np.arange(num_classes)
    conf_matrix = confusion_matrix(all_labels, all_preds, labels=labels_range)

    class_acc, class_iou, mAcc, mIoU = compute_metrics(conf_matrix)
    class_names = load_class_names(classes_path, num_classes)

    print("\n" + "="*50)
    print(f"Evaluation Results on {dataset_name}")
    print("="*50)
    print(f"Overall mIoU: {mIoU:.4f}")
    print(f"Overall mAcc: {mAcc:.4f}")
    print(f"Formatted Output (mIoU|mAcc): {mIoU:.2f}|{mAcc:.2f}")
    print("-" * 50)
    print(f"{'class':>24}  {'acc':>6}  {'IoU':>6}  {'support':>8}")

    support = conf_matrix.sum(axis=1)
    for idx, name in enumerate(class_names):
        # Classes absent from the eval split would otherwise read as a real 0.00
        marker = "" if support[idx] > 0 else "   (absent)"
        print(f"{name:>24}  {class_acc[idx]:6.2f}  {class_iou[idx]:6.2f}  {support[idx]:8d}{marker}")
    print("="*50)

    plot_path = plot_confusion_matrix(conf_matrix, class_names, dataset_name, output_dir,
                                      out_name=output_name)
    print(f"Confusion matrix written to {plot_path}")

    metrics_path = os.path.join(output_dir, f"{output_name}_metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(
            {
                "dataset": dataset_name,
                "config": config_path,
                "checkpoint": ckpt_path,
                "fusion_type": fusion_type,
                "num_eval_samples": int(len(eval_dataset)),
                "mIoU": float(mIoU),
                "mAcc": float(mAcc),
                "per_class": {
                    name: {
                        "accuracy": float(class_acc[i]),
                        "iou": float(class_iou[i]),
                        "support": int(support[i]),
                    }
                    for i, name in enumerate(class_names)
                },
            },
            f,
            indent=2,
        )
    print(f"Metrics written to {metrics_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate dual-stream model on cached datasets.")
    parser.add_argument("--config", type=str, default="config/config.toml")
    parser.add_argument("--cache_dir", type=str, required=True, help="Path to the tensor_cache_dir for the target evaluation dataset.")
    parser.add_argument("--dataset_name", type=str, default=None,
                        help="Dataset label for printing/metrics (default: from the config's "
                             "[data] dataset_type -- DMS or FMD)")
    parser.add_argument("--output_name", type=str, default=None,
                        help="Output file stem (default: <dataset>_<config file stem>, e.g. "
                             "DMS_config_latest_models_lmf), so heads never overwrite each other")
    parser.add_argument("--classes", type=str, default=None,
                        help="JSON with {'names': [...]} so per-class rows are named, not numbered.")
    parser.add_argument("--fusion", type=str, default="auto", choices=["auto", "gated", "mlp", "lmf", "conv1x1"],
                        help="Head type. auto (default) reads it from the checkpoint.")
    parser.add_argument("--split_mode", type=str, default="auto",
                        choices=["auto", "stratified_group", "random"],
                        help="'auto' prefers the checkpoint's split manifest; 'random' reproduces raw train.py's split.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_dir", type=str, default="results",
                        help="Where the confusion matrix and metrics JSON are written.")

    args = parser.parse_args()
    evaluate(args.config, args.cache_dir, args.dataset_name, args.classes,
             args.fusion, args.split_mode, args.seed, args.output_dir, args.output_name)
