import argparse
import os
import tomli as tomllib
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import wandb

from utils.dataset import SerializedTensorDataset, stratified_group_split
from src.fusion_classifier import build_fusion_head, head_kwargs_from_config
from src.losses import SymmetricCrossEntropyLoss, compute_enet_class_weights


def train_pipeline(
    config_path: str = "config/config.toml",
    fusion_type: str = None,
    loss_type: str = "sce",
    seed: int = 42,
    resume: bool = False,
):
    with open(config_path, "rb") as f:
        config = tomllib.load(f)

    # The head type belongs to the CONFIG, because the config also names the
    # checkpoint it is written to. Choosing it only by a CLI flag meant an "mlp"
    # config run without --fusion mlp silently trained a GATED head into the
    # mlp checkpoint path. A flag that contradicts the config is now an error.
    cfg_fusion = config["model"].get("fusion")
    if fusion_type and cfg_fusion and fusion_type != cfg_fusion:
        raise SystemExit(
            f"--fusion {fusion_type} contradicts [model] fusion = \"{cfg_fusion}\" in "
            f"{config_path}. Its checkpoint_path would then hold the wrong head type.\n"
            f"Drop the flag, or use the config written for that head.")
    fusion_type = fusion_type or cfg_fusion or "gated"

    cache_dir = config["data"]["tensor_cache_dir"]
    full_dataset = SerializedTensorDataset(cache_dir=cache_dir)

    total_size = len(full_dataset)

    # Class-stratified, source-image-grouped split. A plain random_split over
    # instances leaks crops of the same image into both halves (DMS yields many
    # material instances per image), which inflates validation accuracy.
    train_idx, val_idx = stratified_group_split(
        full_dataset, val_ratio=config["training"]["val_ratio"], seed=seed
    )
    train_dataset = Subset(full_dataset, train_idx)
    val_dataset = Subset(full_dataset, val_idx)

    train_size, val_size = len(train_idx), len(val_idx)

    all_labels = full_dataset.get_labels()
    train_labels = all_labels[train_idx]
    n_groups = len(set(full_dataset.get_groups()))

    print(f"\n[Data] Dataset Loaded: {total_size} samples from {n_groups} source images")
    print(f"[Data] Split (stratified + image-grouped): {train_size} Training | {val_size} Validation")
    print(f"[Data] Classes present in training split: {len(np.unique(train_labels))}"
          f"/{config['model']['num_classes']}")

    wandb.init(
        project=config["logging"]["wandb_project"],
        name=config["logging"]["wandb_run_name"],
        notes="FMMC baseline fusion: DINOv3 ViT-L + Qwen3-VL/SigLIP2 text embeddings.",
        tags=["baseline", "fmmc", "dinov3", "siglip2", "offline-cache"],
        config={**config, "fusion_type": fusion_type, "loss_type": loss_type, "seed": seed},
    )

    train_loader = DataLoader(
        train_dataset, 
        batch_size=config["training"]["batch_size"], 
        shuffle=True, 
        drop_last=True
    )
    val_loader = DataLoader(
        val_dataset, 
        batch_size=config["training"]["batch_size"], 
        shuffle=False
    )
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    head_kwargs = head_kwargs_from_config(fusion_type, config["model"])
    model = build_fusion_head(
        fusion_type=fusion_type,
        vision_dim=config["model"]["vision_dim"],
        language_dim=config["model"]["language_dim"],
        num_classes=config["model"]["num_classes"],
        **head_kwargs,
    ).to(device)
    print(f"[Model] Fusion head: {type(model).__name__} {head_kwargs or ''}")

    wandb.watch(model, log="all", log_freq=10)

    # Class weights from the TRAINING split only -- deriving them from the full
    # dataset would let validation-set statistics influence training.
    class_weights = compute_enet_class_weights(
        train_labels, num_classes=config["model"]["num_classes"]
    ).to(device)

    if loss_type == "sce":
        # Symmetric CE (Wang et al.) as used by the Apple DMS paper: robust to the
        # noisy material labels that dense annotation inevitably produces.
        criterion = SymmetricCrossEntropyLoss(
            class_weights=class_weights, alpha=1.0, beta=0.5
        ).to(device)
        print("[Loss] Symmetric cross entropy (alpha=1.0, beta=0.5) with ENet class weights")
    elif loss_type == "weighted_ce":
        criterion = nn.CrossEntropyLoss(weight=class_weights)
        print("[Loss] Weighted cross entropy with ENet class weights")
    elif loss_type == "ce":
        criterion = nn.CrossEntropyLoss()
        print("[Loss] Plain cross entropy (unweighted)")
    else:
        raise ValueError(f"Unknown loss_type '{loss_type}'.")

    print(f"[Loss] Class weight range: {class_weights.min():.2f} - {class_weights.max():.2f}")

    # Regularisation / schedule knobs, all optional in [training]. Defaults
    # reproduce every run made before they existed (wd 1e-4, constant LR, no
    # early stopping), so old configs train exactly as before.
    tcfg = config["training"]
    weight_decay = float(tcfg.get("weight_decay", 1e-4))
    lr_schedule = tcfg.get("lr_schedule", "constant")
    min_lr = float(tcfg.get("min_lr", 0.0))
    patience = int(tcfg.get("early_stopping_patience", 0))   # 0 = off
    if lr_schedule not in ("constant", "cosine"):
        raise SystemExit(f"[training] lr_schedule must be 'constant' or 'cosine', got {lr_schedule!r}")

    optimizer = optim.AdamW(
        model.parameters(),
        lr=tcfg["learning_rate"],
        weight_decay=weight_decay,
    )
    # Cosine decays over the full epoch budget, stepped once per epoch. Early
    # stopping may end the run before the LR reaches min_lr -- that is fine.
    scheduler = (optim.lr_scheduler.CosineAnnealingLR(
                     optimizer, T_max=tcfg["epochs"], eta_min=min_lr)
                 if lr_schedule == "cosine" else None)
    print(f"[Optim] AdamW lr={tcfg['learning_rate']:g} weight_decay={weight_decay:g} | "
          f"schedule={lr_schedule}" + (f" (min_lr={min_lr:g})" if scheduler else "") +
          f" | early stopping: " + (f"patience {patience}" if patience else "off"))

    _report_model_size(model, config["training"]["batch_size"])

    writer = SummaryWriter(log_dir=config["training"]["tensorboard_log_dir"])

    epochs = config["training"]["epochs"]
    global_step = 0
    best_val_loss = float('inf')
    start_epoch = 0
    epochs_since_best = 0

    # Resume from the rolling state file, if asked and one exists
    ckpt_path = config["inference"]["checkpoint_path"]
    if resume:
        start_epoch, global_step, best_val_loss, epochs_since_best = _load_resume_state(
            ckpt_path, model, optimizer, device, scheduler
        )

    print("\n[Pipeline] Starting FMMC Training Loop..."
          if start_epoch == 0 else
          f"\n[Pipeline] Resuming FMMC Training Loop at epoch {start_epoch + 1}...")

    for epoch in range(start_epoch, epochs):
        model.train()
        running_train_loss = 0.0
        correct_train = 0
        total_train = 0
        
        # Training Progress Bar
        train_pbar = tqdm(
            train_loader, 
            desc=f"Epoch [{epoch+1:02d}/{epochs:02d}] [Train]", 
            unit="batch",
            leave=False
        )
        
        for vis_features, lang_features, labels in train_pbar:
            vis_features = vis_features.to(device)
            lang_features = lang_features.to(device)
            labels = labels.to(device)
            
            # Sanity checks on cached tensors
            if not torch.isfinite(vis_features).all():
                raise ValueError("Corrupted vision features (NaN or Inf) detected!")
            if not torch.isfinite(lang_features).all():
                raise ValueError("Corrupted language features (NaN or Inf) detected!")
            
            # Forward pass
            optimizer.zero_grad()
            logits = model(vis_features, lang_features)
            
            if not torch.isfinite(logits).all():
                print(f"\n[Error] Logits blew up at step {global_step}! Max: {logits.max().item()}")
                raise ValueError("Logits became NaN/Inf.")
            
            loss = criterion(logits, labels)
            
            # Backward pass & gradient clipping
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            # Track training metrics
            batch_loss = loss.item()
            running_train_loss += batch_loss
            _, predicted = torch.max(logits, 1)
            total_train += labels.size(0)
            correct_train += (predicted == labels).sum().item()
            
            # Real-time batch stats on progress bar
            current_acc = (correct_train / total_train) * 100.0
            train_pbar.set_postfix({
                "loss": f"{batch_loss:.4f}",
                "acc": f"{current_acc:.2f}%"
            })
            
            writer.add_scalar("Loss/train_step", batch_loss, global_step)
            global_step += 1
            
        epoch_train_loss = running_train_loss / len(train_loader)
        train_accuracy = correct_train / total_train
        writer.add_scalar("Loss/train_epoch", epoch_train_loss, epoch)
        writer.add_scalar("Accuracy/train_epoch", train_accuracy, epoch)
        

        model.eval()
        running_val_loss = 0.0
        correct_preds = 0
        total_val = 0
        
        val_pbar = tqdm(
            val_loader, 
            desc=f"Epoch [{epoch+1:02d}/{epochs:02d}] [Val]  ", 
            unit="batch",
            leave=False
        )
        
        with torch.no_grad():
            for vis_features, lang_features, labels in val_pbar:
                vis_features = vis_features.to(device)
                lang_features = lang_features.to(device)
                labels = labels.to(device)
                
                logits = model(vis_features, lang_features)
                loss = criterion(logits, labels)
                running_val_loss += loss.item()
                
                predictions = torch.argmax(logits, dim=-1)
                correct_preds += (predictions == labels).sum().item()
                total_val += labels.size(0)
                
                val_pbar.set_postfix({"val_loss": f"{loss.item():.4f}"})
                
        epoch_val_loss = running_val_loss / len(val_loader)
        val_accuracy = correct_preds / total_val
        
        writer.add_scalar("Loss/val_epoch", epoch_val_loss, epoch)
        writer.add_scalar("Accuracy/val_epoch", val_accuracy, epoch)
        
        wandb.log({
            "train/loss": epoch_train_loss,
            "train/accuracy": train_accuracy, 
            "val/loss": epoch_val_loss,
            "val/accuracy": val_accuracy,
            "lr": optimizer.param_groups[0]["lr"],
            "epoch": epoch + 1
        })
        
        # Formatted epoch summary
        print(
            f"Epoch [{epoch+1:02d}/{epochs:02d}] | "
            f"Train Loss: {epoch_train_loss:.4f} - Acc: {train_accuracy*100:.2f}% | "
            f"Val Loss: {epoch_val_loss:.4f} - Acc: {val_accuracy*100:.2f}%"
        )
        
        # Checkpoint saving on best validation loss
        if epoch_val_loss < best_val_loss:
            best_val_loss = epoch_val_loss
            epochs_since_best = 0
            torch.save(model.state_dict(), ckpt_path)

            # Persist the held-out split next to the checkpoint so evaluate.py
            # scores on exactly these images instead of re-deriving a split that
            # may not match (source-image keys are stable across cache rebuilds,
            # raw indices are not).
            _save_split_manifest(
                ckpt_path,
                val_groups=sorted(set(full_dataset.get_groups()[val_idx])),
                seed=seed,
                val_ratio=config["training"]["val_ratio"],
                fusion_type=fusion_type,
                loss_type=loss_type,
            )
            print(f"  └── [*] New best model saved -> Val Loss: {best_val_loss:.4f}")
        else:
            epochs_since_best += 1

        writer.add_scalar("LR/epoch", optimizer.param_groups[0]["lr"], epoch)
        if scheduler is not None:
            scheduler.step()

        # Rolling resume state, written EVERY epoch (not just on improvement) so
        # a killed run restarts from the last epoch rather than the last best one.
        os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)
        torch.save(
            {
                "epoch": epoch,
                "global_step": global_step,
                "best_val_loss": best_val_loss,
                "epochs_since_best": epochs_since_best,
                "scheduler_state": scheduler.state_dict() if scheduler else None,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "fusion_type": fusion_type,
                "loss_type": loss_type,
                "seed": seed,
            },
            os.path.splitext(ckpt_path)[0] + ".resume.pth",
        )

        if patience and epochs_since_best >= patience:
            print(f"[EarlyStop] No val-loss improvement for {patience} epochs -- stopping "
                  f"after epoch {epoch+1}. Best val loss {best_val_loss:.4f} is already "
                  f"saved at {ckpt_path}.")
            break

    writer.close()
    print("\n[Pipeline] Training successfully completed.")


def _report_model_size(model, batch_size):
    """
    Trainable parameter count and the VRAM it implies.

    Worth stating plainly: the trainable model here is a small MLP over cached
    embeddings, so training VRAM is negligible. The stage that actually needs a
    GPU reservation is serialization (the 7B VLM), not this.
    """
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen = sum(p.numel() for p in model.parameters() if not p.requires_grad)

    # weights + grads + AdamW's two moments = 4 copies, fp32
    optimizer_bytes = trainable * 4 * 4

    print(f"[Model] Trainable parameters: {trainable:,}"
          + (f" (+{frozen:,} frozen)" if frozen else ""))
    print(f"[Model] Weights+grads+AdamW states: ~{optimizer_bytes / 1024**2:.1f} MiB "
          f"(activations for batch {batch_size} are negligible on top)")
    if torch.cuda.is_available():
        print(f"[Model] GPU: {torch.cuda.get_device_name(0)}, "
              f"{torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GiB total")


def _load_resume_state(ckpt_path, model, optimizer, device, scheduler=None):
    """
    Restore model + optimizer + epoch from a previous run's rolling state.

    Returns (start_epoch, global_step, best_val_loss, epochs_since_best); zeros
    if there is nothing to resume from. Loading the OPTIMIZER state matters -- restoring weights
    alone resets AdamW's moments and visibly disturbs the loss curve on restart.
    """
    resume_path = os.path.splitext(ckpt_path)[0] + ".resume.pth"

    if not os.path.exists(resume_path):
        print(f"[Resume] No state at {resume_path}; starting from scratch.")
        return 0, 0, float("inf"), 0

    state = torch.load(resume_path, map_location=device, weights_only=False)
    model.load_state_dict(state["model_state"])
    optimizer.load_state_dict(state["optimizer_state"])

    start_epoch = int(state["epoch"]) + 1
    if scheduler is not None:
        # Recompute the cosine position against the CURRENT budget rather than
        # restoring the saved scheduler verbatim: a restored T_max from a shorter
        # run makes the LR climb back up once it passes the old end (cosine is
        # periodic) -- measured 0 -> 4.3e-5 when resuming a 4-epoch run at 8.
        # Also covers resume files written before schedules existed.
        import math
        T, eta = scheduler.T_max, scheduler.eta_min
        scheduler.last_epoch = start_epoch
        for g, base in zip(optimizer.param_groups, scheduler.base_lrs):
            g["lr"] = eta + (base - eta) * (1 + math.cos(math.pi * min(start_epoch, T) / T)) / 2
        scheduler._last_lr = [g["lr"] for g in optimizer.param_groups]
    print(f"[Resume] Loaded {os.path.basename(resume_path)} "
          f"-- continuing from epoch {start_epoch}, best val loss {state['best_val_loss']:.4f}")

    return (start_epoch, int(state.get("global_step", 0)), float(state["best_val_loss"]),
            int(state.get("epochs_since_best", 0)))


def _save_split_manifest(ckpt_path, val_groups, seed, val_ratio, fusion_type, loss_type):
    """Record which source images were held out, alongside the checkpoint."""
    import json

    manifest_path = os.path.splitext(ckpt_path)[0] + ".split.json"
    with open(manifest_path, "w") as f:
        json.dump(
            {
                "val_groups": list(val_groups),
                "seed": seed,
                "val_ratio": val_ratio,
                "fusion_type": fusion_type,
                "loss_type": loss_type,
                "split": "stratified_group",
            },
            f,
            indent=2,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="FMMC Dual-Stream Material Classification Training Script"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config/config.toml",
        help="Path to the TOML configuration file containing dataset and model parameters"
    )
    parser.add_argument(
        "--fusion",
        type=str,
        default=None,
        choices=["gated", "mlp", "lmf", "conv1x1"],
        help="'gated' = cross-modal gated head; 'mlp' = original concat+MLP head; "
             "'lmf' = low-rank multimodal fusion (rank/hidden/modality_dropout from [model])",
    )
    parser.add_argument(
        "--loss",
        type=str,
        default="sce",
        choices=["sce", "weighted_ce", "ce"],
        help="'sce' = symmetric cross entropy + ENet class weights (Apple DMS protocol)",
    )
    parser.add_argument("--seed", type=int, default=42, help="Split/reproducibility seed")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Continue from <checkpoint>.resume.pth (model + optimizer + epoch) if it exists",
    )

    args = parser.parse_args()
    train_pipeline(
        config_path=args.config,
        fusion_type=args.fusion,
        loss_type=args.loss,
        seed=args.seed,
        resume=args.resume,
    )
    wandb.finish()