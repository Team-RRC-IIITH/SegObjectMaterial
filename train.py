import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torch.utils.tensorboard import SummaryWriter
import tomli as tomllib
import os
import argparse
import wandb

from utils.dataset import SerializedTensorDataset
from src.fusion_classifier import MaterialClassificationHead

def train_pipeline(config_path: str = "config/config.toml"):
    with open(config_path, "rb") as f:
        config = tomllib.load(f)
        
    cache_dir = config["data"]["tensor_cache_dir"]
    full_dataset = SerializedTensorDataset(cache_dir=cache_dir)
    
    total_size = len(full_dataset)
    train_size = int(total_size * config["training"]["train_ratio"])
    val_size = total_size - train_size
    
    # Use a fixed generator seed for reproducibility across different runs
    generator = torch.Generator().manual_seed(42)
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size], generator=generator)
    
    print(f"Dataset Split: {train_size} Training | {val_size} Validation")
    
    wandb.init(
        project=config["logging"]["wandb_project"],       # Groups all your experiments together
        name=config["logging"]["wandb_run_name"],      # Name of this specific run
        notes="Testing baseline fusion of DINOv3 and Qwen/Siglip/CLIP on cached tensors.",
        tags=["baseline", "rrc", "iiith", "offline-cache"],
        config=config                            # Automatically tracks all your hyperparameters
    )
    
    train_loader = DataLoader(train_dataset, batch_size=config["training"]["batch_size"], shuffle=True, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=config["training"]["batch_size"], shuffle=False)
    
    model = MaterialClassificationHead(
        vision_dim=config["model"]["vision_dim"],
        language_dim=config["model"]["language_dim"],
        num_classes=config["model"]["num_classes"]
    ).cuda()
    
    wandb.watch(model, log="all", log_freq=10)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), 
                            lr=config["training"]["learning_rate"], 
                            weight_decay=1e-4)
    
    # tensorBoard Logger
    writer = SummaryWriter(log_dir=config["training"]["tensorboard_log_dir"])
    
    epochs = config["training"]["epochs"]
    global_step = 0
    
    print("Beginning Training Loop...")
    
    best_val_loss = float('inf')
    
    for epoch in range(epochs):
        model.train()
        running_train_loss = 0.0
        correct_train = 0
        total_train = 0
        
        for vis_features, lang_features, labels in train_loader:
            # print(f"Vision Tensor Shape : {vis_features.shape}")
            # print(f"Language Tensor Shape : {lang_features.shape}")
            # print(f"Fused Total Dim : {vis_features.shape[1] + lang_features.shape[1]}")
            # break

            vis_features = vis_features.cuda()
            lang_features = lang_features.cuda()
            
            if not torch.isfinite(vis_features).all():
                raise ValueError("Corrupted vision features (NaN or Inf) detected!")
            if not torch.isfinite(lang_features).all():
                raise ValueError("Corrupted language features (NaN or Inf) detected!")
            
            labels = labels.cuda()
            
            if torch.isnan(vis_features).any():
                raise ValueError("NaN detected in vision features! Your cached DINO tensors are corrupted.")
            if torch.isnan(lang_features).any():
                raise ValueError("NaN detected in language features! Your cached CLIP tensors are corrupted.")
            
            # forward execution
            optimizer.zero_grad()
            logits = model(vis_features, lang_features)
            
            if not torch.isfinite(logits).all():
                print(f"Logits blew up at step {global_step}!")
                print(f"Max logit value: {logits.max().item()}")
                raise ValueError("Logits became NaN/Inf.")
            
            loss = criterion(logits, labels)
            
            # optimization step
            loss.backward()
            
            # Prevents gradients from exploding past a maximum norm of 1.0
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optimizer.step()
            
            running_train_loss += loss.item()
            
            # index of the highest logit predicted class
            _, predicted = torch.max(logits, 1)
            
            # Add the batch size to the total count
            total_train += labels.size(0)
            
            # Add the number of correct predictions in this batch
            correct_train += (predicted == labels).sum().item()
            
            # metrics to TensorBoard at step frequency
            writer.add_scalar("Loss/train_step", loss.item(), global_step)
            global_step += 1
            
        epoch_train_loss = running_train_loss / len(train_loader)
        train_accuracy = correct_train / total_train
        writer.add_scalar("Loss/train_epoch", epoch_train_loss, epochs)
        
        model.eval()
        running_val_loss = 0.0
        correct_preds = 0
        
        with torch.no_grad():
            for vis_features, lang_features, labels in val_loader:
                vis_features, lang_features, labels = vis_features.cuda(), lang_features.cuda(), labels.cuda()
                
                logits = model(vis_features, lang_features)
                loss = criterion(logits, labels)
                running_val_loss += loss.item()
                
                # Calculate accuracy
                predictions = torch.argmax(logits, dim=-1)
                correct_preds += (predictions == labels).sum().item()
                
        epoch_val_loss = running_val_loss / len(val_loader)
        val_accuracy = correct_preds / val_size
        
        # Write validation metrics to TensorBoard
        writer.add_scalar("Loss/val_epoch", epoch_val_loss, epoch)
        writer.add_scalar("Accuracy/val_epoch", val_accuracy, epoch)
        
        wandb.log({
            "train/loss": epoch_train_loss,
            "train/accuracy": train_accuracy, 
            "val/loss": epoch_val_loss,
            "val/accuracy": val_accuracy,
            "epoch": epoch
        })
        
        print(f"Epoch [{epoch+1}/{epochs}] | Train Loss: {epoch_train_loss:.4f} | Val Loss: {epoch_val_loss:.4f} | Val Acc: {val_accuracy*100:.2f}%")    
        
        # Save checkpoints safely based on optimization milestones
        if epoch_val_loss < best_val_loss:
            best_val_loss = epoch_val_loss
            os.makedirs(os.path.dirname(config["inference"]["checkpoint_path"]), exist_ok=True)
            torch.save(model.state_dict(), config["inference"]["checkpoint_path"])
            print(f"  -> New best model saved (Val Loss: {best_val_loss:.4f})")
            
    writer.close()
    print("Traning phase finished execution")
    
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Dual-Stream Material Classification Training Script"
    )
    
    parser.add_argument(
        "--config", 
        type=str, 
        default="config/config.toml", 
        help="Path to the TOML configuration file containing dataset and model parameters"
    )
    
    args = parser.parse_args()
    
    # Run the training pipeline with the targeted configuration file
    train_pipeline(config_path=args.config)  
    wandb.finish()