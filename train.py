from SegObjectMaterial.model import language_stream
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
import tomllib
import os
import argparse

from utils.dataset import SerializedTensorDataset
from src.fusion_classifier import MaterialClassificationHead

def train_pipeline(config_path: str = "config/config.toml"):
    with open(config_path, "rb") as f:
        config = tomllib.load(f)
        
    cache_dir = config["data"]["tensor_cache_dir"]
    dataset = SerializedTensorDataset(cache_dir=cache_dir)
    dataloader = DataLoader(dataset, batch_size=config["training"]["batch_size"], shuffle=True)
    
    model = MaterialClassificationHead(
        vision_dim=config["model"]["vision_dim"],
        language_dim=config["model"]["language_dim"],
        num_classes=config["model"]["num_classes"]
    ).cuda()
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), 
                            lr=config["training"]["learning_rate"], 
                            weight_decay=1e-4)
    
    # tensorBoard Logger
    writer = SummaryWriter(log_dir=config["training"]["tensorboard_log_dir"])
    
    epochs = config["training"]["epochs"]
    best_loss = float('inf')
    global_step = 0
    
    print("Beginning Training Loop...")
    model.train()
    
    for epoch in range(epochs):
        running_loss = 0.0
        
        for batch_idx, (vis_features, lang_features, labels) in enumerate(dataloader):
            vis_features = vis_features.cuda()
            lang_features = lang_features.cuda()
            labels = labels.cuda()
            
            # forward execution
            optimizer.zero_grad()
            logits = model(vis_features, lang_features)
            loss = criterion(logits, labels)
            
            # optimization step
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            
            # metrics to TensorBoard at step frequency
            writer.add_scalar("Loss/train_step", loss.item(), global_step)
            global_step += 1
            
        epoch_loss = running_loss / len(dataloader)
        writer.add_scaler("Loss/train_epoch", epoch_loss, epochs)
        print(f"Epoch [{epoch+1}/{epochs}] - Loss: {epoch_loss:.4f}")
        
        # Save checkpoints safely based on optimization milestones
        if epoch_loss < best_loss:
            best_loss = epoch_loss
            os.makedirs("./checkpoints", exist_ok=True)
            torch.save(model.state_dict(), config["inference"]["checkpoint_path"])
            
    writer.close()
    print("Traning phase finished execution")
    
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Dual-Stream Material Classification Training Script"
    )
    
    parser.add_argument(
        "--config", 
        type=str, 
        default="config.toml", 
        help="Path to the TOML configuration file containing dataset and model parameters"
    )
    
    args = parser.parse_args()
    
    # Run the training pipeline with the targeted configuration file
    train_pipeline(config_path=args.config)  