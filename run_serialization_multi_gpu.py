import tomli as tomllib
from utils.dataset import MaterialDataset, serialize_dataset_feature_distributed
from src.vision_stream import VisionStreamExtractor
from src.language_stream import LanguageStreamExtractor
import argparse
import os
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

# the NCCL backend for GPU communication
dist.init_process_group(backend="nccl")
local_rank = int(os.environ["LOCAL_RANK"])
world_size = int(os.environ["WORLD_SIZE"])
torch.cuda.set_device(local_rank)

def custom_collate(batch):
    """
    Prevents PyTorch from attempting to tensor-stack raw PIL images.
    Returns lists of PIL images, masks, labels, and IDs.
    """
    images = [item[0] for item in batch]
    masks = [item[1] for item in batch]
    labels = [item[2] for item in batch]
    sample_ids = [item[3] for item in batch]
    return images, masks, labels, sample_ids

def main():
    parser = argparse.ArgumentParser(
        description="Dual-Stream Feature Serialization Pre-computation Script"
    )
    parser.add_argument(
        "--config", 
        type=str, 
        default="config.toml", 
        help="Path to the TOML configuration file containing dataset and model parameters"
    )
    args = parser.parse_args()

    print(f"[GPU {local_rank}] Loading configuration from: {args.config}")
    
    with open(args.config, "rb") as f:
        config = tomllib.load(f)
        
    # Instantiate dataset WITHOUT transforms so it outputs clean PIL images
    raw_dataset = MaterialDataset(config_path=args.config, transform=None)
    
    # Initialize the DistributedSampler to chunk the dataset
    sampler = DistributedSampler(
        raw_dataset, 
        num_replicas=world_size, 
        rank=local_rank, 
        shuffle=False # Crucial: Keep order deterministic for caching
    )
    
    # Create the DataLoader wrapping the dataset and sampler
    dataloader = DataLoader(
        raw_dataset, 
        batch_size=config["training"]["batch_size"], 
        sampler=sampler, 
        drop_last=False,
        collate_fn=custom_collate 
    )
    
    # Initialize foundation model feature extraction systems
    vision_extractor = VisionStreamExtractor()
    language_extractor = LanguageStreamExtractor()
    
    # Move the internal PyTorch models to the assigned local GPU AND set to eval mode
    if hasattr(vision_extractor, "backbone"):
        vision_extractor.backbone = vision_extractor.backbone.to(local_rank)
        vision_extractor.backbone.eval()

    if hasattr(language_extractor, "clip_text_encoder"):
        language_extractor.clip_text_encoder = language_extractor.clip_text_encoder.to(local_rank)
        language_extractor.clip_text_encoder.eval() 
        
    # Run the offline serialization utility loop, passing the DATALOADER instead of raw_dataset
    serialize_dataset_feature_distributed(
        dataloader=dataloader,
        vision_stream=vision_extractor,
        language_stream=language_extractor,
        output_dir=config["data"]["tensor_cache_dir"]
    )

if __name__ == "__main__":
    main()