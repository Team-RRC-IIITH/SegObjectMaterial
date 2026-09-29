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
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl")
    world_size = dist.get_world_size()
    rank = dist.get_rank()

    parser = argparse.ArgumentParser(
        description="Dual-Stream Feature Serialization Pre-computation Script"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config.toml",
        help="Path to the TOML configuration file containing dataset and model parameters",
    )
    args = parser.parse_args()

    print(f"[GPU {local_rank}] Loading configuration from: {args.config}")

    with open(args.config, "rb") as f:
        config = tomllib.load(f)

    raw_dataset = MaterialDataset(config_path=args.config, transform=None)

    sampler = DistributedSampler(raw_dataset, num_replicas=world_size, rank=rank, shuffle=False)
    sampler.set_epoch(0)

    dataloader = DataLoader(
        raw_dataset,
        # Serialization batch, NOT the training batch -- see utils/serialization_job.py.
        # [training].batch_size is 32 on DMS, which OOMs a 7B VLM on a 24 GiB card.
        batch_size=config["training"].get(
            "serialization_batch_size", config["training"]["batch_size"]
        ),
        sampler=sampler,
        drop_last=False,
        collate_fn=custom_collate,
        num_workers=4,
    )

    # Stagger model loading so ranks don't peak GPU/system memory at the same time.
    language_extractor = None
    for r in range(world_size):
        if local_rank == r:
            language_extractor = LanguageStreamExtractor()
        dist.barrier()

    vision_extractor = None
    for r in range(world_size):
        if local_rank == r:
            vision_extractor = VisionStreamExtractor()
        dist.barrier()

    serialize_dataset_feature_distributed(
        dataloader=dataloader,
        vision_stream=vision_extractor,
        language_stream=language_extractor,
        output_dir=config["data"]["tensor_cache_dir"],
    )

    dist.destroy_process_group()

if __name__ == "__main__":
    main()