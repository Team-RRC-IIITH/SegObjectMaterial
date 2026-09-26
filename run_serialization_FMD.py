import tomli as tomllib
from utils.dataset import serialize_dataset_feature
from utils.fmd_dataset import FMDDataset
from src.vision_stream import VisionStreamExtractor
from src.language_stream import LanguageStreamExtractor
import argparse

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

    print(f"Loading configuration from: {args.config}")
    
    with open(args.config, "rb") as f:
        config = tomllib.load(f)
        
    # Instantiate dataset WITHOUT transforms so it outputs clean PIL images
    raw_dataset = FMDDataset(config_path=args.config, transform=None)
    
    # Initialize foundation model feature extraction systems
    vision_stream = VisionStreamExtractor()
    language_stream = LanguageStreamExtractor()
    
    # Run the offline serialization utility loop
    serialize_dataset_feature(
        raw_dataset=raw_dataset,
        vision_stream=vision_stream,
        language_stream=language_stream,
        output_dir=config["data"]["tensor_cache_dir"],
        batch_size=config["training"].get(
            "serialization_batch_size", config["training"]["batch_size"]
        ),
    )

if __name__ == "__main__":
    main()