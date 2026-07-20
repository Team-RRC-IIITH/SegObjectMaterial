import os
import json
from src.language_stream import LanguageStreamExtractor
from src.vision_stream import VisionStreamExtractor
import torch
from torch.utils.data import Dataset
from PIL import Image
import tomli as tomllib

class MaterialDataset(Dataset):
    """
    Handles loading raw images, semantic foreground masks, and material class labels
    for both the DMS Apple Dataset and Custom Datasets.
    """
    def __init__(self, config_path: str, transform=None) -> None:
        with open(config_path, "rb") as f:
            self.config = tomllib.load(f)["data"]
            
        self.transform = transform
        self.dataset_type = self.config["dataset_type"]
        
        with open(self.config["labels_file"], "r") as f:
            # Expected format: [{"image_name": "001.png", "label": 3}, ...]
            self.annotations = json.load(f) 
            
    def __len__(self):
        return len(self.annotations)
    
    def __getitem__(self, idx):
        item = self.annotations[idx]
        img_name = item["image_name"]
        label = item["label"]
        
        # Construct path rules based on dataset standard
        img_path = os.path.join(self.config["image_dir"], img_name)
        
        # Map masks assuming matching file names or explicit extensions
        mask_name = img_name.replace(".jpg", ".png") if self.dataset_type == "apple_dms" else img_name
        mask_path = os.path.join(self.config["mask_dir"], mask_name)
        
        image = Image.open(img_path).convert("RGB")
        
        # Single-channel binary mask
        mask = Image.open(mask_path).convert("L") 
        
        if self.transform:
            image = self.transform(image)
            
        return image, torch.tensor(mask), torch.tensor(label, dtype=torch.long), img_name
    
class SerializedTensorDataset(Dataset):
    """
    Bypasses raw image loading entirely during training loop iterations.
    Loads pre-extracted frozen DINOv2 and CLIP embeddings directly from disk cache.
    """
    def __init__(self, cache_dir: str) -> None:
        self.cache_dir = cache_dir
        
        # Check if the directory even exists
        if not os.path.exists(cache_dir):
            raise FileNotFoundError(f"Cache directory not found at: {os.path.abspath(cache_dir)}")
        
        # Filter files by visual naming tags to count complete pairs
        self.file_basenames = [
            f.replace("_vision.pt", "") 
            for f in os.listdir(cache_dir) 
            if f.endswith("_vision.pt")
        ]
        
        if len(self.file_basenames) == 0:
            raise ValueError(
                f"No serialized tensor features found in '{os.path.abspath(cache_dir)}'. "
                f"Please ensure you run 'run_serialization.py' first to extract your DINOv2 and CLIP features."
            )
        
    def __len__(self):
        return len(self.file_basenames)
    
    def __getitem__(self, idx):
        basename = self.file_basenames[idx]
        
        # Load pre-saved static tensors directly to CPU/GPU memory space
        vis_emb = torch.load(os.path.join(self.cache_dir, f"{basename}_vision.pt"))
        lang_emb = torch.load(os.path.join(self.cache_dir, f"{basename}_language.pt"))
        label = torch.load(os.path.join(self.cache_dir, f"{basename}_label.pt"))
        
        # remove batch singleton dimension often added during extraction [1, Dim] -> [Dim]
        return vis_emb.squeeze(0), lang_emb.sqeeze(0), label
    
def serialize_dataset_feature(raw_dataset, vision_stream, language_stream, output_dir):
    """
    Utility loop to process raw data through frozen foundation models exactly once,
    saving outputs to disk to minimize training epoch overhead.
    """
    os.makedirs(output_dir, exist_ok=True)
    print(f"Beginning dataset feature serialization to {output_dir}...")
    
    for idx in range(len(raw_dataset)):
        image, mask, label, img_name = raw_dataset[idx]
        basename = os.path.splitext(img_name)[0]
        
        # Extract features through our modular architecture components
        vis_feat = vision_stream.extract_features(image, mask=mask)
        lang_feat = language_stream.extract_features(image)
        
        # Save individual item states to disk
        torch.save(vis_feat.cpu(), os.path.join(output_dir, f"{basename}_vision.pt"))
        torch.save(lang_feat.cpu(), os.path.join(output_dir, f"{basename}_language.pt"))
        torch.save(label.cpu(), os.path.join(output_dir, f"{basename}_label.pt"))
        
    print("Serialization processing completed successfully.")