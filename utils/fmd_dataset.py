import os
import json
import torch
from torch.utils.data import Dataset
from PIL import Image
import numpy as np
import tomli as tomllib

class FMDDataset(Dataset):
    """
    Dataloader for the Flickr Material Database (FMD) dataset.
    Loads directory paths directly from TOML configuration file:
    - image_dir (e.g. /scratch2/FMD/image)
    - mask_dir  (e.g. /scratch2/FMD/masks)
    """
    def __init__(self, config_path: str, transform=None):
        with open(config_path, "rb") as f:
            data_config = tomllib.load(f)["data"]
            
        self.transform = transform
        self.image_dir = data_config["image_dir"]
        self.mask_dir = data_config["mask_dir"]
        
        # Define the exact 10 classes as per FMD literature
        self.classes = sorted([
            "fabric", "foliage", "glass", "leather", "metal", 
            "paper", "plastic", "stone", "water", "wood"
        ])
        
        # Create a mapping from class name to integer ID
        self.class_to_idx = {cls_name: i for i, cls_name in enumerate(self.classes)}
        
        # Build dataset index
        self.samples = self._build_index()
        
    def _build_index(self):
        samples = []
        for cls_name in self.classes:
            cls_img_dir = os.path.join(self.image_dir, cls_name)
            cls_mask_dir = os.path.join(self.mask_dir, cls_name)
            
            if not os.path.exists(cls_img_dir):
                print(f"Warning: Directory not found -> {cls_img_dir}")
                continue
            
            for img_name in os.listdir(cls_img_dir):
                if not img_name.lower().endswith(('.jpg', '.png', '.jpeg')):
                    continue
                
                img_path = os.path.join(cls_img_dir, img_name)
                mask_path = os.path.join(cls_mask_dir, img_name)
                
                if os.path.exists(mask_path):
                     # Source-image key first, then qualifiers after "__", matching
                     # MaterialDataset so utils.dataset.sample_id_to_group() can
                     # recover the group for either dataset's cache.
                     img_basename = os.path.splitext(img_name)[0]
                     samples.append({
                        "image_path": img_path,
                        "mask_path": mask_path,
                        "label_name": cls_name,
                        "label_idx": self.class_to_idx[cls_name],
                        "sample_id": f"{img_basename}__fmd_{cls_name}"
                     })
        return samples
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        item = self.samples[idx]
        image = Image.open(item["image_path"]).convert("RGB")
        
        # ensure a binary map , L is grayscale
        mask_np = np.array(Image.open(item["mask_path"]).convert("L"))
        
        # anything above 0 is considered an object
        binary_mask_np = (mask_np > 0).astype(np.uint8) * 255
        binary_mask = Image.fromarray(binary_mask_np, mode="L")
        
        if self.transform:
            image = self.transform(image)
        
        return image, binary_mask, item["label_idx"], item["sample_id"]