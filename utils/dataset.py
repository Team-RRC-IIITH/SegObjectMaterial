import os
import json
from src.language_stream import LanguageStreamExtractor
from src.vision_stream import VisionStreamExtractor
import torch
from torch.utils.data import Dataset
from PIL import Image
import tomli as tomllib
from tqdm import tqdm
import numpy as np

class MaterialDataset(Dataset):
    """
    Handles loading raw images and dense semantic masks. 
    Dynamically converts multi-class DMS masks into isolated binary masks 
    for single-label material classification.
    """
    def __init__(self, config_path: str, transform=None) -> None:
        with open(config_path, "rb") as f:
            self.config = tomllib.load(f)["data"]
            
        self.transform = transform
        self.dataset_type = self.config["dataset_type"]
        self.image_dir = self.config["image_dir"]
        self.mask_dir = self.config["mask_dir"]
        
        # Retrieve the target JSON path from config (or default to labels.json)
        labels_path = self.config.get("labels_file", "labels.json")
        
        # If the user provided a directory instead of a file, append the filename
        if os.path.isdir(labels_path):
            labels_path = os.path.join(labels_path, "labels.json")
            
        # If the json index DOES NOT exist, build it from the PNG
        if not os.path.exists(labels_path): 
            self.annotations = self._build_and_cache_index(labels_path)
        else:
            # If it DOES exist, just load it
            with open(labels_path, "r") as f:
                # Expected format: [{"image_name": "001.png", "label": 3}, ...]
                self.annotations = json.load(f)
                
    def _build_and_cache_index(self, cache_path: str) -> list:
        """
        Scans the mask directory, reads every PNG, and finds all unique 
        materials present in each image to create a flat list of samples.
        """
        print("No JSON index found. Scanning DMS .png masks to build dataset index...")
        annotations = []
        
        image_files = [f for f in os.listdir(self.image_dir) if f.endswith(('.jpg', '.png'))]
        
        for img_name in tqdm(image_files, desc="Indexing images"):
            # Apple DMS masks typically share the image name but use a .png extension
            mask_name = os.path.splitext(img_name)[0] + ".png" if self.dataset_type == "apple_dms" else img_name
            mask_path = os.path.join(self.mask_dir, mask_name)
            
            if os.path.exists(mask_path):
                # open mask and extract unique pixel values (class ids)
                mask_np = np.array(Image.open(mask_path))
                unique_classes = np.unique(mask_np)
                
                for cls_id in unique_classes:
                    # Skip the background/unlabeled class (0 in DMS)
                    if cls_id == 0:
                        continue
                        
                    annotations.append({
                        "image_name": img_name,
                        "mask_name": mask_name,
                        "label": int(cls_id)
                    })
        
        print(f"Index built: Found {len(annotations)} individual material instances.")
        print(f"Caching index to {cache_path} for lightning-fast loading next time...")
        
        # Save the generated index to disk
        os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
        with open(cache_path, "w") as f:
            json.dump(annotations, f)
            
        return annotations
            
    def __len__(self):
        return len(self.annotations)
    
    def __getitem__(self, idx):
        item = self.annotations[idx]
        img_name = item["image_name"]
        mask_name = item["mask_name"]
        target_label = item["label"]
        
        img_path = os.path.join(self.image_dir, img_name)
        mask_path = os.path.join(self.mask_dir, mask_name)
        
        image = Image.open(img_path).convert("RGB")
        mask_full = Image.open(mask_path)
        
        # ISOLATE the specific material instance as a binary mask
        mask_np = np.array(mask_full)
        binary_mask_np = (mask_np == target_label).astype(np.uint8) * 255
        
        # L is grayscale
        binary_mask = Image.fromarray(binary_mask_np, mode="L")
        
        if self.transform:
            image = self.transform(image)
            
        # Create a unique sample ID so serialization doesn't overwrite files 
        # (e.g., "001_class12" instead of just "001")
        basename = os.path.splitext(img_name)[0]
        sample_id = f"{basename}_class{target_label}"
            
        return image, binary_mask, target_label, sample_id
    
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
        return vis_emb.squeeze(0), lang_emb.squeeze(0), label
    
def serialize_dataset_feature(raw_dataset, vision_stream, language_stream, output_dir):
    """
    Utility loop to process raw data through frozen foundation models exactly once,
    saving outputs to disk to minimize training epoch overhead.
    """
    os.makedirs(output_dir, exist_ok=True)
    print(f"Beginning dataset feature serialization to {output_dir}...")
    
    if hasattr(vision_stream, "backbone"): 
        vision_stream.backbone.eval()
    if hasattr(language_stream, "clip_text_encoder"): 
        language_stream.clip_text_encoder.eval()
    
    for idx in range(len(raw_dataset)):
        # raw_dataset now returns the isolated binary PIL image natively
        image, mask_image, label, sample_id = raw_dataset[idx]
        
        vis_path = os.path.join(output_dir, f"{sample_id}_vision.pt")
        lang_path = os.path.join(output_dir, f"{sample_id}_language.pt")
        label_path = os.path.join(output_dir, f"{sample_id}_label.pt")
        
        # If all three tensors already exist, skip the heavy model extraction
        if os.path.exists(vis_path) and os.path.exists(lang_path) and os.path.exists(label_path):
            # Print occasionally to show it is fast-forwarding
            if idx % 5000 == 0:
                print(f"Fast-forwarding... [{idx}/{len(raw_dataset)}] already processed.")
            continue
        
        # Convert the isolated PIL mask into a float tensor [H, W]
        mask_np = np.array(mask_image)
        mask_tensor = torch.from_numpy(mask_np > 0).float()
        
        with torch.no_grad():
            vis_feat = vision_stream.extract_features(image, mask=mask_tensor)
            lang_feat = language_stream.extract_features(image)
        
        # Save individual item states to disk
        torch.save(vis_feat.cpu(), os.path.join(output_dir, f"{sample_id}_vision.pt"))
        torch.save(lang_feat.cpu(), os.path.join(output_dir, f"{sample_id}_language.pt"))
        torch.save(torch.tensor(label, dtype=torch.long), os.path.join(output_dir, f"{sample_id}_label.pt"))
        
        if idx % 100 == 0:
            print(f"Progress: [{idx}/{len(raw_dataset)}] sets serialized.")
            
    print("Pre-computation completed successfully.")