import os
import glob
from FunSegGraph.GroundingDINO.groundingdino.models import GroundingDINO
import cv2
import torch
import numpy as np
from PIL import Image
from tqdm import tqdm
import argparse

# Grounding DINO and SAM official imports
from groundingdino.util.inference import Model as GroundingDINOModel
from segment_anything import sam_model_registry, SamPredictor

class GroundedSAMPreprocessor:
    """
    Offline preprocessing pipeline that takes an image directory, 
    prompts Grounding DINO for an object bounding box, 
    and uses SAM to generate a binary mask.
    """
    def __init__(
      self, 
      gdino_config_path: str, 
      gdino_weights_path: str, 
      sam_weights_path: str, 
      sam_type: str = "vit_h",
      device: str = "cuda"  
    ):
        self.device = device
        
        print("Loading Grounding DINO")
        self.grounding_dino = GroundingDINO(
            model_config_path=gdino_config_path,
            model_checkpoint_path=gdino_weights_path,
            device=self.device
        )
        
        print(f"Loading Segment Anything Model ({sam_type})...")
        sam = sam_model_registry[sam_type](checkpoint=sam_weights_path)
        sam.to(device=self.device)
        self.sam_predictor = SamPredictor(sam)
        
    def generate_binary_mask(self, 
                             image_path: str, 
                             text_prompt: str, 
                             box_threshold: float = 0.3, 
                             text_threshold: float = 0.25) -> np.ndarray:
        """
        Processes a single image and returns a binary numpy array mask (255 for foreground, 
        0 for background).
        """
        
        image_cv2 = cv2.imread(image_path)
        image_cv2 = cv2.cvtColor(image_cv2, cv2.COLOR_BGR2RGB)
        
        # Returns boxes in [cx, cy, w, h] normalized format
        boxes, logits, phrases = self.grounding_dino.predict_with_classes(
            image=image_cv2,
            classes=[text_prompt],
            box_threshold=box_threshold,
            text_threshold=text_threshold
        )
        
        if len(boxes) == 0:
            # if no objects in found, return blank mask 
            return np.zeros(image_cv2.shape[:2], dtype=np.uint8)
        
        # take the box with the highest confidence
        highest_conf_idx = logits.argmax().item()
        best_box = boxes[highest_conf_idx]
        
        # convert normalized [cx, cy, w, h] to absolute [x_min, y_min, x_max, y_max]
        h, w, _ = image_cv2.shape
        best_box = best_box.numpy() * np.array([w, h, w, h])
        cx, cy, bw, bh = best_box
        sam_box = np.array([cx - bw/2, cy - bh/2, cx + bw/2, cy + bh/2])
        
        # predict mask via SAM
        self.sam_predictor.set_image(image_cv2)
        masks, _, _ = self.sam_predictor.predict(
            box = sam_box,
            multimask_output=False # We only want the best single mask
        )
        
        # format binary mask
        binary_mask = (masks[0] * 255).astype(np.uint8)
        return binary_mask
 
    def process_dataset(self, input_dir: str, output_dir: str, text_prompt: str = "foreground object"):
        """
        Iterates over the dataset, generates masks, and saves them to disk.
        """
        os.makedirs(output_dir, exist_ok=True)
        
        # Grab all JPG files in the target directory
        image_paths = glob.glob(os.path.join(input_dir, "*.jpg"))
        
        print(f"Found {len(image_paths)} images. Starting extraction...")
        
        for img_path in tqdm(image_paths, desc="Generating Masks"):
            filename = os.path.basename(img_path)
            mask_filename = filename.replace(".jpg", ".png")
            mask_output_path = os.path.join(output_dir, mask_filename)
            
            # Skip if already processed
            if os.path.exists(mask_output_path):
                continue
            
            # generate and save mask
            binary_mask = self.generate_binary_mask(img_path, text_prompt)
            Image.fromarray(binary_mask).save(mask_output_path)
            
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Grounded-SAM Offline Mask Preprocessing Script"
    )
    
    # Define required directory paths
    parser.add_argument(
        "--image_dir", 
        type=str, 
        required=True, 
        help="Path to the directory containing raw JPG images"
    )
    parser.add_argument(
        "--output_dir", 
        type=str, 
        required=True, 
        help="Path to the directory where generated PNG masks will be stored"
    )
    
    # Define model asset paths
    parser.add_argument(
        "--gdino_config", 
        type=str, 
        default="groundingdino/config/GroundingDINO_SwinT_OGC.py", 
        help="Path to GroundingDINO configuration file"
    )
    parser.add_argument(
        "--gdino_weights", 
        type=str, 
        default="groundingdino_swint_ogc.pth", 
        help="Path to GroundingDINO checkpoint file"
    )
    parser.add_argument(
        "--sam_weights", 
        type=str, 
        default="sam_vit_h_4b8939.pth", 
        help="Path to Segment Anything Model checkpoint file"
    )
    
    # Tuning configurations
    parser.add_argument(
        "--prompt", 
        type=str, 
        default="object", 
        help="Text prompt text for Grounding DINO to segment"
    )
    
    args = parser.parse_args()

    # Initialize Preprocessor using parsed arguments
    preprocessor = GroundedSAMPreprocessor(
        gdino_config_path=args.gdino_config,
        gdino_weights_path=args.gdino_weights,
        sam_weights_path=args.sam_weights,
        sam_type="vit_h"
    )
    
    # Execute batch process
    preprocessor.process_dataset(
        input_dir=args.image_dir, 
        output_dir=args.output_dir, 
        text_prompt=args.prompt
    )       