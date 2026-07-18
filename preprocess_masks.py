import os
import glob
from FunSegGraph.GroundingDINO.groundingdino.models import GroundingDINO
import cv2
import torch
import numpy as np
from PIL import Image
from tqdm import tqdm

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
        