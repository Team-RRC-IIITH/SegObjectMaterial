import argparse
import torch
import numpy as np
from PIL import Image
import os
import sys
import tomli as tomllib
import cv2
import json
import matplotlib.cm as cm

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.vision_stream import VisionStreamExtractor
from src.language_stream_quantized import LanguageStreamExtractor
from src.fusion_classifier import MaterialClassificationHead

# Official GroundingDINO Imports
from groundingdino.util.inference import load_model as load_gdino_model, predict as gdino_predict, load_image

# Official Segment Anything Imports
from segment_anything import sam_model_registry, SamPredictor

class QwenSceneLanguageStream(LanguageStreamExtractor):
    """
    Extends the base LanguageStreamExtractor to support bounding box 
    visual prompting for cluttered multi-object scenes.
    """
    def extract_features_with_box(self, image: Image.Image, bbox: list) -> torch.Tensor:
        xmin, ymin, xmax, ymax = [int(v) for v in bbox]
        
        # Formulate a geometric prompt for Qwen2.5-VL
        prompt = (
            f"Analyze the image. There is a specific object located within the bounding box "
            f"coordinates: [xmin: {xmin}, ymin: {ymin}, xmax: {xmax}, ymax: {ymax}]. "
            f"Describe the material composition of this specific object."
        )
        
        return super().extract_features(image, prompt=prompt)
    
class SceneMaterialPerception:
    def __init__(self, config_path: str, ckpt_path: str, classes_path: str, gdino_config: str, gdino_weights: str, sam_weights: str, sam_type: str = "vit_h"):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        with open(config_path, "rb") as f:
            self.config = tomllib.load(f)
            
        # Use the dynamic argument instead of the hardcoded path
        with open(classes_path, "r") as f:
            self.class_names = json.load(f)["names"]   
            
        self.num_classes = self.config["model"]["num_classes"]
        
        print("Initializing Dual-Stream Modules")
        self.vision_stream = VisionStreamExtractor()
        self.language_stream = QwenSceneLanguageStream()
        
        self.fusion_head = MaterialClassificationHead(
            vision_dim = self.config["model"]["vision_dim"],
            language_dim = self.config["model"]["language_dim"],
            num_classes = self.num_classes
        ).to(self.device)
        
        self.fusion_head.load_state_dict(torch.load(ckpt_path, map_location=self.device))
        self.fusion_head.eval()
        
        print("Loading groundingDINO")
        self.gdino = load_gdino_model(gdino_config, gdino_weights)
        
        print("Loading SAM")
        sam = sam_model_registry[sam_type](checkpoint=sam_weights)
        sam.to(device=self.device)
        self.sam_predictor = SamPredictor(sam)
        
    def detect_and_segment(self, image_path: str, text_prompt: str, box_thresh: float, text_thresh: float):
        """
        Executes zero-shot detection using GroundingDINO and generates precise masks via SAM.
        """
        # GroundingDINO's load_image returns both the raw RGB numpy array (image_source) and the transformed tensor
        image_source, image_tensor = load_image(image_path)
        
        print(f"Running GroundingDINO with prompt: '{text_prompt}'...")
        with torch.no_grad():
            boxes, logits, phrases = gdino_predict(
                model=self.gdino, 
                image=image_tensor, 
                caption=text_prompt, 
                box_threshold=box_thresh, 
                text_threshold=text_thresh
            )
        
        if len(boxes) == 0:
            print("No objects detected by GroundingDINO")
            return [], [], image_source
        
        h, w, _ = image_source.shape
        
        # Convert GroundingDINO normalized cxcywh to absolute xyxy for SAM and Qwen
        cxcywh = boxes * torch.Tensor([w, h, w, h])
        boxes_absolute = torch.empty_like(cxcywh)
        boxes_absolute[:, 0] = cxcywh[:, 0] - cxcywh[:, 2] / 2  # xmin
        boxes_absolute[:, 1] = cxcywh[:, 1] - cxcywh[:, 3] / 2  # ymin
        boxes_absolute[:, 2] = cxcywh[:, 0] + cxcywh[:, 2] / 2  # xmax
        boxes_absolute[:, 3] = cxcywh[:, 1] + cxcywh[:, 3] / 2  # ymax
        
        print(f"Detected {len(boxes_absolute)} objects. Running SAM...")
        self.sam_predictor.set_image(image_source)
        
        masks = []
        final_boxes = []
        
        with torch.no_grad():
            self.sam_predictor.set_image(image_source)
            
            for box in boxes_absolute:
                box_np = box.cpu().numpy()
                final_boxes.append(box_np.tolist())
                
                # Predict isolated mask using SAM
                mask, _, _ = self.sam_predictor.predict(
                    box=box_np, 
                    multimask_output=False
                )
                
                mask_np = (mask[0] * 255).astype(np.uint8)
                masks.append(Image.fromarray(mask_np, mode="L"))
                
        # Clear SAM intermediate activations from VRAM before returning
        torch.cuda.empty_cache()
            
        return final_boxes, masks, image_source
    
    def get_color(self, class_idx: int) -> tuple:
        """
        Generates a distinct, vibrant BGR color for each material class index
        using matplotlib's 'tab20' colormap.
        """
        cmap = cm.get_cmap('tab20')
        # Get RGBA float values from colormap and convert to BGR uint8
        rgba = cmap(class_idx % 20)
        bgr = (int(rgba[2] * 255), int(rgba[1] * 255), int(rgba[0] * 255))
        return bgr
    
    def visualize_and_save(self, image_source: np.ndarray, object_results: list, masks: list, output_path: str):
        # Convert RGB numpy array (from GroundingDINO) to BGR for OpenCV
        annotated_img = cv2.cvtColor(image_source, cv2.COLOR_RGB2BGR)
        
        # Create an overlay layer for transparent mask blending
        mask_overlay = annotated_img.copy()
        
        for idx, obj in enumerate(object_results):
            box = obj["box"]
            class_idx = obj["class_idx"]
            
            # Fetch material class name and assigned distinct color
            material_name = self.class_names[class_idx]
            color = self.get_color(class_idx)  # Unique color per material class
            
            x1, y1, x2, y2 = [int(v) for v in box]
            
            # 1. Colorize SAM Mask on the overlay layer
            mask_np = np.array(masks[idx])
            mask_overlay[mask_np > 0] = color
            
            # 2. Draw Bounding Box (Line thickness = 2)
            cv2.rectangle(annotated_img, (x1, y1), (x2, y2), color, 2)
            
            # 3. Draw Floating Text Label with Solid Background
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.55
            thickness = 1
            
            # Label string includes material name (and optionally instance number)
            label_text = f"{material_name}"
            
            (text_w, text_h), baseline = cv2.getTextSize(label_text, font, font_scale, thickness)
            
            # Position text box slightly above the top-left corner of the bounding box
            label_y1 = max(y1 - text_h - 8, 0)
            label_y2 = max(y1, text_h + 8)
            
            # Solid color background block matching the material color
            cv2.rectangle(annotated_img, (x1, label_y1), (x1 + text_w + 8, label_y2), color, -1)
            
            # High-contrast text (White text with thin black outline for visibility)
            text_pos = (x1 + 4, label_y2 - 4)
            cv2.putText(annotated_img, label_text, text_pos, font, font_scale, (0, 0, 0), thickness + 2, cv2.LINE_AA)  # Black outline
            cv2.putText(annotated_img, label_text, text_pos, font, font_scale, (255, 255, 255), thickness, cv2.LINE_AA) # White text

        # Alpha-blend the mask overlay (0.4 opacity for mask, 0.6 for original image)
        alpha = 0.4
        cv2.addWeighted(mask_overlay, alpha, annotated_img, 1 - alpha, 0, annotated_img)
        
        # Save output image
        cv2.imwrite(output_path, annotated_img)
        print(f"\nSaved multi-color annotated visualization to: {output_path}")
    
    def process_scene(self, image_path: str, text_prompt: str, box_thresh: float, text_thresh: float, output_path: str):
        print(f"\n--- Processing Scene: {image_path} ---")
        
        boxes, masks, image_source = self.detect_and_segment(image_path, text_prompt, box_thresh, text_thresh)
        if not boxes:
            return []
        
        print("Releasing GroundingDINO and SAM from VRAM...")
        self.gdino.to("cpu")
        self.sam_predictor.model.to("cpu")
        
        torch.cuda.empty_cache()
        
        image_pil = Image.fromarray(image_source)
        object_results = []
        
        print("Running Dual-Stream Feature Extraction and Classification...")
        with torch.no_grad():
            for i in range(len(boxes)):
                box = boxes[i]
                mask = masks[i]
                
                # vision stream: uses the binary mask for background blackout
                vis_feat = self.vision_stream.extract_features(image_pil, mask=mask).to(self.device)
                
                # language stream: uses the bounding box to geometrically ground the text propmt
                lang_feat = self.language_stream.extract_features_with_box(image_pil, bbox=box).to(self.device)
                
                # fusion and classification
                logits = self.fusion_head(vis_feat, lang_feat)
                predicted_class_idx = torch.argmax(logits, dim=-1).item()
                
                object_results.append({
                    "box": box,
                    "class_idx": predicted_class_idx   
                })
                print(f"  -> Object {i+1} at [x1:{int(box[0])}, y1:{int(box[1])}, x2:{int(box[2])}, y2:{int(box[3])}] | Classified Material ID: {predicted_class_idx}")
        
        self.gdino.to(self.device)
        self.sam_predictor.model.to(self.device)
        self.visualize_and_save(image_source, object_results, masks, output_path)        
        return object_results
                
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Zero-Shot Scene Material Perception via GroundingDINO, SAM, and Dual-Stream Fusion.")
    
    # Core Pipeline Configurations
    parser.add_argument("--config", type=str, default="../config/config.toml", help="Path to your pipeline configuration.")
    parser.add_argument("--ckpt", type=str, required=True, help="Path to your trained MaterialClassificationHead weights.")
    parser.add_argument("--classes", type=str, default="../material_classes.json", help="Path to the material_classes.json file.")
    
    # Grounding Models Configurations
    parser.add_argument("--gdino_config", type=str, required=True, help="Path to GroundingDINO configuration file (.py).")
    parser.add_argument("--gdino_weights", type=str, required=True, help="Path to GroundingDINO weights (.pth).")
    parser.add_argument("--sam_weights", type=str, required=True, help="Path to SAM weights (.pth).")
    parser.add_argument("--sam_type", type=str, default="vit_h", choices=["vit_h", "vit_l", "vit_b"], help="Model type of SAM.")
    
    # Scene Specific Inputs
    parser.add_argument("--image", type=str, required=True, help="Path to the scene image to process.")
    parser.add_argument("--prompt", type=str, default="all physical objects", help="Text prompt for GroundingDINO.")
    parser.add_argument("--box_thresh", type=float, default=0.3, help="Bounding box confidence threshold.")
    parser.add_argument("--text_thresh", type=float, default=0.25, help="Text matching confidence threshold.")
    parser.add_argument("--output", type=str, default="annotated_scene.jpg", help="Path to save the output visualization.")
    
    args = parser.parse_args()
    
    pipeline = SceneMaterialPerception(
        config_path=args.config,
        ckpt_path=args.ckpt,
        classes_path=args.classes,
        gdino_config=args.gdino_config,
        gdino_weights=args.gdino_weights,
        sam_weights=args.sam_weights,
        sam_type=args.sam_type
    )
    
    results = pipeline.process_scene(
        image_path=args.image,
        text_prompt=args.prompt,
        box_thresh=args.box_thresh,
        text_thresh=args.text_thresh,
        output_path=args.output
    )