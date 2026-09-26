import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from src.interfaces import FeatureExtractor
from src.grounding import DEFAULT_BBOX_PAD_FRAC, crop_image_and_mask
import torchvision
from torchvision.transforms import v2
import numpy as np
import os
from transformers import AutoModel

def make_transform(resize_size: int = 256):
    """
    Standard ImageNet evaluation transform as specified for DINOv3 LVD-1689M weights.
    """
    to_tensor = v2.ToImage()
    resize = v2.Resize((resize_size, resize_size), antialias=True)
    to_float = v2.ToDtype(torch.float32, scale=True)
    normalize = v2.Normalize(
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
    )
    return v2.Compose([to_tensor, resize, to_float, normalize])

class VisionStreamExtractor(FeatureExtractor):
    def __init__(
        self,
        model_name="facebook/dinov3-vitl16-pretrain-lvd1689m",
        bbox_pad_frac: float = DEFAULT_BBOX_PAD_FRAC,
    ):
        # Context padding used when extract_features() is given bounding boxes
        self.bbox_pad_frac = bbox_pad_frac

        # Fetch the assigned GPU rank for distributed caching
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        self.device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
        
        print(f"[GPU {local_rank}] Loading Vision Backbone: {model_name}")
        
        # Initialize the manual torchvision transform
        self.transform = make_transform(resize_size=256)
        
        # Override with local_rank device_map to prevent OOM in torchrun
        try:
            self.backbone = AutoModel.from_pretrained(
                model_name,
                device_map={"": local_rank}
            )
        except (ValueError, KeyError) as e:
            # transformers 4.49.0 (pinned in pixi.toml) has no dinov3 architecture
            import transformers
            raise ImportError(
                f"Could not load '{model_name}' with transformers "
                f"{transformers.__version__}: {e}\n"
                f"DINOv3 needs transformers >= 4.56. Either upgrade deliberately "
                f"(shared env -- get sign-off first):\n"
                f"    pixi add \"transformers>=4.57\"\n"
                f"or use the base DINOv2 pipeline, which works on the current env:\n"
                f"    src/vision_stream.py + run_serialization.py "
                f"--config config/config_dinov2_clip.toml"
            ) from e

        self.backbone.eval()
            
    def extract_features(self, images, mask: torch.Tensor = None, bbox=None) -> torch.Tensor:
        """
        Extracts dense visual embeddings for a batch of PIL images and corresponding masks.

        Args:
            images: A single PIL Image or a list of PIL Images [B].
            mask: A FloatTensor mask [B, H, W] or [B, 1, H, W].
            bbox: Optional (x0, y0, x1, y1) box, or a list of B boxes. When given,
                each image (and its PIL/ndarray mask) is cropped to that box plus
                self.bbox_pad_frac context BEFORE the resize. Omitting bbox
                preserves the original full-frame behaviour exactly.
        """

        # Normalize input to always be a list of PIL Images
        if not isinstance(images, list):
            images = [images]

        if mask is not None and not isinstance(mask, list):
            mask = [mask]

        # Crop to the object before resizing, when boxes are supplied
        if bbox is not None:
            boxes = bbox if isinstance(bbox[0], (list, tuple, np.ndarray)) else [bbox]
            if len(boxes) != len(images):
                raise ValueError(
                    f"Received {len(boxes)} bounding boxes for {len(images)} images."
                )

            cropped_images = []
            cropped_masks = [] if mask is not None else None

            for i, img in enumerate(images):
                m = mask[i] if mask is not None else None
                crop_img, crop_mask = crop_image_and_mask(img, m, boxes[i], self.bbox_pad_frac)
                cropped_images.append(crop_img)
                if mask is not None:
                    cropped_masks.append(crop_mask)

            images = cropped_images
            if mask is not None:
                mask = cropped_masks

        # Apply torchvision transforms to each image and stack into batch: [B, 3, H, W]
        tensor_imgs = torch.stack([self.transform(img) for img in images]).to(self.device)
        
        # Ensure mask is structured as [1, 1, H, W] for interpolation
        if mask is not None:
            if not isinstance(mask, list):
                mask = [mask]

            target_size = tensor_imgs.shape[-2:]  # (H_target, W_target)
            processed_masks = []

            for m in mask:
                if isinstance(m, torch.Tensor):
                    m_tensor = m.float()
                else:  # PIL Image or np.ndarray
                    m_tensor = torch.from_numpy(np.array(m) > 0).float()

                # Add batch and channel dims for interpolation: [1, 1, H, W]
                if m_tensor.dim() == 2:
                    m_tensor = m_tensor.unsqueeze(0).unsqueeze(0)
                elif m_tensor.dim() == 3:
                    m_tensor = m_tensor.unsqueeze(0)

                # Resize mask to match DINO's transformed resolution
                m_resized = F.interpolate(m_tensor, size=target_size, mode="nearest")
                processed_masks.append(m_resized.squeeze(0))  # [1, H_target, W_target]

            # Stack into a unified batch tensor: [B, 1, H_target, W_target]
            mask_batch = torch.stack(processed_masks).to(self.device)

            # Apply background blackout
            tensor_imgs = tensor_imgs * mask_batch
        
        with torch.no_grad():
            # # Extract features from DINOv3
            # # DINOv3 returns patch tokens or global cls token depending on method called
            # features = self.backbone(tensor_imgs)
            # if hasattr(features, "last_hidden_state"):
            #     features = features.last_hidden_state
            # elif isinstance(features, dict) and "last_hidden_state" in features:
            #     features = features["last_hidden_state"]
            
            outputs = self.backbone(tensor_imgs)
            if hasattr(outputs, "last_hidden_state"):
                # Extract CLS token [Batch, Vision_Dim]
                features = outputs.last_hidden_state[:, 0]
            elif hasattr(outputs, "pooler_output") and outputs.pooler_output is not None:
                features = outputs.pooler_output
            else:
                features = outputs[:, 0]

        # Shape returned is now: [Batch, Vision_Dim]
        return features