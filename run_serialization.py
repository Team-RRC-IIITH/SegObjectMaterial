"""
Feature serialization for Apple DMS on the BASE pipeline
(DINOv2 ViT-B/14 -> 768-d vision, Qwen2.5-VL -> CLIP -> 768-d language).

Pair with config/config_dinov2_clip.toml. The latest-models counterpart is
run_serialization_latest_models.py.
"""

from utils.dataset import MaterialDataset
from utils.serialization_job import run_serialization_job
from src.vision_stream import VisionStreamExtractor
from src.language_stream import LanguageStreamExtractor

if __name__ == "__main__":
    run_serialization_job(
        description="Apple DMS feature serialization -- DINOv2 + Qwen2.5-VL/CLIP",
        default_config="config/config_dinov2_clip.toml",
        dataset_cls=MaterialDataset,
        vision_cls=VisionStreamExtractor,
        language_cls=LanguageStreamExtractor,
        expected_vision_dim=768,    # DINOv2 ViT-B/14 CLS token
        expected_language_dim=768,  # CLIP ViT-L/14 text pooler_output
    )
