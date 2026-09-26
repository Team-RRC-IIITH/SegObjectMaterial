"""
Feature serialization for FMD on the BASE pipeline
(DINOv2 ViT-B/14 -> 768-d vision, Qwen2.5-VL -> CLIP -> 768-d language).

Pair with config/fmd_config.toml. The latest-models counterpart is
run_serialization_FMD_latest_models.py.
"""

from utils.fmd_dataset import FMDDataset
from utils.serialization_job import run_serialization_job
from src.vision_stream import VisionStreamExtractor
from src.language_stream import LanguageStreamExtractor

if __name__ == "__main__":
    run_serialization_job(
        description="FMD feature serialization -- DINOv2 + Qwen2.5-VL/CLIP",
        default_config="config/fmd_config.toml",
        dataset_cls=FMDDataset,
        vision_cls=VisionStreamExtractor,
        language_cls=LanguageStreamExtractor,
        expected_vision_dim=768,
        expected_language_dim=768,
    )
