"""
Feature serialization for FMD on the LATEST-MODELS pipeline
(DINOv3 ViT-L/16 -> 1024-d vision, Qwen3-VL -> SigLIP2 -> 768-d language).

Counterpart of run_serialization_FMD.py, which caches FMD on the BASE pipeline
(DINOv2 768 + CLIP 768). The two caches are not interchangeable -- they differ in
vision width -- so they are written to separate directories and paired with
separate configs.

    pixi run python run_serialization_FMD_latest_models.py \
        --config config/fmd_config_latest_models.toml
"""

from utils.fmd_dataset import FMDDataset
from utils.serialization_job import run_serialization_job
from src.vision_stream_latest_models import VisionStreamExtractor
from src.language_stream_latest_models import LanguageStreamExtractor

if __name__ == "__main__":
    run_serialization_job(
        description="FMD feature serialization -- DINOv3 + Qwen3-VL/SigLIP2",
        default_config="config/fmd_config_latest_models.toml",
        dataset_cls=FMDDataset,
        vision_cls=VisionStreamExtractor,
        language_cls=LanguageStreamExtractor,
        expected_vision_dim=1024,   # DINOv3 ViT-L/16 CLS token
        expected_language_dim=768,  # SigLIP2 base text embedding
    )
