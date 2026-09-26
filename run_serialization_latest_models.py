"""
Feature serialization for Apple DMS on the LATEST-MODELS pipeline
(DINOv3 ViT-L/16 -> 1024-d vision, Qwen3-VL -> SigLIP2 -> 768-d language).

Pair with config/config.toml, which declares vision_dim=1024 and is what
train_latest_models.py consumes. The base counterpart is run_serialization.py.
"""

from utils.dataset import MaterialDataset
from utils.serialization_job import run_serialization_job
from src.vision_stream_latest_models import VisionStreamExtractor
from src.language_stream_latest_models import LanguageStreamExtractor

if __name__ == "__main__":
    run_serialization_job(
        description="Apple DMS feature serialization -- DINOv3 + Qwen3-VL/SigLIP2",
        default_config="config/config.toml",
        dataset_cls=MaterialDataset,
        vision_cls=VisionStreamExtractor,
        language_cls=LanguageStreamExtractor,
        expected_vision_dim=1024,
        expected_language_dim=768,
    )
