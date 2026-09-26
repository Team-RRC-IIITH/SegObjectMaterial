"""
Pick the vision/language stream pair that matches a checkpoint.

A checkpoint is only meaningful with the streams that produced its training
features, and the two generations here differ in vision width -- DINOv2 ViT-B/14
emits 768, DINOv3 ViT-L/16 emits 1024. Hardcoding one pair in every consumer
script means a 1024-d checkpoint silently gets 768-d inputs and dies in the
fusion head, which is exactly what happened to the point-cloud scripts.

vision_dim is the discriminator: language is 768 in both generations (CLIP
ViT-L/14 text and SigLIP2 base happen to agree), so it cannot tell them apart.
"""

from src.grounding import grounded_material_prompt

BASE_VISION_DIM = 768
LATEST_VISION_DIM = 1024


def build_streams(vision_dim: int, quantized_language: bool = True):
    """
    Instantiate the (vision, language) pair for a given vision width.

    quantized_language only affects the base pair, which has an 8-bit Qwen2.5-VL
    variant used by the scene/point-cloud scripts to leave room for SAM.
    Imports are local so loading one generation never drags in the other's
    dependencies.
    """
    if vision_dim == BASE_VISION_DIM:
        from src.vision_stream import VisionStreamExtractor
        if quantized_language:
            from src.language_stream_quantized import LanguageStreamExtractor
        else:
            from src.language_stream import LanguageStreamExtractor
        kind = "base (DINOv2 ViT-B/14 768 + Qwen2.5-VL/CLIP 768)"

    elif vision_dim == LATEST_VISION_DIM:
        from src.vision_stream_latest_models import VisionStreamExtractor
        from src.language_stream_latest_models import LanguageStreamExtractor
        kind = "latest (DINOv3 ViT-L/16 1024 + Qwen3-VL/SigLIP2 768)"

    else:
        raise ValueError(
            f"No stream pair emits vision_dim={vision_dim}. "
            f"Expected {BASE_VISION_DIM} (DINOv2) or {LATEST_VISION_DIM} (DINOv3)."
        )

    return VisionStreamExtractor(), LanguageStreamExtractor(), kind


def language_features_for_box(language_stream, image, bbox):
    """
    Bbox-grounded language features, for whichever generation is loaded.

    Replaces the per-script `class QwenSceneLanguageStream(LanguageStreamExtractor)`
    subclasses, which bound the base class at import time and so could not be
    pointed at the latest-models stream.
    """
    return language_stream.extract_features(image, prompt=grounded_material_prompt(bbox))
