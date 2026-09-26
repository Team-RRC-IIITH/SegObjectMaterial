"""
Shared object-grounding helpers.

Both streams need to be told *which* object in the frame they are describing:
  - the vision stream crops to the object's bounding box before resizing, so a
    small object in a cluttered scene is not shrunk into a handful of pixels;
  - the language stream injects the bounding box into the VLM prompt, so the
    caption describes that object rather than "the foreground object" (which is
    ambiguous in a cluttered multi-object frame).

Keeping both in one place guarantees the serialization cache and the live
inference/point-cloud paths ground identically -- a mismatch there silently
shifts the feature distribution the classifier was trained on.
"""

import numpy as np
from PIL import Image

# Fraction of the box's own width/height added as context on each side.
DEFAULT_BBOX_PAD_FRAC = 0.15


def mask_to_bbox(mask, fallback_to_full: bool = True):
    """
    Tight bounding box of a binary mask, in the mask's own pixel coordinates.

    Args:
        mask: PIL Image (any mode), np.ndarray, or torch.Tensor of shape [H, W]
              (or [1, H, W]); anything > 0 counts as foreground.
        fallback_to_full: if the mask is empty, return the full extent instead
              of None. An empty mask means a degenerate sample; callers should
              normally skip it, but the full extent keeps the pipeline running.

    Returns:
        (x0, y0, x1, y1) inclusive-exclusive box, or None for an empty mask when
        fallback_to_full is False.
    """
    arr = _as_2d_array(mask)
    ys, xs = np.where(arr > 0)

    if len(xs) == 0:
        if not fallback_to_full:
            return None
        h, w = arr.shape
        return 0, 0, w, h

    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def mask_area(mask) -> int:
    """Foreground pixel count -- used to skip degenerate/empty instances."""
    return int((_as_2d_array(mask) > 0).sum())


def pad_bbox(bbox, width: int, height: int, pad_frac: float = DEFAULT_BBOX_PAD_FRAC):
    """Expand a box by pad_frac of its own size, clamped to the image bounds."""
    x0, y0, x1, y1 = [int(v) for v in bbox]

    pad_x = int(round((x1 - x0) * pad_frac))
    pad_y = int(round((y1 - y0) * pad_frac))

    x0 = max(0, x0 - pad_x)
    y0 = max(0, y0 - pad_y)
    x1 = min(width, x1 + pad_x)
    y1 = min(height, y1 + pad_y)

    # Degenerate boxes fall back to the whole frame rather than crashing the crop
    if x1 <= x0 or y1 <= y0:
        return 0, 0, width, height

    return x0, y0, x1, y1


def crop_image_and_mask(image: Image.Image, mask, bbox, pad_frac: float = DEFAULT_BBOX_PAD_FRAC):
    """
    Crop a PIL image (and its aligned mask) to a padded bounding box.

    The mask is only cropped when it is a PIL image or ndarray -- i.e. when it is
    known to live in the same pixel coordinates as the image. A torch.Tensor mask
    is passed through untouched, because callers such as main.py hand in synthetic
    masks whose resolution does not correspond to the source frame.

    Returns:
        (cropped_image, cropped_mask_or_original)
    """
    width, height = image.size
    box = pad_bbox(bbox, width, height, pad_frac)

    cropped_image = image.crop(box)

    if isinstance(mask, Image.Image):
        return cropped_image, mask.crop(box)
    if isinstance(mask, np.ndarray):
        x0, y0, x1, y1 = box
        return cropped_image, mask[y0:y1, x0:x1]

    return cropped_image, mask


def grounded_material_prompt(bbox) -> str:
    """
    Bbox-conditioned VLM prompt, written to spend tokens on the MATERIAL.

    The earlier phrasing ("Analyze the image. There is a specific object located
    within the bounding box coordinates: [...]. Describe the material composition
    of this specific object.") was measured on 16 real DMS samples and failed
    badly: the VLM restated the coordinates verbatim before saying anything
    useful, every caption ran into the 64-token cap, and only 7/16 named a
    material at all -- several were truncated mid-phrase at "a piece of
    furniture, likely a sofa or armch". Those captions are what the CLIP text
    encoder embeds, so the language stream was largely encoding echoed
    coordinates.

    This phrasing asks for the material directly and forbids repeating the box.
    Same 16 samples: median 7 generated tokens instead of 64, 0/16 echoing the
    box, and answers like "Marble, polished finish." It is also ~2x faster,
    which on a ~900k-sample cache is the difference between ~83 h and ~49 h.

    Surface qualifiers are kept deliberately -- a bare "Leather" is shorter still
    but discards the appearance cues ("polished", "brushed", "woven") that carry
    real signal into the text embedding.

    Single source of truth: the scene/point-cloud scripts import this so live
    inference captions match the cached training captions. Changing the wording
    invalidates an existing tensor cache.
    """
    xmin, ymin, xmax, ymax = [int(v) for v in bbox]
    return (
        f"What material is the object in the region "
        f"[{xmin}, {ymin}, {xmax}, {ymax}] made of? "
        f"Answer with only the material and its surface appearance, "
        f"in under 10 words. Do not repeat the coordinates."
    )


def _as_2d_array(mask) -> np.ndarray:
    """Normalize PIL / ndarray / torch mask inputs to a 2D numpy array."""
    if isinstance(mask, Image.Image):
        arr = np.array(mask)
    elif isinstance(mask, np.ndarray):
        arr = mask
    else:  # torch.Tensor
        arr = mask.detach().cpu().numpy()

    arr = np.squeeze(arr)
    if arr.ndim > 2:
        # e.g. [C, H, W] -> collapse channels, any channel firing counts
        arr = arr.max(axis=0) if arr.shape[0] <= 4 else arr[..., 0]

    return arr
