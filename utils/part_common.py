"""
Shared part-level pipeline: SAM 3 part masks -> material per part.

Both utils/part_material_image.py (2D) and utils/part_material_pointcloud.py (3D)
import from here so the part extraction and classification stay identical; this
repo has repeatedly been bitten by the same logic drifting across copies.

Two things about SAM 3 that are easy to get wrong:

  * It takes ONE concept per call. The dot-separated multi-concept string that
    GroundingDINO accepts ("handle. cap. lid.") returns ZERO detections.
  * It segments a concept across the WHOLE image, so in a cluttered bin "cap"
    also fires on every neighbouring object. Masks must be intersected with the
    target object's mask or parts get attributed to the wrong item.

Memory: SAM 3 is ~3.4 GB, the DINOv3 + Qwen3-VL + SigLIP2 stack is ~18 GB.
Run them in sequence and free SAM 3 in between (see free_model) rather than
holding both, which does not fit beside another user's job on a 24 GB card.
"""

import gc
import json

import numpy as np
import torch
from PIL import Image

DEFAULT_CONCEPTS = ["handle", "cap", "lid", "spout", "blade",
                    "button", "metal part", "plastic part"]

# A mask must be mostly ON the target object, and be a PART of it -- not a
# speck, and not the whole object relabelled.
ON_OBJECT_MIN = 0.70
PART_FRAC_MIN, PART_FRAC_MAX = 0.03, 0.70
DEDUPE_IOU = 0.60


def release_cuda_memory():
    """
    Reclaim VRAM after the CALLER has dropped every reference to a model.

    Deliberately takes no argument. The previous `free_model(model)` could not
    work: `del model` inside a function only unbinds the parameter name, while
    the caller's own variable keeps the object alive. That silently held 4.95 GB
    of SAM 3 and OOM'd the material stage. Set your references to None first,
    THEN call this.
    """
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def load_sam3(device=None):
    """Load SAM 3 once; object detection and part detection can share it."""
    from transformers import Sam3Model, Sam3Processor
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    processor = Sam3Processor.from_pretrained("facebook/sam3")
    sam = Sam3Model.from_pretrained("facebook/sam3").to(device).eval()
    return processor, sam, device


def _sam3_masks(processor, sam, device, image, concept, threshold):
    """All masks for one concept, at the image's own resolution."""
    w, h = image.size
    inputs = processor(images=image, text=concept, return_tensors="pt").to(device)
    with torch.no_grad():
        res = sam(**inputs)
    r = processor.post_process_instance_segmentation(
        res, threshold=threshold, mask_threshold=0.5, target_sizes=[(h, w)])[0]
    return [(float(s), m.cpu().numpy().astype(bool))
            for s, m in zip(r["scores"].tolist(), r["masks"])]


def detect_objects_sam3(rgb, prompt="item", threshold=0.50, min_area=2000,
                        max_area_frac=0.15, models=None, verbose=True):
    """
    Object masks from SAM 3, as a drop-in replacement for the GT masks.

    Returns the same [(name, bool HxW)] shape as load_frame_objects, so the rest
    of the pipeline is unchanged -- which means it also runs on scenes that have
    no ground-truth annotation at all.

    max_area_frac exists because SAM 3 will happily return the CONTAINER as an
    item: on scene 000000 the prompt "item" covered 48% of the frame, one mask
    being the whole tote. Real GC6D objects are ~1% of the frame each, so a 15%
    ceiling drops the bin and keeps every object.

    Prompt matters more than you would expect. Measured on scene 000000 at
    threshold 0.5: "objects" -> 0 masks (its best score is 0.490, just under the
    bar), "object" -> 4, while "item" -> 17 and "grocery item" -> 16 against 16
    GT objects. Prefer a concrete singular noun.
    """
    processor, sam, device = models or load_sam3()
    W, H = rgb.size
    found = _sam3_masks(processor, sam, device, rgb, prompt, threshold)

    objs, dropped_big, dropped_small = [], 0, 0
    for score, m in sorted(found, key=lambda t: -t[0]):
        a = int(m.sum())
        if a < min_area:
            dropped_small += 1; continue
        if a / (W * H) > max_area_frac:
            dropped_big += 1; continue          # the bin, not an object
        objs.append((f"sam3_{len(objs):03d}", m))
    if verbose:
        print(f"[objects] SAM 3 '{prompt}': {len(found)} masks -> {len(objs)} objects "
              f"({dropped_big} too large, {dropped_small} too small)", flush=True)
    return objs


def extract_part_masks(rgb, object_masks, concepts=None, score_threshold=0.50,
                       max_parts_per_object=5, device=None, verbose=True,
                       models=None, keep_loaded=False):
    """
    SAM 3 part masks for each object, in FULL-FRAME coordinates.

    object_masks: list of (name, bool HxW array) for the frame's objects.
    Returns list of dicts: name, concept, score, frac, mask (full-frame bool).
    """
    concepts = concepts or DEFAULT_CONCEPTS
    processor, sam, device = models or load_sam3(device)
    if verbose:
        print(f"[parts] SAM 3 on {device}, {len(concepts)} concepts "
              f"x {len(object_masks)} objects", flush=True)

    W, H = rgb.size
    out = []

    for name, gt in object_masks:
        ys, xs = np.where(gt)
        if len(ys) == 0:
            continue
        # Crop to a padded box: SAM 3 resizes its input, so a full 1920x1080
        # frame would shrink a 120 px part past the point of detection.
        pw, ph = int((xs.max() - xs.min()) * 0.2), int((ys.max() - ys.min()) * 0.2)
        bx0, by0 = max(0, xs.min() - pw), max(0, ys.min() - ph)
        bx1, by1 = min(W, xs.max() + pw), min(H, ys.max() + ph)
        crop = rgb.crop((bx0, by0, bx1, by1))
        cw, ch = crop.size
        gt_crop = gt[by0:by1, bx0:bx1]

        found = []
        for concept in concepts:
            inputs = processor(images=crop, text=concept, return_tensors="pt").to(device)
            with torch.no_grad():
                res = sam(**inputs)
            r = processor.post_process_instance_segmentation(
                res, threshold=score_threshold, mask_threshold=0.5,
                target_sizes=[(ch, cw)])[0]

            for score, mk in zip(r["scores"].tolist(), r["masks"]):
                m = mk.cpu().numpy().astype(bool)
                if m.sum() == 0:
                    continue
                inter = (m & gt_crop).sum()
                if inter / m.sum() < ON_OBJECT_MIN:
                    continue                      # belongs to a neighbour
                frac = inter / max(gt_crop.sum(), 1)
                if not (PART_FRAC_MIN <= frac <= PART_FRAC_MAX):
                    continue                      # speck, or the whole object
                found.append(dict(concept=concept, score=float(score),
                                  frac=float(frac), crop_mask=(m & gt_crop)))

        found.sort(key=lambda d: -d["score"])
        kept = []
        for d in found:
            if all((d["crop_mask"] & k["crop_mask"]).sum()
                   / max((d["crop_mask"] | k["crop_mask"]).sum(), 1) < DEDUPE_IOU
                   for k in kept):
                kept.append(d)
        kept = kept[:max_parts_per_object]

        for d in kept:
            full = np.zeros((H, W), bool)
            full[by0:by1, bx0:bx1] = d["crop_mask"]
            out.append(dict(name=name, concept=d["concept"], score=d["score"],
                            frac=d["frac"], mask=full))
        if verbose:
            print(f"  {name}: {len(found)} on-object -> {len(kept)} parts "
                  f"{[(d['concept'], round(d['score'], 2)) for d in kept]}", flush=True)

    # Only free what we created. A caller-supplied `models` tuple keeps its own
    # reference alive, so `del` inside free_model would NOT return the VRAM --
    # that silently cost 4.95 GB and OOM'd the classifier stage.
    if models is None and not keep_loaded:
        sam = None
        processor = None
        release_cuda_memory()
        if verbose:
            print("[parts] SAM 3 released", flush=True)
    return out


def classify_parts(rgb, parts, config, verbose=True):
    """Material per part mask, using the configured stream pair + fusion head."""
    from src.fusion_classifier import load_fusion_head
    from src.streams import build_streams, language_features_for_box

    names = json.load(open(config["classes_json"]))["names"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    vision, language, kind = build_streams(config["vision_dim"])
    head, head_kind = load_fusion_head(
        config["checkpoint"], config["vision_dim"], config["language_dim"],
        config["num_classes"], device=device)
    if verbose:
        print(f"[material] streams: {kind}\n[material] head: {head_kind}", flush=True)

    for p in parts:
        mask_pil = Image.fromarray((p["mask"] * 255).astype(np.uint8), mode="L")
        ys, xs = np.where(p["mask"])
        bbox = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]
        with torch.no_grad():
            v = vision.extract_features(rgb, mask=mask_pil).to(device)
            l = language_features_for_box(language, rgb, bbox).to(device)
            prob = torch.softmax(head(v, l), dim=-1)[0]
        ci = int(prob.argmax())
        p["material"] = names[ci]
        p["material_idx"] = ci
        p["confidence"] = float(prob[ci])
        if verbose:
            print(f"  {p['name']} {p['concept']:<13} -> {names[ci]:<9} "
                  f"({p['confidence']:.2f})", flush=True)
    return parts, names


def load_frame_objects(scene_dir, frame_id, min_area=2000):
    """RGB plus every GT object mask for one frame."""
    import glob
    import os
    rgb = Image.open(f"{scene_dir}/rgb/{frame_id}.png").convert("RGB")
    objs = []
    for f in sorted(glob.glob(f"{scene_dir}/mask/{frame_id}_*.png")):
        m = np.array(Image.open(f).convert("L")) > 127
        if m.sum() >= min_area:
            objs.append((os.path.basename(f), m))
    return rgb, objs
