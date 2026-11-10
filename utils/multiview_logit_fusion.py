"""
Multi-view SAM-logit fusion on GraspClutter6D (from the clutt3r-seg single-scene script).

Pipeline, per scene (13 views = camera slot 1, frames 1, 5, 9, ..., 49):

    rgb ──GroundingDINO("object")──> boxes ──SAM (box prompt, return_logits)──> per-segment LOGIT maps
                                       └──CLIP ViT-B/32 on the box crop──> per-segment embedding
    per frame : merge duplicate segments (CLIP sim >= 0.80 AND overlap >= 0.48)   -> build_track_ids
    per scene : link segments across frames into tracks (0.7*CLIP + 0.3*geometric) -> build_track_ids
    per (track, frame): FUSE the frame's logit with the logits of the same track in
                        the other views, only where the frame itself is unsure     -> fuse_logits_cuda
    back-project fused masks to world points, voxelise at 5 mm, score vs GT        -> run_scene_pipeline

fuse_logits_cuda() is the core; see its docstring. Everything else feeds it or scores it.

Units and conventions (GraspClutter6D, BOP format):
  * depth is MILLIMETRES (png * depth_scale), cam_t is millimetres, so every
    tolerance below is in mm: depth_tolerance=20 -> 2 cm, voxel_size=5 -> 5 mm.
  * cam_R_w2c / cam_t_w2c in scene_camera.json are, despite the name,
    CAMERA-TO-WORLD. world = R @ p_cam + t, cam = R.T @ (world - t). Every
    function here uses them that way (verified on GC6D: 0.0000 m residual as c2w
    vs 0.34 m inverted). The original's unused `cam2w` (points @ R, i.e. R.T) got
    this backwards and has been dropped.

Differences from the pasted original -- all deliberate, each listed so numbers
are never compared across them silently:
  1. No module-level state. Models load in load_models(), scene data lives in a
     GC6DScene, and the camera dict is passed as `cams=` (keyword-only, so the
     original call sites keep working once `cams=` is added).
  2. SAM: the original built the SAM-HQ registry from the VANILLA
     sam_vit_h_4b8939.pth. SAM-HQ loads with strict=False, so its HQ head was
     randomly initialised, and with hq_token_only=False SAM-HQ returns
     sam_logits + hq_logits -- i.e. every logit carried an unseeded random term.
     Default here is plain SAM ViT-H. --sam_hq_checkpoint loads real SAM-HQ and
     refuses a checkpoint that leaves HQ weights missing.
  3. GT: `label/` is a SEMANTIC map (pixel == obj_id), so two instances of the
     same object (e.g. scene 000011 has two obj 4 and two obj 14) merge into one
     GT object. Default is per-instance `mask_visib/`; --gt_source label
     reproduces the original.
  4. compute_ap_at_iou samples recall at np.arange(101)/100 (and accumulates in
     float64). The original's np.linspace(0, 1, 101) yields 0.35000000000000003
     etc., so a recall of exactly k/n == j/100 failed `recall >= r` -- in float64
     as well as float32 (e.g. n_gt=20, k=7). Each miss drops one of 101 terms
     (up to 0.0099 AP). Affects (n_gt, k) = (10,7) (20,7) (20,14) (20,19) (30,21)
     (40,14) (40,28) (40,38) for n_gt <= 40.
  5. Both .ply outputs are in METRES (the original wrote the scene cloud in m
     and the instance cloud in mm, so they did not overlay).
  6. Fused masks are computed once and reused for saving (the original ran
     fuse_logits_cuda twice per (track, frame) with duplicated parameters).
  7. A witness logit whose size differs from its depth map is resized like the
     reference one. Never triggers on GC6D (SAM logits come back at image size,
     and rgb/depth share a size); the original would have indexed it wrongly.

GPU: GroundingDINO + SAM ViT-H + CLIP ~ 8-12 GB. Shared card -- check nvidia-smi
first. fuse_logits_cuda itself is device-agnostic: it runs wherever depth_gpu lives.

Usage:
    pixi run python utils/multiview_logit_fusion.py \\
        --scene /scratch2/ennovatex.Rath/dataset/GraspClutter6D-2/scenes/000003 \\
        --output ./output_scene_000003
"""

import argparse
import glob
import json
import os
import sys
import time
from dataclasses import dataclass, field

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.optimize import linear_sum_assignment

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

DEFAULT_GDINO_WEIGHTS = os.path.join(ROOT, "weights", "groundingdino_swint_ogc.pth")
DEFAULT_SAM_WEIGHTS = os.path.join(ROOT, "weights", "sam_vit_h_4b8939.pth")
CLIP_DOWNLOAD_ROOT = os.path.join(ROOT, "weights", "clip")   # keep off the full `/`

NUM_FRAMES = 52
FRAME_INDICES = list(range(0, NUM_FRAMES, 4))   # camera slot 1: frames 1, 5, ..., 49

# One source of truth for the fusion parameters: the original repeated them in
# run_scene_pipeline and save_refined_masks_and_pointcloud.
TRACK_KW = dict(
    clip_threshold=0.65, merge_clip_threshold=0.80, merge_overlap_threshold=0.48,
    track_threshold=0.5, lambda_clip=0.7, lambda_geom=0.3, max_frame_gap=20,
    depth_tolerance=20.0,
)
FUSION_KW = dict(depth_tolerance=20.0, min_witnesses=3, max_contribution=1.0, epsilon=0.10)
VOXEL_SIZE_MM = 5.0


# ============================================================
# Models -- loaded on demand, never at import
# ============================================================

@dataclass
class Models:
    gdino: object
    sam_predictor: object
    clip_model: object        # .encode_image(batch) -> (N, 512)
    clip_preprocess: object   # PIL -> (3, 224, 224) tensor
    device: str


class _HFClipImageEncoder(torch.nn.Module):
    """HF CLIP vision tower exposing OpenAI-clip's encode_image(). Same weights."""

    # openai/clip-vit-base-patch32's main branch ships only pytorch_model.bin, which
    # transformers >= 5 refuses to torch.load on torch < 2.6 (CVE-2025-32434; this env
    # has 2.5.1). This commit is HF's SFconvertbot safetensors conversion (PR #66);
    # verified tensor-for-tensor identical (400/400, torch.equal) to the official .bin.
    SAFETENSORS_REVISION = "c237dc49a33fc61debc9276459120b7eac67e7ef"

    def __init__(self, name, device):
        super().__init__()
        from transformers import CLIPVisionModelWithProjection
        self.model = CLIPVisionModelWithProjection.from_pretrained(
            name, revision=self.SAFETENSORS_REVISION, use_safetensors=True).to(device).eval()

    def encode_image(self, pixel_values):
        return self.model(pixel_values=pixel_values).image_embeds


def _openai_clip_preprocess(n_px=224):
    """clip._transform(224), reproduced exactly, for the HF fallback."""
    from torchvision.transforms import (CenterCrop, Compose, InterpolationMode,
                                        Normalize, Resize, ToTensor)
    return Compose([
        Resize(n_px, interpolation=InterpolationMode.BICUBIC),
        CenterCrop(n_px),
        lambda im: im.convert("RGB"),
        ToTensor(),
        Normalize((0.48145466, 0.4578275, 0.40821073),
                  (0.26862954, 0.26130258, 0.27577711)),
    ])


def load_clip(device):
    """OpenAI `clip` if installed (exactly the original), else HF with identical preprocessing.

    The HF path runs fp32 where OpenAI-clip on CUDA runs fp16, so embeddings agree
    to ~1e-3, not bitwise -- a cosine sitting exactly on a 0.65/0.80 tracking
    threshold could flip.
    """
    try:
        import clip
        model, preprocess = clip.load("ViT-B/32", device=device, download_root=CLIP_DOWNLOAD_ROOT)
        print("CLIP: OpenAI clip ViT-B/32")
    except ImportError:
        model = _HFClipImageEncoder("openai/clip-vit-base-patch32", device)
        preprocess = _openai_clip_preprocess()
        print("CLIP: `clip` not installed -> HF openai/clip-vit-base-patch32 (same weights)")
    model.eval()
    return model, preprocess


def _load_sam_hq(checkpoint, repo, device):
    """Real SAM-HQ from a Grounded-Segment-Anything checkout; refuses a vanilla checkpoint."""
    if "segment_anything" in sys.modules:
        raise RuntimeError("segment_anything already imported; SAM-HQ's copy would be shadowed. "
                           "Load SAM-HQ before anything imports segment_anything.")
    sys.path.insert(0, os.path.join(repo, "segment_anything"))
    from segment_anything import sam_hq_model_registry, SamPredictor

    sam = sam_hq_model_registry["vit_h"](checkpoint=None)
    state = torch.load(checkpoint, map_location="cpu")
    info = sam.load_state_dict(state, strict=False)
    if info.missing_keys:
        raise RuntimeError(
            f"{checkpoint} leaves {len(info.missing_keys)} SAM-HQ weights uninitialised "
            f"(e.g. {info.missing_keys[0]}). That is a vanilla SAM checkpoint; the HQ head "
            f"would be random. Use sam_hq_vit_h.pth, or drop --sam_hq_checkpoint.")
    return SamPredictor(sam.to(device).eval())


def _patch_groundingdino_for_transformers5():
    """Make GroundingDINO's BERT wrapper work on transformers >= 5.

    GroundingDINO's ``BertModelWarper`` re-implements ``BertModel.forward`` against the
    transformers 4.x internals. Three of those changed in 5.x:
      * ``BertModel.get_head_mask`` was removed (-> AttributeError at construction);
      * ``get_extended_attention_mask``'s 3rd positional arg became ``dtype`` (GroundingDINO
        passes ``device`` there);
      * ``BertEncoder`` no longer takes ``head_mask`` / ``return_dict``.
    The replacement below keeps the same submodule names (so the checkpoint's ``bert.*``
    keys still load) and builds the additive mask exactly as transformers 4.x did:
    ``(1 - mask) * finfo(dtype).min``. GroundingDINO only ever reads ``last_hidden_state``.
    No-op on transformers 4.x.
    """
    import transformers
    if int(transformers.__version__.split(".")[0]) < 5:
        return
    from torch import nn
    from transformers.modeling_outputs import BaseModelOutputWithPoolingAndCrossAttentions
    from groundingdino.models.GroundingDINO import bertwarper
    from groundingdino.models.GroundingDINO import groundingdino as gd_module

    if getattr(gd_module.BertModelWarper, "_tf5_compat", False):
        return

    class BertModelWarperTF5(nn.Module):
        _tf5_compat = True

        def __init__(self, bert_model):
            super().__init__()
            self.config = bert_model.config
            self.embeddings = bert_model.embeddings
            self.encoder = bert_model.encoder
            self.pooler = bert_model.pooler

        def forward(self, input_ids=None, attention_mask=None, token_type_ids=None,
                    position_ids=None, inputs_embeds=None, **_unused):
            if (input_ids is None) == (inputs_embeds is None):
                raise ValueError("Specify exactly one of input_ids / inputs_embeds")
            ref = input_ids if input_ids is not None else inputs_embeds
            input_shape = ref.shape[:2]
            if attention_mask is None:
                attention_mask = torch.ones(input_shape, device=ref.device)
            if token_type_ids is None:
                token_type_ids = torch.zeros(input_shape, dtype=torch.long, device=ref.device)

            hidden = self.embeddings(input_ids=input_ids, position_ids=position_ids,
                                     token_type_ids=token_type_ids, inputs_embeds=inputs_embeds)
            dtype = hidden.dtype
            if attention_mask.dim() == 3:       # GroundingDINO's sub-sentence (bs, n, n) mask
                ext = attention_mask[:, None, :, :]
            elif attention_mask.dim() == 2:     # padding mask (bs, n)
                ext = attention_mask[:, None, None, :]
            else:
                raise ValueError(f"attention_mask must be 2-D or 3-D, got {tuple(attention_mask.shape)}")
            ext = (1.0 - ext.to(dtype)) * torch.finfo(dtype).min

            seq = self.encoder(hidden, attention_mask=ext).last_hidden_state
            pooled = self.pooler(seq) if self.pooler is not None else None
            return BaseModelOutputWithPoolingAndCrossAttentions(last_hidden_state=seq,
                                                                pooler_output=pooled)

    # groundingdino.py did `from .bertwarper import BertModelWarper`, so patch both names.
    bertwarper.BertModelWarper = BertModelWarperTF5
    gd_module.BertModelWarper = BertModelWarperTF5


def load_models(gdino_config=None, gdino_weights=DEFAULT_GDINO_WEIGHTS,
                sam_checkpoint=DEFAULT_SAM_WEIGHTS, sam_hq_checkpoint=None, sam_hq_repo=None,
                device="cuda"):
    torch.cuda.empty_cache()
    if sam_hq_checkpoint:   # must come first: it needs its own segment_anything on sys.path
        sam_predictor = _load_sam_hq(sam_hq_checkpoint, sam_hq_repo, device)
    else:
        from segment_anything import sam_model_registry, SamPredictor
        sam_predictor = SamPredictor(sam_model_registry["vit_h"](checkpoint=sam_checkpoint).to(device))

    import groundingdino
    _patch_groundingdino_for_transformers5()
    from groundingdino.util.inference import load_model
    if gdino_config is None:
        gdino_config = os.path.join(os.path.dirname(groundingdino.__file__),
                                    "config", "GroundingDINO_SwinT_OGC.py")
    gdino = load_model(gdino_config, gdino_weights)

    clip_model, clip_preprocess = load_clip(device)
    return Models(gdino, sam_predictor, clip_model, clip_preprocess, device)


# ============================================================
# Scene data
# ============================================================

@dataclass
class GC6DScene:
    folder: str
    cams: dict                      # scene_camera.json, keyed "1".."52"
    frame_indices: list             # 0-based; frame file id = idx + 1
    image_paths: list               # indexed by 0-based frame idx
    depth_maps: dict = field(default_factory=dict)    # idx -> (H, W) float32, mm
    normal_maps: dict = field(default_factory=dict)   # idx -> (H, W, 3) camera-frame normals


def get_intrinsics(cams, key):
    fx = cams[key]['cam_K'][0][0]
    fy = cams[key]['cam_K'][1][1]
    cx = cams[key]['cam_K'][0][2]
    cy = cams[key]['cam_K'][1][2]
    return fx, fy, cx, cy


def get_extrinsics(cams, key):
    """(R, t), CAMERA-TO-WORLD despite the json key names (module docstring)."""
    R = np.array(cams[key]['cam_R_w2c']).reshape((3, 3))
    t = np.array(cams[key]['cam_t_w2c'])
    return R, t


def load_scene(scene_folder, frame_indices=FRAME_INDICES):
    with open(os.path.join(scene_folder, "scene_camera.json"), 'r') as file:
        cams = json.load(file)

    image_paths = [os.path.join(scene_folder, f"rgb/{str(i+1).zfill(6)}.png") for i in range(NUM_FRAMES)]
    scene = GC6DScene(scene_folder, cams, list(frame_indices), image_paths)

    for idx in scene.frame_indices:
        depth_path = os.path.join(scene_folder, f"depth/{str(idx+1).zfill(6)}.png")
        depth_png = np.array(Image.open(depth_path)).astype(np.float32)
        scene.depth_maps[idx] = depth_png * cams[str(idx + 1)]['depth_scale']

    for idx in scene.frame_indices:
        fx, fy, cx, cy = get_intrinsics(cams, str(idx + 1))
        scene.normal_maps[idx] = compute_normal_map(scene.depth_maps[idx], fx, fy, cx, cy)
    return scene


# ============================================================
# Detection + appearance
# ============================================================

def mask_iou(a, b):
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    return inter / union if union > 0 else 0.0


def run_detection(models, image_path):
    """GroundingDINO("object") boxes -> SAM box-prompted LOGITS (not binary masks).

    Boxes wider than 30 % of the image are dropped (bins / table, not objects).
    Returns per-segment float logit maps at full image size, xyxy boxes, and the RGB.
    """
    from groundingdino.util.inference import load_image, predict
    from torchvision.ops import box_convert

    image_source_i, image_i = load_image(image_path)
    boxes_i, _, _ = predict(
        model=models.gdino, image=image_i, caption="object",
        box_threshold=0.2, text_threshold=0.3, device=models.device,
    )

    h_i, w_i, _ = image_source_i.shape
    boxes_i = boxes_i * torch.tensor([w_i, h_i, w_i, h_i])
    filt_t = torch.full((boxes_i.shape[0],), 0.3 * w_i)
    filt_i = boxes_i[:, 2] < filt_t            # cxcywh: column 2 is box width
    boxes_i = boxes_i[filt_i]

    sam = models.sam_predictor
    sam.set_image(image_source_i)
    xyxy_boxes_i = box_convert(boxes=boxes_i, in_fmt="cxcywh", out_fmt="xyxy")
    transformed_boxes_i = sam.transform.apply_boxes_torch(
        xyxy_boxes_i, image_source_i.shape[:2],
    ).to(models.device)

    if len(transformed_boxes_i) == 0:
        sam.reset_image()
        return [], [], image_source_i

    masks_i, _, _ = sam.predict_torch(
        point_coords=None, point_labels=None, boxes=transformed_boxes_i,
        multimask_output=False, return_logits=True,
    )

    sam.reset_image()
    torch.cuda.empty_cache()

    logits = [masks_i[k, 0].detach().cpu().numpy() for k in range(masks_i.shape[0])]
    boxes = [box.detach().cpu().numpy() for box in xyxy_boxes_i]
    return logits, boxes, image_source_i


def match_to_all_gt(logits, gt_masks_by_obj_frame, w_i, h_i):
    """Hungarian 2D mask match of SAM logits to GT masks. Unused by the pipeline; kept for analysis."""
    obj_ids = list(gt_masks_by_obj_frame.keys())
    if len(logits) == 0 or len(obj_ids) == 0:
        return {}, {}

    processed_logits = []
    for logit in logits:
        if logit.shape != (h_i, w_i):
            logit = cv2.resize(logit, (w_i, h_i), interpolation=cv2.INTER_LINEAR)
        processed_logits.append(logit)

    iou_matrix = np.zeros((len(obj_ids), len(processed_logits)), dtype=np.float32)
    for o, obj_id in enumerate(obj_ids):
        gt_mask = gt_masks_by_obj_frame[obj_id].astype(bool)
        for m, logit in enumerate(processed_logits):
            iou_matrix[o, m] = mask_iou(logit > 0, gt_mask)

    rows, cols = linear_sum_assignment(-iou_matrix)
    matched_logits = {}
    matched_ious = {}
    for r, c in zip(rows, cols):
        obj_id = obj_ids[r]
        matched_logits[obj_id] = processed_logits[c]
        matched_ious[obj_id] = float(iou_matrix[r, c])
    return matched_logits, matched_ious


@torch.no_grad()
def compute_clip_embeddings(models, image, boxes):
    crops = []
    for box in boxes:
        x1, y1, x2, y2 = box.astype(int)
        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(image.shape[1], x2)
        y2 = min(image.shape[0], y2)
        crop = Image.fromarray(image[y1:y2, x1:x2])
        crops.append(models.clip_preprocess(crop))

    if not crops:
        return torch.empty((0, 512), device=models.device)

    crops = torch.stack(crops).to(models.device)
    embeddings = models.clip_model.encode_image(crops)
    return F.normalize(embeddings.float(), dim=-1)


# ============================================================
# Cross-view association
# ============================================================

def geometric_match_score(frame_i, seg_i, frame_j, seg_j, obj_logits, depth_maps,
                          depth_tolerance=20.0, stride=8, *, cams):
    """Fraction of seg_i's (subsampled) pixels that, reprojected into frame_j with
    consistent depth, land inside seg_j. In [0, 1]; directional (i -> j)."""
    mask_i = obj_logits[frame_i][seg_i] > 0
    mask_j = obj_logits[frame_j][seg_j] > 0
    depth_i = depth_maps[frame_i]

    ys, xs = np.where(mask_i)
    keep = ((ys % stride) == 0) & ((xs % stride) == 0)
    ys, xs = ys[keep], xs[keep]
    if len(xs) == 0:
        return 0.0

    z = depth_i[ys, xs]
    valid = np.isfinite(z) & (z > 0)
    ys, xs, z = ys[valid], xs[valid], z[valid]
    if len(z) == 0:
        return 0.0

    key_i = str(frame_i + 1)
    key_j = str(frame_j + 1)
    fx_i, fy_i, cx_i, cy_i = get_intrinsics(cams, key_i)
    R_i, t_i = get_extrinsics(cams, key_i)
    fx_j, fy_j, cx_j, cy_j = get_intrinsics(cams, key_j)
    R_j, t_j = get_extrinsics(cams, key_j)

    x = (xs.astype(np.float32) - cx_i) * z / fx_i
    y = (ys.astype(np.float32) - cy_i) * z / fy_i
    points_i = np.stack([x, y, z], axis=-1)

    points_world = points_i @ R_i.T + t_i          # c2w
    points_j = (points_world - t_j) @ R_j          # = R_j.T @ (p - t_j)

    zj = points_j[:, 2]
    valid = np.isfinite(zj) & (zj > 0)
    u = fx_j * points_j[:, 0] / (zj + 1e-8) + cx_j
    v = fy_j * points_j[:, 1] / (zj + 1e-8) + cy_j

    H, W = mask_j.shape
    valid &= (np.isfinite(u) & np.isfinite(v) & (u >= 0) & (u < W) & (v >= 0) & (v < H))
    if not np.any(valid):
        return 0.0

    u = np.clip(u.astype(np.int32), 0, W - 1)
    v = np.clip(v.astype(np.int32), 0, H - 1)

    depth_j = depth_maps[frame_j][v, u]
    valid &= (np.isfinite(depth_j) & (depth_j > 0) & (np.abs(depth_j - zj) < depth_tolerance))
    if not np.any(valid):
        return 0.0

    inside = mask_j[v, u] & valid
    return float(inside.sum() / (valid.sum() + 1e-6))


def build_track_ids(frame_indices, obj_logits, clip_embeddings,
                    clip_threshold=0.65, merge_clip_threshold=0.80,
                    merge_overlap_threshold=0.50, track_threshold=0.55,
                    lambda_clip=0.7, lambda_geom=0.3,
                    max_frame_gap=5, depth_tolerance=20.0, *, depth_maps, cams):
    """(1) Within each frame, union-find merge of duplicate segments (CLIP >= merge_clip_threshold
    AND intersection / smaller-mask >= merge_overlap_threshold); merged logit = pixelwise max.
    (2) Greedy frame-to-frame linking: score = lambda_clip*CLIP + lambda_geom*geometric, over
    tracks seen within max_frame_gap; unmatched segments start new tracks. Track embedding is an
    EMA (0.8 old + 0.2 new).

    Returns tracks {tid: {frame: seg}}, track_ids {frame: {seg: tid}}, and the merged logits /
    embeddings -- seg indices refer to the MERGED lists.
    """
    tracks = {}
    track_ids = {}
    merged_obj_logits = {}
    merged_clip_embeddings = {}
    active = {}
    next_track_id = 0

    for frame_idx in frame_indices:
        if frame_idx not in obj_logits or frame_idx not in clip_embeddings:
            continue

        logits = obj_logits[frame_idx]
        embeddings = clip_embeddings[frame_idx]
        if len(logits) == 0:
            continue

        embeddings = F.normalize(torch.as_tensor(embeddings).float(), dim=-1)
        n = len(logits)
        parent = list(range(n))

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(a, b):
            a, b = find(a), find(b)
            if a != b:
                parent[b] = a

        masks = [np.asarray(logits[i]) > 0 for i in range(n)]

        for i in range(n):
            for j in range(i + 1, n):
                clip_score = torch.dot(embeddings[i], embeddings[j]).item()
                if clip_score < merge_clip_threshold:
                    continue
                inter = np.logical_and(masks[i], masks[j]).sum()
                small = min(masks[i].sum(), masks[j].sum())
                overlap = (inter / (small + 1e-6)) if small > 0 else 0.0
                if overlap >= merge_overlap_threshold:
                    union(i, j)

        groups = {}
        for i in range(n):
            root = find(i)
            groups.setdefault(root, []).append(i)

        merged_logits = []
        merged_embeddings = []
        original_to_merged = {}

        for merged_idx, members in enumerate(groups.values()):
            stack = np.stack([logits[i] for i in members], axis=0)
            merged_logit = np.max(stack, axis=0)
            emb = F.normalize(embeddings[members].mean(dim=0), dim=0)
            merged_logits.append(merged_logit)
            merged_embeddings.append(emb)
            for i in members:
                original_to_merged[i] = merged_idx

        merged_obj_logits[frame_idx] = merged_logits
        merged_clip_embeddings[frame_idx] = torch.stack(merged_embeddings)

        n_seg = len(merged_logits)
        track_ids[frame_idx] = {}
        current_embeddings = merged_clip_embeddings[frame_idx]

        candidates = [tid for tid, info in active.items() if frame_idx - info["frame"] <= max_frame_gap]

        if not candidates:
            for seg_idx in range(n_seg):
                tracks[next_track_id] = {frame_idx: seg_idx}
                track_ids[frame_idx][seg_idx] = next_track_id
                active[next_track_id] = {
                    "frame": frame_idx, "segment": seg_idx,
                    "embedding": current_embeddings[seg_idx].detach().cpu(),
                }
                next_track_id += 1
            continue

        pairs = []
        for seg_idx in range(n_seg):
            for track_id in candidates:
                info = active[track_id]
                track_emb = info["embedding"].to(current_embeddings.device)
                clip_score = torch.dot(track_emb, current_embeddings[seg_idx]).item()
                if clip_score < clip_threshold:
                    continue
                geom_score = geometric_match_score(
                    info["frame"], info["segment"], frame_idx, seg_idx,
                    merged_obj_logits, depth_maps, depth_tolerance=depth_tolerance, cams=cams,
                )
                score = lambda_clip * clip_score + lambda_geom * geom_score
                pairs.append((score, track_id, seg_idx, clip_score, geom_score))

        pairs.sort(reverse=True)
        used_tracks = set()
        used_segments = set()

        for score, track_id, seg_idx, clip_score, geom_score in pairs:
            if track_id in used_tracks or seg_idx in used_segments or score < track_threshold:
                continue
            tracks[track_id][frame_idx] = seg_idx
            track_ids[frame_idx][seg_idx] = track_id
            old_emb = active[track_id]["embedding"].to(current_embeddings.device)
            new_emb = current_embeddings[seg_idx]
            updated_emb = F.normalize(0.8 * old_emb + 0.2 * new_emb, dim=-1).detach().cpu()
            active[track_id] = {"frame": frame_idx, "segment": seg_idx, "embedding": updated_emb}
            used_tracks.add(track_id)
            used_segments.add(seg_idx)

        for seg_idx in range(n_seg):
            if seg_idx in used_segments:
                continue
            tracks[next_track_id] = {frame_idx: seg_idx}
            track_ids[frame_idx][seg_idx] = next_track_id
            active[next_track_id] = {
                "frame": frame_idx, "segment": seg_idx,
                "embedding": current_embeddings[seg_idx].detach().cpu(),
            }
            next_track_id += 1

    return tracks, track_ids, merged_obj_logits, merged_clip_embeddings


# ============================================================
# Geometry cues used to gate the fusion
# ============================================================

def compute_depth_jump_map(depth_map, window=3, max_depth_jump=50.0):
    """Per-pixel depth discontinuity in [0, 1]: max |neighbour depth diff|, dilated over
    `window`, saturating at max_depth_jump (mm). 1 = on an occlusion edge."""
    gx = np.abs(np.diff(depth_map, axis=1, prepend=depth_map[:, :1]))
    gy = np.abs(np.diff(depth_map, axis=0, prepend=depth_map[:1, :]))
    grad = np.maximum(gx, gy)
    jump = cv2.dilate(grad, np.ones((window, window), np.float32))
    return np.clip(jump / max_depth_jump, 0, 1)


def compute_normal_jump_map(normal_map):
    """Per-pixel normal discontinuity in [0, 1]: 1 - |cos| to the left/up neighbour (worst of two).
    np.roll wraps at the image border, so row/column 0 compare against the far edge."""
    dot_x = np.abs(np.sum(normal_map * np.roll(normal_map, 1, axis=1), axis=-1))
    dot_y = np.abs(np.sum(normal_map * np.roll(normal_map, 1, axis=0), axis=-1))
    return 1 - np.minimum(dot_x, dot_y)


def compute_normal_map(depth_map, fx, fy, cx, cy, step=2, relative_depth_threshold=0.05, eps=1e-8):
    """Camera-frame unit normals from central differences over +-step px. Zero where depth is
    missing or any neighbour differs by more than 5 % of depth (i.e. across an edge)."""
    depth = depth_map.astype(np.float32)
    H, W = depth.shape
    u = np.arange(W, dtype=np.float32)
    v = np.arange(H, dtype=np.float32)
    uu, vv = np.meshgrid(u, v)
    X = (uu - cx) * depth / fx
    Y = (vv - cy) * depth / fy
    points = np.stack([X, Y, depth], axis=-1)

    normals = np.zeros_like(points)
    sl = np.s_[step:-step, step:-step]
    p_left = points[step:-step, :-2 * step]
    p_right = points[step:-step, 2 * step:]
    p_up = points[:-2 * step, step:-step]
    p_down = points[2 * step:, step:-step]
    du = p_right - p_left
    dv = p_down - p_up

    z = depth[step:-step, step:-step]
    z_left = depth[step:-step, :-2 * step]
    z_right = depth[step:-step, 2 * step:]
    z_up = depth[:-2 * step, step:-step]
    z_down = depth[2 * step:, step:-step]
    threshold = relative_depth_threshold * np.maximum(z, eps)

    valid = (
        np.isfinite(z) & (z > eps) & np.isfinite(z_left) & np.isfinite(z_right)
        & np.isfinite(z_up) & np.isfinite(z_down)
        & (np.abs(z_left - z) < threshold) & (np.abs(z_right - z) < threshold)
        & (np.abs(z_up - z) < threshold) & (np.abs(z_down - z) < threshold)
    )

    n = np.cross(du, dv)
    norm = np.linalg.norm(n, axis=-1, keepdims=True)
    valid &= norm[..., 0] > eps
    n /= np.maximum(norm, eps)
    n[~valid] = 0.0
    normals[sl] = n
    normals[~(np.isfinite(depth) & (depth > eps))] = 0.0
    return normals


# ============================================================
# The fusion
# ============================================================

def normalize_logit(logit, percentile=90.0, eps=1e-6):
    """Divide by the 90th percentile of |logit| over the WHOLE map, so logits from different
    views/segments share a scale (SAM's raw magnitudes vary a lot between prompts). After this,
    `epsilon` and `max_contribution` in fuse_logits_cuda are in units of that percentile.
    The map is mostly background, so the scale is set mainly by background confidence."""
    if not torch.is_tensor(logit):
        logit = torch.as_tensor(logit, dtype=torch.float32)
    scale = torch.quantile(torch.abs(logit).flatten(), percentile / 100.0)
    return logit / (scale + eps)


def _logit_to(logit, device, size):
    if not torch.is_tensor(logit):
        logit = torch.from_numpy(logit).float().to(device)
    else:
        logit = logit.to(device)
    if logit.shape != size:
        logit = F.interpolate(logit[None, None], size=size, mode="bilinear", align_corners=False)[0, 0]
    return logit


def fuse_logits_cuda(ref_idx, frame_idxs, track_ids, obj_logits, depth_gpu, normal_gpu,
                     depth_jump_gpu, normal_jump_gpu, depth_tolerance,
                     min_witnesses=2, max_contribution=3.0, epsilon=3.0, *, cams):
    """Refine ONE track's mask in ONE reference view using the same track's logits in other views.

    For every reference pixel with depth:
      1. back-project it to a 3D world point (ref depth + K + c2w);
      2. project that point into each other view f of the track ("witness");
      3. keep the witness only if the point lands in-image, in front of camera f, and f's own
         depth agrees within depth_tolerance (mm) -- i.e. f actually SEES this surface point,
         it is not occluded there;
      4. read f's normalised logit at that pixel, clipped to +-max_contribution;
      5. weight it: 1 if it agrees in sign with the reference; if it disagrees,
         1 - ambiguity, where ambiguity = max(grazing angle, depth jump, normal jump) at the
         witness pixel. A contradiction from a geometrically unreliable spot (silhouette edge,
         crease, glancing view) is discounted; one from a clean surface counts in full;
      6. fused = ref + sum_f weight_f * logit_f.
    Finally the fused value is used ONLY where the reference itself is unsure
    (|ref| < epsilon) AND at least min_witnesses views saw the point; elsewhere the reference
    logit is returned unchanged. So fusion only ever moves the mask's decision boundary.

    Args:
        ref_idx:   0-based frame index of the reference view.
        frame_idxs: frames to consider as witnesses (ref_idx itself is skipped).
        track_ids: ONE track as {frame_idx: seg_idx} -- not the scene-wide
                   {frame: {seg: tid}} dict build_track_ids returns under the same name.
        obj_logits: {frame_idx: [logit maps]} -- the MERGED logits from build_track_ids, since
                   seg_idx refers to them.
        depth_gpu, normal_gpu, depth_jump_gpu, normal_jump_gpu: {frame_idx: tensor} on the
                   device to run on (any device works; the name is historical).
        depth_tolerance: occlusion test threshold, same units as depth (mm on GC6D).
        min_witnesses: visible witnesses required before a pixel may change.
        max_contribution: per-witness clamp on the normalised logit.
        epsilon:   |normalised ref logit| below which a pixel counts as uncertain.
        cams:      scene_camera.json dict (keyword-only).

    Returns:
        (H, W) float tensor of fused logits on the reference view's grid; mask = result > 0.
    """
    if ref_idx not in track_ids:
        raise ValueError(f"Reference frame {ref_idx} not found in track_ids")

    ref_seg = track_ids[ref_idx]
    if ref_idx not in obj_logits or ref_seg >= len(obj_logits[ref_idx]):
        raise ValueError(f"Invalid reference segment {ref_seg} for frame {ref_idx}")

    ref_key = str(ref_idx + 1)
    fx, fy, cx, cy = get_intrinsics(cams, ref_key)
    Rw2c_ref, tw2c_ref = get_extrinsics(cams, ref_key)   # c2w, see module docstring

    depth_ref = depth_gpu[ref_idx]
    H, W = depth_ref.shape
    device = depth_ref.device

    ref_logit = _logit_to(obj_logits[ref_idx][ref_seg], device, (H, W))
    ref_logit = normalize_logit(ref_logit, percentile=90.0)

    R_ref = torch.as_tensor(Rw2c_ref, dtype=torch.float32, device=device)
    t_ref = torch.as_tensor(tw2c_ref, dtype=torch.float32, device=device)

    # (1) every reference pixel -> camera-frame point -> world point, (H, W, 3)
    ys, xs = torch.meshgrid(
        torch.arange(H, device=device, dtype=depth_ref.dtype),
        torch.arange(W, device=device, dtype=depth_ref.dtype),
        indexing="ij",
    )
    x_cam = (xs - cx) * depth_ref / fx
    y_cam = (ys - cy) * depth_ref / fy
    points_cam_ref = torch.stack([x_cam, y_cam, depth_ref], dim=-1)
    points_world = torch.einsum("ij,hwj->hwi", R_ref, points_cam_ref) + t_ref

    fused_logit = ref_logit.clone()
    witness_count = torch.zeros((H, W), device=device, dtype=torch.float32)

    for f_idx in frame_idxs:
        if f_idx == ref_idx or f_idx not in track_ids:
            continue
        if f_idx not in obj_logits:
            continue

        f_seg = track_ids[f_idx]
        if f_seg >= len(obj_logits[f_idx]):
            continue

        f_key = str(f_idx + 1)
        fx_f, fy_f, cx_f, cy_f = get_intrinsics(cams, f_key)
        Rw2c_f, tw2c_f = get_extrinsics(cams, f_key)

        depth_f = depth_gpu[f_idx]
        normal_f = normal_gpu[f_idx]
        depth_jump_f = depth_jump_gpu[f_idx]
        normal_jump_f = normal_jump_gpu[f_idx]
        Hf, Wf = depth_f.shape

        logits_f = _logit_to(obj_logits[f_idx][f_seg], device, (Hf, Wf))
        logits_f = normalize_logit(logits_f, percentile=90.0)

        R_f = torch.as_tensor(Rw2c_f, dtype=torch.float32, device=device)
        t_f = torch.as_tensor(tw2c_f, dtype=torch.float32, device=device)

        # (2) world -> witness camera (inverse of c2w) -> pixel (u, v)
        points_cam_f = torch.einsum("ij,hwj->hwi", R_f.T, points_world - t_f)
        z_f = points_cam_f[..., 2]
        u_f = fx_f * points_cam_f[..., 0] / (z_f + 1e-8) + cx_f
        v_f = fy_f * points_cam_f[..., 1] / (z_f + 1e-8) + cy_f

        # (3) visibility: in front, in image, and not occluded (depth agrees)
        valid = (
            torch.isfinite(z_f) & (z_f > 0) & torch.isfinite(u_f) & torch.isfinite(v_f)
            & (u_f >= 0) & (u_f < Wf) & (v_f >= 0) & (v_f < Hf)
        )
        u = u_f.long().clamp(0, Wf - 1)
        v = v_f.long().clamp(0, Hf - 1)

        measured_depth = depth_f[v, u]
        valid &= (torch.isfinite(measured_depth) & (measured_depth > 0)
                  & (torch.abs(measured_depth - z_f) < depth_tolerance))

        # (4) the witness's vote, bounded
        sampled_logit = logits_f[v, u].clamp(-max_contribution, max_contribution)

        # (5) geometric ambiguity at the witness pixel
        normal_f_cam = normal_f[v, u]
        normal_f_world = torch.einsum("ij,hwj->hwi", R_f, normal_f_cam)
        cam_center_f = t_f                                   # c2w translation = camera centre
        view_ray = F.normalize(points_world - cam_center_f, dim=-1)
        grazing = 1.0 - torch.abs((normal_f_world * view_ray).sum(dim=-1))   # 0 head-on, 1 edge-on

        depth_jump = depth_jump_f[v, u]
        normal_jump = normal_jump_f[v, u]
        geometric_ambiguity = torch.maximum(torch.maximum(grazing, depth_jump), normal_jump)

        agrees = (sampled_logit > 0) == (ref_logit > 0)
        weight = torch.where(agrees, torch.ones_like(geometric_ambiguity), 1.0 - geometric_ambiguity)
        weight = torch.clamp(weight, min=0.0)
        weight = torch.where(valid, weight, torch.zeros_like(weight))

        # (6) accumulate
        witness_count += valid.float()
        fused_logit += weight * sampled_logit

    # only uncertain reference pixels with enough independent views may change
    near_boundary = torch.abs(ref_logit) < epsilon
    apply_fusion = (witness_count >= min_witnesses) & near_boundary
    fused_logit = torch.where(apply_fusion, fused_logit, ref_logit)
    return fused_logit


# ============================================================
# 3D evaluation (5 mm voxels, paper protocol)
# ============================================================

def depth_mask_to_world_points(depth_map, mask, fx, fy, cx, cy, Rw2c, tw2c):
    valid = mask & np.isfinite(depth_map) & (depth_map > 0)
    vs, us = np.where(valid)
    if len(us) == 0:
        return np.empty((0, 3), dtype=np.float32)
    z = depth_map[vs, us]
    x = (us.astype(np.float32) - cx) * z / fx
    y = (vs.astype(np.float32) - cy) * z / fy
    points_cam = np.stack([x, y, z], axis=-1)
    points_world = points_cam @ Rw2c.T + tw2c      # c2w
    return points_world.astype(np.float32)


def voxelize_points(points, voxel_size):
    if len(points) == 0:
        return set()
    voxel_coords = np.floor(points / voxel_size).astype(np.int64)
    voxel_coords = np.unique(voxel_coords, axis=0)
    return {tuple(v) for v in voxel_coords}


def load_label(scene, idx):
    """SEMANTIC label map (pixel == obj_id). Duplicate obj_ids are indistinguishable here."""
    label_path = os.path.join(scene.folder, "label", f"{str(idx + 1).zfill(6)}.png")
    label = np.asarray(Image.open(label_path))
    if label.ndim == 3:
        if np.all(label[..., 0] == label[..., 1]) and np.all(label[..., 1] == label[..., 2]):
            label = label[..., 0]
        else:
            raise ValueError(f"Label {label_path} is RGB with non-identical channels: shape={label.shape}")
    return label


def load_gt_instance_masks(scene, idx, gt_source):
    """{gt_id: bool mask} for one frame. mask_visib -> per instance; label -> per obj_id."""
    if gt_source == "label":
        label = load_label(scene, idx)
        return {int(o): label == o for o in np.unique(label) if int(o) != 0}
    if gt_source == "mask_visib":
        out = {}
        for p in sorted(glob.glob(os.path.join(scene.folder, "mask_visib", f"{idx + 1:06d}_*.png"))):
            inst = int(os.path.splitext(os.path.basename(p))[0].split("_")[1])
            m = np.asarray(Image.open(p))
            out[inst] = (m[..., 0] if m.ndim == 3 else m) > 0
        return out
    raise ValueError(f"unknown gt_source {gt_source!r}")


def compute_ap_at_iou(iou_matrix, pred_ids, gt_ids, pred_scores, iou_threshold):
    """101-point interpolated AP; preds ranked by pred_scores, greedy highest-IoU GT match."""
    num_preds = len(pred_ids)
    num_gts = len(gt_ids)
    if num_gts == 0 or num_preds == 0:
        return 0.0

    order = sorted(range(num_preds), key=lambda i: pred_scores[pred_ids[i]], reverse=True)
    matched_gt = set()
    tp = np.zeros(num_preds, dtype=np.float64)   # float64: see module docstring, item 4
    fp = np.zeros(num_preds, dtype=np.float64)

    for k, p_idx in enumerate(order):
        candidate_ious = iou_matrix[p_idx]
        eligible_gt = [g for g in range(num_gts)
                       if g not in matched_gt and candidate_ious[g] >= iou_threshold]
        if eligible_gt:
            gt_idx = max(eligible_gt, key=lambda g: candidate_ious[g])
            tp[k] = 1.0
            matched_gt.add(gt_idx)
        else:
            fp[k] = 1.0

    tp_cum = np.cumsum(tp)
    fp_cum = np.cumsum(fp)
    recall = tp_cum / float(num_gts)
    precision = tp_cum / np.maximum(tp_cum + fp_cum, 1e-8)
    precision = np.maximum.accumulate(precision[::-1])[::-1]

    ap = 0.0
    # arange/100, NOT linspace: linspace(0,1,101)[35] == 0.35000000000000003 > 7/20, so a
    # recall of exactly 0.35 failed `>= r` (module docstring, item 4).
    for r in np.arange(101) / 100.0:
        valid = precision[recall >= r]
        if len(valid) > 0:
            ap += np.max(valid)
    return float(ap / 101.0)


def compute_ap_metrics(iou_matrix, pred_ids, gt_ids, pred_scores):
    ap25 = compute_ap_at_iou(iou_matrix, pred_ids, gt_ids, pred_scores, 0.25)
    ap50 = compute_ap_at_iou(iou_matrix, pred_ids, gt_ids, pred_scores, 0.50)
    aps = [compute_ap_at_iou(iou_matrix, pred_ids, gt_ids, pred_scores, t) for t in np.arange(0.50, 0.96, 0.05)]
    return {"AP@25": ap25, "AP@50": ap50, "AP": float(np.mean(aps))}


def compute_detection_metrics(iou_matrix, pred_ids, pred_scores, gt_ids, iou_threshold=0.50):
    """Greedy (score-ordered) one-to-one match at iou_threshold -> P, R, F1, matches."""
    num_preds = len(pred_ids)
    num_gts = len(gt_ids)
    if num_preds == 0 and num_gts == 0:
        return 1.0, 1.0, 1.0, {}
    if num_preds == 0 or num_gts == 0:
        return 0.0, 0.0, 0.0, {}

    order = sorted(range(num_preds), key=lambda i: pred_scores[pred_ids[i]], reverse=True)
    matched_gt = set()
    matched_results = {}
    tp = 0
    for p_idx in order:
        candidate_ious = iou_matrix[p_idx]
        eligible_gt = [g for g in range(num_gts)
                       if g not in matched_gt and candidate_ious[g] >= iou_threshold]
        if not eligible_gt:
            continue
        gt_idx = max(eligible_gt, key=lambda g: candidate_ious[g])
        matched_gt.add(gt_idx)
        tp += 1
        matched_results[pred_ids[p_idx]] = {"gt_id": gt_ids[gt_idx],
                                            "iou": float(iou_matrix[p_idx, gt_idx])}

    fp = num_preds - tp
    fn = num_gts - tp
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2.0 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
    return float(precision), float(recall), float(f1), matched_results


# ============================================================
# Per-scene pipeline
# ============================================================

@dataclass
class SceneResult:
    metrics: dict
    images: dict                 # idx -> RGB
    obj_logits: dict             # idx -> raw SAM logits (pre-merge)
    obj_boxes: dict
    tracks: dict                 # tid -> {idx: seg}
    track_ids: dict              # idx -> {seg: tid}
    obj_logits_merged: dict
    fused_masks: dict            # (tid, idx) -> bool mask on the depth grid


def _track_of(track_ids, track_id):
    return {frame_idx: seg_idx
            for frame_idx in track_ids
            for seg_idx, tid in track_ids[frame_idx].items()
            if tid == track_id}


def run_scene_pipeline(scene, models, gt_source="mask_visib"):
    cams = scene.cams
    dev = models.device

    depth_gpu = {i: torch.from_numpy(scene.depth_maps[i]).float().to(dev) for i in scene.frame_indices}
    normal_gpu = {i: torch.from_numpy(scene.normal_maps[i]).float().to(dev) for i in scene.frame_indices}
    depth_jump_gpu = {i: torch.from_numpy(compute_depth_jump_map(scene.depth_maps[i])).float().to(dev)
                      for i in scene.frame_indices}
    normal_jump_gpu = {i: torch.from_numpy(compute_normal_jump_map(scene.normal_maps[i])).float().to(dev)
                       for i in scene.frame_indices}

    obj_logits, obj_boxes, clip_embeddings, images = {}, {}, {}, {}
    for idx in scene.frame_indices:
        logits_i, boxes_i, image_i = run_detection(models, scene.image_paths[idx])
        obj_logits[idx] = logits_i
        obj_boxes[idx] = boxes_i
        images[idx] = image_i
        clip_embeddings[idx] = compute_clip_embeddings(models, image_i, boxes_i).detach()

    tracks, track_ids, obj_logits_merged, _ = build_track_ids(
        scene.frame_indices, obj_logits, clip_embeddings,
        depth_maps=scene.depth_maps, cams=cams, **TRACK_KW,
    )

    track_ids_all = sorted({tid for frame_dict in track_ids.values() for tid in frame_dict.values()})

    start = time.time()
    pred_clouds, fused_masks = {}, {}
    for track_id in track_ids_all:
        track = _track_of(track_ids, track_id)
        if not track:
            continue

        pred_points_list = []
        for idx, seg_idx in track.items():
            fused_logit = fuse_logits_cuda(
                ref_idx=idx, frame_idxs=list(track.keys()), track_ids=track,
                obj_logits=obj_logits_merged, depth_gpu=depth_gpu, normal_gpu=normal_gpu,
                depth_jump_gpu=depth_jump_gpu, normal_jump_gpu=normal_jump_gpu,
                cams=cams, **FUSION_KW,
            )
            fused_mask = (fused_logit > 0).cpu().numpy()
            depth = scene.depth_maps[idx]
            if fused_mask.shape != depth.shape:
                fused_mask = cv2.resize(
                    fused_mask.astype(np.uint8), (depth.shape[1], depth.shape[0]),
                    interpolation=cv2.INTER_NEAREST,
                ).astype(bool)
            fused_masks[(track_id, idx)] = fused_mask

            key = str(idx + 1)
            fx, fy, cx, cy = get_intrinsics(cams, key)
            Rw2c, tw2c = get_extrinsics(cams, key)
            pts = depth_mask_to_world_points(depth, fused_mask, fx, fy, cx, cy, Rw2c, tw2c)
            if len(pts) > 0:
                pred_points_list.append(pts)

        pred_clouds[track_id] = (np.concatenate(pred_points_list, axis=0) if pred_points_list
                                 else np.empty((0, 3), dtype=np.float32))

    gt_clouds = {}
    for idx in scene.frame_indices:
        depth = scene.depth_maps[idx]
        key = str(idx + 1)
        fx, fy, cx, cy = get_intrinsics(cams, key)
        Rw2c, tw2c = get_extrinsics(cams, key)
        for gt_id, gt_mask in load_gt_instance_masks(scene, idx, gt_source).items():
            if gt_mask.shape != depth.shape:
                gt_mask = cv2.resize(gt_mask.astype(np.uint8), (depth.shape[1], depth.shape[0]),
                                     interpolation=cv2.INTER_NEAREST).astype(bool)
            pts = depth_mask_to_world_points(depth, gt_mask, fx, fy, cx, cy, Rw2c, tw2c)
            if len(pts) > 0:
                gt_clouds.setdefault(gt_id, []).append(pts)
    gt_clouds = {g: np.concatenate(p, axis=0) for g, p in gt_clouds.items()}

    pred_voxels = {tid: voxelize_points(p, VOXEL_SIZE_MM) for tid, p in pred_clouds.items()}
    gt_voxels = {g: voxelize_points(p, VOXEL_SIZE_MM) for g, p in gt_clouds.items()}
    gt_object_ids = sorted(gt_voxels.keys())

    iou_matrix = np.zeros((len(track_ids_all), len(gt_object_ids)), dtype=np.float32)
    for i, track_id in enumerate(track_ids_all):
        pred_v = pred_voxels[track_id]
        for j, obj_id in enumerate(gt_object_ids):
            gt_v = gt_voxels[obj_id]
            union = pred_v | gt_v
            iou_matrix[i, j] = len(pred_v & gt_v) / len(union) if union else 0.0

    # ranking score for AP = number of views the track was observed in
    track_scores = {track_id: len(track) for track_id, track in tracks.items()}

    precision, recall, f1, matched_results = compute_detection_metrics(
        iou_matrix, track_ids_all, track_scores, gt_object_ids, iou_threshold=0.50)
    matched_ious = [x["iou"] for x in matched_results.values()]
    mean_iou = float(np.mean(matched_ious)) if matched_ious else 0.0   # over IoU>=0.5 matches only
    ap_metrics = compute_ap_metrics(iou_matrix, track_ids_all, gt_object_ids, track_scores)

    metrics = {
        "gt_source": gt_source,
        "num_gt_objects": len(gt_object_ids),
        "num_pred_tracks": len(track_ids_all),
        "mean_iou": mean_iou,
        "mean_precision": precision,
        "mean_recall": recall,
        "mean_f1": f1,
        "AP@25": ap_metrics["AP@25"],
        "AP@50": ap_metrics["AP@50"],
        "AP": ap_metrics["AP"],
        "time_seconds": time.time() - start,   # fusion + eval only, as in the original
    }

    del depth_gpu, normal_gpu, depth_jump_gpu, normal_jump_gpu
    torch.cuda.empty_cache()
    return SceneResult(metrics, images, obj_logits, obj_boxes, tracks, track_ids,
                       obj_logits_merged, fused_masks)


# ============================================================
# Outputs
# ============================================================

class NumpyJSONEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


def write_ply(path, points, colors):
    """Binary PLY, float32 xyz + uint8 rgb (no open3d needed)."""
    n = points.shape[0]
    header = (f"ply\nformat binary_little_endian 1.0\nelement vertex {n}\n"
              "property float x\nproperty float y\nproperty float z\n"
              "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
    vertex = np.empty(n, dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                                ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    vertex["x"], vertex["y"], vertex["z"] = points[:, 0], points[:, 1], points[:, 2]
    vertex["red"], vertex["green"], vertex["blue"] = colors[:, 0], colors[:, 1], colors[:, 2]
    with open(path, "wb") as f:
        f.write(header.encode("ascii"))
        f.write(vertex.tobytes())


def get_instance_color(instance_id):
    hue = (instance_id * 0.618033988749895) % 1.0
    hsv = np.array([[[hue * 179.0, 220.0, 255.0]]], dtype=np.uint8)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)[0, 0]


def save_scene_point_cloud(scene, result, output_dir):
    all_points, all_colors = [], []
    for idx in scene.frame_indices:
        depth = scene.depth_maps[idx]
        key = str(idx + 1)
        fx, fy, cx, cy = get_intrinsics(scene.cams, key)
        Rw2c, tw2c = get_extrinsics(scene.cams, key)
        mask = np.isfinite(depth) & (depth > 0)
        points = depth_mask_to_world_points(depth, mask, fx, fy, cx, cy, Rw2c, tw2c)
        if len(points) == 0:
            continue
        all_points.append(points / 1000.0)
        all_colors.append(result.images[idx][mask].astype(np.uint8))
    if not all_points:
        return
    points = np.concatenate(all_points, axis=0)
    path = os.path.join(output_dir, "scene_point_cloud.ply")
    write_ply(path, points, np.concatenate(all_colors, axis=0))
    print(f"Saved point cloud: {path} ({len(points):,} points, metres)")


def save_original_sam_masks(scene, result, output_dir):
    mask_dir = os.path.join(output_dir, "original_sam_masks")
    os.makedirs(mask_dir, exist_ok=True)
    metadata = {}
    for idx in scene.frame_indices:
        logits = result.obj_logits.get(idx, [])
        if not logits:
            metadata[str(idx)] = []
            continue
        frame_dir = os.path.join(mask_dir, f"{idx + 1:06d}")
        os.makedirs(frame_dir, exist_ok=True)
        frame_info = []
        for seg_idx, logit in enumerate(logits):
            logit = np.asarray(logit)
            if logit.ndim != 2:
                continue
            binary = logit > 0
            Image.fromarray(binary.astype(np.uint8) * 255).save(
                os.path.join(frame_dir, f"mask_{seg_idx:04d}.png"))
            frame_info.append({"segment": seg_idx, "mask_pixels": int(binary.sum())})
        metadata[str(idx)] = frame_info
    with open(os.path.join(mask_dir, "metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2, cls=NumpyJSONEncoder)
    print(f"Saved original SAM masks: {mask_dir}")


def save_refined_masks_and_pointcloud(scene, result, output_dir, alpha=0.35):
    mask_dir = os.path.join(output_dir, "refined_masks")
    point_dir = os.path.join(output_dir, "refined_pointcloud")
    os.makedirs(mask_dir, exist_ok=True)
    os.makedirs(point_dir, exist_ok=True)

    track_ids_all = sorted({tid for d in result.track_ids.values() for tid in d.values()})
    instance_colors = {tid: get_instance_color(tid) for tid in track_ids_all}

    metadata, all_points, all_colors = {}, [], []
    for idx in scene.frame_indices:
        image = result.images[idx].copy()
        if image.dtype != np.uint8:
            image = np.clip(image, 0, 255).astype(np.uint8)
        overlay = image.copy()
        frame_info = {}

        for track_id in track_ids_all:
            if (track_id, idx) not in result.fused_masks:
                continue
            seg_idx = result.tracks[track_id][idx]
            mask = result.fused_masks[(track_id, idx)]
            if mask.shape != image.shape[:2]:
                mask = cv2.resize(mask.astype(np.uint8), (image.shape[1], image.shape[0]),
                                  interpolation=cv2.INTER_NEAREST).astype(bool)
            if not np.any(mask):
                continue

            color = instance_colors[track_id]
            overlay[mask] = ((1.0 - alpha) * overlay[mask].astype(np.float32)
                             + alpha * color.astype(np.float32)).astype(np.uint8)

            key = str(idx + 1)
            fx, fy, cx, cy = get_intrinsics(scene.cams, key)
            Rw2c, tw2c = get_extrinsics(scene.cams, key)
            points = depth_mask_to_world_points(scene.depth_maps[idx], mask, fx, fy, cx, cy, Rw2c, tw2c)
            if len(points) > 0:
                all_points.append(points / 1000.0)
                all_colors.append(np.repeat(color[None, :], len(points), axis=0))

            frame_info[str(track_id)] = {"segment": int(seg_idx), "mask_pixels": int(mask.sum()),
                                         "color": color.tolist()}

        metadata[str(idx)] = frame_info
        Image.fromarray(overlay).save(os.path.join(mask_dir, f"{idx + 1:06d}.png"))

    with open(os.path.join(mask_dir, "metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2, cls=NumpyJSONEncoder)
    print(f"Saved combined refined masks: {mask_dir}")

    if not all_points:
        print("No refined instance points found.")
        return None
    points = np.concatenate(all_points, axis=0)
    path = os.path.join(point_dir, "combined_instances.ply")
    write_ply(path, points, np.concatenate(all_colors, axis=0))
    print(f"Saved combined instance point cloud: {path} ({len(points):,} points, metres)")
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--scene", required=True, help="one GraspClutter6D scene directory")
    ap.add_argument("--output", default="./scene_output")
    ap.add_argument("--gt_source", default="mask_visib", choices=["mask_visib", "label"],
                    help="mask_visib = per instance (default); label = the original's semantic map")
    ap.add_argument("--gdino_config", default=None, help="default: the installed groundingdino's SwinT_OGC")
    ap.add_argument("--gdino_weights", default=DEFAULT_GDINO_WEIGHTS)
    ap.add_argument("--sam_checkpoint", default=DEFAULT_SAM_WEIGHTS)
    ap.add_argument("--sam_hq_checkpoint", default=None,
                    help="real SAM-HQ weights (sam_hq_vit_h.pth); needs --sam_hq_repo")
    ap.add_argument("--sam_hq_repo", default=None,
                    help="Grounded-Segment-Anything checkout providing sam_hq_model_registry")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    if args.sam_hq_checkpoint and not args.sam_hq_repo:
        ap.error("--sam_hq_checkpoint needs --sam_hq_repo")

    scene_dir = os.path.abspath(args.scene)
    out_dir = os.path.abspath(args.output)
    os.makedirs(out_dir, exist_ok=True)
    print("=" * 60 + f"\nScene: {scene_dir}\nOutput: {out_dir}\n" + "=" * 60)

    models = load_models(args.gdino_config, args.gdino_weights, args.sam_checkpoint,
                         args.sam_hq_checkpoint, args.sam_hq_repo, args.device)
    scene = load_scene(scene_dir)
    result = run_scene_pipeline(scene, models, gt_source=args.gt_source)

    save_scene_point_cloud(scene, result, out_dir)
    save_original_sam_masks(scene, result, out_dir)
    save_refined_masks_and_pointcloud(scene, result, out_dir, alpha=0.35)

    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump(result.metrics, f, indent=2, cls=NumpyJSONEncoder)
    print(json.dumps(result.metrics, indent=2))
    print("\nDone.")


if __name__ == "__main__":
    main()
