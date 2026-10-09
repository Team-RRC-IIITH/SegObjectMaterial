"""
Multi-view material-segmented point cloud from GT instance masks.

Why this exists
---------------
single_frame_gt_pcd.py classifies one frame. scene_material_pointcloud.py walks a
whole scene, but classifies every (frame, object) mask INDEPENDENTLY and colours
only that frame's points -- so one physical object, seen from 13 views, can get up
to 13 different material labels and comes out of the pipeline visibly multi-coloured.

GraspClutter6D names its GT masks "<frame>_<inst>.png", where `inst` indexes
scene_gt and is the SAME physical object in every frame of the scene. This script
uses that identity to:

  1. group every view of an instance together,
  2. mean-pool the vision + language embeddings across those views
     (feature-level fusion: one classifier pass per OBJECT, not per view),
  3. paint every point belonging to that instance -- in all frames -- with the
     single fused label,
  4. leave low-confidence instances an explicit "unknown" grey rather than
     committing to a guess.

Scope: GT masks only. Detector masks (gsam_mask/) are numbered per frame and carry
no cross-frame identity, so they would need a tracking/association step first.
"""

import argparse
import json
import os
import re
import sys
from collections import defaultdict

import matplotlib.cm as cm
import numpy as np
import torch
import tomli as tomllib
from PIL import Image

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.grounding import grounded_material_prompt, mask_to_bbox
from src.vision_stream import VisionStreamExtractor
from src.language_stream_quantized import LanguageStreamExtractor
from src.fusion_classifier import load_fusion_head
from utils.scene_paths import resolve_scene_path

FRAME_OBJ_RE = re.compile(r"^(\d+)_(\d+)\.(?:png|jpg|jpeg|tif)$")

UNKNOWN_COLOR = (128, 128, 128)
UNKNOWN_LABEL = "unknown"


def find_image_path(image_dir, frame_id_str):
    for ext in (".png", ".jpg", ".jpeg"):
        p = os.path.join(image_dir, frame_id_str + ext)
        if os.path.exists(p):
            return p
    return None


def get_cam_entry(cam_data, frame_id_str):
    if frame_id_str in cam_data:
        return cam_data[frame_id_str]
    alt = str(int(frame_id_str))
    if alt in cam_data:
        return cam_data[alt]
    raise KeyError(f"Frame {frame_id_str} not found in scene_camera.json")


def load_depth_meters(depth_path, depth_scale):
    depth_raw = np.array(Image.open(depth_path)).astype(np.float64)
    return (depth_raw * depth_scale) / 1000.0


def backproject_depth_to_world(depth_m, cam_K, cam_R, cam_t, treat_as_c2w=True):
    """
    Back-project a depth map into world coordinates.

    treat_as_c2w defaults to True: despite the "w2c" naming in GraspClutter6D's
    scene_camera.json, cam_R_w2c / cam_t_w2c are camera-TO-world and must be used
    directly. Inverting them scatters the same object to different world positions
    per frame, which destroys any multi-view fusion. (Measured on this dataset:
    ~0.0 m spread used directly vs ~0.34 m inverted.)
    """
    H, W = depth_m.shape
    K = np.asarray(cam_K, dtype=np.float64).reshape(3, 3)
    R = np.asarray(cam_R, dtype=np.float64).reshape(3, 3)
    t = np.asarray(cam_t, dtype=np.float64).reshape(3) / 1000.0

    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]

    us, vs = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
    x_cam = (us - cx) / fx * depth_m
    y_cam = (vs - cy) / fy * depth_m
    pts_cam = np.stack([x_cam, y_cam, depth_m], axis=-1)

    if treat_as_c2w:
        pts_world = np.einsum("ij,hwj->hwi", R, pts_cam) + t[None, None, :]
    else:
        R_inv = R.T
        pts_world = np.einsum("ij,hwj->hwi", R_inv, pts_cam - t[None, None, :])

    return pts_world.astype(np.float32)


def write_ply(path, points, colors):
    n = points.shape[0]
    header = (f"ply\nformat binary_little_endian 1.0\nelement vertex {n}\n"
              "property float x\nproperty float y\nproperty float z\n"
              "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
    vertex_dtype = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                             ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    vertex = np.empty(n, dtype=vertex_dtype)
    vertex["x"], vertex["y"], vertex["z"] = points[:, 0], points[:, 1], points[:, 2]
    vertex["red"], vertex["green"], vertex["blue"] = colors[:, 0], colors[:, 1], colors[:, 2]
    with open(path, "wb") as f:
        f.write(header.encode("ascii"))
        f.write(vertex.tobytes())


def voxel_downsample(points, colors, voxel_size):
    if voxel_size <= 0:
        return points, colors
    keys = np.floor(points / voxel_size).astype(np.int64)
    _, unique_idx = np.unique(keys, axis=0, return_index=True)
    return points[unique_idx], colors[unique_idx]


def get_material_color(class_idx: int) -> tuple:
    cmap = cm.get_cmap('tab20')
    rgba = cmap(class_idx % 20)
    return (int(rgba[0] * 255), int(rgba[1] * 255), int(rgba[2] * 255))


class GroundedLanguageStream(LanguageStreamExtractor):
    """Language stream prompted with the object's bounding box."""

    def extract_features_with_box(self, image: Image.Image, bbox) -> torch.Tensor:
        return super().extract_features(image, prompt=grounded_material_prompt(bbox))


def index_instance_views(gt_mask_dir, rgb_dir, min_mask_area):
    """
    Map instance id -> list of that instance's views, biggest visible area first.

    Views whose visible mask is tiny are dropped: a handful of pixels of a heavily
    occluded object carries no material texture and only adds noise to the pooled
    feature.
    """
    instances = defaultdict(list)
    skipped = 0

    for fname in sorted(os.listdir(gt_mask_dir)):
        m = FRAME_OBJ_RE.match(fname)
        if not m:
            continue

        frame_id, inst_id = m.group(1), int(m.group(2))

        if find_image_path(rgb_dir, frame_id) is None:
            continue

        mask_path = os.path.join(gt_mask_dir, fname)
        mask_arr = np.array(Image.open(mask_path).convert("L")) > 127
        area = int(mask_arr.sum())

        if area < min_mask_area:
            skipped += 1
            continue

        instances[inst_id].append({
            "frame_id": frame_id,
            "mask_path": mask_path,
            "area": area,
            "bbox": mask_to_bbox(mask_arr),
        })

    for inst_id in instances:
        instances[inst_id].sort(key=lambda v: v["area"], reverse=True)

    return dict(sorted(instances.items())), skipped


def fuse_instance_features(views, rgb_dir, vision_stream, language_stream,
                           max_views, weighting, device):
    """
    Mean-pool vision and language embeddings over an instance's views.

    Area weighting makes a large, unoccluded observation count for more than a
    sliver seen edge-on. Views are already sorted largest-first, so capping at
    max_views keeps the most informative ones.
    """
    selected = views[:max_views] if max_views > 0 else views

    vis_feats, lang_feats, weights = [], [], []

    for view in selected:
        rgb_path = find_image_path(rgb_dir, view["frame_id"])
        rgb_pil = Image.open(rgb_path).convert("RGB")
        mask_pil = Image.open(view["mask_path"]).convert("L")

        v = vision_stream.extract_features(rgb_pil, mask=mask_pil, bbox=view["bbox"]).to(device)
        l = language_stream.extract_features_with_box(rgb_pil, bbox=view["bbox"]).to(device)

        vis_feats.append(v)
        lang_feats.append(l)
        weights.append(float(view["area"]) if weighting == "area" else 1.0)

        del v, l
        if device.type == "cuda":
            torch.cuda.empty_cache()

    w = torch.tensor(weights, dtype=torch.float32, device=device)
    w = w / w.sum().clamp(min=1e-8)

    # [V, D] -> weighted mean -> [1, D]
    vis_stack = torch.cat(vis_feats, dim=0).float()
    lang_stack = torch.cat(lang_feats, dim=0).float()

    fused_vis = (vis_stack * w[:, None]).sum(dim=0, keepdim=True)
    fused_lang = (lang_stack * w[:, None]).sum(dim=0, keepdim=True)

    return fused_vis, fused_lang, len(selected)


def main():
    parser = argparse.ArgumentParser("Multi-View GT Material Point Cloud Generator")
    parser.add_argument("--data_root", required=True)
    parser.add_argument("--scene", required=True)
    parser.add_argument("--gt_mask_folder", default="mask",
                        help="GT instance masks named <frame>_<inst>.png")
    parser.add_argument("--depth_folder", default="depth")
    parser.add_argument("--camera_json", default="scene_camera.json")

    parser.add_argument("--config", type=str, default="config/fmd_config.toml")
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--classes", type=str, required=True)
    parser.add_argument("--fusion", type=str, default="auto", choices=["auto", "mlp", "gated", "lmf"],
                        help="Head type. Default autodetects it from the checkpoint.")

    parser.add_argument("--max_views_per_instance", type=int, default=5,
                        help="Cap on views fused per object (largest visible area first). 0 = all.")
    parser.add_argument("--view_weighting", type=str, default="area", choices=["area", "uniform"])
    parser.add_argument("--min_mask_area", type=int, default=200,
                        help="Views with fewer visible pixels than this are ignored.")
    parser.add_argument("--confidence_threshold", type=float, default=0.35,
                        help="Instances below this softmax confidence are painted 'unknown' grey.")

    parser.add_argument("--pixel_stride", type=int, default=1)
    parser.add_argument("--min_depth", type=float, default=0.05)
    parser.add_argument("--max_depth", type=float, default=2.0)
    parser.add_argument("--voxel_size", type=float, default=0.0,
                        help="Optional voxel downsample in metres (0 disables).")
    parser.add_argument("--invert_extrinsics", action="store_true",
                        help="Treat cam_R/t as true world-to-camera and invert them. "
                             "GraspClutter6D needs them used directly, so leave this off.")
    parser.add_argument("--output_dir", default="results")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.output_dir, exist_ok=True)

    scene_dir = os.path.join(args.data_root, args.scene)
    rgb_dir = os.path.join(scene_dir, "rgb")
    depth_dir = resolve_scene_path(scene_dir, args.depth_folder, "--depth_folder")
    gt_mask_dir = resolve_scene_path(scene_dir, args.gt_mask_folder, "--gt_mask_folder")

    with open(resolve_scene_path(scene_dir, args.camera_json, "--camera_json")) as f:
        cam_data = json.load(f)
    with open(args.config, "rb") as f:
        pipeline_config = tomllib.load(f)
    with open(args.classes, "r") as f:
        class_names = json.load(f)["names"]

    instances, skipped_views = index_instance_views(gt_mask_dir, rgb_dir, args.min_mask_area)
    if not instances:
        print(f"No GT instance masks found in {gt_mask_dir}")
        return

    total_views = sum(len(v) for v in instances.values())
    print(f"\n--- Scene {args.scene}: {len(instances)} instances across {total_views} usable views "
          f"({skipped_views} views below {args.min_mask_area}px skipped) ---")

    print("Loading Dual-Stream Extractors...")
    vision_stream = VisionStreamExtractor()
    language_stream = GroundedLanguageStream()

    fusion_head, head_kind = load_fusion_head(
        args.ckpt,
        vision_dim=pipeline_config["model"]["vision_dim"],
        language_dim=pipeline_config["model"]["language_dim"],
        num_classes=pipeline_config["model"]["num_classes"],
        device=device,
        fusion_type=args.fusion,
    )
    print(f"Fusion head: {head_kind} (detected from checkpoint)")

    # ---- Stage 1: one fused material decision per physical object ----
    instance_labels = {}
    report = []

    with torch.no_grad():
        for inst_id, views in instances.items():
            fused_vis, fused_lang, n_used = fuse_instance_features(
                views, rgb_dir, vision_stream, language_stream,
                args.max_views_per_instance, args.view_weighting, device
            )

            logits = fusion_head(fused_vis, fused_lang)
            probs = torch.softmax(logits, dim=-1)
            confidence, class_idx = torch.max(probs, dim=-1)

            confidence = float(confidence.item())
            class_idx = int(class_idx.item())
            is_confident = confidence >= args.confidence_threshold

            instance_labels[inst_id] = {
                "class_idx": class_idx if is_confident else -1,
                "confidence": confidence,
            }

            name = class_names[class_idx] if is_confident else UNKNOWN_LABEL
            print(f"  Instance {inst_id:>3}: {name:>12}  "
                  f"(conf {confidence:.2f}, fused over {n_used}/{len(views)} views)")

            report.append({
                "instance_id": inst_id,
                "material": name,
                "argmax_material": class_names[class_idx],
                "confidence": confidence,
                "views_available": len(views),
                "views_fused": n_used,
                "below_threshold": not is_confident,
            })

    # ---- Stage 2: paint every view's points with that object's single label ----
    print("\nBack-projecting all views into a single world-frame cloud...")
    all_points, all_colors = [], []
    frames_used = set()

    for inst_id, views in instances.items():
        decision = instance_labels[inst_id]
        color = (get_material_color(decision["class_idx"])
                 if decision["class_idx"] >= 0 else UNKNOWN_COLOR)

        for view in views:
            frame_id = view["frame_id"]
            depth_path = find_image_path(depth_dir, frame_id)
            if depth_path is None:
                continue

            cam_entry = get_cam_entry(cam_data, frame_id)
            depth_m = load_depth_meters(depth_path, cam_entry.get("depth_scale", 1.0))
            points_world = backproject_depth_to_world(
                depth_m,
                cam_entry["cam_K"],
                cam_entry["cam_R_w2c"],
                cam_entry["cam_t_w2c"],
                treat_as_c2w=not args.invert_extrinsics,
            )

            mask_arr = np.array(Image.open(view["mask_path"]).convert("L")) > 127
            if mask_arr.shape != depth_m.shape:
                print(f"  [Skip] frame {frame_id} inst {inst_id}: mask {mask_arr.shape} "
                      f"!= depth {depth_m.shape}")
                continue

            sel = np.zeros_like(mask_arr)
            sel[::args.pixel_stride, ::args.pixel_stride] = True
            valid = mask_arr & sel & (depth_m > args.min_depth) & (depth_m < args.max_depth)

            ys, xs = np.where(valid)
            if len(ys) == 0:
                continue

            all_points.append(points_world[ys, xs])
            all_colors.append(np.tile(np.array(color, dtype=np.uint8), (len(ys), 1)))
            frames_used.add(frame_id)

    if not all_points:
        print("No points generated.")
        return

    points = np.concatenate(all_points, axis=0).astype(np.float32)
    colors = np.concatenate(all_colors, axis=0).astype(np.uint8)

    if args.voxel_size > 0:
        before = len(points)
        points, colors = voxel_downsample(points, colors, args.voxel_size)
        print(f"Voxel downsample @ {args.voxel_size} m: {before} -> {len(points)} points")

    out_ply = os.path.join(args.output_dir, f"{args.scene}_multiview_material_pcd.ply")
    write_ply(out_ply, points, colors)
    print(f"\nWrote {points.shape[0]} points from {len(frames_used)} frames to {out_ply}")

    legend = {name: get_material_color(idx) for idx, name in enumerate(class_names)}
    legend[UNKNOWN_LABEL] = UNKNOWN_COLOR

    n_unknown = sum(1 for r in report if r["below_threshold"])
    legend_path = os.path.join(args.output_dir, f"{args.scene}_multiview_material_legend.json")
    with open(legend_path, "w") as f:
        json.dump(
            {
                "colors": legend,
                "confidence_threshold": args.confidence_threshold,
                "instances": report,
                "num_instances": len(report),
                "num_unknown": n_unknown,
            },
            f,
            indent=2,
        )
    print(f"Wrote legend + per-instance report to {legend_path}")
    print(f"{len(report) - n_unknown}/{len(report)} instances labelled above the "
          f"{args.confidence_threshold} confidence threshold.")


if __name__ == "__main__":
    main()
