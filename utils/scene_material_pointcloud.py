import argparse
import torch
import numpy as np
from PIL import Image
import os
import sys
import json
import cv2
import tomli as tomllib
import matplotlib.cm as cm
import re
from torch.utils.data import Dataset, DataLoader

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.vision_stream import VisionStreamExtractor
from src.language_stream_quantized import LanguageStreamExtractor
from src.fusion_classifier import load_fusion_head
from utils.scene_paths import resolve_scene_path
from src.grounding import grounded_material_prompt

from groundingdino.util.inference import load_model as load_gdino_model, predict as gdino_predict, load_image
from segment_anything import sam_model_registry, SamPredictor

FRAME_OBJ_RE = re.compile(r"(\d+)_(\d+)\.(png|jpg|jpeg)")

def find_image_path(image_dir, frame_id_str):
    for ext in (".png", ".jpg", ".jpeg"):
        p = os.path.join(image_dir, frame_id_str + ext)
        if os.path.exists(p):
            return p
    return None

class InferenceDataset(Dataset):
    def __init__(self, data_root, scenes, gt_mask_folder, gsam_mask_subdir, crop_size, bbox_pad_frac, require_gt=False):
        self.data_root = data_root
        self.gt_mask_folder = gt_mask_folder
        self.gsam_mask_subdir = gsam_mask_subdir
        self.crop_size = crop_size
        self.bbox_pad_frac = bbox_pad_frac
        self.items = []
        
        for scene in scenes:
            noisy_dir = os.path.join(data_root, scene, gsam_mask_subdir)
            gt_dir = os.path.join(data_root, scene, gt_mask_folder)
            rgb_dir = os.path.join(data_root, scene, "rgb")
            if not os.path.isdir(noisy_dir):
                continue
            for fname in sorted(os.listdir(noisy_dir)):
                m = FRAME_OBJ_RE.match(fname)
                if not m:
                    continue
                frame_id = m.group(1)
                gt_path = os.path.join(gt_dir, fname)
                has_gt = os.path.isfile(gt_path)
                if require_gt and not has_gt:
                    continue
                if find_image_path(rgb_dir, frame_id) is None:
                    continue
                self.items.append((scene, frame_id, fname, has_gt))

        if not self.items:
            raise RuntimeError(f"No inference items found under {data_root} for scenes {scenes}.")
        
    def __len__(self):
            return len(self.items)

    def __getitem__(self, idx):
        scene, frame_id, fname, has_gt = self.items[idx]
        scene_dir = os.path.join(self.data_root, scene)

        # We return the paths instead of tensors so we can load full PIL images for Qwen
        noisy_path = os.path.join(scene_dir, self.gsam_mask_subdir, fname)
        rgb_path = find_image_path(os.path.join(scene_dir, "rgb"), frame_id)
        
        noisy_full = np.array(Image.open(noisy_path).convert("L")) > 127
        H, W = noisy_full.shape
        
        # Calculate bounding box from the mask for the VLM geometric prompt
        ys, xs = np.where(noisy_full)
        if len(ys) > 0:
            x0, y0, x1, y1 = xs.min(), ys.min(), xs.max(), ys.max()
        else:
            x0, y0, x1, y1 = 0, 0, W, H

        meta = {
            "scene": scene, "frame_id": frame_id, "fname": fname, 
            "H": H, "W": W, "bbox": (x0, y0, x1, y1), 
            "rgb_path": rgb_path, "noisy_path": noisy_path
        }
        return meta

def get_cam_entry(cam_data, frame_id_str):
    if frame_id_str in cam_data:
        return cam_data[frame_id_str]
    alt = str(int(frame_id_str))
    if alt in cam_data:
        return cam_data[alt]
    raise KeyError(f"Frame {frame_id_str} not found in scene_camera.json")

def load_depth_meters(depth_path, depth_scale):
    depth_raw = np.array(Image.open(depth_path)).astype(np.float64)
    depth_mm = depth_raw * depth_scale
    return depth_mm / 1000.0

def backproject_depth_to_world(depth_m, cam_K, cam_R_w2c, cam_t_w2c, assume_c2w=False):
    H, W = depth_m.shape
    K = np.asarray(cam_K, dtype=np.float64).reshape(3, 3)
    R = np.asarray(cam_R_w2c, dtype=np.float64).reshape(3, 3)
    t = np.asarray(cam_t_w2c, dtype=np.float64).reshape(3) / 1000.0
    
    fx, fy = K[0,0], K[1,1]
    cx, cy = K[0,2], K[1,2]
    
    us, vs = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
    x_cam = (us - cx) / fx * depth_m
    y_cam = (vs - cy) / fy * depth_m
    z_cam = depth_m
    pts_cam = np.stack([x_cam, y_cam, z_cam], axis=-1)
    
    if assume_c2w:
        pts_world = np.einsum("ij,hwj->hwi", R, pts_cam) + t[None, None, :]
        cam_center_world = t.copy()
    else:
        R_inv = R.T
        pts_world = np.einsum("ij,hwj->hwi", R_inv, pts_cam - t[None, None, :])
        cam_center_world = -R_inv @ t
        
    return pts_world.astype(np.float32), cam_center_world

def write_ply(path, points, colors):
    n = points.shape[0]
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {n}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property uchar red\n"
        "property uchar green\n"
        "property uchar blue\n"
        "end_header\n"
    )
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

class QwenSceneLanguageStream(LanguageStreamExtractor):
    def extract_features_with_box(self, image: Image.Image, bbox: list) -> torch.Tensor:
        # Shared with the cached training captions -- see src/grounding.py
        return super().extract_features(image, prompt=grounded_material_prompt(bbox))

def get_material_color(class_idx: int) -> tuple:
    cmap = cm.get_cmap('tab20')
    rgba = cmap(class_idx % 20)
    return (int(rgba[0] * 255), int(rgba[1] * 255), int(rgba[2] * 255)) # RGB format for PLY

def main():
    parser = argparse.ArgumentParser("Semantic Material Point Cloud via Multimodal Fusion")
    
    parser.add_argument("--data_root", required=True)
    parser.add_argument("--scene", required=True)
    parser.add_argument("--gsam_mask_subdir", default="gsam_mask")
    parser.add_argument("--gt_mask_folder", default="mask")
    parser.add_argument("--depth_folder", default="depth")
    parser.add_argument("--camera_json", default="scene_camera.json")
    parser.add_argument("--pixel_stride", type=int, default=2)
    parser.add_argument("--min_depth", type=float, default=0.05)
    parser.add_argument("--max_depth", type=float, default=2.0)
    parser.add_argument("--assume_c2w", action="store_true")
    parser.add_argument("--output_dir", default="pointcloud_output")
    
    # Material Pipeline arguments
    parser.add_argument("--config", type=str, default="../config/config.toml")
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--classes", type=str, default="../material_classes.json")
    
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    os.makedirs(args.output_dir, exist_ok=True)
    scene_dir = os.path.join(args.data_root, args.scene)
    depth_dir = resolve_scene_path(scene_dir, args.depth_folder, "--depth_folder")
    
    with open(resolve_scene_path(scene_dir, args.camera_json, "--camera_json")) as f:
        cam_data = json.load(f)
        
    with open(args.config, "rb") as f:
        pipeline_config = tomllib.load(f)
        
    with open(args.classes, "r") as f:
        class_names = json.load(f)["names"]

    print("Loading Dual-Stream Extractors (SAM/GDino not required; using precomputed masks)...")
    vision_stream = VisionStreamExtractor()
    language_stream = QwenSceneLanguageStream()
    
    fusion_head, head_kind = load_fusion_head(
        args.ckpt,
        vision_dim=pipeline_config["model"]["vision_dim"],
        language_dim=pipeline_config["model"]["language_dim"],
        num_classes=pipeline_config["model"]["num_classes"],
        device=device,
    )
    print(f"Fusion head: {head_kind} (detected from checkpoint)")

    # Initialize strictly with  InferenceDataset
    dataset = InferenceDataset(
        data_root=args.data_root, 
        scenes=[args.scene], 
        gt_mask_folder=args.gt_mask_folder,
        gsam_mask_subdir=args.gsam_mask_subdir, 
        crop_size=128, 
        bbox_pad_frac=0.2, 
        require_gt=False
    )
    
    print(f"Dataset Loaded: Extracting materials for {len(dataset)} object masks...")

    # Dictionary to store HxW semantic maps per frame to maintain alignment
    frame_semantic_maps = {}

    with torch.no_grad():
        for i in range(len(dataset)):
            meta = dataset[i]
            frame_id = meta["frame_id"]
            H, W = meta["H"], meta["W"]
            
            rgb_pil = Image.open(meta["rgb_path"]).convert("RGB")
            mask_pil = Image.open(meta["noisy_path"]).convert("L")
            
            # Predict Material Class
            vis_feat = vision_stream.extract_features(rgb_pil, mask=mask_pil).to(device)
            lang_feat = language_stream.extract_features_with_box(rgb_pil, bbox=meta["bbox"]).to(device)
            
            logits = fusion_head(vis_feat, lang_feat)
            class_idx = torch.argmax(logits, dim=-1).item()
            
            del vis_feat, lang_feat, logits
            torch.cuda.empty_cache()
            
            # Record the classification strictly mapped to the original gsam_mask geometry
            if frame_id not in frame_semantic_maps:
                frame_semantic_maps[frame_id] = np.full((H, W), -1, dtype=np.int32)
                
            mask_bool = np.array(mask_pil) > 127
            frame_semantic_maps[frame_id][mask_bool] = class_idx
            
            print(f"Processed Object in Frame {frame_id} -> {class_names[class_idx]}")


    print("\nStarting 3D Backprojection...")
    all_points = []
    all_colors = []
    
    for frame_id in sorted(frame_semantic_maps.keys()):
        depth_path = find_image_path(depth_dir, frame_id)
        if depth_path is None: 
            continue
            
        cam_entry = get_cam_entry(cam_data, frame_id)
        depth_scale = cam_entry.get("depth_scale", 1.0)
        depth_m = load_depth_meters(depth_path, depth_scale)
        
        points_world, _ = backproject_depth_to_world(
            depth_m, cam_entry["cam_K"], 
            cam_entry["cam_R_w2c"], 
            cam_entry["cam_t_w2c"], 
            args.assume_c2w
        )

        semantic_ids = frame_semantic_maps[frame_id]
        
        valid_depth = (depth_m > args.min_depth) & (depth_m < args.max_depth)
        sel = np.zeros_like(valid_depth)
        sel[::args.pixel_stride, ::args.pixel_stride] = True
        
        # Only project geometry that was explicitly masked and classified
        valid = valid_depth & sel & (semantic_ids >= 0) 
        
        ys, xs = np.where(valid)
        if len(ys) == 0: 
            continue
            
        pts = points_world[ys, xs]
        ids_here = semantic_ids[ys, xs]
        
        colors = np.zeros((len(ys), 3), dtype=np.uint8)
        for class_idx in np.unique(ids_here):
            colors[ids_here == class_idx] = get_material_color(class_idx)

        all_points.append(pts)
        all_colors.append(colors)

    if not all_points:
        print("No points generated.")
        return

    points = np.concatenate(all_points, axis=0).astype(np.float32)
    colors = np.concatenate(all_colors, axis=0).astype(np.uint8)
    
    out_path = os.path.join(args.output_dir, f"{args.scene}_material_pointcloud.ply")
    write_ply(out_path, points, colors)
    
    # Generate Legend mapping Color (RGB) -> Material Name for 3D Viewers
    legend = {}
    for idx, name in enumerate(class_names):
        legend[name] = get_material_color(idx)
        
    legend_path = os.path.join(args.output_dir, f"{args.scene}_material_legend.json")
    with open(legend_path, "w") as f:
        json.dump(legend, f, indent=2)
        
    print(f"Wrote Material Color Legend to {legend_path}")

if __name__ == "__main__":
    main()