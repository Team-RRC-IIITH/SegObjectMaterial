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

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.vision_stream import VisionStreamExtractor
from src.language_stream_quantized import LanguageStreamExtractor
from src.fusion_classifier import MaterialClassificationHead

from groundingdino.util.inference import load_model as load_gdino_model, predict as gdino_predict, load_image
from segment_anything import sam_model_registry, SamPredictor

FRAME_OBJ_RE = re.compile(r"(\d+)_(\d+)\.(png|jpg|jpeg)")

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
        xmin, ymin, xmax, ymax = [int(v) for v in bbox]
        prompt = (f"Analyze the image. There is a specific object located within the bounding box "
                  f"coordinates: [xmin: {xmin}, ymin: {ymin}, xmax: {xmax}, ymax: {ymax}]. "
                  f"Describe the material composition of this specific object.")
        return super().extract_features(image, prompt=prompt)

def get_material_color(class_idx: int) -> tuple:
    cmap = cm.get_cmap('tab20')
    rgba = cmap(class_idx % 20)
    return (int(rgba[0] * 255), int(rgba[1] * 255), int(rgba[2] * 255)) # RGB format for PLY

def main():
    parser = argparse.ArgumentParser("Build a Semantic Material Point Cloud via Multimodal Fusion")
    parser.add_argument("--data_root", required=True, help="Folder containing scene subfolders.")
    parser.add_argument("--scene", required=True, help="Single scene id to process.")
    parser.add_argument("--depth_folder", default="depth")
    parser.add_argument("--camera_json", default="scene_camera.json")
    parser.add_argument("--pixel_stride", type=int, default=2)
    parser.add_argument("--min_depth", type=float, default=0.05)
    parser.add_argument("--max_depth", type=float, default=2.0)
    parser.add_argument("--voxel_size", type=float, default=0.005)
    parser.add_argument("--output_dir", default="pointcloud_output")
    parser.add_argument("--assume_c2w", action="store_true")
    parser.add_argument("--depth_scale_override", type=float, default=None)
    
    # New Material Pipeline arguments
    parser.add_argument("--config", type=str, default="../config/config.toml")
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--classes", type=str, default="../material_classes.json")
    parser.add_argument("--gdino_config", type=str, required=True)
    parser.add_argument("--gdino_weights", type=str, required=True)
    parser.add_argument("--sam_weights", type=str, required=True)
    parser.add_argument("--prompt", type=str, default="all physical objects")
    
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    os.makedirs(args.output_dir, exist_ok=True)
    scene_dir = os.path.join(args.data_root, args.scene)
    depth_dir = os.path.join(scene_dir, args.depth_folder)
    rgb_dir = os.path.join(scene_dir, "rgb")
    
    with open(os.path.join(scene_dir, args.camera_json)) as f:
        cam_data = json.load(f)
        
    with open(args.config, "rb") as f:
        pipeline_config = tomllib.load(f)
        
    with open(args.classes, "r") as f:
        class_names = json.load(f)["names"]

    print("Loading Dual-Stream Extractors...")
    vision_stream = VisionStreamExtractor()
    language_stream = QwenSceneLanguageStream()
    
    fusion_head = MaterialClassificationHead(
        vision_dim=pipeline_config["model"]["vision_dim"],
        language_dim=pipeline_config["model"]["language_dim"],
        num_classes=pipeline_config["model"]["num_classes"]
    ).to(device)
    fusion_head.load_state_dict(torch.load(args.ckpt, map_location=device))
    fusion_head.eval()
    
    print("Loading Grounding Models...")
    gdino = load_gdino_model(args.gdino_config, args.gdino_weights)
    sam = sam_model_registry["vit_b"](checkpoint=args.sam_weights).to(device)
    sam_predictor = SamPredictor(sam)
    
    all_points = []
    all_colors = []
    
    # Iterate over available frames in the RGB folder
    frame_files = sorted([f for f in os.listdir(rgb_dir) if f.endswith(('.png', '.jpg'))])
    
    for frame_name in frame_files:
        frame_id = os.path.splitext(frame_name)[0]
        rgb_path = os.path.join(rgb_dir, frame_name)
        depth_path = os.path.join(depth_dir, frame_name.replace('jpg', 'png')) # Match extension
        
        if not os.path.exists(depth_path):
            continue
            
        print(f"\nProcessing Frame: {frame_id}")
        
        # 2D Inference: Detect & segment
        image_source, image_tensor = load_image(rgb_path)
        with torch.no_grad():
            boxes, _, _ = gdino_predict(gdino, image_tensor, args.prompt, 0.3, 0.25)
            
        if len(boxes) == 0:
            continue
            
        h, w, _ = image_source.shape
        cxcywh = boxes * torch.Tensor([w, h, w, h])
        boxes_abs = torch.empty_like(cxcywh)
        boxes_abs[:, 0] = cxcywh[:, 0] - cxcywh[:, 2] / 2
        boxes_abs[:, 1] = cxcywh[:, 1] - cxcywh[:, 3] / 2
        boxes_abs[:, 2] = cxcywh[:, 0] + cxcywh[:, 2] / 2
        boxes_abs[:, 3] = cxcywh[:, 1] + cxcywh[:, 3] / 2

        sam_predictor.set_image(image_source)
        masks = []
        for box in boxes_abs:
            mask, _, _ = sam_predictor.predict(box=box.cpu().numpy(), multimask_output=False)
            masks.append(mask[0])
            
        # Offload for VRAM safety
        gdino.to("cpu")
        sam.to("cpu")
        torch.cuda.empty_cache()
        
        image_pil = Image.fromarray(image_source)
        semantic_ids = np.full((h, w), -1, dtype=np.int32)
        
        with torch.no_grad():
            for i, mask_bool in enumerate(masks):
                box = boxes_abs[i].tolist()
                mask_pil = Image.fromarray((mask_bool * 255).astype(np.uint8), mode="L")
                
                vis_feat = vision_stream.extract_features(image_pil, mask=mask_pil).to(device)
                lang_feat = language_stream.extract_features_with_box(image_pil, bbox=box).to(device)
                
                logits = fusion_head(vis_feat, lang_feat)
                class_idx = torch.argmax(logits, dim=-1).item()
                
                # Overwrite pixels in the tracking map with the detected material class ID
                semantic_ids[mask_bool] = class_idx
                
        gdino.to(device)
        sam.to(device)
        
        # 3D Geometric Projection
        try:
            cam_entry = get_cam_entry(cam_data, frame_id)
        except KeyError as e:
            print(f"  [skip] frame {frame_id}: {e}")
            continue
        depth_scale = args.depth_scale_override if args.depth_scale_override else cam_entry.get("depth_scale", 1.0)
        depth_m = load_depth_meters(depth_path, depth_scale)
        
        points_world, _ = backproject_depth_to_world(
            depth_m, cam_entry["cam_K"], cam_entry["cam_R_w2c"], cam_entry["cam_t_w2c"], 
            args.assume_c2w
        )

        valid_depth = (depth_m > args.min_depth) & (depth_m < args.max_depth)
        sel = np.zeros_like(valid_depth)
        sel[::args.pixel_stride, ::args.pixel_stride] = True
        valid = valid_depth & sel & (semantic_ids >= 0) # Only project labeled material points
        
        ys, xs = np.where(valid)
        if len(ys) == 0:
            continue
            
        pts = points_world[ys, xs]
        ids_here = semantic_ids[ys, xs]
        
        colors = np.zeros((len(ys), 3), dtype=np.uint8)
        for class_idx in np.unique(ids_here):
            mask = (ids_here == class_idx)
            colors[mask] = get_material_color(class_idx)

        all_points.append(pts)
        all_colors.append(colors)
        print(f"  -> Projected {len(ys)} material points to world coordinates.")

    if not all_points:
        print("No points generated.")
        return

    # Downsample and Save 
    points = np.concatenate(all_points, axis=0).astype(np.float32)
    colors = np.concatenate(all_colors, axis=0).astype(np.uint8)
    
    if args.voxel_size > 0:
        points, colors = voxel_downsample(points, colors, args.voxel_size)

    out_path = os.path.join(args.output_dir, f"{args.scene}_material_pointcloud.ply")
    write_ply(out_path, points, colors)
    print(f"\nWrote {points.shape[0]} material-colored points to {out_path}")

    # Generate Legend mapping Color -> Material Name for CloudCompare
    legend = {}
    for idx, name in enumerate(class_names):
        legend[name] = get_material_color(idx)
    with open(os.path.join(args.output_dir, f"{args.scene}_material_legend.json"), "w") as f:
        json.dump(legend, f, indent=2)

if __name__ == "__main__":
    main()