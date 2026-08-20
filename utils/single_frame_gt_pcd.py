import argparse
import torch
import numpy as np
from PIL import Image
import os
import sys
import json
import tomli as tomllib
import matplotlib.cm as cm


sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.vision_stream import VisionStreamExtractor
from src.language_stream_quantized import LanguageStreamExtractor
from src.fusion_classifier import MaterialClassificationHead

def find_image_path(image_dir, frame_id_str):
    for ext in (".png", ".jpg", ".jpeg"):
        p = os.path.join(image_dir, frame_id_str + ext)
        if os.path.exists(p):
            return p
    return None

def get_cam_entry(cam_data, frame_id_str):
    if frame_id_str in cam_data: return cam_data[frame_id_str]
    alt = str(int(frame_id_str))
    if alt in cam_data: return cam_data[alt]
    raise KeyError(f"Frame {frame_id_str} not found in scene_camera.json")

def load_depth_meters(depth_path, depth_scale):
    depth_raw = np.array(Image.open(depth_path)).astype(np.float64)
    return (depth_raw * depth_scale) / 1000.0

def backproject_depth_to_world(depth_m, cam_K, cam_R_w2c, cam_t_w2c, assume_c2w=False):
    H, W = depth_m.shape
    K = np.asarray(cam_K, dtype=np.float64).reshape(3, 3)
    R = np.asarray(cam_R_w2c, dtype=np.float64).reshape(3, 3)
    t = np.asarray(cam_t_w2c, dtype=np.float64).reshape(3) / 1000.0  

    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]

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
    return (int(rgba[0] * 255), int(rgba[1] * 255), int(rgba[2] * 255))


def main():
    parser = argparse.ArgumentParser("Single Frame GT Material Point Cloud Generator")
    parser.add_argument("--data_root", required=True)
    parser.add_argument("--scene", required=True)
    parser.add_argument("--frame_id", required=True, help="Specific frame to process (e.g., 000003)")
    parser.add_argument("--depth_folder", default="depth")
    parser.add_argument("--gt_mask_folder", default="mask", help="Folder containing ground truth masks")
    parser.add_argument("--camera_json", default="scene_camera.json")
    
    parser.add_argument("--config", type=str, default="../config/config.toml")
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--classes", type=str, default="../material_classes.json")
    
    parser.add_argument("--pixel_stride", type=int, default=1)
    parser.add_argument("--assume_c2w", action="store_true")
    parser.add_argument("--output_dir", default="pointcloud_output")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.output_dir, exist_ok=True)
    
    scene_dir = os.path.join(args.data_root, args.scene)
    rgb_dir = os.path.join(scene_dir, "rgb")
    depth_dir = os.path.join(scene_dir, args.depth_folder)
    gt_mask_dir = os.path.join(scene_dir, args.gt_mask_folder)

    # Validate Files
    rgb_path = find_image_path(rgb_dir, args.frame_id)
    depth_path = find_image_path(depth_dir, args.frame_id)
    if not rgb_path or not depth_path:
        raise FileNotFoundError(f"Could not find RGB or Depth for frame {args.frame_id} in {scene_dir}")

    # Gather all object masks for this specific frame
    mask_files = sorted([f for f in os.listdir(gt_mask_dir) if f.startswith(f"{args.frame_id}_") and f.endswith(('.png', '.jpg', '.tif'))])
    
    if not mask_files:
        print(f"No Ground Truth masks found for frame {args.frame_id} in {gt_mask_dir}")
        return

    with open(os.path.join(scene_dir, args.camera_json)) as f:
        cam_data = json.load(f)
    with open(args.config, "rb") as f:
        pipeline_config = tomllib.load(f)
    with open(args.classes, "r") as f:
        class_names = json.load(f)["names"]

    print(f"\n--- Processing Single Frame (GT Masks): {args.frame_id} ---")
    print(f"Found {len(mask_files)} objects.")

    # Load Dual-Stream Extractors (Lightweight VRAM profile)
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

    rgb_pil = Image.open(rgb_path).convert("RGB")
    w, h = rgb_pil.size
    semantic_ids = np.full((h, w), -1, dtype=np.int32)

    # Iterate through GT Masks and Classify
    with torch.no_grad():
        for i, mask_fname in enumerate(mask_files):
            mask_path = os.path.join(gt_mask_dir, mask_fname)
            mask_pil = Image.open(mask_path).convert("L")
            mask_np = np.array(mask_pil) > 127
            
            # Extract precise bounding box from the GT mask for Qwen prompting
            ys, xs = np.where(mask_np)
            if len(ys) == 0:
                print(f"  -> Object {i+1} ({mask_fname}) is completely empty. Skipping.")
                continue
            
            bbox = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]
            
            # Extract features and classify
            vis_feat = vision_stream.extract_features(rgb_pil, mask=mask_pil).to(device)
            lang_feat = language_stream.extract_features_with_box(rgb_pil, bbox=bbox).to(device)
            
            logits = fusion_head(vis_feat, lang_feat)
            class_idx = torch.argmax(logits, dim=-1).item()
            
            semantic_ids[mask_np] = class_idx
            print(f"  -> Object {i+1} ({mask_fname}) Material: {class_names[class_idx]}")
            
            del vis_feat, lang_feat, logits
            torch.cuda.empty_cache()

    # 3D Backprojection
    print("\nBackprojecting GT Geometry to 3D Space...")
    cam_entry = get_cam_entry(cam_data, args.frame_id)
    depth_m = load_depth_meters(depth_path, cam_entry.get("depth_scale", 1.0))
    
    points_world, _ = backproject_depth_to_world(
        depth_m, cam_entry["cam_K"], cam_entry["cam_R_w2c"], cam_entry["cam_t_w2c"], args.assume_c2w
    )

    sel = np.zeros_like(depth_m, dtype=bool)
    sel[::args.pixel_stride, ::args.pixel_stride] = True
    valid = (depth_m > 0) & sel & (semantic_ids >= 0)

    ys, xs = np.where(valid)
    pts = points_world[ys, xs]
    ids_here = semantic_ids[ys, xs]
    
    colors = np.zeros((len(ys), 3), dtype=np.uint8)
    for class_idx in np.unique(ids_here):
        colors[ids_here == class_idx] = get_material_color(class_idx)

    # Save Outputs
    out_ply = os.path.join(args.output_dir, f"{args.scene}_frame_{args.frame_id}_GT_pcd.ply")
    write_ply(out_ply, pts, colors)
    print(f"Wrote {pts.shape[0]} mathematically pristine GT points to {out_ply}")

    legend = {name: get_material_color(idx) for idx, name in enumerate(class_names)}
    legend_path = os.path.join(args.output_dir, f"{args.scene}_frame_{args.frame_id}_GT_legend.json")
    with open(legend_path, "w") as f:
        json.dump(legend, f, indent=2)
    print(f"Wrote legend to {legend_path}")

if __name__ == "__main__":
    main()