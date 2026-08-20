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

from groundingdino.util.inference import load_model as load_gdino_model, predict as gdino_predict, load_image
from segment_anything import sam_model_registry, SamPredictor

def find_image_path(image_dir, frame_id_str):
    for ext in (".png", ".jpg", ".jpeg"):
        p = os.path.join(image_dir, frame_id_str + ext)
        if os.path.exists(p):
            return p
    return None

def get_cam_entry(cam_data, frame_id_str):
    if frame_id_str in cam_data: return cam_data[frame_id_str]
    alt = str(int(frame_id_str))
    if alt in cam_data: 
        return cam_data[alt]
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
    parser = argparse.ArgumentParser("Single Frame Semantic Point Cloud Generator")
    parser.add_argument("--data_root", required=True)
    parser.add_argument("--scene", required=True)
    parser.add_argument("--frame_id", required=True, help="Specific frame to process (e.g., 000001)")
    parser.add_argument("--depth_folder", default="depth")
    parser.add_argument("--camera_json", default="scene_camera.json")
    
    parser.add_argument("--config", type=str, default="../config/config.toml")
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--classes", type=str, default="../material_classes.json")
    parser.add_argument("--gdino_config", type=str, required=True)
    parser.add_argument("--gdino_weights", type=str, required=True)
    parser.add_argument("--sam_weights", type=str, required=True)
    parser.add_argument("--prompt", type=str, default="all physical objects")
    
    parser.add_argument("--pixel_stride", type=int, default=1) # Default to dense for 1 frame
    parser.add_argument("--assume_c2w", action="store_true")
    parser.add_argument("--output_dir", default="pointcloud_output")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.output_dir, exist_ok=True)
    
    scene_dir = os.path.join(args.data_root, args.scene)
    rgb_dir = os.path.join(scene_dir, "rgb")
    depth_dir = os.path.join(scene_dir, args.depth_folder)

    rgb_path = find_image_path(rgb_dir, args.frame_id)
    depth_path = find_image_path(depth_dir, args.frame_id)
    if not rgb_path or not depth_path:
        raise FileNotFoundError(f"Could not find RGB or Depth for frame {args.frame_id} in {scene_dir}")

    with open(os.path.join(scene_dir, args.camera_json)) as f:
        cam_data = json.load(f)
    with open(args.config, "rb") as f:
        pipeline_config = tomllib.load(f)
    with open(args.classes, "r") as f:
        class_names = json.load(f)["names"]

    print(f"\n--- Processing Single Frame: {args.frame_id} ---")
    
    print("Loading GroundingDINO and SAM...")
    gdino = load_gdino_model(args.gdino_config, args.gdino_weights)
    sam = sam_model_registry["vit_b"](checkpoint=args.sam_weights).to(device)
    sam_predictor = SamPredictor(sam)
    
    image_source, image_tensor = load_image(rgb_path)
    h, w, _ = image_source.shape
    
    with torch.no_grad():
        boxes, _, _ = gdino_predict(gdino, image_tensor, args.prompt, 0.3, 0.25)
        
    if len(boxes) == 0:
        print("No objects detected. Exiting.")
        return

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
        
    gdino.to("cpu")
    sam.to("cpu")
    torch.cuda.empty_cache()
    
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
            
            semantic_ids[mask_bool] = class_idx
            print(f"  -> Object {i+1} Material: {class_names[class_idx]}")
            
            del vis_feat, lang_feat, logits
            torch.cuda.empty_cache()
            
    print("Backprojecting to 3D Space...")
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
        
    out_ply = os.path.join(args.output_dir, f"{args.scene}_frame_{args.frame_id}_pcd.ply")
    write_ply(out_ply, pts, colors)
    print(f"\nWrote {pts.shape[0]} points to {out_ply}")

    legend = {name: get_material_color(idx) for idx, name in enumerate(class_names)}
    legend_path = os.path.join(args.output_dir, f"{args.scene}_frame_{args.frame_id}_legend.json")
    with open(legend_path, "w") as f:
        json.dump(legend, f, indent=2)
    print(f"Wrote legend to {legend_path}")

if __name__ == "__main__":
    main()