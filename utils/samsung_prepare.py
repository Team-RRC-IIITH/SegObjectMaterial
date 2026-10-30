"""
Lay out one Samsung_dataset scene so the part+material pipeline can read it.

The pipeline scripts read GraspClutter6D's layout (rgb/, depth/, scene_camera.json).
Samsung_dataset is laid out differently and ships no intrinsics file, so this writes,
for the chosen image of each camera:

    <out>/<scene>/rgb/cam<c>_<idx>.png      tray crop, upscaled
    <out>/<scene>/depth/cam<c>_<idx>.png    same crop, same upscale (nearest), mm
    <out>/<scene>/scene_camera.json         cam_K for the crop, depth_scale, extrinsics
    <out>/<scene>/sources.json              original files, ROI, upscale, how K/extrinsics were got
    <out>/<scene>/roi_cam<c>_<idx>.png      the original frame with the ROI drawn, to check it

    python utils/samsung_prepare.py --scene scene001          (driven by utils/part_samsung.sh)

Dataset facts this relies on (measured on all 15 scenes, 2026-10-30):
  * camera_<c>/images/camera_<c>_<timestamp>.png  RGB 1280x720; depth/ has the same names,
    16-bit, MILLIMETRES (depth/1000 == the .pcd's z exactly), 0 / 65535 = no reading.
    The scenes are static: every frame's depth matches the camera's .pcd.
  * No intrinsics file. pointclouds/camera_<c>.pcd is ORGANISED (1280x720, one point per
    pixel), so u = fx*x/z + cx is fitted exactly (0.000 px residual): fx 641.60 fy 640.86
    cx 652.59 cy 360.33 on every camera of every scene checked.
  * transformation/T_cam<c>_cam1.txt maps camera <c> INTO camera_1 (verified: 4-8 mm on
    scenes 001-003, inverted 9-17 cm off). BUT on scenes 005-015 it does not align with
    the scene's own point clouds (13-19 cm in either direction): the rig appears to have
    moved without the files being updated. So the transform is checked against the .pcd
    files every time and used only if it aligns; otherwise each camera stays in its own
    frame. One file contains "0.89, 0.05" (a stray comma), hence the lenient parser.

Why crop: the tray is ~10-25 % of these wide shots, so objects are ~40x40 px (under SAM 3's
2000 px minimum at 1280x720) and the room (laptop, chairs, cables) would be detected as
items too. --roi auto finds the tray with SAM 3 and crops to it; --upscale enlarges the crop.
cam_K is shifted and scaled to match, so the point cloud stays metric and correct.
"""

import argparse
import json
import os
import re
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
from PIL import Image, ImageDraw

ALIGN_OK_MM = 25.0      # median NN distance below which a camera transform is trusted


def read_organised_pcd(path):
    """xyz (H, W, 3) float32 of a binary organised PCD with fields x y z rgb."""
    raw = open(path, "rb").read()
    head = raw[:raw.index(b"DATA binary\n")].decode("ascii", "replace")
    w = int(re.search(r"^WIDTH (\d+)", head, re.M).group(1))
    h = int(re.search(r"^HEIGHT (\d+)", head, re.M).group(1))
    fields = re.search(r"^FIELDS (.+)$", head, re.M).group(1).split()
    if h == 1 or fields[:3] != ["x", "y", "z"]:
        raise ValueError(f"{path}: not an organised x y z cloud")
    data = raw[raw.index(b"DATA binary\n") + 12:]
    return np.frombuffer(data[:w * h * 4 * len(fields)], np.float32).reshape(h, w, len(fields))[..., :3]


def intrinsics_from_pcd(xyz):
    """Fit u = fx*x/z + cx, v = fy*y/z + cy over valid pixels. Returns (K, max px residual).
    The .pcd puts pixel centres at integer u; this pipeline's back-projection uses u + 0.5
    (pixel corners at integers), hence the +0.5 on cx, cy."""
    z = xyz[..., 2]
    ok = np.isfinite(z) & (z > 0)
    v, u = np.nonzero(ok)
    x, y, z = xyz[..., 0][ok], xyz[..., 1][ok], z[ok]
    one = np.ones_like(z)
    fx, cx = np.linalg.lstsq(np.stack([x / z, one], 1), u.astype(float), rcond=None)[0]
    fy, cy = np.linalg.lstsq(np.stack([y / z, one], 1), v.astype(float), rcond=None)[0]
    resid = max(np.abs(fx * x / z + cx - u).max(), np.abs(fy * y / z + cy - v).max())
    return np.array([[fx, 0, cx + 0.5], [0, fy, cy + 0.5], [0, 0, 1]]), float(resid)


def read_transform_txt(path):
    vals = [float(t) for t in re.split(r"[\s,]+", open(path).read().strip())]
    if len(vals) != 16:
        raise ValueError(f"{path}: expected a 4x4 matrix, got {len(vals)} numbers")
    return np.array(vals).reshape(4, 4)


def check_alignment(cloud_c, cloud_1, T, step=11):
    """Median distance (mm) from camera c's points, mapped by T, to camera_1's points."""
    from scipy.spatial import cKDTree

    def pts(a):
        a = a.reshape(-1, 3)
        return a[np.isfinite(a).all(1) & (a[:, 2] > 0) & (a[:, 2] < 2.0)][::step]
    p = pts(cloud_c)
    return float(1000 * np.median(cKDTree(pts(cloud_1)).query(p @ T[:3, :3].T + T[:3, 3])[0]))


def find_tray(rgb, prompt, threshold, models, pad):
    """Box around the best SAM 3 mask for `prompt` (e.g. the tray), padded; None if none fits."""
    from utils.part_common import _sam3_masks
    W, H = rgb.size
    found = [(s, m) for s, m in _sam3_masks(*models, rgb, prompt, threshold)
             if 0.01 <= m.sum() / (W * H) <= 0.85]
    if not found:
        return None, 0.0
    score, m = max(found, key=lambda t: t[0])
    ys, xs = np.where(m)
    pw, ph = int((xs.max() - xs.min()) * pad), int((ys.max() - ys.min()) * pad)
    return (max(0, int(xs.min()) - pw), max(0, int(ys.min()) - ph),
            min(W, int(xs.max()) + 1 + pw), min(H, int(ys.max()) + 1 + ph)), score


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="/media/ennovatex/Extreme SSD/Samsung_dataset")
    ap.add_argument("--scene", required=True, help="e.g. scene001")
    ap.add_argument("--cameras", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--frame_index", type=int, default=0,
                    help="which image of each camera, in timestamp order (0 = first)")
    ap.add_argument("--out", required=True, help="frames root; writes <out>/<scene>/")
    ap.add_argument("--roi", choices=["auto", "full"], default="auto",
                    help="auto = crop to the --roi_prompt mask SAM 3 finds; full = whole frame")
    ap.add_argument("--roi_prompt", default="tray")
    ap.add_argument("--roi_threshold", type=float, default=0.4)
    ap.add_argument("--roi_pad", type=float, default=0.06, help="padding, fraction of the box size")
    ap.add_argument("--upscale", type=float, default=2.0)
    args = ap.parse_args()

    src_dir = os.path.join(args.dataset, args.scene)
    if not os.path.isdir(src_dir):
        raise SystemExit(f"no scene {src_dir}")
    out = os.path.join(args.out, args.scene)
    for d in ("rgb", "depth"):
        os.makedirs(os.path.join(out, d), exist_ok=True)

    clouds = {c: read_organised_pcd(os.path.join(src_dir, "pointclouds", f"camera_{c}.pcd"))
              for c in sorted(set(args.cameras) | {1})}
    models = None
    if args.roi == "auto":
        from utils.part_common import load_sam3
        models = load_sam3()

    cams, sources = {}, {}
    for c in args.cameras:
        img_dir = os.path.join(src_dir, f"camera_{c}", "images")
        images = sorted(os.listdir(img_dir), key=lambda f: int(re.sub(r"\D", "", f) or 0))
        if args.frame_index >= len(images):
            raise SystemExit(f"camera_{c} has {len(images)} images; --frame_index {args.frame_index}")
        name = images[args.frame_index]
        fid = f"cam{c}_{args.frame_index:03d}"
        rgb = Image.open(os.path.join(img_dir, name)).convert("RGB")
        depth = np.array(Image.open(os.path.join(src_dir, f"camera_{c}", "depth", name)))
        W, H = rgb.size

        K, resid = intrinsics_from_pcd(clouds[c])
        if resid > 0.05:
            raise SystemExit(f"camera_{c}.pcd: intrinsics fit residual {resid:.3f} px -- not a "
                             f"pinhole-organised cloud; this script's assumptions do not hold")

        if c == 1:
            T, how, err = np.eye(4), "camera_1 is the reference frame", 0.0
        else:
            T = read_transform_txt(os.path.join(src_dir, "transformation", f"T_cam{c}_cam1.txt"))
            err = check_alignment(clouds[c], clouds[1], T)
            if err <= ALIGN_OK_MM:
                how = f"transformation/T_cam{c}_cam1.txt (aligns: median {err:.1f} mm)"
            else:
                how = (f"OWN camera frame: transformation/T_cam{c}_cam1.txt does not align with "
                       f"this scene's point clouds (median {err:.0f} mm)")
                print(f"  WARNING camera_{c}: {how}", flush=True)
                T = np.eye(4)

        roi, roi_score = (0, 0, W, H), None
        if models is not None:
            box, roi_score = find_tray(rgb, args.roi_prompt, args.roi_threshold, models, args.roi_pad)
            if box is None:
                print(f"  WARNING camera_{c}: SAM 3 found no '{args.roi_prompt}' -- using the full frame",
                      flush=True)
            else:
                roi = box
        x0, y0, x1, y1 = roi
        s = args.upscale
        size = (round((x1 - x0) * s), round((y1 - y0) * s))
        rgb_c = rgb.crop(roi).resize(size, Image.LANCZOS)
        depth_c = Image.fromarray(depth[y0:y1, x0:x1].astype(np.uint16)).resize(size, Image.NEAREST)
        rgb_c.save(os.path.join(out, "rgb", f"{fid}.png"))
        depth_c.save(os.path.join(out, "depth", f"{fid}.png"))

        # crop shifts the principal point, upscale scales everything (pixel-corner coordinates)
        Kc = K.copy()
        Kc[0, 0] *= s; Kc[1, 1] *= s
        Kc[0, 2] = (K[0, 2] - x0) * s; Kc[1, 2] = (K[1, 2] - y0) * s
        cams[fid] = dict(cam_K=Kc.ravel().tolist(), depth_scale=1.0,
                         cam_R_w2c=T[:3, :3].ravel().tolist(),     # GC6D naming, used as camera-to-world
                         cam_t_w2c=(T[:3, 3] * 1000).tolist())     # mm, as in GC6D
        sources[fid] = dict(rgb=os.path.join(img_dir, name),
                            depth=os.path.join(src_dir, f"camera_{c}", "depth", name),
                            camera=c, frame_index=args.frame_index, roi_xyxy=list(roi),
                            roi_prompt_score=roi_score, upscale=s, size=list(size),
                            K_original=K.ravel().tolist(), K_fit_residual_px=resid, extrinsics=how)

        prev = rgb.copy()
        ImageDraw.Draw(prev).rectangle(roi, outline=(255, 40, 40), width=4)
        prev.save(os.path.join(out, f"roi_{fid}.png"))
        print(f"  {fid}: {name}  roi {roi}"
              + (f" ('{args.roi_prompt}' {roi_score:.2f})" if roi_score else "")
              + f" -> {size[0]}x{size[1]}", flush=True)

    # merge with frames prepared earlier for this scene (other cameras / frame indices)
    for fname, new in (("scene_camera.json", cams), ("sources.json", sources)):
        path = os.path.join(out, fname)
        old = json.load(open(path)) if os.path.exists(path) else {}
        json.dump({**old, **new}, open(path, "w"), indent=1)
    print(f"prepared {len(cams)} frames in {out}")


if __name__ == "__main__":
    main()
