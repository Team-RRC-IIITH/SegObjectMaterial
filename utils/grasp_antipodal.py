"""
Material-aware antipodal grasps on a GraspClutter6D scene (demo).

    pixi run python utils/grasp_antipodal.py --scene 000000

Pipeline (CPU only, reads the dataset, writes results/grasps/<scene>/):
  1. Fuse each object's point cloud from several calibrated views (GT visible
     masks, eroded so depth-bleed at silhouettes does not create fake surfaces),
     because a single top view never sees the far side an antipodal grasp needs.
  2. Estimate normals (PCA over neighbours), oriented toward the camera that saw
     each point.
  3. Antipodal sampling: from a seed contact p1, look along the inward normal for
     the far surface point p2 whose normal faces the other way, within the
     gripper's opening.
  4. Force closure (Nguyen 1988, two soft-ish point contacts with Coulomb
     friction): the grasp axis must lie inside BOTH friction cones,
        angle(axis, inward normal at p_i) <= atan(mu_i).
     mu_i comes from the MATERIAL predicted at each contact (part material where
     the contact lands on a predicted part, else the object's body material) --
     this is where the material pipeline changes the grasp.
  5. Collision check of a Franka-sized parallel-jaw gripper, fully open, against
     the whole scene (all objects + bin/table), over approach directions
     around the grasp axis; top-down approaches preferred.
  6. Rank (friction margin, approach, distance to the object centre) and render.

Materials come from a part_material_image.py --save_masks run on the reference
frame (default: results/partmaterial_vlm_3d), matched to GT instances by mask IoU.
"""

import argparse
import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.spatial import cKDTree

from utils.part_material_pointcloud import backproject, load_depth_meters, write_ply

# Rough dry friction coefficients against a rubber-padded gripper finger. Coarse,
# literature-order values -- the point is the RELATIVE ordering (glass/metal slip,
# rubber/fabric grip). Edit to taste; --uniform_mu gives the material-blind baseline.
FRICTION = {"fabric": 0.6, "foliage": 0.5, "glass": 0.3, "leather": 0.6, "metal": 0.35,
            "paper": 0.45, "plastic": 0.4, "stone": 0.5, "water": 0.2, "wood": 0.5}

GRIPPER = dict(max_width=0.08,      # Franka Hand opening (m)
               finger_len=0.045,    # along the approach direction
               finger_thick=0.010,  # along the closing axis
               finger_wide=0.020,   # lateral
               palm_depth=0.020,
               depths=(0.030, 0.022, 0.015, 0.008),  # fingertip reach past the contact line,
                                                     # tried deepest (most stable) first
               pre_open=0.030)      # opening = object width + this (not always the full 8 cm)


# ----------------------------------------------------------------------------- data
def camera(cam, fid):
    e = cam[str(fid)]
    R = np.asarray(e["cam_R_w2c"], float).reshape(3, 3)       # used as camera-to-world (GC6D)
    t = np.asarray(e["cam_t_w2c"], float).reshape(3) / 1000.0
    return e, R, t


def voxel_down(P, size, *extra):
    keys = np.floor(P / size).astype(np.int64)
    _, idx = np.unique(keys, axis=0, return_index=True)
    return (P[idx],) + tuple(x[idx] for x in extra)


def fuse_objects(scene_dir, n_inst, frames, cam, erode, stride, voxel, return_bg_rgb=False,
                 bg_stride=6, bg_voxel=0.005):
    pts = [[] for _ in range(n_inst)]
    eye = [[] for _ in range(n_inst)]
    col = [[] for _ in range(n_inst)]
    bg, bgc = [], []
    for fid in frames:
        e, R, t = camera(cam, fid)
        depth = load_depth_meters(f"{scene_dir}/depth/{fid:06d}.png", e.get("depth_scale", 1.0))
        world = backproject(depth, e["cam_K"], e["cam_R_w2c"], e["cam_t_w2c"])
        rgb = np.asarray(Image.open(f"{scene_dir}/rgb/{fid:06d}.png").convert("RGB").resize(
            depth.shape[::-1]))
        valid = (depth > 0.1) & (depth < 2.0)
        any_obj = np.zeros_like(valid)
        for i in range(n_inst):
            p = f"{scene_dir}/mask_visib/{fid:06d}_{i:06d}.png"
            if not os.path.exists(p):
                continue
            m = np.array(Image.open(p).convert("L")) > 127
            any_obj |= m
            m = ndimage.binary_erosion(m, iterations=erode) & valid
            sel = np.zeros_like(m)
            sel[::stride, ::stride] = m[::stride, ::stride]
            if sel.any():
                pts[i].append(world[sel])
                eye[i].append(np.repeat(t[None], sel.sum(), 0))
                col[i].append(rgb[sel])
        b = valid & ~ndimage.binary_dilation(any_obj, iterations=4)
        sb = np.zeros_like(b)
        sb[::bg_stride, ::bg_stride] = b[::bg_stride, ::bg_stride]
        bg.append(world[sb])
        bgc.append(rgb[sb])
    objs = []
    for i in range(n_inst):
        if not pts[i]:
            objs.append(None)
            continue
        P, E, C = voxel_down(np.concatenate(pts[i]), voxel, np.concatenate(eye[i]),
                             np.concatenate(col[i]))
        # radius outlier removal: registration noise between views leaves strays
        cnt = np.array([len(x) for x in cKDTree(P).query_ball_point(P, r=2.2 * voxel)])
        keep = cnt >= 6
        objs.append(dict(P=P[keep], eye=E[keep], rgb=C[keep]))
    bgP, bgC = voxel_down(np.concatenate(bg), bg_voxel, np.concatenate(bgc))
    if return_bg_rgb:
        return objs, bgP, bgC
    return objs, bgP


def normals(P, eye, k=30):
    _, nn = cKDTree(P).query(P, k=min(k, len(P)))
    Q = P[nn] - P[nn].mean(1, keepdims=True)
    w, v = np.linalg.eigh(np.einsum("nki,nkj->nij", Q, Q))
    N = v[:, :, 0]                                       # smallest eigenvalue
    flip = np.einsum("ni,ni->n", N, eye - P) < 0         # face the camera that saw it
    N[flip] *= -1
    curv = w[:, 0] / np.maximum(w.sum(1), 1e-12)         # surface variation
    return N, curv


def fit_up(bgP, cams, iters=300, thr=0.006, seed=0):
    """Dominant plane (bin floor / table) normal, pointing toward the cameras."""
    rng = np.random.default_rng(seed)
    best, bn = 0, None
    for _ in range(iters):
        a, b, c = bgP[rng.choice(len(bgP), 3, replace=False)]
        n = np.cross(b - a, c - a)
        if np.linalg.norm(n) < 1e-9:
            continue
        n /= np.linalg.norm(n)
        inl = (np.abs((bgP - a) @ n) < thr).sum()
        if inl > best:
            best, bn = inl, n
    if bn @ (cams.mean(0) - bgP.mean(0)) < 0:
        bn = -bn
    return bn


# ----------------------------------------------------------------------- materials
def match_materials(scene_dir, ref_fid, n_inst, masks_npz):
    """GT instance -> (object name, body material, [(part mask, part material)])."""
    z = np.load(masks_npz)
    meta = json.loads(str(z["meta"]))
    if (meta.get("scene"), meta.get("frame_id")) != (os.path.basename(scene_dir), f"{ref_fid:06d}"):
        raise SystemExit(f"{masks_npz} is not scene {os.path.basename(scene_dir)} frame {ref_fid:06d}")
    names, labels = meta["objects"], meta.get("object_labels") or [""] * len(meta["objects"])
    parts = list(zip(meta["parts"], z["part_masks"]))
    out = {}
    for i in range(n_inst):
        gt = np.array(Image.open(f"{scene_dir}/mask_visib/{ref_fid:06d}_{i:06d}.png").convert("L")) > 127
        ious = [(gt & m).sum() / max((gt | m).sum(), 1) for m in z["object_masks"]]
        j = int(np.argmax(ious))
        if ious[j] < 0.5:
            out[i] = dict(name=f"inst{i}", material=None, iou=float(ious[j]), parts=[])
            continue
        rest = next(p for p, _ in parts if p["name"] == names[j] and p.get("rest"))
        out[i] = dict(name=labels[j] or names[j], material=rest["material"], iou=float(ious[j]),
                      parts=[(m, p["material"], p["concept"]) for p, m in parts
                             if p["name"] == names[j] and not p.get("rest")])
    return out


def project(P, cam, fid):
    e, R, t = camera(cam, fid)
    K = np.asarray(e["cam_K"], float).reshape(3, 3)
    pc = (P - t) @ R                                     # world -> camera
    uv = pc[:, :2] / pc[:, 2:3] * [K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]]
    return uv, pc[:, 2]


def contact_material(p, info, cam, ref_fid, ref_depth):
    """Part material if the contact is visible in the reference frame on a part mask."""
    if info["material"] is None:
        return None, None
    uv, zc = project(p[None], cam, ref_fid)
    (u, v), z = uv[0], zc[0]
    H, W = ref_depth.shape
    ui, vi = int(round(u)), int(round(v))
    if 0 <= vi < H and 0 <= ui < W and abs(ref_depth[vi, ui] - z) < 0.01:
        for m, mat, concept in info["parts"]:
            if m[vi, ui]:
                return mat, concept
    return info["material"], "body"


# -------------------------------------------------------------------------- grasps
def antipodal_pairs(P, N, curv, rng, n_seeds, g, line_tol=0.004, max_curv=0.12):
    tree = cKDTree(P)
    flat = np.flatnonzero(curv < max_curv)               # avoid edges/corners as seeds
    if len(flat) == 0:
        return []
    seeds = rng.choice(flat, min(n_seeds, len(flat)), replace=False)
    w_max = g["max_width"] - 0.004
    out = []
    for i in seeds:
        d = -N[i]
        idx = np.asarray(tree.query_ball_point(P[i] + d * w_max / 2, r=w_max / 2 + line_tol))
        if len(idx) == 0:
            continue
        v = P[idx] - P[i]
        t = v @ d
        perp = np.linalg.norm(v - t[:, None] * d, axis=1)
        ok = (t > 0.006) & (t < w_max) & (perp < line_tol) & (N[idx] @ d > 0.5) & (curv[idx] < max_curv)
        if ok.any():
            out.append((int(i), int(idx[ok][np.argmax(t[ok])])))
    return out


def gripper_boxes(c, a, b, g, width, ins):
    """Finger and palm boxes in the grasp frame: x along a, y along b (approach), z lateral.
    `ins` = how far the fingertips reach past the contact line."""
    L, th, wd, pd = g["finger_len"], g["finger_thick"], g["finger_wide"], g["palm_depth"]
    h = width / 2
    return [((h, h + th), (-(L - ins), ins), (-wd / 2, wd / 2)),
            ((-h - th, -h), (-(L - ins), ins), (-wd / 2, wd / 2)),
            ((-h - th, h + th), (-(L - ins) - pd, -(L - ins)), (-wd / 2, wd / 2))]


def collides(scene_tree, scenePts, c, a, b, g, width, ins, tol=4):
    e = np.cross(a, b)
    reach = np.sqrt((width / 2 + g["finger_thick"]) ** 2 + (g["finger_len"] + g["palm_depth"]) ** 2
                    + g["finger_wide"] ** 2)
    idx = scene_tree.query_ball_point(c, r=reach)
    if not idx:
        return False
    X = (scenePts[idx] - c) @ np.stack([a, b, e], 1)
    hits = 0
    for (x0, x1), (y0, y1), (z0, z1) in gripper_boxes(c, a, b, g, width, ins):
        hits += ((X[:, 0] > x0) & (X[:, 0] < x1) & (X[:, 1] > y0) & (X[:, 1] < y1)
                 & (X[:, 2] > z0) & (X[:, 2] < z1)).sum()
    return hits >= tol


def plan(objs, infos, bgP, up, cam, ref_fid, ref_depth, g, rng, n_seeds, uniform_mu, n_approach=16,
         hit_tol=4, all_approaches=False, max_tilt_deg=75.0):
    """One grasp per antipodal pair (its best approach); with all_approaches=True,
    one per collision-free approach direction -- more, varied grasps (for figures)."""
    scene = np.concatenate([bgP] + [o["P"] for o in objs if o is not None])
    stree = cKDTree(scene)
    grasps, stats = [], {}
    for i, o in enumerate(objs):
        if o is None or len(o["P"]) < 50:
            continue
        P, N, curv = o["P"], o["N"], o["curv"]
        centre = P.mean(0)
        pairs = antipodal_pairs(P, N, curv, rng, n_seeds, g)
        s = dict(pairs=len(pairs), fc_material=0, fc_uniform=0, collision_free=0)
        for i1, i2 in pairs:
            p1, p2 = P[i1], P[i2]
            a = (p2 - p1) / np.linalg.norm(p2 - p1)
            th1 = np.arccos(np.clip(a @ -N[i1], -1, 1))      # inside cone at p1
            th2 = np.arccos(np.clip(-a @ -N[i2], -1, 1))     # inside cone at p2
            m1, part1 = contact_material(p1, infos[i], cam, ref_fid, ref_depth)
            m2, part2 = contact_material(p2, infos[i], cam, ref_fid, ref_depth)
            if uniform_mu:                                   # material-blind baseline
                mu1 = mu2 = uniform_mu
            else:                                            # unmatched object -> neutral 0.5
                mu1 = FRICTION[m1] if m1 else 0.5
                mu2 = FRICTION[m2] if m2 else 0.5
            fc_u = max(th1, th2) <= np.arctan(0.5)
            margin = min(np.arctan(mu1) - th1, np.arctan(mu2) - th2)
            s["fc_uniform"] += bool(fc_u)
            if margin < 0:
                continue
            s["fc_material"] += 1
            width = np.linalg.norm(p2 - p1)
            c = (p1 + p2) / 2
            u = np.cross(a, up)
            if np.linalg.norm(u) < 1e-6:
                u = np.cross(a, [1.0, 0, 0])
            u /= np.linalg.norm(u)
            v = np.cross(a, u)
            opening = min(g["max_width"], width + g["pre_open"])
            if width > g["max_width"] - 0.004:
                continue
            best, found = None, []
            for phi in np.linspace(0, 2 * np.pi, n_approach, endpoint=False):
                b = np.cos(phi) * u + np.sin(phi) * v           # approach direction, into the object
                down = b @ -up
                if down < np.cos(np.radians(max_tilt_deg)):    # never from below / grazing the table
                    continue
                for ins in g["depths"]:                        # deepest collision-free insertion
                    if not collides(stree, scene, c, a, b, g, opening, ins, tol=hit_tol):
                        key = down + 4.0 * ins                 # prefer top-down and deep fingers
                        found.append((b, down, ins, key))
                        if best is None or key > best[3]:
                            best = (b, down, ins, key)
                        break
            if best is None:
                continue
            s["collision_free"] += 1
            for b, down, ins, _ in (found if all_approaches else [best]):
                off = np.linalg.norm(centre - c)                 # grasp near the centre: less torque
                score = (margin / np.arctan(0.6)) + 0.3 * down + 0.3 * (1 - min(off / 0.05, 1)) \
                    + 0.2 * ins / max(g["depths"])
                grasps.append(dict(inst=i, name=infos[i]["name"], score=float(score), margin_deg=float(np.degrees(margin)),
                                   width=float(width), opening=float(opening), insertion=float(ins),
                                   center=c.tolist(), axis=a.tolist(), approach=b.tolist(),
                                   contacts=[p1.tolist(), p2.tolist()], normals=[N[i1].tolist(), N[i2].tolist()],
                                   cone_angle_deg=[float(np.degrees(th1)), float(np.degrees(th2))],
                                   materials=[m1, m2], parts=[part1, part2], mu=[float(mu1), float(mu2)]))
        stats[i] = s
    return grasps, stats


def top_per_object(grasps, k, min_sep=0.015):
    out = {}
    for gr in sorted(grasps, key=lambda x: -x["score"]):
        lst = out.setdefault(gr["inst"], [])
        if len(lst) < k and all(np.linalg.norm(np.subtract(gr["center"], x["center"])) > min_sep for x in lst):
            lst.append(gr)
    return out


# --------------------------------------------------------------------------- render
def pad_footprint(c, a, b, box):
    """Finger pad as seen from above: closing-axis x lateral extent, at the contact plane."""
    (x0, x1), _, (z0, z1) = box
    e = np.cross(a, b)
    return np.array([c + x * a + z * e for x, z in ((x0, z0), (x1, z0), (x1, z1), (x0, z1))])


def box_corners(c, a, b, box):
    (x0, x1), (y0, y1), _ = box
    return np.array([c + x * a + y * b for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))])


def draw_2d(rgb, best, infos, cam, ref_fid, g, colors, out):
    fig, ax = plt.subplots(figsize=(19, 11))
    ax.imshow(rgb)
    ax.set_xticks([]); ax.set_yticks([])
    cmap = plt.get_cmap("RdYlGn")
    scores = [gr["score"] for lst in best.values() for gr in lst] or [0, 1]
    lo, hi = min(scores), max(scores)
    for i, lst in best.items():
        for rank, gr in enumerate(lst):
            c, a, b = (np.array(gr[k]) for k in ("center", "axis", "approach"))
            col = cmap(0.15 + 0.8 * (gr["score"] - lo) / max(hi - lo, 1e-9))
            lw = 3.0 if rank == 0 else 1.4
            for box in gripper_boxes(c, a, b, g, gr["width"] + 0.004, gr["insertion"])[:2]:
                uv, _ = project(pad_footprint(c, a, b, box), cam, ref_fid)
                ax.fill(*np.vstack([uv, uv[:1]]).T, color=col, alpha=0.45 if rank == 0 else 0.25, lw=0)
                ax.plot(*np.vstack([uv, uv[:1]]).T, color="black", lw=0.6 * lw)
            uvc, _ = project(np.array(gr["contacts"]), cam, ref_fid)
            ax.plot(uvc[:, 0], uvc[:, 1], "-", color=col, lw=lw)
            ax.plot(uvc[:, 0], uvc[:, 1], "o", ms=6 if rank == 0 else 3, mfc="white", mec="black")
            if rank == 0:
                m = "/".join(dict.fromkeys(x for x in gr["materials"] if x))
                ax.text(uvc[:, 0].mean(), uvc[:, 1].mean() - 18,
                        f"{i}: {gr['name']}\n{m} mu={min(gr['mu']):.2f}  margin {gr['margin_deg']:.0f}°",
                        fontsize=7.5, ha="center", va="bottom",
                        bbox=dict(fc="white", alpha=0.8, pad=1.0, ec="none"))
    none = [i for i in infos if i not in best]
    ax.set_title(f"Material-aware antipodal grasps, force closure + collision-free (scene, frame {ref_fid:06d})\n"
                 f"{len(best)} objects grasped (best thick, 2 alternatives thin; colour = score)   |   "
                 f"no valid grasp: {', '.join(infos[i]['name'] for i in none) or 'none'}", fontsize=12)
    plt.tight_layout()
    plt.savefig(out, dpi=110, bbox_inches="tight")
    plt.close(fig)


def draw_3d(objs, infos, bgP, best, up, g, out):
    z = up / np.linalg.norm(up)
    x = np.cross([0, 1.0, 0], z); x /= np.linalg.norm(x); y = np.cross(z, x)
    Rm = np.stack([x, y, z], 1)                         # world -> plot frame (up = +z)
    allP = np.concatenate([o["P"] for o in objs if o is not None])
    ctr = allP.mean(0)
    fig = plt.figure(figsize=(16, 8))
    for k, (el, az) in enumerate([(55, -60), (25, 30)]):
        ax = fig.add_subplot(1, 2, k + 1, projection="3d")
        near = bgP[np.linalg.norm(bgP - ctr, axis=1) < 0.35]
        Bp = (near - ctr) @ Rm
        ax.scatter(*Bp[::3].T, s=0.3, c="#bbbbbb", alpha=0.4)
        for i, o in enumerate(objs):
            if o is None:
                continue
            Pp = (o["P"][::2] - ctr) @ Rm
            mat = infos[i]["material"]
            ax.scatter(*Pp.T, s=0.6, c=[o.get("color", (0.4, 0.4, 0.4))])
        for i, lst in best.items():
            gr = lst[0]
            c, a, b = (np.array(gr[q]) for q in ("center", "axis", "approach"))
            for box in gripper_boxes(c, a, b, g, gr["width"] + 0.004, gr["insertion"]):
                cs = box_corners(c, a, b, box)
                cs = (np.vstack([cs, cs[:1]]) - ctr) @ Rm
                ax.plot(*cs.T, color="#00a000", lw=1.6)
            cc = (np.array(gr["contacts"]) - ctr) @ Rm
            ax.plot(*cc.T, color="black", lw=1.2)
        ax.view_init(el, az)
        ax.set_box_aspect((1, 1, 0.5))
        lim = 0.22
        ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_zlim(-0.05, 0.17)
        ax.set_axis_off()
    from matplotlib.patches import Patch
    used = sorted({infos[i]["material"] for i, o in enumerate(objs) if o is not None and infos[i]["material"]})
    fig.legend(handles=[Patch(color=objs[next(i for i in range(len(objs)) if objs[i] is not None
                                              and infos[i]["material"] == m)]["color"],
                              label=f"{m} (mu {FRICTION[m]})") for m in used]
               + [Patch(color="#00a000", label="gripper (best grasp)")],
               loc="lower center", ncol=len(used) + 1, fontsize=11, frameon=False)
    fig.suptitle("Fused object clouds (coloured by predicted body material) and best grasp per object",
                 fontsize=13)
    plt.tight_layout()
    plt.savefig(out, dpi=110, bbox_inches="tight")
    plt.close(fig)


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data_root", default="/scratch2/GraspClutter6D-2/scenes")
    ap.add_argument("--scene", default="000000")
    ap.add_argument("--ref_frame", type=int, default=1, help="frame the materials were predicted on")
    ap.add_argument("--masks", default="results/partmaterial_vlm_3d/000000_000001_part_material_masks.npz")
    ap.add_argument("--slots", type=int, nargs="+", default=[1, 0],
                    help="camera slots to fuse (fid %% 4); 1 and 0 register best (3-7 mm)")
    ap.add_argument("--seeds", type=int, default=1500, help="antipodal seed contacts per object")
    ap.add_argument("--top_k", type=int, default=3)
    ap.add_argument("--uniform_mu", type=float, default=0.0,
                    help="material-blind baseline: one friction coefficient everywhere")
    ap.add_argument("--output_dir", default="results/grasps")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    scene_dir = os.path.join(args.data_root, args.scene)
    out = os.path.join(args.output_dir, args.scene)
    os.makedirs(out, exist_ok=True)
    cam = json.load(open(f"{scene_dir}/scene_camera.json"))
    gt = json.load(open(f"{scene_dir}/scene_gt.json"))
    n_inst = len(gt[str(args.ref_frame)])
    frames = sorted(int(f) for f in cam if int(f) > 0 and int(f) % 4 in args.slots
                    and os.path.exists(f"{scene_dir}/depth/{int(f):06d}.png"))
    print(f"[fuse] scene {args.scene}: {n_inst} instances, {len(frames)} views (slots {args.slots})")
    objs, bgP = fuse_objects(scene_dir, n_inst, frames, cam, erode=3, stride=2, voxel=0.0025)
    infos = match_materials(scene_dir, args.ref_frame, n_inst, os.path.join(ROOT, args.masks))
    z = np.load(os.path.join(ROOT, args.masks))
    colors = json.loads(str(z["meta"]))["colors"]
    for i, o in enumerate(objs):
        if o is None:
            continue
        o["N"], o["curv"] = normals(o["P"], o["eye"])
        mat = infos[i]["material"]
        o["color"] = np.array(colors.get(mat, [110, 110, 110])) / 255.0
        print(f"  inst {i:2d} {infos[i]['name'][:28]:28s} {len(o['P']):6d} pts  material {mat} "
              f"(IoU {infos[i]['iou']:.2f})")
    cams = np.array([camera(cam, f)[2] for f in frames])
    up = fit_up(bgP, cams)
    e = cam[str(args.ref_frame)]
    ref_depth = load_depth_meters(f"{scene_dir}/depth/{args.ref_frame:06d}.png", e.get("depth_scale", 1.0))

    grasps, stats = plan(objs, infos, bgP, up, cam, args.ref_frame, ref_depth, GRIPPER, rng,
                         args.seeds, args.uniform_mu)
    best = top_per_object(grasps, args.top_k)
    print(f"\n{'inst':>4} {'object':28s} {'pairs':>5} {'FC uniform mu=.5':>16} {'FC material':>11} "
          f"{'+collision-free':>15}  best grasp")
    for i, s in stats.items():
        b = best.get(i, [None])[0]
        desc = (f"score {b['score']:.2f}, margin {b['margin_deg']:.0f}°, w {b['width']*100:.1f} cm, "
                f"{'/'.join(x or '?' for x in b['materials'])}" if b else "--")
        print(f"{i:4d} {infos[i]['name'][:28]:28s} {s['pairs']:5d} {s['fc_uniform']:16d} "
              f"{s['fc_material']:11d} {s['collision_free']:15d}  {desc}")

    tag = f"_uniform{args.uniform_mu:g}" if args.uniform_mu else ""
    rgb = Image.open(f"{scene_dir}/rgb/{args.ref_frame:06d}.png").convert("RGB")
    draw_2d(rgb, best, infos, cam, args.ref_frame, GRIPPER, colors, f"{out}/grasps_2d{tag}.png")
    draw_3d(objs, infos, bgP, best, up, GRIPPER, f"{out}/grasps_3d{tag}.png")
    json.dump(dict(scene=args.scene, ref_frame=args.ref_frame, views=frames, gripper=GRIPPER,
                   friction=FRICTION if not args.uniform_mu else {"*": args.uniform_mu},
                   up=up.tolist(), stats={str(k): v for k, v in stats.items()},
                   best={str(k): v for k, v in best.items()}, all_grasps=len(grasps)),
              open(f"{out}/grasps{tag}.json", "w"), indent=1)
    # point cloud: objects by material + best gripper fingers sampled as points
    P = np.concatenate([o["P"] for o in objs if o is not None])
    C = np.concatenate([np.tile((o["color"] * 255).astype(np.uint8), (len(o["P"]), 1))
                        for o in objs if o is not None])
    gp, gc = [], []
    for lst in best.values():
        gr = lst[0]
        c, a, b = (np.array(gr[q]) for q in ("center", "axis", "approach"))
        e3 = np.cross(a, b)
        for (x0, x1), (y0, y1), (z0, z1) in gripper_boxes(c, a, b, GRIPPER, gr["width"] + 0.004,
                                                           gr["insertion"]):
            g3 = np.stack(np.meshgrid(np.linspace(x0, x1, 4), np.linspace(y0, y1, 12),
                                      np.linspace(z0, z1, 6)), -1).reshape(-1, 3)
            gp.append(c + g3 @ np.stack([a, b, e3]))
            gc.append(np.tile([0, 200, 0], (len(g3), 1)))
    write_ply(f"{out}/grasps{tag}.ply", np.concatenate([P] + gp).astype(np.float32),
              np.concatenate([C] + gc).astype(np.uint8))
    print(f"\nwrote {out}/grasps_2d{tag}.png, grasps_3d{tag}.png, grasps{tag}.json, grasps{tag}.ply")


if __name__ == "__main__":
    main()
