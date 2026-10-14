"""
Teaser figure: many antipodal, force-closure, collision-free grasps on a
GraspClutter6D scene, rendered from a virtual oblique camera.

    pixi run python utils/grasp_teaser.py --scene 000000

Grasp generation reuses utils/grasp_antipodal.py (multi-view fused object
clouds, antipodal sampling, two-contact force closure, gripper collision check)
with ONE friction coefficient everywhere (--mu) -- no material model.

The real GC6D cameras are all within ~24 deg of straight down, where a top-down
gripper collapses to two dots. So the fused, RGB-coloured cloud is re-rendered
from a virtual camera (--elev, --azim) with a z-buffer, and each grasp is drawn
as the usual parallel-jaw "U": two fingers, the palm bar and an approach stem.
CPU only; reads the dataset, writes results/grasps/<scene>/teaser*.png.
"""

import argparse
import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage

import utils.grasp_antipodal as G

GRIPPERS = {
    # Franka Hand: 8 cm opening -- big flat boxes and pitchers are out of reach
    "franka": dict(G.GRIPPER),
    # Robotiq 2F-140: 14 cm stroke, longer fingers
    "robotiq140": dict(max_width=0.14, finger_len=0.065, finger_thick=0.014, finger_wide=0.027,
                       palm_depth=0.030, depths=(0.045, 0.035, 0.025, 0.015, 0.008), pre_open=0.030),
}


def select_diverse(grasps, k, min_sep, min_angle_deg=25.0):
    """Best-first per object; keep a grasp if it is far from every kept one in
    position, OR differs enough in closing axis / approach direction."""
    cos_t = np.cos(np.radians(min_angle_deg))
    out = {}
    for gr in sorted(grasps, key=lambda x: -x["score"]):
        kept = out.setdefault(gr["inst"], [])
        if len(kept) >= k:
            continue
        ok = True
        for q in kept:
            near = np.linalg.norm(np.subtract(gr["center"], q["center"])) < min_sep
            same_axis = abs(np.dot(gr["axis"], q["axis"])) > cos_t
            same_app = np.dot(gr["approach"], q["approach"]) > cos_t
            if near and same_axis and same_app:
                ok = False
                break
        if ok:
            kept.append(gr)
    return {i: v for i, v in out.items() if v}


def look_at(eye, target, up):
    f = target - eye
    f /= np.linalg.norm(f)
    r = np.cross(f, up)
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    return np.stack([r, -u, f])          # rows: camera x (right), y (down), z (forward)


def render(P, C, R, eye, f, W, H, splat=2):
    """Z-buffered point splatting. Returns image, depth buffer and projector."""
    pc = (P - eye) @ R.T
    keep = pc[:, 2] > 0.05
    pc, C = pc[keep], C[keep]
    u = f * pc[:, 0] / pc[:, 2] + W / 2
    v = f * pc[:, 1] / pc[:, 2] + H / 2
    order = np.argsort(-pc[:, 2])                    # far first, near overwrites
    u, v, z, C = u[order], v[order], pc[order, 2], C[order]
    img = np.full((H, W, 3), 246, np.uint8)
    zb = np.full((H, W), np.inf)
    offs = [(dx, dy) for dx in range(-splat, splat + 1) for dy in range(-splat, splat + 1)
            if dx * dx + dy * dy <= splat * splat + 1]
    for dx, dy in offs:
        ui, vi = np.round(u).astype(int) + dx, np.round(v).astype(int) + dy
        ok = (ui >= 0) & (ui < W) & (vi >= 0) & (vi < H)
        ui, vi, zz, cc = ui[ok], vi[ok], z[ok], C[ok]
        nearer = zz < zb[vi, ui]
        img[vi[nearer], ui[nearer]] = cc[nearer]
        zb[vi[nearer], ui[nearer]] = zz[nearer]
    # fill single-pixel holes left between splats
    hole = ~np.isfinite(zb)
    if hole.any():
        filled = np.stack([ndimage.grey_closing(img[..., k], size=3) for k in range(3)], -1)
        img[hole] = filled[hole]

    def proj(X):
        q = (np.atleast_2d(X) - eye) @ R.T
        return np.stack([f * q[:, 0] / q[:, 2] + W / 2, f * q[:, 1] / q[:, 2] + H / 2], 1), q[:, 2]

    return img, zb, proj


def virtual_camera(objs, up, args):
    """Oblique look-at camera around the objects' centre (shared by every teaser)."""
    allP = np.concatenate([o["P"] for o in objs if o is not None])
    target = allP.mean(0)
    x = np.cross(up, [1.0, 0, 0]); x /= np.linalg.norm(x); y = np.cross(up, x)
    el, az = np.radians(args.elev), np.radians(args.azim)
    eye = target + args.dist * (np.cos(el) * (np.cos(az) * x + np.sin(az) * y) + np.sin(el) * up)
    return target, x, y, eye, look_at(eye, target, up), 0.95 * args.width


def background_mask(bgP, target, up, x, y, args):
    """Background points to draw: within bg_radius, and inside the bin unless --keep_table."""
    near = np.linalg.norm(bgP - target, axis=1) < args.bg_radius
    if not args.keep_table:
        # Bin footprint = oriented rectangle around its walls, in the plane
        # perpendicular to up. Rim region only: the table and bin floor sit at
        # about the same height, and a slight table tilt lifts far table points
        # past a low threshold.
        hb = (bgP - target) @ up
        walls = bgP[near & (hb - np.percentile(hb[near], 5) > 0.12)]
        flat = lambda X: np.stack([(X - target) @ x, (X - target) @ y], 1)
        W2 = flat(walls)
        m2 = W2.mean(0)
        _, vecs = np.linalg.eigh(np.cov((W2 - m2).T))
        wc = (W2 - m2) @ vecs
        lo_, hi_ = np.percentile(wc, 1, axis=0) - 0.01, np.percentile(wc, 99, axis=0) + 0.01
        bc = (flat(bgP) - m2) @ vecs
        near &= np.all((bc >= lo_) & (bc <= hi_), axis=1)
    return near


def render_scene(objs, bg_pts, colours, eye, target, R, fpx, args):
    """Shade (background flat, objects by normal) and splat. `colours` = background
    colours followed by each object's colours, in objs order."""
    P = np.concatenate([bg_pts] + [o["P"] for o in objs if o is not None])
    light = (eye - target) / np.linalg.norm(eye - target)
    shade = [np.full(len(bg_pts), 0.85)]
    for o in objs:
        if o is not None:
            shade.append(0.62 + 0.38 * np.clip(np.abs(o["N"] @ light), 0, 1))
    C = (np.asarray(colours, float) * np.concatenate(shade)[:, None]).clip(0, 255).astype(np.uint8)
    # splat about one voxel's footprint so surfaces read solid, not grainy
    splat = int(np.ceil(0.5 * fpx * 0.0025 / args.dist)) + 1
    return render(P, C, R, eye, fpx, args.width, args.height, splat=splat)


def crop_window(zb, args):
    """Whole canvas, or (--autocrop) the rendered scene's box at the canvas aspect.
    Depends only on geometry, so every teaser of one scene/camera crops identically."""
    if not args.autocrop:
        return 0, args.width, args.height, 0
    ys, xs = np.nonzero(np.isfinite(zb))
    cx, cy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
    half_w = max(xs.max() - xs.min(), (ys.max() - ys.min()) * args.width / args.height) / 2 * 1.04
    half_h = half_w * args.height / args.width
    return cx - half_w, cx + half_w, cy + half_h, cy - half_h


def save_view(img, window, args, path, draw=None):
    """Save `img` seen through `window` at the canvas size -- the same way for every
    teaser, so separately rendered figures overlay pixel for pixel."""
    x0, x1, y0, y1 = window
    fig = plt.figure(figsize=(args.width / 100, args.height / 100), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(img)
    ax.set_axis_off()
    if draw is not None:
        draw(ax)
    ax.set_xlim(x0, x1); ax.set_ylim(y0, y1)
    fig.savefig(path, dpi=100)
    plt.close(fig)


def gripper_lines(gr, g):
    """U-shaped gripper polyline + approach stem, in world coordinates."""
    c, a, b = (np.array(gr[k]) for k in ("center", "axis", "approach"))
    h = gr["width"] / 2 + 0.004
    ins, L = gr["insertion"], g["finger_len"]
    base = -(L - ins)
    u_shape = [c + h * a + ins * b, c + h * a + base * b, c - h * a + base * b, c - h * a + ins * b]
    stem = [c + base * b, c + (base - 0.035) * b]
    return np.array(u_shape), np.array(stem)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data_root", default="/scratch2/GraspClutter6D-2/scenes")
    ap.add_argument("--scene", default="000000")
    ap.add_argument("--mu", type=float, default=0.5, help="friction coefficient at every contact")
    ap.add_argument("--gripper", choices=sorted(GRIPPERS), default="robotiq140")
    ap.add_argument("--seeds", type=int, default=3000)
    ap.add_argument("--per_object", type=int, default=6, help="max grasps drawn per object")
    ap.add_argument("--max_tilt", type=float, default=40.0,
                    help="max approach angle from straight down (deg)")
    ap.add_argument("--line_width", type=float, default=2.8,
                    help="gripper rod width in px; scale up when the figure is printed small")
    ap.add_argument("--colour", default="#ffe600",
                    help="colour of the single-colour variant (bright reads best when small)")
    ap.add_argument("--max_grasp_width", type=float, default=None,
                    help="skip drawing grasps wider than this (m) -- the long, odd-looking ones")
    ap.add_argument("--tag", default="", help="suffix for output names, e.g. _small")
    ap.add_argument("--autocrop", action="store_true",
                    help="crop to the rendered scene (+margin), keeping the output's aspect ratio")
    ap.add_argument("--keep_table", action="store_true",
                    help="keep the table around the bin (default: background = the bin only)")
    ap.add_argument("--bg_radius", type=float, default=0.45,
                    help="keep background (bin/table) points within this many m of the objects")
    ap.add_argument("--min_sep", type=float, default=0.012, help="m between similar grasp centres")
    ap.add_argument("--collision_free", action="store_true",
                    help="also require the gripper to clear the clutter (far fewer grasps in a dense bin)")
    ap.add_argument("--hit_tol", type=int, default=6,
                    help="scene points tolerated inside the gripper (depth noise)")
    ap.add_argument("--elev", type=float, default=58.0, help="virtual camera elevation (deg)")
    ap.add_argument("--azim", type=float, default=-115.0, help="virtual camera azimuth (deg)")
    ap.add_argument("--dist", type=float, default=0.84)
    ap.add_argument("--width", type=int, default=2000)
    ap.add_argument("--height", type=int, default=1250)
    ap.add_argument("--output_dir", default="results/grasps")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    scene_dir = os.path.join(args.data_root, args.scene)
    out = os.path.join(args.output_dir, args.scene)
    os.makedirs(out, exist_ok=True)
    cam = json.load(open(f"{scene_dir}/scene_camera.json"))
    gt = json.load(open(f"{scene_dir}/scene_gt.json"))
    n_inst = len(gt["1"])
    frames = sorted(int(f) for f in cam if int(f) > 0 and int(f) % 4 in (1, 0))

    print(f"[fuse] {n_inst} objects from {len(frames)} views")
    objs, bgP, bgC = G.fuse_objects(scene_dir, n_inst, frames, cam, erode=3, stride=2,
                                    voxel=0.0025, return_bg_rgb=True, bg_stride=3, bg_voxel=0.003)
    for o in objs:
        if o is not None:
            o["N"], o["curv"] = G.normals(o["P"], o["eye"])
    cams = np.array([G.camera(cam, f)[2] for f in frames])
    up = G.fit_up(bgP, cams)
    infos = {i: dict(name=f"object {i}", material=None, parts=[]) for i in range(n_inst)}
    e = cam["1"]
    ref_depth = G.load_depth_meters(f"{scene_dir}/depth/000001.png", e.get("depth_scale", 1.0))
    g = GRIPPERS[args.gripper]
    # Without --collision_free every approach passes, so keep just the most top-down
    # one per antipodal pair instead of 16 copies of the same contacts.
    grasps, stats = G.plan(objs, infos, bgP, up, cam, 1, ref_depth, g, rng, args.seeds,
                           uniform_mu=args.mu,
                           hit_tol=args.hit_tol if args.collision_free else 10 ** 9,
                           all_approaches=args.collision_free, max_tilt_deg=args.max_tilt)
    if args.max_grasp_width:
        grasps = [gr for gr in grasps if gr["width"] <= args.max_grasp_width]
    best = select_diverse(grasps, args.per_object, args.min_sep)
    n_drawn = sum(len(v) for v in best.values())
    kind = "force-closure + collision-free" if args.collision_free else "antipodal force-closure"
    print(f"[grasps] {len(grasps)} {kind} grasps on {len(best)}/{n_inst} objects; drawing {n_drawn}")
    for i, s in stats.items():
        print(f"  object {i:2d}: pairs {s['pairs']:4d}  force-closure {s['fc_uniform']:4d}  "
              f"collision-free {s['collision_free']:4d}  drawn {len(best.get(i, []))}")

    target, x, y, eye, R, fpx = virtual_camera(objs, up, args)
    near = background_mask(bgP, target, up, x, y, args)
    C = np.concatenate([bgC[near]] + [o["rgb"] for o in objs if o is not None])
    img, zb, proj = render_scene(objs, bgP[near], C, eye, target, R, fpx, args)
    x0, x1, y0, y1 = crop_window(zb, args)

    scores = np.array([gr["score"] for lst in best.values() for gr in lst])
    lo, hi = np.percentile(scores, 5), np.percentile(scores, 95)
    cmap = plt.get_cmap("turbo")
    mode = ("_collision_free" if args.collision_free else "") + args.tag
    lw0 = args.line_width
    for variant, colour_by in ((f"teaser{mode}", "score"), (f"teaser{mode}_by_object", "object"),
                               (f"teaser{mode}_single", "single")):
        fig = plt.figure(figsize=(args.width / 100, args.height / 100), dpi=100)
        ax = fig.add_axes([0, 0, 1, 1])
        ax.imshow(img)
        ax.set_axis_off()
        obj_cmap = plt.get_cmap("tab20")
        items = [(gr["score"], i, gr) for i, lst in best.items() for gr in lst]
        for score, i, gr in sorted(items, key=lambda t: t[0]):      # best drawn last, on top
            col = (cmap(0.1 + 0.85 * np.clip((score - lo) / max(hi - lo, 1e-9), 0, 1))
                   if colour_by == "score" else obj_cmap(i % 20) if colour_by == "object"
                   else args.colour)
            u_shape, stem = gripper_lines(gr, g)
            # outline scales with the rod so it survives downscaling too
            for pts in (u_shape, stem):
                uv, _ = proj(pts)
                ax.plot(uv[:, 0], uv[:, 1], color=col, lw=lw0, solid_capstyle="round",
                        solid_joinstyle="round",
                        path_effects=[pe.Stroke(linewidth=lw0 * 1.6 + 1.5, foreground="black"),
                                      pe.Normal()])
            uvc, _ = proj(np.array(gr["contacts"]))
            ax.plot(uvc[:, 0], uvc[:, 1], "o", ms=max(4.5, lw0 * 1.3), mfc="white", mec="black",
                    mew=max(0.8, lw0 * 0.25))
        ax.set_xlim(x0, x1); ax.set_ylim(y0, y1)
        path = f"{out}/{variant}.png"
        fig.savefig(path, dpi=100)
        plt.close(fig)
        print(f"wrote {path}")
    save_view(img, (x0, x1, y0, y1), args, f"{out}/teaser_scene_only{args.tag}.png")
    json.dump(dict(scene=args.scene, mu=args.mu, gripper=dict(name=args.gripper, **g), camera=dict(
        elev=args.elev, azim=args.azim, dist=args.dist), grasps={str(k): v for k, v in best.items()}),
        open(f"{out}/teaser{mode}_grasps.json", "w"), indent=1)
    print(f"wrote {out}/teaser_scene_only{args.tag}.png, teaser{mode}_grasps.json")


if __name__ == "__main__":
    main()
