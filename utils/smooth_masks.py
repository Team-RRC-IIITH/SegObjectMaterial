"""
FastSmoothSAM-style boundary smoothing for segmentation masks.

Implements the Four-Stage-Edge-Curve-Fitting Method of
  Xu et al., "FastSmoothSAM: A Fast Smooth Method For Segment Anything Model",
  arXiv:2507.15008, Sec. 4.2 and Algorithms 1-4:

  Stage 1  coarse fitting      ordered contour points -> closed cubic B-spline,
                               least squares on uniform parameters (Alg. 1, degree 3)
  Stage 2  dilated-edge Canny  dilate the coarse curve into a band REG_mask and keep
                               the image's Canny edges inside it (CAD_canny)
  Stage 3  adaptive sampling   high-curvature samples of the coarse curve (Alg. 2),
                               then Canny-based resampling (Alg. 3): no Canny nearby ->
                               keep the coarse point; high curvature -> centre of the
                               nearby Canny edges; elsewhere -> centre of nearby Canny
                               edges AND coarse samples, consuming those samples, so flat
                               stretches get fewer points than curved ones
  Stage 4  fine fitting        closed quadratic B-spline on the adaptive samples
                               (Alg. 1, degree 2) -> rasterised back to a mask

Deviations from the paper, all forced or unspecified there:
  * Canny: OpenCV (Gaussian blur with sigma, then cv2.Canny with thresholds from the
    gradient magnitude) instead of skimage.feature.canny -- scikit-image is not in this
    environment and packages are not installed into it.
  * The paper publishes no parameter values (sigma, band width, theta, r, number of
    control points); the defaults below are this implementation's choices, exposed as flags.
  * Masks with holes (e.g. a mug handle loop) and several pieces: every contour (outer
    and hole) is smoothed separately and refilled with the same hierarchy.

    pixi run python utils/smooth_masks.py \\
        --masks results/partmaterial_vlm_3d/000000_000001_part_material_masks.npz
-> results/smoothing/<scene>_<frame>/: smoothed <stem>_masks.npz (same schema, so
   export_annotations.py / part_material_pointcloud.py --masks accept it), figures,
   and metrics against the GraspClutter6D ground-truth masks.

--parts_only smooths the PART masks and leaves the OBJECT masks exactly as given.
Use it when the objects are already ground truth (GC6D mask_visib/): smoothing a GT
mask can only move it away from GT. Parts that tile their object (PartCATSeg) are
re-tiled afterwards -- see tile_parts -- because smoothing each part on its own
lets neighbours overlap, leave gaps, and spill outside the object.
Writes parts_before_after.png and part metrics instead of the object evaluation,
and also works on --image runs (no GT needed).
"""

import argparse
import json
import os
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

import cv2
import numpy as np
from scipy.spatial import cKDTree


# ------------------------------------------------- closed uniform B-splines (Alg. 1)
def _basis(u, k):
    """Uniform B-spline basis weights for local parameter u in [0,1), degree k (2 or 3)."""
    if k == 3:
        return np.stack([(1 - u) ** 3, 3 * u ** 3 - 6 * u ** 2 + 4, -3 * u ** 3 + 3 * u ** 2 + 3 * u + 1,
                         u ** 3], 1) / 6.0
    if k == 2:
        return np.stack([(1 - u) ** 2, -2 * u ** 2 + 2 * u + 1, u ** 2], 1) / 2.0
    raise ValueError(k)


def _dbasis(u, k, order):
    if k == 3 and order == 1:
        return np.stack([-3 * (1 - u) ** 2, 9 * u ** 2 - 12 * u, -9 * u ** 2 + 6 * u + 3, 3 * u ** 2], 1) / 6.0
    if k == 3 and order == 2:
        return np.stack([6 * (1 - u), 18 * u - 12, -18 * u + 6, 6 * u], 1) / 6.0
    if k == 2 and order == 1:
        return np.stack([-2 * (1 - u), -4 * u + 2, 2 * u], 1) / 2.0
    if k == 2 and order == 2:
        return np.stack([np.full_like(u, 2.0), np.full_like(u, -4.0), np.full_like(u, 2.0)], 1) / 2.0
    raise ValueError((k, order))


def _design(t, b, k, fn=_basis, **kw):
    """Matrix N (len(t) x b): closed curve, parameter t in [0, b)."""
    j = np.floor(t).astype(int) % b
    u = t - np.floor(t)
    W = fn(u, k, **kw) if kw else fn(u, k)
    N = np.zeros((len(t), b))
    for c in range(k + 1):
        np.add.at(N, (np.arange(len(t)), (j + c) % b), W[:, c])
    return N


def fit_closed_bspline(D, k, b):
    """Alg. 1: uniform parameters t_i, least-squares control points P = (N^T N)^-1 N^T D."""
    a = len(D)
    b = int(max(k + 2, min(b, a - 1)))
    t = np.arange(a) * b / a
    P, *_ = np.linalg.lstsq(_design(t, b, k), D, rcond=None)
    return P


def eval_curve(P, k, n, order=0):
    b = len(P)
    t = np.arange(n) * b / n
    if order == 0:
        return _design(t, b, k) @ P
    return _design(t, b, k, fn=_dbasis, order=order) @ P


def curvature(P, k, n):
    """Eq. (6): |C' x C''| / |C'|^3 at n uniform parameters."""
    d1, d2 = eval_curve(P, k, n, 1), eval_curve(P, k, n, 2)
    cross = np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0])
    return cross / np.maximum(np.linalg.norm(d1, axis=1) ** 3, 1e-9)


# --------------------------------------------------------------------- the 4 stages
def canny_edges(rgb, sigma, low_q=0.7, high_q=0.9):
    """Stage 2 edge map. skimage.feature.canny equivalent: Gaussian(sigma), then Canny
    with hysteresis thresholds at quantiles of the gradient magnitude."""
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    g = cv2.GaussianBlur(g, (0, 0), sigma)
    mag = np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
    lo, hi = np.quantile(mag, low_q), np.quantile(mag, high_q)
    return cv2.Canny(g, float(lo), float(hi), L2gradient=True) > 0


def _area(c):
    return 0.5 * np.sum(c[:, 0] * np.roll(c[:, 1], -1) - np.roll(c[:, 0], -1) * c[:, 1])


def preserve_area(curve, target_area):
    """Offset a closed curve along its normal so its enclosed area matches target_area.
    Removes the corner-cutting shrink of least-squares B-splines without re-adding
    jaggedness (a uniform offset keeps the curve's smoothness). Not part of the paper."""
    t = np.roll(curve, -1, 0) - np.roll(curve, 1, 0)
    n = np.stack([t[:, 1], -t[:, 0]], 1) / np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
    perim = np.sum(np.linalg.norm(np.diff(np.vstack([curve, curve[:1]]), axis=0), axis=1))
    a0 = abs(_area(curve))
    delta = (abs(target_area) - a0) / max(perim, 1e-9)
    out = curve + delta * n
    if (abs(_area(out)) - a0) * delta < 0:           # normal pointed inward: flip
        out = curve - delta * n
    return out


def smooth_contour(C, edges, args, debug=None):
    """Four stages on one ordered closed contour C (n x 2, x/y). Returns the fine curve."""
    L = np.sum(np.linalg.norm(np.diff(np.vstack([C, C[:1]]), axis=0), axis=1))
    if len(C) < 12 or L < args.min_perimeter:
        return C.astype(float)                       # paper Fig. 9: tiny objects distort; leave them
    # Stage 1 -- coarse fit, cubic
    b1 = int(np.clip(L / args.coarse_spacing, 8, 400))
    P1 = fit_closed_bspline(C.astype(float), 3, b1)
    n = int(np.clip(L / args.sample_spacing, 24, 4000))
    p_unif = eval_curve(P1, 3, n)
    # Stage 2 -- Canny edges inside the dilated coarse curve
    band = np.zeros(edges.shape, np.uint8)
    cv2.polylines(band, [np.round(p_unif - 0.5).astype(np.int32)], True, 1, thickness=2 * args.band + 1)
    ys, xs = np.nonzero(edges & (band > 0))
    cad = np.stack([xs, ys], 1).astype(float) + 0.5      # pixel centres in corner coordinates
    # Stage 3 -- Alg. 2 (high-curvature samples) + Alg. 3 (Canny-based resampling)
    hc = curvature(P1, 3, n) > args.theta
    ps, label = [], np.zeros(n, bool)
    tc = cKDTree(cad) if len(cad) else None
    tu = cKDTree(p_unif)
    for i, p in enumerate(p_unif):
        nn = tc.query_ball_point(p, args.radius) if tc is not None else []
        if not nn:                                   # case 1: Canny edge missing
            ps.append(p)
        elif hc[i]:                                  # case 2: high curvature -> Canny only
            ps.append(cad[nn].mean(0))
        elif not label[i]:                           # case 3: merge Canny + coarse neighbours
            nu = tu.query_ball_point(p, args.radius)
            label[nu] = True
            ps.append(np.vstack([cad[nn], p_unif[nu]]).mean(0))
    ps = np.array(ps)
    # Stage 4 -- fine fit, quadratic
    b2 = int(np.clip(len(ps) / args.fine_ratio, 8, 400))
    P2 = fit_closed_bspline(ps, 2, b2)
    fine = eval_curve(P2, 2, max(4 * n, 200))
    if args.preserve_area:
        fine = preserve_area(fine, _area(C))
    if debug is not None:
        debug.update(coarse=eval_curve(P1, 3, max(4 * n, 200)), cad=cad, p_unif=p_unif, hc=hc,
                     samples=ps, fine=fine)
    return fine


def simplify(curve, eps):
    """Sub-pixel polygon from a dense fitted curve (Douglas-Peucker on floats)."""
    return cv2.approxPolyDP(curve.astype(np.float32).reshape(-1, 1, 2), eps, True).reshape(-1, 2)


def smooth_mask(mask, edges, args, debug=None, curves=None):
    """Smoothed mask. If `curves` is a list, the fitted curves are appended to it as
    {"hole": bool, "points": [[x, y], ...]} -- sub-pixel polygons for annotation export.

    Coordinates follow COCO/CVAT: pixel (i, j) spans [i, i+1] x [j, j+1]. Contours are
    traced on a 2x grid so they run along pixel CORNERS, and the result is rasterised
    with pycocotools -- the same rasteriser CVAT's COCO import uses -- so the returned
    mask and the exported polygon are the same shape. (Tracing through pixel centres
    and filling with cv2 loses half a pixel all round: a third of a thin cup rim.)"""
    from pycocotools import mask as mask_utils
    H, W = mask.shape
    big = cv2.resize(mask.astype(np.uint8), None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
    cnts, hier = cv2.findContours(big, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if hier is None:
        return np.zeros((H, W), bool)
    outer, holes = [], []
    for c, h in zip(cnts, hier[0]):
        if cv2.contourArea(c) / 4.0 < args.min_area:
            continue
        pts = (c.reshape(-1, 2).astype(float) + 0.5) / 2.0      # 2x pixel centres -> corners
        # the 2x trace has two points per pixel step; keep one, as the paper's contour
        d = {} if (debug is not None and h[3] < 0 and not debug) else None
        curve = smooth_contour(pts[::2], edges, args, debug=d)
        if d:
            debug.update(d)
        poly = simplify(curve, args.poly_eps)
        if len(poly) < 3:
            continue
        (holes if h[3] >= 0 else outer).append(poly.ravel().astype(float).tolist())
        if curves is not None:
            curves.append(dict(hole=bool(h[3] >= 0), points=np.round(poly, 2).tolist()))
    if not outer:
        return np.zeros((H, W), bool)
    out = mask_utils.decode(mask_utils.merge(mask_utils.frPyObjects(outer, H, W))) > 0
    if holes:
        out &= ~(mask_utils.decode(mask_utils.merge(mask_utils.frPyObjects(holes, H, W))) > 0)
    return out


# ------------------------------------------------------------------------ metrics
def contour_of(mask, spacing=3.0):
    """Largest outer contour, resampled at fixed arc-length spacing (for fair metrics)."""
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return None
    c = max(cnts, key=cv2.contourArea).reshape(-1, 2).astype(float)
    c = np.vstack([c, c[:1]])
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))])
    q = np.arange(0, s[-1], spacing)
    return np.stack([np.interp(q, s, c[:, 0]), np.interp(q, s, c[:, 1])], 1)


def discrete_curvature(c):
    """Paper Eq. (10): three-point curvature along a closed contour."""
    a, b, d = np.roll(c, 1, 0), c, np.roll(c, -1, 0)
    num = np.abs(a[:, 0] * (b[:, 1] - d[:, 1]) - b[:, 0] * (a[:, 1] - d[:, 1]) + d[:, 0] * (a[:, 1] - b[:, 1]))
    den = (np.linalg.norm(b - a, axis=1) * np.linalg.norm(d - b, axis=1) * np.linalg.norm(d - a, axis=1))
    return 2 * num / np.maximum(den, 1e-9)            # Menger curvature (1/radius)


def frechet(P, Q):
    """Discrete Frechet distance (Eiter & Mannila), O(len(P) * len(Q))."""
    n, m = len(P), len(Q)
    D = np.linalg.norm(P[:, None] - Q[None], axis=2)
    ca = np.full((n, m), np.inf)
    ca[0, 0] = D[0, 0]
    for i in range(1, n):
        ca[i, 0] = max(ca[i - 1, 0], D[i, 0])
    for j in range(1, m):
        ca[0, j] = max(ca[0, j - 1], D[0, j])
    for i in range(1, n):
        prev = ca[i - 1]
        row = ca[i]
        for j in range(1, m):
            row[j] = max(min(prev[j], prev[j - 1], row[j - 1]), D[i, j])
    return ca[-1, -1]


def closed_frechet(P, Q, n=160):
    """Frechet between two closed contours: resample to n points, align start and direction."""
    def rs(c):
        idx = np.linspace(0, len(c), n, endpoint=False).astype(int)
        return c[idx]
    P, Q = rs(P), rs(Q)
    area = lambda c: 0.5 * np.sum(c[:, 0] * np.roll(c[:, 1], -1) - np.roll(c[:, 0], -1) * c[:, 1])
    if np.sign(area(P)) != np.sign(area(Q)):
        Q = Q[::-1]
    s = int(np.argmin(np.linalg.norm(Q - P[0], axis=1)))
    return frechet(P, np.roll(Q, -s, axis=0))


def boundary_f(pred, gt, tol=2):
    """Boundary F-score: share of each boundary within `tol` px of the other."""
    def edge(m):
        m = m.astype(np.uint8)
        return (m - cv2.erode(m, np.ones((3, 3), np.uint8))) > 0
    ep, eg = edge(pred), edge(gt)
    if not ep.any() or not eg.any():
        return 0.0
    dg = cv2.distanceTransform((~eg).astype(np.uint8), cv2.DIST_L2, 3)
    dp = cv2.distanceTransform((~ep).astype(np.uint8), cv2.DIST_L2, 3)
    prec, rec = (dg[ep] <= tol).mean(), (dp[eg] <= tol).mean()
    return 0.0 if prec + rec == 0 else 2 * prec * rec / (prec + rec)


def iou(a, b):
    return (a & b).sum() / max((a | b).sum(), 1)


def poly_vertices(mask, eps=1.0):
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    return sum(len(cv2.approxPolyDP(c, eps, True)) for c in cnts)


def describe(mask, gt):
    c = contour_of(mask)
    k = discrete_curvature(c)
    d = dict(mean_curvature=float(k.mean()), curvature_var=float(k.var()),
             polygon_vertices=int(poly_vertices(mask)))
    if gt is not None:
        g = contour_of(gt)
        d.update(iou=float(iou(mask, gt)), boundary_f2=float(boundary_f(mask, gt, 2)),
                 frechet_px=float(closed_frechet(c, g)))
    return d


def tile_parts(obj, raw, smooth):
    """
    Turn independently smoothed parts back into a clean tiling of their object.

    Smoothing each part separately breaks three invariants the raw parts had: two
    neighbours' curves overlap, or both retract and leave a gap, and a curve near
    the object edge pokes outside the object (measured on PartCATSeg parts of
    scene 000000: 876 px outside, 595 px in two parts). Fix: every pixel of the
    object that ANY part held -- before or after smoothing -- goes to the part
    with the largest signed distance to its smoothed boundary (inside > 0, outside
    < 0). So a contested pixel goes to the part it lies deeper in, a gap pixel to
    the nearest smoothed curve, i.e. a shared boundary lands midway between the two
    smoothed curves; nothing leaves the object; raw-uncovered pixels (rest) stay rest.
    A part whose smoothing removed it entirely keeps its raw pixels.
    """
    if not raw:
        return []
    ys, xs = np.where(obj)
    sl = (slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1))
    o = obj[sl]
    sd = np.empty((len(raw),) + o.shape, np.float32)
    for k, sm in enumerate(smooth):
        m = np.pad(sm[sl], 1).astype(np.uint8)
        if not m.any():
            sd[k] = -np.inf
            continue
        inside = cv2.distanceTransform(m, cv2.DIST_L2, 3)
        outside = cv2.distanceTransform(1 - m, cv2.DIST_L2, 3)
        sd[k] = (inside - outside)[1:-1, 1:-1]
    held = o & (np.any([r[sl] for r in raw], 0) | np.any([m[sl] for m in smooth], 0))
    lab = np.where(held, sd.argmax(0), -1)
    for k, r in enumerate(raw):
        if not (lab == k).any():
            lab[r[sl] & o] = k
    out = []
    for k in range(len(raw)):
        full = np.zeros_like(obj)
        full[sl] = lab == k
        out.append(full)
    return out


def parts_figure(rgb, objs, labels, raw, final, owner, out, stem, max_objects=16):
    """Per object: raw part boundaries (red) vs smoothed + re-tiled ones (green)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.patheffects as pe
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    halo = [pe.Stroke(linewidth=4, foreground="black", alpha=0.7), pe.Normal()]
    show = [i for i in range(len(objs)) if any(o == i for o in owner)][:max_objects]
    cols = 4
    rows = int(np.ceil(len(show) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 4.6 * rows))
    for ax in np.ravel(axes):
        ax.axis("off")
    H, W = objs[0].shape
    for ax, i in zip(np.ravel(axes), show):
        ys, xs = np.where(objs[i])
        pad = 20
        y0, y1 = max(0, ys.min() - pad), min(H, ys.max() + pad)
        x0, x1 = max(0, xs.min() - pad), min(W, xs.max() + pad)
        ax.imshow(rgb[y0:y1, x0:x1])
        mine = [k for k, o in enumerate(owner) if o == i]
        for masks, colour, lw in ((raw, "#ff2d55", 1.6), (final, "#30d158", 1.8)):
            for k in mine:
                cnts, _ = cv2.findContours(masks[k][y0:y1, x0:x1].astype(np.uint8),
                                           cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
                for c in cnts:
                    c = np.vstack([c.reshape(-1, 2), c[:1, 0]])
                    ax.plot(c[:, 0], c[:, 1], color=colour, lw=lw, path_effects=halo)
        changed = sum((raw[k] ^ final[k]).sum() for k in mine) / max(objs[i].sum(), 1)
        ax.set_title(f"{i}: {labels[i] or 'object'} -- {len(mine)} parts, "
                     f"{100 * changed:.1f}% px moved", fontsize=11)
    fig.legend(handles=[Line2D([], [], color="#ff2d55", lw=4, label="raw part boundaries"),
                        Line2D([], [], color="#30d158", lw=4, label="smoothed + re-tiled")],
               loc="lower center", ncol=2, fontsize=13)
    fig.suptitle("Part boundary smoothing (FastSmoothSAM), objects unchanged", fontsize=15)
    plt.tight_layout(rect=[0, 0.04, 1, 0.97])
    png = os.path.join(out, f"{stem}_parts_before_after.png")
    plt.savefig(png, dpi=100)
    plt.close(fig)
    return png


# ---------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--masks", required=True, help="<stem>_masks.npz from part_material_image.py --save_masks")
    ap.add_argument("--data_root", default="/scratch2/GraspClutter6D-2/scenes")
    ap.add_argument("--output_dir", default="results/smoothing")
    ap.add_argument("--sigma", type=float, default=2.0, help="Stage 2 Gaussian sigma before Canny")
    ap.add_argument("--band", type=int, default=6, help="Stage 2 dilation half-width of the coarse curve (px)")
    ap.add_argument("--theta", type=float, default=0.06,
                    help="Stage 3 curvature threshold (1/px; 0.06 = turns tighter than ~17 px radius)")
    ap.add_argument("--radius", type=float, default=5.0, help="Stage 3 KD-tree search radius r (px)")
    ap.add_argument("--coarse_spacing", type=float, default=14.0, help="Stage 1: px of contour per control point")
    ap.add_argument("--sample_spacing", type=float, default=3.0, help="px between uniform samples P_unif")
    ap.add_argument("--fine_ratio", type=float, default=1.5, help="Stage 4: adaptive samples per control point")
    ap.add_argument("--min_area", type=float, default=60.0, help="drop pieces smaller than this (px)")
    ap.add_argument("--min_perimeter", type=float, default=60.0, help="leave contours shorter than this unsmoothed")
    ap.add_argument("--no_preserve_area", dest="preserve_area", action="store_false",
                    help="paper-faithful: skip the final area-restoring offset (masks shrink ~2%%)")
    ap.add_argument("--output_suffix", default="", help="e.g. _paper, to keep runs side by side")
    ap.add_argument("--poly_eps", type=float, default=0.35,
                    help="max deviation (px) of the exported polygon from the fitted curve")
    ap.add_argument("--run_dir", default=None,
                    help="write straight into this directory instead of <output_dir>/<scene>_<frame>")
    ap.add_argument("--parts_only", action="store_true",
                    help="smooth part masks only; object masks are kept as given (use with GT "
                         "objects). Parts are re-tiled so they stay inside their object without "
                         "overlaps or gaps")
    args = ap.parse_args()

    from utils.export_annotations import source_rgb
    z = np.load(args.masks)
    meta = json.loads(str(z["meta"]))
    scene, fid = meta["scene"], meta["frame_id"]
    if scene is None and not args.parts_only:
        raise SystemExit("an --image run has no GT to evaluate objects against: add --parts_only")
    scene_dir = os.path.join(args.data_root, scene) if scene else None
    rgb = np.asarray(source_rgb(meta, args.data_root)[0])     # crop/upscale of --image runs included
    name = f"{scene}_{fid}" if scene else os.path.basename(args.masks).split("_part_material")[0]
    out = args.run_dir or os.path.join(args.output_dir, f"{name}{args.output_suffix}")
    os.makedirs(out, exist_ok=True)

    t0 = time.time()
    edges = canny_edges(rgb, args.sigma)
    t_canny = time.time() - t0
    obj_masks, part_masks = z["object_masks"], z["part_masks"]
    debug = {}
    t0 = time.time()
    obj_curves, part_curves = [[] for _ in obj_masks], [[] for _ in part_masks]
    if args.parts_only:
        # objects untouched: no curves, so export_annotations traces the given masks
        sm_obj = obj_masks.copy()
        sm_part = np.stack([m if p.get("rest") else smooth_mask(m, edges, args, curves=part_curves[i])
                            for i, (p, m) in enumerate(zip(meta["parts"], part_masks))])
        names = meta["objects"]
        owner = [names.index(p["name"]) for p in meta["parts"]]
        for oi, om in enumerate(obj_masks):
            idx = [r for r, p in enumerate(meta["parts"]) if owner[r] == oi and not p.get("rest")]
            for r, m in zip(idx, tile_parts(om, [part_masks[r] for r in idx], [sm_part[r] for r in idx])):
                if not np.array_equal(m, sm_part[r]):
                    part_curves[r] = []      # curve no longer matches the re-tiled mask: export traces it
                sm_part[r] = m
        n_masks = sum(not p.get("rest") for p in meta["parts"])
    else:
        sm_obj = np.stack([smooth_mask(m, edges, args, debug=debug if i == 0 else None, curves=obj_curves[i])
                           for i, m in enumerate(obj_masks)])
        sm_part = np.stack([smooth_mask(m, edges, args, curves=part_curves[i])
                            for i, m in enumerate(part_masks)])
        n_masks = len(obj_masks) + len(part_masks)
    t_fit = time.time() - t0
    print(f"[smooth] {n_masks} masks in {t_fit:.2f} s ({1000 * t_fit / n_masks:.0f} ms/mask) + Canny {t_canny:.2f} s")

    # the "rest" regions = object minus its parts: recompute from the smoothed masks
    names = meta["objects"]
    for r, p in enumerate(meta["parts"]):
        if p.get("rest"):
            oi = names.index(p["name"])
            covered = np.zeros_like(sm_obj[oi])
            for q, pm in zip(meta["parts"], sm_part):
                if q["name"] == p["name"] and not q.get("rest"):
                    covered |= pm
            sm_part[r] = sm_obj[oi] & ~covered
            part_curves[r] = []          # rest regions are derived, never exported as shapes
    meta_out = dict(meta, polygons=dict(objects=obj_curves, parts=part_curves), smoothing=dict(method="FastSmoothSAM four-stage edge curve fitting "
                                                "(arXiv:2507.15008)", **vars(args)))
    stem = os.path.basename(args.masks).replace("_masks.npz", "")
    npz = os.path.join(out, f"{stem}_smoothed_masks.npz")
    np.savez_compressed(npz, object_masks=sm_obj, part_masks=sm_part, meta=json.dumps(meta_out, default=str))

    if args.parts_only:
        # No GT for parts, so report how much the boundaries moved and how much
        # smoother they got (same curvature / vertex measures as the object table).
        keys = ["mean_curvature", "curvature_var", "polygon_vertices"]
        rows, before, after = [], [], []
        for r, p in enumerate(meta["parts"]):
            if p.get("rest") or not part_masks[r].any() or not sm_part[r].any():
                continue
            b, a = describe(part_masks[r], None), describe(sm_part[r], None)
            moved = float((part_masks[r] ^ sm_part[r]).sum() / part_masks[r].sum())
            rows.append(dict(object=p["name"], part=p["concept"], raw=b, smoothed=a, px_moved=moved))
            before.append(b); after.append(a)
        summ = {src: {k: float(np.mean([v[k] for v in vals])) for k in keys}
                for src, vals in (("raw", before), ("smoothed", after))}
        summ["px_moved"] = float(np.mean([r["px_moved"] for r in rows])) if rows else 0.0
        json.dump(dict(summary=summ, parts=rows, timing=dict(canny_s=t_canny, fit_s=t_fit, masks=n_masks)),
                  open(os.path.join(out, "metrics.json"), "w"), indent=1)
        print(f"\n{'parts':10s} " + " ".join(f"{k:>16s}" for k in keys))
        for src in ("raw", "smoothed"):
            print(f"{src:10s} " + " ".join(f"{summ[src][k]:16.4f}" for k in keys))
        print(f"mean fraction of each part's pixels that changed: {100 * summ['px_moved']:.1f}%")
        labels = meta.get("object_labels") or [""] * len(names)
        png = parts_figure(rgb, list(obj_masks), labels, list(part_masks), list(sm_part),
                           [o if not p.get("rest") else -1 for o, p in zip(owner, meta["parts"])],
                           out, stem)
        print(f"\nwrote {npz}\nwrote {png}\nwrote {out}/metrics.json")
        return

    # ---- evaluation against GT visible masks (objects only; parts have no GT)
    rows = []
    gt = {}
    import glob
    for f in sorted(glob.glob(os.path.join(scene_dir, "mask_visib", f"{fid}_*.png"))):
        gt[f] = cv2.imread(f, 0) > 127
    gts = list(gt.values())
    for i, (m, s) in enumerate(zip(obj_masks, sm_obj)):
        best = max(range(len(gts)), key=lambda j: iou(m, gts[j]))
        g = gts[best] if iou(m, gts[best]) > 0.5 else None
        rows.append(dict(object=names[i], name=(meta.get("object_labels") or [""] * len(names))[i],
                         gt_instance=best if g is not None else None,
                         sam3=describe(m, g), smoothed=describe(s, g),
                         gt=describe(g, None) if g is not None else None))
    keys = ["iou", "boundary_f2", "frechet_px", "mean_curvature", "curvature_var", "polygon_vertices"]
    summ = {}
    for src in ("sam3", "smoothed", "gt"):
        vals = [r[src] for r in rows if r[src] is not None and r["gt"] is not None]
        summ[src] = {k: float(np.mean([v[k] for v in vals])) for k in keys if k in vals[0]}
    json.dump(dict(summary=summ, objects=rows, timing=dict(canny_s=t_canny, fit_s=t_fit, masks=n_masks)),
              open(os.path.join(out, "metrics.json"), "w"), indent=1)
    print(f"\n{'':10s} " + " ".join(f"{k:>16s}" for k in keys))
    for src in ("sam3", "smoothed", "gt"):
        print(f"{src:10s} " + " ".join(f"{summ[src].get(k, float('nan')):16.4f}" for k in keys))

    figures(rgb, obj_masks, sm_obj, gts, rows, edges, debug, out, stem)
    print(f"\nwrote {npz}\nwrote {out}/metrics.json and figures")


def figures(rgb, obj_masks, sm_obj, gts, rows, edges, debug, out, stem):
    """Presentation-style figures: thick lines with a dark halo, large fonts, legends."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.patheffects as pe
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    SAM, SMOOTH, GT = "#ff2d55", "#30d158", "#ffffff"
    plt.rcParams.update({"font.size": 16, "axes.titlesize": 18, "axes.titleweight": "bold"})
    halo = lambda lw: [pe.Stroke(linewidth=lw + 3, foreground="black", alpha=0.85), pe.Normal()]

    def outline(ax, mask, colour, lw, dashed=False, off=(0, 0)):
        cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
        for c in cnts:
            c = c.reshape(-1, 2)
            c = np.vstack([c, c[:1]])
            ax.plot(c[:, 0] - off[0], c[:, 1] - off[1], color=colour, lw=lw,
                    ls=(0, (4, 2.5)) if dashed else "-", solid_joinstyle="round",
                    path_effects=halo(lw))

    def legend(fig, which=("sam", "smooth", "gt"), y=0.0):
        items = {"sam": Line2D([], [], color=SAM, lw=5, label="SAM 3 mask (jagged)"),
                 "smooth": Line2D([], [], color=SMOOTH, lw=5, label="after four-stage B-spline fitting"),
                 "gt": Line2D([], [], color=GT, lw=4, ls=(0, (4, 2.5)), label="ground truth",
                              path_effects=halo(4))}
        lg = fig.legend(handles=[items[k] for k in which], loc="lower center", ncol=len(which),
                        frameon=True, fontsize=17, bbox_to_anchor=(0.5, y))
        lg.get_frame().set_facecolor("#f2f2f2")

    def crop_box(k, pad=28):
        ys, xs = np.nonzero(obj_masks[k] | sm_obj[k])
        return (max(xs.min() - pad, 0), min(xs.max() + pad, rgb.shape[1]),
                max(ys.min() - pad, 0), min(ys.max() + pad, rgb.shape[0]))

    idx = {r["object"]: k for k, r in enumerate(rows)}
    gt_rows = [r for r in rows if r["gt"]]
    order = sorted(gt_rows, key=lambda r: r["sam3"]["curvature_var"] - r["smoothed"]["curvature_var"],
                   reverse=True)

    # 1) full frame, before | after
    fig, axes = plt.subplots(1, 2, figsize=(26, 8.6))
    for ax, masks, col, title in ((axes[0], obj_masks, SAM, "SAM 3 masks"),
                                  (axes[1], sm_obj, SMOOTH, "after four-stage B-spline fitting")):
        ax.imshow(rgb); ax.set_axis_off(); ax.set_title(title, fontsize=22)
        for r, m in zip(rows, masks):
            if r["gt_instance"] is not None:
                outline(ax, gts[r["gt_instance"]], GT, 1.6, dashed=True)
            outline(ax, m, col, 2.8)
    legend(fig)
    plt.tight_layout(rect=(0, 0.07, 1, 1))
    plt.savefig(os.path.join(out, f"{stem}_overview.png"), dpi=130); plt.close(fig)

    # 2) zoomed crops, overlaid: the 6 objects whose boundary changed most
    fig, axes = plt.subplots(2, 3, figsize=(24, 15))
    for ax, r in zip(axes.ravel(), order[:6]):
        k = idx[r["object"]]
        x0, x1, y0, y1 = crop_box(k)
        ax.imshow(rgb[y0:y1, x0:x1]); ax.set_axis_off()
        outline(ax, gts[r["gt_instance"]], GT, 2.5, dashed=True, off=(x0, y0))
        # smoothed underneath, thick; SAM 3 on top, thinner -- so its zig-zags show
        # against the smooth curve instead of being hidden by it
        outline(ax, sm_obj[k], SMOOTH, 6.0, off=(x0, y0))
        outline(ax, obj_masks[k], SAM, 2.2, off=(x0, y0))
        s, t = r["sam3"], r["smoothed"]
        ax.set_title(f"{r['name'] or r['object']}\npolygon points {s['polygon_vertices']} → "
                     f"{t['polygon_vertices']}", fontsize=17)
    legend(fig, y=0.005)
    plt.tight_layout(rect=(0, 0.06, 1, 1))
    plt.savefig(os.path.join(out, f"{stem}_zoom.png"), dpi=130); plt.close(fig)

    # 3) slide figure: same object, SAM 3 | smoothed side by side (no overlap to untangle)
    pick = order[:3]
    fig, axes = plt.subplots(len(pick), 2, figsize=(17, 6.6 * len(pick)))
    for row, r in zip(np.atleast_2d(axes), pick):
        k = idx[r["object"]]
        x0, x1, y0, y1 = crop_box(k, pad=34)
        for ax, m, col, lab in ((row[0], obj_masks[k], SAM, "SAM 3"),
                                (row[1], sm_obj[k], SMOOTH, "smoothed")):
            ax.imshow(rgb[y0:y1, x0:x1]); ax.set_axis_off()
            outline(ax, gts[r["gt_instance"]], GT, 2.5, dashed=True, off=(x0, y0))
            outline(ax, m, col, 5.0, off=(x0, y0))
            v = r["sam3" if lab == "SAM 3" else "smoothed"]["polygon_vertices"]
            ax.set_title(f"{lab} — {r['name'] or r['object']} ({v} polygon points)", fontsize=19)
    legend(fig, y=0.003)
    plt.tight_layout(rect=(0, 0.045, 1, 1))
    plt.savefig(os.path.join(out, f"{stem}_before_after.png"), dpi=130); plt.close(fig)

    # 4) the four stages on one object (as the paper's Fig. 3 / 4)
    if debug:
        ys, xs = np.nonzero(obj_masks[0])
        pad = 30
        x0, x1 = max(xs.min() - pad, 0), min(xs.max() + pad, rgb.shape[1])
        y0, y1 = max(ys.min() - pad, 0), min(ys.max() + pad, rgb.shape[0])
        crop = rgb[y0:y1, x0:x1]
        fig, axes = plt.subplots(1, 5, figsize=(32, 8.2))
        titles = ["input: SAM 3 contour", "1. coarse cubic B-spline", "2. Canny edges in band",
                  "3. adaptive samples", "4. fine quadratic B-spline"]
        for ax, tt in zip(axes, titles):
            ax.imshow(crop); ax.set_axis_off(); ax.set_title(tt, fontsize=21)
        outline(axes[0], obj_masks[0], SAM, 3.5, off=(x0, y0))
        xo, yo = x0 + 0.5, y0 + 0.5             # debug curves are in pixel-corner coordinates
        c = debug["coarse"]
        axes[1].plot(c[:, 0] - xo, c[:, 1] - yo, color="#0a84ff", lw=4, path_effects=halo(4))
        d = debug["cad"]
        axes[2].plot(d[:, 0] - xo, d[:, 1] - yo, "s", color="#ffd60a", ms=2.6, mec="black", mew=0.3)
        pu, hc = debug["p_unif"], debug["hc"]
        axes[3].plot(debug["samples"][:, 0] - xo, debug["samples"][:, 1] - yo, "o", color="white", ms=6,
                     mec="black", mew=0.9)
        axes[3].plot(pu[hc, 0] - xo, pu[hc, 1] - yo, "o", color=SMOOTH, ms=7, mec="black", mew=0.9)
        f = debug["fine"]
        axes[4].plot(f[:, 0] - xo, f[:, 1] - yo, color=SMOOTH, lw=4.5, path_effects=halo(4.5))
        fig.legend(handles=[Line2D([], [], marker="o", ls="", color="white", mec="black", ms=10,
                                   label="adaptive sample"),
                            Line2D([], [], marker="o", ls="", color=SMOOTH, mec="black", ms=10,
                                   label="high-curvature sample"),
                            Line2D([], [], marker="s", ls="", color="#ffd60a", mec="black", ms=9,
                                   label="Canny edge pixel")],
                   loc="lower center", ncol=3, fontsize=17, frameon=False)
        plt.tight_layout(rect=(0, 0.08, 1, 0.92))
        plt.savefig(os.path.join(out, f"{stem}_stages.png"), dpi=130); plt.close(fig)

if __name__ == "__main__":
    main()
