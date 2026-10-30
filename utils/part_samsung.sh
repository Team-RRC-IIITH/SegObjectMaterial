#!/bin/bash
# Part + material segmentation for one Samsung_dataset scene: SAM 3 finds the objects
# (there are no GT masks), PartCATSeg splits them into parts, the classifier labels each
# part's material, then CVAT export and a point cloud per camera.
#
# Change SCENE (and OUT if the results should go elsewhere), then from the repo root:
#     bash utils/part_samsung.sh
#
#   0. samsung_prepare.py   the first image of each camera -> cropped to the tray (SAM 3),
#                           upscaled, intrinsics from the scene's .pcd   -> $OUT/frames/<scene>/
#   1-4. per camera: utils/part_frame_pipeline.sh (same steps as utils/part_partcatseg.sh)
#
# Output, one folder per scene and camera:
#   $OUT/final/<scene>/cam<c>/   figures, parts json, vocab, .ply, masks npz
#   $OUT/cvat/<scene>/cam<c>/    COCO 1.0 for CVAT
#   $OUT/work/<scene>/cam<c>/    raw figures + npz, PartCATSeg overlays, smoothing check
#   $OUT/frames/<scene>/         the prepared inputs; roi_*.png shows each tray crop
# Files inside are named <scene>_cam<c>_<index>_..., e.g. scene001_cam1_000_part_material.png.
# FRAME_INDEX other than 0 goes to cam<c>_<index>/ instead, so it never overwrites the first.
# CVAT images and masks are in the CROPPED, upscaled frame; frames/<scene>/sources.json
# records the crop box and scale to map them back to the original image.
#
# GPU: SAM 3 (~3.4 GB) for the tray, then per camera SAM 3, PartCATSeg (~5 GB, separate
# process) and DINOv3 + Qwen3-VL + SigLIP2 (~18 GB), one at a time. Check `nvidia-smi` first.
set -euo pipefail

# ------------------------------------------------------------------ edit here
SCENE=scene002
DATASET="/media/ennovatex/Extreme SSD/Samsung_dataset"
OUT="$DATASET/annotations_predicted"

CAMERAS=(1 2 3)                 # which cameras of the scene
FRAME_INDEX=0                   # which image of each camera, by timestamp (0 = first)
ROI=auto                        # auto = crop to the tray SAM 3 finds | full = whole frame
ROI_PROMPT=tray
UPSCALE=2                       # crop is enlarged so small objects clear SAM 3's 2000 px minimum

OBJECT_ARGS=()                  # SAM 3 objects, e.g. (--object_prompt item --object_threshold 0.4)
PARTCATSEG_ARGS=()              # e.g. (--partcatseg_min_score 0.1)
SMOOTH=1                        # 1 = smooth the part boundaries (FastSmoothSAM), 0 = raw
SMOOTH_ARGS=()
RUN_MODELS=1                    # 0 = reuse frames/ and work/ from an earlier run: no GPU
# ----------------------------------------------------------------------------

cd "$(dirname "$0")/.."
DATA_ROOT="$OUT/frames"
OBJECT_SOURCE=sam3
IMAGE=
source utils/part_frame_pipeline.sh

[ -d "$DATASET/$SCENE" ] || { echo "no scene $DATASET/$SCENE"; exit 1; }
mkdir -p "$OUT"

if [ "$RUN_MODELS" = 1 ]; then
    echo "=== [$SCENE] 0/4 prepare frames (tray crop: $ROI)"
    "$PY" utils/samsung_prepare.py --dataset "$DATASET" --scene "$SCENE" \
        --cameras "${CAMERAS[@]}" --frame_index "$FRAME_INDEX" --out "$DATA_ROOT" \
        --roi "$ROI" --roi_prompt "$ROI_PROMPT" --upscale "$UPSCALE"
fi

failed=()
for c in "${CAMERAS[@]}"; do
    FRAME=$(printf "cam%s_%03d" "$c" "$FRAME_INDEX")
    if [ "$FRAME_INDEX" = 0 ]; then SUBDIR=$SCENE/cam$c; else SUBDIR=$SCENE/$FRAME; fi
    # one camera failing (e.g. SAM 3 finds nothing) should not lose the others
    run_part_frame || failed+=("$FRAME")
done

echo
echo "=== $SCENE: ${#CAMERAS[@]} cameras, ${#failed[@]} failed ${failed[*]:-}"
echo "    results: $OUT/{final,cvat,work}/$SCENE/"
[ ${#failed[@]} -eq 0 ]
