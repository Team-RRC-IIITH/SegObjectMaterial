#!/bin/bash
# Single-frame material point cloud from GT masks.
#
# One frame only -- no multi-view fusion, so no smearing from stacking views.
# GraspClutter6D interleaves 4 cameras by frame_id % 4, so camera slot 1
# (== GraphSeg's "camera 0", 1920x1080) is frames 000001, 000005, 000009, ...
#
# Change the scene with SCENE=..., not by editing paths: the depth/mask/camera
# locations are scene-RELATIVE defaults on purpose. Passing absolute paths from
# another scene is now refused, because os.path.join() would silently drop the
# scene directory and rebuild the old scene under the new scene's filename.
set -euo pipefail

REPO=/scratch2/soumo_roy/SegObjectMaterial
SCENE=${SCENE:-000000}
FRAME=${FRAME:-000001}
CKPT=${CKPT:-$REPO/checkpoints/best_model_fmd_latest.pth}
CONFIG=${CONFIG:-$REPO/config/fmd_config_latest_models.toml}

cd "$REPO"
pixi run python utils/single_frame_gt_pcd.py \
    --config "$CONFIG" \
    --classes "$REPO/config/FMD_material_classes.json" \
    --ckpt "$CKPT" \
    --data_root /scratch2/GraspClutter6D-2/scenes/ \
    --scene "$SCENE" \
    --frame_id "$FRAME" \
    --output_dir "$REPO/results/latest/"
