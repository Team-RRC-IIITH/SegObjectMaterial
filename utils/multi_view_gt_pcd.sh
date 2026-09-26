#!/bin/bash
# Multi-view material point cloud from GT instance masks.
# Fuses every view of each object into ONE material decision before colouring,
# so an object never comes out multi-coloured across frames.
#
# Paths below assume the repo lives at /scratch2/soumo_roy/SegObjectMaterial.
# Run from the repo root:  bash utils/multi_view_gt_pcd.sh

REPO=/scratch2/soumo_roy/SegObjectMaterial

python3 "$REPO/utils/multi_view_gt_pcd.py" \
    --config "$REPO/config/fmd_config.toml" \
    --classes "$REPO/config/FMD_material_classes.json" \
    --ckpt "$REPO/checkpoints/best_model_fmd.pth" \
    --fusion mlp \
    --output_dir "$REPO/results/fresh_sc/" \
    --data_root /scratch2/GraspClutter6D-2/scenes/ \
    --scene 000003 \
    --depth_folder depth \
    --camera_json scene_camera.json \
    --gt_mask_folder mask \
    --max_views_per_instance 5 \
    --view_weighting area \
    --min_mask_area 200 \
    --confidence_threshold 0.35 \
    --voxel_size 0.005 \
    --fusion gated 
