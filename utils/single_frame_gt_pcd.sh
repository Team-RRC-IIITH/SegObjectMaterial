#!/bin/bash

python3 single_frame_gt_pcd.py \
    --config /scratch2/SegObjectMaterial/config/fmd_config.toml \
    --output_dir /scratch2/SegObjectMaterial/results/ \
    --classes /scratch2/SegObjectMaterial/config/FMD_material_classes.json \
    --ckpt /scratch2/SegObjectMaterial/checkpoints/best_model_fmd.pth \
    --data_root /scratch2/GraspClutter6D-2/scenes/ \
    --scene 000000 \
    --depth_folder /scratch2/GraspClutter6D-2/scenes/000000/depth \
    --camera_json /scratch2/GraspClutter6D-2/scenes/000000/scene_camera.json \
    --frame_id 000001 \
    --gt_mask_folder /scratch2/GraspClutter6D-2/scenes/000000/mask 