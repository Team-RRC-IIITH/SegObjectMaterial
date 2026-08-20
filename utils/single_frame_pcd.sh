#!/bin/bash

python3 single_frame_pcd.py \
    --config /scratch2/SegObjectMaterial/config/fmd_config.toml \
    --output_dir /scratch2/SegObjectMaterial/results/ \
    --classes /scratch2/SegObjectMaterial/config/FMD_material_classes.json \
    --ckpt /scratch2/SegObjectMaterial/checkpoints/best_model_fmd.pth \
    --data_root /scratch2/GraspClutter6D-2/scenes/ \
    --scene 000003 \
    --depth_folder /scratch2/GraspClutter6D-2/scenes/000003/depth \
    --camera_json /scratch2/GraspClutter6D-2/scenes/000003/scene_camera.json \
    --frame_id 000003 \
    --gdino_config /scratch2/Rath/clutt3r-seg/Grounded-Segment-Anything/GroundingDINO/groundingdino/config/GroundingDINO_SwinT_OGC.py \
    --gdino_weights /scratch2/SegObjectMaterial/weights/groundingdino_swint_ogc.pth \
    --sam_weights /scratch2/SegObjectMaterial/weights/sam_vit_b_01ec64.pth \
    --prompt "all physical objects" 
    # --gsam_mask_subdir /scratch2/GraspClutter6D-2/scenes/000003/gsam_mask \
    # --gt_mask_folder /scratch2/GraspClutter6D-2/scenes/000003/mask \