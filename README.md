# SegObjectMaterial
Material Segmentation using foundational models for robotic grasping

## Architecture
![image](./assests/arch_v2.png)


> [!WARNING]  
> Please ensure you set the paths so that big checkpoints are downloaded in scratch.
```
export TORCH_HOME=/scratch2/soumo_roy/.cache/torch
export PIXI_CACHE_DIR=/scratch2/soumo_roy/.cache/pixi
export HF_HOME=/scratch2/soumo_roy/.cache/huggingface
```

## Serialization Step
- The `MaterialClassificationHead` cannot train directly on raw images; it requires the offline tensor features.
- keep in mind to run this on the server and since we cache the language embeddings, it can take some time
```
tmux new -s Segmaterial
pixi run python run_serialization.py --config configs/config.toml

# when it is already running check by changing session tag
tmux attach -t Segmaterial

# Detach from inside a session: Ctrl + b then d
# To scroll to see any errors: Ctrl + b, then [
```

## Train
```
tmux new -s Segmaterial_train
pixi run python3 train.py --config configs/configs.toml
```

## Infer
```
pixi run python3 infer.py --config config.toml --image test_samples/sample_001.jpg --mask test_samples/sample_001.png --classes material_classes.json
```
- This code above will give the result like
```
=== Inference Result ===
Predicted Material Class: Paper (Index: 30)
Confidence Score: 63.65%
```

## Preprocessing GroundedSAM
- also do remeber to replace the paths of the weights accordingly
```
pixi run python3 preprocess_masks.py --image_dir /path/to/dms_apple/images --output_dir ./masks --prompt "objects"
```

## Model parameters
- in the `config.toml` change the parameters as you need
```
batch_size = 32
learning_rate = 5e-5
epochs = 50
train_ratio = 0.8  # 80% for training
val_ratio = 0.2    # 20% for validation
```
- Loss function was `Cross entropy loss` with `Adam` optimizer

## Classes
- This comes from the [DMS(Dense Material Segmentation Dataset)](https://github.com/apple/ml-dms-dataset)
- Please download and setup the dataset after following the dataset setup instructions on the repo 
- "names": [
    "No label",
    "Animal skin",
    "Bone/teeth/horn",
    "Brickwork",
    "Cardboard",
    "Carpet/rug",
    "Ceiling tile",
    "Ceramic",
    "Chalkboard/blackboard",
    "Clutter",
    "Concrete",
    "Cork/corkboard",
    "Engineered stone",
    "Fabric/cloth",
    "Fiberglass wool",
    "Fire",
    "Foliage",
    "Food",
    "Fur",
    "Gemstone/quartz",
    "Glass",
    "Hair",
    "I cannot tell",
    "Ice",
    "Leather",
    "Liquid, non-water",
    "Metal",
    "Mirror",
    "Not on list",
    "Paint/plaster/enamel",
    "Paper",
    "Pearl",
    "Photograph/painting",
    "Plastic, clear",
    "Plastic, non-clear",
    "Rubber/latex",
    "Sand",
    "Skin/lips",
    "Sky",
    "Snow",
    "Soap",
    "Soil/mud",
    "Sponge",
    "Stone, natural",
    "Stone, polished",
    "Styrofoam",
    "Tile",
    "Wallpaper",
    "Water",
    "Wax",
    "Whiteboard",
    "Wicker",
    "Wood",
    "Wood, tree",
    "Bad polygon",
    "Multiple materials",
    "Asphalt"
  ]

## Download the weights from
- [SAM checkpoint](https://huggingface.co/HCMUE-Research/SAM-vit-h/blob/main/sam_vit_h_4b8939.pth) and [GroundingDINO](https://huggingface.co/ShilongLiu/GroundingDINO/blob/main/groundingdino_swint_ogc.pth)

## WandB login
```
pixi run wandb login
```
- change the wandb init
```
# Initialize the W&B run
    wandb.init(
        project="material-classification",       # Groups all your experiments together
        name="offline-baseline-vitb-clip",       # Name of this specific run
        notes="Testing baseline fusion of DINOv2 and Qwen/CLIP on cached tensors.",
        tags=["baseline", "rrc", "iiith", "offline-cache"],
        config=config                            # Automatically tracks all your hyperparameters
    )
```
- the result will look like
```
wandb: Run summary:
wandb:          epoch 49
wandb: train/accuracy 0.82297
wandb:     train/loss 0.56523
wandb:   val/accuracy 0.77531
wandb:       val/loss 0.77264
```
![curves](./assests/loss_curves.png)

## multi GPU instructions
- to transfer dataset to headless servers or SLURM servers use especially for large datasets
```
rsync -avz /path/to/dataset user@destination_server_ip:/path/to/destination/
```
- use `run_serilization_multi_GPU.py` and making sure to adjust the --nproc_per_node to match the exact number of GPUs
- before running the code below remember to check the GPU which are free using `nvitop`
- By setting `CUDA_VISIBLE_DEVICES=0,1,2` you are tricking your Python environment.
1. The physical GPU 0 becomes cuda:0 (Local Rank 0)
2. The physical GPU 1 becomes cuda:1 (Local Rank 1)
3. The physical GPU 2 becomes cuda:2 (Local Rank 2)
```
tmux new -s Segmaterial_caching
CUDA_VISIBLE_DEVICES=0,1,2 torchrun --nproc_per_node=3 run_serialization_multi_gpu.py --config config/config.toml
```

## Citation
```
@inproceedings{lin2026harnessing,
  title={Harnessing the power of foundation models for accurate material classification},
  author={Lin, Qingran and Yang, Fengwei and Zhu, Chaolun},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  pages={3636--3645},
  year={2026}
}
```