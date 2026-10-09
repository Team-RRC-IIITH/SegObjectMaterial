import os
import json
import cv2
from src.language_stream import LanguageStreamExtractor
from src.vision_stream import VisionStreamExtractor
from src.grounding import grounded_material_prompt, mask_area, mask_to_bbox
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import tomli as tomllib
from tqdm import tqdm
import numpy as np

# Sample ids are "<source-image>__<qualifiers>". Everything before the first
# double underscore identifies the source IMAGE, which is what train/val
# splitting must group on to avoid leaking crops of one image across the split.
GROUP_DELIMITER = "__"


def sample_id_to_group(sample_id: str) -> str:
    """Source-image group key for a cached sample id."""
    return sample_id.split(GROUP_DELIMITER, 1)[0]


class MaterialDataset(Dataset):
    """
    Handles loading raw images and dense semantic masks.
    Dynamically converts multi-class DMS masks into isolated binary masks
    for single-label material classification.

    Each sample is one CONNECTED COMPONENT of one material class, not one
    (image, class) pair: a DMS image containing two separate plastic objects
    yields two samples rather than a single mask spanning both, which would
    otherwise average two unrelated objects into one feature vector and produce
    a bounding box covering the empty space between them.

    Component filtering matters a great deal for cost. DMS is a DENSE semantic
    annotation, so a class region routinely shatters into dozens of fragments
    (measured on 400 real masks: 7.5 components per image/class on average, up
    to 202, and 69% of all components are under 0.1% of the frame). Keeping all
    of them multiplies the dataset -- and therefore the VLM captioning time --
    by ~7.5x while adding samples whose crops are a dozen pixels wide.

    Tunable from the config's [data] section:
        min_instance_area  -- absolute pixel floor          (default 1000)
        min_instance_frac  -- fraction-of-frame floor       (default 0.001)
        max_instances_per_class -- keep only the K largest  (default 0 = all)
    A component is kept when its area >= max(min_instance_area,
    min_instance_frac * frame_area), so the threshold scales with image size.
    """

    DEFAULT_MIN_INSTANCE_AREA = 1000
    DEFAULT_MIN_INSTANCE_FRAC = 0.001
    DEFAULT_MAX_INSTANCES_PER_CLASS = 0  # 0 = unlimited

    def __init__(self, config_path: str, transform=None) -> None:
        with open(config_path, "rb") as f:
            self.config = tomllib.load(f)["data"]

        self.transform = transform
        self.dataset_type = self.config["dataset_type"]
        self.image_dir = self.config["image_dir"]
        self.mask_dir = self.config["mask_dir"]

        self.min_instance_area = int(
            self.config.get("min_instance_area", self.DEFAULT_MIN_INSTANCE_AREA))
        self.min_instance_frac = float(
            self.config.get("min_instance_frac", self.DEFAULT_MIN_INSTANCE_FRAC))
        self.max_instances_per_class = int(
            self.config.get("max_instances_per_class", self.DEFAULT_MAX_INSTANCES_PER_CLASS))

        # Retrieve the target JSON path from config (or default to labels.json)
        labels_path = self.config.get("labels_file", "labels.json")

        # If the user provided a directory instead of a file, append the filename
        if os.path.isdir(labels_path):
            labels_path = os.path.join(labels_path, "labels.json")

        # If the json index DOES NOT exist, build it from the PNG
        if not os.path.exists(labels_path):
            self.annotations = self._build_and_cache_index(labels_path)
        else:
            # If it DOES exist, just load it
            with open(labels_path, "r") as f:
                # Expected format: [{"image_name": ..., "label": 3, "component_id": 1}, ...]
                self.annotations = json.load(f)
            self._validate_index_schema(labels_path)

    def _validate_index_schema(self, labels_path: str) -> None:
        """
        Reject a pre-existing index written before per-instance splitting existed.

        Silently loading the old schema would make __getitem__ fall back to
        whole-class masks while the sample ids claim to be per-instance -- the
        kind of mismatch that only shows up as unexplained accuracy loss.
        """
        if self.annotations and "component_id" not in self.annotations[0]:
            raise ValueError(
                f"'{labels_path}' uses the OLD index schema (no 'component_id'). It was "
                f"built before connected-component instance splitting was added.\n"
                f"Delete or rename that file so it can be rebuilt, and regenerate the "
                f"tensor cache -- the old cached .pt features are stale too."
            )

    def _build_and_cache_index(self, cache_path: str) -> list:
        """
        Scans the mask directory and splits every material class present in an
        image into its individual connected components, one sample each.
        """
        print("No JSON index found. Scanning DMS .png masks to build dataset index...")
        print(f"  filtering: area >= max({self.min_instance_area}px, "
              f"{self.min_instance_frac:g} x frame)"
              + (f", top-{self.max_instances_per_class} per image+class"
                 if self.max_instances_per_class else ", all components kept"))
        annotations = []
        skipped_small = 0
        skipped_topk = 0

        image_files = [f for f in os.listdir(self.image_dir) if f.endswith(('.jpg', '.png'))]

        for img_name in tqdm(image_files, desc="Indexing images"):
            # Apple DMS masks typically share the image name but use a .png extension
            mask_name = os.path.splitext(img_name)[0] + ".png" if self.dataset_type == "apple_dms" else img_name
            mask_path = os.path.join(self.mask_dir, mask_name)

            if os.path.exists(mask_path):
                # open mask and extract unique pixel values (class ids)
                mask_np = np.array(Image.open(mask_path))
                if mask_np.ndim > 2:
                    mask_np = mask_np[..., 0]

                # Threshold scales with image size, so the same setting behaves
                # consistently across DMS's varying resolutions.
                frame_area = mask_np.shape[0] * mask_np.shape[1]
                area_floor = max(self.min_instance_area,
                                 int(self.min_instance_frac * frame_area))

                unique_classes = np.unique(mask_np)

                for cls_id in unique_classes:
                    # Skip the background/unlabeled class (0 in DMS)
                    if cls_id == 0:
                        continue

                    # Split this class into physically separate instances.
                    # WithStats gives per-component areas in one pass -- calling
                    # connectedComponents once per component would be O(n^2).
                    class_mask = (mask_np == cls_id).astype(np.uint8)
                    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(
                        class_mask, connectivity=8
                    )

                    kept = []
                    for component_id in range(1, num_labels):
                        area = int(stats[component_id, cv2.CC_STAT_AREA])
                        if area < area_floor:
                            skipped_small += 1
                            continue
                        kept.append((area, component_id))

                    # Optionally keep only the K largest fragments of this class
                    if self.max_instances_per_class:
                        kept.sort(reverse=True)
                        skipped_topk += max(0, len(kept) - self.max_instances_per_class)
                        kept = kept[:self.max_instances_per_class]

                    for area, component_id in kept:
                        annotations.append({
                            "image_name": img_name,
                            "mask_name": mask_name,
                            "label": int(cls_id),
                            "component_id": int(component_id),
                            "area": area,
                        })

        print(f"Index built: {len(annotations)} material instances "
              f"({skipped_small} below the area floor"
              + (f", {skipped_topk} beyond top-{self.max_instances_per_class}"
                 if self.max_instances_per_class else "") + " skipped).")
        print(f"Caching index to {cache_path} for lightning-fast loading next time...")

        # Save the generated index to disk
        os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
        with open(cache_path, "w") as f:
            json.dump(annotations, f)

        return annotations

    def __len__(self):
        return len(self.annotations)

    def __getitem__(self, idx):
        item = self.annotations[idx]
        img_name = item["image_name"]
        mask_name = item["mask_name"]
        target_label = item["label"]
        component_id = item["component_id"]

        img_path = os.path.join(self.image_dir, img_name)
        mask_path = os.path.join(self.mask_dir, mask_name)

        image = Image.open(img_path).convert("RGB")
        mask_full = Image.open(mask_path)

        # ISOLATE the one connected component this sample refers to.
        # cv2.connectedComponents is deterministic (raster-order labelling), so
        # component_id resolves to the same blob as it did at index-build time.
        mask_np = np.array(mask_full)
        binary_mask_np = _component_mask(mask_np, target_label, component_id).astype(np.uint8) * 255

        # L is grayscale
        binary_mask = Image.fromarray(binary_mask_np, mode="L")

        if self.transform:
            image = self.transform(image)

        # Unique sample id; text before "__" is the source-image group key
        basename = os.path.splitext(img_name)[0]
        sample_id = f"{basename}{GROUP_DELIMITER}class{target_label}{GROUP_DELIMITER}inst{component_id}"

        return image, binary_mask, target_label, sample_id


def _component_mask(mask_np: np.ndarray, class_id: int, component_id: int) -> np.ndarray:
    """
    Boolean mask of a single connected component of one class.

    Uses connectedComponentsWithStats -- the SAME call the index builder uses.
    OpenCV can pick a different labelling algorithm for the plain
    connectedComponents variant, and a differing label order here would silently
    hand back the wrong blob for a given component_id.
    """
    # Must match the index builder's channel handling exactly, or component_id
    # would resolve against a differently-shaped array.
    if mask_np.ndim > 2:
        mask_np = mask_np[..., 0]

    class_mask = (mask_np == class_id).astype(np.uint8)
    _, labelled, _, _ = cv2.connectedComponentsWithStats(class_mask, connectivity=8)
    return labelled == component_id
    
# class SerializedTensorDataset(Dataset):
#     """
#     Bypasses raw image loading entirely during training loop iterations.
#     Loads pre-extracted frozen DINOv2 and CLIP embeddings directly from disk cache.
#     """
#     def __init__(self, cache_dir: str) -> None:
#         self.cache_dir = cache_dir
        
#         # Check if the directory even exists
#         if not os.path.exists(cache_dir):
#             raise FileNotFoundError(f"Cache directory not found at: {os.path.abspath(cache_dir)}")
        
#         # Filter files by visual naming tags to count complete pairs
#         self.file_basenames = [
#             f.replace("_vision.pt", "") 
#             for f in os.listdir(cache_dir) 
#             if f.endswith("_vision.pt")
#         ]
        
#         if len(self.file_basenames) == 0:
#             raise ValueError(
#                 f"No serialized tensor features found in '{os.path.abspath(cache_dir)}'. "
#                 f"Please ensure you run 'run_serialization.py' first to extract your DINOv2 and CLIP features."
#             )
        
#     def __len__(self):
#         return len(self.file_basenames)
    
#     def __getitem__(self, idx):
#         basename = self.file_basenames[idx]
        
#         # Load pre-saved static tensors directly to CPU/GPU memory space
#         vis_emb = torch.load(os.path.join(self.cache_dir, f"{basename}_vision.pt"))
#         lang_emb = torch.load(os.path.join(self.cache_dir, f"{basename}_language.pt"))
#         label = torch.load(os.path.join(self.cache_dir, f"{basename}_label.pt"))
        
#         # remove batch singleton dimension often added during extraction [1, Dim] -> [Dim]
#         return vis_emb.squeeze(0), lang_emb.squeeze(0), label

class SerializedTensorDataset(Dataset):
    """
    Bypasses raw image loading entirely during training loop iterations.
    Loads pre-extracted frozen DINO and SigLIP2/CLIP embeddings directly from disk cache,
    automatically unrolling multi-object tensor files into individual 1D samples.
    """
    def __init__(self, cache_dir: str) -> None:
        self.cache_dir = cache_dir
        
        if not os.path.exists(cache_dir):
            raise FileNotFoundError(f"Cache directory not found at: {os.path.abspath(cache_dir)}")
        
        file_basenames = sorted([
            f.replace("_vision.pt", "") 
            for f in os.listdir(cache_dir) 
            if f.endswith("_vision.pt")
        ])
        
        if len(file_basenames) == 0:
            raise ValueError(
                f"No serialized tensor features found in '{os.path.abspath(cache_dir)}'. "
                f"Please ensure you run feature extraction first."
            )
        
        self.samples = []
        print(f"\n[Dataset] Indexing and unrolling cached tensors from: {os.path.abspath(cache_dir)}...")
        
        for basename in file_basenames:
            vis_path = os.path.join(self.cache_dir, f"{basename}_vision.pt")
            lang_path = os.path.join(self.cache_dir, f"{basename}_language.pt")
            label_path = os.path.join(self.cache_dir, f"{basename}_label.pt")
            
            # Skip if any component is missing
            if not (os.path.exists(lang_path) and os.path.exists(label_path)):
                continue
                
            try:
                vis_emb = torch.load(vis_path, map_location="cpu", weights_only=True)
                lang_emb = torch.load(lang_path, map_location="cpu", weights_only=True)
                label = torch.load(label_path, map_location="cpu", weights_only=True)
            except Exception as e:
                # A bare "EOFError: Ran out of input" from deep inside torch gives
                # no clue which of ~1M files is bad. Name it, and name the fix.
                raise RuntimeError(
                    f"Cached sample '{basename}' is unreadable ({type(e).__name__}: {e}).\n"
                    f"  in: {self.cache_dir}\n"
                    f"Repair with:\n"
                    f"  python utils/purge_corrupted.py --cache_dir {self.cache_dir} --delete\n"
                    f"then re-run serialization; it recomputes only the deleted samples."
                ) from e
            
            # Ensure tensors are at least 2D [N, Dim] for consistent indexing
            if vis_emb.dim() == 1:
                vis_emb = vis_emb.unsqueeze(0)
            if lang_emb.dim() == 1:
                lang_emb = lang_emb.unsqueeze(0)
                
            # Standardize label tensor to match object count N
            if not isinstance(label, torch.Tensor):
                label = torch.tensor([label] * vis_emb.size(0))
            else:
                if label.dim() == 0:
                    label = label.unsqueeze(0)
                # A single label for a multi-object file applies to every object.
                # (Was an `elif`, so a scalar label with N > 1 objects stayed size 1
                # and indexing object 1 raised IndexError.)
                if label.size(0) != vis_emb.size(0):
                    label = label.expand(vis_emb.size(0))
            
            # Unroll multi-object frames into individual 1D samples
            num_objects = vis_emb.size(0)
            # for i in range(num_objects):
            #     self.samples.append({
            #         "vis": vis_emb[i].float(),    # Guaranteed 1D [Vision_Dim] (e.g. [1024])
            #         "lang": lang_emb[i].float(),  # Guaranteed 1D [Lang_Dim] (e.g. [768])
            #         "label": label[i].long()      # Scalar long tensor
            #     })
                
            for i in range(num_objects):
                v = vis_emb[i].float()
                l = lang_emb[i].float()
                
                # --- NEW: Robust Sequence Flattening ---
                # If a tensor was cached with a sequence length (e.g., [64, 768]),
                # we collapse it down to exactly 1D (e.g., [768]) using a mean pool.
                if v.dim() > 1:
                    v = v.mean(dim=0)
                if l.dim() > 1:
                    l = l.mean(dim=0)
                    
                self.samples.append({
                    "vis": v,                     # Now strictly 1D
                    "lang": l,                    # Now strictly 1D
                    "label": label[i].long(),
                    # Source-image key, so a split can keep all crops of one
                    # image on the same side (see stratified_group_split)
                    "group": sample_id_to_group(basename),
                })

        print(f"[Dataset] Loaded {len(self.samples)} uniform object samples across {len(file_basenames)} cache files.\n")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        item = self.samples[idx]
        return item["vis"], item["lang"], item["label"]

    def get_labels(self) -> np.ndarray:
        """Per-sample integer labels, aligned with dataset indices."""
        return np.asarray([int(s["label"]) for s in self.samples], dtype=np.int64)

    def get_groups(self) -> np.ndarray:
        """Per-sample source-image group keys, aligned with dataset indices."""
        return np.asarray([s["group"] for s in self.samples])


def stratified_group_split(dataset: "SerializedTensorDataset", val_ratio: float = 0.2, seed: int = 42):
    """
    Class-stratified, image-grouped train/val split.

    Two properties a plain random_split does not give:
      * GROUPED -- every crop from one source image lands on the same side. DMS
        yields many material instances per image, so a random split over
        instances puts crops of the same image in both train and val, and the
        validation number is then optimistic (leakage).
      * STRATIFIED -- per-class proportions are preserved across the split,
        matching the Apple DMS protocol and keeping rare materials present in
        both halves.

    Returns:
        (train_indices, val_indices) as numpy arrays of dataset indices.
    """
    from sklearn.model_selection import StratifiedGroupKFold

    labels = dataset.get_labels()
    groups = dataset.get_groups()

    # One fold of an n-way split is the validation set (val_ratio=0.2 -> 5 folds)
    n_splits = max(2, int(round(1.0 / val_ratio)))
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    train_idx, val_idx = next(splitter.split(np.zeros(len(labels)), labels, groups))

    n_shared = len(set(groups[train_idx]) & set(groups[val_idx]))
    if n_shared:
        raise RuntimeError(f"Split leaked {n_shared} source images across train/val.")

    return train_idx, val_idx


def custom_collate(batch):
    images, mask_images, labels, sample_ids = zip(*batch)
    return list(images), list(mask_images), list(labels), list(sample_ids)
    
def serialize_dataset_feature(raw_dataset, vision_stream, language_stream, output_dir, batch_size=8):
    """
    Utility loop to process raw data through frozen foundation models exactly once,
    saving outputs to disk to minimize training epoch overhead.
    """
    os.makedirs(output_dir, exist_ok=True)
    print(f"Beginning dataset feature serialization to {output_dir}...")
    
    dataloader = DataLoader(
        raw_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        collate_fn=custom_collate
    )
    
    if hasattr(vision_stream, "backbone"): 
        vision_stream.backbone.eval()
    if hasattr(language_stream, "clip_text_encoder"): 
        language_stream.clip_text_encoder.eval()
    
    for images, masks, labels, sample_ids in tqdm(dataloader, desc="Serializing Batches"):
        indices_to_process = [
            i for i, sid in enumerate(sample_ids)
            if not (
                os.path.exists(os.path.join(output_dir, f"{sid}_vision.pt"))
                and os.path.exists(os.path.join(output_dir, f"{sid}_language.pt"))
                and os.path.exists(os.path.join(output_dir, f"{sid}_label.pt"))
            )
        ]
        if not indices_to_process:
            continue

        batch_images = [images[i] for i in indices_to_process]
        batch_masks = [masks[i] for i in indices_to_process]
        batch_labels = [labels[i] for i in indices_to_process]
        batch_ids = [sample_ids[i] for i in indices_to_process]

        batch_images, batch_masks, batch_labels, batch_ids, batch_bboxes = _drop_empty_masks(
            batch_images, batch_masks, batch_labels, batch_ids
        )
        if not batch_ids:
            continue

        _extract_and_save_with_oom_retry(
            vision_stream, language_stream, output_dir,
            batch_images, batch_masks, batch_labels, batch_ids, batch_bboxes,
        )

    print("Pre-computation completed successfully.")


def _extract_and_save_with_oom_retry(vision_stream, language_stream, output_dir,
                                     images, masks, labels, ids, bboxes):
    """
    Extract and save one batch, halving it on CUDA OOM instead of dying.

    Serialization runs for hours over hundreds of thousands of samples, and VLM
    memory scales with image resolution, so a single unusually large frame can
    OOM a batch size that has worked fine all night. Losing the process to that
    costs the model-load time and whatever was in flight, so instead the batch is
    retried in halves, down to single samples. A sample that OOMs even alone is
    reported and skipped rather than killing the run.

    Measured headroom for context (RTX 4090, 23.6 GiB): Qwen2.5-VL-7B bf16 plus
    CLIP and DINOv2 occupy 16.2 GiB before any activations, so only ~7.4 GiB is
    left -- batch 16 peaks at 19.2 GiB and batch 32 OOMs outright.
    """
    pending = [(0, len(ids))]

    while pending:
        lo, hi = pending.pop(0)
        try:
            with torch.no_grad():
                vis_feats, lang_feats = _extract_grounded_features(
                    vision_stream, language_stream,
                    images[lo:hi], masks[lo:hi], bboxes[lo:hi],
                )
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if hi - lo == 1:
                print(f"\n[OOM] skipping '{ids[lo]}' -- too large even alone "
                      f"(image {images[lo].size}).")
                continue
            mid = lo + (hi - lo) // 2
            print(f"\n[OOM] retrying {hi - lo} samples as {mid - lo} + {hi - mid}.")
            pending[:0] = [(lo, mid), (mid, hi)]
            continue

        for i, sid in enumerate(ids[lo:hi]):
            _atomic_save(vis_feats[i].cpu(), os.path.join(output_dir, f"{sid}_vision.pt"))
            _atomic_save(lang_feats[i].cpu(), os.path.join(output_dir, f"{sid}_language.pt"))
            _atomic_save(torch.tensor(labels[lo + i], dtype=torch.long),
                         os.path.join(output_dir, f"{sid}_label.pt"))


def _atomic_save(obj, path):
    """
    Write via a temp file + rename so an interrupted run cannot leave a truncated
    .pt behind.

    This matters because serialization resumes by checking whether a file EXISTS.
    A half-written tensor from a killed job would be silently skipped on the next
    run and then blow up at training time as a corrupt/NaN feature -- which is
    what utils/purge_corrupted.py had to clean up after. rename() is atomic on
    the same filesystem, so a file is either absent or complete.
    """
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "wb") as f:
        torch.save(obj, f)
        f.flush()
        os.fsync(f.fileno())   # force to disk before the rename makes it visible

    # A rename is atomic, but it will happily publish a zero-byte file. That has
    # actually happened here (16 samples, all three files empty), and because
    # resume only checks EXISTENCE those files were then skipped forever and
    # surfaced at training time as "EOFError: Ran out of input". Verify first.
    if os.path.getsize(tmp) == 0:
        os.remove(tmp)
        raise IOError(f"refusing to publish a zero-byte tensor for {path}")

    os.replace(tmp, path)


def _drop_empty_masks(images, masks, labels, sample_ids):
    """
    Filter out degenerate samples and compute each survivor's bounding box.

    An all-zero mask blacks out the entire crop, which is what produces the
    non-finite cached vision tensors that utils/purge_corrupted.py exists to
    clean up after. Skipping them here removes the problem at the source.
    """
    keep_images, keep_masks, keep_labels, keep_ids, keep_bboxes = [], [], [], [], []

    for img, msk, lbl, sid in zip(images, masks, labels, sample_ids):
        if mask_area(msk) <= 0:
            print(f"[Serialize] Skipping '{sid}': empty mask (0 foreground pixels).")
            continue

        keep_images.append(img)
        keep_masks.append(msk)
        keep_labels.append(lbl)
        keep_ids.append(sid)
        keep_bboxes.append(mask_to_bbox(msk))

    return keep_images, keep_masks, keep_labels, keep_ids, keep_bboxes


def _extract_grounded_features(vision_stream, language_stream, images, masks, bboxes):
    """
    Run both streams grounded on the SAME object.

    The vision stream crops to the object's box before resizing; the language
    stream is given a per-image prompt naming that box. Previously the VLM saw
    the whole uncropped frame with a generic "the foreground object" prompt,
    which is ambiguous whenever a frame contains more than one material.
    """
    vis_feats = vision_stream.extract_features(images, mask=masks, bbox=bboxes)

    prompts = [grounded_material_prompt(b) for b in bboxes]
    lang_feats = language_stream.extract_features(images, prompt=prompts)

    _check_batch_features(vis_feats, len(images), "vision")
    _check_batch_features(lang_feats, len(images), "language")

    return vis_feats, lang_feats


def _check_batch_features(feats, batch_size, which):
    """
    Insist a stream returned a real [batch, dim] tensor before anything is cached.

    Caching is write-once and resume SKIPS whatever already exists, so a stream
    that returns the wrong object poisons the dataset permanently and silently.
    That is not hypothetical: under transformers 5.x SigLIP2's get_text_features
    returns a ModelOutput rather than a tensor, and indexing it per-sample yielded
    last_hidden_state for sample 0 and pooler_output for sample 1 -- both written
    to disk as embeddings, with no error until sample 2. SerializedTensorDataset
    would then have mean-pooled the stray sequence axis and trained on it happily.

    A crash here costs one batch; silent corruption costs a whole training run.
    """
    if not isinstance(feats, torch.Tensor):
        raise TypeError(
            f"{which} stream returned {type(feats).__name__}, not a Tensor. "
            f"If it is a transformers ModelOutput, pick the pooled field "
            f"explicitly (e.g. .pooler_output) inside the stream."
        )
    if feats.dim() != 2 or feats.shape[0] != batch_size:
        raise ValueError(
            f"{which} stream returned shape {tuple(feats.shape)}; expected "
            f"({batch_size}, dim) -- one row per sample in the batch."
        )


def serialize_dataset_feature_distributed(dataloader, vision_stream, language_stream, output_dir):
    """
    Distributed utility loop to process raw data through frozen foundation models.
    Accepts a pre-configured DataLoader (with DistributedSampler) to enable multi-GPU extraction.
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Fetch local rank to prevent terminal clutter
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    
    if local_rank == 0:
        print(f"Beginning distributed dataset feature serialization to {output_dir}...")
    
    if hasattr(vision_stream, "backbone"): 
        vision_stream.backbone.eval()
    if hasattr(language_stream, "clip_text_encoder"): 
        language_stream.clip_text_encoder.eval()
        
    # Add the GPU rank to the tqdm description to track progress on each device
    iterator = tqdm(dataloader, desc=f"[GPU {local_rank}] Serializing")
    
    for images, masks, labels, sample_ids in iterator:
        indices_to_process = [
            i for i, sid in enumerate(sample_ids)
            if not (
                os.path.exists(os.path.join(output_dir, f"{sid}_vision.pt"))
                and os.path.exists(os.path.join(output_dir, f"{sid}_language.pt"))
                and os.path.exists(os.path.join(output_dir, f"{sid}_label.pt"))
            )
        ]
        if not indices_to_process:
            continue

        batch_images = [images[i] for i in indices_to_process]
        batch_masks = [masks[i] for i in indices_to_process]
        batch_labels = [labels[i] for i in indices_to_process]
        batch_ids = [sample_ids[i] for i in indices_to_process]

        batch_images, batch_masks, batch_labels, batch_ids, batch_bboxes = _drop_empty_masks(
            batch_images, batch_masks, batch_labels, batch_ids
        )
        if not batch_ids:
            continue

        with torch.no_grad():
            vis_feats, lang_feats = _extract_grounded_features(
                vision_stream, language_stream, batch_images, batch_masks, batch_bboxes
            )

        for i, sid in enumerate(batch_ids):
            _atomic_save(vis_feats[i].cpu(), os.path.join(output_dir, f"{sid}_vision.pt"))
            _atomic_save(lang_feats[i].cpu(), os.path.join(output_dir, f"{sid}_language.pt"))
            _atomic_save(torch.tensor(batch_labels[i], dtype=torch.long),
                         os.path.join(output_dir, f"{sid}_label.pt"))

    if local_rank == 0:
        print("Distributed pre-computation completed successfully.")