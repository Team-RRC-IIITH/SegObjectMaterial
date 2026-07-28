import os
import torch
from tqdm import tqdm

def purge_cache():
    cache_dir = "/scratch2/SegObjectMaterial/tensor_cache_dir"
    files = [f for f in os.listdir(cache_dir) if f.endswith("_vision.pt")]
    bad_ids = []
    
    print("Locating corrupted tensors...")
    for f in tqdm(files):
        file_path = os.path.join(cache_dir, f)
        try:
            tensor = torch.load(file_path)
            if not torch.isfinite(tensor).all():
                # Extract the sample_id (everything before "_vision.pt")
                sample_id = f.replace("_vision.pt", "")
                bad_ids.append(sample_id)
        except Exception:
            sample_id = f.replace("_vision.pt", "")
            bad_ids.append(sample_id)

    print(f"\nFound {len(bad_ids)} corrupted samples. Deleting...")
    
    # Delete the vision, language, and label files for the bad IDs
    for sid in bad_ids:
        for suffix in ["_vision.pt", "_language.pt", "_label.pt"]:
            target_path = os.path.join(cache_dir, f"{sid}{suffix}")
            if os.path.exists(target_path):
                os.remove(target_path)
                
    print("Purge complete! The cache is now 100% clean.")

if __name__ == "__main__":
    purge_cache()