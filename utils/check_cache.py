import os
import torch
from tqdm import tqdm

def scan_cache():
    cache_dir = "/scratch2/SegObjectMaterial/tensor_cache_dir"  # <-- Verify this path
    bad_files = []
    
    # Only scan the vision tensors since they threw the error
    files = [f for f in os.listdir(cache_dir) if f.endswith("_vision.pt")]
    print(f"Scanning {len(files)} cached vision tensors...")
    
    for f in tqdm(files):
        file_path = os.path.join(cache_dir, f)
        try:
            tensor = torch.load(file_path)
            if not torch.isfinite(tensor).all():
                bad_files.append(f)
        except Exception as e:
            print(f"Failed to load {f}: {e}")
            bad_files.append(f)
            
    print(f"\n--- DIAGNOSTIC RESULTS ---")
    print(f"Total Files Scanned: {len(files)}")
    print(f"Corrupted Files: {len(bad_files)}")

if __name__ == "__main__":
    scan_cache()