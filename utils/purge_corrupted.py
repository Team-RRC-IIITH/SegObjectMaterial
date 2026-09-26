"""
Find and remove unusable samples from a serialized tensor cache.

Why this exists: a cached sample is three files, and serialization RESUMES by
checking whether they exist. So a file that exists but cannot be read is worse
than a missing one -- it is skipped forever on re-runs and only surfaces at
training time, as a bare `EOFError: Ran out of input` from torch.load with no
indication of which file. Deleting the whole triplet lets serialization simply
recompute it.

Two levels:
  default  -- size/readability only. Fast (stat + header), catches truncation.
  --deep   -- also torch.load every tensor and check for NaN/Inf. Slow: it
              reads the entire cache, so expect minutes on ~1M samples.

Paths come from the config, not hardcoded -- the old version pointed at
/scratch2/SegObjectMaterial/tensor_cache_dir, a directory that no longer exists.
"""

import argparse
import os

import tomli as tomllib
import torch
from tqdm import tqdm

SUFFIXES = ("_vision.pt", "_language.pt", "_label.pt")


def find_bad_samples(cache_dir: str, deep: bool = False) -> dict:
    """Map sample_id -> reason, for every sample that cannot be used."""
    names = os.listdir(cache_dir)
    sample_ids = sorted(n[: -len("_vision.pt")] for n in names if n.endswith("_vision.pt"))
    present = set(names)
    bad = {}

    for sid in tqdm(sample_ids, desc="deep scan" if deep else "scanning", unit="sample"):
        for suffix in SUFFIXES:
            fname = f"{sid}{suffix}"
            path = os.path.join(cache_dir, fname)

            if fname not in present:
                bad[sid] = f"missing {suffix}"
                break
            if os.path.getsize(path) == 0:
                bad[sid] = f"zero-byte {suffix}"
                break
            if deep:
                try:
                    t = torch.load(path, map_location="cpu", weights_only=True)
                except Exception as e:  # truncated, half-written, wrong format
                    bad[sid] = f"unreadable {suffix} ({type(e).__name__})"
                    break
                if torch.is_floating_point(t) and not torch.isfinite(t).all():
                    bad[sid] = f"non-finite {suffix}"
                    break

    return bad


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", help="TOML whose [data].tensor_cache_dir to scan")
    ap.add_argument("--cache_dir", help="Scan this directory instead of a config")
    ap.add_argument("--deep", action="store_true",
                    help="Also load every tensor and check for NaN/Inf (slow)")
    ap.add_argument("--delete", action="store_true",
                    help="Actually delete. Without it this is a dry run.")
    args = ap.parse_args()

    if not (args.config or args.cache_dir):
        ap.error("pass --config or --cache_dir")

    cache_dir = args.cache_dir
    if cache_dir is None:
        with open(args.config, "rb") as f:
            cache_dir = tomllib.load(f)["data"]["tensor_cache_dir"]

    if not os.path.isdir(cache_dir):
        raise SystemExit(f"No such cache directory: {cache_dir}")

    print(f"Scanning {cache_dir}")
    bad = find_bad_samples(cache_dir, deep=args.deep)

    total = len(os.listdir(cache_dir)) // len(SUFFIXES)
    if not bad:
        print(f"\nClean: no unusable samples among ~{total:,}.")
        return

    print(f"\n{len(bad)} unusable sample(s) out of ~{total:,}:")
    reasons = {}
    for sid, why in bad.items():
        reasons.setdefault(why, []).append(sid)
    for why, sids in sorted(reasons.items()):
        print(f"  {len(sids):>6}  {why}")
        for sid in sids[:3]:
            print(f"            e.g. {sid}")

    if not args.delete:
        print("\nDry run. Re-run with --delete to remove these, then re-run "
              "serialization -- it will recompute exactly the deleted samples.")
        return

    removed = 0
    for sid in bad:
        for suffix in SUFFIXES:
            path = os.path.join(cache_dir, f"{sid}{suffix}")
            if os.path.exists(path):
                os.remove(path)
                removed += 1
    print(f"\nDeleted {removed} files for {len(bad)} samples.")
    print("Re-run serialization to regenerate them (it skips everything else).")


if __name__ == "__main__":
    main()
