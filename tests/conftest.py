"""
Shared test setup.

Everything here runs on a CPU-only CI runner with no datasets, no feature
caches and no model weights: tests build small synthetic inputs instead.
"""

import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

# Never touch a GPU, the network, or W&B from a test -- also when run on the
# shared lab server, where the GPU belongs to whoever is training.
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("WANDB_MODE", "disabled")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("MPLBACKEND", "Agg")
