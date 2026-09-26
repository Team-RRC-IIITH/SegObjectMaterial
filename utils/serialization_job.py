"""
Shared entry point for every feature-serialization script.

There are four (dataset x model-generation) combinations -- DMS/FMD crossed with
base (DINOv2+CLIP) and latest (DINOv3+SigLIP2) -- and they differ only in which
dataset class and which stream modules they import. Keeping four hand-written
copies of the same argument parsing and config wiring has already cost real bugs
in this repo: `serialization_batch_size` had to be patched into three files by
hand, and one of them silently ignored it because it never passed batch_size at
all.

So the per-combination scripts are thin declarations and the behaviour lives here.
"""

import argparse

import tomli as tomllib

from utils.dataset import serialize_dataset_feature


def run_serialization_job(description, default_config, dataset_cls,
                          vision_cls, language_cls,
                          expected_vision_dim=None, expected_language_dim=None):
    """
    Parse --config, build the dataset and both streams, and cache the features.

    expected_*_dim are the dims the chosen streams actually emit. They are
    checked against the config up front because the alternative is discovering
    the mismatch hours later: the cache gets written at the stream's true width,
    and training then dies in the fusion head's dimension check with the whole
    run wasted. This has bitten twice already (config.toml declaring 1024 while
    the base streams emit 768, and the SigLIP2 output-type change).
    """
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--config", type=str, default=default_config,
        help=f"TOML config for this pipeline (default: {default_config})",
    )
    args = parser.parse_args()

    print(f"Loading configuration from: {args.config}")
    with open(args.config, "rb") as f:
        config = tomllib.load(f)

    _check_dim(config, "vision_dim", expected_vision_dim, vision_cls)
    _check_dim(config, "language_dim", expected_language_dim, language_cls)

    # No transforms: the streams need clean PIL images so they can crop to the
    # object's bounding box themselves.
    raw_dataset = dataset_cls(config_path=args.config, transform=None)

    vision_stream = vision_cls()
    language_stream = language_cls()

    serialize_dataset_feature(
        raw_dataset=raw_dataset,
        vision_stream=vision_stream,
        language_stream=language_stream,
        output_dir=config["data"]["tensor_cache_dir"],
        batch_size=config["training"].get(
            "serialization_batch_size", config["training"]["batch_size"]
        ),
    )


def _check_dim(config, key, expected, stream_cls):
    if expected is None:
        return
    declared = config["model"][key]
    if declared != expected:
        raise SystemExit(
            f"Config declares {key}={declared}, but {stream_cls.__module__} emits "
            f"{expected}.\nThe cache would be written at {expected}-d and training "
            f"would then fail its dimension check. Fix {key} in the config, or point "
            f"--config at the file that matches these streams."
        )
