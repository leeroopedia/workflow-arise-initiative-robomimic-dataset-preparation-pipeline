#!/usr/bin/env python3
"""
Run the full dataset preparation pipeline.

Orchestrates all four steps: download, observation extraction, train/val
split, and dataset size filtering. Configuration is loaded from a YAML file.

Usage:
    # Run the full pipeline with default config
    python scripts/run_pipeline.py --config config/pipeline_config.yaml

    # Run specific steps only
    python scripts/run_pipeline.py --config config/pipeline_config.yaml --steps download split filter

    # Run with a specific dataset path (skip download)
    python scripts/run_pipeline.py --config config/pipeline_config.yaml \\
        --steps split filter --dataset /path/to/low_dim.hdf5

    python scripts/run_pipeline.py --help
"""
import argparse
import logging
import sys
from pathlib import Path
from typing import Dict, Any, List, Optional

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.download import download_datasets
from src.splitting import split_train_val_from_hdf5
from src.filtering import filter_dataset_size

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

ALL_STEPS = ["download", "extract", "split", "filter"]


def load_config(config_path: str) -> Dict[str, Any]:
    """Load pipeline configuration from YAML file."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def step_download(config: Dict[str, Any]) -> List[str]:
    """Execute Step 1: Dataset Download."""
    dl_cfg = config["download"]
    download_dir = dl_cfg.get("download_dir") or "datasets"
    downloaded = download_datasets(
        tasks=dl_cfg["tasks"],
        dataset_types=dl_cfg["dataset_types"],
        hdf5_types=dl_cfg["hdf5_types"],
        download_dir=download_dir,
    )
    logger.info("Downloaded %d files.", len(downloaded))
    return downloaded


def step_extract(config: Dict[str, Any], dataset_override: Optional[str] = None) -> Optional[str]:
    """Execute Step 2: Observation Extraction."""
    ext_cfg = config["extraction"]
    dataset = dataset_override or ext_cfg.get("dataset")
    if dataset is None:
        logger.error("No dataset path provided for extraction. "
                     "Set extraction.dataset in config or pass --dataset.")
        return None

    # Import here since robomimic/robosuite are optional dependencies
    try:
        from src.extraction import dataset_states_to_obs
    except ImportError as e:
        logger.error(
            "Observation extraction requires robomimic and robosuite: %s", e
        )
        return None

    output_path = dataset_states_to_obs(
        dataset=dataset,
        output_name=ext_cfg.get("output_name"),
        n=ext_cfg.get("n"),
        shaped=ext_cfg.get("shaped", False),
        camera_names=ext_cfg.get("camera_names") or None,
        camera_height=ext_cfg.get("camera_height", 84),
        camera_width=ext_cfg.get("camera_width", 84),
        depth=ext_cfg.get("depth", False),
        done_mode=ext_cfg.get("done_mode", 0),
        copy_rewards=ext_cfg.get("copy_rewards", False),
        copy_dones=ext_cfg.get("copy_dones", False),
        exclude_next_obs=ext_cfg.get("exclude_next_obs", False),
        compress=ext_cfg.get("compress", False),
    )
    return output_path


def step_split(config: Dict[str, Any], dataset_override: Optional[str] = None) -> None:
    """Execute Step 3: Train/Validation Split."""
    split_cfg = config["splitting"]
    dataset = dataset_override or split_cfg.get("dataset")
    if dataset is None:
        logger.error("No dataset path provided for splitting. "
                     "Set splitting.dataset in config or pass --dataset.")
        return

    split_train_val_from_hdf5(
        hdf5_path=dataset,
        val_ratio=split_cfg.get("val_ratio", 0.1),
        filter_key=split_cfg.get("filter_key"),
    )


def step_filter(config: Dict[str, Any], dataset_override: Optional[str] = None) -> None:
    """Execute Step 4: Dataset Size Filtering."""
    filt_cfg = config["filtering"]
    dataset = dataset_override or filt_cfg.get("dataset")
    if dataset is None:
        logger.error("No dataset path provided for filtering. "
                     "Set filtering.dataset in config or pass --dataset.")
        return

    num_demos_list = filt_cfg.get("num_demos", [])
    if not num_demos_list:
        logger.warning("No num_demos specified for filtering. Skipping.")
        return

    for n in num_demos_list:
        filter_dataset_size(
            hdf5_path=dataset,
            num_demos=n,
            input_filter_key=filt_cfg.get("input_filter_key"),
            output_filter_key=filt_cfg.get("output_filter_key"),
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config/pipeline_config.yaml",
        help="Path to pipeline configuration YAML file.",
    )
    parser.add_argument(
        "--steps",
        type=str,
        nargs="+",
        default=ALL_STEPS,
        choices=ALL_STEPS,
        help="Pipeline steps to execute. Default: all steps.",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        help="Override dataset path for extract/split/filter steps.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed for reproducibility. Default: 0.",
    )
    args = parser.parse_args()

    np.random.seed(args.seed)
    config = load_config(args.config)

    logger.info("Pipeline steps: %s", args.steps)

    dataset_path = args.dataset

    if "download" in args.steps:
        logger.info("=" * 60)
        logger.info("Step 1: Dataset Download")
        logger.info("=" * 60)
        downloaded = step_download(config)
        if downloaded and dataset_path is None:
            dataset_path = downloaded[0]

    if "extract" in args.steps:
        logger.info("=" * 60)
        logger.info("Step 2: Observation Extraction")
        logger.info("=" * 60)
        output_path = step_extract(config, dataset_override=dataset_path)
        if output_path:
            dataset_path = output_path

    if "split" in args.steps:
        logger.info("=" * 60)
        logger.info("Step 3: Train/Validation Split")
        logger.info("=" * 60)
        step_split(config, dataset_override=dataset_path)

    if "filter" in args.steps:
        logger.info("=" * 60)
        logger.info("Step 4: Dataset Size Filtering")
        logger.info("=" * 60)
        step_filter(config, dataset_override=dataset_path)

    logger.info("=" * 60)
    logger.info("Pipeline complete.")


if __name__ == "__main__":
    main()
