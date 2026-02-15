#!/usr/bin/env python3
"""
Download robomimic benchmark datasets from Hugging Face or Stanford servers.

Supports filtering by task, dataset type, and HDF5 format. Simulation
datasets (lift, can, square, transport, tool_hang) are hosted on Hugging Face.
Real-world datasets (lift_real, can_real, tool_hang_real) are at Stanford.

Usage:
    # Download default (lift, proficient-human, low-dim)
    python scripts/download_datasets.py

    # Download all sim tasks, proficient-human, low-dim
    python scripts/download_datasets.py --tasks sim --dataset_types ph --hdf5_types low_dim

    # Dry run to preview downloads
    python scripts/download_datasets.py --tasks all --dry_run

    # Download specific tasks with image observations
    python scripts/download_datasets.py --tasks can square --dataset_types ph --hdf5_types low_dim image

    # Download to a custom directory
    python scripts/download_datasets.py --download_dir /data/robomimic
"""
import argparse
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.download import download_datasets

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--download_dir",
        type=str,
        default="datasets",
        help="Base download directory (default: datasets/)",
    )
    parser.add_argument(
        "--tasks",
        type=str,
        nargs="+",
        default=["lift"],
        help="Tasks to download. Use 'all', 'sim', 'real', or list specific tasks.",
    )
    parser.add_argument(
        "--dataset_types",
        type=str,
        nargs="+",
        default=["ph"],
        help="Dataset types: ph, mh, mg, paired, or 'all'.",
    )
    parser.add_argument(
        "--hdf5_types",
        type=str,
        nargs="+",
        default=["low_dim"],
        help="HDF5 types: raw, low_dim, image, low_dim_sparse, low_dim_dense, image_sparse, image_dense, or 'all'.",
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Preview which datasets would be downloaded without downloading.",
    )
    args = parser.parse_args()

    logger.info("Starting dataset download...")
    downloaded = download_datasets(
        tasks=args.tasks,
        dataset_types=args.dataset_types,
        hdf5_types=args.hdf5_types,
        download_dir=args.download_dir,
        dry_run=args.dry_run,
    )

    if args.dry_run:
        logger.info("Dry run complete.")
    else:
        logger.info("Downloaded %d files.", len(downloaded))
        for f in downloaded:
            logger.info("  %s", f)


if __name__ == "__main__":
    main()
