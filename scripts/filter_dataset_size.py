#!/usr/bin/env python3
"""
Filter an HDF5 dataset to create subsets of specified demonstration counts.

Creates filter keys like '50_demos', '100_demos' for dataset size ablation
studies. Multiple sizes can be processed in one invocation.

Usage:
    # Create a 50-demo subset
    python scripts/filter_dataset_size.py --dataset /path/to/demo.hdf5 --num_demos 50

    # Create multiple subsets at once
    python scripts/filter_dataset_size.py --dataset /path/to/demo.hdf5 --num_demos 20 50 100 200

    # Filter from an existing filter key
    python scripts/filter_dataset_size.py --dataset /path/to/demo.hdf5 \\
        --num_demos 50 --input_filter_key train
"""
import argparse
import logging
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.filtering import filter_dataset_size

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
        "--dataset",
        type=str,
        required=True,
        help="Path to HDF5 dataset.",
    )
    parser.add_argument(
        "--num_demos",
        type=int,
        nargs="+",
        required=True,
        help="Number of demos to select. Accepts multiple values.",
    )
    parser.add_argument(
        "--input_filter_key",
        type=str,
        default=None,
        help="Select from this filter key instead of all demos.",
    )
    parser.add_argument(
        "--output_filter_key",
        type=str,
        default=None,
        help="Custom output filter key name (only valid with single --num_demos).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed for reproducibility. Default: 0.",
    )
    args = parser.parse_args()

    np.random.seed(args.seed)

    for n in args.num_demos:
        logger.info("Filtering dataset to %d demos...", n)
        filter_dataset_size(
            hdf5_path=args.dataset,
            num_demos=n,
            input_filter_key=args.input_filter_key,
            output_filter_key=args.output_filter_key,
        )

    logger.info("Filtering complete.")


if __name__ == "__main__":
    main()
