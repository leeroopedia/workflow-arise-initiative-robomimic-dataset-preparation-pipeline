#!/usr/bin/env python3
"""
Split an HDF5 dataset into training and validation sets.

Creates 'train' and 'valid' filter keys in the HDF5 mask/ group.
No data is copied -- only named subsets are created.

Usage:
    # Default 90/10 train/val split
    python scripts/split_train_val.py --dataset /path/to/demo.hdf5

    # Custom 80/20 split
    python scripts/split_train_val.py --dataset /path/to/demo.hdf5 --ratio 0.2

    # Split a filtered subset
    python scripts/split_train_val.py --dataset /path/to/demo.hdf5 --filter_key 50_demos
"""
import argparse
import logging
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.splitting import split_train_val_from_hdf5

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
        "--filter_key",
        type=str,
        default=None,
        help="Split only demos in this filter key (instead of all demos).",
    )
    parser.add_argument(
        "--ratio",
        type=float,
        default=0.1,
        help="Validation ratio in (0, 1). Default: 0.1.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed for reproducible splits. Default: 0.",
    )
    args = parser.parse_args()

    np.random.seed(args.seed)

    logger.info("Splitting dataset: %s (val_ratio=%.2f, seed=%d)", args.dataset, args.ratio, args.seed)
    split_train_val_from_hdf5(
        hdf5_path=args.dataset,
        val_ratio=args.ratio,
        filter_key=args.filter_key,
    )
    logger.info("Split complete.")


if __name__ == "__main__":
    main()
