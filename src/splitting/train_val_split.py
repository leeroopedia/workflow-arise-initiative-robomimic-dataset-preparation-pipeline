"""
Train/validation split for HDF5 demonstration datasets.

Creates filter keys in the HDF5 ``mask/`` group to partition demonstrations
into training and validation sets. This is done in-place -- no data is
copied, only named subsets (filter keys) are written.
"""
import logging
from typing import Optional

import h5py
import numpy as np

from src.utils.hdf5_utils import create_hdf5_filter_key

logger = logging.getLogger(__name__)


def split_train_val_from_hdf5(
    hdf5_path: str,
    val_ratio: float = 0.1,
    filter_key: Optional[str] = None,
) -> None:
    """
    Split demonstrations into training and validation sets.

    Creates ``train`` and ``valid`` filter keys (or ``{filter_key}_train``
    and ``{filter_key}_valid`` if a filter key is provided) in the HDF5 file.

    Args:
        hdf5_path: Path to the HDF5 dataset.
        val_ratio: Fraction of demonstrations to use for validation (0, 1).
        filter_key: If provided, split only the demos in this filter key
            instead of the full dataset.

    Raises:
        ValueError: If val_ratio is not in (0, 1).
    """
    if not (0 < val_ratio < 1):
        raise ValueError(f"val_ratio must be in (0, 1), got {val_ratio}")

    f = h5py.File(hdf5_path, "r")
    if filter_key is not None:
        logger.info("Using filter key: %s", filter_key)
        demos = sorted([
            elem.decode("utf-8")
            for elem in np.array(f["mask/{}".format(filter_key)])
        ])
    else:
        demos = sorted(list(f["data"].keys()))
    num_demos = len(demos)
    f.close()

    # Random split
    num_val = int(val_ratio * num_demos)
    mask = np.zeros(num_demos)
    mask[:num_val] = 1.0
    np.random.shuffle(mask)
    mask = mask.astype(int)

    train_inds = (1 - mask).nonzero()[0]
    valid_inds = mask.nonzero()[0]
    train_keys = [demos[i] for i in train_inds]
    valid_keys = [demos[i] for i in valid_inds]

    logger.info(
        "%d validation demos out of %d total demos (ratio=%.2f)",
        num_val, num_demos, val_ratio,
    )

    # Create filter keys
    name_train = "train"
    name_valid = "valid"
    if filter_key is not None:
        name_train = "{}_{}".format(filter_key, name_train)
        name_valid = "{}_{}".format(filter_key, name_valid)

    train_lengths = create_hdf5_filter_key(
        hdf5_path=hdf5_path, demo_keys=train_keys, key_name=name_train,
    )
    valid_lengths = create_hdf5_filter_key(
        hdf5_path=hdf5_path, demo_keys=valid_keys, key_name=name_valid,
    )

    logger.info("Train: %d demos, %d total samples (avg %.1f)",
                len(train_keys), int(np.sum(train_lengths)), np.mean(train_lengths) if train_lengths else 0)
    logger.info("Valid: %d demos, %d total samples (avg %.1f)",
                len(valid_keys), int(np.sum(valid_lengths)), np.mean(valid_lengths) if valid_lengths else 0)
