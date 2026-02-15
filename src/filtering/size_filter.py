"""
Dataset size filtering for controlled ablation studies.

Creates filter keys that restrict training to a specified number of
demonstrations. This enables studying the effect of dataset size on
training performance by creating multiple filter keys with different
demo counts.
"""
import logging
from typing import Optional

import h5py
import numpy as np

from src.utils.hdf5_utils import create_hdf5_filter_key

logger = logging.getLogger(__name__)


def filter_dataset_size(
    hdf5_path: str,
    num_demos: int,
    input_filter_key: Optional[str] = None,
    output_filter_key: Optional[str] = None,
) -> None:
    """
    Create a filter key selecting a subset of demonstrations by count.

    Randomly selects ``num_demos`` demonstrations and writes a filter key.
    The default filter key name is ``{num_demos}_demos``.

    Args:
        hdf5_path: Path to the HDF5 dataset.
        num_demos: Number of demonstrations to select.
        input_filter_key: If provided, select from this subset instead of all demos.
        output_filter_key: Custom name for the output filter key.

    Raises:
        ValueError: If num_demos exceeds available demos.
    """
    f = h5py.File(hdf5_path, "r")
    if input_filter_key is not None:
        logger.info("Using input filter key: %s", input_filter_key)
        demos = sorted([
            elem.decode("utf-8")
            for elem in np.array(f["mask/{}".format(input_filter_key)])
        ])
    else:
        demos = sorted(list(f["data"].keys()))
    f.close()

    total_num_demos = len(demos)
    if num_demos > total_num_demos:
        raise ValueError(
            f"Requested {num_demos} demos but only {total_num_demos} available"
        )

    # Random selection
    mask = np.zeros(total_num_demos)
    mask[:num_demos] = 1.0
    np.random.shuffle(mask)
    mask = mask.astype(int)
    subset_inds = mask.nonzero()[0]
    subset_keys = [demos[i] for i in subset_inds]

    # Determine filter key name
    if output_filter_key is not None:
        name = output_filter_key
    else:
        name = "{}_demos".format(num_demos)

    if input_filter_key is not None:
        name = "{}_{}".format(input_filter_key, name)

    subset_lengths = create_hdf5_filter_key(
        hdf5_path=hdf5_path, demo_keys=subset_keys, key_name=name,
    )

    logger.info(
        "Filter '%s': %d demos, %d total samples (avg %.1f)",
        name, len(subset_keys), int(np.sum(subset_lengths)),
        np.mean(subset_lengths) if subset_lengths else 0,
    )
