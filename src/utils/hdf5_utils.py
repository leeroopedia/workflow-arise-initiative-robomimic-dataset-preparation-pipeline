"""
HDF5 utility functions for managing demonstration datasets.

Provides helpers for creating filter keys, querying demo metadata,
and inspecting dataset structure. Filter keys are named subsets of
demonstrations stored under the HDF5 ``mask/`` group, enabling
flexible train/validation splits and dataset size ablations without
duplicating data.
"""
import json
import logging
from typing import Any, Dict, List, Optional

import h5py
import numpy as np

logger = logging.getLogger(__name__)


def create_hdf5_filter_key(
    hdf5_path: str,
    demo_keys: List[str],
    key_name: str,
) -> List[int]:
    """
    Create a named filter key in an HDF5 dataset.

    Filter keys are arrays of demo names stored under ``mask/<key_name>``.
    They allow training to load specific subsets of trajectories without
    copying data.

    Args:
        hdf5_path: Path to the HDF5 file.
        demo_keys: Demo names to include (e.g., ["demo_0", "demo_1"]).
        key_name: Name for the filter key.

    Returns:
        List of episode lengths for the selected demos.
    """
    f = h5py.File(hdf5_path, "a")
    demos = sorted(list(f["data"].keys()))

    ep_lengths = []
    for ep in demos:
        ep_data_grp = f["data/{}".format(ep)]
        if ep in demo_keys:
            ep_lengths.append(int(ep_data_grp.attrs["num_samples"]))

    # Store filter key under mask group
    k = "mask/{}".format(key_name)
    if k in f:
        del f[k]
    f[k] = np.array(demo_keys, dtype="S")

    f.close()
    logger.info(
        "Created filter key '%s' with %d demos in %s",
        key_name, len(demo_keys), hdf5_path,
    )
    return ep_lengths


def get_demos_for_filter_key(hdf5_path: str, filter_key: str) -> List[str]:
    """
    Get demo keys that correspond to a filter key.

    Args:
        hdf5_path: Path to the HDF5 file.
        filter_key: Name of the filter key.

    Returns:
        List of demo key strings (e.g., ["demo_0", "demo_1"]).
    """
    f = h5py.File(hdf5_path, "r")
    demo_keys = [
        elem.decode("utf-8")
        for elem in np.array(f["mask/{}".format(filter_key)][:])
    ]
    f.close()
    return demo_keys


def list_demos(hdf5_path: str) -> List[str]:
    """
    List all demonstration keys in a dataset, sorted by index.

    Args:
        hdf5_path: Path to the HDF5 file.

    Returns:
        Sorted list of demo key strings.
    """
    f = h5py.File(hdf5_path, "r")
    demos = list(f["data"].keys())
    inds = np.argsort([int(elem[5:]) for elem in demos])
    demos = [demos[i] for i in inds]
    f.close()
    return demos


def get_dataset_info(hdf5_path: str) -> Dict[str, Any]:
    """
    Get summary information about an HDF5 dataset.

    Args:
        hdf5_path: Path to the HDF5 file.

    Returns:
        Dictionary with dataset metadata including number of demos,
        total samples, environment args, and available filter keys.
    """
    f = h5py.File(hdf5_path, "r")

    demos = sorted(list(f["data"].keys()))
    total_samples = int(f["data"].attrs.get("total", 0))

    env_args = None
    if "env_args" in f["data"].attrs:
        env_args = json.loads(f["data"].attrs["env_args"])

    filter_keys = []
    if "mask" in f:
        filter_keys = sorted(list(f["mask"].keys()))

    # Per-demo info
    demo_lengths = {}
    for ep in demos:
        if "num_samples" in f["data/{}".format(ep)].attrs:
            demo_lengths[ep] = int(f["data/{}".format(ep)].attrs["num_samples"])

    obs_keys = []
    if demos and "obs" in f["data/{}".format(demos[0])]:
        obs_keys = sorted(list(f["data/{}/obs".format(demos[0])].keys()))

    f.close()

    return {
        "num_demos": len(demos),
        "total_samples": total_samples,
        "env_args": env_args,
        "filter_keys": filter_keys,
        "demo_lengths": demo_lengths,
        "obs_keys": obs_keys,
    }
