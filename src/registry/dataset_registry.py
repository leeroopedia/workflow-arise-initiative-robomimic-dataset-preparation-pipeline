"""
Dataset registry for robomimic benchmark datasets.

Maintains a global registry mapping task/dataset_type/hdf5_type to download
URLs and evaluation horizons. Simulation datasets are hosted on Hugging Face,
while real-world datasets are hosted on Stanford servers.

Registry Structure:
    {
        task: {
            dataset_type: {
                hdf5_type: {
                    "url": <path-in-HF-repo or full URL>,
                    "horizon": <int>
                }
            }
        }
    }
"""
import logging
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

# Global dataset registry
DATASET_REGISTRY: Dict[str, Dict[str, Dict[str, Dict[str, Any]]]] = {}

# Hugging Face repository ID for simulation datasets
HF_REPO_ID = "robomimic/robomimic_datasets"

# Task groupings
SIM_TASKS = ["lift", "can", "square", "transport", "tool_hang"]
REAL_TASKS = ["lift_real", "can_real", "tool_hang_real"]
ALL_TASKS = SIM_TASKS + REAL_TASKS

ALL_DATASET_TYPES = ["ph", "mh", "mg", "paired"]
ALL_HDF5_TYPES = [
    "raw", "low_dim", "image",
    "low_dim_sparse", "low_dim_dense",
    "image_sparse", "image_dense",
]


def register_dataset_link(
    task: str,
    dataset_type: str,
    hdf5_type: str,
    link: Optional[str],
    horizon: int,
) -> None:
    """
    Register a dataset download link in the global registry.

    Args:
        task: Task name (e.g., "lift", "can", "square").
        dataset_type: Dataset source type (e.g., "ph", "mh", "mg", "paired").
        hdf5_type: HDF5 format (e.g., "raw", "low_dim", "image").
        link: Download path (HF repo path for sim, full URL for real). None if unavailable.
        horizon: Evaluation rollout horizon for training with this dataset.
    """
    if task not in DATASET_REGISTRY:
        DATASET_REGISTRY[task] = {}
    if dataset_type not in DATASET_REGISTRY[task]:
        DATASET_REGISTRY[task][dataset_type] = {}
    DATASET_REGISTRY[task][dataset_type][hdf5_type] = dict(url=link, horizon=horizon)


def get_registry_entry(
    task: str,
    dataset_type: str,
    hdf5_type: str,
) -> Optional[Dict[str, Any]]:
    """
    Look up a specific dataset entry from the registry.

    Args:
        task: Task name.
        dataset_type: Dataset source type.
        hdf5_type: HDF5 format type.

    Returns:
        Dictionary with "url" and "horizon" keys, or None if not found.
    """
    try:
        return DATASET_REGISTRY[task][dataset_type][hdf5_type]
    except KeyError:
        return None


def list_available_tasks() -> List[str]:
    """Return list of tasks that have registered datasets."""
    return sorted(DATASET_REGISTRY.keys())


def list_available_dataset_types(task: str) -> List[str]:
    """Return dataset types available for a given task."""
    if task not in DATASET_REGISTRY:
        return []
    return sorted(DATASET_REGISTRY[task].keys())


def list_available_hdf5_types(task: str, dataset_type: str) -> List[str]:
    """Return HDF5 types available for a given task and dataset type."""
    try:
        return sorted(DATASET_REGISTRY[task][dataset_type].keys())
    except KeyError:
        return []


def _register_all_links() -> None:
    """Populate the registry with all official robomimic dataset links."""

    # Proficient-human (ph) simulation datasets
    ph_tasks = ["lift", "can", "square", "transport", "tool_hang"]
    ph_horizons = [400, 400, 400, 700, 700]
    for task, horizon in zip(ph_tasks, ph_horizons):
        register_dataset_link(
            task=task, dataset_type="ph", hdf5_type="raw", horizon=horizon,
            link="v1.5/{}/ph/demo_v15.hdf5".format(task),
        )
        register_dataset_link(
            task=task, dataset_type="ph", hdf5_type="low_dim", horizon=horizon,
            link="v1.5/{}/ph/low_dim_v15.hdf5".format(task),
        )
        register_dataset_link(
            task=task, dataset_type="ph", hdf5_type="image", horizon=horizon,
            link=None,
        )

    # Proficient-human real-world datasets (hosted at Stanford)
    ph_real_tasks = ["lift_real", "can_real", "tool_hang_real"]
    ph_real_horizons = [1000, 1000, 1000]
    for task, horizon in zip(ph_real_tasks, ph_real_horizons):
        register_dataset_link(
            task=task, dataset_type="ph", hdf5_type="raw", horizon=horizon,
            link="http://downloads.cs.stanford.edu/downloads/rt_benchmark/{}/ph/demo.hdf5".format(task),
        )

    # Multi-human (mh) simulation datasets
    mh_tasks = ["lift", "can", "square", "transport"]
    mh_horizons = [500, 500, 500, 1100]
    for task, horizon in zip(mh_tasks, mh_horizons):
        register_dataset_link(
            task=task, dataset_type="mh", hdf5_type="raw", horizon=horizon,
            link="v1.5/{}/mh/demo_v15.hdf5".format(task),
        )
        register_dataset_link(
            task=task, dataset_type="mh", hdf5_type="low_dim", horizon=horizon,
            link="v1.5/{}/mh/low_dim_v15.hdf5".format(task),
        )
        register_dataset_link(
            task=task, dataset_type="mh", hdf5_type="image", horizon=horizon,
            link=None,
        )

    # Machine-generated (mg) datasets
    for task, horizon in zip(["lift", "can"], [400, 400]):
        register_dataset_link(
            task=task, dataset_type="mg", hdf5_type="raw", horizon=horizon,
            link="v1.5/{}/mg/demo_v15.hdf5".format(task),
        )
        register_dataset_link(
            task=task, dataset_type="mg", hdf5_type="low_dim_sparse", horizon=horizon,
            link="v1.5/{}/mg/low_dim_sparse_v15.hdf5".format(task),
        )
        register_dataset_link(
            task=task, dataset_type="mg", hdf5_type="image_sparse", horizon=horizon,
            link=None,
        )
        register_dataset_link(
            task=task, dataset_type="mg", hdf5_type="low_dim_dense", horizon=horizon,
            link="v1.5/{}/mg/low_dim_dense_v15.hdf5".format(task),
        )
        register_dataset_link(
            task=task, dataset_type="mg", hdf5_type="image_dense", horizon=horizon,
            link=None,
        )

    # Can-paired dataset
    register_dataset_link(
        task="can", dataset_type="paired", hdf5_type="raw", horizon=400,
        link="v1.5/can/paired/demo_v15.hdf5",
    )
    register_dataset_link(
        task="can", dataset_type="paired", hdf5_type="low_dim", horizon=400,
        link="v1.5/can/paired/low_dim_v15.hdf5",
    )
    register_dataset_link(
        task="can", dataset_type="paired", hdf5_type="image", horizon=400,
        link=None,
    )


# Auto-register all links on import
_register_all_links()
