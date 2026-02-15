"""
Dataset download functionality for robomimic datasets.

Supports two download backends:
- Hugging Face Hub for simulation datasets
- Direct URL download for real-world datasets (hosted at Stanford)
"""
import logging
import os
import shutil
import tempfile
import time
import urllib.request
from typing import List, Optional

from tqdm import tqdm

from src.registry import DATASET_REGISTRY, HF_REPO_ID
from src.registry.dataset_registry import ALL_TASKS, ALL_DATASET_TYPES, ALL_HDF5_TYPES

logger = logging.getLogger(__name__)


class DownloadProgressBar(tqdm):
    """Progress bar for URL downloads."""

    def update_to(self, b: int = 1, bsize: int = 1, tsize: Optional[int] = None) -> None:
        if tsize is not None:
            self.total = tsize
        self.update(b * bsize - self.n)


def url_is_alive(url: str) -> bool:
    """
    Check that a URL is reachable via HEAD request.

    Args:
        url: URL to check.

    Returns:
        True if the URL responds, False otherwise.
    """
    request = urllib.request.Request(url)
    request.get_method = lambda: "HEAD"
    try:
        urllib.request.urlopen(request)
        return True
    except urllib.request.HTTPError:
        return False


def download_url(url: str, download_dir: str, check_overwrite: bool = True) -> str:
    """
    Download a file from a URL with progress bar.

    Args:
        url: URL to download from.
        download_dir: Directory to save the file in.
        check_overwrite: If True, skip download if file already exists.

    Returns:
        Path to the downloaded file.

    Raises:
        RuntimeError: If the URL is unreachable.
    """
    if not url_is_alive(url):
        raise RuntimeError(f"URL is unreachable: {url}")
    time.sleep(0.5)

    fname = url.split("/")[-1]
    file_path = os.path.join(download_dir, fname)

    if check_overwrite and os.path.exists(file_path):
        logger.info("File already exists, skipping: %s", file_path)
        return file_path

    os.makedirs(download_dir, exist_ok=True)
    logger.info("Downloading %s to %s", fname, download_dir)

    with DownloadProgressBar(unit="B", unit_scale=True, miniters=1, desc=fname) as t:
        urllib.request.urlretrieve(url, filename=file_path, reporthook=t.update_to)

    logger.info("Download complete: %s", file_path)
    return file_path


def download_file_from_hf(
    repo_id: str,
    filename: str,
    download_dir: str,
    check_overwrite: bool = True,
) -> str:
    """
    Download a file from Hugging Face Hub.

    Args:
        repo_id: Hugging Face repository ID (e.g., "robomimic/robomimic_datasets").
        filename: Path to file within the repo.
        download_dir: Local directory to save the file.
        check_overwrite: If True, skip download if file already exists.

    Returns:
        Path to the downloaded file.
    """
    from huggingface_hub import hf_hub_download

    file_to_write = os.path.join(download_dir, os.path.basename(filename))

    if check_overwrite and os.path.exists(file_to_write):
        logger.info("File already exists, skipping: %s", file_to_write)
        return file_to_write

    os.makedirs(download_dir, exist_ok=True)
    logger.info("Downloading %s from HF repo %s", filename, repo_id)

    with tempfile.TemporaryDirectory() as td:
        fpath = hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            repo_type="dataset",
            cache_dir=td,
        )
        shutil.move(os.path.realpath(fpath), file_to_write)

    logger.info("Download complete: %s", file_to_write)
    return file_to_write


def _resolve_tasks(tasks: List[str]) -> List[str]:
    """Resolve task shorthand names to actual task lists."""
    if "all" in tasks:
        return ALL_TASKS
    if "sim" in tasks:
        return [t for t in ALL_TASKS if "real" not in t]
    if "real" in tasks:
        return [t for t in ALL_TASKS if "real" in t]
    return tasks


def _resolve_dataset_types(dataset_types: List[str]) -> List[str]:
    """Resolve dataset type shorthand to actual list."""
    if "all" in dataset_types:
        return ALL_DATASET_TYPES
    return dataset_types


def _resolve_hdf5_types(hdf5_types: List[str]) -> List[str]:
    """Resolve HDF5 type shorthand to actual list."""
    if "all" in hdf5_types:
        return ALL_HDF5_TYPES
    return hdf5_types


def download_datasets(
    tasks: List[str],
    dataset_types: List[str],
    hdf5_types: List[str],
    download_dir: str,
    dry_run: bool = False,
) -> List[str]:
    """
    Download datasets from the robomimic registry.

    Iterates through all requested task/dataset_type/hdf5_type combinations
    and downloads matching datasets. Simulation datasets are fetched from
    Hugging Face; real-world datasets are fetched from Stanford servers.

    Args:
        tasks: List of tasks or shorthand ("all", "sim", "real").
        dataset_types: List of dataset types or "all".
        hdf5_types: List of HDF5 types or "all".
        download_dir: Base directory for downloads.
        dry_run: If True, only print what would be downloaded.

    Returns:
        List of paths to downloaded files.
    """
    resolved_tasks = _resolve_tasks(tasks)
    resolved_dataset_types = _resolve_dataset_types(dataset_types)
    resolved_hdf5_types = _resolve_hdf5_types(hdf5_types)

    downloaded_files = []

    for task in DATASET_REGISTRY:
        if task not in resolved_tasks:
            continue
        for dataset_type in DATASET_REGISTRY[task]:
            if dataset_type not in resolved_dataset_types:
                continue
            for hdf5_type in DATASET_REGISTRY[task][dataset_type]:
                if hdf5_type not in resolved_hdf5_types:
                    continue

                entry = DATASET_REGISTRY[task][dataset_type][hdf5_type]
                task_download_dir = os.path.abspath(
                    os.path.join(download_dir, task, dataset_type)
                )

                logger.info(
                    "Dataset: task=%s, type=%s, hdf5=%s, dir=%s",
                    task, dataset_type, hdf5_type, task_download_dir,
                )

                if entry["url"] is None:
                    logger.warning(
                        "No URL for %s/%s/%s. Generate locally with "
                        "observation extraction instead.",
                        task, dataset_type, hdf5_type,
                    )
                    continue

                if dry_run:
                    logger.info("[DRY RUN] Would download: %s", entry["url"])
                    continue

                if "real" in task:
                    fpath = download_url(
                        url=entry["url"],
                        download_dir=task_download_dir,
                    )
                else:
                    fpath = download_file_from_hf(
                        repo_id=HF_REPO_ID,
                        filename=entry["url"],
                        download_dir=task_download_dir,
                    )
                downloaded_files.append(fpath)

    if not downloaded_files and not dry_run:
        logger.warning("No datasets matched the requested filters.")

    return downloaded_files
