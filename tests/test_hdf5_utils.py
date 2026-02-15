"""
Tests for HDF5 utility functions.

Creates a temporary HDF5 file to test filter key operations
without requiring real robomimic datasets.
"""
import os
import tempfile

import h5py
import numpy as np
import pytest

import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.utils.hdf5_utils import (
    create_hdf5_filter_key,
    get_demos_for_filter_key,
    list_demos,
    get_dataset_info,
)


@pytest.fixture
def sample_hdf5():
    """Create a temporary HDF5 file with sample demonstration data."""
    with tempfile.NamedTemporaryFile(suffix=".hdf5", delete=False) as tmp:
        path = tmp.name

    f = h5py.File(path, "w")
    data_grp = f.create_group("data")
    data_grp.attrs["total"] = 0

    total = 0
    for i in range(10):
        ep_name = "demo_{}".format(i)
        ep_grp = data_grp.create_group(ep_name)
        num_samples = np.random.randint(10, 50)
        ep_grp.create_dataset("actions", data=np.random.randn(num_samples, 7))
        ep_grp.create_dataset("obs/state", data=np.random.randn(num_samples, 10))
        ep_grp.attrs["num_samples"] = num_samples
        total += num_samples

    data_grp.attrs["total"] = total
    f.close()

    yield path

    os.unlink(path)


def test_list_demos(sample_hdf5):
    """Test that demos are listed and sorted correctly."""
    demos = list_demos(sample_hdf5)
    assert len(demos) == 10
    assert demos[0] == "demo_0"
    assert demos[-1] == "demo_9"


def test_create_and_get_filter_key(sample_hdf5):
    """Test creating and retrieving filter keys."""
    demo_keys = ["demo_0", "demo_2", "demo_4"]
    lengths = create_hdf5_filter_key(
        hdf5_path=sample_hdf5,
        demo_keys=demo_keys,
        key_name="test_filter",
    )

    assert len(lengths) == 3

    retrieved = get_demos_for_filter_key(sample_hdf5, "test_filter")
    assert sorted(retrieved) == sorted(demo_keys)


def test_create_filter_key_overwrites(sample_hdf5):
    """Test that creating a filter key with the same name overwrites."""
    create_hdf5_filter_key(sample_hdf5, ["demo_0"], "overwrite_test")
    create_hdf5_filter_key(sample_hdf5, ["demo_1", "demo_2"], "overwrite_test")

    retrieved = get_demos_for_filter_key(sample_hdf5, "overwrite_test")
    assert sorted(retrieved) == ["demo_1", "demo_2"]


def test_get_dataset_info(sample_hdf5):
    """Test dataset info retrieval."""
    info = get_dataset_info(sample_hdf5)
    assert info["num_demos"] == 10
    assert info["total_samples"] > 0
    assert len(info["demo_lengths"]) == 10
    assert "state" in info["obs_keys"]
    assert info["filter_keys"] == []


def test_get_dataset_info_with_filter_keys(sample_hdf5):
    """Test that filter keys appear in dataset info."""
    create_hdf5_filter_key(sample_hdf5, ["demo_0", "demo_1"], "train")
    create_hdf5_filter_key(sample_hdf5, ["demo_2"], "valid")

    info = get_dataset_info(sample_hdf5)
    assert "train" in info["filter_keys"]
    assert "valid" in info["filter_keys"]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
