# Robomimic Dataset Preparation Pipeline

> End-to-end pipeline for downloading, transforming, and preparing robot demonstration datasets in HDF5 format for robomimic training.

## Overview

### What is this?

This pipeline automates the process of acquiring and preparing robot manipulation demonstration datasets for offline imitation learning. It takes raw datasets from the [robomimic](https://robomimic.github.io/) benchmark suite and processes them into training-ready HDF5 files with observations, train/validation splits, and configurable dataset size subsets.

### Why use this?

Setting up robot learning datasets involves several error-prone manual steps: downloading the right dataset variant, extracting observations from simulation states, splitting data for evaluation, and creating filtered subsets for ablation studies. This pipeline handles all of these steps in a reproducible, configurable way so you can focus on training rather than data wrangling.

### When to use this?

Use this pipeline when you need to:

- Set up a new robomimic experiment and need training-ready data
- Download official benchmark datasets (lift, can, square, transport, tool_hang)
- Convert raw simulation state recordings into observation datasets with image or low-dimensional modalities
- Create reproducible train/validation splits
- Run dataset size ablation studies

**Example use cases:**
- Preparing the "lift" task with proficient-human demonstrations for BC training
- Generating image observation datasets from raw simulation states for vision-based policies
- Creating 20/50/100/200-demo subsets to study how dataset size affects policy performance

---

## Quick Start

### Prerequisites

- Python 3.10+
- For observation extraction (Step 2): [robomimic](https://github.com/ARISE-Initiative/robomimic) and [robosuite](https://github.com/ARISE-Initiative/robosuite) installed

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-arise-initiative-robomimic-dataset-preparation-pipeline.git
cd workflow-arise-initiative-robomimic-dataset-preparation-pipeline
pip install -r requirements.txt
```

### Basic Usage

```bash
# Run the full pipeline (download + split + filter)
python scripts/run_pipeline.py --config config/pipeline_config.yaml --steps download split filter

# Or run individual steps
python scripts/download_datasets.py --tasks lift --dataset_types ph --hdf5_types low_dim
python scripts/split_train_val.py --dataset datasets/lift/ph/low_dim_v15.hdf5
python scripts/filter_dataset_size.py --dataset datasets/lift/ph/low_dim_v15.hdf5 --num_demos 50 100
```

---

## Project Structure

```
workflow-arise-initiative-robomimic-dataset-preparation-pipeline/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── pipeline_config.yaml        # Full pipeline configuration
├── src/
│   ├── __init__.py
│   ├── registry/                    # Dataset URL registry
│   │   ├── __init__.py
│   │   └── dataset_registry.py      # Task/dataset/HDF5 type mappings
│   ├── download/                    # Step 1: Dataset acquisition
│   │   ├── __init__.py
│   │   └── downloader.py           # HF Hub and URL download backends
│   ├── extraction/                  # Step 2: Observation extraction
│   │   ├── __init__.py
│   │   └── obs_extractor.py        # Sim state replay → observations
│   ├── splitting/                   # Step 3: Train/val split
│   │   ├── __init__.py
│   │   └── train_val_split.py      # Filter key creation for splits
│   ├── filtering/                   # Step 4: Size filtering
│   │   ├── __init__.py
│   │   └── size_filter.py          # Demo count subset creation
│   └── utils/
│       ├── __init__.py
│       └── hdf5_utils.py           # Shared HDF5 filter key operations
├── scripts/
│   ├── run_pipeline.py             # Full pipeline orchestrator
│   ├── download_datasets.py        # Step 1 entry point
│   ├── extract_observations.py     # Step 2 entry point
│   ├── split_train_val.py          # Step 3 entry point
│   └── filter_dataset_size.py      # Step 4 entry point
└── tests/
    └── test_hdf5_utils.py          # Unit tests for HDF5 utilities
```

**Why this structure?** The pipeline follows a classic ETL (Extract-Transform-Load) pattern. Each processing step is isolated in its own module under `src/`, making it easy to run steps independently or compose them in the orchestrator. The `registry/` module separates dataset metadata from download logic, and `utils/` contains shared HDF5 operations used by multiple steps.

---

## Configuration

The pipeline is configured via `config/pipeline_config.yaml`. Each section maps to one pipeline step.

### Key Parameters

| Parameter | Step | Description | Default |
|-----------|------|-------------|---------|
| `download.tasks` | 1 | Tasks to download (lift, can, square, transport, tool_hang) | `[lift]` |
| `download.dataset_types` | 1 | Dataset source type (ph, mh, mg, paired) | `[ph]` |
| `download.hdf5_types` | 1 | HDF5 format (raw, low_dim, image) | `[low_dim]` |
| `extraction.done_mode` | 2 | Done signal: 0=success, 1=traj_end, 2=both | `2` |
| `extraction.camera_names` | 2 | Cameras for image obs (empty = low-dim) | `[]` |
| `extraction.compress` | 2 | Gzip compress image observations | `false` |
| `splitting.val_ratio` | 3 | Fraction of demos for validation | `0.1` |
| `filtering.num_demos` | 4 | Demo counts for size ablation | `[50, 100]` |

---

## Detailed Usage

### Step 1: Dataset Download

Download benchmark datasets from Hugging Face (simulation) or Stanford (real-world).

```bash
# Download lift task, proficient-human, low-dim
python scripts/download_datasets.py --tasks lift --dataset_types ph --hdf5_types low_dim

# Preview what would be downloaded (dry run)
python scripts/download_datasets.py --tasks all --dry_run

# Download multiple tasks and formats
python scripts/download_datasets.py --tasks can square --dataset_types ph mh --hdf5_types low_dim raw

# Download real-world datasets
python scripts/download_datasets.py --tasks real --dataset_types ph --hdf5_types raw
```

**Available tasks:** `lift`, `can`, `square`, `transport`, `tool_hang`, `lift_real`, `can_real`, `tool_hang_real`

**Shorthands:** `--tasks all` (all tasks), `--tasks sim` (simulation only), `--tasks real` (real-world only)

### Step 2: Observation Extraction

Convert raw simulation states into observation-rich datasets. Requires `robomimic` and `robosuite`.

```bash
# Low-dimensional observations
python scripts/extract_observations.py --dataset datasets/lift/ph/demo_v15.hdf5 --done_mode 2

# 84x84 image observations
python scripts/extract_observations.py --dataset datasets/lift/ph/demo_v15.hdf5 \
    --camera_names agentview robot0_eye_in_hand \
    --camera_height 84 --camera_width 84 --done_mode 2

# Compressed images without next_obs (saves disk space)
python scripts/extract_observations.py --dataset datasets/lift/ph/demo_v15.hdf5 \
    --camera_names agentview --camera_height 84 --camera_width 84 \
    --done_mode 2 --compress --exclude_next_obs
```

### Step 3: Train/Validation Split

Create train/valid filter keys in the HDF5 file (in-place, no data copied).

```bash
# Default 90/10 split
python scripts/split_train_val.py --dataset datasets/lift/ph/low_dim_v15.hdf5

# Custom 80/20 split
python scripts/split_train_val.py --dataset datasets/lift/ph/low_dim_v15.hdf5 --ratio 0.2

# Split a filtered subset
python scripts/split_train_val.py --dataset datasets/lift/ph/low_dim_v15.hdf5 --filter_key 50_demos
```

### Step 4: Dataset Size Filtering

Create demo-count subsets for ablation studies.

```bash
# Single subset
python scripts/filter_dataset_size.py --dataset datasets/lift/ph/low_dim_v15.hdf5 --num_demos 50

# Multiple subsets in one call
python scripts/filter_dataset_size.py --dataset datasets/lift/ph/low_dim_v15.hdf5 --num_demos 20 50 100 200

# Filter from an existing subset
python scripts/filter_dataset_size.py --dataset datasets/lift/ph/low_dim_v15.hdf5 \
    --num_demos 50 --input_filter_key train
```

### Full Pipeline

Run all steps via the orchestrator:

```bash
# All steps with config file
python scripts/run_pipeline.py --config config/pipeline_config.yaml

# Skip extraction (if using pre-processed datasets)
python scripts/run_pipeline.py --config config/pipeline_config.yaml --steps download split filter

# Run only split and filter on an existing dataset
python scripts/run_pipeline.py --config config/pipeline_config.yaml \
    --steps split filter --dataset /path/to/low_dim.hdf5
```

---

## Development

### Running Tests

```bash
pip install pytest
pytest tests/ -v
```

### Code Style

The codebase uses type hints on all public functions and follows standard Python logging conventions.

---

## References

- [Robomimic Repository](https://github.com/ARISE-Initiative/robomimic) - Original implementation
- [Robomimic Documentation](https://robomimic.github.io/) - Framework documentation
- [Robomimic Dataset Docs](https://robomimic.github.io/docs/datasets/overview.html) - Dataset format details
- [robomimic: A Framework for Robot Learning from Demonstration](https://arxiv.org/abs/2108.03298) - Paper

---

## License

This project follows the structure and APIs of [robomimic](https://github.com/ARISE-Initiative/robomimic), which is released under the MIT License.
