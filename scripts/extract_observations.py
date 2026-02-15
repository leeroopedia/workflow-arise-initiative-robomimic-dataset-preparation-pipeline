#!/usr/bin/env python3
"""
Extract observations from raw simulation states in an HDF5 dataset.

Replays recorded simulation states through the robosuite environment to
produce observation-rich datasets suitable for training. Supports both
low-dimensional and image-based observations.

Usage:
    # Extract low-dimensional observations
    python scripts/extract_observations.py --dataset /path/to/demo.hdf5 --done_mode 2

    # Extract 84x84 image observations
    python scripts/extract_observations.py --dataset /path/to/demo.hdf5 \\
        --camera_names agentview robot0_eye_in_hand \\
        --camera_height 84 --camera_width 84 --done_mode 2

    # Extract with compression and without next_obs (saves disk space)
    python scripts/extract_observations.py --dataset /path/to/demo.hdf5 \\
        --camera_names agentview --camera_height 84 --camera_width 84 \\
        --done_mode 2 --compress --exclude_next_obs

Note:
    This script requires robomimic and robosuite to be installed.
"""
import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.extraction import dataset_states_to_obs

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
        help="Path to input HDF5 dataset with simulation states.",
    )
    parser.add_argument(
        "--output_name",
        type=str,
        default=None,
        help="Output filename (placed in same directory as input).",
    )
    parser.add_argument(
        "--n",
        type=int,
        default=None,
        help="Process only the first N trajectories.",
    )
    parser.add_argument(
        "--shaped",
        action="store_true",
        help="Use shaped (dense) rewards.",
    )
    parser.add_argument(
        "--camera_names",
        type=str,
        nargs="+",
        default=[],
        help="Camera names for image observations. Omit for low-dim only.",
    )
    parser.add_argument(
        "--camera_height",
        type=int,
        default=84,
        help="Image observation height (default: 84).",
    )
    parser.add_argument(
        "--camera_width",
        type=int,
        default=84,
        help="Image observation width (default: 84).",
    )
    parser.add_argument(
        "--depth",
        action="store_true",
        help="Include depth observations per camera.",
    )
    parser.add_argument(
        "--done_mode",
        type=int,
        default=0,
        help="Done signal: 0=success_state, 1=traj_end, 2=both (default: 0).",
    )
    parser.add_argument(
        "--copy_rewards",
        action="store_true",
        help="Copy rewards from source file instead of re-inferring.",
    )
    parser.add_argument(
        "--copy_dones",
        action="store_true",
        help="Copy dones from source file instead of re-inferring.",
    )
    parser.add_argument(
        "--exclude_next_obs",
        action="store_true",
        help="Exclude next_obs from output (saves space for imitation learning).",
    )
    parser.add_argument(
        "--compress",
        action="store_true",
        help="Compress observations with gzip in HDF5.",
    )
    args = parser.parse_args()

    logger.info("Starting observation extraction...")
    output_path = dataset_states_to_obs(
        dataset=args.dataset,
        output_name=args.output_name,
        n=args.n,
        shaped=args.shaped,
        camera_names=args.camera_names if args.camera_names else None,
        camera_height=args.camera_height,
        camera_width=args.camera_width,
        depth=args.depth,
        done_mode=args.done_mode,
        copy_rewards=args.copy_rewards,
        copy_dones=args.copy_dones,
        exclude_next_obs=args.exclude_next_obs,
        compress=args.compress,
    )
    logger.info("Observation extraction complete: %s", output_path)


if __name__ == "__main__":
    main()
