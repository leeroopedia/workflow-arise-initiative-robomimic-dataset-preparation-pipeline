"""
Observation extraction from raw simulation states.

Replays recorded simulation states through the environment to extract
rich observations (low-dimensional state, RGB images, depth maps),
rewards, and done signals. Produces a new HDF5 file with the full
observation data needed for training.

This module requires the ``robomimic`` and ``robosuite`` packages to be
installed, as it relies on their environment and utility APIs for state
replay and observation rendering.
"""
import json
import logging
import os
from copy import deepcopy
from typing import Any, Dict, List, Optional, Tuple

import h5py
import numpy as np
from tqdm import tqdm

logger = logging.getLogger(__name__)


def extract_trajectory(
    env: Any,
    initial_state: Dict[str, Any],
    states: np.ndarray,
    actions: np.ndarray,
    actions_abs: Optional[np.ndarray],
    done_mode: int,
    camera_names: Optional[List[str]] = None,
    camera_height: int = 84,
    camera_width: int = 84,
) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]]]:
    """
    Extract observations, rewards, and dones along a trajectory by replaying
    simulation states through the environment.

    Args:
        env: Environment instance (must support reset_to, step, get_reward, is_success).
        initial_state: Initial simulation state dict.
        states: Array of simulation states, shape (T, state_dim).
        actions: Array of actions, shape (T, action_dim).
        actions_abs: Optional absolute actions array.
        done_mode: Done signal mode:
            0 = done when s' is a success state,
            1 = done at end of trajectory,
            2 = both.
        camera_names: Camera names for image observations.
        camera_height: Image observation height.
        camera_width: Image observation width.

    Returns:
        Tuple of (trajectory_dict, camera_info_dict).
        trajectory_dict contains obs, next_obs, rewards, dones, actions, states.
        camera_info_dict is None if no cameras are specified.
    """
    import robomimic.utils.env_utils as EnvUtils
    import robomimic.utils.tensor_utils as TensorUtils

    assert states.shape[0] == actions.shape[0]

    obs = env.reset_to(initial_state)

    # Collect camera intrinsics/extrinsics for robosuite envs
    camera_info = None
    is_robosuite_env = EnvUtils.is_robosuite_env(env=env)
    if is_robosuite_env and camera_names:
        camera_info = _get_camera_info(
            env=env,
            camera_names=camera_names,
            camera_height=camera_height,
            camera_width=camera_width,
        )

    traj = dict(
        obs=[],
        next_obs=[],
        rewards=[],
        dones=[],
        actions=np.array(actions),
        states=np.array(states),
        initial_state_dict=initial_state,
    )
    if actions_abs is not None:
        traj["actions_abs"] = np.array(actions_abs)

    traj_len = states.shape[0]
    for t in range(1, traj_len + 1):
        if t == traj_len:
            next_obs, _, _, _ = env.step(actions[t - 1])
        else:
            next_obs = env.reset_to({"states": states[t]})

        r = env.get_reward()

        done = False
        if done_mode in (1, 2):
            done = done or (t == traj_len)
        if done_mode in (0, 2):
            done = done or env.is_success()["task"]
        done = int(done)

        traj["obs"].append(obs)
        traj["next_obs"].append(next_obs)
        traj["rewards"].append(r)
        traj["dones"].append(done)

        obs = deepcopy(next_obs)

    # Convert list-of-dicts to dict-of-lists
    traj["obs"] = TensorUtils.list_of_flat_dict_to_dict_of_list(traj["obs"])
    traj["next_obs"] = TensorUtils.list_of_flat_dict_to_dict_of_list(traj["next_obs"])

    for k in traj:
        if k == "initial_state_dict":
            continue
        if isinstance(traj[k], dict):
            for kp in traj[k]:
                traj[k][kp] = np.array(traj[k][kp])
        else:
            traj[k] = np.array(traj[k])

    return traj, camera_info


def _get_camera_info(
    env: Any,
    camera_names: List[str],
    camera_height: int = 84,
    camera_width: int = 84,
) -> Dict[str, Dict[str, list]]:
    """
    Get camera intrinsics and extrinsics from a robosuite environment.

    Args:
        env: Robosuite environment instance.
        camera_names: List of camera names.
        camera_height: Rendered image height.
        camera_width: Rendered image width.

    Returns:
        Dictionary mapping camera name to intrinsics/extrinsics matrices.
    """
    camera_info = {}
    for cam_name in camera_names:
        K = env.get_camera_intrinsic_matrix(
            camera_name=cam_name,
            camera_height=camera_height,
            camera_width=camera_width,
        )
        R = env.get_camera_extrinsic_matrix(camera_name=cam_name)

        if "eye_in_hand" in cam_name:
            assert cam_name.startswith("robot0") or cam_name.startswith("robot1")
            robot_ind = int(cam_name[5])
            eef_site_name = env.base_env.robots[robot_ind].controller.eef_name
            eef_pos = np.array(
                env.base_env.sim.data.site_xpos[
                    env.base_env.sim.model.site_name2id(eef_site_name)
                ]
            )
            eef_rot = np.array(
                env.base_env.sim.data.site_xmat[
                    env.base_env.sim.model.site_name2id(eef_site_name)
                ].reshape([3, 3])
            )
            eef_pose = np.zeros((4, 4))
            eef_pose[:3, :3] = eef_rot
            eef_pose[:3, 3] = eef_pos
            eef_pose[3, 3] = 1.0
            eef_pose_inv = np.zeros((4, 4))
            eef_pose_inv[:3, :3] = eef_pose[:3, :3].T
            eef_pose_inv[:3, 3] = -eef_pose_inv[:3, :3].dot(eef_pose[:3, 3])
            eef_pose_inv[3, 3] = 1.0
            R = R.dot(eef_pose_inv)

        camera_info[cam_name] = dict(
            intrinsics=K.tolist(),
            extrinsics=R.tolist(),
        )
    return camera_info


def dataset_states_to_obs(
    dataset: str,
    output_name: Optional[str] = None,
    n: Optional[int] = None,
    shaped: bool = False,
    camera_names: Optional[List[str]] = None,
    camera_height: int = 84,
    camera_width: int = 84,
    depth: bool = False,
    done_mode: int = 0,
    copy_rewards: bool = False,
    copy_dones: bool = False,
    exclude_next_obs: bool = False,
    compress: bool = False,
) -> str:
    """
    Convert raw HDF5 dataset with simulation states to observation-rich dataset.

    Replays each demonstration trajectory through the simulator to extract
    observations, rewards, and done signals. Produces a new HDF5 file.

    Args:
        dataset: Path to input HDF5 dataset with simulation states.
        output_name: Output filename (placed in same dir as input). Auto-generated if None.
        n: Process only the first n demos. None = all.
        shaped: Use dense/shaped rewards.
        camera_names: Camera names for image obs. Empty/None = low-dim only.
        camera_height: Image height in pixels.
        camera_width: Image width in pixels.
        depth: Include depth observations.
        done_mode: Done signal mode (0=success, 1=traj_end, 2=both).
        copy_rewards: Copy rewards from source instead of re-inferring.
        copy_dones: Copy dones from source instead of re-inferring.
        exclude_next_obs: Omit next_obs from output (saves space).
        compress: Apply gzip compression to observations.

    Returns:
        Path to the output HDF5 file.

    Note:
        Requires ``robomimic`` and ``robosuite`` to be installed.
    """
    import robomimic.utils.file_utils as FileUtils
    import robomimic.utils.env_utils as EnvUtils

    if camera_names is None:
        camera_names = []

    if depth:
        assert len(camera_names) > 0, "Must specify camera names when using depth"

    # Create environment for data processing
    env_meta = FileUtils.get_env_metadata_from_dataset(dataset_path=dataset)
    env = EnvUtils.create_env_for_data_processing(
        env_meta=env_meta,
        camera_names=camera_names,
        camera_height=camera_height,
        camera_width=camera_width,
        reward_shaping=shaped,
        use_depth_obs=depth,
    )

    logger.info("Environment metadata:\n%s", json.dumps(env.serialize(), indent=4))

    is_robosuite_env = EnvUtils.is_robosuite_env(env_meta)

    # List and sort demonstrations
    f = h5py.File(dataset, "r")
    demos = list(f["data"].keys())
    inds = np.argsort([int(elem[5:]) for elem in demos])
    demos = [demos[i] for i in inds]

    if n is not None:
        demos = demos[:n]

    # Determine output path
    if output_name is None:
        if len(camera_names) == 0:
            output_name = os.path.basename(dataset)[:-5] + "_ld.hdf5"
        else:
            output_name = os.path.basename(dataset)[:-5] + "_im{}.hdf5".format(camera_width)

    output_path = os.path.join(os.path.dirname(dataset), output_name)
    f_out = h5py.File(output_path, "w")
    data_grp = f_out.create_group("data")

    logger.info("Input: %s", dataset)
    logger.info("Output: %s", output_path)

    total_samples = 0
    for ind in tqdm(range(len(demos)), desc="Extracting observations"):
        ep = demos[ind]

        states = f["data/{}/states".format(ep)][()]
        initial_state = dict(states=states[0])
        if is_robosuite_env:
            initial_state["model"] = f["data/{}".format(ep)].attrs["model_file"]
            initial_state["ep_meta"] = f["data/{}".format(ep)].attrs.get("ep_meta", None)

        actions = f["data/{}/actions".format(ep)][()]
        actions_abs = None
        if "data/{}/actions_abs".format(ep) in f:
            actions_abs = f["data/{}/actions_abs".format(ep)][()]

        traj, camera_info = extract_trajectory(
            env=env,
            initial_state=initial_state,
            states=states,
            actions=actions,
            actions_abs=actions_abs,
            done_mode=done_mode,
            camera_names=camera_names,
            camera_height=camera_height,
            camera_width=camera_width,
        )

        if copy_rewards:
            traj["rewards"] = f["data/{}/rewards".format(ep)][()]
        if copy_dones:
            traj["dones"] = f["data/{}/dones".format(ep)][()]

        # Write to output
        ep_data_grp = data_grp.create_group(ep)
        ep_data_grp.create_dataset("actions", data=np.array(traj["actions"]))
        ep_data_grp.create_dataset("states", data=np.array(traj["states"]))
        ep_data_grp.create_dataset("rewards", data=np.array(traj["rewards"]))
        ep_data_grp.create_dataset("dones", data=np.array(traj["dones"]))

        if "actions_abs" in traj:
            ep_data_grp.create_dataset("actions_abs", data=np.array(traj["actions_abs"]))

        for k in traj["obs"]:
            if compress:
                ep_data_grp.create_dataset("obs/{}".format(k), data=np.array(traj["obs"][k]), compression="gzip")
            else:
                ep_data_grp.create_dataset("obs/{}".format(k), data=np.array(traj["obs"][k]))
            if not exclude_next_obs:
                if compress:
                    ep_data_grp.create_dataset("next_obs/{}".format(k), data=np.array(traj["next_obs"][k]), compression="gzip")
                else:
                    ep_data_grp.create_dataset("next_obs/{}".format(k), data=np.array(traj["next_obs"][k]))

        # Copy action dict if present
        if "data/{}/action_dict".format(ep) in f:
            action_dict = f["data/{}/action_dict".format(ep)]
            for k in action_dict:
                ep_data_grp.create_dataset("action_dict/{}".format(k), data=np.array(action_dict[k][()]))

        # Episode metadata
        if is_robosuite_env:
            ep_data_grp.attrs["model_file"] = traj["initial_state_dict"]["model"]
        if "ep_meta" in f["data/{}".format(ep)].attrs:
            ep_data_grp.attrs["ep_meta"] = f["data/{}".format(ep)].attrs["ep_meta"]
        ep_data_grp.attrs["num_samples"] = traj["actions"].shape[0]

        if camera_info is not None:
            ep_data_grp.attrs["camera_info"] = json.dumps(camera_info, indent=4)

        total_samples += traj["actions"].shape[0]

    # Copy existing filter keys
    if "mask" in f:
        f.copy("mask", f_out)

    data_grp.attrs["total"] = total_samples
    data_grp.attrs["env_args"] = json.dumps(env.serialize(), indent=4)

    logger.info("Wrote %d trajectories (%d samples) to %s", len(demos), total_samples, output_path)

    f.close()
    f_out.close()

    return output_path
