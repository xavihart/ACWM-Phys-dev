#!/usr/bin/env python3
"""Check the scene, camera, and recorder by holding the arm still. Does not need cuRobo."""
import argparse
import os
import sys
import traceback

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", type=str, default="Isaac-Reach-Franka-CuRobo-Play-v0")
parser.add_argument("--num_envs", type=int, default=2)
parser.add_argument("--num_trajectories", type=int, default=2)
parser.add_argument("--dataset_file", type=str, required=True)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

simulation_app = AppLauncher(args_cli).app

import gymnasium as gym
import torch

from isaaclab_tasks.utils import parse_env_cfg

import franka_reach_datagen.tasks  # noqa: F401


def main():
    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs)
    env_cfg.episode_length_s = 4
    dataset_path = os.path.abspath(args_cli.dataset_file)
    os.makedirs(os.path.dirname(dataset_path), exist_ok=True)
    env_cfg.recorders.dataset_export_dir_path = os.path.dirname(dataset_path)
    env_cfg.recorders.dataset_filename = os.path.splitext(os.path.basename(dataset_path))[0]

    env = gym.make(args_cli.task, cfg=env_cfg)
    env.reset()
    robot = env.unwrapped.scene["robot"]
    arm_joint_ids, _ = robot.find_joints("panda_joint.*")
    recorder = env.unwrapped.recorder_manager

    while simulation_app.is_running():
        with torch.inference_mode():
            env.step(robot.data.joint_pos[:, arm_joint_ids].clone())
        if recorder.exported_successful_episode_count + recorder.exported_failed_episode_count >= args_cli.num_trajectories:
            break
    # Finish pending writes now; the app can exit before the recorder is garbage collected.
    env.unwrapped.recorder_manager._dataset_file_handler.close()
    env.close()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        # An uncaught exception would leave the app running forever.
        traceback.print_exc()
        sys.stderr.flush()
        os._exit(1)
    simulation_app.close()
