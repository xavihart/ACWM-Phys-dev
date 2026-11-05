# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Collect cuRobo motion-planned reach trajectories via direct joint-position teleportation."""

"""Launch Isaac Sim Simulator first."""

import argparse
import os
import sys
import traceback
import time

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Record trajectories using cuRobo motion planning.")
parser.add_argument("--disable_fabric", action="store_true", default=False)
parser.add_argument("--num_envs", type=int, default=1)
parser.add_argument("--task", type=str, default="Isaac-Reach-Franka-CuRobo-Play-v0")
parser.add_argument("--episode_length_s", type=float, default=None)
parser.add_argument("--num_trajectories", type=int, default=0)
parser.add_argument("--dataset_file", type=str, default=None)
parser.add_argument("--seed", type=int, default=None)
parser.add_argument("--progress", action="store_true", default=False)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import random

import gymnasium as gym
import torch

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import parse_env_cfg
from isaaclab.utils.math import make_pose, matrix_from_quat

import franka_reach_datagen.tasks  # noqa: F401


def main():
    env_cfg = parse_env_cfg(
        args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs, use_fabric=not args_cli.disable_fabric
    )
    if args_cli.seed is not None:
        env_cfg.seed = args_cli.seed
        torch.manual_seed(args_cli.seed)
        random.seed(args_cli.seed)
    if args_cli.episode_length_s is not None:
        env_cfg.episode_length_s = args_cli.episode_length_s
    if args_cli.dataset_file is not None and hasattr(env_cfg, "recorders") and env_cfg.recorders is not None:
        dataset_path = os.path.abspath(args_cli.dataset_file)
        dataset_dir = os.path.dirname(dataset_path) or "."
        dataset_name = os.path.splitext(os.path.basename(dataset_path))[0]
        os.makedirs(dataset_dir, exist_ok=True)
        env_cfg.recorders.dataset_export_dir_path = dataset_dir
        env_cfg.recorders.dataset_filename = dataset_name

    env = gym.make(args_cli.task, cfg=env_cfg)
    num_envs = args_cli.num_envs
    device = args_cli.device

    env.reset()
    robot = env.unwrapped.scene["robot"]
    arm_joint_ids, _ = robot.find_joints("panda_joint.*")
    panda_hand_ids, _ = robot.find_bodies("panda_hand")
    panda_hand_idx = panda_hand_ids[0]

    from isaaclab_mimic.motion_planners.curobo.curobo_planner import CuroboPlanner
    from isaaclab_mimic.motion_planners.curobo.curobo_planner_cfg import CuroboPlannerCfg

    control_dt = env_cfg.sim.dt * env_cfg.decimation
    print(f"[INFO]: control_dt={control_dt:.6f}s")

    planners: dict[int, CuroboPlanner] = {}
    for env_id in range(num_envs):
        cfg = CuroboPlannerCfg.from_task_name(args_cli.task)
        cfg.interpolation_dt = control_dt
        cfg.visualize_spheres = False
        cfg.visualize_plan = False
        planners[env_id] = CuroboPlanner(env=env.unwrapped, robot=robot, config=cfg, env_id=env_id)
        print(f"[INFO]: Planner env {env_id} ready.")

    # --- Per-env trajectory state ---
    # traj_positions[i]: [T, 7] joint-position waypoints, or None.
    traj_positions: list[torch.Tensor | None] = [None] * num_envs
    waypoint_idx = torch.zeros(num_envs, dtype=torch.long, device=device)
    needs_replan = torch.ones(num_envs, dtype=torch.bool, device=device)
    last_goal_cmd: torch.Tensor | None = None

    last_reported = -1
    start_time: float | None = None

    def _fmt_eta(seconds: float) -> str:
        s = int(seconds)
        h, rem = divmod(s, 3600)
        m, sec = divmod(rem, 60)
        if h > 0:
            return f"{h}h{m:02d}m{sec:02d}s"
        elif m > 0:
            return f"{m}m{sec:02d}s"
        return f"{sec}s"

    def _get_exported_count() -> int:
        return (
            env.unwrapped.recorder_manager.exported_successful_episode_count
            + env.unwrapped.recorder_manager.exported_failed_episode_count
        )

    while simulation_app.is_running():
        with torch.inference_mode():
            # Step 1: detect goal change.
            ee_cmd = env.unwrapped.command_manager.get_command("ee_pose")  # [num_envs,7]: x,y,z,qw,qx,qy,qz
            if last_goal_cmd is not None:
                needs_replan |= (ee_cmd - last_goal_cmd).abs().sum(dim=-1) > 1e-4

            # Step 2: replan envs that need it.
            replan_ids = needs_replan.nonzero(as_tuple=False).squeeze(1)
            if replan_ids.numel() > 0:
                for env_id in replan_ids.tolist():
                    env_id = int(env_id)
                    pos = ee_cmd[env_id, :3]
                    quat_wxyz = ee_cmd[env_id, 3:7]
                    rot = matrix_from_quat(quat_wxyz)
                    target_4x4 = make_pose(pos, rot)

                    start_pos = robot.data.body_pos_w[env_id, panda_hand_idx]
                    start_quat = robot.data.body_quat_w[env_id, panda_hand_idx]

                    success = planners[env_id].plan_motion(target_4x4)
                    if success:
                        # current_plan.position: [T, 7] joint positions in Isaac Lab joint order.
                        traj_positions[env_id] = planners[env_id].current_plan.position.to(
                            device=device, dtype=torch.float32
                        )
                    else:
                        traj_positions[env_id] = None
                        print(
                            f"[WARN]: cuRobo planning failed for env {env_id}. "
                            f"Start pos={start_pos.tolist()}, quat(wxyz)={start_quat.tolist()} | "
                            f"Goal pos={pos.tolist()}, quat(wxyz)={quat_wxyz.tolist()}"
                        )

                waypoint_idx[replan_ids] = 0
                needs_replan[replan_ids] = False
                last_goal_cmd = ee_cmd.clone()

            # Step 3: build absolute joint-position actions from cuRobo waypoints.
            actions = torch.zeros(num_envs, 7, device=device)
            for i in range(num_envs):
                traj = traj_positions[i]
                if traj is not None and len(traj) > 0:
                    idx = min(int(waypoint_idx[i].item()), len(traj) - 1)
                    actions[i] = traj[idx, : actions.shape[1]]
                else:
                    # No plan: hold current joint positions.
                    actions[i] = robot.data.joint_pos[i, arm_joint_ids]

            # Step 4: step the environment.
            obs, _, dones, truncated, _ = env.step(actions)

            # Step 5: advance waypoints and mark replan.
            waypoint_idx += 1
            episode_done = dones | truncated
            for i in range(num_envs):
                traj = traj_positions[i]
                if bool(episode_done[i]):
                    needs_replan[i] = True
                elif traj is None:
                    # Planning failed on previous attempt — retry.
                    needs_replan[i] = True
                # If trajectory exhausted but no reset: hold final waypoint.
                # Goal-change detection (Step 1) will trigger replan when goal changes.

        if args_cli.num_trajectories > 0 and hasattr(env.unwrapped, "recorder_manager"):
            total_exported = _get_exported_count()
            if args_cli.progress and total_exported != last_reported:
                if start_time is None and total_exported > 0:
                    start_time = time.perf_counter()
                if start_time is not None and total_exported > 0:
                    elapsed = time.perf_counter() - start_time
                    rate = total_exported / elapsed if elapsed > 0 else 0.0
                    remaining = args_cli.num_trajectories - total_exported
                    eta_str = _fmt_eta(remaining / rate) if rate > 0 else "?"
                    print(
                        f"\r[INFO]: {total_exported}/{args_cli.num_trajectories} | {rate:.1f}/s | ETA {eta_str}   ",
                        end="",
                        flush=True,
                    )
                else:
                    print(f"\r[INFO]: {total_exported}/{args_cli.num_trajectories}", end="", flush=True)
                last_reported = total_exported
            if total_exported >= args_cli.num_trajectories:
                if args_cli.progress:
                    print()
                print(f"[INFO]: Reached {total_exported} trajectories.")
                break

    for planner in planners.values():
        if getattr(planner, "plan_visualizer", None) is not None:
            planner.plan_visualizer.close()
    planners.clear()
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
