# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import gymnasium as gym
from isaaclab_assets.robots.franka import FRANKA_PANDA_HIGH_PD_CFG
import torch

import isaaclab.sim as sim_utils
from isaaclab.managers import DatasetExportMode
from isaaclab.managers import RecorderTerm
from isaaclab.managers import RecorderManagerBaseCfg
from isaaclab.managers import RecorderTermCfg
from isaaclab.sensors import TiledCameraCfg
from dataclasses import MISSING

from isaaclab.utils import configclass
from isaaclab.utils.math import (
    convert_camera_frame_orientation_convention,
    create_rotation_matrix_from_view,
    quat_from_euler_xyz,
    quat_from_matrix,
    quat_unique,
)

from isaaclab.envs.mdp.commands.commands_cfg import UniformPoseCommandCfg
from isaaclab.envs.mdp.commands.pose_command import UniformPoseCommand
from isaaclab_tasks.manager_based.manipulation.reach.config.franka.joint_pos_env_cfg import FrankaReachEnvCfg
from isaaclab_tasks.manager_based.manipulation.reach.reach_env_cfg import ReachSceneCfg

from isaaclab.envs import mdp
from .async_hdf5 import AsyncHDF5DatasetFileHandler


def world_camera_pose_from_pos_lookat(
    pos: tuple[float, float, float], lookat: tuple[float, float, float], up_axis: str = "Z"
) -> tuple[tuple[float, float, float], tuple[float, float, float, float]]:
    """Convert camera (position, look-at target) into (position, quaternion) in world convention."""
    eyes = torch.tensor([pos], dtype=torch.float32)
    targets = torch.tensor([lookat], dtype=torch.float32)

    rot_opengl = quat_from_matrix(create_rotation_matrix_from_view(eyes, targets, up_axis=up_axis))[0]
    rot_world = convert_camera_frame_orientation_convention(
        rot_opengl.unsqueeze(0), origin="opengl", target="world"
    )[0]
    return tuple(float(v) for v in pos), tuple(float(v) for v in rot_world)


SIDE_CAMERA_POS, SIDE_CAMERA_ROT = world_camera_pose_from_pos_lookat(
    pos=(1.45, 1.8, 3),
    lookat=(0, 0, 0),
)
HEIGHT = 480
WIDTH = 640


@configclass
class FrankaReachCuRoboSceneCfg(ReachSceneCfg):
    """Franka cuRobo reach scene extended with a world-model camera."""

    side_camera: TiledCameraCfg = TiledCameraCfg(
        prim_path="{ENV_REGEX_NS}/SideCamera",
        offset=TiledCameraCfg.OffsetCfg(pos=SIDE_CAMERA_POS, rot=SIDE_CAMERA_ROT, convention="world"),
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=35.0,
            focus_distance=400.0,
            horizontal_aperture=20.955,
            clipping_range=(0.1, 10.0),
        ),
        width=WIDTH,
        height=HEIGHT,
    )


class RelativeJointPositionTargetRecorder(RecorderTerm):
    """Record relative action = cuRobo joint target - current joint position (pre-physics)."""

    def record_pre_step(self):
        robot = self._env.scene["robot"]
        joint_ids = getattr(self._env, "_wm_curobo_arm_joint_ids", None)
        if joint_ids is None:
            joint_ids, _ = robot.find_joints("panda_joint.*")
            setattr(self._env, "_wm_curobo_arm_joint_ids", joint_ids)
        # Access the arm action term directly to get the absolute joint targets before they are applied
        arm_target = self._env.action_manager._terms["arm_action"].processed_actions
        delta = arm_target - robot.data.joint_pos[:, joint_ids]
        return "actions", delta.clone()


@configclass
class RelativeJointPositionTargetRecorderCfg(RecorderTermCfg):
    class_type: type[RecorderTerm] = RelativeJointPositionTargetRecorder


class PreStepSideCameraRecorder(RecorderTerm):
    """Record side camera frames under `obs/side_rgb`."""

    def record_pre_step(self):
        camera = self._env.scene.sensors["side_camera"]
        return "obs/side_rgb", camera.data.output["rgb"].clone()


@configclass
class PreStepSideCameraRecorderCfg(RecorderTermCfg):
    class_type: type[RecorderTerm] = PreStepSideCameraRecorder


class PostStepSideCameraRecorder(RecorderTerm):
    """Record next side camera frames after each step."""

    def record_post_step(self):
        camera = self._env.scene.sensors["side_camera"]
        return "next_obs/side_rgb", camera.data.output["rgb"].clone()


@configclass
class PostStepSideCameraRecorderCfg(RecorderTermCfg):
    class_type: type[RecorderTerm] = PostStepSideCameraRecorder


class PreStepEEPoseCommandRecorder(RecorderTerm):
    """Record the current ee_pose command (goal) at pre-step under `commands/ee_pose`."""

    def record_pre_step(self):
        return "commands/ee_pose", self._env.command_manager.get_command("ee_pose").clone()


@configclass
class PreStepEEPoseCommandRecorderCfg(RecorderTermCfg):
    class_type: type[RecorderTerm] = PreStepEEPoseCommandRecorder


@configclass
class DeltaJointPositionCameraRecorderManagerCfg(RecorderManagerBaseCfg):
    """Record relative joint position actions and side-camera frames."""

    dataset_file_handler_class_type = AsyncHDF5DatasetFileHandler
    record_relative_joint_position_target = RelativeJointPositionTargetRecorderCfg()
    record_pre_step_side_camera = PreStepSideCameraRecorderCfg()
    record_post_step_side_camera = PostStepSideCameraRecorderCfg()
    record_pre_step_ee_pose_command = PreStepEEPoseCommandRecorderCfg()


@configclass
class FrankaReachCuRoboEnvCfgBase(FrankaReachEnvCfg):
    """Shared config for Franka Reach cuRobo variants."""

    scene: FrankaReachCuRoboSceneCfg = FrankaReachCuRoboSceneCfg(num_envs=32, env_spacing=8.0)
    recorders: RecorderManagerBaseCfg = RecorderManagerBaseCfg()
    enable_next_obs: bool = False

    def __post_init__(self):
        super().__post_init__()
        self.commands.ee_pose.debug_vis = False
        self.events.reset_robot_joints.params['position_range'] = (0.75, 1.25) # less reset pose
        # Restrict joint reset to arm joints only — fingers stay at nominal default position.
        from isaaclab.managers import SceneEntityCfg
        self.events.reset_robot_joints.params['asset_cfg'] = SceneEntityCfg("robot", joint_names=["panda_joint.*"])
        self.commands.ee_pose.resampling_time_range = (1, 1.5)
        import math
        self.commands.ee_pose.ranges.yaw = (math.pi, math.pi)  # fix end-effector orientation to reduce cuRobo planning failures
        # make base rand smaller
        self.commands.ee_pose.ranges.pos_x = (0.45, 0.55)
        self.commands.ee_pose.ranges.pos_y = (-0.1, 0.1)
        self.commands.ee_pose.ranges.pos_z = (0.25, 0.4)
        
        
        self.sim.dt = 1.0 / 64.0
        self.decimation = 2
        from isaaclab_assets.robots.franka import FRANKA_PANDA_HIGH_PD_CFG                                                 
        self.scene.robot = FRANKA_PANDA_HIGH_PD_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        # Drive joints via PD controller using cuRobo absolute waypoints as position targets.
        self.actions.arm_action = mdp.JointPositionActionCfg(
            asset_name="robot",
            joint_names=["panda_joint.*"],
            scale=1.0,
            use_default_offset=False,
        )
        # Ensure first camera frame after an auto-reset is from the reset state (avoid stale pre-reset frame).
        self.num_rerenders_on_reset = 1
        if not self.enable_next_obs and hasattr(self.recorders, "record_post_step_side_camera"):
            self.recorders.record_post_step_side_camera = None
        self.viewer.eye = (1.6, -1.3, 1.5)
        self.viewer.lookat = (0.55, 0.0, 0.35)
        self.scene.light.spawn.intensity = 1000.0


@configclass
class FrankaReachCuRoboEnvCfgPlay(FrankaReachCuRoboEnvCfgBase):
    """Play/data-collection variant: recorder enabled."""

    scene: FrankaReachCuRoboSceneCfg = FrankaReachCuRoboSceneCfg(num_envs=8, env_spacing=8.0)
    recorders: DeltaJointPositionCameraRecorderManagerCfg = DeltaJointPositionCameraRecorderManagerCfg()

    def __post_init__(self):
        super().__post_init__()
        self.recorders.dataset_filename = "franka_reach_curobo"
        self.recorders.dataset_export_mode = DatasetExportMode.EXPORT_ALL
        self.recorders.export_in_record_pre_reset = True
        self.recorders.export_in_close = True


class OODUniformPoseCommand(UniformPoseCommand):
    """Samples pose commands uniformly from *outside* specified exclusion ranges.

    Each position axis is sampled from the union of two disjoint intervals that lie
    outside the in-distribution (training) range, proportionally to their lengths:

        [outer_lo, ex_lo)  ∪  (ex_hi, outer_hi]

    Orientation is sampled identically to the base :class:`UniformPoseCommand`.
    """

    def _resample_command(self, env_ids):
        n = len(env_ids)
        for i, axis in enumerate(("pos_x", "pos_y", "pos_z")):
            outer_lo, outer_hi = getattr(self.cfg.ranges, axis)
            ex_lo, ex_hi = getattr(self.cfg.exclude_ranges, axis)

            lo_len = max(0.0, ex_lo - outer_lo)
            hi_len = max(0.0, outer_hi - ex_hi)
            total = lo_len + hi_len
            if total <= 0.0:
                # No OOD region available — fall back to full outer range.
                self.pose_command_b[env_ids, i] = torch.empty(n, device=self.device).uniform_(outer_lo, outer_hi)
                continue

            # u ~ Uniform[0, total]; map linearly into the two OOD intervals.
            u = torch.rand(n, device=self.device) * total
            in_lo = u < lo_len
            samples = torch.where(in_lo, outer_lo + u, ex_hi + (u - lo_len))
            self.pose_command_b[env_ids, i] = samples

        # Orientation: identical to UniformPoseCommand.
        euler_angles = torch.zeros_like(self.pose_command_b[env_ids, :3])
        euler_angles[:, 0].uniform_(*self.cfg.ranges.roll)
        euler_angles[:, 1].uniform_(*self.cfg.ranges.pitch)
        euler_angles[:, 2].uniform_(*self.cfg.ranges.yaw)
        quat = quat_from_euler_xyz(euler_angles[:, 0], euler_angles[:, 1], euler_angles[:, 2])
        self.pose_command_b[env_ids, 3:] = quat_unique(quat) if self.cfg.make_quat_unique else quat


@configclass
class OODUniformPoseCommandCfg(UniformPoseCommandCfg):
    """Config for :class:`OODUniformPoseCommand`.

    ``ranges``         — outer bounding box (must fully contain ``exclude_ranges``).
    ``exclude_ranges`` — in-distribution region to exclude (training distribution).
    """

    class_type: type = OODUniformPoseCommand

    @configclass
    class ExcludeRanges:
        """In-distribution position ranges to exclude from sampling."""

        pos_x: tuple[float, float] = MISSING
        pos_y: tuple[float, float] = MISSING
        pos_z: tuple[float, float] = MISSING

    exclude_ranges: ExcludeRanges = ExcludeRanges()


@configclass
class FrankaReachCuRoboEnvCfgPlayOOD(FrankaReachCuRoboEnvCfgPlay):
    """OOD data-collection variant: command goals sampled strictly outside the training distribution.

    Each position axis is sampled within 0.1 m outside the in-distribution range:
        x in [0.35, 0.65] excluding [0.45, 0.55]
        y in [-0.20, 0.20] excluding [-0.10, 0.10]
        z in [0.15, 0.50] excluding [0.25, 0.40]
    """

    def __post_init__(self):
        super().__post_init__()

        # Inherit every non-position setting from the fully-configured base command
        # so this env stays in sync with the base chain automatically.
        base = self.commands.ee_pose
        delta = 0.1
        self.commands.ee_pose = OODUniformPoseCommandCfg(
            asset_name=base.asset_name,
            body_name=base.body_name,
            resampling_time_range=base.resampling_time_range,
            debug_vis=base.debug_vis,
            ranges=OODUniformPoseCommandCfg.Ranges(
                pos_x=(base.ranges.pos_x[0] - delta, base.ranges.pos_x[1] + delta),
                pos_y=(base.ranges.pos_y[0] - delta, base.ranges.pos_y[1] + delta),
                pos_z=(base.ranges.pos_z[0] - delta, base.ranges.pos_z[1] + delta),
                roll=base.ranges.roll,
                pitch=base.ranges.pitch,
                yaw=base.ranges.yaw,
            ),
            exclude_ranges=OODUniformPoseCommandCfg.ExcludeRanges(
                pos_x=base.ranges.pos_x,
                pos_y=base.ranges.pos_y,
                pos_z=base.ranges.pos_z,
            ),
        )
        self.recorders.dataset_filename = "franka_reach_curobo_ood"


gym.register(
    id="Isaac-Reach-Franka-CuRobo-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}:FrankaReachCuRoboEnvCfgPlay"},
)

gym.register(
    id="Isaac-Reach-Franka-CuRobo-OOD-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}:FrankaReachCuRoboEnvCfgPlayOOD"},
)
