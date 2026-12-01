# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import isaaclab.sim as sim_utils
import isaaclab.envs.mdp as mdp
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import TiledCameraCfg
from isaaclab.utils import configclass

from isaaclab_tasks.direct.factory.factory_env_cfg import OBS_DIM_CFG, STATE_DIM_CFG, CtrlCfg, FactoryEnvCfg, ObsRandCfg

from .forge_events import randomize_dead_zone
from .forge_tasks_cfg import ForgeGearMesh, ForgeNutThread, ForgePegInsert, ForgeTask

OBS_DIM_CFG.update({"force_threshold": 1, "ft_force": 3})

STATE_DIM_CFG.update({"force_threshold": 1, "ft_force": 3})


@configclass
class ForgeCtrlCfg(CtrlCfg):
    ema_factor_range = [0.025, 0.1]
    default_task_prop_gains = [565.0, 565.0, 565.0, 28.0, 28.0, 28.0]
    task_prop_gains_noise_level = [0.41, 0.41, 0.41, 0.41, 0.41, 0.41]
    pos_threshold_noise_level = [0.25, 0.25, 0.25]
    rot_threshold_noise_level = [0.29, 0.29, 0.29]
    default_dead_zone = [5.0, 5.0, 5.0, 1.0, 1.0, 1.0]


@configclass
class ForgeObsRandCfg(ObsRandCfg):
    fingertip_pos = 0.00025
    fingertip_rot_deg = 0.1
    # Lowered from the upstream default of 1.0: measured against the collected demos, sigma=1.0
    # accounted for ~19-29% of the within-episode force variance and 52-84% of the step-to-step
    # variance, i.e. it destroyed most of the contact transients the force branch is meant to use.
    ft_force = 0.25
    # Torque noise, set to the same noise-to-signal ratio as ft_force (~10.5%). Calibrated from
    # a measured probe collection: pooled torque std 1.729 vs pooled force std 2.391, i.e. the
    # torque is ~0.72x the numeric scale of the force -- these are joint reaction wrenches, so
    # torque is NOT the ~1/20 scale a naive "force x few-cm lever arm" estimate would suggest.
    ft_torque = 0.18


@configclass
class EventCfg:
    object_scale_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("held_asset"),
            "mass_distribution_params": (-0.005, 0.005),
            "operation": "add",
            "distribution": "uniform",
        },
    )

    held_physics_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("held_asset"),
            "static_friction_range": (0.75, 0.75),
            "dynamic_friction_range": (0.75, 0.75),
            "restitution_range": (0.0, 0.0),
            "num_buckets": 1,
        },
    )

    fixed_physics_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("fixed_asset"),
            "static_friction_range": (0.25, 1.25),  # TODO: Set these values based on asset type.
            "dynamic_friction_range": (0.25, 0.25),
            "restitution_range": (0.0, 0.0),
            "num_buckets": 128,
        },
    )

    robot_physics_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": (0.75, 0.75),
            "dynamic_friction_range": (0.75, 0.75),
            "restitution_range": (0.0, 0.0),
            "num_buckets": 1,
        },
    )

    dead_zone_thresholds = EventTerm(
        func=randomize_dead_zone,
        mode="interval",
        interval_range_s=(2.0, 2.0),  # (0.25, 0.25)
    )


@configclass
class ForgeEnvCfg(FactoryEnvCfg):
    action_space: int = 7
    obs_rand: ForgeObsRandCfg = ForgeObsRandCfg()
    ctrl: ForgeCtrlCfg = ForgeCtrlCfg()
    task: ForgeTask = ForgeTask()
    events: EventCfg = EventCfg()

    ft_smoothing_factor: float = 0.25

    # Camera configurations for RGB observation collection (e.g. PI0 training).
    # Set to a TiledCameraCfg instance to enable; None disables the camera.
    wrist_camera: TiledCameraCfg | None = None
    front_camera: TiledCameraCfg | None = None

    obs_order: list = [
        "fingertip_pos_rel_fixed",
        "fingertip_quat",
        "ee_linvel",
        "ee_angvel",
        "ft_force",
        "force_threshold",
    ]
    state_order: list = [
        "fingertip_pos",
        "fingertip_quat",
        "ee_linvel",
        "ee_angvel",
        "joint_pos",
        "held_pos",
        "held_pos_rel_fixed",
        "held_quat",
        "fixed_pos",
        "fixed_quat",
        "task_prop_gains",
        "ema_factor",
        "ft_force",
        "pos_threshold",
        "rot_threshold",
        "force_threshold",
    ]


@configclass
class ForgeTaskPegInsertCfg(ForgeEnvCfg):
    task_name = "peg_insert"
    task = ForgePegInsert()
    episode_length_s = 10.0


@configclass
class ForgeTaskGearMeshCfg(ForgeEnvCfg):
    task_name = "gear_mesh"
    task = ForgeGearMesh()
    episode_length_s = 20.0


@configclass
class ForgeTaskNutThreadCfg(ForgeEnvCfg):
    task_name = "nut_thread"
    task = ForgeNutThread()
    episode_length_s = 30.0


# ---------------------------------------------------------------------------
# Camera-enabled configs for PI0 data collection.
# Wrist camera: mounted on panda_hand, looking toward fingertips.
# Front camera: fixed third-person view from the side of the workspace.
# render_interval is set to decimation so RTX renders once per policy step.
# ---------------------------------------------------------------------------

def _make_wrist_camera_cfg(width: int = 224, height: int = 224) -> TiledCameraCfg:
    """Wrist camera attached to panda_hand, at fingertip level looking toward the insertion target.

    Positioned at fingertip height (z=0.08 in panda_hand frame), offset 5 cm laterally.
    Tilted 20 deg around X: looks mostly in panda_hand +Z (insertion direction / toward hole)
    with a slight inward tilt to keep the grasp center in frame.
    """
    return TiledCameraCfg(
        prim_path="/World/envs/env_.*/Robot/panda_hand/WristCamera",
        offset=TiledCameraCfg.OffsetCfg(
            pos=(0.0, 0.05, 0.08),
            rot=(0.985, 0.174, 0.0, 0.0),
            convention="ros",
        ),
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=24.0,
            focus_distance=400.0,
            horizontal_aperture=20.955,
            clipping_range=(0.01, 2.0),
        ),
        width=width,
        height=height,
    )


def _make_front_camera_cfg(width: int = 224, height: int = 224) -> TiledCameraCfg:
    """Front camera in front of the robot arm, looking toward workspace in -X direction.

    Quaternion (0, 0, 0, 1) in "world" convention = 180 deg around Z = camera looks in -X,
    pointing back toward the workspace around x~0.57.
    """
    return TiledCameraCfg(
        prim_path="/World/envs/env_.*/FrontCamera",
        offset=TiledCameraCfg.OffsetCfg(
            pos=(1.0, 0.0, 0.2),
            rot=(0.0, -0.147, 0.0, 0.989),
            convention="world",
        ),
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=24.0,
            focus_distance=400.0,
            horizontal_aperture=20.955,
            clipping_range=(0.01, 4.0),
        ),
        width=width,
        height=height,
    )


@configclass
class ForgeTaskPegInsertCameraCfg(ForgeTaskPegInsertCfg):
    """Peg-insert task with wrist + front cameras for PI0 data collection."""

    wrist_camera: TiledCameraCfg = _make_wrist_camera_cfg()
    front_camera: TiledCameraCfg = _make_front_camera_cfg()

    def __post_init__(self):
        self.sim.render_interval = self.decimation
        # TiledCamera uses find_matching_prims() (USD-stage traversal) to count _num_envs.
        # With clone_in_fabric=True, cloned env prims only exist in GPU Fabric memory and
        # are invisible to USD-stage queries, so _num_envs=1 regardless of actual num_envs.
        # Disable Fabric cloning for camera variants so prims appear in the USD stage.
        self.scene.clone_in_fabric = False


@configclass
class ForgeTaskGearMeshCameraCfg(ForgeTaskGearMeshCfg):
    """Gear-mesh task with wrist + front cameras for PI0 data collection."""

    wrist_camera: TiledCameraCfg = _make_wrist_camera_cfg()
    front_camera: TiledCameraCfg = _make_front_camera_cfg()

    def __post_init__(self):
        self.sim.render_interval = self.decimation
        self.scene.clone_in_fabric = False


@configclass
class ForgeTaskNutThreadCameraCfg(ForgeTaskNutThreadCfg):
    """Nut-thread task with wrist + front cameras for PI0 data collection."""

    wrist_camera: TiledCameraCfg = _make_wrist_camera_cfg()
    front_camera: TiledCameraCfg = _make_front_camera_cfg()

    def __post_init__(self):
        self.sim.render_interval = self.decimation
        self.scene.clone_in_fabric = False
