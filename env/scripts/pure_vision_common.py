"""Shared utilities for the full-workspace, pure-vision, 3D noisy-anchor Peg-in-Hole environment.

Covers:
  - Disjoint 0.40 x 0.84 m spatial grid case generation (768 train / 64 val / 64 test)
  - 3D coarse anchor noise sampling (training R <= 6 mm / Z +-3 mm; eval 2.5 mm XY + Z +-1.0 mm)
  - 8D pure-vision proprioceptive + progress state encoding (zero force/torque)
  - Live-EE query-anchored 7D action codec & (50, 7) per-horizon-step isotropic-XY normalization
  - Dual 224x224 TiledCamera (left_gap front + wrist) configuration & Common Home VecEnv wrapper
"""

from __future__ import annotations

from collections import Counter
from io import BytesIO
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation


# ---------------------------------------------------------------------------
# Environment, workspace & policy interface constants
# ---------------------------------------------------------------------------
PROTOCOL = "peg_pure_vision_noisy_anchor"
DEMO_SCHEMA = "peg_pure_vision_demo_v1"
PROMPT = "insert peg into socket"
VIEW_KEYS = ("base_0_rgb", "right_wrist_0_rgb")
CAMERA_RESOLUTION = (224, 224)

WORKSPACE_X_RANGE = (0.28, 0.68)   # 0.40 m
WORKSPACE_Y_RANGE = (-0.42, 0.42)  # 0.84 m
SOCKET_Z = 0.05

HOLE_HEIGHT = 0.025                # factory_hole_8mm height (m)
PEG_HEIGHT = 0.050                 # factory_peg_8mm height (m)
FINGERPAD_LEN = 0.017608           # franka_fingerpad_length (m)
PEG_GRASP_OFFSET = PEG_HEIGHT - FINGERPAD_LEN  # 0.032392 m below fingertip midpoint

COMMON_HOME_JOINTS = [
    0.0,
    -math.pi / 4.0,
    0.0,
    -3.0 * math.pi / 4.0,
    0.0,
    math.pi / 2.0,
    math.pi / 4.0,
]

EPISODE_STEPS = 400
PROGRESS_STEPS = 340.0
ACTION_HORIZON = 50
EXEC_STEPS = 5
DENOISE_STEPS = 5
FIXED_OSC_GAINS = (720.0, 700.0, 55.0)  # (xy, z, rot)

EVAL_NOISE_XY_MM = 2.5
EVAL_NOISE_Z_MM = 1.0

STATE_STD_FLOOR = 1e-2
ACTION_POS_STD_FLOOR = 1e-3
ACTION_ROT_STD_FLOOR = 1e-2
ACTION_GRIP_STD_FLOOR = 1e-2


# ---------------------------------------------------------------------------
# Disjoint full-table spatial grid case generator (11 x 15 = 165 cells)
# ---------------------------------------------------------------------------
def build_workspace_cases(
    *,
    seed: int = 20261210,
    n_train: int = 768,
    n_val: int = 64,
    n_test: int = 64,
) -> list[dict[str, Any]]:
    """Generate spatially disjoint train/val/test cases over 0.40 x 0.84 m."""
    workspace = [(i, j) for i in range(11) for j in range(15)]
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(workspace))
    split_cells = (order[30:], order[:15], order[15:30])
    cases: list[dict[str, Any]] = []
    for split, cells, count in zip(("train", "val", "test"), split_cells, (n_train, n_val, n_test)):
        if count < 1:
            raise ValueError(f"{split} must have at least one case")
        for index in range(count):
            i, j = workspace[int(cells[index % len(cells)])]
            x = WORKSPACE_X_RANGE[0] + i * 0.04 + rng.uniform(-0.017, 0.017)
            y = WORKSPACE_Y_RANGE[0] + j * 0.06 + rng.uniform(-0.025, 0.025)
            cases.append(
                {
                    "case_id": len(cases),
                    "group": split,
                    "cell": f"{i}:{j}",
                    "socket_x": float(np.clip(x, *WORKSPACE_X_RANGE)),
                    "socket_y": float(np.clip(y, *WORKSPACE_Y_RANGE)),
                    "socket_z": SOCKET_Z,
                    "hand_init_yaw_deg": float(rng.uniform(-180.0, 180.0)),
                    "init_off_x": 0.02,
                    "init_off_y": -0.01,
                    "init_off_z": 0.047,
                    "misalign_x_mm": 0.0,
                    "misalign_y_mm": 0.0,
                    "in_hand_off_x_mm": 0.0,
                    "in_hand_off_y_mm": 0.0,
                    "controller": "compliant_spiral",
                }
            )
    return cases


def save_cases(path: Path, cases: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cases, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    counts = dict(Counter(c["group"] for c in cases))
    print(f"[cases] Saved {len(cases)} cases to {path}: {counts}", flush=True)


def load_cases(path: Path) -> list[dict[str, Any]]:
    cases = json.loads(Path(path).read_text(encoding="utf-8"))
    required = ("socket_x", "socket_y", "socket_z")
    if not isinstance(cases, list) or not cases:
        raise ValueError("Case file must contain a nonempty list")
    seen = set()
    for case in cases:
        cid = case.get("case_id")
        if type(cid) is not int or cid in seen:
            raise ValueError("Case file must contain unique integer case_id values")
        if any(type(case.get(k)) not in (int, float) or not math.isfinite(case[k]) for k in required):
            raise ValueError(f"Case {cid} has invalid socket coordinates")
        seen.add(cid)
    return cases


# ---------------------------------------------------------------------------
# 3D coarse anchor noise & pure-vision state/action codecs
# ---------------------------------------------------------------------------
def sample_train_anchor_noise_3d(case_id: int, round_idx: int = 0) -> np.ndarray:
    """Deterministic per-case training noise: 15% clean + 85% XY disk R<=6mm, Z in [-3,+3]mm."""
    rng = np.random.default_rng(20261600 + int(round_idx) * 100003 + int(case_id))
    if rng.random() < 0.15:
        return np.zeros(3, dtype=np.float32)
    ang = rng.uniform(0.0, 2.0 * np.pi)
    rad = 0.006 * np.sqrt(rng.random())
    ez = rng.uniform(-0.003, 0.003)
    return np.array([rad * np.cos(ang), rad * np.sin(ang), ez], dtype=np.float32)


def sample_eval_anchor_noise_3d(
    rng: np.random.Generator,
    count: int = 1,
    *,
    noise_xy_mm: float = EVAL_NOISE_XY_MM,
    noise_z_mm: float = EVAL_NOISE_Z_MM,
) -> np.ndarray:
    """Fixed-radius 3D evaluation noise (default: 2.5 mm XY + Z +-1.0 mm)."""
    out = np.zeros((count, 3), dtype=np.float32)
    if noise_xy_mm > 0.0:
        ang = rng.uniform(0.0, 2.0 * np.pi, size=count)
        rad = noise_xy_mm / 1000.0
        out[:, 0] = (rad * np.cos(ang)).astype(np.float32)
        out[:, 1] = (rad * np.sin(ang)).astype(np.float32)
    if noise_z_mm > 0.0:
        signs = rng.choice([-1.0, 1.0], size=count)
        out[:, 2] = (signs * (noise_z_mm / 1000.0)).astype(np.float32)
    return out


def rot_from_wxyz(q_wxyz: np.ndarray) -> Rotation:
    q = np.asarray(q_wxyz, dtype=np.float64).reshape(-1, 4)
    return Rotation.from_quat(q[:, [1, 2, 3, 0]])


def wxyz_from_rot(rot: Rotation, shape: tuple[int, ...]) -> np.ndarray:
    xyzw = rot.as_quat()
    wxyz = np.column_stack((xyzw[:, 3], xyzw[:, 0], xyzw[:, 1], xyzw[:, 2]))
    return wxyz.reshape(*shape, 4).astype(np.float32)


def build_state_8d(pose_7d: np.ndarray, mouth_noisy_3d: np.ndarray, step: int | np.ndarray) -> np.ndarray:
    """Assemble 8D pure-vision state: [p_ee - mouth_noisy (3), hemi-q_ee (4), progress (1)]."""
    pose = np.asarray(pose_7d, dtype=np.float32)
    mouth = np.asarray(mouth_noisy_3d, dtype=np.float32)
    q = pose[..., 3:7].copy()
    q *= np.where(q[..., 1:2] < 0.0, -1.0, 1.0).astype(np.float32)
    prog = np.broadcast_to(
        np.minimum(np.asarray(step, dtype=np.float32) / PROGRESS_STEPS, 1.0),
        pose.shape[:-1],
    )
    return np.concatenate((pose[..., :3] - mouth, q, prog[..., None]), axis=-1).astype(np.float32)


def encode_targets_live_ee(pose_7d: np.ndarray, targets_h8: np.ndarray) -> np.ndarray:
    """Encode (..., 8) robot-base targets [p(3), q_wxyz(4), grip(1)] relative to live EE pose."""
    anchor = np.broadcast_to(pose_7d, (*targets_h8.shape[:-1], 7))
    dp = targets_h8[..., :3] - anchor[..., :3]
    rotvec = (rot_from_wxyz(targets_h8[..., 3:7]) * rot_from_wxyz(anchor[..., 3:7]).inv()).as_rotvec()
    return np.concatenate(
        (dp, rotvec.reshape(*targets_h8.shape[:-1], 3), targets_h8[..., 7:8]),
        axis=-1,
    ).astype(np.float32)


def decode_targets_live_ee(pose_7d: np.ndarray, actions_h7: np.ndarray) -> np.ndarray:
    """Exact inverse of encode_targets_live_ee -> (..., 8) [p(3), q_wxyz(4), grip(1)]."""
    anchor = np.broadcast_to(pose_7d, (*actions_h7.shape[:-1], 7))
    r = Rotation.from_rotvec(actions_h7[..., 3:6].reshape(-1, 3)) * rot_from_wxyz(anchor[..., 3:7])
    return np.concatenate(
        (anchor[..., :3] + actions_h7[..., :3], wxyz_from_rot(r, actions_h7.shape[:-1]), actions_h7[..., 6:7]),
        axis=-1,
    ).astype(np.float32)


def compute_per_step_isotropic_xy_std(action_raw_std_h7: np.ndarray) -> np.ndarray:
    """Compute (H, 7) per-horizon-step isotropic-XY action std with numeric floors."""
    std = np.empty_like(action_raw_std_h7, dtype=np.float64)
    std_xy = np.sqrt(0.5 * (action_raw_std_h7[:, 0] ** 2 + action_raw_std_h7[:, 1] ** 2))
    std[:, 0] = np.maximum(std_xy, ACTION_POS_STD_FLOOR)
    std[:, 1] = np.maximum(std_xy, ACTION_POS_STD_FLOOR)
    std[:, 2] = np.maximum(action_raw_std_h7[:, 2], ACTION_POS_STD_FLOOR)
    std[:, 3:6] = np.maximum(action_raw_std_h7[:, 3:6], ACTION_ROT_STD_FLOOR)
    std[:, 6] = np.maximum(action_raw_std_h7[:, 6], ACTION_GRIP_STD_FLOOR)
    return std.astype(np.float32)


class PerStepRelativeStats:
    """8D state + (50, 7) per-horizon-step action normalizer padded to 32D."""

    def __init__(self, path: Path) -> None:
        stats = json.loads(Path(path).read_text(encoding="utf-8"))
        for kind, shape in (("state", (8,)), ("action", (ACTION_HORIZON, 7))):
            for suffix in ("mean", "std"):
                key = f"{kind}_{suffix}"
                value = np.asarray(stats[key], dtype=np.float32)
                if value.shape != shape or not np.isfinite(value).all() or (suffix == "std" and np.any(value <= 0)):
                    raise ValueError(f"Invalid normalization array {key}: shape={value.shape}, expected={shape}")
                setattr(self, key, value)

    def encode_state(self, x_8d: np.ndarray) -> np.ndarray:
        x = np.asarray(x_8d, dtype=np.float32)
        out = np.zeros((*x.shape[:-1], 32), dtype=np.float32)
        out[..., :8] = (x - self.state_mean) / self.state_std
        return out

    def encode_actions(self, x_h7: np.ndarray) -> np.ndarray:
        x = np.asarray(x_h7, dtype=np.float32)
        L = x.shape[-2]
        out = np.zeros((*x.shape[:-1], 32), dtype=np.float32)
        out[..., :7] = (x - self.action_mean[:L]) / self.action_std[:L]
        return out

    def decode_actions(self, x_h32: np.ndarray) -> np.ndarray:
        x = np.asarray(x_h32, dtype=np.float32)
        return x[..., :ACTION_HORIZON, :7] * self.action_std + self.action_mean


# ---------------------------------------------------------------------------
# Camera & IsaacLab environment helpers (imported lazily when running Isaac Sim)
# ---------------------------------------------------------------------------
def encode_jpeg(frame_u8: np.ndarray, quality: int = 90) -> bytes:
    from PIL import Image

    buf = BytesIO()
    Image.fromarray(frame_u8).save(buf, format="JPEG", quality=quality, subsampling=0)
    return buf.getvalue()


def compute_camera_extrinsics() -> tuple[tuple[float, ...], tuple[float, ...], tuple[float, ...], tuple[float, ...]]:
    """Return (front_pos, front_wxyz, wrist_pos, wrist_wxyz) for standard left_gap + wrist."""
    front_pos = np.array([0.92, -0.18, 0.25], dtype=np.float64)
    fwd = np.array([0.57, 0.0, 0.04], dtype=np.float64) - front_pos
    fwd /= np.linalg.norm(fwd)
    left = np.cross([0.0, 0.0, 1.0], fwd)
    left /= np.linalg.norm(left)
    up = np.cross(fwd, left)
    front_wxyz = tuple(Rotation.from_matrix(np.column_stack((fwd, left, up))).as_quat()[[3, 0, 1, 2]])

    wrist_pos = np.array([0.08, 0.0, 0.035], dtype=np.float64)
    w_fwd = np.array([0.0, 0.0, 0.125], dtype=np.float64) - wrist_pos
    w_fwd /= np.linalg.norm(w_fwd)
    w_right = np.cross(w_fwd, [0.0, -1.0, 0.0])
    w_right /= np.linalg.norm(w_right)
    w_down = np.cross(w_fwd, w_right)
    wrist_wxyz = tuple(Rotation.from_matrix(np.column_stack((w_right, w_down, w_fwd))).as_quat()[[3, 0, 1, 2]])

    return tuple(front_pos), front_wxyz, tuple(wrist_pos), wrist_wxyz


def configure_left_gap_cameras(cfg: Any) -> None:
    """Attach/override standard 224x224 left_gap front + wrist TiledCameraCfg sensors."""
    import isaaclab.sim as sim_utils
    from isaaclab.sensors import TiledCameraCfg

    front_pos, front_rot, wrist_pos, wrist_rot = compute_camera_extrinsics()
    cfg.front_camera = TiledCameraCfg(
        prim_path="/World/envs/env_.*/FrontCamera",
        offset=TiledCameraCfg.OffsetCfg(pos=front_pos, rot=front_rot, convention="world"),
        data_types=["rgb"],
        width=CAMERA_RESOLUTION[0],
        height=CAMERA_RESOLUTION[1],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=24.0, focus_distance=400.0, horizontal_aperture=20.955, clipping_range=(0.01, 4.0)
        ),
    )
    cfg.wrist_camera = TiledCameraCfg(
        prim_path="/World/envs/env_.*/Robot/panda_hand/WristCamera",
        offset=TiledCameraCfg.OffsetCfg(pos=wrist_pos, rot=wrist_rot, convention="ros"),
        data_types=["rgb"],
        width=CAMERA_RESOLUTION[0],
        height=CAMERA_RESOLUTION[1],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=24.0, focus_distance=400.0, horizontal_aperture=20.955, clipping_range=(0.01, 2.0)
        ),
    )
    cfg.sim.render_interval = cfg.decimation
    cfg.sim.render.antialiasing_mode = "Off"
    cfg.scene.clone_in_fabric = False


def capture_dual_rgb(env: Any, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Render and return uint8 (N, 224, 224, 3) front and wrist RGB arrays."""
    env.sim.render()
    frames = []
    for camera in (env._front_camera, env._wrist_camera):
        camera.update(env.physics_dt, force_recompute=True)
        rgb = camera.data.output["rgb"][:n, ..., :3].cpu().numpy()
        if rgb.dtype != np.uint8:
            rgb = (np.clip(rgb, 0.0, 1.0) * 255.0).astype(np.uint8)
        frames.append(rgb)
    return frames[0], frames[1]


def robot_snapshot(env: Any) -> tuple[np.ndarray, np.ndarray]:
    """Return (joints_8d, ee_pose_7d) in robot-base coordinates."""
    def arr(t: Any) -> np.ndarray:
        return t.detach().float().cpu().numpy().copy()

    root = arr(env._robot.data.root_pos_w - env.scene.env_origins)
    base = rot_from_wxyz(arr(env._robot.data.root_quat_w))
    pos = base.inv().apply(arr(env.fingertip_midpoint_pos) - root)
    quat = wxyz_from_rot(base.inv() * rot_from_wxyz(arr(env.fingertip_midpoint_quat)), (env.num_envs,))
    joints = arr(env.joint_pos)
    q_state = np.concatenate((joints[:, :7], joints[:, 7:9].sum(-1, keepdims=True)), axis=-1).astype(np.float32)
    pose_7d = np.concatenate((pos, quat), axis=-1).astype(np.float32)
    return q_state, pose_7d


def measure_true_mouth_base(env: Any) -> np.ndarray:
    """Measure true socket mouth center in robot-base frame (m)."""
    def arr(t: Any) -> np.ndarray:
        return t.detach().cpu().double().numpy()

    h = float(env.cfg_task.fixed_asset_cfg.height)
    origins = arr(env.scene.env_origins)
    root = arr(env._robot.data.root_pos_w) - origins
    rq = arr(env._robot.data.root_quat_w)
    fixed = arr(env._fixed_asset.data.root_pos_w) - origins
    fq = arr(env._fixed_asset.data.root_quat_w)
    mouth_env = fixed + rot_from_wxyz(fq).apply(np.broadcast_to([0.0, 0.0, h], fixed.shape))
    return rot_from_wxyz(rq).inv().apply(mouth_env - root).astype(np.float32)


def create_pure_vision_env(device: str, num_envs: int, *, enable_cameras: bool = True) -> Any:
    """Construct a vectorized ForgeEnv subclass with Common Home reset and dual 224x224 cameras."""
    import torch
    import isaacsim.core.utils.torch as torch_utils
    import isaaclab_tasks  # noqa: F401
    from isaaclab_tasks.utils import parse_env_cfg
    from isaaclab_tasks.direct.forge.forge_env import ForgeEnv
    from isaaclab_tasks.direct.factory import factory_utils
    from isaaclab.utils.math import quat_apply

    cfg = parse_env_cfg("Isaac-Forge-PegInsert-Direct-v0", device=device, num_envs=num_envs)
    cfg.sim.render_interval = cfg.decimation
    cfg.episode_length_s = 120.0
    cfg.task.fixed_asset_init_pos_noise = [0.0, 0.0, 0.0]
    cfg.task.fixed_asset_init_orn_deg = 0.0
    cfg.task.fixed_asset_init_orn_range_deg = 0.0
    cfg.task.held_asset_pos_noise = [0.0, 0.0, 0.0]
    cfg.task.hand_init_pos = [0.0, 0.0, 0.047]
    cfg.task.hand_init_pos_noise = [0.0, 0.0, 0.0]
    cfg.task.hand_init_orn = [math.pi, 0.0, 0.0]
    cfg.task.hand_init_orn_noise = [0.0, 0.0, 0.0]
    cfg.ctrl.default_dead_zone = [0.0] * 6
    cfg.ctrl.task_prop_gains_noise_level = [0.0] * 6
    cfg.ctrl.pos_threshold_noise_level = [0.0] * 3
    cfg.ctrl.rot_threshold_noise_level = [0.0] * 3
    cfg.ctrl.ema_factor_range = [0.1, 0.1]
    cfg.obs_rand.fixed_asset_pos = [0.0, 0.0, 0.0]
    cfg.obs_rand.fingertip_pos = 0.0
    cfg.obs_rand.fingertip_rot_deg = 0.0
    cfg.obs_rand.ft_force = 0.0
    cfg.obs_rand.ft_torque = 0.0
    cfg.events.object_scale_mass = None
    cfg.events.dead_zone_thresholds = None
    if enable_cameras:
        configure_left_gap_cameras(cfg)

    class PegPureVisionVecEnv(ForgeEnv):
        def __init__(self, *a: Any, **kw: Any) -> None:
            super().__init__(*a, **kw)
            self.hole_pin_pose = self._fixed_asset.data.default_root_state[:, :7].clone()
            self.hole_pin_pose[:, :3] += self.scene.env_origins
            self.hole_pin_pose[:, 3:] = torch.tensor([1.0, 0.0, 0.0, 0.0], device=self.device)

        def geometry(self):
            held_base_pos, held_base_quat = factory_utils.get_held_base_pose(
                self.held_pos, self.held_quat, self.cfg_task.name, self.cfg_task.fixed_asset_cfg, self.num_envs, self.device
            )
            target_base_pos, _ = factory_utils.get_target_held_base_pose(
                self.fixed_pos, self.fixed_quat, self.cfg_task.name, self.cfg_task.fixed_asset_cfg, self.num_envs, self.device
            )
            xy_dist = torch.linalg.vector_norm(target_base_pos[:, 0:2] - held_base_pos[:, 0:2], dim=-1)
            z_disp = held_base_pos[:, 2] - target_base_pos[:, 2]
            depth = HOLE_HEIGHT - z_disp
            z_axis = torch.tensor([0.0, 0.0, 1.0], device=self.device).unsqueeze(0).repeat(self.num_envs, 1)
            peg_z_world = quat_apply(held_base_quat, z_axis)
            tilt_rad = torch.acos(peg_z_world[:, 2].clamp(-1.0, 1.0))
            native_ok = (xy_dist < 0.0025) & (z_disp < HOLE_HEIGHT * 0.04)  # < 1.0 mm
            return xy_dist, z_disp, depth, tilt_rad, native_ok

        def reset_common_home_batch(self, sock_xyz_np: np.ndarray) -> None:
            N = self.num_envs
            env_ids = torch.arange(N, device=self.device, dtype=torch.long)

            self._set_franka_to_default_pose(joints=self.cfg.ctrl.reset_joints, env_ids=env_ids)
            self.step_sim_no_action()

            # Place 8 mm socket at exact workspace coordinates
            sock_pos_w = torch.tensor(sock_xyz_np, device=self.device, dtype=torch.float32) + self.scene.env_origins
            fixed_state = self._fixed_asset.data.default_root_state.clone()
            fixed_state[:, 0:3] = sock_pos_w
            fixed_state[:, 3:7] = torch.tensor([1.0, 0.0, 0.0, 0.0], device=self.device)
            fixed_state[:, 7:] = 0.0
            self.hole_pin_pose = fixed_state[:, 0:7].clone()
            self._fixed_asset.write_root_pose_to_sim(self.hole_pin_pose, env_ids=env_ids)
            self._fixed_asset.write_root_velocity_to_sim(torch.zeros((N, 6), device=self.device), env_ids=env_ids)
            self._fixed_asset.reset()
            self.step_sim_no_action()

            # Reset every episode to identical Common Home joints (zero target leakage)
            self.cfg.ctrl.default_dof_pos_tensor = list(COMMON_HOME_JOINTS)
            self._set_franka_to_default_pose(joints=COMMON_HOME_JOINTS, env_ids=env_ids)
            self.step_sim_no_action()
            self._compute_intermediate_values(dt=self.physics_dt)

            # Place 8 mm peg inside fingertips and close gripper snugly
            flip_z = torch.tensor([0.0, 0.0, 1.0, 0.0], device=self.device).unsqueeze(0).repeat(N, 1)
            tip_q, tip_p = torch_utils.tf_combine(
                q1=self.fingertip_midpoint_quat,
                t1=self.fingertip_midpoint_pos,
                q2=flip_z,
                t2=torch.zeros((N, 3), device=self.device),
            )
            rel_p, rel_q = self.get_handheld_asset_relative_pose()
            inv_q, inv_p = torch_utils.tf_inverse(rel_q, rel_p)
            peg_q, peg_p = torch_utils.tf_combine(q1=tip_q, t1=tip_p, q2=inv_q, t2=inv_p)

            peg_state = self._held_asset.data.default_root_state.clone()
            peg_state[:, 0:3] = peg_p + self.scene.env_origins
            peg_state[:, 3:7] = peg_q
            peg_state[:, 7:] = 0.0
            self._held_asset.write_root_pose_to_sim(peg_state[:, 0:7], env_ids=env_ids)
            self._held_asset.write_root_velocity_to_sim(torch.zeros((N, 6), device=self.device), env_ids=env_ids)
            self._held_asset.reset()

            reset_gains = torch.tensor(self.cfg.ctrl.reset_task_prop_gains, device=self.device).repeat((N, 1))
            self.task_prop_gains = reset_gains
            self.task_deriv_gains = factory_utils.get_deriv_gains(reset_gains, self.cfg.ctrl.reset_rot_deriv_scale)
            self.ctrl_target_joint_pos[:, 7:9] = 0.0
            for _ in range(15):
                self._fixed_asset.write_root_pose_to_sim(self.hole_pin_pose, env_ids=env_ids)
                self._fixed_asset.write_root_velocity_to_sim(torch.zeros((N, 6), device=self.device), env_ids=env_ids)
                self.close_gripper_in_place()
                self.step_sim_no_action()
            self._compute_intermediate_values(dt=self.physics_dt)

        def step_osc_pose_target(
            self,
            target_pos_local: Any,
            target_yaw_rad: Any,
            kp_xy_t: Any,
            kp_z_t: Any,
            kp_rot_t: Any,
            *,
            target_quat_override: Any = None,
            gripper_pos_override: Any = None,
        ) -> None:
            N = self.num_envs
            if target_quat_override is None:
                zeros = torch.zeros((N,), device=self.device, dtype=torch.float32)
                pi_t = torch.full((N,), math.pi, device=self.device, dtype=torch.float32)
                target_quat = torch_utils.quat_from_euler_xyz(roll=pi_t, pitch=zeros, yaw=target_yaw_rad)
            else:
                target_quat = target_quat_override

            self.task_prop_gains[:, 0] = kp_xy_t
            self.task_prop_gains[:, 1] = kp_xy_t
            self.task_prop_gains[:, 2] = kp_z_t
            self.task_prop_gains[:, 3] = kp_rot_t
            self.task_prop_gains[:, 4] = kp_rot_t
            self.task_prop_gains[:, 5] = kp_rot_t
            self.task_deriv_gains = 2.0 * torch.sqrt(self.task_prop_gains)
            grip_cmd = 0.0 if gripper_pos_override is None else gripper_pos_override

            for _ in range(self.cfg.decimation):
                self._fixed_asset.write_root_pose_to_sim(self.hole_pin_pose)
                self._fixed_asset.write_root_velocity_to_sim(torch.zeros((N, 6), device=self.device))
                self.generate_ctrl_signals(
                    ctrl_target_fingertip_midpoint_pos=target_pos_local,
                    ctrl_target_fingertip_midpoint_quat=target_quat,
                    ctrl_target_gripper_dof_pos=grip_cmd,
                )
                self._robot.write_data_to_sim()
                self.sim.step(render=False)
                self.scene.update(dt=self.physics_dt)
                self._compute_intermediate_values(dt=self.physics_dt)

    env = PegPureVisionVecEnv(cfg=cfg)
    env.reset()
    return env
