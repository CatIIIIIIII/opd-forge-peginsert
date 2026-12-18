"""Desensitized environment & interface reference for IsaacLab Forge PegInsert (Current Setting).

Shows the minimal modifications applied on top of upstream IsaacLab 2.3.2
(Isaac-Forge-PegInsert-Direct-v0) to construct the full-workspace,
pure-vision, 3D noisy-anchor Peg-in-Hole setup:
  1. Dual 224x224 TiledCamera configuration (left_gap front + wrist, unchanged)
  2. Full 0.40 x 0.84 m workspace + Common Home reset + 3D coarse anchor noise (eval: 2.5 mm XY + Z +-1.0 mm)
  3. 8-dim pure-vision proprioceptive + progress state assembly (ZERO force/torque)
  4. Live-EE query-anchored 7-dim action codec + per-horizon-step (50, 7) isotropic-XY normalization
  5. 400-step episode horizon & fixed OSC impedance gains (720, 700, 55)
"""

import numpy as np
from scipy.spatial.transform import Rotation


# ---------------------------------------------------------------------------
# 1. Camera intrinsics & extrinsics (unchanged standard 224x224 RGB)
# ---------------------------------------------------------------------------
CAMERA_RESOLUTION = (224, 224)
PINHOLE_PARAMS = {
    "focal_length": 24.0,
    "focus_distance": 400.0,
    "horizontal_aperture": 20.955,
}
WRIST_CLIPPING_RANGE = (0.01, 2.0)
FRONT_CLIPPING_RANGE = (0.01, 4.0)

# Full-table workspace bounds (robot-base frame, meters)
WORKSPACE_X_RANGE = (0.28, 0.68)   # 0.40 m
WORKSPACE_Y_RANGE = (-0.42, 0.42)  # 0.84 m

# Control & interface constants
EPISODE_STEPS = 400
PROGRESS_STEPS = 340.0
ACTION_HORIZON = 50
EXEC_STEPS = 5
DENOISE_STEPS = 5
FIXED_OSC_GAINS = (720.0, 700.0, 55.0)  # (xy, z, rot)
TASK_PROMPT = "insert the peg into the hole"

# Per-horizon-step normalization floors
STATE_STD_FLOOR = 1e-2
ACTION_POS_STD_FLOOR = 1e-3
ACTION_ROT_STD_FLOOR = 1e-2
ACTION_GRIP_STD_FLOOR = 1e-2


def compute_camera_extrinsics():
    """Return (front_pos, front_quat_wxyz, wrist_pos, wrist_quat_wxyz) for left_gap + wrist."""
    # Front camera (left_gap) in world frame, looking toward (0.57, 0.0, 0.04)
    front_pos = (0.92, -0.18, 0.25)
    fwd = np.array((0.57, 0.0, 0.04)) - np.array(front_pos)
    fwd /= np.linalg.norm(fwd)
    left = np.cross((0.0, 0.0, 1.0), fwd)
    left /= np.linalg.norm(left)
    up = np.cross(fwd, left)
    front_xyzw = Rotation.from_matrix(np.column_stack((fwd, left, up))).as_quat()
    front_wxyz = tuple(front_xyzw[[3, 0, 1, 2]])

    # Wrist camera in panda_hand frame (ROS convention), looking toward (0.0, 0.0, 0.125)
    wrist_pos = (0.08, 0.0, 0.035)
    w_fwd = np.array((0.0, 0.0, 0.125)) - np.array(wrist_pos)
    w_fwd /= np.linalg.norm(w_fwd)
    w_right = np.cross(w_fwd, (0.0, -1.0, 0.0))
    w_right /= np.linalg.norm(w_right)
    w_down = np.cross(w_fwd, w_right)
    wrist_xyzw = Rotation.from_matrix(np.column_stack((w_right, w_down, w_fwd))).as_quat()
    wrist_wxyz = tuple(wrist_xyzw[[3, 0, 1, 2]])

    return front_pos, front_wxyz, wrist_pos, wrist_wxyz


# ---------------------------------------------------------------------------
# 2. 3D coarse anchor noise (anti-leakage simulation of upstream 3D/6D pose)
# ---------------------------------------------------------------------------
# Evaluation noisy-anchor setting (~2x the earlier sigma = 1.0 mm Gaussian
# default whose mean radial XY error is ~1.25 mm and mean |Z| is ~0.80 mm):
EVAL_NOISE_XY_MM = 2.5
EVAL_NOISE_Z_MM = 1.0


def sample_train_anchor_noise_3d(rng: np.random.Generator) -> np.ndarray:
    """Training noise: 15% clean + 85% XY uniform disk R <= 6.0mm, Z uniform [-3.0, +3.0]mm."""
    if rng.random() < 0.15:
        return np.zeros(3, dtype=np.float32)
    ang = rng.uniform(0.0, 2.0 * np.pi)
    rad = 0.006 * np.sqrt(rng.random())
    ez = rng.uniform(-0.003, 0.003)
    return np.array([rad * np.cos(ang), rad * np.sin(ang), ez], dtype=np.float32)


def sample_eval_anchor_noise_3d(
    rng: np.random.Generator,
    noise_xy_mm: float = EVAL_NOISE_XY_MM,
    noise_z_mm: float = EVAL_NOISE_Z_MM,
) -> np.ndarray:
    """Fixed-radius 3D evaluation perturbation (default: 2.5 mm XY + Z +-1.0 mm)."""
    out = np.zeros(3, dtype=np.float32)
    if noise_xy_mm > 0.0:
        ang = rng.uniform(0.0, 2.0 * np.pi)
        rad = noise_xy_mm / 1000.0
        out[0] = rad * np.cos(ang)
        out[1] = rad * np.sin(ang)
    if noise_z_mm > 0.0:
        out[2] = float(rng.choice([-1.0, 1.0])) * (noise_z_mm / 1000.0)
    return out


# ---------------------------------------------------------------------------
# 3. 8-dim pure-vision proprioceptive + progress state (ZERO force/torque)
# ---------------------------------------------------------------------------
def build_state_8d(pose_7d: np.ndarray, mouth_noisy_3d: np.ndarray, step: int) -> np.ndarray:
    """Assemble 8D state: [p_ee - mouth_noisy (3), hemisphere-aligned q_ee (4), progress (1)]."""
    q = pose_7d[..., 3:7].astype(np.float32).copy()
    q *= np.where(q[..., 1:2] < 0.0, -1.0, 1.0).astype(np.float32)
    prog = np.broadcast_to(
        np.minimum(np.asarray(step, dtype=np.float32) / PROGRESS_STEPS, 1.0),
        pose_7d.shape[:-1],
    )
    return np.concatenate(
        (pose_7d[..., :3].astype(np.float32) - mouth_noisy_3d.astype(np.float32), q, prog[..., None]),
        axis=-1,
    ).astype(np.float32)


def build_policy_observation(
    pose_7d: np.ndarray,
    mouth_noisy_3d: np.ndarray,
    step: int,
    front_rgb_u8: np.ndarray,
    wrist_rgb_u8: np.ndarray,
    *,
    prompt: str = TASK_PROMPT,
) -> dict:
    """Assemble pure-vision policy input (no force/torque channels)."""
    state = build_state_8d(pose_7d, mouth_noisy_3d, step)
    return {
        "state": state,
        "image": front_rgb_u8,
        "wrist_image": wrist_rgb_u8,
        "prompt": prompt,
    }


# ---------------------------------------------------------------------------
# 4. Live-EE query-anchored 7D action codec & per-horizon-step normalization
# ---------------------------------------------------------------------------
def _rot_from_wxyz(q_wxyz: np.ndarray) -> Rotation:
    q = np.asarray(q_wxyz, dtype=np.float64).reshape(-1, 4)
    return Rotation.from_quat(q[:, [1, 2, 3, 0]])


def _wxyz_from_rot(rot: Rotation, shape: tuple) -> np.ndarray:
    xyzw = rot.as_quat()
    wxyz = np.column_stack((xyzw[:, 3], xyzw[:, 0], xyzw[:, 1], xyzw[:, 2]))
    return wxyz.reshape(*shape, 4).astype(np.float32)


def encode_targets_live_ee(pose_7d: np.ndarray, targets_h8: np.ndarray) -> np.ndarray:
    """Encode (H, 8) world/base targets [p(3), q_wxyz(4), grip(1)] relative to live EE pose_7d."""
    anchor = np.broadcast_to(pose_7d, (*targets_h8.shape[:-1], 7))
    dp = targets_h8[..., :3] - anchor[..., :3]
    rotvec = (_rot_from_wxyz(targets_h8[..., 3:7]) * _rot_from_wxyz(anchor[..., 3:7]).inv()).as_rotvec()
    return np.concatenate(
        (dp, rotvec.reshape(*targets_h8.shape[:-1], 3), targets_h8[..., 7:8]),
        axis=-1,
    ).astype(np.float32)


def decode_targets_live_ee(pose_7d: np.ndarray, actions_h7: np.ndarray) -> np.ndarray:
    """Exact inverse of encode_targets_live_ee -> (H, 8) [p(3), q_wxyz(4), grip(1)]."""
    anchor = np.broadcast_to(pose_7d, (*actions_h7.shape[:-1], 7))
    r = Rotation.from_rotvec(actions_h7[..., 3:6].reshape(-1, 3)) * _rot_from_wxyz(anchor[..., 3:7])
    return np.concatenate(
        (anchor[..., :3] + actions_h7[..., :3], _wxyz_from_rot(r, actions_h7.shape[:-1]), actions_h7[..., 6:7]),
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


# ---------------------------------------------------------------------------
# 5. Apply runtime overrides to ForgeEnvCfg before gym.make(...)
# ---------------------------------------------------------------------------
def configure_env_cfg(env_cfg, num_steps: int = EPISODE_STEPS):
    """Apply left_gap + wrist camera extrinsics, rendering, and 400-step horizon overrides."""
    step_dt = env_cfg.decimation * env_cfg.sim.dt  # 8 * (1/120) = 1/15 s
    env_cfg.episode_length_s = (num_steps - 0.5) * step_dt

    front_pos, front_rot, wrist_pos, wrist_rot = compute_camera_extrinsics()
    env_cfg.front_camera.offset.pos = front_pos
    env_cfg.front_camera.offset.rot = front_rot
    env_cfg.wrist_camera.offset.pos = wrist_pos
    env_cfg.wrist_camera.offset.rot = wrist_rot
    env_cfg.front_camera.width, env_cfg.front_camera.height = CAMERA_RESOLUTION
    env_cfg.wrist_camera.width, env_cfg.wrist_camera.height = CAMERA_RESOLUTION
    env_cfg.sim.render.antialiasing_mode = "Off"
    return env_cfg
