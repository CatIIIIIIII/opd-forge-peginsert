"""Desensitized environment customization reference for IsaacLab Forge PegInsert.

Shows the four minimal modifications applied on top of upstream IsaacLab 2.3.2
(Isaac-Forge-PegInsert-Direct-v0) to construct the vision + 6-DOF wrench setup:
  1. Dual 224x224 TiledCamera configuration (front + wrist)
  2. Evaluation/distillation camera extrinsics helper
  3. 6-DOF wrench exposure with calibrated observation noise and 14-dim state assembly
  4. Episode horizon override (200 steps)
"""

import numpy as np
from scipy.spatial.transform import Rotation


# ---------------------------------------------------------------------------
# 1. Camera intrinsics & default config template (TiledCameraCfg parameters)
# ---------------------------------------------------------------------------
CAMERA_RESOLUTION = (224, 224)
PINHOLE_PARAMS = {
    "focal_length": 24.0,
    "focus_distance": 400.0,
    "horizontal_aperture": 20.955,
}
WRIST_CLIPPING_RANGE = (0.01, 2.0)
FRONT_CLIPPING_RANGE = (0.01, 4.0)

# In camera-enabled ForgeEnvCfg.__post_init__:
#   self.sim.render_interval = self.decimation
#   self.scene.clone_in_fabric = False
#
# In ForgeEnv._setup_scene (before cloning envs):
#   self._wrist_camera = TiledCamera(self.cfg.wrist_camera)
#   self._front_camera = TiledCamera(self.cfg.front_camera)
#   self.scene.sensors["wrist_camera"] = self._wrist_camera
#   self.scene.sensors["front_camera"] = self._front_camera
#
# In ForgeEnv._get_observations:
#   result["wrist_rgb"] = self._wrist_camera.data.output["rgb"].float() / 255.0
#   result["front_rgb"] = self._front_camera.data.output["rgb"].float() / 255.0


# ---------------------------------------------------------------------------
# 2. Evaluation / distillation camera extrinsics
# ---------------------------------------------------------------------------
def compute_camera_extrinsics():
    """Return (front_pos, front_quat_wxyz, wrist_pos, wrist_quat_wxyz)."""
    # Front camera in world frame, looking toward workspace center (0.57, 0.0, 0.04)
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
# 3. 6-DOF wrench noise & 14-dim proprioceptive + wrench state assembly
# ---------------------------------------------------------------------------
FT_FORCE_NOISE_STD = 0.25   # lowered from upstream default 1.0
FT_TORQUE_NOISE_STD = 0.18  # applied to smoothed torque channels [:, 3:6]

# Inside ForgeEnv._compute_intermediate_values:
#   torque_noise = torch.randn((self.num_envs, 3), dtype=torch.float32, device=self.device)
#   self.noisy_torque = self.force_sensor_smooth[:, 3:6] + torque_noise * self.cfg.obs_rand.ft_torque


def build_policy_observation(obs: dict, env_idx: int, noisy_torque: np.ndarray,
                             prompt: str = "insert peg into socket") -> dict:
    """Assemble multimodal policy input from environment observation dict."""
    policy_obs = obs["policy"][env_idx].cpu().numpy()
    state = np.zeros(14, dtype=np.float32)
    state[0:3] = policy_obs[0:3]     # fingertip_pos_rel_fixed
    state[3:7] = policy_obs[3:7]     # fingertip_quat
    state[7:10] = policy_obs[13:16]  # noisy 3-axis force
    state[10:13] = noisy_torque      # noisy 3-axis torque
    # state[13] remains 0.0

    front_rgb = (obs["front_rgb"][env_idx].cpu().numpy() * 255).clip(0, 255).astype(np.uint8)
    wrist_rgb = (obs["wrist_rgb"][env_idx].cpu().numpy() * 255).clip(0, 255).astype(np.uint8)
    return {
        "state": state,
        "image": front_rgb,
        "wrist_image": wrist_rgb,
        "prompt": prompt,
    }


# ---------------------------------------------------------------------------
# 4. Apply runtime overrides to ForgeEnvCfg before gym.make(...)
# ---------------------------------------------------------------------------
def configure_env_cfg(env_cfg, num_steps: int = 200):
    """Apply camera extrinsics, wrench noise, rendering, and horizon overrides."""
    env_cfg.obs_rand.ft_force = FT_FORCE_NOISE_STD
    env_cfg.obs_rand.ft_torque = FT_TORQUE_NOISE_STD

    step_dt = env_cfg.decimation * env_cfg.sim.dt  # 8 * (1/120) = 1/15 s
    # Factory terminates at max_episode_length - 1 after the counter is incremented.
    env_cfg.episode_length_s = (num_steps + 0.5) * step_dt

    front_pos, front_rot, wrist_pos, wrist_rot = compute_camera_extrinsics()
    env_cfg.front_camera.offset.pos = front_pos
    env_cfg.front_camera.offset.rot = front_rot
    env_cfg.wrist_camera.offset.pos = wrist_pos
    env_cfg.wrist_camera.offset.rot = wrist_rot
    env_cfg.front_camera.width, env_cfg.front_camera.height = CAMERA_RESOLUTION
    env_cfg.wrist_camera.width, env_cfg.wrist_camera.height = CAMERA_RESOLUTION
    env_cfg.sim.render.antialiasing_mode = "Off"
    return env_cfg
