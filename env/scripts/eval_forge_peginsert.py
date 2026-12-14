"""Closed-loop evaluation harness for ForceVLA on IsaacLab Forge PegInsert.

Launch via run_python.sh so Isaac Sim 5.1.0, IsaacLab 2.3.2, and the venv PyTorch are wired cleanly:

    bash env/scripts/run_python.sh env/scripts/eval_forge_peginsert.py \
        --checkpoint "$TEACHER_CKPT_DIR" \
        --headless --num_envs 4 --start_seeds 3 --start_seed_base 9100 \
        --summary_path ./eval_summary.json
"""

import argparse
import json
import math
import os
import pathlib
import random
import sys

from isaaclab.app import AppLauncher

# CLI must be parsed and AppLauncher started before importing IsaacLab tasks or PyTorch models.
parser = argparse.ArgumentParser(description="Evaluate a ForceVLA PyTorch policy on Forge PegInsert.")
parser.add_argument(
    "--task",
    type=str,
    default="Isaac-Forge-PegInsert-Camera-Direct-v0",
    help="Registered Forge camera-enabled Gym task ID.",
)
parser.add_argument(
    "--checkpoint",
    type=str,
    required=True,
    help="Checkpoint directory containing model.safetensors and assets/forge_peg_insert_wrench/norm_stats.json.",
)
parser.add_argument(
    "--config_name",
    type=str,
    default="forcevla_forge_lora_concat_stage2_wrench",
    help="OpenPI config name matching the checkpoint's fusion architecture and norm stats.",
)
parser.add_argument(
    "--force_wrapper",
    type=str,
    default="wrench",
    choices=["wrench", "legacy"],
    help="6-DOF wrench convention ('wrench': state[7:13], ft_force=0.25, ft_torque=0.18) or 'legacy'.",
)
parser.add_argument(
    "--camera_profile",
    type=str,
    default="left_gap",
    choices=["original", "left_gap", "right_gap", "side_gap"],
    help="Camera extrinsics profile (default 'left_gap').",
)
parser.add_argument("--reset-renders", type=int, default=24,
                    help="RTX renders after each reset before reading the first RGB observation (0 reproduces the legacy setting).")
parser.add_argument("--num_envs", type=int, default=4, help="Parallel simulation environments per round.")
parser.add_argument("--num_episodes", type=int, default=12, help="Total episodes (ignored when --start_seeds is set).")
parser.add_argument("--action_horizon", type=int, default=5, help="Executed actions per policy inference call.")
parser.add_argument("--denoise_steps", type=int, default=5, help="Euler flow-matching denoising steps.")
parser.add_argument("--num_steps", type=int, default=200, help="Episode step budget at 15 Hz control frequency.")
parser.add_argument("--prompt", type=str, default="insert peg into socket", help="Task prompt.")
parser.add_argument("--policy_device", type=str, default=None, help="Optional separate CUDA device for the policy.")
parser.add_argument("--noise_mode", choices=["global", "fixed", "random"], default="fixed")
parser.add_argument("--noise_seed", type=int, default=84123)
parser.add_argument("--start_seeds", type=int, default=None, help="Number of deterministic reset-seed groups.")
parser.add_argument("--start_seed_base", type=int, default=9100)
parser.add_argument("--repeats", type=int, default=1, help="Repeats per start seed group.")
parser.add_argument("--env_step_seed", choices=["vary", "fixed"], default="fixed")
parser.add_argument("--video_dir", type=str, default=None, help="Optional directory to save side-by-side MP4 videos.")
parser.add_argument("--max_videos", type=int, default=2, help="Max success/failure videos each when --video_dir is set.")
parser.add_argument("--summary_path", type=str, default=None, help="Optional JSON path for evaluation summary.")
parser.add_argument("--collect-dir", type=pathlib.Path, help="Write policy-visited OPD flow states to a new directory.")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
if args_cli.reset_renders < 0:
    parser.error("--reset-renders must be nonnegative")
if args_cli.collect_dir is not None:
    if args_cli.collect_dir.exists() or args_cli.collect_dir.is_symlink():
        parser.error(f"--collect-dir already exists: {args_cli.collect_dir}")
    if args_cli.denoise_steps < 1:
        parser.error("--denoise_steps must be positive")
    if not 1 <= args_cli.action_horizon <= 50:
        parser.error("--action_horizon must be in 1..50")
args_cli.enable_cameras = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# Imports below must run after AppLauncher initializes Isaac Sim Kit.
import gymnasium as gym
import imageio
import numpy as np
import torch
from scipy.spatial.transform import Rotation

torch._C._jit_override_can_fuse_on_gpu(False)
torch._C._jit_set_texpr_fuser_enabled(False)

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import parse_env_cfg

_SCRIPT_DIR = str(pathlib.Path(__file__).resolve().parent)
_MODEL_SRC = str(pathlib.Path(__file__).resolve().parents[1] / "model_src")
for _p in (_SCRIPT_DIR, _MODEL_SRC):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from openpi.training import config as _config
from policy_runtime import load_torch_policy


_OBS_POS_SLICE = slice(0, 3)
_OBS_QUAT_SLICE = slice(3, 7)
_OBS_FORCE_SLICE = slice(13, 16)
_STATE_DIM = 14


class ForceWrapper:
    name: str = ""
    ft_force_noise: float = 0.0
    ft_torque_noise: float = 0.0

    def build_state(self, obs_policy: np.ndarray, torque: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def apply_to_env_cfg(self, env_cfg) -> None:
        env_cfg.obs_rand.ft_force = self.ft_force_noise
        env_cfg.obs_rand.ft_torque = self.ft_torque_noise


class WrenchForceWrapper(ForceWrapper):
    """6-DOF wrench layout: force at state[7:10], torque at state[10:13], lowered sensor noise."""

    name = "wrench"
    ft_force_noise = 0.25
    ft_torque_noise = 0.18

    def build_state(self, obs_policy: np.ndarray, torque: np.ndarray) -> np.ndarray:
        state = np.zeros(_STATE_DIM, dtype=np.float32)
        state[0:3] = obs_policy[_OBS_POS_SLICE]
        state[3:7] = obs_policy[_OBS_QUAT_SLICE]
        state[7:10] = obs_policy[_OBS_FORCE_SLICE]
        state[10:13] = torque
        return state


class LegacyForceWrapper(ForceWrapper):
    """Legacy 3-channel force layout: force at state[8:11], torque unused, ft_force=1.0."""

    name = "legacy"
    ft_force_noise = 1.0
    ft_torque_noise = 0.0

    def build_state(self, obs_policy: np.ndarray, torque: np.ndarray) -> np.ndarray:
        state = np.zeros(_STATE_DIM, dtype=np.float32)
        state[0:3] = obs_policy[_OBS_POS_SLICE]
        state[3:7] = obs_policy[_OBS_QUAT_SLICE]
        state[8:11] = obs_policy[_OBS_FORCE_SLICE]
        return state


FORCE_WRAPPERS = {w.name: w for w in (WrenchForceWrapper(), LegacyForceWrapper())}

CAMERA_PROFILES = {
    "left_gap": ((0.92, -0.18, 0.25), (0.08, 0.0, 0.035), 0),
    "right_gap": ((0.92, 0.18, 0.25), (0.08, 0.015, 0.035), 0),
    "side_gap": ((0.82, -0.30, 0.16), (0.08, -0.015, 0.035), 0),
}


def apply_camera_profile(env_cfg, profile: str) -> None:
    if profile == "original":
        return
    front_pos, wrist_pos, wrist_deg = CAMERA_PROFILES[profile]
    forward = np.array((0.57, 0.0, 0.04)) - np.array(front_pos)
    forward /= np.linalg.norm(forward)
    left = np.cross((0.0, 0.0, 1.0), forward)
    left /= np.linalg.norm(left)
    up = np.cross(forward, left)
    xyzw = Rotation.from_matrix(np.column_stack((forward, left, up))).as_quat()
    env_cfg.front_camera.offset.pos = front_pos
    env_cfg.front_camera.offset.rot = tuple(xyzw[[3, 0, 1, 2]])

    env_cfg.wrist_camera.offset.pos = wrist_pos
    half = math.radians(wrist_deg) / 2.0
    env_cfg.wrist_camera.offset.rot = (math.cos(half), math.sin(half), 0.0, 0.0)
    if profile.endswith("_gap"):
        forward = np.array((0.0, 0.0, 0.125)) - np.array(wrist_pos)
        forward /= np.linalg.norm(forward)
        right = np.cross(forward, (0.0, -1.0, 0.0))
        right /= np.linalg.norm(right)
        down = np.cross(forward, right)
        q = Rotation.from_matrix(np.column_stack((right, down, forward))).as_quat()
        env_cfg.wrist_camera.offset.rot = tuple(q[[3, 0, 1, 2]])


def obs_to_policy_input(obs: dict, env_idx: int, prompt: str, torque: np.ndarray, wrapper: ForceWrapper) -> dict:
    policy_obs = obs["policy"][env_idx].cpu().numpy()
    front_rgb = (obs["front_rgb"][env_idx].cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
    wrist_rgb = (obs["wrist_rgb"][env_idx].cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
    return {
        "state": wrapper.build_state(policy_obs, torque),
        "image": front_rgb,
        "wrist_image": wrist_rgb,
        "prompt": prompt,
    }


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def save_video(frames: list[np.ndarray], path: str, fps: int = 10) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with imageio.get_writer(path, fps=fps, codec="libx264", quality=7) as writer:
        for frame in frames:
            writer.append_data(frame)


def main() -> None:
    sim_device = args_cli.device if args_cli.device else "cuda:0"
    policy_device = args_cli.policy_device or sim_device

    train_config = _config.get_config(args_cli.config_name)
    policy = load_torch_policy(
        train_config,
        args_cli.checkpoint,
        policy_device,
        denoise_steps=args_cli.denoise_steps,
    )

    policy_gen = None
    if args_cli.noise_mode != "global":
        policy_gen = torch.Generator(device=policy_device)
        policy.generator = policy_gen

    total_episodes = args_cli.num_episodes
    if args_cli.start_seeds is not None:
        total_episodes = args_cli.start_seeds * args_cli.repeats * args_cli.num_envs

    writer = None
    query_id = 0
    if args_cli.collect_dir is not None:
        from opd_data import CaptureWriter, capture_pruning_manifest, file_sha256, tokenizer_path

        checkpoint = pathlib.Path(args_cli.checkpoint).resolve()
        metadata = {
            key: getattr(args_cli, key)
            for key in (
                "config_name", "task", "force_wrapper", "camera_profile", "prompt", "num_envs",
                "action_horizon", "denoise_steps", "num_steps", "start_seeds", "start_seed_base",
                "repeats", "env_step_seed", "noise_mode", "noise_seed", "reset_renders",
            )
        }
        weights_sha256 = file_sha256(checkpoint / "model.safetensors")
        metadata.update(
            checkpoint=str(checkpoint),
            student_weights_sha256=weights_sha256,
            pruning_manifest=capture_pruning_manifest(checkpoint, policy, weights_sha256),
            norm_stats_sha256=file_sha256(policy.norm_stats_path),
            tokenizer_sha256=file_sha256(tokenizer_path()),
            num_episodes=total_episodes,
            sim_device=sim_device,
            policy_device=policy_device,
            camera_resolution=[224, 224],
        )
        writer = CaptureWriter(args_cli.collect_dir, denoise_steps=args_cli.denoise_steps, metadata=metadata)

    wrapper = FORCE_WRAPPERS[args_cli.force_wrapper]
    env_cfg = parse_env_cfg(args_cli.task, device=sim_device, num_envs=args_cli.num_envs)
    wrapper.apply_to_env_cfg(env_cfg)

    if args_cli.num_steps is not None:
        step_dt = env_cfg.decimation * env_cfg.sim.dt
        # IsaacLab increments the counter before Factory checks max_episode_length - 1.
        env_cfg.episode_length_s = (args_cli.num_steps + 0.5) * step_dt

    # Reset physics can move the arm with rendering disabled. Refresh both camera streams before inference.
    env_cfg.num_rerenders_on_reset = args_cli.reset_renders
    apply_camera_profile(env_cfg, args_cli.camera_profile)
    env_cfg.front_camera.width = env_cfg.front_camera.height = 224
    env_cfg.wrist_camera.width = env_cfg.wrist_camera.height = 224
    env_cfg.sim.render.antialiasing_mode = "Off"
    env_cfg.seed = args_cli.start_seed_base
    seed_all(args_cli.start_seed_base)

    env = gym.make(args_cli.task, cfg=env_cfg)
    if not hasattr(env.unwrapped, "_wrist_camera") or env.unwrapped._wrist_camera is None:
        raise RuntimeError(f"Task '{args_cli.task}' has no cameras. Apply the IsaacLab overlay first.")

    num_envs = env.unwrapped.num_envs
    num_rounds = (total_episodes + num_envs - 1) // num_envs
    results: list[bool] = []
    episode_steps: list[int] = []
    success_vids = 0
    fail_vids = 0

    for rnd in range(num_rounds):
        ep_base = rnd * num_envs
        n_this_round = min(num_envs, total_episodes - ep_base)
        group, rep_i = (0, rnd)
        if args_cli.start_seeds is not None:
            group, rep_i = divmod(rnd, args_cli.repeats)
            seed_all(args_cli.start_seed_base + group)

        obs, _ = env.reset()

        if args_cli.start_seeds is not None:
            step_rep = rep_i if args_cli.env_step_seed == "vary" else 0
            seed_all(args_cli.start_seed_base * 7919 + group * 1000 + step_rep + 1)
        if policy_gen is not None:
            noise_rep = rep_i if args_cli.noise_mode == "random" else 0
            policy_gen.manual_seed(args_cli.noise_seed + group * 1000 + noise_rep)

        chunks = None
        cur_step_in_chunk = 0
        record = bool(args_cli.video_dir) and (success_vids < args_cli.max_videos or fail_vids < args_cli.max_videos)
        frames = [] if record else None

        step = 0
        done = False
        while not done:
            torque_np = env.unwrapped.noisy_torque.cpu().numpy()
            obs_list = [
                obs_to_policy_input(obs, env_idx=i, prompt=args_cli.prompt, torque=torque_np[i], wrapper=wrapper)
                for i in range(num_envs)
            ]

            if frames is not None:
                frames.append(np.concatenate([obs_list[0]["image"], obs_list[0]["wrist_image"]], axis=1))

            if chunks is None:
                capture_step = query_id % args_cli.denoise_steps if writer is not None else None
                action_dicts = policy.infer_batch(obs_list, capture_step=capture_step)
                chunks = np.stack([np.asarray(d["actions"], dtype=np.float32) for d in action_dicts])
                if not np.isfinite(chunks).all():
                    raise RuntimeError("Policy produced non-finite actions.")
                if writer is not None:
                    for i in range(n_this_round):
                        writer.append(
                            obs_list[i], action_dicts[i]["x_t"], action_dicts[i]["t"],
                            query_id=query_id, episode_id=ep_base + i, env_id=i, step=step,
                        )
                    query_id += 1
                cur_step_in_chunk = 0

            action = torch.from_numpy(chunks[:, cur_step_in_chunk]).to(sim_device)
            cur_step_in_chunk += 1
            if cur_step_in_chunk >= args_cli.action_horizon:
                chunks = None

            obs, _reward, terminated, truncated, info = env.step(action)
            done = bool(terminated[0]) or bool(truncated[0])
            step += 1

        ep_succeeded_vec = info.get("ep_succeeded_vec")
        if ep_succeeded_vec is not None:
            round_success = [bool(ep_succeeded_vec[i].item()) for i in range(n_this_round)]
        else:
            round_success = [bool(terminated[i]) and not bool(truncated[i]) for i in range(n_this_round)]

        episode_steps.extend([step] * n_this_round)
        results.extend(round_success)
        sr = sum(results) / len(results)
        flags = " ".join("S" if s else "." for s in round_success)
        print(
            f"[eval] round {rnd + 1}/{num_rounds} (steps={step}) [{flags}] "
            f"running SR={sr:.1%} ({sum(results)}/{len(results)})",
            flush=True,
        )

        if frames is not None and args_cli.video_dir:
            if round_success[0] and success_vids < args_cli.max_videos:
                save_video(frames, os.path.join(args_cli.video_dir, "success", f"ep{ep_base:04d}.mp4"))
                success_vids += 1
            elif not round_success[0] and fail_vids < args_cli.max_videos:
                save_video(frames, os.path.join(args_cli.video_dir, "fail", f"ep{ep_base:04d}.mp4"))
                fail_vids += 1

    env.close()
    if writer is not None:
        writer.finish()

    success_rate = sum(results) / len(results) if results else 0.0
    print(f"[eval] Done: {sum(results)}/{len(results)} = {success_rate:.1%}", flush=True)

    if args_cli.summary_path:
        times = policy.model_times_ms[3:] if len(policy.model_times_ms) > 3 else policy.model_times_ms
        summary = {
            "episodes": len(results),
            "successes": int(sum(results)),
            "success_rate": success_rate,
            "results": [bool(x) for x in results],
            "episode_steps": episode_steps,
            "start_seeds": args_cli.start_seeds,
            "repeats": args_cli.repeats,
            "env_step_seed": args_cli.env_step_seed,
            "task": args_cli.task,
            "camera_profile": args_cli.camera_profile,
            "force_wrapper": args_cli.force_wrapper,
            "config_name": args_cli.config_name,
            "checkpoint": args_cli.checkpoint,
            "num_envs": num_envs,
            "action_horizon": args_cli.action_horizon,
            "denoise_steps": args_cli.denoise_steps,
            "num_steps": args_cli.num_steps,
            "start_seed_base": args_cli.start_seed_base,
            "noise_mode": args_cli.noise_mode,
            "noise_seed": args_cli.noise_seed,
            "camera_resolution": [224, 224],
            "reset_renders": args_cli.reset_renders,
            "batch_model_latency_ms": {
                "median": float(np.median(times)) if times else None,
                "p95": float(np.percentile(times, 95)) if times else None,
                "samples": len(times),
            },
            "max_allocated_gib": torch.cuda.max_memory_allocated() / (1024**3) if torch.cuda.is_available() else 0.0,
            "max_reserved_gib": torch.cuda.max_memory_reserved() / (1024**3) if torch.cuda.is_available() else 0.0,
        }
        out_path = pathlib.Path(args_cli.summary_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
