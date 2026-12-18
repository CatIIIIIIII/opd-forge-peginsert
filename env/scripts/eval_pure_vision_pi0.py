"""Closed-loop pure-vision evaluation for the standalone merged PI0Pytorch checkpoint.

Evaluates the public ModelScope checkpoint (`nwang227/forcevla-forge-peginsert-teacher`,
containing `model.safetensors`, `config.json`, `norm_stats.json`) on the full 0.40 x 0.84 m
Common-Home Peg-in-Hole benchmark with 3D coarse anchor noise (default: 2.5 mm XY + Z +-1.0 mm).

Usage:
    bash scripts/run_python.sh scripts/eval_pure_vision_pi0.py \
        --checkpoint "$TEACHER_CKPT_DIR" \
        --num-envs 16 \
        --noise-xy-mm 2.5 --noise-z-mm 1.0 \
        --out-json ./eval_out/pure_vision_2p5mm.json
"""

from __future__ import annotations

import argparse
from io import BytesIO
import json
import math
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np

_MODEL_SRC = str(Path(__file__).resolve().parents[1] / "model_src")
if _MODEL_SRC not in sys.path:
    sys.path.insert(0, _MODEL_SRC)

from pure_vision_common import (
    ACTION_HORIZON,
    DENOISE_STEPS,
    EPISODE_STEPS,
    EVAL_NOISE_XY_MM,
    EVAL_NOISE_Z_MM,
    EXEC_STEPS,
    FIXED_OSC_GAINS,
    PROMPT,
    VIEW_KEYS,
    PerStepRelativeStats,
    build_state_8d,
    build_workspace_cases,
    capture_dual_rgb,
    create_pure_vision_env,
    decode_targets_live_ee,
    load_cases,
    measure_true_mouth_base,
    robot_snapshot,
    rot_from_wxyz,
    sample_eval_anchor_noise_3d,
    wxyz_from_rot,
)


def _resolve_tokenizer(explicit_path: Path | None) -> Path:
    if explicit_path is not None:
        if not explicit_path.is_file():
            raise FileNotFoundError(f"Tokenizer not found: {explicit_path}")
        return explicit_path
    data_home = Path(os.environ.get("OPENPI_DATA_HOME", Path.home() / ".cache" / "openpi"))
    candidate = data_home / "big_vision" / "paligemma_tokenizer.model"
    if candidate.is_file():
        return candidate
    raise FileNotFoundError(
        f"PaliGemma tokenizer not found at {candidate}. "
        "Run download_teacher.py --prefetch_tokenizer or pass --tokenizer <path>."
    )


class StandalonePureVisionPI0:
    """Direct loader for the standalone merged PI0Pytorch checkpoint (zero force inputs)."""

    def __init__(
        self,
        checkpoint_dir: Path,
        tokenizer_path: Path,
        device: str,
        *,
        denoise_steps: int = DENOISE_STEPS,
    ) -> None:
        import sentencepiece as spm
        import torch
        from safetensors.torch import load_file
        from openpi.models_pytorch import preprocessing_pytorch as prep
        from openpi.models_pytorch.pi0_pytorch import PI0Pytorch

        self._torch = torch
        self._prep = prep
        self.device = torch.device(device)
        self.denoise_steps = denoise_steps

        ckpt_dir = Path(checkpoint_dir)
        cfg_data = json.loads((ckpt_dir / "config.json").read_text(encoding="utf-8"))
        self.prompt = str(cfg_data.get("prompt", PROMPT))
        self.stats = PerStepRelativeStats(ckpt_dir / "norm_stats.json")

        # Tokenize prompt identically to PaliGemma training convention
        tok = spm.SentencePieceProcessor(model_file=str(tokenizer_path))
        ids = tok.encode(self.prompt, add_bos=True) + tok.encode("\n")
        max_len = int(cfg_data.get("max_token_len", 48))
        self.token_mask = torch.arange(max_len, device=self.device) < len(ids)
        self.token_ids = torch.tensor(ids + [0] * (max_len - len(ids)), dtype=torch.long, device=self.device)

        class _TwoViewPI0(PI0Pytorch):
            def _preprocess_observation(self_m, observation, *, train=True):
                o = prep.preprocess_observation_pytorch(observation, train=False, image_keys=VIEW_KEYS)
                return (
                    list(o.images.values()),
                    list(o.image_masks.values()),
                    o.tokenized_prompt,
                    o.tokenized_prompt_mask,
                    o.state,
                )

        model_cfg = SimpleNamespace(
            pi05=bool(cfg_data.get("pi05", False)),
            paligemma_variant=str(cfg_data.get("paligemma_variant", "gemma_2b")),
            action_expert_variant=str(cfg_data.get("action_expert_variant", "gemma_300m")),
            transformer_depth=int(cfg_data.get("transformer_depth", 18)),
            dtype=str(cfg_data.get("dtype", "bfloat16")),
            action_dim=int(cfg_data.get("action_dim", 32)),
            action_horizon=int(cfg_data.get("action_horizon", ACTION_HORIZON)),
            max_token_len=max_len,
            pytorch_compile_mode=None,
        )
        self.model = _TwoViewPI0(model_cfg)
        state_dict = load_file(str(ckpt_dir / "model.safetensors"), device="cpu")
        embed_k = "paligemma_with_expert.paligemma.model.language_model.embed_tokens.weight"
        head_k = "paligemma_with_expert.paligemma.lm_head.weight"
        if embed_k not in state_dict and head_k in state_dict:
            state_dict[embed_k] = state_dict[head_k]
        self.model.load_state_dict(state_dict, strict=True)
        del state_dict
        self.model.to(self.device).eval().requires_grad_(False)
        self.generator: Any = None

    @staticmethod
    def _jpeg_roundtrip_chw(img_u8_hwc: np.ndarray) -> np.ndarray:
        from PIL import Image

        buf = BytesIO()
        Image.fromarray(img_u8_hwc).save(buf, format="JPEG", quality=90, subsampling=0)
        buf.seek(0)
        with Image.open(buf) as im:
            return np.array(im).transpose(2, 0, 1).copy()

    def infer_batch(self, state_8d: np.ndarray, front_u8: np.ndarray, wrist_u8: np.ndarray) -> np.ndarray:
        torch = self._torch
        b = len(state_8d)
        top = torch.from_numpy(np.stack([self._jpeg_roundtrip_chw(x) for x in front_u8])).to(self.device)
        wrist = torch.from_numpy(np.stack([self._jpeg_roundtrip_chw(x) for x in wrist_u8])).to(self.device)
        state = torch.from_numpy(self.stats.encode_state(state_8d)).to(self.device)

        present = torch.ones(b, dtype=torch.bool, device=self.device)
        obs = SimpleNamespace(
            images={
                VIEW_KEYS[0]: top.float().mul_(2.0 / 255.0).sub_(1.0),
                VIEW_KEYS[1]: wrist.float().mul_(2.0 / 255.0).sub_(1.0),
            },
            image_masks={VIEW_KEYS[0]: present, VIEW_KEYS[1]: present},
            state=state,
            tokenized_prompt=self.token_ids.expand(b, -1),
            tokenized_prompt_mask=self.token_mask.expand(b, -1),
            token_ar_mask=None,
            token_loss_mask=None,
        )
        noise = torch.randn((b, ACTION_HORIZON, 32), device=self.device, dtype=torch.float32, generator=self.generator)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            pred = self.model.sample_actions(self.device, obs, noise=noise, num_steps=self.denoise_steps)
        return self.stats.decode_actions(pred.float().cpu().numpy())


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", type=Path, required=True, help="Directory with model.safetensors, config.json, norm_stats.json")
    ap.add_argument("--tokenizer", type=Path, default=None, help="Optional path to paligemma_tokenizer.model")
    ap.add_argument("--case-file", type=Path, default=None, help="Optional test cases JSON (defaults to 64 held-out grid cases)")
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--num-envs", type=int, default=16)
    ap.add_argument("--exec-steps", type=int, default=EXEC_STEPS, choices=(5, 10, 20))
    ap.add_argument("--denoise-steps", type=int, default=DENOISE_STEPS)
    ap.add_argument("--noise-xy-mm", type=float, default=EVAL_NOISE_XY_MM)
    ap.add_argument("--noise-z-mm", type=float, default=EVAL_NOISE_Z_MM)
    ap.add_argument("--seed", type=int, default=20261210, help="Grid seed when --case-file is omitted")
    ap.add_argument("--device", type=str, default="cuda:0")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    if EPISODE_STEPS % args.exec_steps != 0:
        raise SystemExit(f"EPISODE_STEPS ({EPISODE_STEPS}) must be divisible by --exec-steps ({args.exec_steps})")

    tokenizer_path = _resolve_tokenizer(args.tokenizer)
    if args.case_file is not None:
        cases = load_cases(args.case_file)
    else:
        cases = [c for c in build_workspace_cases(seed=args.seed) if c["group"] == "test"]
    print(
        f"[eval-pure-vision] cases={len(cases)} | noise_xy={args.noise_xy_mm}mm | "
        f"noise_z=+-{args.noise_z_mm}mm | exec_steps={args.exec_steps}",
        flush=True,
    )

    from isaaclab.app import AppLauncher

    app = AppLauncher(argparse.Namespace(headless=True, enable_cameras=True, device=args.device)).app
    import torch

    env = create_pure_vision_env(args.device, args.num_envs, enable_cameras=True)
    policy = StandalonePureVisionPI0(args.checkpoint, tokenizer_path, args.device, denoise_steps=args.denoise_steps)
    dev = env.device
    all_results: list[dict] = []
    t_start = time.time()

    gains = [torch.full((env.num_envs,), g, device=dev, dtype=torch.float32) for g in FIXED_OSC_GAINS]
    yaw_zero = torch.zeros(env.num_envs, device=dev, dtype=torch.float32)

    for start in range(0, len(cases), args.num_envs):
        batch = cases[start : start + args.num_envs]
        n_real = len(batch)
        N = env.num_envs
        padded = batch + [batch[-1]] * (N - n_real)

        sock_xyz = np.array([[c["socket_x"], c["socket_y"], c["socket_z"]] for c in padded], dtype=np.float32)
        env.reset_common_home_batch(sock_xyz)

        policy.generator = torch.Generator(device=dev).manual_seed(84123 + batch[0]["case_id"])
        mouth = measure_true_mouth_base(env).copy()
        if args.noise_xy_mm > 0.0 or args.noise_z_mm > 0.0:
            rng = np.random.default_rng(20261216 + batch[0]["case_id"])
            mouth += sample_eval_anchor_noise_3d(rng, N, noise_xy_mm=args.noise_xy_mm, noise_z_mm=args.noise_z_mm)

        streak = torch.zeros((N,), device=dev, dtype=torch.long)
        max_streak = torch.zeros((N,), device=dev, dtype=torch.long)

        for step in range(0, EPISODE_STEPS, args.exec_steps):
            _, pose = robot_snapshot(env)
            state_8d = build_state_8d(pose, mouth, step)
            front, wrist = capture_dual_rgb(env, N)
            actions = policy.infer_batch(state_8d, front, wrist)[:, : args.exec_steps, :]
            targets = decode_targets_live_ee(pose[:, None], actions)

            base_rot = rot_from_wxyz(env._robot.data.root_quat_w.detach().cpu().numpy())
            root_pos = (env._robot.data.root_pos_w - env.scene.env_origins).detach().cpu().numpy()
            for t_step in targets.transpose(1, 0, 2):
                pos_w = torch.as_tensor(base_rot.apply(t_step[:, :3]) + root_pos, device=dev, dtype=torch.float32)
                quat_w = torch.as_tensor(wxyz_from_rot(base_rot * rot_from_wxyz(t_step[:, 3:7]), (N,)), device=dev, dtype=torch.float32)
                grip_t = torch.as_tensor(t_step[:, 7:8], device=dev, dtype=torch.float32)
                env.step_osc_pose_target(
                    pos_w,
                    yaw_zero,
                    *gains,
                    target_quat_override=quat_w,
                    gripper_pos_override=grip_t,
                )
                _, _, _, _, ok = env.geometry()
                streak = torch.where(ok, streak + 1, torch.zeros_like(streak))
                max_streak = torch.maximum(max_streak, streak)

        f_xy, f_zdisp, f_depth, f_tilt, f_ok = env.geometry()
        for k in range(n_real):
            ok = bool(max_streak[k].item() >= 10 and f_ok[k].item())
            all_results.append(
                {
                    **batch[k],
                    "success": ok,
                    "max_streak": int(max_streak[k].item()),
                    "final_xy_mm": round(float(f_xy[k].item() * 1000.0), 3),
                    "final_z_disp_mm": round(float(f_zdisp[k].item() * 1000.0), 3),
                    "final_depth_mm": round(float(f_depth[k].item() * 1000.0), 3),
                    "final_tilt_deg": round(float(math.degrees(f_tilt[k].item())), 2),
                }
            )
        n_ok = sum(r["success"] for r in all_results)
        print(
            f"[eval-pure-vision] done={len(all_results)}/{len(cases)} | cum_ok={n_ok}/{len(all_results)} "
            f"({100.0 * n_ok / len(all_results):.1f}%)",
            flush=True,
        )

    summary = {
        "checkpoint": str(args.checkpoint),
        "noise_xy_mm": args.noise_xy_mm,
        "noise_z_mm": args.noise_z_mm,
        "exec_steps": args.exec_steps,
        "denoise_steps": args.denoise_steps,
        "episode_steps": EPISODE_STEPS,
        "n_cases": len(all_results),
        "n_success": sum(r["success"] for r in all_results),
        "success_rate": round(100.0 * sum(r["success"] for r in all_results) / max(1, len(all_results)), 2),
        "wall_s": round(time.time() - t_start, 1),
        "results": all_results,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[eval-pure-vision] Saved -> {args.out_json} ({summary['n_success']}/{summary['n_cases']} = {summary['success_rate']}%)", flush=True)

    env.close()
    app.close()


if __name__ == "__main__":
    main()
