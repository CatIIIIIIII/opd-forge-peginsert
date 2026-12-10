"""Compare a full-depth export to its teacher with one observation and one noise tensor."""

import argparse
import gc
import json
import os
from pathlib import Path

import numpy as np

from opd_data import FLOW_SHAPE, RGB_SHAPE, file_sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--student", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=84123)
    parser.add_argument("--denoise-steps", type=int, default=5)
    parser.add_argument("--atol", type=float, default=1e-5)
    parser.add_argument("--rtol", type=float, default=1e-5)
    args = parser.parse_args()
    if args.denoise_steps < 1 or any(not np.isfinite(v) or v < 0 for v in (args.atol, args.rtol)):
        parser.error("Expected positive denoise steps and finite nonnegative tolerances")
    manifest = json.loads((args.student / "pruning_manifest.json").read_text(encoding="utf-8"))
    if manifest["keep_layer_indices"] != list(range(18)) or (args.teacher / "pruning_manifest.json").exists():
        parser.error("Expected the original teacher and a student retaining all 18 layers")
    source_hash = manifest.get("teacher_weights_sha256")
    if source_hash and file_sha256(args.teacher / "model.safetensors") != source_hash:
        parser.error("Selected teacher differs from the source in the pruning manifest")

    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    import torch
    from policy_runtime import load_torch_policy, sample_actions_with_noise
    from openpi.training import config

    rng = np.random.default_rng(args.seed)
    obs = dict(image=rng.integers(0, 256, size=RGB_SHAPE, dtype=np.uint8),
               wrist_image=rng.integers(0, 256, size=RGB_SHAPE, dtype=np.uint8),
               state=np.linspace(-0.1, 0.1, 14, dtype=np.float32), prompt="insert peg into socket")
    obs["state"][3:7] = [1, 0, 0, 0]
    obs["state"][13] = 0
    noise = torch.from_numpy(rng.standard_normal((1, *FLOW_SHAPE)).astype(np.float32)).to(args.device)
    cfg = config.get_config("forcevla_forge_lora_concat_stage2_wrench")

    def actions(checkpoint, reference):
        policy = load_torch_policy(cfg, str(checkpoint), args.device, args.denoise_steps)
        _, observation = policy._prepare_batch([obs])
        with torch.no_grad():
            if reference:
                result = policy._model.sample_actions(args.device, observation, noise=noise.clone(),
                                                      num_steps=args.denoise_steps)
            else:
                result = sample_actions_with_noise(policy._model, args.device, observation,
                                                   noise.clone(), args.denoise_steps)
        return result.cpu().float().numpy()

    teacher = actions(args.teacher, reference=True)
    gc.collect()
    student = actions(args.student, reference=False)
    if teacher.shape != (1, *FLOW_SHAPE) or student.shape != teacher.shape:
        raise ValueError(f"Unexpected teacher/student shapes: {teacher.shape}, {student.shape}")
    if not np.isfinite(teacher).all() or not np.isfinite(student).all():
        raise ValueError("A policy produced non-finite actions")
    passed = np.allclose(student, teacher, atol=args.atol, rtol=args.rtol)
    print(json.dumps(dict(teacher=str(args.teacher), student=str(args.student), device=args.device,
                          seed=args.seed, denoise_steps=args.denoise_steps, atol=args.atol, rtol=args.rtol,
                          max_abs_error=float(np.max(np.abs(student - teacher))), passed=bool(passed))))
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
