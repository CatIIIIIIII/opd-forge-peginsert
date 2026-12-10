"""Label stored Forge OPD captures with a frozen 18-layer ForceVLA teacher."""

import argparse
from contextlib import ExitStack
from itertools import islice
import json
import os
from pathlib import Path
import tempfile

import numpy as np

from opd_data import (FLOW_SHAPE, LabelWriter, create_aux_features, file_sha256, finish_aux_features,
                      iter_captures, iter_labeled_batches, load_captures, tokenizer_path)


VERIFY_ATOL = 1e-5


def velocity_features(policy, observations, x_t, t, expert_anchors):
    """Return velocity and action-aligned features from the same KV-cached forward, preserving gradients."""
    import torch
    from policy_runtime import prepare_velocity

    _, obs = policy._prepare_batch(observations)
    step = prepare_velocity(policy._model, obs)
    expert = policy._model.paligemma_with_expert.gemma_expert.model
    hidden = {}

    def tap(index):
        def hook(module, inputs, output):
            hidden[index] = output[0][:, -FLOW_SHAPE[0]:]
        return hook

    with ExitStack() as hooks:
        for index in expert_anchors:
            hooks.enter_context(expert.layers[index].register_forward_hook(tap(index)))
        velocity = step(torch.as_tensor(x_t, device=obs.state.device, dtype=torch.float32),
                        torch.as_tensor(t, device=obs.state.device, dtype=torch.float32)).float()
    features = {"limoe": step.keywords["limoe_contrib"]}
    if expert_anchors:
        features["expert_layers"] = torch.stack([hidden[index] for index in expert_anchors], dim=1)
    return velocity, features


def label_samples(samples, output, *, teacher, predict_velocity, batch_size, feature_policy=None):
    """Stream captures in order and save their complete model-space velocities."""
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    writer = LabelWriter(output, samples=samples, teacher=teacher)
    if feature_policy is not None:
        import torch

        depth = len(feature_policy._model.paligemma_with_expert.gemma_expert.model.layers)
        directory = writer.path / "aux_features"
        arrays = create_aux_features(directory, writer.source["count"], depth)
    captures = iter_captures(samples)
    while batch := list(islice(captures, batch_size)):
        ids, observations, intermediates, times = zip(*batch)
        inputs = list(observations), np.stack(intermediates), np.asarray(times, dtype=np.float32)
        if feature_policy is None:
            velocities = predict_velocity(*inputs)
        else:
            with torch.inference_mode():
                velocity, features = velocity_features(feature_policy, *inputs, range(depth))
                velocities = velocity.cpu().numpy()
                for key, feature in features.items():
                    values = feature.to(device="cpu", dtype=torch.float16).numpy()
                    if values.shape != (len(ids), *arrays[key].shape[1:]) or not np.isfinite(values).all():
                        raise ValueError(f"Invalid FP16 teacher feature {key} at sample {ids[0]}: {values.shape}")
                    arrays[key][ids[0]:ids[-1] + 1] = values
        if velocities.shape != (len(ids), *FLOW_SHAPE):
            raise ValueError(f"Expected one full {FLOW_SHAPE} velocity per sample, got {velocities.shape}")
        for sample_id, velocity in zip(ids, velocities):
            writer.append(sample_id, velocity)
    if feature_policy is not None:
        finish_aux_features(directory, arrays, writer.source, teacher)
    return writer.finish()


def verify_labels(samples, output, *, predict_velocity, batch_size, count):
    """Recompute the first count saved targets using the original inference batch shapes."""
    if count < 0:
        raise ValueError("Verification count must be nonnegative")
    checked, max_error = 0, 0.0
    batches = iter_labeled_batches(samples, output, batch_size)
    while checked < count:
        batch = next(batches, None)
        if batch is None:
            break
        targets = batch["v_target"]
        replay = predict_velocity(batch["observations"], batch["x_t"], batch["t"])
        if replay.shape != targets.shape:
            raise ValueError(f"Recomputed velocities have shape {replay.shape}, expected {targets.shape}")
        n = min(count - checked, len(targets))
        error = float(np.abs(replay[:n] - targets[:n]).max())
        checked += n
        max_error = max(max_error, error) if np.isfinite(error) else float("inf")
    result = {"verified_count": checked, "max_abs_error": max_error, "atol": VERIFY_ATOL}
    if max_error > VERIFY_ATOL:
        raise ValueError(f"Teacher velocity verification failed: {result}")
    return result


def label_and_verify(samples, output, *, teacher, predict_velocity, batch_size, verify_count, feature_policy=None):
    """Publish the labeled run only after all requested teacher replays pass."""
    output = Path(output)
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=f".{output.name}.") as tmp:
        staged = Path(tmp) / "labels"
        manifest = label_samples(samples, staged, teacher=teacher, predict_velocity=predict_velocity,
                                 batch_size=batch_size, feature_policy=feature_policy)
        if verify_count:
            report = verify_labels(samples, staged, predict_velocity=predict_velocity,
                                   batch_size=batch_size, count=verify_count)
            manifest["verification"] = report
            (staged / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        staged.rename(output)
    return manifest


def teacher_identity(checkpoint, metadata, norm_stats, tokenizer):
    """Check the model-space inputs and bind targets to the teacher weights actually loaded."""
    pruning = checkpoint / "pruning_manifest.json"
    if pruning.is_file():
        manifest = json.loads(pruning.read_text(encoding="utf-8"))
        if (manifest.get("paired_stacks") is not True or manifest.get("transformer_depth") != 18
                or manifest.get("keep_layer_indices") != list(range(18))):
            raise ValueError(f"Teacher must retain all 18 layers of both stacks with paired_stacks=true: {checkpoint}")

    identity = {"checkpoint": str(checkpoint.resolve()), "config_name": metadata["config_name"]}
    for key, path in [("norm_stats_sha256", norm_stats), ("tokenizer_sha256", tokenizer)]:
        digest = file_sha256(path)
        if metadata.get(key) != digest:
            raise ValueError(f"Capture {key} does not match {path}")
        identity[key] = digest

    identity["weights_sha256"] = file_sha256(checkpoint / "model.safetensors")
    expected = metadata["pruning_manifest"].get("teacher_weights_sha256")
    if expected is not None and expected != identity["weights_sha256"]:
        raise ValueError("Teacher weights differ from the source teacher in the student's pruning manifest")
    return identity


def load_teacher(checkpoint, metadata, device):
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    from policy_runtime import load_torch_policy
    from openpi.training import config

    train_config = config.get_config(metadata["config_name"])
    asset_id = train_config.data.assets.asset_id or train_config.data.repo_id
    norm_stats = checkpoint / "assets" / asset_id / "norm_stats.json"
    identity = teacher_identity(checkpoint, metadata, norm_stats, tokenizer_path())
    policy = load_torch_policy(train_config, str(checkpoint), device)
    model = policy._model
    stacks = model.paligemma_with_expert
    if (len(stacks.paligemma.language_model.layers), len(stacks.gemma_expert.model.layers)) != (18, 18):
        raise ValueError("Expected an 18-layer VLM and an 18-layer action expert for the teacher")
    model.eval().requires_grad_(False)
    identity.update(transformer_depth=18, device=device)
    return policy, identity


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=Path, required=True, help="Completed policy capture directory")
    parser.add_argument("--teacher", type=Path, required=True, help="Full 18-layer teacher checkpoint directory")
    parser.add_argument("--output", type=Path, required=True, help="New directory for velocity labels")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--save-aux-features", action="store_true",
                        help="Cache FP16 LIMoE and every teacher expert layer for intermediate distillation")
    parser.add_argument("--verify-count", type=int, default=1,
                        help="Recompute the first N saved labels (default 1, use 0 to skip)")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.verify_count < 0:
        parser.error("--verify-count must be nonnegative")
    if args.output.exists():
        parser.error(f"--output already exists: {args.output}")
    source = load_captures(args.samples)
    policy, identity = load_teacher(args.teacher, source["metadata"], args.device)
    identity["batch_size"] = args.batch_size

    import torch

    with torch.inference_mode():
        manifest = label_and_verify(
            args.samples, args.output, teacher=identity,
            predict_velocity=policy.predict_velocity, batch_size=args.batch_size, verify_count=args.verify_count,
            feature_policy=policy if args.save_aux_features else None,
        )
        if args.verify_count:
            print(json.dumps(manifest["verification"]))
    print(f"Wrote {manifest['count']} teacher velocity labels to {args.output}")


if __name__ == "__main__":
    main()
