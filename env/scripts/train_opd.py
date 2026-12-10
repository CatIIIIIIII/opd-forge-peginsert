"""Distill one Forge student round from labeled on-policy flow states."""

import argparse
import itertools
import json
import math
import os
from pathlib import Path
import shutil
import tempfile
import time

import numpy as np
import torch
from torch.nn import functional as F

from label_opd import velocity_features
from opd_data import (FLOW_SHAPE, file_sha256, iter_labeled_batches, load_aux_features, load_captures,
                      load_labels, tokenizer_path)


OPTIMIZER_DEFAULTS = dict(optimizer="adafactor", lr_schedule="constant", warmup_steps=0,
                          schedule_total_steps=0, min_lr_ratio=0.1, adam_beta1=0.9,
                          adam_beta2=0.95, adam_eps=1e-8, weight_decay=0.0)


AUX_DEFAULTS = dict(aux_schedule="constant", aux_hold_steps=0, aux_decay_end_steps=0)


def compute_aux_scale(step_index: int, *, schedule: str, hold_steps: int, decay_end_steps: int) -> float:
    """Multiplier for both auxiliary losses at a 1-based global optimizer update."""
    if step_index < 1 or min(hold_steps, decay_end_steps) < 0:
        raise ValueError("Expected a positive step and nonnegative auxiliary schedule steps")
    if schedule == "constant":
        return 1.0
    if schedule != "linear_decay":
        raise ValueError(f"Unknown auxiliary schedule: {schedule}")
    if decay_end_steps <= hold_steps:
        raise ValueError("Auxiliary decay end must be greater than the hold step")
    if step_index <= hold_steps:
        return 1.0
    if step_index >= decay_end_steps:
        return 0.0
    return (decay_end_steps - step_index) / (decay_end_steps - hold_steps)


def compute_scheduled_lr(step_index: int, *, peak_lr: float, schedule: str, warmup_steps: int,
                         total_steps: int, min_lr_ratio: float) -> float:
    """Learning rate for a 1-based global optimizer update."""
    if step_index < 1 or warmup_steps < 0 or not 0 <= min_lr_ratio <= 1:
        raise ValueError("Expected a positive step, nonnegative warmup and min_lr_ratio in [0, 1]")
    if schedule == "constant":
        return peak_lr
    if schedule != "cosine":
        raise ValueError(f"Unknown learning-rate schedule: {schedule}")
    if total_steps < 1:
        raise ValueError("Cosine scheduling requires a positive total_steps")
    if step_index <= warmup_steps:
        return peak_lr * (step_index / warmup_steps)
    if step_index >= total_steps:
        return peak_lr * min_lr_ratio
    progress = (step_index - warmup_steps) / max(1, total_steps - warmup_steps)
    return peak_lr * (min_lr_ratio + (1 - min_lr_ratio) * (1 + math.cos(math.pi * progress)) / 2)


def build_optimizer(params, args):
    if args.optimizer == "adafactor":
        from transformers.optimization import Adafactor
        return Adafactor(params, lr=args.lr, scale_parameter=False, relative_step=False,
                         weight_decay=args.weight_decay)
    if args.optimizer == "adamw":
        return torch.optim.AdamW(params, lr=args.lr, betas=(args.adam_beta1, args.adam_beta2),
                                 eps=args.adam_eps, weight_decay=args.weight_decay)
    raise ValueError(f"Unknown optimizer: {args.optimizer}")


def freeze_student(model):
    """Freeze SigLIP and the vocabulary weights, including tied weights and the unused expert head."""
    pair = model.paligemma_with_expert
    for module in (pair.paligemma.vision_tower, pair.paligemma.get_input_embeddings(),
                   pair.paligemma.lm_head, pair.gemma_expert.lm_head):
        module.requires_grad_(False)


def velocity_loss(predicted, target):
    if predicted.shape != target.shape or predicted.ndim != 3 or tuple(predicted.shape[1:]) != FLOW_SHAPE:
        raise ValueError("Expected matching [batch, 50, 32] flow velocities")
    return F.mse_loss(predicted[..., :7].float(), target[..., :7].float())


def select_matched_anchors(keep_layer_indices):
    """Match each supervised student block to the teacher block its weights came from."""
    depth = len(keep_layer_indices)
    if not depth:
        raise ValueError("Expected at least one retained layer")
    if depth >= 6:
        student = [depth // 3 - 1, 2 * depth // 3 - 1, depth - 1]
    elif depth >= 3:
        student = [0, depth // 2, depth - 1]
    else:
        student = [depth - 1]
    return student, [keep_layer_indices[i] for i in student]


def distillation_losses(policy, batch, cache, student_anchors, teacher_anchors, limoe_weight, expert_weight):
    inputs = batch["observations"], batch["x_t"], batch["t"]
    if cache is None:
        velocity = policy.velocity_tensor(*inputs)
    else:
        velocity, features = velocity_features(policy, *inputs, student_anchors if expert_weight else [])
    device = velocity.device
    vel = velocity_loss(velocity, torch.as_tensor(batch["v_target"], device=device))
    limoe = expert = vel.new_zeros(())
    if cache is None:
        return vel, vel, limoe, expert
    ids = batch["sample_id"]

    def feature_mse(key, cached):
        predicted = features[key]
        if tuple(predicted.shape) != cached.shape:
            raise ValueError(f"Student and teacher {key} shapes differ: {tuple(predicted.shape)} vs {cached.shape}")
        return F.mse_loss(predicted.float(), torch.as_tensor(cached, device=device, dtype=torch.float32))

    if limoe_weight:
        limoe = feature_mse("limoe", cache["limoe"][ids])
    if expert_weight:
        expert = feature_mse("expert_layers", cache["expert_layers"][ids[:, None], teacher_anchors])
    total = vel + limoe_weight * limoe + expert_weight * expert
    return total, vel, limoe, expert


class MasterWeights:
    """Update FP32 master values, while running the exact evaluation graph in its native mix of dtypes."""

    def __init__(self, model, checkpoint):
        from safetensors import safe_open

        self.live = {}
        self.master = {}
        state = model.state_dict(keep_vars=True)
        with safe_open(checkpoint / "model.safetensors", framework="pt") as weights:
            for name in weights.keys():
                param = state[name]
                if not param.requires_grad:
                    continue
                self.live[name] = param
                if param.dtype == torch.float32:
                    self.master[name] = param
                else:
                    self.master[name] = weights.get_tensor(name).to(device=param.device, dtype=torch.float32)
        if {id(p) for p in self.live.values()} != {id(p) for p in model.parameters() if p.requires_grad}:
            raise ValueError("Checkpoint does not cover all trainable parameters")

    def transfer_gradients(self):
        for name, param in self.live.items():
            master = self.master[name]
            if param is not master:
                master.grad = None if param.grad is None else param.grad.float()
                param.grad = None

    @torch.no_grad()
    def refresh_model(self):
        for name, param in self.live.items():
            master = self.master[name]
            if param is not master:
                param.copy_(master)

    def save(self, source, destination):
        from safetensors import safe_open
        from safetensors.torch import save_file

        destination.mkdir()
        for name in ("config.json", "pruning_manifest.json"):
            shutil.copyfile(source / name, destination / name)
        shutil.copytree(source / "assets", destination / "assets")
        if not torch.stack([torch.isfinite(p).all() for p in self.master.values()]).all().item():
            raise FloatingPointError("Non-finite student checkpoint")
        # Frozen tensors keep the original on-disk precision, even where the runtime used BF16.
        with safe_open(source / "model.safetensors", framework="pt") as weights:
            tensors = {name: self.master[name].detach().cpu() if name in self.master else weights.get_tensor(name)
                       for name in weights.keys()}
            save_file(tensors, destination / "model.safetensors", metadata=weights.metadata())


def shuffled_microbatches(samples, labels, count, seed, offset):
    epoch, skip = divmod(offset, count)
    while True:
        order = np.random.default_rng(np.random.SeedSequence([seed, epoch])).permutation(count)
        batches = iter_labeled_batches(samples, labels, 1, order=order)
        yield from itertools.islice(batches, skip, None)
        epoch += 1
        skip = 0


def check_provenance(args, capture, student_hash, previous, manifest=None, teacher=None):
    metadata = capture["metadata"]
    if manifest is None:
        manifest = json.loads((args.student / "pruning_manifest.json").read_text())
    if teacher is None:
        teacher = load_labels(args.labels, capture)["teacher"]
    selection = metadata["pruning_manifest"]
    same_run = previous is not None and previous["capture_run_id"] == capture["run_id"]
    origin = previous.get("round_start_weights_sha256", previous["capture_student_sha256"]) if same_run else student_hash
    if not getattr(args, "allow_cross_source_capture", False):
        # Older full-teacher capture records omit paired_stacks and use the paired layout.
        paired = manifest.get("paired_stacks", True)
        if paired is not selection.get("paired_stacks", True):
            raise ValueError("Student and collected layer selection differ at paired_stacks")
        keys = (("keep_layer_indices", "transformer_depth") if paired else
                ("vlm_depth", "expert_depth", "vlm_layer_indices", "expert_layer_indices", "expert_to_vlm_kv_map"))
        for key in keys:
            if manifest[key] != selection.get(key):
                raise ValueError(f"Student and collected layer selection differ at {key}")
        if metadata.get("student_weights_sha256", origin) != origin:
            raise ValueError("Capture was produced by a different student")
    if (teacher["weights_sha256"] != selection["teacher_weights_sha256"]
            or teacher["weights_sha256"] != manifest["teacher_weights_sha256"]
            or teacher["config_name"] != metadata["config_name"]
            or manifest.get("config_name", teacher["config_name"]) != teacher["config_name"]):
        raise ValueError("Teacher identity differs between captures and labels")
    for key, asset in (("norm_stats_sha256", args.student / "assets/forge_peg_insert_wrench/norm_stats.json"),
                       ("tokenizer_sha256", tokenizer_path())):
        if not file_sha256(asset) == metadata[key] == teacher[key]:
            raise ValueError(f"Mismatched model preprocessing asset: {key}")
    return origin


def train_step(policy, weights, optimizer, stream, args, step_index, total_steps, *,
               cache=None, student_anchors=(), teacher_anchors=(), limoe_weight=0., expert_weight=0.,
               aux_schedule="constant", aux_hold_steps=0, aux_decay_end_steps=0):
    aux_scale = compute_aux_scale(step_index, schedule=aux_schedule, hold_steps=aux_hold_steps,
                                  decay_end_steps=aux_decay_end_steps)
    losses, ids = [], []
    optimizer.zero_grad(set_to_none=True)
    for _ in range(args.batch_size):
        batch = next(stream)
        components = distillation_losses(policy, batch, cache, student_anchors, teacher_anchors,
                                         limoe_weight * aux_scale, expert_weight * aux_scale)
        loss = components[0]
        if not torch.isfinite(loss).item():
            raise FloatingPointError(f"Non-finite loss at update {step_index}")
        (loss / args.batch_size).backward()
        losses.append([value.item() for value in components])
        ids.append(int(batch["sample_id"][0]))
    weights.transfer_gradients()
    norm = torch.nn.utils.clip_grad_norm_(weights.master.values(), args.clip_norm, foreach=False).item()
    if not math.isfinite(norm):
        raise FloatingPointError(f"Non-finite gradient norm at update {step_index}")
    lr = compute_scheduled_lr(step_index, peak_lr=args.lr, schedule=args.lr_schedule,
                              warmup_steps=args.warmup_steps, total_steps=total_steps, min_lr_ratio=args.min_lr_ratio)
    for group in optimizer.param_groups:
        group["lr"] = lr
    optimizer.step()
    weights.refresh_model()
    row = dict(zip(("loss", "velocity_loss", "limoe_loss", "expert_loss"), np.mean(losses, axis=0).tolist()))
    return dict(row, step=step_index, grad_norm=norm, sample_ids=ids, lr=lr, aux_scale=aux_scale)


def train(args, out):
    from policy_runtime import load_torch_policy
    from openpi.training.config import get_config

    args = argparse.Namespace(**(OPTIMIZER_DEFAULTS | AUX_DEFAULTS | vars(args)))
    capture = load_captures(args.samples)
    student_hash = file_sha256(args.student / "model.safetensors")
    previous = None
    if args.resume:
        previous = torch.load(args.student.parent / "training_state.pt", map_location="cpu", weights_only=True)
        if student_hash != previous["weights_sha256"]:
            raise ValueError("Optimizer state belongs to a different student checkpoint")
        previous_settings = OPTIMIZER_DEFAULTS | previous["settings"]
        saved_optimizer = previous["settings"].get("optimizer", "Adafactor")
        if saved_optimizer.lower() != args.optimizer:
            raise ValueError(f"Cannot resume {saved_optimizer} optimizer state with --optimizer {args.optimizer}")
    completed = previous["total_steps"] if previous is not None else 0
    total_steps = args.schedule_total_steps or completed + args.steps
    decay_end = args.aux_decay_end_steps
    if args.aux_schedule == "linear_decay" and decay_end == 0:
        decay_end = total_steps
    compute_aux_scale(completed + 1, schedule=args.aux_schedule, hold_steps=args.aux_hold_steps,
                      decay_end_steps=decay_end)
    aux_settings = dict(aux_schedule=args.aux_schedule, aux_hold_steps=args.aux_hold_steps,
                        aux_decay_end_steps=decay_end)
    manifest = json.loads((args.student / "pruning_manifest.json").read_text())
    teacher = load_labels(args.labels, capture)["teacher"]
    origin = check_provenance(args, capture, student_hash, previous, manifest, teacher)
    expert_key = "expert_layer_indices" if manifest.get("paired_stacks") is False else "keep_layer_indices"
    student_anchors, teacher_anchors = select_matched_anchors(manifest[expert_key])
    limoe_weight = getattr(args, "aux_limoe_weight", 0.0)
    expert_weight = getattr(args, "aux_expert_weight", 0.0)
    kd = dict(aux_limoe_weight=limoe_weight, aux_expert_weight=expert_weight,
              student_anchors=student_anchors, teacher_anchors=teacher_anchors)
    cache = None
    if limoe_weight or expert_weight:
        cache = load_aux_features(args.labels / "aux_features", capture, teacher)
        if max(teacher_anchors) >= cache["expert_layers"].shape[1] or min(teacher_anchors) < 0:
            raise ValueError("Source layer outside cached expert depth")
    policy = load_torch_policy(get_config(capture["metadata"]["config_name"]), str(args.student), args.device)
    model = policy._model
    model.eval()  # Match the rollout/label graph, with dropout and image augmentation disabled.
    freeze_student(model)
    weights = MasterWeights(model, args.student)
    params = list(weights.master.values())
    optimizer = build_optimizer(params, args)
    settings = {key: getattr(args, key) for key in OPTIMIZER_DEFAULTS}
    settings.update(optimizer=type(optimizer).__name__, lr=args.lr, clip_norm=args.clip_norm,
                    batch_size=args.batch_size, seed=args.seed)
    if args.optimizer == "adafactor":
        settings.update(scale_parameter=False, relative_step=False)
    offset = 0
    if previous is not None:
        if previous["parameter_names"] != list(weights.master):
            raise ValueError("Trainable checkpoint parameter ordering differs from the saved optimizer")
        if capture["run_id"] == previous["capture_run_id"]:
            # Older velocity-only states predate the auxiliary weights and anchor mapping.
            previous_settings["optimizer"] = settings["optimizer"]
            if (previous_settings != settings or previous.get("aux_limoe_weight", 0.0) != limoe_weight
                    or any(previous.get(k, default) != aux_settings[k] for k, default in AUX_DEFAULTS.items())
                    or previous.get("aux_expert_weight", 0.0) != expert_weight
                    or previous.get("student_anchors", student_anchors) != student_anchors
                    or previous.get("teacher_anchors", teacher_anchors) != teacher_anchors):
                raise ValueError("Resuming the same capture requires the original sampling, optimizer and KD settings")
            offset = previous["samples_seen"]
        optimizer.load_state_dict(previous["optimizer"])
        # load_state_dict also restores old group options. A new round may change them.
        for group in optimizer.param_groups:
            group["weight_decay"] = args.weight_decay
            if args.optimizer == "adamw":
                group.update(betas=(args.adam_beta1, args.adam_beta2), eps=args.adam_eps)

    stream = shuffled_microbatches(args.samples, args.labels, capture["count"], args.seed, offset)
    trainable = sum(p.numel() for p in params)
    print(f"Training {trainable:,} parameters on {capture['count']} labeled samples", flush=True)
    with (out / "steps.jsonl").open("x") as log:
        for step in range(1, args.steps + 1):
            row = train_step(policy, weights, optimizer, stream, args, completed + step, total_steps,
                             cache=cache, student_anchors=student_anchors, teacher_anchors=teacher_anchors,
                             limoe_weight=limoe_weight, expert_weight=expert_weight, **aux_settings)
            print(json.dumps(row), file=log, flush=True)
            print(json.dumps(row), flush=True)
    optimizer.zero_grad(set_to_none=True)
    weights.save(args.student, out / "checkpoint")
    saved_hash = file_sha256(out / "checkpoint/model.safetensors")
    summary = dict(settings=settings, capture_run_id=capture["run_id"], round_start_weights_sha256=origin,
                   capture_student_sha256=capture["metadata"].get("student_weights_sha256", origin),
                   allow_cross_source_capture=getattr(args, "allow_cross_source_capture", False), **kd, **aux_settings,
                   input_weights_sha256=student_hash, weights_sha256=saved_hash, total_steps=completed+args.steps,
                   updates_this_run=args.steps, samples_seen=offset+args.steps*args.batch_size,
                   trainable_parameters=trainable, frozen_parameters=sum(p.numel() for p in model.parameters()
                                                                        if not p.requires_grad),
                   source_checkpoint=str(args.student.resolve()), samples=str(args.samples.resolve()),
                   labels=str(args.labels.resolve()), device=args.device)
    if torch.device(args.device).type == "cuda":
        summary["peak_allocated_gib"] = torch.cuda.max_memory_allocated(args.device) / 2**30
        summary["peak_reserved_gib"] = torch.cuda.max_memory_reserved(args.device) / 2**30
    torch.save(dict(**summary, optimizer=optimizer.state_dict(), parameter_names=list(weights.master)),
               out / "training_state.pt")
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("student", "samples", "labels", "output"):
        parser.add_argument("--"+key, required=True, type=Path)
    parser.add_argument("--steps", required=True, type=int, help="Number of optimizer updates in this invocation")
    parser.add_argument("--batch-size", type=int, default=4, help="Effective batch; accumulate one sample at a time")
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--optimizer", choices=("adafactor", "adamw"))
    parser.add_argument("--lr-schedule", choices=("constant", "cosine"))
    parser.add_argument("--warmup-steps", type=int)
    parser.add_argument("--schedule-total-steps", type=int,
                        help="Global cosine horizon (0 uses completed steps plus --steps)")
    parser.add_argument("--min-lr-ratio", type=float)
    parser.add_argument("--adam-beta1", type=float)
    parser.add_argument("--adam-beta2", type=float)
    parser.add_argument("--adam-eps", type=float)
    parser.add_argument("--weight-decay", type=float)
    parser.add_argument("--aux-schedule", choices=("constant", "linear_decay"))
    parser.add_argument("--aux-hold-steps", type=int, help="Hold full auxiliary weights through this global step")
    parser.add_argument("--aux-decay-end-steps", type=int,
                        help="Global step where auxiliary weights reach zero (0 uses the schedule horizon)")
    parser.set_defaults(**OPTIMIZER_DEFAULTS, **AUX_DEFAULTS)
    parser.add_argument("--clip-norm", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--resume", action="store_true", help="Continue optimizer state saved alongside --student")
    parser.add_argument("--aux-limoe-weight", type=float, default=0.0, help="LIMoE MSE weight (V4: 0.05)")
    parser.add_argument("--aux-expert-weight", type=float, default=0.0, help="Matched expert MSE weight (V4: 0.02)")
    parser.add_argument("--allow-cross-source-capture", action="store_true",
                        help="Accept other rollout policies with matching teacher and preprocessing identities")
    args = parser.parse_args()
    if min(args.warmup_steps, args.schedule_total_steps) < 0 or not 0 <= args.min_lr_ratio <= 1:
        parser.error("schedule steps must be nonnegative and --min-lr-ratio must be in [0, 1]")
    if not (0 <= args.adam_beta1 < 1 and 0 <= args.adam_beta2 < 1 and math.isfinite(args.adam_eps)
            and args.adam_eps > 0 and math.isfinite(args.weight_decay) and args.weight_decay >= 0):
        parser.error("Adam betas must be in [0, 1), epsilon finite and positive, and weight decay finite and nonnegative")
    if (min(args.steps, args.batch_size) < 1 or args.seed < 0 or
            not all(math.isfinite(x) and x > 0 for x in (args.lr, args.clip_norm))):
        parser.error("steps, batch size, learning rate, and clip norm must be positive; seed must be nonnegative")
    if not all(math.isfinite(x) and x >= 0 for x in (args.aux_limoe_weight, args.aux_expert_weight)):
        parser.error("auxiliary loss weights must be finite and nonnegative")
    if args.output.exists() or args.output.is_symlink():
        parser.error("output must be a new directory")
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    with tempfile.TemporaryDirectory(dir=args.output.parent, prefix=f".{args.output.name}.") as tmp:
        out = Path(tmp) / "round"
        out.mkdir()
        summary = train(args, out)
        out.rename(args.output)
    print(json.dumps(dict(output=str(args.output), total_steps=summary["total_steps"],
                          elapsed_seconds=round(time.monotonic()-start, 2))), flush=True)


if __name__ == "__main__":
    main()
