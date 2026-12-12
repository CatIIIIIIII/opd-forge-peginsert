"""SLEB-V: iterative greedy velocity-MSE layer selection for ForceVLA.

Evaluates candidate paired-layer removals on a stratified calibration set of
recorded flow states (o, x_t, t) and teacher velocities v_target, iteratively
removing the layer with minimum velocity error increase until target_depth.
"""

import argparse
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
import json
from pathlib import Path
import time

import numpy as np
import torch

from flow_sampling import euler_sample
from opd_data import (
    FLOW_SHAPE,
    _array,
    _check_time,
    _euler_times,
    _observation,
    load_captures,
    load_labels,
)
from label_opd import load_teacher
from policy_runtime import prepare_velocity
from prune_forge import TEACHER_DEPTH, export_checkpoint, validate_layers

CONTACT_FORCE_THRESHOLD = 8.5


@dataclass
class CalibrationCase:
    sample_id: int
    denoise_index: int
    force_norm: float
    observation: object
    x_t: torch.Tensor
    t: torch.Tensor
    target: torch.Tensor
    noise: torch.Tensor | None = None
    teacher_endpoint: torch.Tensor | None = None


def strata_sample(
    samples_dir: Path,
    count: int,
    num_samples: int,
    seed: int,
    *,
    denoise_steps: int = 5,
    contact_threshold: float = CONTACT_FORCE_THRESHOLD,
) -> list[int]:
    """Sample calibration indices balanced across (denoise_index, high_contact) strata."""
    if count < 1:
        raise ValueError("Capture directory must contain at least one sample")
    target_n = min(num_samples, count)
    if target_n < 1:
        raise ValueError("num_samples must be positive")
    buckets: dict[tuple[int, bool], list[int]] = defaultdict(list)
    rng = np.random.default_rng(seed)
    for idx in rng.permutation(count):
        with np.load(samples_dir / f"{int(idx):08d}.npz", allow_pickle=False) as record:
            k = int(record["denoise_index"])
            force = float(np.linalg.norm(record["state"][7:10]))
        if not 0 <= k < denoise_steps or not np.isfinite(force):
            raise ValueError(f"Invalid calibration stratum in sample {int(idx)}")
        buckets[(k, force >= contact_threshold)].append(int(idx))

    cells = [
        (k, is_contact)
        for i in range(denoise_steps)
        for k, is_contact in ((i, False), ((i + 3) % denoise_steps, True))
    ]
    selected: list[int] = []
    while len(selected) < target_n:
        for cell in cells:
            if buckets[cell]:
                selected.append(buckets[cell].pop())
                if len(selected) == target_n:
                    break
    return selected


@contextmanager
def paired_layers(model, keep: list[int] | tuple[int, ...]):
    """Temporarily activate only the selected teacher layer indices in both stacks."""
    keep_list = list(keep)
    validate_layers(keep_list)
    pair = model.paligemma_with_expert
    stacks = (pair.paligemma.language_model, pair.gemma_expert.model)
    originals = [(stack.layers, stack.config.num_hidden_layers) for stack in stacks]
    full_depth = len(originals[0][0])
    if any(len(layers) != full_depth or depth != full_depth for layers, depth in originals):
        raise ValueError("paired_layers requires matching full-depth VLM and action expert stacks")
    if max(keep_list) >= full_depth:
        raise ValueError(f"Layer index out of range for model depth {full_depth}: {keep_list}")
    try:
        for stack, (layers, _) in zip(stacks, originals, strict=True):
            stack.layers = torch.nn.ModuleList(layers[i] for i in keep_list)
            stack.config.num_hidden_layers = len(keep_list)
            for new_idx, layer in enumerate(stack.layers):
                layer.self_attn.layer_idx = new_idx
        yield
    finally:
        for stack, (layers, depth) in zip(stacks, originals, strict=True):
            stack.layers = layers
            stack.config.num_hidden_layers = depth
            for orig_idx, layer in enumerate(layers):
                layer.self_attn.layer_idx = orig_idx


def _predict_outputs(model, observation, x_t, t, noise=None, *, denoise_steps: int = 5):
    velocity_fn = prepare_velocity(model, observation)
    prediction = velocity_fn(x_t, t).float()
    if noise is None:
        return prediction, None
    endpoint, _ = euler_sample(velocity_fn, noise, num_steps=denoise_steps)
    return prediction, endpoint


@torch.no_grad()
def prepare_calibration_cases(
    policy,
    samples_dir: Path,
    labels_dir: Path,
    sample_ids: list[int],
    *,
    need_endpoint: bool = False,
    seed: int = 42,
    denoise_steps: int = 5,
) -> list[CalibrationCase]:
    """Load calibration observations, targets, and optional teacher Euler endpoints."""
    device = policy._device
    euler_times = _euler_times(denoise_steps)
    cases: list[CalibrationCase] = []
    for sample_id in sample_ids:
        with (
            np.load(samples_dir / f"{sample_id:08d}.npz", allow_pickle=False) as record,
            np.load(labels_dir / f"{sample_id:08d}.npz", allow_pickle=False) as label_npz,
        ):
            t_val = float(record["t"])
            k = _check_time(int(record["query_id"]), t_val, euler_times)
            if (
                int(record["sample_id"]) != sample_id
                or int(label_npz["sample_id"]) != sample_id
                or int(record["denoise_index"]) != k
            ):
                raise ValueError(f"Sample/label/time mismatch for sample_id={sample_id}")
            raw = _observation(
                dict(
                    image=record["image"],
                    wrist_image=record["wrist_image"],
                    state=record["state"],
                    prompt=record["prompt"].item(),
                )
            )
            x_t = torch.from_numpy(_array("x_t", record["x_t"], FLOW_SHAPE, np.float32))[None].to(device)
            target = torch.from_numpy(_array("v_target", label_npz["v_target"], FLOW_SHAPE, np.float32))[None].to(
                device
            )
        t_tensor = torch.tensor([t_val], dtype=torch.float32, device=device)
        _, obs = policy._prepare_batch([raw])
        noise = None
        teacher_endpoint = None
        if need_endpoint:
            gen = torch.Generator(device="cpu").manual_seed(seed + sample_id)
            noise = torch.randn(x_t.shape, generator=gen).to(device)
            _, teacher_endpoint = _predict_outputs(
                policy._model, obs, x_t, t_tensor, noise, denoise_steps=denoise_steps
            )
            if not teacher_endpoint.isfinite().all().item():
                raise FloatingPointError(f"Non-finite teacher endpoint for sample_id={sample_id}")
        cases.append(
            CalibrationCase(
                sample_id=sample_id,
                denoise_index=k,
                force_norm=float(np.linalg.norm(raw["state"][7:10])),
                observation=obs,
                x_t=x_t,
                t=t_tensor,
                target=target,
                noise=noise,
                teacher_endpoint=teacher_endpoint,
            )
        )
    return cases


@torch.no_grad()
def evaluate_velocity(
    model,
    cases: list[CalibrationCase],
    *,
    endpoint: bool = False,
    denoise_steps: int = 5,
    contact_threshold: float = CONTACT_FORCE_THRESHOLD,
) -> dict:
    """Score active model layers on the calibration set over the 7 active action channels."""
    mse_list, prefix_list, endpoint_list, weights, contact_mse = [], [], [], [], []
    for case in cases:
        v_pred, a_pred = _predict_outputs(
            model,
            case.observation,
            case.x_t,
            case.t,
            case.noise if endpoint else None,
            denoise_steps=denoise_steps,
        )
        sq = (v_pred[..., :7] - case.target[..., :7]).double().square()
        full_err = sq.mean().item()
        exec_err = sq[:, :5].mean().item()
        mse_list.append(full_err)
        prefix_list.append(exec_err)
        high_contact = case.force_norm >= contact_threshold
        if high_contact:
            contact_mse.append(full_err)
        weights.append((2.5 if high_contact else 1.0) * (1.5 if case.denoise_index >= 3 else 1.0))
        if endpoint:
            if case.teacher_endpoint is None:
                raise ValueError("CalibrationCase.teacher_endpoint is required when endpoint=True")
            err = a_pred[:, :5, :7] - case.teacher_endpoint[:, :5, :7]
            endpoint_list.append(err.double().square().mean().item())

    if not all(np.isfinite(vals).all() for vals in (mse_list, prefix_list, endpoint_list)):
        raise FloatingPointError("Non-finite candidate outputs during SLEB-V evaluation")

    metrics = {
        "samples": len(cases),
        "contact_samples": len(contact_mse),
        "mse_50x7": float(np.mean(mse_list)),
        "mse_5x7": float(np.mean(prefix_list)),
        "contact_mse_50x7": float(np.mean(contact_mse)) if contact_mse else None,
    }
    if endpoint:
        metrics["endpoint_mse_5x7"] = float(np.mean(endpoint_list))
        metrics["weighted_mse_50x7"] = float(np.average(mse_list, weights=weights))
        metrics["control_score"] = metrics["weighted_mse_50x7"] + metrics["endpoint_mse_5x7"]
    return metrics


def greedy_sleb_search(
    model,
    cases: list[CalibrationCase],
    target_depth: int,
    *,
    objective: str = "mse",
    denoise_steps: int = 5,
    contact_threshold: float = CONTACT_FORCE_THRESHOLD,
    total_depth: int = TEACHER_DEPTH,
    candidate_layers: tuple[int, ...] | None = None,
) -> dict:
    """Iteratively remove the layer causing minimum velocity MSE / control score increase."""
    if objective not in ("mse", "ctrl"):
        raise ValueError(f"Unsupported objective: {objective}")
    if not 1 <= target_depth < total_depth:
        raise ValueError(f"target_depth must be in [1, {total_depth - 1}], got {target_depth}")

    metric_key = "mse_50x7" if objective == "mse" else "control_score"
    use_endpoint = objective == "ctrl"
    eligible = tuple(range(total_depth)) if candidate_layers is None else tuple(candidate_layers)
    if len(eligible) < total_depth - target_depth:
        raise ValueError("Not enough candidate layers to reach target_depth")

    cache: dict[tuple[int, ...], dict] = {}

    def score_mask(keep_tuple: tuple[int, ...]) -> dict:
        if keep_tuple not in cache:
            with paired_layers(model, keep_tuple):
                cache[keep_tuple] = evaluate_velocity(
                    model,
                    cases,
                    endpoint=use_endpoint,
                    denoise_steps=denoise_steps,
                    contact_threshold=contact_threshold,
                )
        return cache[keep_tuple]

    keep = tuple(range(total_depth))
    first_round: dict[str, dict] = {}
    history: list[dict] = []
    started = time.perf_counter()

    step_idx = 0
    while len(keep) > target_depth:
        step_idx += 1
        round_scores: dict[int, float] = {}
        round_metrics: dict[int, dict] = {}
        for drop_idx in eligible:
            if drop_idx not in keep:
                continue
            cand = tuple(i for i in keep if i != drop_idx)
            m = score_mask(cand)
            round_scores[drop_idx] = m[metric_key]
            round_metrics[drop_idx] = m
        if step_idx == 1:
            first_round = {str(k): v for k, v in round_metrics.items()}
        removed = min(round_scores, key=lambda idx: (round_scores[idx], idx))
        keep = tuple(i for i in keep if i != removed)
        history.append(
            {
                "round": step_idx,
                "removed_layer": removed,
                "score_after_removal": round_scores[removed],
                "remaining_depth": len(keep),
                "candidate_scores": {str(k): v for k, v in round_scores.items()},
            }
        )
        print(
            f"[SLEB-V round {step_idx:2d}] removed L{removed:02d} "
            f"({metric_key}={round_scores[removed]:.6f}) -> remaining {len(keep)} layers: {list(keep)}",
            flush=True,
        )

    final_metrics = score_mask(keep)
    return {
        "method": f"sleb_{objective}",
        "objective": objective,
        "metric_key": metric_key,
        "total_depth": total_depth,
        "target_depth": target_depth,
        "keep_layers": list(keep),
        "removed_order": [entry["removed_layer"] for entry in history],
        "final_metrics": final_metrics,
        "first_round_single_drop": first_round,
        "greedy_history": history,
        "elapsed_seconds": time.perf_counter() - started,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", required=True, type=Path, help="Full 18-layer teacher checkpoint directory")
    parser.add_argument("--samples", required=True, type=Path, help="Completed OPD capture directory")
    parser.add_argument("--labels", required=True, type=Path, help="Matching teacher velocity labels directory")
    parser.add_argument("--target-depth", type=int, default=6, help="Number of paired layers to retain (default: 6)")
    parser.add_argument(
        "--objective",
        choices=("mse", "ctrl"),
        default="mse",
        help="SLEB-V objective: standard velocity MSE ('mse') or contact/endpoint weighted ('ctrl')",
    )
    parser.add_argument(
        "--num-calibration",
        type=int,
        default=64,
        help="Stratified calibration subset size (default: 64)",
    )
    parser.add_argument("--seed", type=int, default=42, help="Calibration sampling seed")
    parser.add_argument("--device", default="cuda:0", help="Torch device for teacher forward evaluation")
    parser.add_argument("--output", required=True, type=Path, help="Output JSON report path")
    parser.add_argument(
        "--export-student",
        type=Path,
        default=None,
        help="Optional directory to export the selected pruned student checkpoint directly",
    )
    parser.add_argument(
        "--strategy-name",
        default=None,
        help="Strategy name recorded in pruning_manifest.json when --export-student is set",
    )
    args = parser.parse_args()

    capture = load_captures(args.samples)
    load_labels(args.labels, capture)
    denoise_steps = int(capture["denoise_steps"])
    sample_ids = strata_sample(
        args.samples,
        int(capture["count"]),
        args.num_calibration,
        args.seed,
        denoise_steps=denoise_steps,
    )

    policy, _ = load_teacher(args.teacher, capture["metadata"], args.device)
    cases = prepare_calibration_cases(
        policy,
        args.samples,
        args.labels,
        sample_ids,
        need_endpoint=(args.objective == "ctrl"),
        seed=args.seed,
        denoise_steps=denoise_steps,
    )
    report = greedy_sleb_search(
        policy._model,
        cases,
        args.target_depth,
        objective=args.objective,
        denoise_steps=denoise_steps,
    )
    report.update(
        teacher_checkpoint=str(args.teacher.expanduser().resolve()),
        samples_dir=str(args.samples.expanduser().resolve()),
        labels_dir=str(args.labels.expanduser().resolve()),
        calibration_seed=args.seed,
        calibration_sample_ids=sample_ids,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[SLEB-V] Saved report to {args.output}")
    print(f"[SLEB-V] Selected {len(report['keep_layers'])} layers: {report['keep_layers']}")

    if args.export_student is not None:
        strategy = args.strategy_name or f"sleb_{args.objective}_{args.target_depth}"
        export_checkpoint(args.teacher, args.export_student, report["keep_layers"], strategy)
        print(f"[SLEB-V] Exported pruned student ({strategy}) to {args.export_student}")


if __name__ == "__main__":
    main()
