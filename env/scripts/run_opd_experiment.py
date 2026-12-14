"""End-to-end closed-loop multi-round OPD experiment runner.

Covers baseline reproduction (baseline_12, baseline_6) and the two explored
methods: SLEB-V velocity-error greedy pruning (sleb_v_6) and asymmetric
VLM/action-expert pruning with ReadOnlyKV routing (asym_4_10), as well as
custom paired or asymmetric layer configurations.
"""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import shlex
import subprocess
import sys


@dataclass(frozen=True)
class ExperimentPreset:
    name: str
    description: str
    keep_layers: tuple[int, ...] | None = None
    keep_vlm_layers: tuple[int, ...] | None = None
    keep_expert_layers: tuple[int, ...] | None = None
    optimizer: str = "adamw"
    lr: float = 5e-5
    lr_schedule: str = "cosine"
    warmup_steps: int = 20
    min_lr_ratio: float = 0.1


PRESETS: dict[str, ExperimentPreset] = {
    "baseline_12": ExperimentPreset(
        name="baseline_12",
        description="12-layer paired uniform baseline reproduction (Adafactor 1e-5)",
        keep_layers=(0, 2, 3, 5, 6, 8, 9, 11, 12, 14, 15, 17),
        optimizer="adafactor",
        lr=1e-5,
        lr_schedule="constant",
        warmup_steps=0,
    ),
    "baseline_6": ExperimentPreset(
        name="baseline_6",
        description="6-layer paired uniform baseline reproduction (AdamW 1e-4 cosine)",
        keep_layers=(1, 4, 7, 10, 13, 16),
        optimizer="adamw",
        lr=1e-4,
        lr_schedule="cosine",
    ),
    "sleb_v_6": ExperimentPreset(
        name="sleb_v_6",
        description="Method 1: 6-layer SLEB-V velocity-MSE greedy selection (AdamW 5e-5 cosine)",
        keep_layers=(0, 10, 13, 14, 16, 17),
        optimizer="adamw",
        lr=5e-5,
        lr_schedule="cosine",
    ),
    "asym_4_10": ExperimentPreset(
        name="asym_4_10",
        description="Method 2: Asymmetric 4-layer VLM + 10-layer action expert with ReadOnlyKV (AdamW 5e-5 cosine)",
        keep_vlm_layers=(0, 6, 11, 17),
        keep_expert_layers=(0, 2, 4, 6, 8, 9, 11, 13, 15, 17),
        optimizer="adamw",
        lr=5e-5,
        lr_schedule="cosine",
    ),
}


def resolve_topology(args) -> tuple[str, list[int] | None, list[int] | None, list[int] | None]:
    """Resolve strategy name and paired or asymmetric layer lists from CLI args / preset."""
    preset = PRESETS[args.preset] if args.preset else None
    keep = list(args.keep_layers) if args.keep_layers is not None else None
    vlm = list(args.keep_vlm_layers) if args.keep_vlm_layers is not None else None
    expert = list(args.keep_expert_layers) if args.keep_expert_layers is not None else None

    if args.sleb_report is not None:
        if keep is not None or vlm is not None or expert is not None:
            raise ValueError("--sleb-report cannot be combined with explicit layer list flags")
        report = json.loads(args.sleb_report.read_text(encoding="utf-8"))
        keep = [int(i) for i in report["keep_layers"]]

    if (vlm is None) != (expert is None):
        raise ValueError("--keep-vlm-layers and --keep-expert-layers must be given together")
    if keep is not None and vlm is not None:
        raise ValueError("Specify either paired --keep-layers or asymmetric --keep-vlm-layers/--keep-expert-layers")

    if keep is None and vlm is None:
        if preset is None:
            raise ValueError("Specify --preset, --sleb-report, --keep-layers, or --keep-vlm-layers/--keep-expert-layers")
        keep = list(preset.keep_layers) if preset.keep_layers is not None else None
        vlm = list(preset.keep_vlm_layers) if preset.keep_vlm_layers is not None else None
        expert = list(preset.keep_expert_layers) if preset.keep_expert_layers is not None else None

    strategy = args.strategy_name or (preset.name if preset else "custom_opd")
    return strategy, keep, vlm, expert


def build_experiment_plan(args, *, script_dir: Path, python_exe: str) -> list[dict]:
    """Build the full ordered list of prune, rollout, label, train, and eval steps."""
    preset = PRESETS[args.preset] if args.preset else None
    strategy, keep, vlm, expert = resolve_topology(args)

    optimizer = args.optimizer or (preset.optimizer if preset else "adamw")
    lr = args.lr if args.lr is not None else (preset.lr if preset else 5e-5)
    lr_schedule = args.lr_schedule or (preset.lr_schedule if preset else "cosine")
    warmup_steps = args.warmup_steps if args.warmup_steps is not None else (preset.warmup_steps if preset else 20)
    min_lr_ratio = args.min_lr_ratio if args.min_lr_ratio is not None else (preset.min_lr_ratio if preset else 0.1)

    total_steps = args.rounds * args.steps_per_round
    eval_rounds = set(args.eval_at_rounds) if args.eval_at_rounds is not None else {args.rounds}
    use_aux = args.aux_limoe_weight > 0.0 or args.aux_expert_weight > 0.0

    out_root = args.output_dir.expanduser().resolve()
    teacher = args.teacher.expanduser().resolve()
    init_student = out_root / "student_init"
    run_python_sh = script_dir / "run_python.sh"

    plan: list[dict] = []

    # Step 0: export initial pruned student checkpoint
    prune_cmd = [
        python_exe,
        str(script_dir / "prune_forge.py"),
        "--teacher",
        str(teacher),
        "--output",
        str(init_student),
        "--strategy-name",
        strategy,
    ]
    if keep is not None:
        prune_cmd.extend(["--keep-layers", *(str(i) for i in keep)])
    else:
        prune_cmd.extend(["--keep-vlm-layers", *(str(i) for i in vlm)])
        prune_cmd.extend(["--keep-expert-layers", *(str(i) for i in expert)])
    plan.append({"stage": "prune", "artifact": str(init_student / "pruning_manifest.json"), "cmd": prune_cmd})

    current_ckpt = init_student
    for round_idx in range(1, args.rounds + 1):
        round_dir = out_root / f"round_{round_idx:02d}"
        samples_dir = round_dir / "samples"
        labels_dir = round_dir / "labels"
        trained_dir = round_dir / "trained"
        rollout_summary = round_dir / "rollout.json"
        global_step = round_idx * args.steps_per_round

        # 1) On-policy student rollout capture
        collect_cmd = [
            "bash",
            str(run_python_sh),
            str(script_dir / "eval_forge_peginsert.py"),
            "--headless",
            "--device",
            args.sim_device,
            "--policy_device",
            args.policy_device,
            "--force_wrapper",
            "wrench",
            "--camera_profile",
            "left_gap",
            "--denoise_steps",
            "5",
            "--action_horizon",
            "5",
            "--num_steps",
            "200",
            "--noise_mode",
            "fixed",
            "--env_step_seed",
            "fixed",
            "--reset-renders",
            str(args.reset_renders),
            "--checkpoint",
            str(current_ckpt),
            "--num_envs",
            str(args.collect_num_envs),
            "--start_seeds",
            str(args.collect_start_seeds),
            "--start_seed_base",
            str(args.collect_seed_base + round_idx * 100),
            "--noise_seed",
            str(args.noise_seed + round_idx),
            "--collect-dir",
            str(samples_dir),
            "--summary_path",
            str(rollout_summary),
        ]
        if args.kit_args:
            collect_cmd.append(f"--kit_args={args.kit_args}")
        plan.append(
            {
                "stage": f"round_{round_idx:02d}_collect",
                "artifact": str(samples_dir / "manifest.json"),
                "cmd": collect_cmd,
            }
        )

        # 2) Frozen 18-layer teacher velocity (and optional aux feature) labeling
        label_cmd = [
            python_exe,
            str(script_dir / "label_opd.py"),
            "--samples",
            str(samples_dir),
            "--teacher",
            str(teacher),
            "--output",
            str(labels_dir),
            "--device",
            args.train_device,
            "--batch-size",
            "1",
            "--verify-count",
            "1",
        ]
        if use_aux:
            label_cmd.append("--save-aux-features")
        plan.append(
            {
                "stage": f"round_{round_idx:02d}_label",
                "artifact": str(labels_dir / "manifest.json"),
                "cmd": label_cmd,
            }
        )

        # 3) OPD student update
        train_cmd = [
            python_exe,
            str(script_dir / "train_opd.py"),
            "--student",
            str(current_ckpt),
            "--samples",
            str(samples_dir),
            "--labels",
            str(labels_dir),
            "--output",
            str(trained_dir),
            "--steps",
            str(args.steps_per_round),
            "--batch-size",
            str(args.batch_size),
            "--optimizer",
            optimizer,
            "--lr",
            str(lr),
            "--lr-schedule",
            lr_schedule,
            "--clip-norm",
            str(args.clip_norm),
            "--seed",
            str(args.train_seed + round_idx),
            "--device",
            args.train_device,
        ]
        if lr_schedule == "cosine":
            train_cmd.extend(
                [
                    "--warmup-steps",
                    str(warmup_steps),
                    "--schedule-total-steps",
                    str(total_steps),
                    "--min-lr-ratio",
                    str(min_lr_ratio),
                ]
            )
        if use_aux:
            train_cmd.extend(
                [
                    "--aux-limoe-weight",
                    str(args.aux_limoe_weight),
                    "--aux-expert-weight",
                    str(args.aux_expert_weight),
                    "--aux-schedule",
                    args.aux_schedule,
                ]
            )
            if args.aux_schedule == "linear_decay":
                train_cmd.extend(
                    [
                        "--aux-hold-steps",
                        str(args.aux_hold_steps),
                        "--aux-decay-end-steps",
                        str(args.aux_decay_end_steps or total_steps),
                    ]
                )
        if round_idx > 1:
            train_cmd.append("--resume")
        plan.append(
            {
                "stage": f"round_{round_idx:02d}_train",
                "artifact": str(trained_dir / "summary.json"),
                "cmd": train_cmd,
            }
        )

        current_ckpt = trained_dir / "checkpoint"

        # 4) Optional isolated 100-episode closed-loop evaluation
        if round_idx in eval_rounds:
            eval_summary = out_root / f"eval{args.eval_num_envs * args.eval_start_seeds}_step{global_step}" / "summary.json"
            eval_cmd = [
                "bash",
                str(run_python_sh),
                str(script_dir / "eval_forge_peginsert.py"),
                "--headless",
                "--device",
                args.sim_device,
                "--policy_device",
                args.policy_device,
                "--force_wrapper",
                "wrench",
                "--camera_profile",
                "left_gap",
                "--denoise_steps",
                "5",
                "--action_horizon",
                "5",
                "--num_steps",
                "200",
                "--noise_mode",
                "fixed",
                "--env_step_seed",
                "fixed",
                "--reset-renders",
                str(args.reset_renders),
                "--checkpoint",
                str(current_ckpt),
                "--num_envs",
                str(args.eval_num_envs),
                "--start_seeds",
                str(args.eval_start_seeds),
                "--start_seed_base",
                str(args.eval_seed_base),
                "--noise_seed",
                str(args.eval_noise_seed),
                "--summary_path",
                str(eval_summary),
            ]
            if args.kit_args:
                eval_cmd.append(f"--kit_args={args.kit_args}")
            plan.append(
                {
                    "stage": f"round_{round_idx:02d}_eval_step{global_step}",
                    "artifact": str(eval_summary),
                    "cmd": eval_cmd,
                }
            )

    return plan


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--preset",
        choices=tuple(PRESETS.keys()),
        default=None,
        help="Named experiment preset: baseline_12, baseline_6, sleb_v_6, or asym_4_10",
    )
    parser.add_argument("--teacher", required=True, type=Path, help="Full 18-layer teacher checkpoint directory")
    parser.add_argument("--output-dir", required=True, type=Path, help="Experiment output directory")
    parser.add_argument("--strategy-name", default=None, help="Override strategy name in pruning_manifest.json")
    parser.add_argument("--sleb-report", type=Path, default=None, help="JSON report produced by select_layers_sleb.py")
    parser.add_argument("--keep-layers", type=int, nargs="+", default=None, help="Custom paired layer indices")
    parser.add_argument("--keep-vlm-layers", type=int, nargs="+", default=None, help="Custom asymmetric VLM layers")
    parser.add_argument("--keep-expert-layers", type=int, nargs="+", default=None, help="Custom asymmetric expert layers")

    parser.add_argument("--rounds", type=int, default=10, help="Number of online OPD rounds (default: 10)")
    parser.add_argument("--steps-per-round", type=int, default=50, help="Optimizer updates per round (default: 50)")
    parser.add_argument("--batch-size", type=int, default=16, help="Effective batch size (default: 16)")
    parser.add_argument("--optimizer", choices=("adafactor", "adamw"), default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--lr-schedule", choices=("constant", "cosine"), default=None)
    parser.add_argument("--warmup-steps", type=int, default=None)
    parser.add_argument("--min-lr-ratio", type=float, default=None)
    parser.add_argument("--clip-norm", type=float, default=1.0)
    parser.add_argument("--aux-limoe-weight", type=float, default=0.0)
    parser.add_argument("--aux-expert-weight", type=float, default=0.0)
    parser.add_argument("--aux-schedule", choices=("constant", "linear_decay"), default="constant")
    parser.add_argument("--aux-hold-steps", type=int, default=0)
    parser.add_argument("--aux-decay-end-steps", type=int, default=0)

    parser.add_argument("--collect-num-envs", type=int, default=4, help="Parallel envs per capture batch (default: 4)")
    parser.add_argument("--collect-start-seeds", type=int, default=2, help="Seed groups per capture round (default: 2 => 8 eps)")
    parser.add_argument("--collect-seed-base", type=int, default=70000, help="Base seed; round r uses base + 100*r")
    parser.add_argument("--noise-seed", type=int, default=184000, help="Base noise seed for capture rounds")
    parser.add_argument("--train-seed", type=int, default=34100, help="Base shuffle seed for OPD training rounds")
    parser.add_argument("--reset-renders", type=int, default=24, help="Post-reset RTX frames before camera reads")

    parser.add_argument(
        "--eval-at-rounds",
        type=int,
        nargs="*",
        default=None,
        help="Rounds after which to run isolated closed-loop eval (default: final round only; e.g. 2 4 10)",
    )
    parser.add_argument("--eval-num-envs", type=int, default=4, help="Parallel envs for isolated eval (default: 4)")
    parser.add_argument("--eval-start-seeds", type=int, default=25, help="Seed groups for isolated eval (default: 25 => 100 eps)")
    parser.add_argument("--eval-seed-base", type=int, default=50000, help="Isolated eval seed base (default: 50000)")
    parser.add_argument("--eval-noise-seed", type=int, default=84123, help="Fixed noise seed for isolated eval")

    parser.add_argument("--sim-device", default="cuda:0", help="GPU device for IsaacLab simulation")
    parser.add_argument("--policy-device", default="cuda:0", help="GPU device for policy inference during rollouts")
    parser.add_argument("--train-device", default="cuda:0", help="GPU device for teacher labeling and OPD training")
    parser.add_argument("--kit-args", default="", help="Optional --kit_args forwarded to eval_forge_peginsert.py")
    parser.add_argument("--skip-completed", action="store_true", help="Skip stages whose output artifact already exists")
    parser.add_argument("--dry-run", action="store_true", help="Print the planned commands without executing them")
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    script_dir = Path(__file__).resolve().parent
    plan = build_experiment_plan(args, script_dir=script_dir, python_exe=sys.executable)

    if args.dry_run:
        for idx, step in enumerate(plan, start=1):
            print(f"[{idx:02d}/{len(plan):02d}] {step['stage']}")
            print("  " + shlex.join(step["cmd"]))
        return

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for idx, step in enumerate(plan, start=1):
        artifact = Path(step["artifact"])
        if args.skip_completed and artifact.is_file():
            print(f"[{idx:02d}/{len(plan):02d}] SKIP {step['stage']} (exists: {artifact})", flush=True)
            continue
        artifact.parent.mkdir(parents=True, exist_ok=True)
        print(f"[{idx:02d}/{len(plan):02d}] RUN  {step['stage']}", flush=True)
        print("  " + shlex.join(step["cmd"]), flush=True)
        subprocess.run(step["cmd"], check=True)


if __name__ == "__main__":
    main()
