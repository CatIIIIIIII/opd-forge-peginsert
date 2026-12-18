"""Collect pure-vision full-workspace (40x84 cm) Common-Home demonstrations & fit norm stats.

Subcommands:
  1. prepare   (CPU)      : Generate disjoint 768 / 64 / 64 spatial grid cases over 0.40 x 0.84 m.
  2. collect   (Isaac Sim): Run vectorized Common-Home + 3D noisy coarse approach + 45-step wrist
                            alignment + compliant spiral insertion and save synchronized RGB/pose zips.
  3. fit-stats (CPU)      : Compute 8D state & (50, 7) per-horizon-step isotropic-XY norm_stats.json
                            plus train/val/test manifest.json and test_cases.json.

Examples:
    python scripts/collect_pure_vision_demos.py prepare --out ./data/cases.json

    bash scripts/run_python.sh scripts/collect_pure_vision_demos.py collect \
        --case-file ./data/cases.json \
        --episodes-dir ./data/episodes \
        --num-envs 16 \
        --out-json ./data/collect_summary.json

    python scripts/collect_pure_vision_demos.py fit-stats \
        --case-file ./data/cases.json \
        --episodes-dir ./data/episodes \
        --out-dir ./data
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from io import BytesIO
import json
import math
from pathlib import Path
import time
from zipfile import ZipFile

import numpy as np

from pure_vision_common import (
    ACTION_HORIZON,
    DEMO_SCHEMA,
    HOLE_HEIGHT,
    PEG_GRASP_OFFSET,
    PROTOCOL,
    STATE_STD_FLOOR,
    build_state_8d,
    build_workspace_cases,
    capture_dual_rgb,
    compute_per_step_isotropic_xy_std,
    create_pure_vision_env,
    encode_jpeg,
    encode_targets_live_ee,
    load_cases,
    measure_true_mouth_base,
    robot_snapshot,
    rot_from_wxyz,
    sample_train_anchor_noise_3d,
    save_cases,
    wxyz_from_rot,
)


def cmd_prepare(args: argparse.Namespace) -> None:
    cases = build_workspace_cases(
        seed=args.seed,
        n_train=args.train,
        n_val=args.val,
        n_test=args.test,
    )
    save_cases(args.out, cases)


class _BatchRecorder:
    """Record synchronized pre-action dual RGB frames, robot-base poses, and OSC targets."""

    def __init__(self, episodes_dir: Path) -> None:
        self.episodes_dir = episodes_dir
        self.episodes_dir.mkdir(parents=True, exist_ok=True)

    def begin(self, env, cases: list[dict]) -> None:
        self.env = env
        self.count = len(cases)
        self.rows: list[dict[str, np.ndarray]] = []
        self.calls = 0
        self.stack = ExitStack()
        self.paths = [self.episodes_dir / f"ep_{c['case_id']:05d}.partial" for c in cases]
        self.archives = [self.stack.enter_context(ZipFile(p, "x")) for p in self.paths]
        self.mouth_true = measure_true_mouth_base(env)[: self.count].copy()
        self.original_generate = env.generate_ctrl_signals
        env.generate_ctrl_signals = self._capture_command

    def _capture_command(self, pos, quat, grip):
        self.original_generate(pos, quat, grip)
        grip_val = float(grip) if np.ndim(grip) == 0 else grip.detach().cpu().numpy().reshape(-1)
        grip_col = np.full(self.env.num_envs, grip_val) if np.ndim(grip_val) == 0 else grip_val
        target = np.column_stack((pos.detach().cpu().numpy(), quat.detach().cpu().numpy(), grip_col))
        if self.calls == 0:
            self.issued = target
            root = (self.env._robot.data.root_pos_w - self.env.scene.env_origins).detach().cpu().numpy()
            base_inv = rot_from_wxyz(self.env._robot.data.root_quat_w.detach().cpu().numpy()).inv()
            cmd = np.column_stack(
                (
                    base_inv.apply(target[:, :3] - root),
                    wxyz_from_rot(base_inv * rot_from_wxyz(target[:, 3:7]), (self.env.num_envs,)),
                    target[:, 7],
                )
            ).astype(np.float32)
            self.rows[-1]["target"] = cmd[: self.count].copy()
        elif not np.array_equal(self.issued, target):
            raise ValueError("OSC target changed within control interval")
        self.calls += 1

    def record(self, env) -> None:
        if self.rows and self.calls != env.cfg.decimation:
            raise ValueError("Incomplete previous OSC interval")
        self.calls = 0
        q_state, pose = robot_snapshot(env)
        front, wrist = capture_dual_rgb(env, self.count)
        if not self.rows and (np.any(front.std(axis=(1, 2, 3)) < 2.0) or np.any(wrist.std(axis=(1, 2, 3)) < 2.0)):
            raise ValueError("Blank initial camera frame detected")
        step_idx = len(self.rows)
        for i, archive in enumerate(self.archives):
            archive.writestr(f"front/{step_idx:05d}.jpg", encode_jpeg(front[i]))
            archive.writestr(f"wrist/{step_idx:05d}.jpg", encode_jpeg(wrist[i]))
        self.rows.append({"state": q_state[: self.count], "pose": pose[: self.count]})

    def finish(self, results: list[dict]) -> None:
        self.env.generate_ctrl_signals = self.original_generate
        with self.stack:
            if self.calls != self.env.cfg.decimation:
                raise ValueError("Incomplete final OSC interval")
            for i, (archive, result) in enumerate(zip(self.archives, results, strict=True)):
                arrays = {k: np.stack([r[k][i] for r in self.rows]) for k in ("state", "pose", "target")}
                if not all(np.isfinite(x).all() for x in arrays.values()):
                    raise ValueError(f"Nonfinite trajectory for case {result['case_id']}")
                buf = BytesIO()
                np.savez_compressed(buf, **arrays)
                archive.writestr("trajectory.npz", buf.getvalue())
                meta = {
                    "schema": DEMO_SCHEMA,
                    "expert": "compliant_spiral",
                    "camera": "left_gap",
                    "steps": len(self.rows),
                    "mouth_true_base_m": self.mouth_true[i].tolist(),
                    "oracle_result": result,
                }
                archive.writestr("episode.json", json.dumps(meta, allow_nan=False))
        for p in self.paths:
            p.rename(p.with_suffix(".zip"))


def cmd_collect(args: argparse.Namespace) -> None:
    cases = load_cases(args.case_file)[args.shard_idx :: args.num_shards]
    if not cases:
        raise SystemExit("No cases assigned to this shard")

    from isaaclab.app import AppLauncher

    app = AppLauncher(argparse.Namespace(headless=True, enable_cameras=True, device=args.device)).app
    import torch

    env = create_pure_vision_env(args.device, args.num_envs, enable_cameras=True)
    recorder = _BatchRecorder(args.episodes_dir)
    dev = env.device
    all_results: list[dict] = []
    t_start = time.time()

    def _gains(n: int, xy_v: float, z_v: float, rot_v: float):
        return (
            torch.full((n,), xy_v, device=dev, dtype=torch.float32),
            torch.full((n,), z_v, device=dev, dtype=torch.float32),
            torch.full((n,), rot_v, device=dev, dtype=torch.float32),
        )

    for start in range(0, len(cases), args.num_envs):
        batch = cases[start : start + args.num_envs]
        n_real = len(batch)
        N = env.num_envs
        padded = batch + [batch[-1]] * (N - n_real)

        sock_xyz = np.array([[c["socket_x"], c["socket_y"], c["socket_z"]] for c in padded], dtype=np.float32)
        env.reset_common_home_batch(sock_xyz)
        recorder.begin(env, batch)

        tx = torch.tensor(sock_xyz[:, 0], device=dev, dtype=torch.float32)
        ty = torch.tensor(sock_xyz[:, 1], device=dev, dtype=torch.float32)
        sz = torch.tensor(sock_xyz[:, 2], device=dev, dtype=torch.float32)
        z_mouth_ee = sz + HOLE_HEIGHT + PEG_GRASP_OFFSET
        z_bottom_ee = sz + PEG_GRASP_OFFSET
        cur_pos = env.fingertip_midpoint_pos.clone()
        tgt_yaw = torch.zeros(N, device=dev, dtype=torch.float32)

        streak = torch.zeros((N,), device=dev, dtype=torch.long)
        max_streak = torch.zeros((N,), device=dev, dtype=torch.long)

        def _act(pos, yaw, kp_xy, kp_z, kp_rot):
            nonlocal streak, max_streak
            recorder.record(env)
            env.step_osc_pose_target(pos, yaw, kp_xy, kp_z, kp_rot)
            _, _, _, _, ok = env.geometry()
            streak = torch.where(ok, streak + 1, torch.zeros_like(streak))
            max_streak = torch.maximum(max_streak, streak)

        # Stage 1: Common Home -> safe height -> 3D noisy hover -> 45-step wrist visual alignment
        noise_3d = np.stack([sample_train_anchor_noise_3d(c["case_id"], round_idx=0) for c in padded], axis=0)
        nx = tx + torch.tensor(noise_3d[:, 0], device=dev, dtype=torch.float32)
        ny = ty + torch.tensor(noise_3d[:, 1], device=dev, dtype=torch.float32)
        nz = z_mouth_ee + torch.tensor(noise_3d[:, 2], device=dev, dtype=torch.float32)
        p_pre_noisy = torch.stack([nx, ny, nz + 0.016], dim=1)
        p_pre = torch.stack([tx, ty, z_mouth_ee + 0.014], dim=1)
        safe = torch.full_like(tx, 0.22)
        center = torch.stack([cur_pos[:, 0], cur_pos[:, 1], safe], dim=1)
        waypoint = torch.stack([nx, ny, safe], dim=1)
        g_xy, g_z, g_rot = _gains(N, 720.0, 700.0, 55.0)
        for p0, p1, steps in ((cur_pos, center, 55), (center, waypoint, 100), (waypoint, p_pre_noisy, 35), (p_pre_noisy, p_pre, 45)):
            for t in range(1, steps + 1):
                frac = t / steps
                blend = frac * frac * (3.0 - 2.0 * frac)
                _act(p0 + (p1 - p0) * blend, tgt_yaw, g_xy, g_z, g_rot)

        # Settle above hole mouth (10 steps) + lower to +1.5 mm (16 steps)
        g_xy, g_z, g_rot = _gains(N, 820.0, 720.0, 60.0)
        for _ in range(10):
            _act(p_pre, tgt_yaw, g_xy, g_z, g_rot)
        p_mouth = torch.stack([tx, ty, z_mouth_ee + 0.0015], dim=1)
        for s in range(1, 17):
            a = float(s) / 16.0
            _act((1.0 - a) * p_pre + a * p_mouth, tgt_yaw, g_xy, g_z, g_rot)

        # Stage 3: Compliant spiral search & insertion (up to 130 steps)
        engaged = torch.zeros((N,), device=dev, dtype=torch.bool)
        engaged_xy = torch.stack([tx, ty], dim=1).clone()
        engaged_step = torch.zeros((N,), device=dev, dtype=torch.long)
        max_r = args.search_radius_mm * 1e-3

        for s in range(1, 131):
            ee_depth = z_mouth_ee - env.fingertip_midpoint_pos[:, 2]
            newly_eng = (~engaged) & (ee_depth >= 0.0030)
            engaged_xy = torch.where(newly_eng.unsqueeze(1), env.fingertip_midpoint_pos[:, :2], engaged_xy)
            engaged_step = torch.where(newly_eng, torch.full_like(engaged_step, s), engaged_step)
            engaged = engaged | newly_eng

            prog = min(1.0, float(s) / 105.0)
            r_sp = max_r * prog
            theta = 2.0 * math.pi * (float(s) / 14.0)
            p_search = torch.stack(
                [tx + r_sp * math.cos(theta), ty + r_sp * math.sin(theta), z_mouth_ee - 0.0065],
                dim=1,
            )

            dt_eng = (s - engaged_step).clamp(min=0).float()
            a_eng = (dt_eng / 35.0).clamp(0.0, 1.0)
            z_eng = (z_mouth_ee - 0.003) * (1.0 - a_eng) + (z_bottom_ee - 0.004) * a_eng
            ang_d = 2.0 * math.pi * (float(s) / 8.0)
            amp_d = 0.00012 * (1.0 - a_eng)
            p_push = torch.stack(
                [engaged_xy[:, 0] + amp_d * math.cos(ang_d), engaged_xy[:, 1] + amp_d * math.sin(ang_d), z_eng],
                dim=1,
            )

            p_cmd = torch.where(engaged.unsqueeze(1), p_push, p_search)
            kp_xy = torch.where(engaged, torch.full((N,), 220.0, device=dev), torch.full((N,), 420.0, device=dev))
            kp_z = torch.where(engaged, torch.full((N,), 560.0, device=dev), torch.full((N,), 360.0, device=dev))
            kp_rot = torch.where(engaged, torch.full((N,), 42.0, device=dev), torch.full((N,), 55.0, device=dev))
            _act(p_cmd, tgt_yaw, kp_xy, kp_z, kp_rot)
            if s >= 30 and bool(torch.all(streak >= 12).item()):
                break

        # Stage 4: Steady seated hold
        n_hold = 8 if bool(torch.all(streak >= 12).item()) else 20
        p_hold = torch.where(
            engaged.unsqueeze(1),
            torch.stack([engaged_xy[:, 0], engaged_xy[:, 1], z_bottom_ee - 0.0035], dim=1),
            torch.stack([tx, ty, z_bottom_ee - 0.003], dim=1),
        )
        kp_xy, kp_z, kp_rot = _gains(N, 220.0, 520.0, 45.0)
        for _ in range(n_hold):
            _act(p_hold, tgt_yaw, kp_xy, kp_z, kp_rot)

        f_xy, f_zdisp, f_depth, f_tilt, f_ok = env.geometry()
        batch_res = []
        for k in range(n_real):
            ok = bool(max_streak[k].item() >= 10 and f_ok[k].item())
            batch_res.append(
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
        recorder.finish(batch_res)
        all_results.extend(batch_res)
        n_ok = sum(r["success"] for r in all_results)
        print(
            f"[collect] done={len(all_results)}/{len(cases)} | cum_ok={n_ok}/{len(all_results)} "
            f"({100.0 * n_ok / len(all_results):.1f}%)",
            flush=True,
        )

    summary = {
        "schema": DEMO_SCHEMA,
        "n_cases": len(all_results),
        "n_success": sum(r["success"] for r in all_results),
        "success_rate": round(100.0 * sum(r["success"] for r in all_results) / max(1, len(all_results)), 2),
        "wall_s": round(time.time() - t_start, 1),
        "results": all_results,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[collect] Saved summary -> {args.out_json} ({summary['n_success']}/{summary['n_cases']})", flush=True)
    env.close()
    app.close()


def cmd_fit_stats(args: argparse.Namespace) -> None:
    cases = load_cases(args.case_file)
    rows: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    cells: dict[str, set[str]] = {k: set() for k in rows}

    state_sum = np.zeros(8, dtype=np.float64)
    state_sq = np.zeros(8, dtype=np.float64)
    state_count = 0
    act_sum = np.zeros((ACTION_HORIZON, 7), dtype=np.float64)
    act_sq = np.zeros((ACTION_HORIZON, 7), dtype=np.float64)
    act_count = np.zeros(ACTION_HORIZON, dtype=np.int64)

    for c in cases:
        cid = c["case_id"]
        split = c["group"]
        cells[split].add(c["cell"])
        ep_path = args.episodes_dir / f"ep_{cid:05d}.zip"
        with ZipFile(ep_path) as z:
            meta = json.loads(z.read("episode.json"))
            with np.load(BytesIO(z.read("trajectory.npz")), allow_pickle=False) as arr:
                pose, target = arr["pose"], arr["target"]
        ok = bool(meta["oracle_result"]["success"])
        rows[split].append({"path": str(ep_path.relative_to(args.out_dir)), "case_id": cid, "success": ok})
        if split != "train" or not ok:
            continue
        mouth_noisy = np.asarray(meta["mouth_true_base_m"], dtype=np.float32) + sample_train_anchor_noise_3d(cid, 0)
        st = build_state_8d(pose, mouth_noisy, np.arange(len(pose), dtype=np.float32)).astype(np.float64)
        state_sum += st.sum(0)
        state_sq += np.square(st).sum(0)
        state_count += len(st)
        for t in range(0, len(pose), args.stride):
            enc = encode_targets_live_ee(pose[t], target[t : t + ACTION_HORIZON]).astype(np.float64)
            L = len(enc)
            act_sum[:L] += enc
            act_sq[:L] += np.square(enc)
            act_count[:L] += 1

    if any(cells[a] & cells[b] for a in rows for b in rows if a != b):
        raise ValueError("Spatial cell overlap detected across train/val/test splits")

    state_mean = state_sum / state_count
    state_raw_std = np.sqrt(np.maximum(state_sq / state_count - state_mean**2, 0.0))
    state_std = np.maximum(state_raw_std, STATE_STD_FLOOR)

    action_mean = act_sum / act_count[:, None]
    action_raw_std = np.sqrt(np.maximum(act_sq / act_count[:, None] - action_mean**2, 0.0))
    action_std = compute_per_step_isotropic_xy_std(action_raw_std)

    stats = {
        "protocol": PROTOCOL,
        "fit_split": "train",
        "state_anchor": "3d_noisy_mouth_xyR6mm_z3mm",
        "action_anchor": "live_robot_ee_pose_perstep_isotropic_xy",
        "horizon": ACTION_HORIZON,
        "state_mean": state_mean.tolist(),
        "state_std": state_std.tolist(),
        "action_mean": action_mean.tolist(),
        "action_std": action_std.tolist(),
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "norm_stats.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    (args.out_dir / "manifest.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    (args.out_dir / "test_cases.json").write_text(
        json.dumps([c for c in cases if c["group"] == "test"], indent=2) + "\n", encoding="utf-8"
    )
    print(f"[fit-stats] Wrote norm_stats.json, manifest.json, test_cases.json to {args.out_dir}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_prep = sub.add_parser("prepare", help="Generate disjoint 0.40 x 0.84 m workspace cases")
    p_prep.add_argument("--out", type=Path, required=True)
    p_prep.add_argument("--seed", type=int, default=20261210)
    p_prep.add_argument("--train", type=int, default=768)
    p_prep.add_argument("--val", type=int, default=64)
    p_prep.add_argument("--test", type=int, default=64)
    p_prep.set_defaults(func=cmd_prepare)

    p_col = sub.add_parser("collect", help="Run vectorized Isaac Sim expert demo collection")
    p_col.add_argument("--case-file", type=Path, required=True)
    p_col.add_argument("--episodes-dir", type=Path, required=True)
    p_col.add_argument("--out-json", type=Path, required=True)
    p_col.add_argument("--num-envs", type=int, default=16)
    p_col.add_argument("--device", type=str, default="cuda:0")
    p_col.add_argument("--search-radius-mm", type=float, default=4.2)
    p_col.add_argument("--shard-idx", type=int, default=0)
    p_col.add_argument("--num-shards", type=int, default=1)
    p_col.set_defaults(func=cmd_collect)

    p_fit = sub.add_parser("fit-stats", help="Compute 8D state & (50, 7) per-step norm_stats.json")
    p_fit.add_argument("--case-file", type=Path, required=True)
    p_fit.add_argument("--episodes-dir", type=Path, required=True)
    p_fit.add_argument("--out-dir", type=Path, required=True)
    p_fit.add_argument("--stride", type=int, default=2)
    p_fit.set_defaults(func=cmd_fit_stats)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
