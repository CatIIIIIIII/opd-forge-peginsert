"""CPU unit tests for SLEB-V layer selection and the unified OPD experiment runner."""

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

import run_opd_experiment
import select_layers_sleb as sleb


class _FakeLayer(nn.Module):
    def __init__(self, idx: int, scale: float):
        super().__init__()
        self.orig_idx = idx
        self.scale = scale
        self.self_attn = SimpleNamespace(layer_idx=idx)


class _FakeModel(nn.Module):
    """Minimal paired-stack model whose velocity is sum(layer.scale * active_channels)."""

    def __init__(self, scales: list[float]):
        super().__init__()
        vlm_layers = nn.ModuleList([_FakeLayer(i, s) for i, s in enumerate(scales)])
        exp_layers = nn.ModuleList([_FakeLayer(i, s) for i, s in enumerate(scales)])
        self.paligemma_with_expert = SimpleNamespace(
            paligemma=SimpleNamespace(
                language_model=SimpleNamespace(
                    layers=vlm_layers,
                    config=SimpleNamespace(num_hidden_layers=len(scales)),
                )
            ),
            gemma_expert=SimpleNamespace(
                model=SimpleNamespace(
                    layers=exp_layers,
                    config=SimpleNamespace(num_hidden_layers=len(scales)),
                )
            ),
        )


def _fake_prepare_velocity(model, _observation):
    def velocity(x_t, t):
        vlm = model.paligemma_with_expert.paligemma.language_model.layers
        exp = model.paligemma_with_expert.gemma_expert.model.layers
        assert len(vlm) == len(exp)
        total = sum(layer.scale for layer in exp)
        out = torch.zeros_like(x_t, dtype=torch.float32)
        out[..., :7] = total * (1.0 + 0.1 * t.view(-1, 1, 1))
        return out

    return velocity


class SlebVSelectionTests(unittest.TestCase):
    def test_strata_sample_balances_time_and_contact(self):
        with tempfile.TemporaryDirectory() as tmp:
            samples_dir = Path(tmp)
            for i in range(20):
                k = i % 5
                force_x = 12.0 if i >= 10 else 1.0
                state = np.zeros(14, dtype=np.float32)
                state[7] = force_x
                np.savez(samples_dir / f"{i:08d}.npz", denoise_index=np.int64(k), state=state)
            picked = sleb.strata_sample(samples_dir, count=20, num_samples=10, seed=7)
            self.assertEqual(len(picked), 10)
            self.assertEqual(len(set(picked)), 10)
            high = sum(1 for i in picked if i >= 10)
            self.assertEqual(high, 5)
            bins = {i % 5 for i in picked}
            self.assertEqual(bins, {0, 1, 2, 3, 4})

    def test_paired_layers_slices_and_restores_on_exception(self):
        model = _FakeModel([1.0, 0.2, 0.1, 2.0])
        with self.assertRaises(RuntimeError):
            with sleb.paired_layers(model, [0, 3]):
                vlm = model.paligemma_with_expert.paligemma.language_model
                exp = model.paligemma_with_expert.gemma_expert.model
                self.assertEqual(vlm.config.num_hidden_layers, 2)
                self.assertEqual([layer.self_attn.layer_idx for layer in vlm.layers], [0, 1])
                self.assertEqual([layer.orig_idx for layer in exp.layers], [0, 3])
                raise RuntimeError("boom")
        vlm = model.paligemma_with_expert.paligemma.language_model
        exp = model.paligemma_with_expert.gemma_expert.model
        self.assertEqual(vlm.config.num_hidden_layers, 4)
        self.assertEqual([layer.self_attn.layer_idx for layer in vlm.layers], [0, 1, 2, 3])
        self.assertEqual([layer.orig_idx for layer in exp.layers], [0, 1, 2, 3])

    def test_greedy_sleb_search_drops_least_sensitive_layers(self):
        # Layers 0 and 4 have large velocity contribution; layers 2, 1, 3 are much smaller.
        scales = [5.0, 0.2, 0.05, 0.4, 8.0]
        model = _FakeModel(scales)
        x_t = torch.zeros((1, 50, 32), dtype=torch.float32)
        noise = torch.ones((1, 50, 32), dtype=torch.float32)

        with patch.object(sleb, "prepare_velocity", side_effect=_fake_prepare_velocity):
            cases = []
            for idx, (k, force) in enumerate([(0, 1.0), (4, 12.0)]):
                t = torch.tensor([1.0 - 0.2 * k], dtype=torch.float32)
                v_target, endpoint = sleb._predict_outputs(model, None, x_t, t, noise)
                cases.append(
                    sleb.CalibrationCase(
                        sample_id=idx,
                        denoise_index=k,
                        force_norm=force,
                        observation=None,
                        x_t=x_t,
                        t=t,
                        target=v_target,
                        noise=noise,
                        teacher_endpoint=endpoint,
                    )
                )

            mse_report = sleb.greedy_sleb_search(
                model, cases, target_depth=2, objective="mse", total_depth=len(scales)
            )
            self.assertEqual(mse_report["keep_layers"], [0, 4])
            self.assertEqual(mse_report["removed_order"], [2, 1, 3])
            self.assertEqual(len(mse_report["first_round_single_drop"]), 5)
            self.assertEqual(len(mse_report["greedy_history"]), 3)

            ctrl_report = sleb.greedy_sleb_search(
                model, cases, target_depth=2, objective="ctrl", total_depth=len(scales)
            )
            self.assertEqual(ctrl_report["keep_layers"], [0, 4])
            self.assertIn("control_score", ctrl_report["final_metrics"])


class RunOpdExperimentTests(unittest.TestCase):
    def _parse(self, argv: list[str]):
        return run_opd_experiment.build_parser().parse_args(argv)

    def test_sleb_and_asymmetric_presets_build_expected_pipeline(self):
        script_dir = Path("/repo/env/scripts")

        # Method 1: SLEB-V 6-layer preset
        args_sleb = self._parse(
            [
                "--preset",
                "sleb_v_6",
                "--teacher",
                "/ckpt/teacher",
                "--output-dir",
                "/out/sleb6",
                "--rounds",
                "2",
                "--eval-at-rounds",
                "1",
                "2",
            ]
        )
        plan_sleb = run_opd_experiment.build_experiment_plan(args_sleb, script_dir=script_dir, python_exe="python3")
        # 1 prune + 2 rounds * (collect + label + train + eval) = 9 steps
        self.assertEqual(len(plan_sleb), 9)
        self.assertIn("--keep-layers", plan_sleb[0]["cmd"])
        self.assertIn("sleb_v_6", plan_sleb[0]["cmd"])
        round1_train = [s for s in plan_sleb if s["stage"] == "round_01_train"][0]["cmd"]
        round2_train = [s for s in plan_sleb if s["stage"] == "round_02_train"][0]["cmd"]
        self.assertNotIn("--resume", round1_train)
        self.assertIn("--resume", round2_train)
        self.assertIn("adamw", round1_train)
        self.assertIn("100", round1_train)  # schedule-total-steps = 2 * 50

        # Method 2: Asymmetric 4+10 preset
        args_asym = self._parse(
            [
                "--preset",
                "asym_4_10",
                "--teacher",
                "/ckpt/teacher",
                "--output-dir",
                "/out/asym410",
                "--rounds",
                "2",
            ]
        )
        plan_asym = run_opd_experiment.build_experiment_plan(args_asym, script_dir=script_dir, python_exe="python3")
        prune_cmd = plan_asym[0]["cmd"]
        self.assertNotIn("--keep-layers", prune_cmd)
        self.assertIn("--keep-vlm-layers", prune_cmd)
        self.assertIn("--keep-expert-layers", prune_cmd)
        self.assertIn("asym_4_10", prune_cmd)

    def test_sleb_report_and_dynamic_aux_kd_flags(self):
        script_dir = Path("/repo/env/scripts")
        with tempfile.TemporaryDirectory() as tmp:
            report_path = Path(tmp) / "sleb_report.json"
            report_path.write_text(json.dumps({"keep_layers": [0, 5, 13, 14, 16, 17]}), encoding="utf-8")
            args = self._parse(
                [
                    "--sleb-report",
                    str(report_path),
                    "--teacher",
                    "/ckpt/teacher",
                    "--output-dir",
                    "/out/sleb_kd",
                    "--rounds",
                    "2",
                    "--aux-limoe-weight",
                    "0.05",
                    "--aux-expert-weight",
                    "0.02",
                    "--aux-schedule",
                    "linear_decay",
                    "--aux-hold-steps",
                    "50",
                ]
            )
            plan = run_opd_experiment.build_experiment_plan(args, script_dir=script_dir, python_exe="python3")
            prune_cmd = plan[0]["cmd"]
            idx = prune_cmd.index("--keep-layers")
            self.assertEqual(prune_cmd[idx + 1 : idx + 7], ["0", "5", "13", "14", "16", "17"])
            label_cmd = [s for s in plan if s["stage"] == "round_01_label"][0]["cmd"]
            train_cmd = [s for s in plan if s["stage"] == "round_01_train"][0]["cmd"]
            self.assertIn("--save-aux-features", label_cmd)
            self.assertIn("linear_decay", train_cmd)
            self.assertIn("--aux-hold-steps", train_cmd)

    def test_rejects_conflicting_topology_args(self):
        args = self._parse(
            [
                "--teacher",
                "/ckpt/teacher",
                "--output-dir",
                "/out/bad",
                "--keep-vlm-layers",
                "0",
                "17",
            ]
        )
        with self.assertRaises(ValueError):
            run_opd_experiment.resolve_topology(args)


if __name__ == "__main__":
    unittest.main()
