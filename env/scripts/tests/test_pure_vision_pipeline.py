"""CPU unit tests for the pure-vision full-workspace Peg-in-Hole utilities."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parents[1]
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import pure_vision_common as pvc  # noqa: E402


class TestPureVisionCommon(unittest.TestCase):
    def test_workspace_cases_disjoint_and_in_bounds(self) -> None:
        cases = pvc.build_workspace_cases(seed=20261210, n_train=768, n_val=64, n_test=64)
        self.assertEqual(len(cases), 896)
        cells = {"train": set(), "val": set(), "test": set()}
        for c in cases:
            cells[c["group"]].add(c["cell"])
            self.assertGreaterEqual(c["socket_x"], pvc.WORKSPACE_X_RANGE[0])
            self.assertLessEqual(c["socket_x"], pvc.WORKSPACE_X_RANGE[1])
            self.assertGreaterEqual(c["socket_y"], pvc.WORKSPACE_Y_RANGE[0])
            self.assertLessEqual(c["socket_y"], pvc.WORKSPACE_Y_RANGE[1])
        self.assertFalse(cells["train"] & cells["val"])
        self.assertFalse(cells["train"] & cells["test"])
        self.assertFalse(cells["val"] & cells["test"])

    def test_eval_noise_radius_and_z_sign(self) -> None:
        rng = np.random.default_rng(123)
        n = pvc.sample_eval_anchor_noise_3d(rng, count=64, noise_xy_mm=2.5, noise_z_mm=1.0)
        self.assertEqual(n.shape, (64, 3))
        r_xy = np.hypot(n[:, 0], n[:, 1])
        self.assertTrue(np.allclose(r_xy, 0.0025, atol=1e-6))
        self.assertTrue(np.allclose(np.abs(n[:, 2]), 0.001, atol=1e-6))

    def test_state_and_live_ee_roundtrip(self) -> None:
        pose = np.array([0.42, -0.15, 0.21, 0.0, -1.0, 0.0, 0.0], dtype=np.float32)
        mouth = np.array([0.50, 0.10, 0.075], dtype=np.float32)
        st = pvc.build_state_8d(pose, mouth, 170)
        self.assertEqual(st.shape, (8,))
        self.assertGreaterEqual(st[4], 0.0)
        self.assertAlmostEqual(float(st[7]), 0.5, places=6)

        tgt = np.tile(np.array([0.48, 0.02, 0.19, 0.05, 0.99, 0.08, -0.04, 0.0], dtype=np.float32), (50, 1))
        tgt[:, 3:7] /= np.linalg.norm(tgt[:, 3:7], axis=-1, keepdims=True)
        enc = pvc.encode_targets_live_ee(pose, tgt)
        dec = pvc.decode_targets_live_ee(pose, enc)
        self.assertTrue(np.allclose(dec[:, :3], tgt[:, :3], atol=1e-5))
        self.assertTrue(np.allclose(dec[:, 7], tgt[:, 7], atol=1e-5))

    def test_per_step_stats_roundtrip(self) -> None:
        raw_std = np.full((50, 7), 1e-4, dtype=np.float32)
        floored = pvc.compute_per_step_isotropic_xy_std(raw_std)
        self.assertTrue(np.allclose(floored[:, :3], pvc.ACTION_POS_STD_FLOOR))
        self.assertTrue(np.allclose(floored[:, 3:], pvc.ACTION_ROT_STD_FLOOR))

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "norm_stats.json"
            p.write_text(
                json.dumps(
                    {
                        "state_mean": [0.0] * 8,
                        "state_std": [1.0] * 8,
                        "action_mean": [[0.1] * 7 for _ in range(50)],
                        "action_std": [[0.5] * 7 for _ in range(50)],
                    }
                ),
                encoding="utf-8",
            )
            stats = pvc.PerStepRelativeStats(p)
            x = np.linspace(-0.2, 0.2, 50 * 7, dtype=np.float32).reshape(50, 7)
            enc = stats.encode_actions(x)
            self.assertEqual(enc.shape, (50, 32))
            self.assertTrue(np.allclose(enc[:, 7:], 0.0))
            dec = stats.decode_actions(enc)
            self.assertTrue(np.allclose(dec, x, atol=1e-5))


if __name__ == "__main__":
    unittest.main()
