"""Exercise the rollout-to-training-input boundary on CPU using a synthetic controller."""

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from label_opd import label_and_verify
from opd_data import CaptureWriter, FLOW_SHAPE, LabelWriter, RGB_SHAPE, iter_labeled_batches, load_captures


def observation(position):
    return dict(image=np.zeros(RGB_SHAPE, np.uint8), wrist_image=np.zeros(RGB_SHAPE, np.uint8),
                state=np.full(14, position, np.float32), prompt="insert peg into socket")


class PipelineTest(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("torch"), "requires CPU torch")
    def test_200_control_steps_to_40_labeled_samples(self):
        import torch
        from flow_sampling import euler_sample

        with tempfile.TemporaryDirectory() as tmp:
            samples, labels = Path(tmp) / "samples", Path(tmp) / "labels"
            writer = CaptureWriter(samples, denoise_steps=5, metadata={"test": "synthetic"})
            noise_generator = torch.Generator().manual_seed(42)
            position = 0.0
            query_id = 0
            for step in range(200):
                if step % 5 == 0:
                    obs = observation(position)
                    noise = torch.randn((1, *FLOW_SHAPE), generator=noise_generator)
                    actions, (x_t, t) = euler_sample(
                        lambda x, time: x * 0.1 + time[:, None, None] + position,
                        noise, 5, capture_step=query_id % 5,
                    )
                    writer.append(obs, x_t[0].numpy(), t.item(), query_id=query_id,
                                  episode_id=0, env_id=0, step=step)
                    query_id += 1
                position += 0.01 * actions[0, step % 5, :7].mean().item()
            self.assertEqual(writer.finish()["time_counts"], [8] * 5)

            def teacher(obs_list, states, times):
                positions = np.array([obs["state"][0] for obs in obs_list], dtype=np.float32)
                return states * 2 + (positions + times)[:, None, None]

            result = label_and_verify(samples, labels, teacher={"name": "synthetic"},
                                      predict_velocity=teacher, batch_size=3, verify_count=5)
            self.assertEqual(result["count"], 40)
            self.assertEqual(result["verification"]["max_abs_error"], 0.0)
            seen_ids = []
            for batch in iter_labeled_batches(samples, labels, batch_size=7):
                seen_ids.extend(batch["sample_id"].tolist())
                for i, obs in enumerate(batch["observations"]):
                    expected = 2 * batch["x_t"][i] + (obs["state"][0] + batch["t"][i])
                    np.testing.assert_array_equal(batch["v_target"][i], expected)
            self.assertEqual(seen_ids, list(range(40)))

    def test_partial_runs_and_wrong_pairs_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = [Path(tmp) / name for name in ("first", "second")]
            flow = np.zeros(FLOW_SHAPE, np.float32)
            for directory in paths:
                writer = CaptureWriter(directory, denoise_steps=5, metadata={})
                with self.assertRaisesRegex(ValueError, "completion manifest"):
                    load_captures(directory)
                writer.append(observation(0), flow, 1.0, query_id=0, episode_id=0, env_id=0, step=0)
                writer.finish()
            labels = Path(tmp) / "labels"
            target = LabelWriter(labels, samples=paths[0], teacher={})
            with self.assertRaisesRegex(ValueError, "one teacher label"):
                target.finish()
            with self.assertRaisesRegex(ValueError, "non-finite"):
                target.append(0, np.full(FLOW_SHAPE, np.nan, np.float32))
            target.append(0, flow)
            target.finish()
            with self.assertRaisesRegex(ValueError, "different capture run"):
                list(iter_labeled_batches(paths[1], labels, 1))

            inconsistent = iter((0, 1))
            with self.assertRaisesRegex(ValueError, "velocity verification failed"):
                label_and_verify(paths[0], Path(tmp) / "bad", teacher={}, batch_size=1, verify_count=1,
                                 predict_velocity=lambda obs, x, t: x + next(inconsistent))
            self.assertFalse((Path(tmp) / "bad").exists())


if __name__ == "__main__":
    unittest.main()
