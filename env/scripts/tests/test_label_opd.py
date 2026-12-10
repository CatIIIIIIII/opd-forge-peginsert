"""Offline tests for teacher provenance and replay of the exact captured inputs."""

import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from label_opd import VERIFY_ATOL, label_samples, teacher_identity, verify_labels
from opd_data import CaptureWriter, FLOW_SHAPE, RGB_SHAPE, file_sha256, iter_labeled_batches


class LabelTests(unittest.TestCase):
    def test_batched_replay_matches_independent_single_predictions(self):
        with tempfile.TemporaryDirectory() as tmp:
            samples, output = Path(tmp) / "captures", Path(tmp) / "labels"
            writer = CaptureWriter(samples, denoise_steps=3, metadata={"kind": "synthetic"})
            expected = []
            for i, time in enumerate([1.0, 2 / 3, 1 / 3]):
                obs = dict(image=np.full(RGB_SHAPE, i, np.uint8),
                           wrist_image=np.full(RGB_SHAPE, i + 2, np.uint8),
                           state=np.full(14, 3 * i, np.float32), prompt="p" * (i + 1))
                x_t = np.arange(np.prod(FLOW_SHAPE), dtype=np.float32).reshape(FLOW_SHAPE) - 10 * i
                writer.append(obs, x_t, time, query_id=i, episode_id=0, env_id=0, step=i * 5)
                # Scalar reference uses the original capture before the serialization round trip.
                offset = i + (i + 2) + 3 * i + (i + 1)
                expected.append(x_t * np.float32(time) + offset)
            writer.finish()

            batch_sizes = []
            def fake_teacher(observations, states, times):
                batch_sizes.append(len(observations))
                offsets = [int(o["image"][0, 0, 0]) + int(o["wrist_image"][0, 0, 0])
                           + o["state"][0] + len(o["prompt"]) for o in observations]
                return states * times[:, None, None] + np.asarray(offsets, np.float32)[:, None, None]

            manifest = label_samples(samples, output, teacher={"id": "test-teacher"},
                                     predict_velocity=fake_teacher, batch_size=2)
            self.assertEqual(batch_sizes, [2, 1])
            self.assertEqual(manifest["teacher"], {"id": "test-teacher"})
            restored, = iter_labeled_batches(samples, output, 3)
            np.testing.assert_array_equal(restored["sample_id"], [0, 1, 2])
            np.testing.assert_array_equal(restored["v_target"], np.stack(expected))

            def verify(count):
                return verify_labels(samples, output, predict_velocity=fake_teacher, batch_size=2, count=count)

            self.assertEqual(verify(5), {"verified_count": 3, "max_abs_error": 0.0, "atol": VERIFY_ATOL})
            self.assertEqual(batch_sizes, [2, 1, 2, 1])
            wrong = expected[1].copy()
            wrong[-1, -1] += 1
            np.savez(output / "00000001.npz", sample_id=1, v_target=wrong)
            self.assertEqual(verify(1)["max_abs_error"], 0.0)
            with self.assertRaisesRegex(ValueError, "'max_abs_error': 1.0"):
                verify(2)

    def test_identity_uses_content_after_move_and_rejects_mismatches(self):
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = Path(tmp)
            stats = checkpoint / "norm_stats.json"
            tokenizer = checkpoint / "tokenizer.model"
            weights = checkpoint / "model.safetensors"
            stats.write_bytes(b"stats")
            tokenizer.write_bytes(b"tokenizer")
            weights.write_bytes(b"weights")
            metadata = dict(config_name="test", norm_stats_sha256=file_sha256(stats),
                            tokenizer_sha256=file_sha256(tokenizer),
                            pruning_manifest={"teacher_checkpoint": "/previous/location",
                                              "teacher_weights_sha256": file_sha256(weights)})

            def identity():
                return teacher_identity(checkpoint, metadata, stats, tokenizer)

            self.assertEqual(identity()["weights_sha256"], file_sha256(weights))
            for file, error in [(stats, "norm_stats"), (tokenizer, "tokenizer"), (weights, "weights")]:
                with self.subTest(file=file):
                    original = file.read_bytes()
                    file.write_bytes(b"changed")
                    with self.assertRaisesRegex(ValueError, error):
                        identity()
                    file.write_bytes(original)
            (checkpoint / "pruning_manifest.json").write_text(
                json.dumps({"transformer_depth": 2, "keep_layer_indices": [0, 17]}))
            with self.assertRaisesRegex(ValueError, "18 layers"):
                identity()


if __name__ == "__main__":
    unittest.main()
