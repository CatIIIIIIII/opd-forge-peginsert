"""Learning-rate and auxiliary KD boundaries and exact checkpoint continuation through the training CLI."""

from contextlib import ExitStack
from importlib.util import find_spec
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import train_opd
from opd_data import FLOW_SHAPE, LabelWriter, file_sha256
from test_multidepth_opd import capture_rows, read_json, run_cli
from test_train_opd import tiny_student


class ScheduleTests(unittest.TestCase):
    def test_aux_scale_boundaries(self):
        for step, expected in [(1, 1.), (2, 1.), (3, .75), (4, .5), (6, 0.), (7, 0.)]:
            for schedule in ("constant", "linear_decay"):
                with self.subTest(step=step, schedule=schedule):
                    scale = train_opd.compute_aux_scale(step, schedule=schedule, hold_steps=2, decay_end_steps=6)
                    self.assertEqual(scale, 1. if schedule == "constant" else expected)

    def test_aux_scale_invalid_parameters(self):
        for step, schedule, hold, end in [(0, "constant", 0, 0), (1, "unknown", 0, 4),
                                          (1, "constant", -1, 0), (1, "constant", 0, -1),
                                          (1, "linear_decay", 3, 3), (1, "linear_decay", 3, 2)]:
            with self.subTest(step=step, schedule=schedule, hold=hold, end=end), self.assertRaises(ValueError):
                train_opd.compute_aux_scale(step, schedule=schedule, hold_steps=hold, decay_end_steps=end)

    def test_constant_warmup_cosine_and_floor(self):
        options = dict(peak_lr=1., warmup_steps=2, total_steps=6, min_lr_ratio=0.1)
        for step in (1, 2, 4, 6, 7):
            self.assertEqual(train_opd.compute_scheduled_lr(step, schedule="constant", **options), 1.)
        for step, expected in [(1, .5), (2, 1.), (4, .55), (6, .1), (7, .1)]:
            self.assertAlmostEqual(train_opd.compute_scheduled_lr(step, schedule="cosine", **options), expected)
        for ratio in (-.01, 1.01, float("nan")):
            with self.assertRaises(ValueError):
                train_opd.compute_scheduled_lr(1, schedule="cosine", **(options | dict(min_lr_ratio=ratio)))


@unittest.skipUnless(all(find_spec(dep) for dep in ("flax", "transformers", "safetensors")),
                     "requires the project's model dependencies")
class ResumeTests(unittest.TestCase):
    cosine = ("--optimizer", "adamw", "--lr-schedule", "cosine", "--warmup-steps", 2,
              "--schedule-total-steps", 4)

    def setUp(self):
        import policy_runtime
        from safetensors.torch import load_model, save_model

        ctx = ExitStack()
        self.addCleanup(ctx.close)
        self.root = Path(ctx.enter_context(tempfile.TemporaryDirectory()))
        self.student = self.root / "source"
        stats = self.student / "assets/forge_peg_insert_wrench/norm_stats.json"
        stats.parent.mkdir(parents=True)
        stats.write_text("{}")
        (self.student / "config.json").write_text("{}")
        self.manifest = dict(keep_layer_indices=[0], transformer_depth=1, teacher_weights_sha256="teacher")
        (self.student / "pruning_manifest.json").write_text(json.dumps(self.manifest))
        ctx.callback(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        ctx.enter_context(torch.random.fork_rng(devices=[]))
        torch.manual_seed(31)
        save_model(tiny_student(), self.student / "model.safetensors")

        def transform(row):
            images = dict(base_0_rgb=row["image"], left_wrist_0_rgb=row["wrist_image"],
                          right_wrist_0_rgb=np.zeros_like(row["image"]))
            return dict(image=images, image_mask={k: k != "right_wrist_0_rgb" for k in images},
                        state=np.pad(row["state"], (0, 18)), tokenized_prompt=np.array([2, 3]),
                        tokenized_prompt_mask=np.array([True, True]))

        def load_policy(config, path, device):
            model = tiny_student()
            load_model(model, Path(path) / "model.safetensors")
            return policy_runtime.TorchPolicy(model, device, input_transforms=[transform])

        ctx.enter_context(patch.object(policy_runtime, "load_torch_policy", side_effect=load_policy))
        ctx.enter_context(patch.object(train_opd, "tokenizer_path", return_value=stats))
        self.meta = dict(config_name="forcevla_forge_lora_concat_stage2_wrench",
                         norm_stats_sha256=file_sha256(stats), tokenizer_sha256=file_sha256(stats))
        self.capture("first", self.student)

    def capture(self, name, source, count=3):
        self.samples, self.labels = self.root / (name + "_samples"), self.root / (name + "_labels")
        meta = dict(self.meta, pruning_manifest=self.manifest,
                    student_weights_sha256=file_sha256(source / "model.safetensors"))
        capture_rows(self.samples, meta, count, 1)
        writer = LabelWriter(self.labels, samples=self.samples, teacher=dict(self.meta, weights_sha256="teacher"))
        for i in range(count):
            writer.append(i, np.full(FLOW_SHAPE, .25 * i, np.float32))
        writer.finish()

    def train(self, output, steps, *options, resume=None):
        args = ["--resume", "--student", resume / "checkpoint"] if resume else ["--student", self.student]
        out = self.root / output
        run_cli(train_opd, *args, "--output", out, "--steps", steps, "--batch-size", 2, "--lr", .001,
                "--samples", self.samples, "--labels", self.labels, "--device", "cpu", *options)
        return out

    @staticmethod
    def rows(out):
        return [json.loads(line) for line in (out / "steps.jsonl").read_text().splitlines()]

    def test_adamw_cosine_4_steps_equal_2_plus_2(self):
        from safetensors.torch import load_file

        direct = self.train("direct", 4, *self.cosine)
        first = self.train("first", 2, *self.cosine)
        second = self.train("second", 2, *self.cosine, resume=first)
        self.assertEqual(self.rows(direct), self.rows(first) + self.rows(second))
        np.testing.assert_allclose([r["lr"] for r in self.rows(direct)], [.0005, .001, .00055, .0001])
        ref = load_file(direct / "checkpoint/model.safetensors")
        resumed = load_file(second / "checkpoint/model.safetensors")
        self.assertEqual(ref.keys(), resumed.keys())
        for key in ref:
            self.assertTrue(torch.equal(ref[key], resumed[key]), key)

    def test_aux_decay_matches_continuous_across_both_resume_paths(self):
        from safetensors.torch import load_file
        from openpi.models import gemma

        # One identical sample keeps batches aligned when a new capture restarts the sampler.
        self.capture("single", self.student, count=1)
        shape = (1, FLOW_SHAPE[0], gemma.get_config("dummy").width)
        cache = dict(limoe=np.ones(shape, np.float16), expert_layers=np.ones(shape, np.float16)[:, None])
        options = ("--aux-schedule", "linear_decay", "--aux-hold-steps", 1,
                   "--aux-limoe-weight", .05, "--aux-expert-weight", .02)
        with patch.object(train_opd, "load_aux_features", return_value=cache):
            direct = self.train("direct", 4, *options)
            first = self.train("first", 2, *options, "--schedule-total-steps", 4)
            same = self.train("same", 2, *options, "--schedule-total-steps", 4, resume=first)
            for flag, value in [("--aux-schedule", "constant"), ("--aux-hold-steps", 0),
                                ("--aux-decay-end-steps", 5)]:
                with self.subTest(flag=flag), self.assertRaisesRegex(ValueError, "original .* KD settings"):
                    self.train("invalid", 2, *options, "--schedule-total-steps", 4, flag, value, resume=first)
            self.capture("next", first / "checkpoint", count=1)
            next_round = self.train("next", 2, *options, resume=first)

        rows = self.rows(direct)
        self.assertEqual([r["aux_scale"] for r in rows], [1., 2/3, 1/3, 0.])
        for row in rows:
            if row["aux_scale"]:
                self.assertGreater(min(row["limoe_loss"], row["expert_loss"]), 0.)
            expected = row["velocity_loss"] + row["aux_scale"] * (.05*row["limoe_loss"] + .02*row["expert_loss"])
            self.assertAlmostEqual(row["loss"], expected, places=5)
        ref = load_file(direct / "checkpoint/model.safetensors")
        for out in (same, next_round):
            self.assertEqual(rows, self.rows(first) + self.rows(out))
            saved = load_file(out / "checkpoint/model.safetensors")
            self.assertEqual(ref.keys(), saved.keys())
            for key in ref:
                self.assertTrue(torch.equal(ref[key], saved[key]), key)
            for data in (read_json(out / "summary.json"), torch.load(out / "training_state.pt", weights_only=True)):
                self.assertEqual((data["aux_schedule"], data["aux_hold_steps"], data["aux_decay_end_steps"]),
                                 ("linear_decay", 1, 4))

    def test_legacy_state_and_optimizer_mismatch(self):
        first = self.train("first", 1)
        state_path = first / "training_state.pt"
        state = torch.load(state_path, weights_only=True)
        self.assertEqual(state["settings"]["optimizer"], "Adafactor")
        for key in train_opd.OPTIMIZER_DEFAULTS:
            state["settings"].pop(key)
        for key in list(state):
            if key.startswith("aux_"):
                del state[key]
        torch.save(state, state_path)
        second = self.train("second", 1, resume=first)
        self.assertEqual(self.rows(second)[0]["aux_scale"], 1.)
        self.assertEqual(self.rows(second), self.rows(self.train("direct", 2))[1:])
        with self.assertRaisesRegex(ValueError, "Cannot resume .* with --optimizer adamw"):
            self.train("invalid", 1, "--optimizer", "adamw", resume=first)
        self.capture("next", first / "checkpoint")
        with self.assertRaisesRegex(ValueError, "Cannot resume .* with --optimizer adamw"):
            self.train("invalid", 1, "--optimizer", "adamw", resume=first)

    def test_new_capture_continues_global_cosine(self):
        first = self.train("first", 2, *self.cosine)
        self.capture("next", first / "checkpoint")
        second = self.train("second", 2, "--optimizer", "adamw", "--lr-schedule", "cosine", "--warmup-steps", 2,
                            "--weight-decay", .02, "--adam-beta2", .99, resume=first)
        rows = self.rows(second)
        self.assertEqual([r["step"] for r in rows], [3, 4])
        np.testing.assert_allclose([r["lr"] for r in rows], [.00055, .0001])
        self.assertEqual(read_json(second / "summary.json")["samples_seen"], 4)
        group = torch.load(second / "training_state.pt", weights_only=True)["optimizer"]["param_groups"][0]
        self.assertEqual((group["betas"], group["weight_decay"]), ((.9, .99), .02))
        self.assertEqual(group["lr"], rows[-1]["lr"])


if __name__ == "__main__":
    unittest.main()
