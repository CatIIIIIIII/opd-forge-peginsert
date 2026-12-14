"""CPU end-to-end tests for full-depth captures, source-matched KD, and labeled dataset merging."""

from contextlib import ExitStack, redirect_stdout
from dataclasses import replace
from importlib.util import find_spec
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import label_opd
import merge_captures
import train_opd
from opd_data import (CaptureWriter, FLOW_SHAPE, LabelWriter, RGB_SHAPE, capture_pruning_manifest,
                      create_aux_features, file_sha256, finish_aux_features, iter_labeled_batches,
                      load_aux_features, load_captures)
from test_train_opd import tiny_student


def run_cli(module, *args):
    with patch.object(sys, "argv", [module.__name__, *map(str, args)]), redirect_stdout(io.StringIO()):
        module.main()


def read_json(path):
    return json.loads(path.read_text())


def capture_rows(samples, metadata, count, steps, offset=0):
    writer = CaptureWriter(samples, denoise_steps=steps, metadata=metadata)
    for i in range(count):
        value = i + offset
        image = np.full(RGB_SHAPE, value, np.uint8)
        obs = dict(image=image, wrist_image=image + 1, state=np.full(14, value, np.float32), prompt="insert")
        writer.append(obs, np.full(FLOW_SHAPE, value, np.float32), writer.times[i % steps],
                      query_id=i, episode_id=0, env_id=0, step=5*i)
    return writer.finish()


class MultiDepthTests(unittest.TestCase):
    def test_matched_source_layers(self):
        for keep, students, teachers in [
            ([0, 2, 3, 5, 6, 8, 9, 11, 12, 14, 15, 17], [3, 7, 11], [5, 11, 17]),
            ([0, 1, 5, 6, 7, 8, 13, 14, 16], [2, 5, 8], [5, 8, 16]),
            ([1, 4, 7, 10, 13, 16], [1, 3, 5], [4, 10, 16]),
            ([0, 1, 2, 12, 15, 16, 17], [1, 3, 6], [1, 12, 17]),
            ([0, 1, 14, 16, 17], [0, 2, 4], [0, 14, 17]),
            ([0, 3, 15, 17], [0, 2, 3], [0, 15, 17]),
            ([1, 2, 17], [0, 1, 2], [1, 2, 17]),
            ([1, 16], [1], [16]),
            ([17], [0], [17]),
        ]:
            with self.subTest(keep=keep):
                self.assertEqual(train_opd.select_matched_anchors(keep), (students, teachers))
        with self.assertRaises(ValueError):
            train_opd.select_matched_anchors([])

    def test_capture_manifest_uses_loaded_depth_and_keeps_existing_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = Path(tmp)
            stack = SimpleNamespace(language_model=SimpleNamespace(layers=range(18)))
            model = SimpleNamespace(paligemma_with_expert=SimpleNamespace(paligemma=stack))
            self.assertEqual(capture_pruning_manifest(checkpoint, SimpleNamespace(_model=model), "w"),
                             dict(keep_layer_indices=list(range(18)), transformer_depth=18,
                                  teacher_weights_sha256="w", is_teacher=True))
            stored = {"keep_layer_indices": [1, 16], "strategy_name": "sparse", "teacher_weights_sha256": "other"}
            (checkpoint / "pruning_manifest.json").write_text(json.dumps(stored))
            self.assertEqual(capture_pruning_manifest(checkpoint, None, "w"), stored)

    def test_cross_source_checks_all_four_identities(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stats = root / "assets/forge_peg_insert_wrench/norm_stats.json"
            stats.parent.mkdir(parents=True)
            stats.write_bytes(b"stats")
            token = root / "token"
            token.write_bytes(b"token")
            args = SimpleNamespace(student=root, allow_cross_source_capture=True)
            meta = dict(config_name="forge", norm_stats_sha256=file_sha256(stats), tokenizer_sha256=file_sha256(token))
            teacher = dict(**meta, weights_sha256="teacher")
            selection = dict(teacher_weights_sha256="teacher", keep_layer_indices=[1, 5])
            capture = dict(run_id="capture", metadata=dict(**meta, student_weights_sha256="source",
                                                           pruning_manifest=dict(teacher_weights_sha256="teacher")))
            with patch.object(train_opd, "tokenizer_path", return_value=token):
                for key in teacher:
                    with self.subTest(key=key), self.assertRaises(ValueError):
                        train_opd.check_provenance(args, capture, "student", None, selection,
                                                   dict(teacher, **{key: "incorrect"}))
                capture["metadata"]["pruning_manifest"]["teacher_weights_sha256"] = "incorrect"
                with self.assertRaises(ValueError):
                    train_opd.check_provenance(args, capture, "student", None, selection, teacher)

    @unittest.skipUnless(all(find_spec(dep) for dep in ("flax", "transformers", "safetensors")),
                         "requires the project's model dependencies")
    def test_label_teacher_train_sparse_student_and_resume(self):
        import policy_runtime
        from openpi.models import gemma
        from prune_forge import export_checkpoint
        from safetensors.torch import load_file, load_model, save_model

        def transform(row):
            images = dict(base_0_rgb=row["image"], left_wrist_0_rgb=row["wrist_image"],
                          right_wrist_0_rgb=np.zeros_like(row["image"]))
            return dict(image=images, image_mask={k: k != "right_wrist_0_rgb" for k in images},
                        state=np.pad(row["state"], (0, 18)), tokenized_prompt=np.array([2, 3]),
                        tokenized_prompt_mask=np.array([True, True]))

        def load_policy(config, path, device):
            manifest = Path(path) / "pruning_manifest.json"
            depth = read_json(manifest)["transformer_depth"] if manifest.exists() else 18
            model = tiny_student(depth, "gemma_300m")
            load_model(model, Path(path) / "model.safetensors")
            return policy_runtime.TorchPolicy(model, device, input_transforms=[transform])

        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            root = Path(tmp)
            teacher, student, samples, labels = (root / k for k in ("teacher", "student", "samples", "labels"))
            stats = teacher / "assets/forge_peg_insert_wrench/norm_stats.json"
            stats.parent.mkdir(parents=True)
            stats.write_text("{}")
            (teacher / "config.json").write_text("{}")
            token = root / "tokenizer"
            token.write_bytes(b"tiny tokenizer")
            stack.callback(torch.set_num_threads, torch.get_num_threads())
            torch.set_num_threads(1)
            stack.enter_context(torch.random.fork_rng(devices=[]))
            torch.manual_seed(19)
            # Keep the production cache width and all 18 blocks. Shrink the MLPs, heads and vocabulary.
            base = replace(gemma.get_config("dummy"), depth=18, num_heads=2, head_dim=8, mlp_dim=16)
            stack.enter_context(patch.object(gemma, "get_config",
                                             side_effect=lambda variant: replace(base, width=1024)
                                             if variant == "gemma_300m" else base))
            stack.enter_context(patch.object(policy_runtime, "load_torch_policy", side_effect=load_policy))
            for module in (label_opd, train_opd):
                stack.enter_context(patch.object(module, "tokenizer_path", return_value=token))
            teacher_model = tiny_student(18, "gemma_300m")
            save_model(teacher_model, teacher / "model.safetensors")
            keep = [1, 4, 7, 10, 13, 16]
            export_checkpoint(teacher, student, keep, "ppt6")
            digest = file_sha256(teacher / "model.safetensors")
            meta = dict(config_name="forcevla_forge_lora_concat_stage2_wrench", student_weights_sha256=digest,
                        norm_stats_sha256=file_sha256(stats), tokenizer_sha256=file_sha256(token),
                        pruning_manifest=capture_pruning_manifest(teacher, SimpleNamespace(_model=teacher_model), digest))
            capture = capture_rows(samples, meta, 3, 3)
            label_args = ("--teacher", teacher, "--samples", samples, "--device", "cpu", "--batch-size", 2,
                          "--verify-count", 3)
            run_cli(label_opd, *label_args, "--output", root / "plain")
            self.assertFalse((root / "plain/aux_features").exists())
            with patch.object(policy_runtime, "prepare_velocity", wraps=policy_runtime.prepare_velocity) as forward:
                run_cli(label_opd, *label_args, "--output", labels, "--save-aux-features")
            self.assertEqual(forward.call_count, 4)  # Two forward batches and two requested plain replays.
            target = read_json(labels / "manifest.json")
            self.assertEqual(target["verification"]["max_abs_error"], 0.0)
            plain = next(iter_labeled_batches(samples, root / "plain", 3))
            cached = next(iter_labeled_batches(samples, labels, 3))
            np.testing.assert_array_equal(plain["v_target"], cached["v_target"])
            cache = load_aux_features(labels / "aux_features", capture, target["teacher"])
            self.assertEqual(cache["expert_layers"].shape, (3, 18, 50, 1024))
            self.assertEqual(cache["limoe"].shape, (3, 50, 1024))
            self.assertEqual(cache["expert_layers"].dtype, np.float16)
            self.assertEqual(cache["limoe"].dtype, np.float16)
            batch = next(iter_labeled_batches(samples, labels, 2))
            # Independent hooks on the ordinary inference path verify every cached layer, token slice and row.
            reference = policy_runtime.TorchPolicy(teacher_model, "cpu", input_transforms=[transform])
            with ExitStack() as hooks:
                def compare(index):
                    def check(module, inputs, result):
                        np.testing.assert_array_equal(cache["expert_layers"][:2, index],
                                                      result[0][:, -50:].half().numpy())
                    return check
                for i, block in enumerate(teacher_model.paligemma_with_expert.gemma_expert.model.layers):
                    hooks.enter_context(block.register_forward_hook(compare(i)))
                hooks.enter_context(teacher_model.limoe.register_forward_hook(
                    lambda mod, inp, result: np.testing.assert_array_equal(cache["limoe"][:2],
                                                                            result[:, -50:].half().numpy())))
                reference.predict_velocity(batch["observations"], batch["x_t"], batch["t"])

            policy = load_policy(None, student, "cpu")
            with patch.object(policy_runtime, "prepare_velocity", wraps=policy_runtime.prepare_velocity) as forward:
                losses = train_opd.distillation_losses(policy, batch, cache, [1, 3, 5], [4, 10, 16], .05, .02)
            self.assertEqual(forward.call_count, 1)
            model = policy._model
            student_blocks = []
            with ExitStack() as hooks:
                for index in (1, 3, 5):
                    layer = model.paligemma_with_expert.gemma_expert.model.layers[index]
                    hooks.enter_context(layer.register_forward_hook(
                        lambda mod, inp, result: student_blocks.append(result[0][:, -50:])))
                policy.predict_velocity(batch["observations"], batch["x_t"], batch["t"])
            expected_blocks = torch.tensor(cache["expert_layers"][:2, [4, 10, 16]], dtype=torch.float32)
            expected_mse = (torch.stack(student_blocks, dim=1) - expected_blocks).square().mean()
            torch.testing.assert_close(losses[3], expected_mse)
            for loss, weight in [(losses[2], model.limoe.out_proj.weight),
                                 (losses[3], model.paligemma_with_expert.gemma_expert.model.layers[5].mlp.up_proj.weight)]:
                grad, = torch.autograd.grad(loss, weight, retain_graph=True)
                self.assertTrue(torch.isfinite(grad).all() and grad.abs().sum() > 0)
            del losses, grad, policy, model
            train_args = ("--samples", samples, "--labels", labels, "--device", "cpu", "--batch-size", 2)
            kd_args = ("--aux-limoe-weight", ".05", "--aux-expert-weight", ".02")
            first, resumed, direct = (root / k for k in ("first", "resumed", "direct"))
            with self.assertRaisesRegex(ValueError, "selection"):
                run_cli(train_opd, *train_args, "--student", student, "--steps", 1, "--output", first)
            train_args += ("--allow-cross-source-capture",)
            run_cli(train_opd, *train_args, *kd_args, "--student", student, "--steps", 1, "--output", first)
            with self.assertRaisesRegex(ValueError, "KD settings"):
                run_cli(train_opd, *train_args, "--student", first/"checkpoint", "--steps", 1, "--resume",
                        "--output", resumed)
            run_cli(train_opd, *train_args, *kd_args, "--student", first/"checkpoint", "--steps", 1, "--resume",
                    "--output", resumed)
            run_cli(train_opd, *train_args, *kd_args, "--student", student, "--steps", 2, "--output", direct)
            for name in (first, resumed):
                row = read_json(name/"steps.jsonl")
                self.assertGreater(min(row["limoe_loss"], row["expert_loss"]), 0)
                self.assertAlmostEqual(row["loss"], row["velocity_loss"] + .05*row["limoe_loss"] + .02*row["expert_loss"],
                                       places=5)
                for data in (read_json(name/"summary.json"), torch.load(name/"training_state.pt", weights_only=True)):
                    self.assertEqual(data["student_anchors"], [1, 3, 5])
                    self.assertEqual(data["teacher_anchors"], [4, 10, 16])
                    self.assertEqual((data["aux_limoe_weight"], data["aux_expert_weight"]), (.05, .02))
                    self.assertEqual(data["capture_student_sha256"], digest)
            history = [json.loads(line) for line in (direct/"steps.jsonl").read_text().splitlines()]
            self.assertEqual(history, [read_json(first/"steps.jsonl"), read_json(resumed/"steps.jsonl")])
            direct_weights = load_file(direct/"checkpoint/model.safetensors")
            for key, tensor in load_file(resumed/"checkpoint/model.safetensors").items():
                torch.testing.assert_close(tensor, direct_weights[key], rtol=0, atol=0)

            # A pre-KD on-policy optimizer state can still resume a velocity-only run.
            on_policy = root / "on_policy"
            data = capture_rows(on_policy, dict(meta, pruning_manifest=read_json(student/"pruning_manifest.json"),
                                student_weights_sha256=file_sha256(student/"model.safetensors")), 1, 1)
            old_labels = root / "velocity_labels"
            writer = LabelWriter(old_labels, samples=on_policy, teacher=target["teacher"])
            writer.append(0, plain["v_target"][0])
            writer.finish()
            pure = ("--samples", on_policy, "--labels", old_labels, "--device", "cpu", "--batch-size", 1, "--steps", 1)
            legacy = root / "legacy"
            run_cli(train_opd, *pure, "--student", student, "--output", legacy)
            state_path = legacy / "training_state.pt"
            old = torch.load(state_path, weights_only=True)
            for key in ("aux_limoe_weight", "aux_expert_weight", "teacher_anchors", "student_anchors",
                        "allow_cross_source_capture", "round_start_weights_sha256"):
                del old[key]
            torch.save(old, state_path)
            run_cli(train_opd, *pure, "--resume", "--student", legacy/"checkpoint", "--output", root/"continued")
            self.assertEqual(read_json(root/"continued/summary.json")["capture_run_id"], data["run_id"])
            row = read_json(root/"continued/steps.jsonl")
            self.assertEqual((row["step"], row["loss"], row["limoe_loss"], row["expert_loss"]),
                             (2, row["velocity_loss"], 0., 0.))

    def test_merge_roundtrip_multiple_schedules_and_sources(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            common = dict(config_name="forge", norm_stats_sha256="stats", tokenizer_sha256="tokens")
            inputs, run_ids = [], []
            for n, steps, start, keep in [(2, 5, 2, [0, 4]), (3, 3, 9, [1])]:
                samples, labels = root / f"s{n}", root / f"l{n}"
                meta = dict(**common, student_weights_sha256=f"student{n}", pruning_manifest=dict(
                    transformer_depth=len(keep), keep_layer_indices=keep, teacher_weights_sha256="teacher"))
                capture = capture_rows(samples, meta, n, steps, start)
                teacher = dict(**common, weights_sha256="teacher", checkpoint=f"/machine{n}", transformer_depth=5)
                writer = LabelWriter(labels, samples=samples, teacher=teacher)
                for i in range(n):
                    writer.append(i, np.full(FLOW_SHAPE, 100 + start + i, np.float32))
                writer.finish()
                arrays = create_aux_features(labels / "aux_features", n, 5)
                for i in range(n):
                    arrays["limoe"][i] = start + i
                    for layer in range(5):
                        arrays["expert_layers"][i, layer] = 20 * layer + start + i
                finish_aux_features(labels / "aux_features", arrays, capture, teacher)
                inputs.append((samples, labels))
                run_ids.append(capture["run_id"])
            samples, labels = root / "captures", root / "labels"
            run_cli(merge_captures, "--inputs", *(f"{s}:{l}" for s, l in inputs),
                    "--output-samples", samples, "--output-labels", labels, "--merge-aux-features")
            merged = load_captures(samples)
            self.assertNotIn(merged["run_id"], run_ids)
            self.assertEqual(merged["metadata"]["source_run_ids"], run_ids)
            self.assertIsNone(merged["metadata"]["student_weights_sha256"])
            self.assertEqual(merged["time_counts"], [2, 2, 1, 0, 0])
            target = read_json(labels / "manifest.json")
            self.assertEqual(target["capture_run_id"], merged["run_id"])
            cache = load_aux_features(labels / "aux_features", merged, target["teacher"])
            for source, identity in [(dict(merged, run_id=run_ids[0]), target["teacher"]),
                                     (dict(merged, count=4), target["teacher"]),
                                     (merged, dict(target["teacher"], weights_sha256="other"))]:
                with self.assertRaisesRegex(ValueError, "different capture or teacher"):
                    load_aux_features(labels / "aux_features", source, identity)
            expected = np.array([2, 3, 9, 10, 11])
            for order in (list(range(5)), [4, 1, 2, 0, 3]):
                ids = []
                for batch in iter_labeled_batches(samples, labels, 2, order=order):
                    subset = batch["sample_id"]
                    ids.extend(subset)
                    np.testing.assert_array_equal(batch["x_t"][:, 0, 0], expected[subset])
                    np.testing.assert_array_equal(batch["v_target"][:, 0, 0], expected[subset] + 100)
                    np.testing.assert_array_equal(cache["limoe"][subset, 0, 0], expected[subset])
                    for layer in range(5):
                        np.testing.assert_array_equal(cache["expert_layers"][subset, layer, 0, 0],
                                                      20 * layer + expected[subset])
                self.assertEqual(ids, order)

            def try_merge():
                return merge_captures.merge_captures(inputs, root / "bad_samples", root / "bad_labels",
                                                     merge_aux_features=True)

            path = inputs[1][1] / "aux_features" / "limoe.npy"
            with path.open("ab") as out:
                out.write(b"corrupt")
            with self.assertRaisesRegex(ValueError, "checksum"):
                try_merge()
            path.parent.joinpath("manifest.json").unlink()
            with self.assertRaisesRegex(ValueError, "completion manifest"):
                try_merge()
            velocity_only = root / "velocity_only"
            merge_captures.merge_captures(inputs, root / "samples_only", velocity_only)
            self.assertFalse((velocity_only / "aux_features").exists())
            second = inputs[1][1] / "manifest.json"
            identity = read_json(second)
            identity["teacher"]["weights_sha256"] = "different"
            second.write_text(json.dumps(identity))
            with self.assertRaisesRegex(ValueError, "weights_sha256"):
                try_merge()
            self.assertFalse((root / "bad_samples").exists())
            self.assertFalse((root / "bad_labels").exists())


if __name__ == "__main__":
    unittest.main()
