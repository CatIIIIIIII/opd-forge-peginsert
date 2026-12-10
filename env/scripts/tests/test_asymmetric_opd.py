"""CPU coverage for independently pruned Forge checkpoints, cached inference and OPD."""

from contextlib import ExitStack, redirect_stderr
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import io
import json
import sys
import tempfile
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import label_opd
import prune_forge
import train_opd
from flow_sampling import euler_sample
from opd_data import CaptureWriter, capture_pruning_manifest, file_sha256, iter_captures, iter_labeled_batches, load_labels
from test_multidepth_opd import capture_rows, read_json, run_cli
from test_prune_forge import synthetic_weights
from test_train_opd import tiny_transformers


class AsymmetricExportTests(unittest.TestCase):
    def test_nearest_original_layer_and_shallower_ties(self):
        self.assertEqual(prune_forge.nearest_kv_map([2, 8], [0, 5, 6, 17]), [0, 0, 1, 1])
        self.assertEqual(prune_forge.nearest_kv_map([0, 6, 11, 17], [0, 2, 4, 6, 8, 9, 11, 13, 15, 17]),
                         [0, 0, 1, 1, 1, 2, 2, 2, 3, 3])

    def test_cli_requires_exactly_one_complete_selection(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "student"
            for options, error in (
                ([], "required"), (["--keep-vlm-layers", 0], "together"), (["--keep-expert-layers", 1], "required"),
                (["--keep-layers", 0, "--keep-expert-layers", 1], "together"),
                (["--keep-layers", 0, "--keep-vlm-layers", 0, "--keep-expert-layers", 0], "not allowed"),
                (["--keep-vlm-layers", 4, 1, "--keep-expert-layers", 0], "strictly increasing"),
                (["--keep-vlm-layers", 0, "--keep-expert-layers", 18], "integer indices"),
            ):
                stderr = io.StringIO()
                with self.subTest(options=options), redirect_stderr(stderr), self.assertRaises(SystemExit) as err:
                    run_cli(prune_forge, "--teacher", tmp, "--output", output, "--strategy-name", "test", *options)
                self.assertNotEqual(err.exception.code, 0)
                self.assertIn(error, stderr.getvalue())
                self.assertFalse(output.exists())

    @unittest.skipUnless(find_spec("safetensors"), "requires safetensors")
    def test_cli_manifest_and_export_when_only_one_stack_is_full(self):
        from safetensors.torch import load_file, save_file

        with tempfile.TemporaryDirectory() as tmp:
            teacher = Path(tmp) / "teacher"
            stats = teacher / "assets/forge_peg_insert_wrench/norm_stats.json"
            stats.parent.mkdir(parents=True)
            stats.write_text('{"norm_stats": {}}')
            (teacher / "config.json").write_text("{}")
            source = {k: torch.tensor(v) for k, v in synthetic_weights().items()}
            save_file(source, teacher / "model.safetensors")
            common = dict(format_version=1, teacher_checkpoint=str(teacher), strategy_name="test",
                          teacher_weights_sha256=file_sha256(teacher / "model.safetensors"))
            full, sparse = list(range(18)), [1, 5]
            for vlm, expert, paired in ((full, sparse, False), (sparse, full, False), (sparse, sparse, True)):
                out = Path(tmp) / f"student-{len(vlm)}-{len(expert)}"
                opts = ["--keep-layers", *vlm] if paired else ["--keep-vlm-layers", *vlm, "--keep-expert-layers", *expert]
                run_cli(prune_forge, "--teacher", teacher, "--output", out, "--strategy-name", "test", *opts)
                vm = {str(old): i for i, old in enumerate(vlm)}
                em = {str(old): i for i, old in enumerate(expert)}
                if paired:
                    expected = dict(transformer_depth=len(vlm), keep_layer_indices=vlm, teacher_to_student=vm)
                else:
                    expected = dict(vlm_depth=len(vlm), expert_depth=len(expert),
                                    vlm_layer_indices=vlm, expert_layer_indices=expert,
                                    vlm_teacher_to_student=vm, expert_teacher_to_student=em,
                                    expert_to_vlm_kv_map=prune_forge.nearest_kv_map(vlm, expert))
                self.assertEqual(read_json(out / "pruning_manifest.json"), dict(common, paired_stacks=paired, **expected))
                weights = load_file(out / "model.safetensors")
                expected_weights = {k: v for k, v in source.items() if not k.startswith(prune_forge.STACKS)}
                for stack, indices in zip(prune_forge.STACKS, (vlm, expert), strict=True):
                    for new, old in enumerate(indices):
                        expected_weights[f"{stack}{new}.self_attn.q_proj.weight"] = source[f"{stack}{old}.self_attn.q_proj.weight"]
                self.assertEqual(weights, expected_weights)


@unittest.skipUnless(all(find_spec(dep) for dep in ("flax", "transformers", "safetensors")),
                     "requires the project's model dependencies")
class AsymmetricModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import policy_runtime
        from openpi.models import gemma, tokenizer
        from openpi.training.config import get_config
        from safetensors.torch import save_model

        ctx = ExitStack()
        cls.addClassCleanup(ctx.close)
        cls.root = Path(ctx.enter_context(tempfile.TemporaryDirectory()))
        ctx.callback(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        ctx.enter_context(torch.random.fork_rng(devices=[]))
        torch.manual_seed(109)
        cls.config = get_config("forcevla_forge_lora_concat_stage2_wrench")
        base = replace(gemma.get_config("dummy"), depth=18, head_dim=8, mlp_dim=16)
        ctx.enter_context(patch.object(gemma, "get_config", side_effect=lambda variant:
                                       replace(base, width=1024) if "300m" in variant else base))
        ctx.enter_context(tiny_transformers())
        token = cls.root / "tokenizer"
        token.write_bytes(b"tiny tokenizer")
        for module in (label_opd, train_opd):
            ctx.enter_context(patch.object(module, "tokenizer_path", return_value=token))
        tokens = ctx.enter_context(patch.object(tokenizer, "PaligemmaTokenizer"))
        tokens.return_value.tokenize.return_value = np.array([2, 3]), np.array([True, True])
        teacher = cls.root / "teacher"
        stats = teacher / "assets/forge_peg_insert_wrench/norm_stats.json"
        stats.parent.mkdir(parents=True)
        stats.write_text('{"norm_stats": {}}')
        (teacher / "config.json").write_text("{}")
        # Store FP32 teacher weights and exercise the normal mixed-precision runtime and FP32 masters.
        cfg = replace(policy_runtime.make_pytorch_config(cls.config.model), dtype="float32")
        save_model(policy_runtime.Pi0ForceConcatPytorch(cfg), teacher / "model.safetensors")
        cls.student = cls.root / "student"
        cls.manifest = prune_forge.export_checkpoint(teacher, cls.student, strategy_name="asym_2_4",
                                                     vlm_keep=[2, 10], expert_keep=[1, 6, 8, 17])
        cls.samples, cls.labels = cls.root / "samples", cls.root / "labels"
        cls.student_hash = file_sha256(cls.student / "model.safetensors")
        metadata = dict(config_name=cls.config.name, tokenizer_sha256=file_sha256(token),
                        norm_stats_sha256=file_sha256(stats), student_weights_sha256=cls.student_hash,
                        pruning_manifest=capture_pruning_manifest(cls.student, None, cls.student_hash))
        cls.capture = capture_rows(cls.samples, metadata, count=3, steps=3)
        run_cli(label_opd, "--samples", cls.samples, "--teacher", teacher, "--output", cls.labels,
                "--save-aux-features", "--verify-count", 1, "--device", "cpu")

    def test_config_depths_routing_and_joint_forward_guard(self):
        import policy_runtime
        from openpi.models_pytorch.pi0_force_pytorch import ReadOnlyKV

        cfg = replace(policy_runtime.make_pytorch_config(self.config.model), transformer_depth=2)
        build = policy_runtime.Pi0ForceConcatPytorch
        for overrides in (dict(vlm_depth=True), dict(vlm_depth=0), dict(expert_depth=19), dict(expert_depth=3),
                          dict(expert_to_vlm_kv_map=(0,)), dict(expert_to_vlm_kv_map=(0, 2)),
                          dict(expert_to_vlm_kv_map=(False, 1))):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                build(replace(cfg, **overrides))
        marker = object()
        self.assertIs(build(cfg).route_past_key_values(marker), marker)
        with self.assertRaisesRegex(TypeError, "DynamicCache"):
            ReadOnlyKV(marker, (0,))
        for changes in [dict(expert_depth=3, expert_to_vlm_kv_map=(0, 0, 1)), dict(expert_to_vlm_kv_map=(1, 0))]:
            with self.assertRaisesRegex(NotImplementedError, "Joint forward"):
                build(replace(cfg, **changes))(None, None)
        # Identity routing keeps the existing joint training path available.
        _, row, _, _ = next(iter_captures(self.samples))
        policy = policy_runtime.load_torch_policy(self.config, str(self.student), "cpu")
        _, obs = policy._prepare_batch([row])
        noise = torch.zeros(1, 50, 32)
        model = build(replace(cfg, expert_to_vlm_kv_map=(0, 1))).eval()
        with torch.no_grad():
            self.assertTrue(torch.isfinite(model(obs, noise, noise, torch.ones(1))).all())

    def test_loader_rejects_invalid_manifests(self):
        import policy_runtime

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "pruning_manifest.json"
            for key, value in (("format_version", 2), ("paired_stacks", 0), ("vlm_depth", 3), ("expert_depth", True),
                               ("vlm_layer_indices", [10, 2]), ("expert_layer_indices", [0, 1, 2, 18]),
                               ("expert_to_vlm_kv_map", None), ("expert_to_vlm_kv_map", [0, 1]),
                               ("expert_to_vlm_kv_map", [0, 0, True, 1]), ("expert_to_vlm_kv_map", [0, 0, 2, 1])):
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    path.write_text(json.dumps(dict(self.manifest, **{key: value})))
                    policy_runtime.load_torch_policy(self.config, tmp, "cpu")

    def test_cache_identity_gradients_and_five_step_sampler_parity(self):
        import policy_runtime
        from openpi.models_pytorch.pi0_force_pytorch import ReadOnlyKV

        policy = policy_runtime.load_torch_policy(self.config, str(self.student), "cpu", 5)
        model = policy._model
        train_opd.freeze_student(model)
        pair = model.paligemma_with_expert
        self.assertEqual((len(pair.paligemma.language_model.layers), len(pair.gemma_expert.model.layers)), (2, 4))
        _, row, _, _ = next(iter_captures(self.samples))
        _, obs = policy._prepare_batch([row])
        with patch.object(model, "route_past_key_values", wraps=model.route_past_key_values) as route:
            step = policy_runtime.prepare_velocity(model, obs)
        (source,), _ = route.call_args
        view = step.args[2]
        self.assertIsInstance(view, ReadOnlyKV)
        self.assertEqual(len(view), 4)
        for i, j in enumerate([0, 0, 1, 1]):
            self.assertEqual(view.get_seq_length(i), source.get_seq_length(j))
            for routed, original in zip(view[i], source[j], strict=True):
                self.assertIs(routed, original)
        self.assertEqual(view.get_seq_length(), source.get_seq_length(0))
        with self.assertRaisesRegex(RuntimeError, "read-only"):
            view.update(None, None, 0)
        before = [(tensor, tensor.detach().clone(), tensor._version) for layer in source for tensor in layer]
        for tensor, _, _ in before:
            tensor.retain_grad()
        noise = torch.randn(1, 50, 32)
        t = torch.tensor([0.6])
        with torch.no_grad():
            inference_step = policy_runtime.prepare_velocity(model, obs)
            actions, _ = euler_sample(inference_step, noise, 5)
            native = model.sample_actions("cpu", obs, noise=noise, num_steps=5)
            torch.testing.assert_close(actions, native, rtol=0, atol=0)
            np.testing.assert_array_equal(policy.predict_velocity([row], noise, t), inference_step(noise, t).numpy())
            euler_sample(step, noise, 5)  # Exercise repeated reads of the tracked source cache.
        vel = step(noise, t)
        vel.square().mean().backward()
        for current, (original, snapshot, version) in zip((t for kv in source for t in kv), before, strict=True):
            self.assertIs(current, original)
            self.assertEqual(current._version, version)
            self.assertTrue(torch.equal(current, snapshot))
            self.assertTrue(torch.isfinite(current.grad).all() and current.grad.abs().sum() > 0)
        for block in (*pair.paligemma.language_model.layers, *pair.gemma_expert.model.layers):
            grad = block.self_attn.q_proj.weight.grad
            self.assertTrue(torch.isfinite(grad).all() and grad.abs().sum() > 0)
        self.assertTrue(all(p.grad is None for p in pair.paligemma.vision_tower.parameters()))

    def test_capture_provenance_and_teacher_guard(self):
        args = SimpleNamespace(student=self.student, allow_cross_source_capture=False)
        teacher = load_labels(self.labels, self.capture)["teacher"]
        for key, wrong in (("paired_stacks", True), ("vlm_depth", 3), ("expert_depth", 2),
                           ("vlm_layer_indices", [2, 11]), ("expert_layer_indices", [1, 6, 9, 17]),
                           ("expert_to_vlm_kv_map", [0, 1, 1, 1])):
            with self.subTest(key=key):
                selection = dict(self.manifest, **{key: wrong})
                other = dict(self.capture, metadata=dict(self.capture["metadata"], pruning_manifest=selection))
                with self.assertRaisesRegex(ValueError, key):
                    train_opd.check_provenance(args, other, self.student_hash, None, self.manifest, teacher)
                cross_source = SimpleNamespace(student=self.student, allow_cross_source_capture=True)
                self.assertEqual(train_opd.check_provenance(cross_source, other, self.student_hash, None,
                                                            self.manifest, teacher), self.student_hash)
        with self.assertRaisesRegex(ValueError, "paired_stacks"):
            label_opd.teacher_identity(self.student, {}, None, None)

    def test_collect_label_and_merge_asymmetric_policy_output(self):
        import policy_runtime
        from merge_captures import merge_captures

        policy = policy_runtime.load_torch_policy(self.config, str(self.student), "cpu", 5)
        policy.generator = torch.Generator().manual_seed(84)
        samples, labels = self.root / "rollout", self.root / "rollout-labels"
        writer = CaptureWriter(samples, denoise_steps=5, metadata=self.capture["metadata"])
        _, obs, _, _ = next(iter_captures(self.samples))
        for query in range(2):
            result, = policy.infer_batch([obs], capture_step=query)
            writer.append(obs, result["x_t"], result["t"], query_id=query, episode_id=0, env_id=0, step=5*query)
        writer.finish()
        run_cli(label_opd, "--samples", samples, "--teacher", self.root / "teacher", "--output", labels, "--device", "cpu")
        out, targets = self.root / "merged", self.root / "merged-labels"
        merged = merge_captures([(self.samples, self.labels), (samples, labels)], out, targets)
        self.assertEqual(merged["metadata"]["pruning_manifest"], self.manifest)
        batch, = iter_labeled_batches(out, targets, merged["count"])
        np.testing.assert_array_equal(batch["x_t"][-1], result["x_t"])
        self.assertEqual(batch["t"][-1], result["t"])

    def test_training_velocity_intermediate_kd_and_exact_resume(self):
        from safetensors.torch import load_file

        args = ("--samples", self.samples, "--labels", self.labels, "--device", "cpu", "--batch-size", 1)
        vel, first, resumed, direct = (self.root / key for key in ("velocity", "first", "resumed", "direct"))
        run_cli(train_opd, *args, "--student", self.student, "--steps", 1, "--output", vel)
        plain = read_json(vel / "steps.jsonl")
        self.assertEqual(plain["loss"], plain["velocity_loss"])
        self.assertEqual((plain["limoe_loss"], plain["expert_loss"]), (0, 0))
        args += ("--aux-limoe-weight", 0.05, "--aux-expert-weight", 0.02)
        run_cli(train_opd, *args, "--student", self.student, "--steps", 1, "--output", first)
        run_cli(train_opd, *args, "--student", first / "checkpoint", "--resume", "--steps", 1, "--output", resumed)
        run_cli(train_opd, *args, "--student", self.student, "--steps", 2, "--output", direct)
        history = [json.loads(line) for line in (direct / "steps.jsonl").read_text().splitlines()]
        self.assertEqual(history, [read_json(first / "steps.jsonl"), read_json(resumed / "steps.jsonl")])
        for row in history:
            self.assertTrue(np.isfinite(row["grad_norm"]) and row["grad_norm"] > 0)
            self.assertGreater(min(row["expert_loss"], row["limoe_loss"]), 0)
            self.assertAlmostEqual(row["loss"], row["velocity_loss"] + .05*row["limoe_loss"] + .02*row["expert_loss"], places=5)
        summary = read_json(resumed / "summary.json")
        self.assertEqual((summary["student_anchors"], summary["teacher_anchors"]), ([0, 2, 3], [1, 8, 17]))
        self.assertEqual(read_json(resumed / "checkpoint/pruning_manifest.json"), self.manifest)
        actual = load_file(resumed / "checkpoint/model.safetensors")
        expected = load_file(direct / "checkpoint/model.safetensors")
        self.assertEqual(actual.keys(), expected.keys())
        for key in expected:
            self.assertTrue(torch.equal(actual[key], expected[key]), key)
        original = load_file(self.student / "model.safetensors")
        for stack in prune_forge.STACKS:
            key = f"{stack}0.self_attn.q_proj.weight"
            self.assertFalse(torch.equal(actual[key], original[key]), key)
        for key in original:
            if "vision_tower" in key or "embed_tokens" in key or "lm_head" in key:
                self.assertTrue(torch.equal(actual[key], original[key]), key)


if __name__ == "__main__":
    unittest.main()
