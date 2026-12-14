"""CPU smoke tests for the paired Forge weight export."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from prune_forge import STACKS, export_checkpoint, select_weights


def synthetic_weights():
    weights = {}
    for stack_id, stack in enumerate(STACKS):
        for i in range(18):
            weights[f"{stack}{i}.self_attn.q_proj.weight"] = stack_id * 100 + i
    weights["paligemma_with_expert.paligemma.model.vision_tower.vision_model.encoder.layers.17.layer_norm1.weight"] = 404
    weights["action_in_proj.bias"] = 505
    weights["limoe.layers.0.weight"] = 606
    return weights


def tiny_model(depth):
    import torch
    from torch import nn

    model = nn.Module()
    paired = model.paligemma_with_expert = nn.Module()
    pali = paired.paligemma = nn.Module()
    pali.model = nn.Module()
    trunk = pali.model.language_model = nn.Module()
    trunk.layers = nn.ModuleList(nn.Linear(2, 2) for _ in range(depth))
    trunk.embed_tokens = nn.Embedding(4, 2)
    pali.lm_head = nn.Linear(2, 4, bias=False)
    pali.lm_head.weight = trunk.embed_tokens.weight
    pali.model.vision_tower = nn.Linear(2, 2)
    paired.gemma_expert = nn.Module()
    expert = paired.gemma_expert.model = nn.Module()
    expert.layers = nn.ModuleList(nn.Linear(2, 3) for _ in range(depth))
    model.action_in_proj = nn.Linear(2, 2)
    with torch.no_grad():
        for i, parameter in enumerate(model.parameters()):
            parameter.fill_(i)
    return model.to(torch.bfloat16)


class WeightSelectionTest(unittest.TestCase):
    def test_sparse_pairs(self):
        weights = synthetic_weights()
        selection, metadata = select_weights(weights, {"format": "pt"}, [0, 6, 17])
        converted = {dst: weights[src] for dst, src in selection.items()}
        self.assertEqual(metadata, {"format": "pt"})
        self.assertEqual(len(converted), 9)
        for i, stack in enumerate(STACKS):
            for new, old in enumerate([0, 6, 17]):
                self.assertEqual(converted[f"{stack}{new}.self_attn.q_proj.weight"], i * 100 + old)
        for name in weights:
            if not name.startswith(STACKS):
                self.assertEqual(converted[name], weights[name])

    def test_full_depth_identity(self):
        weights = synthetic_weights()
        selection, _ = select_weights(weights, {}, list(range(18)))
        self.assertEqual(selection, {name: name for name in weights})

    @unittest.skipUnless(importlib.util.find_spec("torch"), "requires torch")
    def test_strict_torch_state_dict(self):
        import torch

        teacher = tiny_model(18).state_dict()
        for keep in ([0, 6, 17], list(range(18))):
            selection, _ = select_weights(teacher, {}, keep)
            student = tiny_model(len(keep))
            student.load_state_dict({dst: teacher[src] for dst, src in selection.items()}, strict=True)
            for stack in STACKS:
                for new, old in enumerate(keep):
                    self.assertTrue(torch.equal(student.state_dict()[f"{stack}{new}.weight"],
                                                teacher[f"{stack}{old}.weight"]))

    def test_aliases_and_metadata(self):
        weights = synthetic_weights()
        suffix = ".self_attn.q_proj.weight"
        tied = STACKS[0] + "17" + suffix
        canonical = STACKS[0] + "1" + suffix
        del weights[tied]
        metadata = {tied: canonical, "model.embed_tokens.weight": "action_in_proj.bias", "format": "pt"}
        kept, actual = select_weights(weights, metadata, [3, 17])
        self.assertEqual(kept[STACKS[0] + "1" + suffix], canonical)
        self.assertEqual(actual, {"model.embed_tokens.weight": "action_in_proj.bias", "format": "pt"})
        _, actual = select_weights(weights, metadata, [1, 17])
        self.assertEqual(actual[STACKS[0] + "1" + suffix], STACKS[0] + "0" + suffix)

    def test_invalid_layers_and_incomplete_stack(self):
        weights = synthetic_weights()
        for keep in ([], [0, 0], [-1], [18], [17, 0], [True], [1.5]):
            with self.subTest(keep=keep), self.assertRaises(ValueError):
                select_weights(weights, None, keep)
        del weights[f"{STACKS[1]}4.self_attn.q_proj.weight"]
        with self.assertRaisesRegex(ValueError, "Expected teacher layers"):
            select_weights(weights, None, [1, 17])
        weights[f"{STACKS[1]}4.unexpected.weight"] = 1
        with self.assertRaisesRegex(ValueError, "inconsistent parameter names"):
            select_weights(weights, None, [1, 17])

    def test_existing_output_and_missing_teacher(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            old = root / "old"
            old.mkdir()
            marker = old / "keep"
            marker.write_bytes(b"existing result")
            with self.assertRaises(FileExistsError):
                export_checkpoint(root, old, [0], "smoke")
            self.assertEqual(marker.read_bytes(), b"existing result")
            with self.assertRaises(FileNotFoundError):
                export_checkpoint(root, root / "new", [0], "smoke")
            self.assertFalse((root / "new").exists())


@unittest.skipUnless(importlib.util.find_spec("safetensors") and importlib.util.find_spec("torch"),
                     "requires safetensors and torch")
class FileExportTest(unittest.TestCase):
    def test_strict_load_and_assets(self):
        import torch
        from safetensors import safe_open
        from safetensors.torch import load_model, save_model

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            teacher_dir = root / "teacher"
            stats = Path("assets/forge_peg_insert_wrench/norm_stats.json")
            (teacher_dir / stats).parent.mkdir(parents=True)
            (teacher_dir / stats).write_bytes(b'{"norm_stats":{}}\n')
            (teacher_dir / "config.json").write_bytes(b'{"model":"synthetic"}\n')
            teacher = tiny_model(18)
            source = teacher_dir / "model.safetensors"
            save_model(teacher, str(source), metadata={"format": "pt"})
            for keep in ([0, 6, 17], list(range(18))):
                output = root / f"student-{len(keep)}"
                export_checkpoint(teacher_dir, output, keep, "synthetic")
                manifest = json.loads((output / "pruning_manifest.json").read_text())
                self.assertEqual(manifest["format_version"], 1)
                self.assertIs(manifest["paired_stacks"], True)
                self.assertEqual(manifest["transformer_depth"], len(keep))
                self.assertEqual(manifest["keep_layer_indices"], keep)
                self.assertEqual(manifest["teacher_to_student"], {str(old): new for new, old in enumerate(keep)})
                self.assertEqual(manifest["strategy_name"], "synthetic")
                self.assertEqual(manifest["teacher_weights_sha256"], hashlib.sha256(source.read_bytes()).hexdigest())
                self.assertEqual(Path(manifest["teacher_checkpoint"]), teacher_dir)
                for relative in ("config.json", stats):
                    self.assertEqual((output / relative).read_bytes(), (teacher_dir / relative).read_bytes())
                dest = output / "model.safetensors"
                if len(keep) == 18:
                    self.assertEqual(dest.read_bytes(), source.read_bytes())
                with safe_open(dest, framework="pt") as archive:
                    self.assertEqual(archive.metadata()["format"], "pt")
                    self.assertIn("paligemma_with_expert.paligemma.model.language_model.embed_tokens.weight",
                                  archive.metadata())
                student = tiny_model(len(keep))
                load_model(student, str(dest), strict=True)
                teacher_state = teacher.state_dict()
                for name, value in student.state_dict().items():
                    expected = name
                    for stack in STACKS:
                        if name.startswith(stack):
                            idx, _, suffix = name[len(stack):].partition(".")
                            expected = f"{stack}{keep[int(idx)]}.{suffix}"
                    self.assertTrue(torch.equal(value, teacher_state[expected]), name)


if __name__ == "__main__":
    unittest.main()
