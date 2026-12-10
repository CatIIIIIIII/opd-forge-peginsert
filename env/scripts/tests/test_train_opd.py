"""CPU regression for the teacher velocity target and its trainable student counterpart."""

from contextlib import contextmanager
from importlib import util
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


class ShuffledBatchTests(unittest.TestCase):
    def test_last_partial_batch_keeps_the_matching_teacher_label(self):
        from opd_data import CaptureWriter, FLOW_SHAPE, LabelWriter, RGB_SHAPE, iter_labeled_batches

        with tempfile.TemporaryDirectory() as tmp:
            samples, labels = Path(tmp) / "samples", Path(tmp) / "labels"
            capture = CaptureWriter(samples, denoise_steps=1, metadata={})
            rgb = np.zeros(RGB_SHAPE, dtype=np.uint8)
            for i in range(3):
                obs = dict(image=rgb, wrist_image=rgb, state=np.full(14, i, np.float32), prompt="insert")
                capture.append(obs, np.full(FLOW_SHAPE, i + 1, np.float32), 1.0,
                               query_id=i, episode_id=0, env_id=0, step=5 * i)
            capture.finish()
            target = LabelWriter(labels, samples=samples, teacher={})
            for i in range(3):
                target.append(i, np.full(FLOW_SHAPE, 10 + i, np.float32))
            target.finish()
            batches = list(iter_labeled_batches(samples, labels, 2, order=[2, 0, 1]))
            self.assertEqual([b["sample_id"].tolist() for b in batches], [[2, 0], [1]])
            for batch in batches:
                ids = batch["sample_id"]
                np.testing.assert_array_equal([o["state"][0] for o in batch["observations"]], ids)
                np.testing.assert_array_equal(batch["x_t"][:, 0, 0] - 1, ids)
                np.testing.assert_array_equal(batch["v_target"][:, 0, 0] - 10, ids)
            with self.assertRaises(ValueError):
                list(iter_labeled_batches(samples, labels, 2, order=[2, 2, 0]))


@contextmanager
def tiny_transformers():
    """Keep the real ForceVLA layers, cache, and fusion but shrink the image tower and vocabulary."""
    from openpi.models_pytorch import gemma_pytorch

    paligemma_class = gemma_pytorch.PaliGemmaForConditionalGeneration
    expert_class = gemma_pytorch.GemmaForCausalLM

    def paligemma(config):
        config.text_config.vocab_size = 32
        config.vision_config.hidden_size = 16
        config.vision_config.intermediate_size = 24
        config.vision_config.num_attention_heads = 2
        config.vision_config.num_hidden_layers = 1
        config.vision_config.patch_size = 32
        config.vision_config.projection_dim = config.text_config.hidden_size
        return paligemma_class(config)

    def expert(config):
        config.vocab_size = 32
        return expert_class(config)

    with patch.object(gemma_pytorch, "PaliGemmaForConditionalGeneration", paligemma), \
         patch.object(gemma_pytorch, "GemmaForCausalLM", expert):
        yield


def tiny_student(depth=1, expert_variant="dummy"):
    from openpi.models_pytorch.pi0_force_concat_pytorch import Pi0ForceConcatPytorch
    from openpi.models_pytorch.pi0_force_pytorch import Pi0ForcePytorchConfig

    cfg = Pi0ForcePytorchConfig("float32", "dummy", expert_variant, 32, 50, 48, transformer_depth=depth)
    with tiny_transformers():
        return Pi0ForceConcatPytorch(cfg).eval()


@unittest.skipUnless(all(util.find_spec(dep) for dep in ("flax", "transformers", "safetensors")),
                     "requires the project's model dependencies")
class TrainingVelocityTests(unittest.TestCase):
    def test_sub_bfloat16_updates_survive_checkpoint_and_optimizer_reload(self):
        from safetensors.torch import load_file, load_model, save_file
        from transformers.optimization import Adafactor
        from train_opd import MasterWeights

        def initialize(path):
            # Store more precision in the checkpoint than the live BF16 model can represent.
            model = torch.nn.Linear(3, 2, dtype=torch.bfloat16)
            model.bias.requires_grad_(False)
            load_model(model, path / "model.safetensors")
            weights = MasterWeights(model, path)
            optimizer = Adafactor(weights.master.values(), lr=1e-4, scale_parameter=False, relative_step=False)
            return model, weights, optimizer

        def update(model, weights, optimizer, grad):
            optimizer.zero_grad(set_to_none=True)
            model.weight.grad = grad.to(model.weight.dtype)
            weights.transfer_gradients()
            optimizer.step()
            weights.refresh_model()

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "source"
            (source / "assets").mkdir(parents=True)
            for name in ("config.json", "pruning_manifest.json", "assets/statistics.json"):
                (source / name).write_text("{}\n")
            original = {"weight": torch.full((2, 3), 1.0007), "bias": torch.full((2,), 1.0003)}
            save_file(original, source / "model.safetensors")
            model, weights, optimizer = initialize(source)
            before = model.weight.detach().clone()
            grad = torch.tensor([[1., 2., 3.], [4., 5., 6.]])
            update(model, weights, optimizer, grad)
            self.assertTrue(torch.equal(model.weight, before))  # Each update is smaller than one BF16 spacing.
            self.assertFalse(torch.equal(weights.master["weight"], original["weight"]))
            saved = root / "checkpoint"
            weights.save(source, saved)
            torch.save(optimizer.state_dict(), root / "optimizer.pt")
            disk = load_file(saved / "model.safetensors")
            self.assertTrue(torch.equal(disk["bias"], original["bias"]))
            self.assertTrue(torch.equal(disk["weight"], weights.master["weight"]))
            resumed_model, resumed_weights, resumed_opt = initialize(saved)
            resumed_opt.load_state_dict(torch.load(root / "optimizer.pt", weights_only=True))
            update(model, weights, optimizer, grad.flip((0,)))
            update(resumed_model, resumed_weights, resumed_opt, grad.flip((0,)))
            self.assertTrue(torch.equal(weights.master["weight"], resumed_weights.master["weight"]))

    def test_only_seven_channels_at_all_fifty_positions(self):
        from train_opd import velocity_loss

        predicted = torch.zeros((1, 50, 32), requires_grad=True)
        target = torch.zeros_like(predicted)
        target[0, -1, 6] = 7
        target[..., 7:] = 1e4
        loss = velocity_loss(predicted, target)
        self.assertAlmostEqual(float(loss.detach()), 49 / (50 * 7), places=6)
        loss.backward()
        self.assertEqual(torch.count_nonzero(predicted.grad).item(), 1)
        self.assertLess(float(predicted.grad[0, -1, 6]), 0)

    def test_training_velocity_matches_real_sampler_and_gradients_reach_both_stacks(self):
        from policy_runtime import TorchPolicy
        from train_opd import freeze_student, velocity_loss

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(913)
            model = tiny_student()
            noise = torch.randn(1, 50, 32)
        freeze_student(model)
        policy = TorchPolicy(model, "cpu")
        image = np.full((224, 224, 3), 127, dtype=np.uint8)
        obs = {
            "image": {"base_0_rgb": image, "left_wrist_0_rgb": image + 3, "right_wrist_0_rgb": image * 0},
            "image_mask": {"base_0_rgb": True, "left_wrist_0_rgb": True, "right_wrist_0_rgb": False},
            "state": np.linspace(0, 1, 32, dtype=np.float32),
            "tokenized_prompt": np.array([2, 3, 4]),
            "tokenized_prompt_mask": np.array([True, True, True]),
        }
        _, observation = policy._prepare_batch([obs])
        reference = []
        native_step = model.denoise_step

        def capture(state, mask, cache, x_t, t, **kwargs):
            velocity = native_step(state, mask, cache, x_t, t, **kwargs)
            reference.append((x_t.clone(), t.clone(), velocity.clone()))
            return velocity

        with patch.object(model, "denoise_step", capture):
            model.sample_actions("cpu", observation, noise=noise, num_steps=5)
        x_t, t, expected = reference[2]
        predicted = policy.velocity_tensor([obs], x_t, t)
        torch.testing.assert_close(predicted, expected)
        self.assertTrue(predicted.requires_grad)
        velocity_loss(predicted, torch.zeros_like(predicted)).backward()

        pali = model.paligemma_with_expert.paligemma
        expert = model.paligemma_with_expert.gemma_expert
        self.assertIs(pali.lm_head.weight, pali.language_model.embed_tokens.weight)
        frozen = [*pali.vision_tower.parameters(), pali.lm_head.weight, expert.lm_head.weight]
        for parameter in frozen:
            self.assertFalse(parameter.requires_grad)
            self.assertIsNone(parameter.grad)
        for layer in (pali.language_model.layers[0].self_attn.q_proj,
                      expert.model.layers[0].self_attn.q_proj,
                      pali.model.multi_modal_projector.linear,
                      model.force_in_proj, model.limoe.out_proj, model.action_out_proj):
            grad = layer.weight.grad
            self.assertIsNotNone(grad)
            self.assertTrue(torch.isfinite(grad).all())
            self.assertGreater(float(grad.abs().sum()), 0)


if __name__ == "__main__":
    unittest.main()
