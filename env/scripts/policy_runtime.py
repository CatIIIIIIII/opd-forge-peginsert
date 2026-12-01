"""PyTorch ForceVLA runtime loader for Forge PegInsert evaluation and inference.

Loads either:
  - the full 18-layer teacher checkpoint (standard ForceVLA PyTorch layout), or
  - a paired-depth reduced checkpoint carrying a `pruning_manifest.json` file.
"""

import dataclasses
import json
import os
import pathlib
import sys
import time

_MODEL_SRC = str(pathlib.Path(__file__).resolve().parents[1] / "model_src")
if _MODEL_SRC not in sys.path:
    sys.path.insert(0, _MODEL_SRC)

import numpy as np
import safetensors.torch
import torch
import tree
from openpi_client import base_policy as _base_policy

import openpi.models.model as _model
import openpi.models.pi0_force as _pi0_force
import openpi.models.pi0_force_concat as _pi0_force_concat
import openpi.shared.array_typing as at
import openpi.shared.normalize as _normalize
import openpi.transforms as transforms
from openpi.models_pytorch.pi0_force_concat_pytorch import Pi0ForceConcatPytorch
from openpi.models_pytorch.pi0_force_pytorch import Pi0ForcePytorch, make_pytorch_config
from openpi.models_pytorch.pi0_pytorch import make_att_2d_masks


def to_torch_observation(data: dict, device: str) -> _model.Observation:
    """Convert a transformed NumPy observation dict into a PyTorch openpi Observation.

    uint8 HWC images are mapped to float32 [-1, 1] and permuted to CHW for SigLIP's Conv2d.
    """
    images = {}
    for key, value in data["image"].items():
        t = torch.from_numpy(np.asarray(value)).to(device)
        if t.dtype == torch.uint8:
            t = t.float() / 255.0 * 2.0 - 1.0
        else:
            t = t.float()
        images[key] = t.permute(0, 3, 1, 2).contiguous()

    image_masks = {key: torch.from_numpy(np.asarray(value)).to(device) for key, value in data["image_mask"].items()}
    state = torch.from_numpy(np.asarray(data["state"])).float().to(device)

    tokenized_prompt = None
    tokenized_prompt_mask = None
    if "tokenized_prompt" in data:
        tokenized_prompt = torch.from_numpy(np.asarray(data["tokenized_prompt"])).long().to(device)
        tokenized_prompt_mask = torch.from_numpy(np.asarray(data["tokenized_prompt_mask"])).bool().to(device)

    with at.disable_typechecking():
        return _model.Observation(
            images=images,
            image_masks=image_masks,
            state=state,
            tokenized_prompt=tokenized_prompt,
            tokenized_prompt_mask=tokenized_prompt_mask,
        )


def sample_actions_with_noise(model, device, observation, noise, num_steps: int) -> torch.Tensor:
    """Euler ODE flow-matching sampler with an explicit initial noise tensor x_T."""
    bsize = observation.state.shape[0]
    images, img_masks, lang_tokens, lang_masks, state = model._preprocess_observation(observation, train=False)
    prefix_embs, prefix_pad_masks, prefix_att_masks = model.embed_prefix(images, img_masks, lang_tokens, lang_masks)
    prefix_att_2d_masks = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
    prefix_position_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1
    prefix_att_2d_masks_4d = model._prepare_attention_masks_4d(prefix_att_2d_masks)
    model.paligemma_with_expert.paligemma.language_model.config._attn_implementation = "eager"  # noqa: SLF001
    prefix_out, past_key_values = model.paligemma_with_expert.forward(
        attention_mask=prefix_att_2d_masks_4d,
        position_ids=prefix_position_ids,
        past_key_values=None,
        inputs_embeds=[prefix_embs, None],
        use_cache=True,
    )
    prefix_out = prefix_out[0]
    force_tokens = model.compute_force_tokens(state)
    limoe_out = model.limoe(model._fuse_force(prefix_out.to(torch.float32), force_tokens))
    limoe_contrib = limoe_out[:, -model.config.action_horizon :].to(torch.float32)

    dt = torch.tensor(-1.0 / num_steps, dtype=torch.float32, device=device)
    t = torch.tensor(1.0, dtype=torch.float32, device=device)
    x_t = noise
    for _ in range(num_steps):
        v_t = model.denoise_step(
            state, prefix_pad_masks, past_key_values, x_t, t.expand(bsize), limoe_contrib=limoe_contrib
        )
        x_t = x_t + dt * v_t
        t = t + dt
    return x_t


class TorchPolicy(_base_policy.BasePolicy):
    """Batched PyTorch wrapper around ForceVLA with exact OpenPI input/output transforms."""

    def __init__(self, model, device, input_transforms=(), output_transforms=(), sample_kwargs=None, metadata=None):
        self._model = model
        self._device = device
        self._input_transform = transforms.compose(input_transforms)
        self._output_transform = transforms.compose(output_transforms)
        self._sample_kwargs = sample_kwargs or {}
        self._metadata = metadata or {}
        self.generator: torch.Generator | None = None
        self.model_times_ms: list[float] = []

    def _run_model(self, observation: _model.Observation) -> torch.Tensor:
        if str(self._device).startswith("cuda"):
            torch.cuda.synchronize(self._device)
        start = time.monotonic()
        with torch.no_grad():
            if self.generator is None:
                actions = self._model.sample_actions(self._device, observation, **self._sample_kwargs)
            else:
                cfg = self._model.config
                noise = torch.randn(
                    (observation.state.shape[0], cfg.action_horizon, cfg.action_dim),
                    generator=self.generator,
                    device=self.generator.device,
                    dtype=torch.float32,
                )
                actions = sample_actions_with_noise(
                    self._model,
                    self._device,
                    observation,
                    noise,
                    num_steps=int(self._sample_kwargs.get("num_steps", 10)),
                )
        if str(self._device).startswith("cuda"):
            torch.cuda.synchronize(self._device)
        elapsed_ms = (time.monotonic() - start) * 1000.0
        self.model_times_ms.append(elapsed_ms)
        return actions, elapsed_ms

    def infer(self, obs: dict) -> dict:
        return self.infer_batch([obs])[0]

    def infer_batch(self, obs_list: list[dict]) -> list[dict]:
        per_sample = []
        for obs in obs_list:
            inputs = tree.map_structure(lambda x: x, obs)
            inputs = self._input_transform(inputs)
            inputs = tree.map_structure(lambda x: np.asarray(x)[np.newaxis, ...], inputs)
            per_sample.append(inputs)

        batched = tree.map_structure(lambda *xs: np.concatenate(xs, axis=0), *per_sample)
        observation = to_torch_observation(batched, self._device)
        actions, elapsed_ms = self._run_model(observation)

        results = []
        for i, inputs in enumerate(per_sample):
            outputs = {
                "state": inputs["state"],
                "actions": actions[i].to(torch.float32).cpu().numpy(),
            }
            outputs = self._output_transform(outputs)
            outputs["policy_timing"] = {"infer_ms": elapsed_ms / len(per_sample)}
            results.append(outputs)
        return results

    @property
    def metadata(self):
        return self._metadata


def load_torch_policy(
    train_config,
    checkpoint_dir: str,
    device: str,
    denoise_steps: int | None = None,
) -> TorchPolicy:
    """Instantiate ForceVLA (18-layer or paired-depth pruned) and load safetensors + norm stats."""
    model_config = train_config.model
    pytorch_config = make_pytorch_config(model_config)

    manifest_path = os.path.join(checkpoint_dir, "pruning_manifest.json")
    if os.path.isfile(manifest_path):
        with open(manifest_path, encoding="utf-8") as f:
            manifest = json.load(f)
        depth = manifest["transformer_depth"]
        keep = manifest["keep_layer_indices"]
        if (
            manifest.get("format_version") != 1
            or manifest.get("paired_stacks") is not True
            or type(depth) is not int
            or depth != len(keep)
            or keep != sorted(set(keep))
        ):
            raise ValueError(f"Invalid pruning_manifest.json in {checkpoint_dir}")
        pytorch_config = dataclasses.replace(pytorch_config, transformer_depth=depth)

    if isinstance(model_config, _pi0_force_concat.Pi0GuidanceConcatConfig):
        model_cls = Pi0ForceConcatPytorch
    elif isinstance(model_config, _pi0_force.Pi0_GuidanceConfig):
        model_cls = Pi0ForcePytorch
    else:
        raise ValueError(f"Unsupported model config type {type(model_config)}")

    print(
        f"[policy_runtime] Loading {model_cls.__name__} "
        f"(depth={pytorch_config.transformer_depth or 'full'}) from {checkpoint_dir} ...",
        flush=True,
    )
    model = model_cls(pytorch_config).to(device)
    safetensors.torch.load_model(model, os.path.join(checkpoint_dir, "model.safetensors"))
    model.eval()

    data_config = train_config.data.create(train_config.assets_dirs, model_config)
    norm_stats_dir = pathlib.Path(checkpoint_dir) / "assets" / data_config.asset_id
    norm_stats = _normalize.load(norm_stats_dir)

    sample_kwargs = {} if denoise_steps is None else {"num_steps": int(denoise_steps)}
    return TorchPolicy(
        model=model,
        device=device,
        sample_kwargs=sample_kwargs,
        input_transforms=[
            transforms.InjectDefaultPrompt(None),
            *data_config.data_transforms.inputs,
            transforms.Normalize(norm_stats, use_quantiles=data_config.use_quantile_norm),
            *data_config.model_transforms.inputs,
        ],
        output_transforms=[
            *data_config.model_transforms.outputs,
            transforms.Unnormalize(norm_stats, use_quantiles=data_config.use_quantile_norm),
            *data_config.data_transforms.outputs,
        ],
        metadata=train_config.policy_metadata,
    )
