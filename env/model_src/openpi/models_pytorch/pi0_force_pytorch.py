"""PyTorch port of openpi.models.pi0_force.Pi0_Guidance (the ForceVLA force-aware pi0).

Mirrors the JAX implementation in ForceVLA/src/openpi/models/pi0_force.py exactly:
  - `force_in_proj`: Linear(6, paligemma_width) projecting the 6-dim force reading
    (state[:, 7:13]) into the PaliGemma embedding width.
  - `limoe`: a LIMoEBlock (see limoe_pytorch.py) applied to
    (prefix_transformer_output + force_tokens), broadcasting the single force
    token across the whole prefix (image + language) sequence.
  - The limoe output's last `action_horizon` positions are added to the action
    expert's suffix output before the final `action_out_proj`, both during the
    training forward pass and at every step of the flow-matching denoising loop.

This class only adds the force-aware branch on top of `PI0Pytorch` — everything
else (PaliGemma+expert transformer, action_in_proj, state_proj, etc.) is
inherited unchanged, so a checkpoint converted for the base 6 weight groups
loads here with `strict=False` and only `force_in_proj`/`limoe` remain at
their random (or explicitly zeroed) init.
"""

import dataclasses

import torch
import torch.nn.functional as F
from transformers import DynamicCache

import openpi.models.gemma as _gemma
from openpi.models_pytorch.limoe_pytorch import LIMoEBlockPytorch
from openpi.models_pytorch.pi0_pytorch import PI0Pytorch, make_att_2d_masks


@dataclasses.dataclass(frozen=True)
class Pi0ForcePytorchConfig:
    """Adapter between ForceVLA's JAX-only `Pi0_GuidanceConfig` (openpi.models.pi0_force,
    which extends `_model.BaseModelConfig` directly, not `Pi0Config`) and the fields
    `PI0Pytorch.__init__` actually needs (mirrors `openpi.models.pi0_config.Pi0Config`).
    """

    dtype: str
    paligemma_variant: str
    action_expert_variant: str
    action_dim: int
    action_horizon: int
    max_token_len: int
    pi05: bool = False
    discrete_state_input: bool = False
    pytorch_compile_mode: str | None = None  # None avoids torch.compile for now; see PI0Pytorch.__init__
    transformer_depth: int | None = None  # paired, physically reduced transformer stacks
    vlm_depth: int | None = None
    expert_depth: int | None = None
    expert_to_vlm_kv_map: tuple[int, ...] | None = None


class ReadOnlyKV:
    """Expose the selected VLM prefix tensors in expert-layer order without copying them."""

    def __init__(self, source, mapping):
        if not isinstance(source, DynamicCache):
            raise TypeError(f"Expected patched Gemma to produce DynamicCache, got {type(source)}")
        self.entries = tuple(source[i] for i in mapping)

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, index):
        return self.entries[index]

    def get_seq_length(self, layer_idx=0):
        return self[layer_idx][0].shape[-2]

    def update(self, *args, **kwargs):
        raise RuntimeError("Expert attempted to update the read-only prefix KV cache")


def make_pytorch_config(jax_model_config) -> Pi0ForcePytorchConfig:
    """Build a Pi0ForcePytorchConfig from a JAX `pi0_force.Pi0_GuidanceConfig` instance."""
    return Pi0ForcePytorchConfig(
        dtype=jax_model_config.dtype,
        paligemma_variant=jax_model_config.paligemma_variant,
        action_expert_variant=jax_model_config.action_expert_variant,
        action_dim=jax_model_config.action_dim,
        action_horizon=jax_model_config.action_horizon,
        max_token_len=jax_model_config.max_token_len,
    )


class Pi0ForcePytorch(PI0Pytorch):
    def __init__(self, config):
        super().__init__(config)
        if self.pi05:
            raise NotImplementedError("Pi0ForcePytorch mirrors pi0_force.py, which only supports pi0 (not pi05).")

        paligemma_config = _gemma.get_config(config.paligemma_variant)
        action_expert_config = _gemma.get_config(config.action_expert_variant)

        self.force_in_proj = torch.nn.Linear(6, paligemma_config.width)
        self.limoe = LIMoEBlockPytorch(
            mlp_dim=paligemma_config.width,
            num_heads=paligemma_config.num_heads,
            out_dim=action_expert_config.width,
            num_experts=4,
            num_top_k=1,
        )

    def route_past_key_values(self, past_key_values):
        if self.expert_to_vlm_kv_map is None:
            return past_key_values
        return ReadOnlyKV(past_key_values, self.expert_to_vlm_kv_map)

    def compute_force_tokens(self, state: torch.Tensor) -> torch.Tensor:
        """state[:, 7:13] (6-dim force reading) -> [b, 1, paligemma_width]."""
        force = state[:, 7:13]
        if self.force_in_proj.weight.dtype == torch.float32:
            force = force.to(torch.float32)
        return self.force_in_proj(force)[:, None, :]

    def _fuse_force(self, prefix_out: torch.Tensor, force_tokens: torch.Tensor) -> torch.Tensor:
        """Broadcast-add fusion (default): add the single force token to every prefix
        position. Overridden by Pi0ForceConcatPytorch for the concat fusion variant.
        """
        return prefix_out + force_tokens

    def forward(self, observation, actions, noise=None, time=None) -> torch.Tensor:
        """Training forward pass; identical to PI0Pytorch.forward but threading the
        force-aware limoe branch through prefix_out before the final action projection.
        """
        if (self.vlm_depth != self.expert_depth
                or self.expert_to_vlm_kv_map not in (None, tuple(range(self.vlm_depth)))):
            raise NotImplementedError("Joint forward requires equal depths and identity KV routing. "
                                      "Use the cached velocity path for asymmetric OPD training.")
        images, img_masks, lang_tokens, lang_masks, state = self._preprocess_observation(observation, train=True)

        if noise is None:
            noise = self.sample_noise(actions.shape, actions.device)
        if time is None:
            time = self.sample_time(actions.shape[0], actions.device)

        time_expanded = time[:, None, None]
        x_t = time_expanded * noise + (1 - time_expanded) * actions
        u_t = noise - actions

        prefix_embs, prefix_pad_masks, prefix_att_masks = self.embed_prefix(images, img_masks, lang_tokens, lang_masks)
        suffix_embs, suffix_pad_masks, suffix_att_masks, adarms_cond = self.embed_suffix(state, x_t, time)
        if self.paligemma_with_expert.paligemma.language_model.layers[0].self_attn.q_proj.weight.dtype == torch.bfloat16:
            suffix_embs = suffix_embs.to(dtype=torch.bfloat16)
            prefix_embs = prefix_embs.to(dtype=torch.bfloat16)

        pad_masks = torch.cat([prefix_pad_masks, suffix_pad_masks], dim=1)
        att_masks = torch.cat([prefix_att_masks, suffix_att_masks], dim=1)
        att_2d_masks = make_att_2d_masks(pad_masks, att_masks)
        position_ids = torch.cumsum(pad_masks, dim=1) - 1
        att_2d_masks_4d = self._prepare_attention_masks_4d(att_2d_masks)

        def forward_func(prefix_embs, suffix_embs, att_2d_masks_4d, position_ids, adarms_cond):
            (prefix_out, suffix_out), _ = self.paligemma_with_expert.forward(
                attention_mask=att_2d_masks_4d,
                position_ids=position_ids,
                past_key_values=None,
                inputs_embeds=[prefix_embs, suffix_embs],
                use_cache=False,
                adarms_cond=[None, adarms_cond],
            )
            return prefix_out, suffix_out

        prefix_out, suffix_out = self._apply_checkpoint(
            forward_func, prefix_embs, suffix_embs, att_2d_masks_4d, position_ids, adarms_cond
        )

        suffix_out = suffix_out[:, -self.config.action_horizon :]
        suffix_out = suffix_out.to(dtype=torch.float32)

        force_tokens = self.compute_force_tokens(state)  # [b, 1, paligemma_width]
        limoe_out = self.limoe(self._fuse_force(prefix_out.to(torch.float32), force_tokens))
        limoe_contrib = limoe_out[:, -self.config.action_horizon :].to(torch.float32)

        def action_out_proj_func(x):
            return self.action_out_proj(x)

        v_t = self._apply_checkpoint(action_out_proj_func, suffix_out + limoe_contrib)

        return F.mse_loss(u_t, v_t, reduction="none")

    @torch.no_grad()
    def sample_actions(self, device, observation, noise=None, num_steps=10) -> torch.Tensor:
        """Inference forward pass; identical to PI0Pytorch.sample_actions but computing
        the force-aware limoe contribution once (it is constant across the denoising
        loop, since it only depends on `state`, not on `x_t`/`timestep`) and adding it
        at every denoising step.
        """
        bsize = observation.state.shape[0]
        if noise is None:
            actions_shape = (bsize, self.config.action_horizon, self.config.action_dim)
            noise = self.sample_noise(actions_shape, device)

        images, img_masks, lang_tokens, lang_masks, state = self._preprocess_observation(observation, train=False)

        prefix_embs, prefix_pad_masks, prefix_att_masks = self.embed_prefix(images, img_masks, lang_tokens, lang_masks)
        prefix_att_2d_masks = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
        prefix_position_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1
        prefix_att_2d_masks_4d = self._prepare_attention_masks_4d(prefix_att_2d_masks)
        self.paligemma_with_expert.paligemma.language_model.config._attn_implementation = "eager"  # noqa: SLF001

        prefix_out, past_key_values = self.paligemma_with_expert.forward(
            attention_mask=prefix_att_2d_masks_4d,
            position_ids=prefix_position_ids,
            past_key_values=None,
            inputs_embeds=[prefix_embs, None],
            use_cache=True,
        )
        prefix_out = prefix_out[0]  # [prefix_output, suffix_output(None)] -> prefix_output
        past_key_values = self.route_past_key_values(past_key_values)

        force_tokens = self.compute_force_tokens(state)
        limoe_out = self.limoe(self._fuse_force(prefix_out.to(torch.float32), force_tokens))
        limoe_contrib = limoe_out[:, -self.config.action_horizon :].to(torch.float32)

        dt = -1.0 / num_steps
        dt = torch.tensor(dt, dtype=torch.float32, device=device)

        x_t = noise
        time = torch.tensor(1.0, dtype=torch.float32, device=device)
        while time >= -dt / 2:
            expanded_time = time.expand(bsize)
            v_t = self.denoise_step(
                state,
                prefix_pad_masks,
                past_key_values,
                x_t,
                expanded_time,
                limoe_contrib=limoe_contrib,
            )
            x_t = x_t + dt * v_t
            time += dt
        return x_t

    def denoise_step(
        self,
        state,
        prefix_pad_masks,
        past_key_values,
        x_t,
        timestep,
        limoe_contrib=None,
    ):
        """Same as PI0Pytorch.denoise_step, plus adding the (precomputed, constant)
        force-aware limoe_contrib before the final action projection.
        """
        suffix_embs, suffix_pad_masks, suffix_att_masks, adarms_cond = self.embed_suffix(state, x_t, timestep)

        suffix_len = suffix_pad_masks.shape[1]
        batch_size = prefix_pad_masks.shape[0]
        prefix_len = prefix_pad_masks.shape[1]

        prefix_pad_2d_masks = prefix_pad_masks[:, None, :].expand(batch_size, suffix_len, prefix_len)
        suffix_att_2d_masks = make_att_2d_masks(suffix_pad_masks, suffix_att_masks)
        full_att_2d_masks = torch.cat([prefix_pad_2d_masks, suffix_att_2d_masks], dim=2)

        prefix_offsets = torch.sum(prefix_pad_masks, dim=-1)[:, None]
        position_ids = prefix_offsets + torch.cumsum(suffix_pad_masks, dim=1) - 1

        full_att_2d_masks_4d = self._prepare_attention_masks_4d(full_att_2d_masks)
        self.paligemma_with_expert.gemma_expert.model.config._attn_implementation = "eager"  # noqa: SLF001

        outputs_embeds, _ = self.paligemma_with_expert.forward(
            attention_mask=full_att_2d_masks_4d,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=[None, suffix_embs],
            use_cache=False,
            adarms_cond=[None, adarms_cond],
        )

        suffix_out = outputs_embeds[1]
        suffix_out = suffix_out[:, -self.config.action_horizon :]
        suffix_out = suffix_out.to(dtype=torch.float32)
        if limoe_contrib is not None:
            suffix_out = suffix_out + limoe_contrib
        return self.action_out_proj(suffix_out)
