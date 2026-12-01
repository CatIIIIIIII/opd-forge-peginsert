"""PyTorch port of openpi.models.pi0_force_concat.Pi0GuidanceConcat.

Same architecture as Pi0ForcePytorch (see pi0_force_pytorch.py), except the force
token is concatenated as an extra position onto the prefix sequence before the
limoe block, instead of broadcast-added to every prefix position -- mirrors
pi0_force_concat.py's `jnp.concatenate([prefix_out, force_tokens], axis=1)`.

Note this also shifts the `limoe_out[:, -action_horizon:]` slice window by one
position relative to the broadcast-add variant (the appended force token becomes
the new last position), matching the JAX concat model exactly.
"""

import torch

from openpi.models_pytorch.pi0_force_pytorch import Pi0ForcePytorch


class Pi0ForceConcatPytorch(Pi0ForcePytorch):
    def _fuse_force(self, prefix_out: torch.Tensor, force_tokens: torch.Tensor) -> torch.Tensor:
        return torch.cat([prefix_out, force_tokens], dim=1)
