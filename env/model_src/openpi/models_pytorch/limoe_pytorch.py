"""PyTorch port of openpi.models.limoe_simple.LIMoEBlock.

The JAX original (limoe_simple.py) builds its sparse MoE layer on Google's
`flaxformer.architectures.moe` library: token-choice scatter routing with
per-expert capacity factors and all-to-all dispatch, designed for TPU pods.
There is no direct PyTorch equivalent of that machinery, and at this scale
(4 experts, single GPU, modest sequence lengths) there is no need for it: a
dense top-1 MoE (every expert runs on every token; only the selected expert's
output is kept) is functionally equivalent to "tokens choose, capacity
factor >= 1, nothing dropped" and far simpler to implement and debug.

The expert MLP hidden width defaults to mlp_ratio=1.0 (expert_dim == hidden_dim),
matching flaxformer's `dense.MlpBlock` as actually called in pi0_force.py's
LIMoEBlock (`dense.MlpBlock(use_bias=True, dtype=self.dtype)`, no intermediate_dim
override -- verified against a real trained checkpoint's
`limoe/MlpBlock_0/wi/kernel` shape, which is (num_experts, hidden_dim, hidden_dim),
not (num_experts, hidden_dim, 4*hidden_dim)).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class Encoder1DBlockPytorch(nn.Module):
    """Self-attention + MLP transformer block. Mirrors limoe_simple.Encoder1DBlock."""

    def __init__(self, mlp_dim: int, num_heads: int, dropout_rate: float = 0.1):
        super().__init__()
        self.encoder_in_norm = nn.LayerNorm(mlp_dim)
        self.attn = nn.MultiheadAttention(mlp_dim, num_heads, dropout=dropout_rate, batch_first=True)
        self.encoder_out_norm = nn.LayerNorm(mlp_dim)
        self.mlp_fc1 = nn.Linear(mlp_dim, mlp_dim)
        self.mlp_fc2 = nn.Linear(mlp_dim, mlp_dim)
        self.dropout = nn.Dropout(dropout_rate)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.encoder_in_norm(x)
        y, _ = self.attn(y, y, y, need_weights=False)
        y = self.dropout(y)
        x = x + y

        y = self.encoder_out_norm(x)
        y = self.mlp_fc1(y)
        # flax.linen.gelu defaults to approximate=True (tanh approximation); this
        # local MlpBlock (limoe_simple.py) calls plain `nn.gelu(x)`, so match that
        # default -- PyTorch's F.gelu defaults to the exact erf-based variant instead.
        y = F.gelu(y, approximate="tanh")
        y = self.dropout(y)
        y = self.mlp_fc2(y)
        y = self.dropout(y)
        return x + y


class DenseTop1MoE(nn.Module):
    """Dense (non-distributed) reimplementation of limoe_simple.MoeLayer for a single GPU.

    Computes every expert on every token (no capacity limit, nothing dropped) and
    combines with the softmax router weight of the single top-1 selected expert.
    Functionally equivalent to token-choice top-1 routing with capacity_factor >= 1.
    """

    def __init__(self, hidden_dim: int, num_experts: int = 4, mlp_ratio: float = 1.0):
        super().__init__()
        self.num_experts = num_experts
        self.router = nn.Linear(hidden_dim, num_experts)
        expert_dim = int(hidden_dim * mlp_ratio)
        # flaxformer.components.dense.MlpBlock defaults to `activations=('relu',)`,
        # and pi0_force.py's `expert = dense.MlpBlock(use_bias=True, dtype=...)` does
        # not override it -- the MoE experts use ReLU, not GELU (confirmed by diffing
        # JAX vs PyTorch limoe outputs on identical inputs: routing decisions matched
        # exactly, so the discrepancy traced back to this activation mismatch).
        self.experts = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(hidden_dim, expert_dim),
                    nn.ReLU(),
                    nn.Linear(expert_dim, hidden_dim),
                )
                for _ in range(num_experts)
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [b, s, h]
        router_logits = self.router(x.float())  # router stays fp32, matches JAX router dtype
        weights = F.softmax(router_logits, dim=-1)
        top1_weight, top1_idx = weights.max(dim=-1)  # [b, s]
        top1_weight = top1_weight.to(x.dtype)

        out = torch.zeros_like(x)
        for e in range(self.num_experts):
            mask = top1_idx == e
            if not mask.any():
                continue
            expert_out = self.experts[e](x)
            out = out + expert_out * mask.unsqueeze(-1) * top1_weight.unsqueeze(-1)
        return out


class LIMoEBlockPytorch(nn.Module):
    """PyTorch port of limoe_simple.LIMoEBlock (dense MoE variant, see DenseTop1MoE)."""

    def __init__(
        self,
        mlp_dim: int,
        num_heads: int,
        out_dim: int,
        num_experts: int = 4,
        num_top_k: int = 1,
        dropout_rate: float = 0.1,
    ):
        super().__init__()
        if num_top_k != 1:
            raise NotImplementedError("DenseTop1MoE only supports top-1 routing.")
        self.encoderblock = Encoder1DBlockPytorch(mlp_dim, num_heads, dropout_rate)
        self.moe = DenseTop1MoE(mlp_dim, num_experts=num_experts)
        self.out_proj = nn.Linear(mlp_dim, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.encoderblock(x)
        x = x + self.moe(x)
        return self.out_proj(x)
