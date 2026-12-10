"""Stage 5: multi-head self-attention written out by hand, to check it against timm's fused kernel.

timm's ViT attention calls ``F.scaled_dot_product_attention``. This module computes the same thing
step by step, so the shapes are visible:

    x                       (B, N, C)            N tokens (197 for ViT-S at 224), C = 384
    qkv = Linear(C, 3C)(x)  (B, N, 3C)
      -> reshape            (B, N, 3, heads, d)  d = C / heads = 64 for ViT-S (6 heads)
      -> permute            (3, B, heads, N, d)
    q, k, v                 (B, heads, N, d)     each
    scores = q k^T / sqrt d (B, heads, N, N)     the N x N matrix: cost grows with N squared
    softmax over the last axis, then @ v
    out                     (B, heads, N, d) -> (B, N, heads, d) -> (B, N, C)
    proj = Linear(C, C)     (B, N, C)

Compare in eval mode and fp32: dropout in train mode, or fp16 under AMP, makes the two differ.
"""

from __future__ import annotations

import torch
from torch import nn


class MyAttention(nn.Module):
    """softmax(Q Kᵀ / √d) V over ``num_heads`` heads, with the qkv and output projections."""

    def __init__(self, dim: int, num_heads: int, qkv_bias: bool = True) -> None:
        super().__init__()
        if dim % num_heads:
            raise ValueError(f"dim {dim} is not divisible by num_heads {num_heads}.")
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim**-0.5
        self.qkv = nn.Linear(dim, 3 * dim, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)  # each (B, heads, N, head_dim)

        scores = (q @ k.transpose(-2, -1)) * self.scale  # (B, heads, N, N)
        weights = scores.softmax(dim=-1)  # each row sums to 1: how much token i reads token j
        out = weights @ v  # (B, heads, N, head_dim)

        out = out.transpose(1, 2).reshape(B, N, C)  # heads side by side again
        return self.proj(out)

    @classmethod
    def from_timm(cls, timm_attn: nn.Module) -> MyAttention:
        """A `MyAttention` of the same size with timm's qkv and proj weights copied in.

        Refuses a timm attention with extras this module does not implement (q/k norm, a norm
        before the projection, a gate), since copying the weights would then not reproduce it.
        """
        for name in ("q_norm", "k_norm", "norm"):
            extra = getattr(timm_attn, name, None)
            if extra is not None and not isinstance(extra, nn.Identity):
                kind = type(extra).__name__
                raise ValueError(f"timm attention has a {name} ({kind}); not supported.")
        if getattr(timm_attn, "gate", None) is not None:
            raise ValueError("timm attention has a gate; not supported.")

        dim = timm_attn.qkv.in_features
        mine = cls(dim, timm_attn.num_heads, qkv_bias=timm_attn.qkv.bias is not None)
        mine.qkv.load_state_dict(timm_attn.qkv.state_dict())
        mine.proj.load_state_dict(timm_attn.proj.state_dict())
        return mine
