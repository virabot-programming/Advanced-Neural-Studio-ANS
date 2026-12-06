"""Rotary Position Embedding utilities."""

import math
from typing import Tuple

import torch
from torch import Tensor


def build_rope_cache(
    seq_len: int,
    head_dim: int,
    device: torch.device,
    base: float = 10000.0,
    dtype: torch.dtype = torch.float32,
) -> Tuple[Tensor, Tensor]:
    if head_dim % 2 != 0:
        raise ValueError("RoPE head_dim must be even")
    theta = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    positions = torch.arange(seq_len, device=device, dtype=torch.float32)
    frequencies = torch.outer(positions, theta)
    if dtype == torch.bfloat16:
        return frequencies.cos().bfloat16(), frequencies.sin().bfloat16()
    return frequencies.cos().to(dtype), frequencies.sin().to(dtype)


def rotate_pairwise(x: Tensor) -> Tensor:
    x1 = x[..., 0::2]
    x2 = x[..., 1::2]
    return torch.stack((x1, x2), dim=-1).flatten(-2)


def apply_rotary(q: Tensor, k: Tensor, cos: Tensor, sin: Tensor) -> Tuple[Tensor, Tensor]:
    cos = cos[None, None, :, :]
    sin = sin[None, None, :, :]
    q1 = q[..., 0::2]
    q2 = q[..., 1::2]
    k1 = k[..., 0::2]
    k2 = k[..., 1::2]
    q_out = torch.stack((q1 * cos - q2 * sin, q1 * sin + q2 * cos), dim=-1).flatten(-2)
    k_out = torch.stack((k1 * cos - k2 * sin, k1 * sin + k2 * cos), dim=-1).flatten(-2)
    return q_out, k_out
