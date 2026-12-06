"""Causal self-attention with RoPE and grouped-query attention support."""

from typing import Optional

import torch
from torch import Tensor, nn

from .rotary import apply_rotary, build_rope_cache


class CausalSelfAttention(nn.Module):
    def __init__(
        self,
        n_embd: int,
        n_head: int,
        n_kv_head: int,
        block_size: int,
        dropout: float = 0.0,
        attention_dropout: float = 0.0,
        use_flash_attention: bool = True,
        rope_theta: float = 10000.0,
    ) -> None:
        super().__init__()
        super().__init__()
        if n_embd % n_head != 0:
            raise ValueError("n_embd must be divisible by n_head")
        if n_head % n_kv_head != 0:
            raise ValueError("n_head must be divisible by n_kv_head")

        self.n_embd = n_embd
        self.n_head = n_head
        self.n_kv_head = n_kv_head
        self.head_dim = n_embd // n_head
        self.block_size = block_size
        self.attention_dropout = attention_dropout
        self.use_flash_attention = use_flash_attention

        kv_size = n_kv_head * self.head_dim
        self.q_proj = nn.Linear(n_embd, n_embd, bias=False)
        self.k_proj = nn.Linear(n_embd, kv_size, bias=False)
        self.v_proj = nn.Linear(n_embd, kv_size, bias=False)
        self.o_proj = nn.Linear(n_embd, n_embd, bias=False)
        self.resid_dropout = nn.Dropout(dropout)
        self.rope_theta = rope_theta

        mask = torch.full((block_size, block_size), float("-inf"), dtype=torch.float32)
        mask = torch.triu(mask, diagonal=1)
        self.register_buffer("causal_mask", mask, persistent=False)

    def _repeat_kv(self, x: Tensor) -> Tensor:
        batch, heads, seq_len, head_dim = x.shape
        if heads == self.n_head:
            return x
        repeat = self.n_head // heads
        x = x[:, :, None, :, :].expand(batch, heads, repeat, seq_len, head_dim)
        return x.reshape(batch, heads * repeat, seq_len, head_dim)

    def forward(
        self,
        x: Tensor,
        attention_mask: Optional[Tensor] = None,
        position_offset: int = 0,
    ) -> Tensor:
        batch, seq_len, _ = x.shape

        q = self.q_proj(x).view(batch, seq_len, self.n_head, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(batch, seq_len, self.n_kv_head, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(batch, seq_len, self.n_kv_head, self.head_dim).transpose(1, 2)

        cos, sin = build_rope_cache(
            seq_len=seq_len + position_offset,
            head_dim=self.head_dim,
            device=x.device,
            base=self.rope_theta,
            dtype=x.dtype,
        )
        cos = cos[position_offset : position_offset + seq_len]
        sin = sin[position_offset : position_offset + seq_len]
        q, k = apply_rotary(q, k, cos, sin)
        k = self._repeat_kv(k)
        v = self._repeat_kv(v)

        if self.use_flash_attention and hasattr(torch.nn.functional, "scaled_dot_product_attention"):
            attn_mask = None
            if attention_mask is not None:
                attn_mask = attention_mask[:, None, None, :].to(torch.bool)
            y = torch.nn.functional.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=attn_mask,
                dropout_p=self.attention_dropout if self.training else 0.0,
                is_causal=True,
            )
        else:
            scale = 1.0 / (self.head_dim ** 0.5)
            scores = torch.matmul(q, k.transpose(-2, -1)) * scale
            scores = scores + self.causal_mask[:seq_len, :seq_len]
            if attention_mask is not None:
                pad_mask = attention_mask[:, None, None, :]
                scores = scores.masked_fill(~pad_mask, float("-inf"))
            probs = torch.softmax(scores.float(), dim=-1).to(q.dtype)
            probs = torch.dropout(probs, self.attention_dropout if self.training else 0.0, True)
            y = torch.matmul(probs, v)

        y = y.transpose(1, 2).contiguous().view(batch, seq_len, self.n_embd)
        y = self.resid_dropout(self.o_proj(y))
        return y
