"""GPT-style Transformer language model."""

import math
from dataclasses import dataclass
from typing import Optional

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .attention import CausalSelfAttention
from .norm import RMSNorm


@dataclass
class GPTConfig:
    vocab_size: int = 32000
    block_size: int = 1024
    n_layer: int = 12
    n_head: int = 12
    n_kv_head: Optional[int] = None
    n_embd: int = 768
    intermediate_size: Optional[int] = None
    dropout: float = 0.0
    residual_dropout: float = 0.0
    attention_dropout: float = 0.0
    embedding_dropout: float = 0.0
    tie_embeddings: bool = True
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10000.0
    activation: str = "silu"
    use_flash_attention: bool = True
    pad_token_id: Optional[int] = None

    def __post_init__(self) -> None:
        if self.n_kv_head is None:
            self.n_kv_head = self.n_head
        if self.n_embd % self.n_head != 0:
            raise ValueError("n_embd must be divisible by n_head")
        if self.n_head % self.n_kv_head != 0:
            raise ValueError("n_head must be divisible by n_kv_head")
        if self.intermediate_size is None:
            raw_size = int(self.n_embd * 8 / 3)
            self.intermediate_size = 64 * ((raw_size + 63) // 64)


class TransformerMLP(nn.Module):
    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.gate = nn.Linear(config.n_embd, config.intermediate_size, bias=False)
        self.up = nn.Linear(config.n_embd, config.intermediate_size, bias=False)
        self.down = nn.Linear(config.intermediate_size, config.n_embd, bias=False)
        self.dropout = nn.Dropout(config.residual_dropout)

    def forward(self, x: Tensor) -> Tensor:
        hidden = F.silu(self.gate(x)) * self.up(x)
        return self.dropout(self.down(hidden))


class TransformerBlock(nn.Module):
    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(config.n_embd, config.rms_norm_eps)
        self.attention = CausalSelfAttention(
            n_embd=config.n_embd,
            n_head=config.n_head,
            n_kv_head=config.n_kv_head,
            block_size=config.block_size,
            dropout=config.residual_dropout,
            attention_dropout=config.attention_dropout,
            use_flash_attention=config.use_flash_attention,
            rope_theta=config.rope_theta,
        )
        self.mlp_norm = RMSNorm(config.n_embd, config.rms_norm_eps)
        self.mlp = TransformerMLP(config)

    def forward(
        self,
        x: Tensor,
        attention_mask: Optional[Tensor] = None,
        position_offset: int = 0,
    ) -> Tensor:
        x = x + self.attention(
            self.attn_norm(x),
            attention_mask=attention_mask,
            position_offset=position_offset,
        )
        x = x + self.mlp(self.mlp_norm(x))
        return x


class TransformerLanguageModel(nn.Module):
    """A decoder-only Transformer supporting training and autoregressive generation."""

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(
            config.vocab_size,
            config.n_embd,
            padding_idx=config.pad_token_id,
        )
        self.embedding_dropout = nn.Dropout(config.embedding_dropout)
        self.layers = nn.ModuleList([TransformerBlock(config) for _ in range(config.n_layer)])
        self.final_norm = RMSNorm(config.n_embd, config.rms_norm_eps)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        if config.tie_embeddings:
            self.lm_head.weight = self.token_embedding.weight
        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.padding_idx is not None:
                with torch.no_grad():
                    module.weight[module.padding_idx].fill_(0)

    def get_input_embeddings(self) -> nn.Embedding:
        return self.token_embedding

    def forward(
        self,
        input_ids: Tensor,
        labels: Optional[Tensor] = None,
        attention_mask: Optional[Tensor] = None,
        position_offset: int = 0,
        return_hidden_states: bool = False,
    ) -> dict[str, Tensor]:
        seq_len = input_ids.shape[1]
        if seq_len + position_offset > self.config.block_size:
            raise ValueError(
                f"Sequence length {seq_len + position_offset} exceeds "
                f"block size {self.config.block_size}"
            )
        x = self.embedding_dropout(self.token_embedding(input_ids))
        hidden_states = [] if return_hidden_states else None
        for layer in self.layers:
            x = layer(x, attention_mask=attention_mask, position_offset=position_offset)
            if hidden_states is not None:
                hidden_states.append(x)

        x = self.final_norm(x)
        logits = self.lm_head(x)

        loss = None
        if labels is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                labels.view(-1),
                ignore_index=-100,
            )
        result = {"logits": logits, "loss": loss}
        if hidden_states is not None:
            result["hidden_states"] = hidden_states
        return result

    @torch.inference_mode()
    def generate(
        self,
        input_ids: Tensor,
        max_new_tokens: int = 100,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None,
        eos_token_id: Optional[int] = None,
        min_p: Optional[float] = None,
    ) -> Tensor:
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape [batch, seq]")
        if temperature <= 0:
            raise ValueError("temperature must be positive")

        generated = input_ids
        for _ in range(max_new_tokens):
            context = generated[:, -self.config.block_size :]
            logits = self(context)["logits"][:, -1, :] / temperature

            if top_k is not None:
                top_k = min(top_k, logits.size(-1))
                threshold = torch.topk(logits, top_k).values[:, -1:]
                logits = logits.masked_fill(logits < threshold, float("-inf"))

            if min_p is not None:
                probs = torch.softmax(logits, dim=-1)
                threshold = min_p * probs.max(dim=-1, keepdim=True).values
                logits = logits.masked_fill(probs < threshold, float("-inf"))

            if top_p is not None:
                sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                cumulative_probs = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)
                sorted_mask = cumulative_probs > top_p
                sorted_mask[..., 1:] = sorted_mask[..., :-1].clone()
                sorted_mask[..., 0] = False
                filtered = sorted_mask.scatter(
                    1,
                    sorted_indices,
                    sorted_mask,
                )
                logits = logits.masked_fill(filtered, float("-inf"))

            probs = torch.softmax(logits, dim=-1)
            next_ids = torch.multinomial(probs, num_samples=1)
            generated = torch.cat((generated, next_ids), dim=1)
            if eos_token_id is not None:
                if (next_ids == eos_token_id).all():
                    break
        return generated

    def num_parameters(self, non_embedding: bool = False) -> int:
        n_params = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n_params -= self.token_embedding.weight.numel()
        return n_params
