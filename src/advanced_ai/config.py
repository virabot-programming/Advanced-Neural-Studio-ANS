"""Configuration loading and validation utilities."""

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional

import yaml


@dataclass
class ModelConfig:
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
    rope_scaling: Optional[float] = None
    activation: str = "silu"
    initializer_range: float = 0.02
    use_flash_attention: bool = True
    pad_token_id: Optional[int] = None

    def __post_init__(self) -> None:
        if self.n_embd % self.n_head != 0:
            raise ValueError("n_embd must be divisible by n_head")
        if self.n_kv_head is None:
            self.n_kv_head = self.n_head
        if self.n_kv_head > self.n_head:
            raise ValueError("n_kv_head cannot exceed n_head")
        if self.n_head % self.n_kv_head != 0:
            raise ValueError("n_head must be divisible by n_kv_head")
        if self.intermediate_size is None:
            self.intermediate_size = int(self.n_embd * 8 / 3)
            self.intermediate_size = 64 * ((self.intermediate_size + 63) // 64)


@dataclass
class OptimizerConfig:
    name: str = "adamw"
    learning_rate: float = 3e-4
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    eps: float = 1e-8
    fused: bool = True


@dataclass
class SchedulerConfig:
    name: str = "cosine"
    warmup_steps: int = 2000
    min_lr_ratio: float = 0.1
    cycle_length: Optional[int] = None


@dataclass
class TrainingConfig:
    seed: int = 42
    batch_size: int = 8
    gradient_accumulation_steps: int = 1
    max_steps: int = 100000
    max_grad_norm: float = 1.0
    eval_every: int = 500
    save_every: int = 1000
    log_every: int = 10
    eval_batches: int = 50
    output_dir: str = "artifacts"
    mixed_precision: str = "bf16"
    compile_model: bool = False
    grad_checkpointing: bool = False
    distributed: bool = False


@dataclass
class DataConfig:
    train_file: str = "data/train.txt"
    eval_file: str = "data/valid.txt"
    tokenizer_file: str = "artifacts/tokenizer.json"
    block_size: int = 1024
    num_workers: int = 4
    shuffle_buffer: int = 10000
    append_eos: bool = True


@dataclass
class ExperimentConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    data: DataConfig = field(default_factory=DataConfig)


def _merge_dataclass(instance: Any, values: Dict[str, Any]) -> Any:
    for key, value in values.items():
        if not hasattr(instance, key):
            raise ValueError(f"Unknown configuration key: {key}")
        current = getattr(instance, key)
        if isinstance(current, (ModelConfig, OptimizerConfig, SchedulerConfig, TrainingConfig, DataConfig)):
            setattr(instance, key, _merge_dataclass(current, value))
        else:
            setattr(instance, key, value)
    return instance


def load_config(path: str | Path) -> ExperimentConfig:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Configuration not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        values = yaml.safe_load(handle) or {}
    config = ExperimentConfig()
    return _merge_dataclass(config, values)


def save_config(config: ExperimentConfig, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(asdict(config), handle, sort_keys=False)
