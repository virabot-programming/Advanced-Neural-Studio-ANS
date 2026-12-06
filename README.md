## Advanced Neural Studio

Advanced Neural Studio is a modular Transformer language model project built on top of PyTorch. This repository provides text preprocessing with character-level, word-level, and Hugging Face tokenizers support, RoPE positional encoding, flash/scaled-dot-product attention, mixed precision training, gradient accumulation, distributed training, checkpointing, metric tracking, and production-style text generation. 【1-01f449】

### Installation

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev]"
```

### Train a Tokenizer

```bash
ans-tokenizer --input data/corpus.txt --output artifacts/tokenizer.json --vocab-size 8000
```

### Training

```bash
ans-train --config configs/small.yaml
```

### Generate Text

```bash
ans-generate --checkpoint artifacts/checkpoints/best.pt --prompt "Past and Future"
```

### Project Structure

- `src/advanced_ai/model/` - Transformer architecture, attention mechanisms, and loss functions
- `src/advanced_ai/data/` - Text preprocessing and datasets
- `src/advanced_ai/training/` - Training loop, scheduler, and checkpoint management
- `src/advanced_ai/cli/` - Command-line tools
- `src/advanced_ai/evaluation/` - Evaluation metrics
- `configs/` - Training configurations and profiles
