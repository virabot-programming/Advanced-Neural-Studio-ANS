"""CLI entry point for autoregressive text generation."""

import argparse
from pathlib import Path

import torch

from ..data.tokenizer import BytePairTokenizer
from ..model.transformer import GPTConfig, TransformerLanguageModel


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate text from a trained model")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, default=Path("artifacts/tokenizer.json"))
    parser.add_argument("--prompt", type=str, default="")
    parser.add_argument("--max-new-tokens", type=int, default=100)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--min-p", type=float, default=None)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    tokenizer = BytePairTokenizer.from_file(args.tokenizer)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    extra = checkpoint.get("extra", {})
    model_config = extra.get("model_config")
    if model_config is None:
        model_config = GPTConfig(vocab_size=tokenizer.vocab_size)
    elif isinstance(model_config, dict):
        model_config = GPTConfig(**model_config)
    model = TransformerLanguageModel(model_config)
    model.load_state_dict(checkpoint["model"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()

    input_ids = torch.tensor(
        [tokenizer.encode(args.prompt, add_special_tokens=False)],
        dtype=torch.long,
        device=device,
    )
    if input_ids.numel() == 0:
        bos_id = tokenizer.bos_token_id
        if bos_id is None:
            raise ValueError("Prompt encoded to no tokens and BOS token is unavailable")
        input_ids = torch.tensor([[bos_id]], dtype=torch.long, device=device)

    output = model.generate(
        input_ids,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        eos_token_id=tokenizer.eos_token_id,
        min_p=args.min_p,
    )
    print(tokenizer.decode(output[0].tolist(), skip_special_tokens=True))


if __name__ == "__main__":
    main()
