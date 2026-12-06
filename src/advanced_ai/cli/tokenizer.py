"""CLI for training a byte-pair tokenizer."""

import argparse
from pathlib import Path

from rich.console import Console

from ..data.tokenizer import BytePairTokenizer


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train a byte-pair text tokenizer")
    parser.add_argument("--input", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, default=Path("artifacts/tokenizer.json"))
    parser.add_argument("--vocab-size", type=int, default=8000)
    parser.add_argument("--min-frequency", type=int, default=2)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    console = Console()
    missing = [path for path in args.input if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing tokenizer corpora: {missing}")
    tokenizer = BytePairTokenizer.train(
        files=args.input,
        output_path=args.output,
        vocab_size=args.vocab_size,
        min_frequency=args.min_frequency,
    )
    console.print(
        f"[green]Saved tokenizer[/green] to {args.output} "
        f"with {tokenizer.vocab_size:,} tokens"
    )


if __name__ == "__main__":
    main()
