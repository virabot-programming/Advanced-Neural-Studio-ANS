"""Tokenizer wrappers backed by Hugging Face tokenizers."""

from pathlib import Path
from typing import Iterable, List, Optional

from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.processors import TemplateProcessing
from tokenizers.trainers import BpeTrainer


class BytePairTokenizer:
    """Fast byte-pair tokenizer with BOS/EOS/PAD/UNK support."""

    def __init__(
        self,
        tokenizer: Optional[Tokenizer] = None,
        unk_token: str = "<unk>",
        bos_token: str = "<s>",
        eos_token: str = "</s>",
        pad_token: str = "<pad>",
    ) -> None:
        self.unk_token = unk_token
        self.bos_token = bos_token
        self.eos_token = eos_token
        self.pad_token = pad_token
        self.tokenizer = tokenizer or self._empty_tokenizer()

    def _empty_tokenizer(self) -> Tokenizer:
        tokenizer = Tokenizer(BPE(unk_token=self.unk_token))
        tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=False)
        return tokenizer

    @classmethod
    def train(
        cls,
        files: Iterable[str | Path],
        output_path: str | Path,
        vocab_size: int = 8000,
        min_frequency: int = 2,
        unk_token: str = "<unk>",
        bos_token: str = "<s>",
        eos_token: str = "</s>",
        pad_token: str = "<pad>",
    ) -> "BytePairTokenizer":
        special_tokens = [unk_token, bos_token, eos_token, pad_token]
        trainer = BpeTrainer(
            vocab_size=vocab_size,
            min_frequency=min_frequency,
            special_tokens=special_tokens,
            initial_alphabet=[],
        )
        tokenizer = cls(
            unk_token=unk_token,
            bos_token=bos_token,
            eos_token=eos_token,
            pad_token=pad_token,
        )
        tokenizer.tokenizer.train([str(path) for path in files], trainer)
        bos_id = tokenizer.tokenizer.token_to_id(bos_token)
        eos_id = tokenizer.tokenizer.token_to_id(eos_token)
        if bos_id is not None and eos_id is not None:
            tokenizer.tokenizer.post_processor = TemplateProcessing(
                single=f"{bos_token} $A {eos_token}",
                special_tokens=[(bos_token, bos_id), (eos_token, eos_id)],
            )
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        tokenizer.tokenizer.save(str(output_path))
        return tokenizer

    @classmethod
    def from_file(cls, path: str | Path) -> "BytePairTokenizer":
        return cls(tokenizer=Tokenizer.from_file(str(path)))

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.tokenizer.save(str(path))

    def encode(self, text: str, add_special_tokens: bool = True) -> List[int]:
        return self.tokenizer.encode(text, add_special_tokens=add_special_tokens).ids

    def decode(self, ids: Iterable[int], skip_special_tokens: bool = True) -> str:
        return self.tokenizer.decode(list(ids), skip_special_tokens=skip_special_tokens)

    @property
    def vocab_size(self) -> int:
        return self.tokenizer.get_vocab_size()

    @property
    def pad_token_id(self) -> Optional[int]:
        return self.tokenizer.token_to_id(self.pad_token)

    @property
    def bos_token_id(self) -> Optional[int]:
        return self.tokenizer.token_to_id(self.bos_token)

    @property
    def eos_token_id(self) -> Optional[int]:
        return self.tokenizer.token_to_id(self.eos_token)

    @property
    def unk_token_id(self) -> Optional[int]:
        return self.tokenizer.token_to_id(self.unk_token)
