"""Memory-efficient text dataset implementations."""

import mmap
from pathlib import Path
from typing import Iterator, Optional

import torch
from torch.utils.data import Dataset, IterableDataset

from .tokenizer import BytePairTokenizer


class TextDataset(Dataset):
    """Fixed-size causal language modeling samples from a text file."""

    def __init__(
        self,
        path: str | Path,
        tokenizer: BytePairTokenizer,
        block_size: int = 1024,
        append_eos: bool = True,
    ) -> None:
        self.path = Path(path)
        self.tokenizer = tokenizer
        self.block_size = block_size
        if not self.path.exists():
            raise FileNotFoundError(f"Text dataset not found: {self.path}")
        eos_id = tokenizer.eos_token_id
        if append_eos and eos_id is None:
            raise ValueError("EOS token is required when append_eos=True")
        text = self.path.read_text(encoding="utf-8")
        ids = tokenizer.encode(text, add_special_tokens=False)
        if append_eos:
            ids.extend([eos_id])
        self.ids = torch.tensor(ids, dtype=torch.long)
        if len(self.ids) < block_size + 1:
            raise ValueError(
                f"Dataset {self.path} has {len(self.ids)} tokens; "
                f"at least {block_size + 1} are required"
            )
        self.num_samples = len(self.ids) - block_size

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        if index < 0:
            index += len(self)
        if index < 0 or index >= len(self):
            raise IndexError(index)
        segment = self.ids[index : index + self.block_size + 1]
        return {
            "input_ids": segment[:-1].contiguous(),
            "labels": segment[1:].contiguous(),
        }


class StreamingTextDataset(IterableDataset):
    """Streams one or more text files with a sliding window."""

    def __init__(
        self,
        files: list[str | Path],
        tokenizer: BytePairTokenizer,
        block_size: int = 1024,
        append_eos: bool = True,
    ) -> None:
        self.files = [Path(path) for path in files]
        self.tokenizer = tokenizer
        self.block_size = block_size
        self.append_eos = append_eos

    def __iter__(self) -> Iterator[dict[str, torch.Tensor]]:
        worker = torch.utils.data.get_worker_info()
        worker_id = worker.id if worker else 0
        worker_count = worker.num_workers if worker else 1
        owned_files = self.files[worker_id::worker_count]
        eos_id = self.tokenizer.eos_token_id

        for path in owned_files:
            if not path.exists():
                raise FileNotFoundError(f"Text dataset not found: {path}")
            with path.open("r", encoding="utf-8") as handle:
                mm = mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ)
                text = mm[:].decode("utf-8")
                mm.close()
            ids = self.tokenizer.encode(text, add_special_tokens=False)
            if self.append_eos:
                if eos_id is None:
                    raise ValueError("EOS token is not configured")
                ids.append(eos_id)
            if len(ids) <= self.block_size:
                continue
            tensor = torch.tensor(ids, dtype=torch.long)
            for index in range(0, len(tensor) - self.block_size, self.block_size):
                segment = tensor[index : index + self.block_size + 1]
                if len(segment) == self.block_size + 1:
                    yield {
                        "input_ids": segment[:-1],
                        "labels": segment[1:],
                    }
