"""Checkpoint management with best-model tracking."""

from pathlib import Path
from typing import Optional

import torch


class CheckpointManager:
    def __init__(
        self,
        directory: str | Path,
        keep_last: int = 3,
        lower_is_better: bool = True,
    ) -> None:
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.keep_last = keep_last
        self.lower_is_better = lower_is_better
        self.best_score: Optional[float] = None

    def save(
        self,
        name: str,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: Optional[object],
        step: int,
        score: Optional[float] = None,
        extra: Optional[dict] = None,
    ) -> Path:
        payload = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict() if scheduler is not None else None,
            "step": step,
            "score": score,
            "extra": extra or {},
        }
        path = self.directory / f"{name}.pt"
        torch.save(payload, path)
        self._prune_regular_checkpoints()
        if score is not None:
            is_better = (
                self.best_score is None
                or (score < self.best_score if self.lower_is_better else score > self.best_score)
            )
            if is_better:
                self.best_score = score
                torch.save(payload, self.directory / "best.pt")
        return path

    def load(
        self,
        path: str | Path,
        model: torch.nn.Module,
        optimizer: Optional[torch.optim.Optimizer] = None,
        scheduler: Optional[object] = None,
        map_location: str | torch.device = "cpu",
    ) -> dict:
        checkpoint = torch.load(path, map_location=map_location, weights_only=False)
        model.load_state_dict(checkpoint["model"])
        if optimizer is not None and checkpoint.get("optimizer") is not None:
            optimizer.load_state_dict(checkpoint["optimizer"])
        if scheduler is not None and checkpoint.get("scheduler") is not None:
            scheduler.load_state_dict(checkpoint["scheduler"])
        return checkpoint

    def latest(self) -> Optional[Path]:
        candidates = sorted(
            self.directory.glob("step_*.pt"),
            key=lambda path: int(path.stem.split("_")[-1]),
        )
        return candidates[-1] if candidates else None

    def _prune_regular_checkpoints(self) -> None:
        candidates = sorted(
            self.directory.glob("step_*.pt"),
            key=lambda path: int(path.stem.split("_")[-1]),
        )
        for path in candidates[: max(0, len(candidates) - self.keep_last)]:
            path.unlink(missing_ok=True)
