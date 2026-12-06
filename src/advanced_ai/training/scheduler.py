"""Learning-rate schedules."""

import math
from typing import Optional

from torch.optim import Optimizer
from torch.optim.lr_scheduler import LambdaLR


class LearningRateScheduler:
    def __init__(
        self,
        optimizer: Optimizer,
        warmup_steps: int,
        max_steps: int,
        min_lr_ratio: float = 0.1,
        name: str = "cosine",
    ) -> None:
        self.optimizer = optimizer
        self.warmup_steps = max(0, warmup_steps)
        self.max_steps = max(1, max_steps)
        self.min_lr_ratio = min_lr_ratio
        self.name = name
        self.base_lrs = [group["lr"] for group in optimizer.param_groups]

        def lr_lambda(step: int) -> float:
            if step < self.warmup_steps:
                return float(step + 1) / float(max(1, self.warmup_steps))
            if step >= self.max_steps:
                return self.min_lr_ratio
            progress = (step - self.warmup_steps) / max(
                1,
                self.max_steps - self.warmup_steps,
            )
            if name == "cosine":
                coefficient = 0.5 * (1.0 + math.cos(math.pi * progress))
                return self.min_lr_ratio + (1.0 - self.min_lr_ratio) * coefficient
            if name == "linear":
                return self.min_lr_ratio + (1.0 - self.min_lr_ratio) * (1.0 - progress)
            if name == "constant":
                return 1.0
            raise ValueError(f"Unsupported learning-rate schedule: {name}")

        self.scheduler = LambdaLR(optimizer, lr_lambda=lr_lambda)

    def step(self) -> None:
        self.scheduler.step()

    def state_dict(self) -> dict:
        return self.scheduler.state_dict()

    def load_state_dict(self, state_dict: dict) -> None:
        self.scheduler.load_state_dict(state_dict)

    def get_last_lr(self) -> list[float]:
        return [group["lr"] for group in self.optimizer.param_groups]
