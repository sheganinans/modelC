"""Deterministic seed and learning-rate schedule for Model C v2.1."""

from __future__ import annotations

import random

import numpy as np
import torch


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def learning_rate(step: int) -> float:
    initial = 0.0009714555159814416
    factor = 0.004378300173832424
    drop_steps = 769410.8846882174
    return initial * factor ** (step / drop_steps)
