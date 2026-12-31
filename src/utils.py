"""General helper functions: device selection, seeding, timing, parameter counting."""

import random
import time
from contextlib import contextmanager

import numpy as np
import torch
import torch.nn as nn


def get_device() -> torch.device:
    """Return the best available device (CUDA GPU > Apple MPS > CPU)."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed: int = 42) -> None:
    """Make results reproducible."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def count_parameters(model: nn.Module, trainable_only: bool = False) -> int:
    """Count the (trainable) parameters of a model."""
    params = model.parameters()
    if trainable_only:
        return sum(p.numel() for p in params if p.requires_grad)
    return sum(p.numel() for p in params)


@contextmanager
def timer():
    """Context manager that measures elapsed wall-clock time in seconds.

    Usage:
        with timer() as t:
            ...
        print(t["seconds"])
    """
    result = {"seconds": 0.0}
    start = time.perf_counter()
    try:
        yield result
    finally:
        result["seconds"] = time.perf_counter() - start


def print_header(title: str, width: int = 70) -> None:
    """Print a nicely formatted section header."""
    print("\n" + "=" * width)
    print(title.center(width))
    print("=" * width)
