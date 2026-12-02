"""Small process-wide runtime defaults shared by command-line entry points."""
from __future__ import annotations

import os
from typing import TYPE_CHECKING
import warnings

if TYPE_CHECKING:
    import torch


def configure_thread_pools() -> None:
    """Avoid BLAS oversubscription while preserving explicit user choices."""
    for variable in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ.setdefault(variable, "1")


def resolve_torch_device(requested: str) -> torch.device:
    import torch

    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        warnings.warn(
            f"CUDA is unavailable. Using CPU for requested device {device}.",
            RuntimeWarning,
            stacklevel=2,
        )
        return torch.device("cpu")
    return device
