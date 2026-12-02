from __future__ import annotations

import os
import warnings

import pytest
import torch

from grare.utils.runtime import configure_thread_pools, resolve_torch_device


def test_thread_pool_defaults_preserve_explicit_values(monkeypatch) -> None:
    variables = (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    )
    for variable in variables:
        monkeypatch.delenv(variable, raising=False)
    monkeypatch.setenv("MKL_NUM_THREADS", "3")

    configure_thread_pools()

    assert os.environ["MKL_NUM_THREADS"] == "3"
    for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        assert os.environ[variable] == "1"


@pytest.mark.parametrize("requested", ["cuda", "cuda:2"])
def test_cuda_fallback_warns(monkeypatch, requested):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.warns(RuntimeWarning, match=f"CUDA is unavailable.*CPU.*{requested}"):
        assert resolve_torch_device(requested) == torch.device("cpu")


@pytest.mark.parametrize(("requested", "has_cuda"), [("cpu", False), ("mps", False), ("cuda:2", True)])
def test_device_is_preserved_without_fallback(monkeypatch, requested, has_cuda):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: has_cuda)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert resolve_torch_device(requested) == torch.device(requested)
