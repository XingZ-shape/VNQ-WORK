"""Equivalence contracts for reference and accelerated PCJC kernels."""

from __future__ import annotations

import hashlib
from enum import Enum
from typing import Any

import torch


class RuntimeMode(str, Enum):
    REFERENCE = "reference"
    ACCELERATED = "accelerated"
    VERIFY = "verify"


def assert_exact_structure(reference: Any, candidate: Any, path: str = "root") -> None:
    if isinstance(reference, (list, tuple)) and isinstance(candidate, (list, tuple)):
        if len(reference) != len(candidate):
            raise AssertionError(f"structure mismatch at {path}: lengths differ")
        for index, (left, right) in enumerate(zip(reference, candidate)):
            assert_exact_structure(left, right, f"{path}[{index}]")
        return
    if reference != candidate:
        raise AssertionError(
            f"structure mismatch at {path}: reference={reference!r}, candidate={candidate!r}"
        )


def tensor_equivalent(
    reference: torch.Tensor,
    candidate: torch.Tensor,
    *,
    atol: float = 1e-7,
    rtol: float = 1e-7,
) -> bool:
    if reference.shape != candidate.shape or reference.dtype != candidate.dtype:
        return False
    if torch.equal(reference, candidate):
        return True
    return bool(torch.allclose(reference, candidate, atol=atol, rtol=rtol, equal_nan=True))


def rng_fingerprint() -> str:
    digest = hashlib.sha256(torch.random.get_rng_state().cpu().numpy().tobytes())
    if torch.cuda.is_available():
        for state in torch.cuda.get_rng_state_all():
            digest.update(state.cpu().numpy().tobytes())
    return digest.hexdigest()
