"""Low-overhead stage timing that does not touch random-number generators."""

from __future__ import annotations

import time
from contextlib import contextmanager
from typing import Dict, Iterator

import torch


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


class StageTimings:
    def __init__(self) -> None:
        self._values: Dict[str, float] = {}

    @contextmanager
    def measure(self, name: str, device: torch.device) -> Iterator[None]:
        _sync(device)
        start = time.perf_counter()
        try:
            yield
        finally:
            _sync(device)
            self._values[name] = self._values.get(name, 0.0) + (time.perf_counter() - start)

    def as_dict(self) -> Dict[str, float]:
        return dict(self._values)
