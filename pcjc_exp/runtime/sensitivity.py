"""Shared Hutchinson VJP loop with optional deterministic graph reuse."""

from __future__ import annotations

from typing import Callable, List, Sequence, Tuple

import torch


def hutchinson_gradients(
    signal_fn: Callable[[], torch.Tensor],
    parameters: Sequence[torch.Tensor],
    *,
    samples: int,
    reuse_signal_graph: bool,
    allow_unused: bool = False,
    probe_style: str = "bernoulli",
) -> List[Tuple[torch.Tensor | None, ...]]:
    count = max(1, int(samples))
    signal = signal_fn().reshape(-1) if reuse_signal_graph else None
    output = []
    for index in range(count):
        current = signal if signal is not None else signal_fn().reshape(-1)
        if probe_style == "randint":
            probe = torch.randint_like(current, low=0, high=2, dtype=torch.int64).float().mul_(2.0).sub_(1.0)
        elif probe_style == "bernoulli":
            probe = torch.empty_like(current).bernoulli_(0.5).mul_(2.0).sub_(1.0)
        else:
            raise ValueError(f"Unsupported probe_style={probe_style}")
        output.append(torch.autograd.grad(
            torch.dot(current, probe),
            parameters,
            retain_graph=bool(reuse_signal_graph and index + 1 < count),
            create_graph=False,
            allow_unused=allow_unused,
        ))
    return output
