"""Utilities for storing finalized PTQ weights without recomputation."""

from __future__ import annotations

import torch
import torch.nn as nn


def set_hard_weight(module: nn.Module, weight: torch.Tensor) -> torch.Tensor:
    value = weight.detach().clone().contiguous()
    if "hard_weight" not in module._buffers:
        module.register_buffer("hard_weight", value)
    else:
        module.hard_weight = value
    return value


def clear_hard_weight(module: nn.Module) -> None:
    if "hard_weight" not in module._buffers:
        module.register_buffer("hard_weight", None)
    else:
        module.hard_weight = None
