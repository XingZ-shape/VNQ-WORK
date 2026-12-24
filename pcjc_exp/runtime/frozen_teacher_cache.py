"""Deterministic targets for frozen teachers on fixed calibration batches."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import torch
import torch.nn as nn


@dataclass(frozen=True)
class FrozenTeacherBatch:
    output: torch.Tensor
    residual: torch.Tensor
    derivatives: Tuple[torch.Tensor, ...]
    boundary_value: torch.Tensor
    boundary_derivative: torch.Tensor


@torch.enable_grad()
def build_frozen_teacher_batch(
    teacher: nn.Module,
    physics: object,
    interior: torch.Tensor,
    boundary: torch.Tensor,
) -> FrozenTeacherBatch:
    was_training = teacher.training
    teacher.eval()
    try:
        output = teacher(interior).detach()
        residual = physics.pde_residual(teacher, interior).detach()
        derivatives = tuple(
            value.detach()
            for value in physics.derivative_components_for_structure(teacher, interior)
        )
        boundary_components = physics.boundary_components(teacher, boundary)
        return FrozenTeacherBatch(
            output=output,
            residual=residual,
            derivatives=derivatives,
            boundary_value=boundary_components["value_gap"].detach(),
            boundary_derivative=boundary_components["derivative_gap"].detach(),
        )
    finally:
        teacher.train(was_training)
