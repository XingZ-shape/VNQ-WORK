"""Chunked vector kernels for channel/bit/alpha PCJC candidate costs."""

from __future__ import annotations

from dataclasses import dataclass
from contextlib import contextmanager
from typing import Sequence

import torch

from pcjc_exp.sensitivity import DirectionInfo


@dataclass(frozen=True)
class CandidateCostGrid:
    costs: torch.Tensor
    alpha_indices: torch.Tensor
    alphas: torch.Tensor
    scalar_fallback_count: int


@contextmanager
def _tf32_disabled(device: torch.device):
    if device.type != "cuda":
        yield
        return
    previous = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous


def candidate_cost_grid(
    rows: torch.Tensor,
    sensitivity: torch.Tensor,
    direction_info: DirectionInfo,
    bit_choices: Sequence[int],
    alpha_grid: Sequence[float],
    *,
    reconstruction_weight: float,
    direction_weight: float,
    sensitivity_scale: float = 1.0,
    singular_power: float = 2.0,
    chunk_size: int = 64,
    near_tie_threshold: float = 1e-10,
) -> CandidateCostGrid:
    if rows.dim() != 2:
        raise ValueError("rows must be [channel,input]")
    device, dtype = rows.device, rows.dtype
    bits = [int(value) for value in bit_choices]
    ratios = torch.tensor([float(value) for value in alpha_grid], device=device, dtype=dtype)
    all_costs = []
    all_indices = []
    all_alphas = []
    scalar_fallback_count = 0
    directions = direction_info.directions.to(device=device, dtype=dtype)
    singular = direction_info.singular_values.to(device=device, dtype=dtype)
    if singular.numel():
        direction_importance = singular.pow(float(singular_power))
        direction_importance = direction_importance / direction_importance.mean().clamp_min(1e-12)
    else:
        direction_importance = singular

    for start in range(0, rows.shape[0], max(1, int(chunk_size))):
        stop = min(rows.shape[0], start + max(1, int(chunk_size)))
        current = rows[start:stop]
        sens = sensitivity[start:stop].to(device=device, dtype=dtype).view(-1, 1)
        base = current.abs().amax(dim=1).clamp_min(1e-6)
        alpha = base[:, None] * ratios[None, :]
        chunk_costs = []
        chunk_indices = []
        chunk_alphas = []
        for bit in bits:
            if bit >= 32:
                delta = torch.zeros(
                    current.shape[0], ratios.numel(), current.shape[1],
                    device=device, dtype=dtype,
                )
            else:
                qmax = max(1, 2 ** (bit - 1) - 1)
                scale = alpha[:, :, None] / qmax
                expanded = current[:, None, :]
                clipped = torch.minimum(torch.maximum(expanded, -alpha[:, :, None]), alpha[:, :, None])
                quantized = torch.round(clipped / scale).clamp(-qmax, qmax) * scale
                delta = quantized - expanded
            mse = delta.square().mean(dim=2)
            reconstruction = float(reconstruction_weight) * (
                1.0 + float(sensitivity_scale) * sens
            ) * mse
            if direction_weight > 0 and directions.numel():
                selected_directions = directions[:, start:stop, :]
                with _tf32_disabled(device):
                    projection = torch.einsum("rci,cgi->cgr", selected_directions, delta)
                direction = projection.square()
                if direction_importance.numel():
                    direction = direction * direction_importance.view(1, 1, -1)
                direction = float(direction_weight) * direction.sum(dim=2)
            else:
                direction = torch.zeros_like(mse)
            objective = reconstruction + direction
            index = objective.argmin(dim=1)
            channel_index = torch.arange(current.shape[0], device=device)
            selected_cost = objective[channel_index, index]
            selected_alpha = alpha[channel_index, index]

            if ratios.numel() > 1 and float(near_tie_threshold) >= 0.0:
                two_best = torch.topk(objective, k=2, dim=1, largest=False, sorted=True).values
                near_tie = (two_best[:, 1] - two_best[:, 0]).abs() <= float(near_tie_threshold)
                for local_channel in near_tie.nonzero(as_tuple=False).flatten().tolist():
                    row = current[local_channel]
                    scalar_costs = []
                    for ratio_index in range(ratios.numel()):
                        scalar_alpha = alpha[local_channel, ratio_index]
                        if bit >= 32:
                            scalar_delta = torch.zeros_like(row)
                        else:
                            qmax = max(1, 2 ** (bit - 1) - 1)
                            scale = scalar_alpha / qmax
                            quantized = (
                                torch.round(row.clamp(-scalar_alpha, scalar_alpha) / scale)
                                .clamp(-qmax, qmax)
                                * scale
                            )
                            scalar_delta = quantized - row
                        scalar_mse = scalar_delta.square().mean()
                        scalar_objective = float(reconstruction_weight) * (
                            1.0 + float(sensitivity_scale) * sens[local_channel, 0]
                        ) * scalar_mse
                        if direction_weight > 0 and directions.numel():
                            scalar_projection = (
                                directions[:, start + local_channel, :] @ scalar_delta
                            ).square()
                            if direction_importance.numel():
                                scalar_projection = scalar_projection * direction_importance
                            scalar_objective = scalar_objective + float(direction_weight) * scalar_projection.sum()
                        scalar_costs.append(scalar_objective)
                    scalar_costs_tensor = torch.stack(scalar_costs)
                    scalar_index = scalar_costs_tensor.argmin()
                    index[local_channel] = scalar_index
                    selected_cost[local_channel] = scalar_costs_tensor[scalar_index]
                    selected_alpha[local_channel] = alpha[local_channel, scalar_index]
                    scalar_fallback_count += 1

            chunk_costs.append(selected_cost)
            chunk_indices.append(index)
            chunk_alphas.append(selected_alpha)
        all_costs.append(torch.stack(chunk_costs, dim=1))
        all_indices.append(torch.stack(chunk_indices, dim=1))
        all_alphas.append(torch.stack(chunk_alphas, dim=1))
    return CandidateCostGrid(
        costs=torch.cat(all_costs, dim=0),
        alpha_indices=torch.cat(all_indices, dim=0),
        alphas=torch.cat(all_alphas, dim=0),
        scalar_fallback_count=scalar_fallback_count,
    )
