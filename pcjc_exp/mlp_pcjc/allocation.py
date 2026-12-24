"""Direction-aware cross-layer bit allocation for MLP-PCJC v2."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence

import torch
import torch.nn as nn

from pcjc_exp.sensitivity import DirectionInfo
from pcjc_exp.runtime.heap_allocation import allocate_incremental_bits
from pcjc_exp.runtime.candidate_kernels import candidate_cost_grid


@dataclass
class MLPPCJCAllocationResult:
    bits_by_layer: List[List[int]]
    alpha_by_layer: List[torch.Tensor]
    average_bits: float
    target_average_bits: float
    weighted_distortion: float
    minimum_feasible_bits: float


def _linear_layers(model: nn.Module) -> List[nn.Linear]:
    return [module for module in model.modules() if isinstance(module, nn.Linear)]


def _available_floor(choices: Sequence[int], requested: Optional[int]) -> int:
    if requested is None or int(requested) <= 0:
        return int(choices[0])
    for bits in choices:
        if bits >= int(requested):
            return int(bits)
    return int(choices[-1])


def _quantize_row(row: torch.Tensor, bits: int, alpha: torch.Tensor) -> torch.Tensor:
    if bits >= 32:
        return row
    qmax = max(1, 2 ** (int(bits) - 1) - 1)
    scale = alpha.clamp_min(1e-8) / qmax
    return torch.round(row.clamp(-alpha, alpha) / scale).clamp(-qmax, qmax) * scale


def _direction_cost(
    delta: torch.Tensor,
    direction: DirectionInfo,
    channel: int,
    weight: float,
) -> float:
    if weight <= 0 or direction.directions.numel() == 0:
        return 0.0
    row_directions = direction.directions[:, channel, :].to(delta)
    projections = row_directions.matmul(delta)
    singular_values = direction.singular_values.to(delta)
    if singular_values.numel():
        importance = singular_values.square()
        importance = importance / importance.mean().clamp_min(1e-12)
    else:
        importance = torch.ones_like(projections)
    return float(weight * (importance * projections.square()).sum().item())


def allocate_mlp_pcjc_bits(
    model: nn.Module,
    channel_sensitivity: Sequence[torch.Tensor],
    direction_infos: Sequence[DirectionInfo],
    bit_choices: Sequence[int],
    target_avg_bits: float,
    *,
    first_min_bits: Optional[int] = None,
    last_min_bits: Optional[int] = None,
    hidden_min_bits: int = 3,
    allow_two_bit: bool = False,
    alpha_grid: Sequence[float] = (0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2),
    reconstruction_weight: float = 1.0,
    direction_weight: float = 1.0,
    runtime_mode: str = "accelerated",
) -> MLPPCJCAllocationResult:
    """Allocate bits globally under a parameter-weighted exact budget."""
    layers = _linear_layers(model)
    if len(channel_sensitivity) != len(layers) or len(direction_infos) != len(layers):
        raise ValueError("Sensitivity/direction layer count mismatch")
    choices = sorted({int(bits) for bits in bit_choices if allow_two_bit or int(bits) > 2})
    if not choices:
        raise ValueError("No usable bit choices")

    def scalar_tables():
        scalar_costs: List[List[dict[int, float]]] = []
        scalar_alphas: List[List[dict[int, torch.Tensor]]] = []
        for layer_index, layer in enumerate(layers):
            weight = layer.weight.detach().cpu()
            sensitivity = channel_sensitivity[layer_index].detach().float().cpu()
            if sensitivity.numel() != weight.shape[0]:
                raise ValueError("Channel sensitivity length mismatch")
            layer_costs: List[dict[int, float]] = []
            layer_alphas: List[dict[int, torch.Tensor]] = []
            for channel, row in enumerate(weight):
                base_alpha = row.abs().max().clamp_min(1e-6)
                costs: dict[int, float] = {}
                alphas: dict[int, torch.Tensor] = {}
                for bits in choices:
                    best_cost = float("inf")
                    best_alpha = base_alpha
                    for ratio in alpha_grid:
                        alpha = base_alpha * float(ratio)
                        delta = _quantize_row(row, bits, alpha) - row
                        mse = float(delta.square().mean().item())
                        reconstruction = float(reconstruction_weight) * (
                            1.0 + float(sensitivity[channel].item())
                        ) * mse
                        direction = _direction_cost(
                            delta, direction_infos[layer_index], channel, direction_weight
                        )
                        cost = reconstruction + direction
                        if cost < best_cost:
                            best_cost = cost
                            best_alpha = alpha
                    costs[bits] = best_cost
                    alphas[bits] = best_alpha.detach().clone()
                layer_costs.append(costs)
                layer_alphas.append(alphas)
            scalar_costs.append(layer_costs)
            scalar_alphas.append(layer_alphas)
        return scalar_costs, scalar_alphas

    def accelerated_tables():
        accelerated_costs: List[List[dict[int, float]]] = []
        accelerated_alphas: List[List[dict[int, torch.Tensor]]] = []
        for layer_index, layer in enumerate(layers):
            weight = layer.weight.detach()
            sensitivity = channel_sensitivity[layer_index].detach().to(
                device=weight.device, dtype=weight.dtype
            )
            grid = candidate_cost_grid(
                weight,
                sensitivity,
                direction_infos[layer_index],
                choices,
                alpha_grid,
                reconstruction_weight=reconstruction_weight,
                direction_weight=direction_weight,
                singular_power=2.0,
            )
            layer_costs = []
            layer_alphas = []
            for channel in range(weight.shape[0]):
                layer_costs.append({
                    bits: float(grid.costs[channel, bit_index].item())
                    for bit_index, bits in enumerate(choices)
                })
                layer_alphas.append({
                    bits: grid.alphas[channel, bit_index].detach().float().cpu()
                    for bit_index, bits in enumerate(choices)
                })
            accelerated_costs.append(layer_costs)
            accelerated_alphas.append(layer_alphas)
        return accelerated_costs, accelerated_alphas

    if str(runtime_mode) == "reference":
        candidate_costs, candidate_alphas = scalar_tables()
    else:
        candidate_costs, candidate_alphas = accelerated_tables()
        if str(runtime_mode) == "verify":
            reference_costs, reference_alphas = scalar_tables()
            exact_indices = all(
                torch.equal(candidate_alphas[layer][channel][bits], reference_alphas[layer][channel][bits])
                for layer in range(len(layers))
                for channel in range(layers[layer].weight.shape[0])
                for bits in choices
            )
            equivalent_costs = all(
                abs(candidate_costs[layer][channel][bits] - reference_costs[layer][channel][bits])
                <= 1e-7 * max(
                    1.0,
                    abs(candidate_costs[layer][channel][bits]),
                    abs(reference_costs[layer][channel][bits]),
                )
                for layer in range(len(layers))
                for channel in range(layers[layer].weight.shape[0])
                for bits in choices
            )
            if not exact_indices or not equivalent_costs:
                candidate_costs, candidate_alphas = reference_costs, reference_alphas

    floors: List[int] = []
    for layer_index in range(len(layers)):
        requested = hidden_min_bits
        if layer_index == 0 and first_min_bits:
            requested = max(requested, int(first_min_bits))
        if layer_index == len(layers) - 1 and last_min_bits:
            requested = max(requested, int(last_min_bits))
        floors.append(_available_floor(choices, requested))

    bits_by_layer = [[floors[index]] * layer.weight.shape[0] for index, layer in enumerate(layers)]
    total_weights = sum(layer.weight.numel() for layer in layers)

    def used_bit_units() -> int:
        return sum(
            sum(bits * layer.weight.shape[1] for bits in bits_by_layer[index])
            for index, layer in enumerate(layers)
        )

    minimum_feasible = used_bit_units() / max(total_weights, 1)
    budget = float(target_avg_bits) * total_weights
    if used_bit_units() > budget + 1e-9:
        raise ValueError(
            f"Bit budget is infeasible: target={target_avg_bits:.6g}, "
            f"minimum={minimum_feasible:.6g} under requested floors"
        )

    bits_by_layer = allocate_incremental_bits(
        initial_bits=bits_by_layer,
        bit_choices=choices,
        row_params=[layer.weight.shape[1] for layer in layers],
        bit_budget=budget,
        distortion=lambda layer, channel, bits: candidate_costs[layer][channel][bits],
        full_tie_break=True,
    )

    alpha_by_layer = [
        torch.stack(
            [candidate_alphas[layer_index][channel][bits] for channel, bits in enumerate(layer_bits)]
        )
        for layer_index, layer_bits in enumerate(bits_by_layer)
    ]
    distortion = sum(
        candidate_costs[layer_index][channel][bits]
        for layer_index, layer_bits in enumerate(bits_by_layer)
        for channel, bits in enumerate(layer_bits)
    )
    return MLPPCJCAllocationResult(
        bits_by_layer=bits_by_layer,
        alpha_by_layer=alpha_by_layer,
        average_bits=used_bit_units() / max(total_weights, 1),
        target_average_bits=float(target_avg_bits),
        weighted_distortion=float(distortion),
        minimum_feasible_bits=float(minimum_feasible),
    )
