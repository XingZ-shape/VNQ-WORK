"""Cross-layer sensitivity estimation for the plain-MLP PCJC v2 path."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Sequence, Union

import torch
import torch.nn as nn

from pcjc_exp.sensitivity import DirectionInfo
from pcjc_exp.runtime.sensitivity import hutchinson_gradients


@dataclass
class MLPPCJCSensitivityResult:
    layer_names: List[str]
    raw_sensitivity: List[torch.Tensor]
    channel_sensitivity: List[torch.Tensor]
    direction_infos: List[DirectionInfo]
    variability: List[torch.Tensor]


def globally_normalize_channel_sensitivity(
    raw: Sequence[torch.Tensor], floor_ratio: float = 1e-3
) -> List[torch.Tensor]:
    """Normalize once across all layers, preserving cross-layer magnitude."""
    if not raw:
        return []
    flat = torch.cat([tensor.detach().float().reshape(-1).cpu() for tensor in raw])
    finite_positive = flat[torch.isfinite(flat) & (flat > 0)]
    if finite_positive.numel():
        scale = finite_positive.median().clamp_min(1e-12)
    else:
        scale = torch.tensor(1.0)
    floor = scale * max(0.0, float(floor_ratio))
    return [
        tensor.detach().float().cpu().clamp_min(float(floor)) / float(scale)
        for tensor in raw
    ]


@torch.enable_grad()
def estimate_mlp_pcjc_sensitivity(
    fp_model: nn.Module,
    signal_fns: Union[Callable[[], torch.Tensor], Sequence[Callable[[], torch.Tensor]]],
    hutchinson_samples: int,
    lowrank_rank: int,
    floor_ratio: float = 1e-3,
    reuse_signal_graph: bool = False,
) -> MLPPCJCSensitivityResult:
    """Estimate composite sensitivity over fixed batches without updating weights."""
    callbacks = [signal_fns] if callable(signal_fns) else list(signal_fns)
    if not callbacks:
        raise ValueError("At least one fixed-batch signal callback is required")
    named_weights = [
        (f"{name}.weight", module.weight)
        for name, module in fp_model.named_modules()
        if isinstance(module, nn.Linear)
    ]
    if not named_weights:
        raise ValueError("No Linear weights found")

    was_training = fp_model.training
    requires_grad = {name: parameter.requires_grad for name, parameter in fp_model.named_parameters()}
    fp_model.eval()
    for _, parameter in named_weights:
        parameter.requires_grad_(True)

    batch_sensitivity: List[List[torch.Tensor]] = []
    grad_banks: List[List[torch.Tensor]] = [[] for _ in named_weights]
    try:
        for callback in callbacks:
            accum = [torch.zeros(weight.shape[0], device=weight.device) for _, weight in named_weights]
            fp_model.zero_grad(set_to_none=True)
            probe_gradients = hutchinson_gradients(
                callback,
                [weight for _, weight in named_weights],
                samples=hutchinson_samples,
                reuse_signal_graph=reuse_signal_graph,
                probe_style="bernoulli",
            )
            for gradients in probe_gradients:
                for index, gradient in enumerate(gradients):
                    detached = gradient.detach()
                    accum[index] += detached.square().mean(dim=1)
                    grad_banks[index].append(detached.reshape(-1).cpu())
            batch_sensitivity.append(
                [value / max(1, int(hutchinson_samples)) for value in accum]
            )
    finally:
        for name, parameter in fp_model.named_parameters():
            parameter.requires_grad_(requires_grad[name])
        fp_model.train(was_training)

    raw: List[torch.Tensor] = []
    variability: List[torch.Tensor] = []
    direction_infos: List[DirectionInfo] = []
    for layer_index, (_, weight) in enumerate(named_weights):
        per_batch = torch.stack(
            [batch[layer_index].detach().cpu() for batch in batch_sensitivity], dim=0
        )
        raw.append(per_batch.mean(dim=0))
        variability.append(per_batch.std(dim=0, unbiased=False))

        gradient_matrix = torch.stack(grad_banks[layer_index], dim=0)
        rank = min(int(lowrank_rank), *gradient_matrix.shape)
        if rank <= 0:
            directions = torch.empty(0, *weight.shape)
            singular_values = torch.empty(0)
        else:
            _, singular_values_all, right = torch.linalg.svd(
                gradient_matrix, full_matrices=False
            )
            flat = right[:rank]
            flat = flat / flat.norm(dim=1, keepdim=True).clamp_min(1e-12)
            directions = flat.reshape(rank, *weight.shape).contiguous()
            singular_values = singular_values_all[:rank].contiguous()
        direction_infos.append(DirectionInfo(directions, singular_values))

    return MLPPCJCSensitivityResult(
        layer_names=[name for name, _ in named_weights],
        raw_sensitivity=raw,
        channel_sensitivity=globally_normalize_channel_sensitivity(raw, floor_ratio),
        direction_infos=direction_infos,
        variability=variability,
    )
