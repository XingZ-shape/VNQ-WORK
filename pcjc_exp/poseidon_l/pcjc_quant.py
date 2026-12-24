"""PCJC channel sensitivity and bit allocation for Poseidon-L wrappers."""

from __future__ import annotations

from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from ..sensitivity import DirectionInfo
from .quantization import (
    SwitchableQuantWrapper,
    fake_quant_symmetric_tensor,
    quant_wrappers,
    linear_weight_params_with_names,
)
from ..runtime.heap_allocation import allocate_incremental_bits
from ..runtime.candidate_kernels import candidate_cost_grid


def _rows(wrapper: SwitchableQuantWrapper, tensor: torch.Tensor) -> torch.Tensor:
    if wrapper.channel_dim == 0:
        return tensor.reshape(tensor.shape[0], -1)
    return torch.movedim(tensor, wrapper.channel_dim, 0).reshape(wrapper.channels(), -1)


def _unrows(wrapper: SwitchableQuantWrapper, rows: torch.Tensor, shape: Sequence[int]) -> torch.Tensor:
    front_shape = list(shape)
    if wrapper.channel_dim != 0:
        front_shape = list(torch.empty(*shape).movedim(wrapper.channel_dim, 0).shape)
    out = rows.reshape(front_shape)
    if wrapper.channel_dim == 0:
        return out
    return torch.movedim(out, 0, wrapper.channel_dim)


def channel_noise_table(model: torch.nn.Module, bit_choices: Sequence[int]) -> List[torch.Tensor]:
    tables: List[torch.Tensor] = []
    for wrapper in quant_wrappers(model):
        rows = _rows(wrapper, wrapper.weight.detach())
        layer_rows = []
        for row in rows:
            row_vals = []
            for bits in bit_choices:
                if int(bits) >= 32:
                    row_vals.append(0.0)
                else:
                    alpha = row.abs().amax().clamp_min(1e-6)
                    q = fake_quant_symmetric_tensor(row, alpha, int(bits))
                    row_vals.append(float(F.mse_loss(q, row).item()))
            layer_rows.append(row_vals)
        tables.append(torch.tensor(layer_rows, dtype=torch.float32))
    return tables


def avg_bits_channelwise(bits_by_layer: Sequence[Sequence[int]], model: torch.nn.Module) -> float:
    total = 0
    used = 0
    for bits, wrapper in zip(bits_by_layer, quant_wrappers(model)):
        rows = _rows(wrapper, wrapper.weight)
        row_params = rows.shape[1]
        total += int(wrapper.weight.numel())
        used += sum(int(b) * row_params for b in bits)
    return used / max(1, total)


def channelwise_physics_bit_allocation(
    model: torch.nn.Module,
    channel_sens: Sequence[torch.Tensor],
    noise_tables: Sequence[torch.Tensor],
    bit_choices: Sequence[int],
    target_avg_bits: float,
) -> Dict[str, object]:
    wrappers = quant_wrappers(model)
    bit_choices = sorted([int(b) for b in bit_choices])
    bits_by_layer = [[bit_choices[0]] * w.channels() for w in wrappers]
    total_params = sum(int(w.weight.numel()) for w in wrappers)
    bit_budget = float(target_avg_bits) * total_params

    row_params = [_rows(w, w.weight).shape[1] for w in wrappers]

    def current_cost() -> int:
        return sum(sum(int(b) * row_params[l] for b in bits) for l, bits in enumerate(bits_by_layer))

    def distortion(l: int, c: int, b: int) -> float:
        return float(channel_sens[l][c].item()) * float(noise_tables[l][c, bit_choices.index(int(b))].item())

    bits_by_layer = allocate_incremental_bits(
        initial_bits=bits_by_layer,
        bit_choices=bit_choices,
        row_params=row_params,
        bit_budget=bit_budget,
        distortion=distortion,
        full_tie_break=False,
    )

    weighted_distortion = sum(
        distortion(l, c, bits_by_layer[l][c])
        for l, wrapper in enumerate(wrappers)
        for c in range(wrapper.channels())
    )
    return {
        "bits_by_layer": bits_by_layer,
        "average_bits": avg_bits_channelwise(bits_by_layer, model),
        "target_avg_bits": float(target_avg_bits),
        "weighted_distortion": weighted_distortion,
    }


@torch.enable_grad()
def estimate_channel_sensitivity_and_directions(
    model: torch.nn.Module,
    signal_fn: Callable[[], torch.Tensor],
    hutchinson_samples: int,
    lowrank_rank: int,
    normalize_channel_sens: bool = True,
    max_direction_params: int = 2_000_000,
    reuse_signal_graph: bool = False,
) -> Dict[str, object]:
    """Estimate PCJC/structure sensitivity for selected Poseidon quant layers."""

    model.eval()
    params = linear_weight_params_with_names(model)
    wrappers = quant_wrappers(model)
    weight_params = [p for _, p in params]
    if not weight_params:
        raise ValueError("No Poseidon quantization wrappers were installed.")
    requires_grad_state = [(p, bool(p.requires_grad)) for p in model.parameters()]
    for p, _ in requires_grad_state:
        p.requires_grad_(False)
    for p in weight_params:
        p.requires_grad_(True)

    device = weight_params[0].device
    channel_accum = [torch.zeros(w.channels(), device=device) for w in wrappers]
    grad_bank: List[List[torch.Tensor]] = [[] for _ in wrappers]

    try:
        shared_signal = signal_fn() if reuse_signal_graph else None
        for k in range(int(hutchinson_samples)):
            model.zero_grad(set_to_none=True)
            sig_vec = shared_signal if shared_signal is not None else signal_fn()
            v = torch.randint_like(sig_vec, low=0, high=2, dtype=torch.int64).float().mul_(2.0).sub_(1.0)
            scalar = torch.dot(sig_vec, v)
            grads = torch.autograd.grad(
                scalar,
                weight_params,
                retain_graph=bool(reuse_signal_graph and k + 1 < int(hutchinson_samples)),
                create_graph=False,
                allow_unused=True,
            )
            for i, (wrapper, grad) in enumerate(zip(wrappers, grads)):
                if grad is None:
                    continue
                rows = _rows(wrapper, grad.detach()).float()
                rows = torch.nan_to_num(rows, nan=0.0, posinf=0.0, neginf=0.0)
                channel_accum[i] += rows.pow(2).mean(dim=1)
                if rows.numel() <= int(max_direction_params):
                    grad_bank[i].append(rows.reshape(-1).detach().cpu())
            print(f"[Poseidon sensitivity] probe {k + 1}/{hutchinson_samples}, signature_dim={sig_vec.numel()}")

        channel_sens: List[torch.Tensor] = []
        direction_infos: List[DirectionInfo] = []
        for i, wrapper in enumerate(wrappers):
            sens = channel_accum[i].float() / max(1, int(hutchinson_samples))
            sens = torch.nan_to_num(sens, nan=0.0, posinf=0.0, neginf=0.0)
            if normalize_channel_sens:
                mean = sens.mean()
                if (not bool(torch.isfinite(mean).item())) or float(mean.item()) <= 1e-20:
                    sens = torch.ones_like(sens)
                else:
                    sens = sens / mean.clamp_min(1e-12)
            channel_sens.append(sens.detach().cpu())

            if not grad_bank[i] or int(lowrank_rank) <= 0:
                direction_infos.append(DirectionInfo(torch.empty(0, wrapper.channels(), _rows(wrapper, wrapper.weight).shape[1]), torch.empty(0)))
                continue
            G = torch.stack(grad_bank[i], dim=0)
            rank = min(int(lowrank_rank), G.shape[0], G.shape[1])
            try:
                _, sig_all, vh = torch.linalg.svd(G, full_matrices=False)
            except RuntimeError:
                _, sig_all, vh = torch.linalg.svd(G.cpu(), full_matrices=False)
            dirs = vh[:rank].reshape(rank, wrapper.channels(), -1).contiguous().cpu()
            flat = dirs.reshape(rank, -1)
            flat = flat / flat.norm(dim=1, keepdim=True).clamp_min(1e-12)
            dirs = flat.reshape_as(dirs).contiguous()
            direction_infos.append(DirectionInfo(directions=dirs, singular_values=sig_all[:rank].contiguous().cpu()))

        return {
            "layer_names": [n for n, _ in params],
            "channel_sensitivity": channel_sens,
            "direction_infos": direction_infos,
        }
    finally:
        model.zero_grad(set_to_none=True)
        for p, flag in requires_grad_state:
            p.requires_grad_(flag)


def direction_row_penalty(
    delta_row: torch.Tensor,
    direction_info: DirectionInfo,
    channel_idx: int,
    direction_lambda: float,
    singular_power: float = 1.0,
) -> torch.Tensor:
    if direction_lambda <= 0 or direction_info.directions.numel() == 0:
        return delta_row.new_tensor(0.0)
    dirs = direction_info.directions.to(device=delta_row.device, dtype=delta_row.dtype)
    sig = direction_info.singular_values.to(device=delta_row.device, dtype=delta_row.dtype)
    row_dirs = dirs[:, channel_idx, :]
    proj = torch.matmul(row_dirs, delta_row)
    if sig.numel() > 0:
        weights = sig.pow(singular_power)
        weights = weights / weights.mean().clamp_min(1e-12)
    else:
        weights = torch.ones_like(proj)
    return float(direction_lambda) * (weights * proj.pow(2)).sum()


def select_channel_alphas_by_grid(
    model: torch.nn.Module,
    bits_by_layer: Sequence[Sequence[int]],
    channel_sens: Sequence[torch.Tensor],
    direction_infos: Sequence[DirectionInfo],
    alpha_grid: Sequence[float],
    sensitivity_lambda: float,
    direction_lambda: float,
    device: torch.device,
    runtime_mode: str = "accelerated",
) -> List[torch.Tensor]:
    alpha_by_layer: List[torch.Tensor] = []
    for l, wrapper in enumerate(quant_wrappers(model)):
        rows = _rows(wrapper, wrapper.weight.detach()).to(device)
        def scalar_selected() -> torch.Tensor:
            selected = []
            for c, row in enumerate(rows):
                bits = int(bits_by_layer[l][c])
                base_alpha = row.abs().amax().clamp_min(1e-6)
                sens = channel_sens[l][c].to(device=device, dtype=row.dtype)
                best_obj: Optional[torch.Tensor] = None
                best_alpha = base_alpha
                for ratio in alpha_grid:
                    alpha = base_alpha * float(ratio)
                    q = fake_quant_symmetric_tensor(row, alpha, bits)
                    delta = q - row
                    mse = delta.pow(2).mean()
                    direction = direction_row_penalty(delta, direction_infos[l], c, direction_lambda)
                    obj = mse + float(sensitivity_lambda) * sens * mse + direction
                    if best_obj is None or float(obj.item()) < float(best_obj.item()):
                        best_obj = obj
                        best_alpha = alpha
                selected.append(best_alpha.detach().float().cpu())
            return torch.stack(selected).clamp_min(1e-6)

        if str(runtime_mode) == "reference":
            layer_alpha = scalar_selected()
        else:
            layer_choices = sorted({int(value) for value in bits_by_layer[l]})
            grid = candidate_cost_grid(
                rows,
                channel_sens[l].to(device=device, dtype=rows.dtype),
                direction_infos[l],
                layer_choices,
                alpha_grid,
                reconstruction_weight=1.0,
                direction_weight=direction_lambda,
                sensitivity_scale=sensitivity_lambda,
                singular_power=1.0,
            )
            selected = [
                grid.alphas[channel, layer_choices.index(int(bits))].detach().float().cpu()
                for channel, bits in enumerate(bits_by_layer[l])
            ]
            layer_alpha = torch.stack(selected).clamp_min(1e-6)
            if str(runtime_mode) == "verify":
                reference_alpha = scalar_selected()
                if not torch.equal(layer_alpha, reference_alpha):
                    layer_alpha = reference_alpha
        alpha_by_layer.append(layer_alpha)
        print(
            f"[Poseidon alpha search] layer={l} name={wrapper.qualified_name} "
            f"alpha_mean={layer_alpha.mean().item():.4e}"
        )
    return alpha_by_layer


def apply_bits_and_alphas(
    model: torch.nn.Module,
    bits_by_layer: Sequence[Sequence[int]],
    alpha_by_layer: Sequence[torch.Tensor],
) -> None:
    for wrapper, bits, alpha in zip(quant_wrappers(model), bits_by_layer, alpha_by_layer):
        wrapper.set_channel_bits(bits)
        wrapper.set_alpha(alpha)
        wrapper.materialize_hard_weight()


def print_channel_bit_summary(
    title: str,
    layer_names: Sequence[str],
    bits_by_layer: Sequence[Sequence[int]],
    channel_sens: Sequence[torch.Tensor],
) -> None:
    print(f"\n=== {title} channel-wise bit summary ===")
    for l, name in enumerate(layer_names):
        bits = np.array(bits_by_layer[l], dtype=np.int64)
        sens = channel_sens[l].detach().cpu().numpy()
        unique, counts = np.unique(bits, return_counts=True)
        bit_count = ", ".join([f"{int(u)}bit:{int(c)}" for u, c in zip(unique, counts)])
        print(f"{name:70s} sens_mean={sens.mean():.3e} sens_max={sens.max():.3e} bits=({bit_count})")
