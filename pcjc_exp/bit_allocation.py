"""Channel-wise bit allocation and clipping-range grid search."""

from ._common import *
from .models import MLP
from .quantization import fake_quant_symmetric_channelwise_grid, fake_quant_symmetric_tensor, get_fp_linear_layers
from .sensitivity import DirectionInfo
from .runtime.heap_allocation import allocate_incremental_bits

def row_quant_mse(row: torch.Tensor, bits: int, alpha: Optional[torch.Tensor] = None) -> float:
    if bits >= 32:
        return 0.0
    if alpha is None:
        alpha = row.detach().abs().max().clamp_min(1e-6)
    q = fake_quant_symmetric_tensor(row.detach(), alpha.to(row.device), bits)
    return F.mse_loss(q, row.detach()).item()


def channel_noise_table(fp_model: MLP, bit_choices: Sequence[int]) -> List[torch.Tensor]:
    tables: List[torch.Tensor] = []
    bit_choices = [int(b) for b in bit_choices]
    for layer in get_fp_linear_layers(fp_model):
        w = layer.weight.detach()
        rows = [[row_quant_mse(w[c], b) for b in bit_choices] for c in range(w.shape[0])]
        tables.append(torch.tensor(rows, dtype=torch.float32))
    return tables


def avg_bits_channelwise(bits_by_layer: Sequence[Sequence[int]], fp_model: MLP) -> float:
    total = 0
    used = 0
    for bits, layer in zip(bits_by_layer, get_fp_linear_layers(fp_model)):
        total += layer.weight.numel()
        used += sum(int(b) * layer.weight.shape[1] for b in bits)
    return used / max(1, total)


def _resolve_available_min_bit(bit_choices: Sequence[int], requested: Optional[int]) -> Optional[int]:
    if requested is None or int(requested) <= 0:
        return None
    choices = sorted([int(b) for b in bit_choices])
    for b in choices:
        if b >= int(requested):
            return b
    return choices[-1]


def channelwise_physics_bit_allocation(fp_model: MLP, channel_sens: Sequence[torch.Tensor], noise_tables: Sequence[torch.Tensor],
                                       bit_choices: Sequence[int], target_avg_bits: float,
                                       first_layer_min_bits: Optional[int] = None,
                                       last_layer_min_bits: Optional[int] = None) -> Dict[str, object]:
    bit_choices = sorted([int(b) for b in bit_choices])
    bits_by_layer = [[bit_choices[0]] * layer.weight.shape[0] for layer in get_fp_linear_layers(fp_model)]
    first_floor = _resolve_available_min_bit(bit_choices, first_layer_min_bits)
    last_floor = _resolve_available_min_bit(bit_choices, last_layer_min_bits)
    if bits_by_layer and first_floor is not None:
        bits_by_layer[0] = [max(int(b), int(first_floor)) for b in bits_by_layer[0]]
    if bits_by_layer and last_floor is not None:
        bits_by_layer[-1] = [max(int(b), int(last_floor)) for b in bits_by_layer[-1]]
    total_params = sum(layer.weight.numel() for layer in get_fp_linear_layers(fp_model))
    bit_budget = target_avg_bits * total_params

    def current_cost() -> int:
        return sum(sum(int(b) * layer.weight.shape[1] for b in bits)
                   for bits, layer in zip(bits_by_layer, get_fp_linear_layers(fp_model)))

    def distortion(l: int, c: int, b: int) -> float:
        return float(channel_sens[l][c].item()) * float(noise_tables[l][c, bit_choices.index(int(b))].item())

    bits_by_layer = allocate_incremental_bits(
        initial_bits=bits_by_layer,
        bit_choices=bit_choices,
        row_params=[layer.weight.shape[1] for layer in get_fp_linear_layers(fp_model)],
        bit_budget=bit_budget,
        distortion=distortion,
        full_tie_break=False,
    )

    weighted_distortion = sum(distortion(l, c, bits_by_layer[l][c])
                              for l, layer in enumerate(get_fp_linear_layers(fp_model))
                              for c in range(layer.weight.shape[0]))
    return {
        'bits_by_layer': bits_by_layer,
        'average_bits': avg_bits_channelwise(bits_by_layer, fp_model),
        'target_avg_bits': float(target_avg_bits),
        'weighted_distortion': weighted_distortion,
        'first_layer_min_bits': 0 if first_floor is None else int(first_floor),
        'last_layer_min_bits': 0 if last_floor is None else int(last_floor),
    }


def direction_row_penalty(delta_row: torch.Tensor, direction_info: DirectionInfo, channel_idx: int,
                          direction_lambda: float, singular_power: float = 1.0) -> float:
    """Backward-compatible scalar row penalty.

    Kept for diagnostics and exact API compatibility. The main alpha-search path
    uses vectorized_direction_penalty_grid below.
    """
    dirs = direction_info.directions
    sig = direction_info.singular_values
    if dirs.numel() == 0 or direction_lambda <= 0:
        return 0.0
    dirs = dirs.to(delta_row.device)
    sig = sig.to(delta_row.device)
    row_dirs = dirs[:, channel_idx, :]
    proj = torch.matmul(row_dirs, delta_row)
    if sig.numel() > 0:
        w = sig.pow(singular_power)
        w = w / w.mean().clamp_min(1e-12)
    else:
        w = torch.ones_like(proj)
    return float(direction_lambda * (w * proj.pow(2)).sum().item())


def vectorized_direction_penalty_grid(delta_grid: torch.Tensor, direction_info: DirectionInfo,
                                      direction_lambda: float, singular_power: float = 1.0) -> torch.Tensor:
    """Compute direction penalties for all channels and alpha candidates at once.

    Args:
        delta_grid: [C, G, I], where C is output channels, G is alpha candidates,
            and I is input features.
        direction_info.directions: [R, C, I].

    Returns:
        penalties: [C, G], exactly matching the previous per-channel objective
        direction_lambda * sum_r normalized_sigma_r * <dir[r,c], delta[c,g]>^2.
    """
    if direction_lambda <= 0:
        return torch.zeros(delta_grid.shape[:2], device=delta_grid.device, dtype=delta_grid.dtype)
    dirs = direction_info.directions
    sig = direction_info.singular_values
    if dirs.numel() == 0:
        return torch.zeros(delta_grid.shape[:2], device=delta_grid.device, dtype=delta_grid.dtype)

    dirs = dirs.to(device=delta_grid.device, dtype=delta_grid.dtype)
    sig = sig.to(device=delta_grid.device, dtype=delta_grid.dtype)
    # proj[c, g, r] = <dirs[r, c, :], delta_grid[c, g, :]>
    proj = torch.einsum('rci,cgi->cgr', dirs, delta_grid)
    if sig.numel() > 0:
        weights = sig.pow(singular_power)
        weights = weights / weights.mean().clamp_min(1e-12)
    else:
        weights = torch.ones(proj.shape[-1], device=delta_grid.device, dtype=delta_grid.dtype)
    return float(direction_lambda) * (proj.pow(2) * weights.view(1, 1, -1)).sum(dim=-1)


def select_channel_alphas_by_grid(fp_model: MLP, bits_by_layer: Sequence[Sequence[int]],
                                  channel_sens: Sequence[torch.Tensor], direction_infos: Sequence[DirectionInfo],
                                  alpha_grid: Sequence[float], sensitivity_lambda: float, direction_lambda: float,
                                  device: torch.device,
                                  base_alpha_by_layer: Optional[Sequence[torch.Tensor]] = None) -> List[torch.Tensor]:
    """Vectorized channel-wise alpha grid search.

    This preserves the original objective and the original independent
    per-channel argmin. The only change is implementation: instead of looping
    over C channels and G alpha candidates in Python, it materializes a
    [C, G, in_features] tensor and evaluates all candidates on the GPU.
    """
    alpha_by_layer: List[torch.Tensor] = []
    ratios = torch.tensor([float(r) for r in alpha_grid], device=device, dtype=torch.float32).view(1, -1)
    for l, layer in enumerate(get_fp_linear_layers(fp_model)):
        w = layer.weight.detach().to(device)
        C = w.shape[0]
        bits = torch.tensor([int(b) for b in bits_by_layer[l]], device=device, dtype=torch.long)
        sens = channel_sens[l].to(device=device, dtype=w.dtype).view(C, 1)

        if base_alpha_by_layer is None:
            base_alpha = w.abs().amax(dim=1).clamp_min(1e-6)
        else:
            base_alpha = base_alpha_by_layer[l].to(device=device, dtype=w.dtype).view(C).clamp_min(1e-6)
        alpha_candidates = base_alpha.view(C, 1) * ratios.to(dtype=w.dtype)

        q_grid = fake_quant_symmetric_channelwise_grid(w, alpha_candidates, bits)
        delta_grid = q_grid - w[:, None, :]
        mse_grid = delta_grid.pow(2).mean(dim=2)
        direction_grid = vectorized_direction_penalty_grid(delta_grid, direction_infos[l], direction_lambda)
        obj_grid = mse_grid + float(sensitivity_lambda) * sens * mse_grid + direction_grid

        best_idx = torch.argmin(obj_grid, dim=1)
        selected = alpha_candidates[torch.arange(C, device=device), best_idx].detach().cpu().clamp_min(1e-6)
        alpha_by_layer.append(selected)
        print(f'[Alpha search/vectorized] layer={l} alpha_mean={selected.mean().item():.4e} min={selected.min().item():.4e} max={selected.max().item():.4e}')
    return alpha_by_layer


def print_channel_bit_summary(title: str, layer_names: Sequence[str], bits_by_layer: Sequence[Sequence[int]], channel_sens: Sequence[torch.Tensor]) -> None:
    print(f'\n=== {title} channel-wise bit summary ===')
    for l, name in enumerate(layer_names):
        bits = np.array(bits_by_layer[l], dtype=np.int64)
        sens = channel_sens[l].detach().cpu().numpy()
        unique, counts = np.unique(bits, return_counts=True)
        bit_count = ', '.join([f'{int(u)}bit:{int(c)}' for u, c in zip(unique, counts)])
        print(f'{name:30s} sens_mean={sens.mean():.3e} sens_max={sens.max():.3e} bits=({bit_count})')
