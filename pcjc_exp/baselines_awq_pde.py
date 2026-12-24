"""AWQ-PDE baseline for calibration-driven neural PDE weight quantization."""

from ._common import *
from .physics import ScalarPhysics
from .quantization import _model_net, _replace_linear_children, get_fp_linear_layers


@dataclass(frozen=True)
class AWQPDEConfig:
    """Configuration for the AWQ-to-neural-PDE adaptation.

    The implementation follows AWQ's core PTQ pieces: activation-aware
    per-input-channel scaling, grouped weight-only quantization, grid-search
    scale selection, and optional clipping. The search objective is adapted to
    neural PDEs by using teacher-output MSE plus PDE residual loss.
    """

    bits: int = 4
    group_size: int = 128
    calib_batches: int = 8
    calib_batch: int = 512
    search_grid: int = 20
    clip_grid: int = 10
    clip_min: float = 0.5
    mse_w: float = 1.0
    pde_w: float = 0.1
    boundary_w: float = 0.0
    quantize_first: bool = True
    quantize_last: bool = True


def fake_quant_groupwise_weight(w: torch.Tensor, bits: int, group_size: int,
                                clip_shrink: torch.Tensor | float = 1.0) -> torch.Tensor:
    """Symmetric grouped weight-only fake quantization.

    Groups are formed along the input-channel dimension of a Linear weight
    matrix [out_features, in_features], matching AWQ's grouped weight
    quantization setting. ``clip_shrink`` can be a scalar or [out, groups].
    """

    if int(bits) >= 32:
        return w
    if w.dim() != 2:
        raise ValueError(f'Expected a 2D Linear weight, got shape={tuple(w.shape)}')

    qmax = 2 ** (int(bits) - 1) - 1
    qmin = -qmax
    group = int(group_size)
    if group <= 0:
        group = w.shape[1]
    out_features, in_features = w.shape
    n_groups = int(math.ceil(in_features / group))
    pad_cols = n_groups * group - in_features
    w_pad = F.pad(w, (0, pad_cols)) if pad_cols else w
    grouped = w_pad.reshape(out_features, n_groups, group)
    alpha = grouped.detach().abs().amax(dim=2, keepdim=True).clamp_min(1e-8)
    shrink = torch.as_tensor(clip_shrink, device=w.device, dtype=w.dtype)
    if shrink.dim() == 0:
        alpha = alpha * shrink.clamp_min(1e-6)
    else:
        alpha = alpha * shrink.to(device=w.device, dtype=w.dtype).view(out_features, n_groups, 1).clamp_min(1e-6)
    scale = alpha / max(1, qmax)
    clipped = torch.clamp(grouped, -alpha, alpha)
    q = torch.round(clipped / scale).clamp(qmin, qmax) * scale
    q = q.reshape(out_features, n_groups * group)
    return q[:, :in_features]


def awq_input_scale(mean_abs_activation: torch.Tensor, ratio: float) -> torch.Tensor:
    """AWQ scale search family s = act_mean ** ratio with normalization."""

    act = mean_abs_activation.detach().float().clamp_min(1e-6)
    scale = torch.pow(act, float(ratio)).clamp_min(1e-6)
    # AWQ normalizes scale to avoid changing the overall tensor range too much.
    denom = torch.sqrt(scale.max() * scale.min()).clamp_min(1e-6)
    return (scale / denom).clamp_min(1e-6)


class AWQPDELinear(nn.Module):
    """Linear layer with AWQ-selected scales and grouped weight-only quantization."""

    def __init__(self, fp: nn.Linear, bits: int = 4, group_size: int = 128, quantize: bool = True):
        super().__init__()
        self.quantize = bool(quantize)
        self.bits = int(bits)
        self.group_size = int(group_size)
        self.register_buffer('weight_fp', fp.weight.detach().clone())
        if fp.bias is not None:
            self.register_buffer('bias_fp', fp.bias.detach().clone())
        else:
            self.bias_fp = None
        self.register_buffer('input_scale', torch.ones(fp.weight.shape[1], dtype=torch.float32))
        self.register_buffer('clip_shrink', torch.tensor(1.0, dtype=torch.float32))

    def set_awq_params(self, input_scale: torch.Tensor, clip_shrink: float | torch.Tensor = 1.0) -> None:
        self.input_scale.copy_(input_scale.detach().to(device=self.input_scale.device, dtype=self.input_scale.dtype))
        clip_value = float(torch.as_tensor(clip_shrink).detach().mean().item())
        self.clip_shrink.copy_(torch.tensor(clip_value, device=self.clip_shrink.device, dtype=self.clip_shrink.dtype))

    def quantized_weight(self) -> torch.Tensor:
        if not self.quantize:
            return self.weight_fp
        scale = self.input_scale.to(device=self.weight_fp.device, dtype=self.weight_fp.dtype).view(1, -1).clamp_min(1e-6)
        scaled_weight = self.weight_fp * scale
        q_scaled = fake_quant_groupwise_weight(scaled_weight, self.bits, self.group_size, self.clip_shrink)
        return q_scaled / scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.quantized_weight(), self.bias_fp)


class AWQPDEMLP(nn.Module):
    """AWQ-PDE fake-quantized coordinate network."""

    def __init__(self, fp_model: nn.Module, bits: int = 4, group_size: int = 128,
                 quantize_first: bool = True, quantize_last: bool = True):
        super().__init__()
        linear_layers = get_fp_linear_layers(fp_model)
        n_linear = len(linear_layers)
        self.bits = int(bits)
        self.group_size = int(group_size)
        self.quantize_first = bool(quantize_first)
        self.quantize_last = bool(quantize_last)
        self.net = copy.deepcopy(_model_net(fp_model))

        def replace(layer: nn.Linear, linear_idx: int) -> nn.Module:
            should_quantize = True
            if linear_idx == 0 and not self.quantize_first:
                should_quantize = False
            if linear_idx == n_linear - 1 and not self.quantize_last:
                should_quantize = False
            return AWQPDELinear(layer, bits=self.bits, group_size=self.group_size, quantize=should_quantize)

        replaced = _replace_linear_children(self.net, replace)
        if replaced != n_linear:
            raise RuntimeError('Linear replacement count mismatch')

    def forward(self, xt: torch.Tensor) -> torch.Tensor:
        return self.net(xt)

    def awq_layers(self) -> List[AWQPDELinear]:
        return [m for m in self.modules() if isinstance(m, AWQPDELinear)]

    def quant_layers(self) -> List[AWQPDELinear]:
        return [m for m in self.awq_layers() if m.quantize]

    def effective_avg_weight_bits(self) -> float:
        total_bits = 0
        total_params = 0
        for layer in self.awq_layers():
            b = self.bits if layer.quantize else 32
            total_bits += int(b * layer.weight_fp.numel())
            total_params += layer.weight_fp.numel()
        return total_bits / max(1, total_params)

    def first_last_policy(self) -> Dict[str, float]:
        return {
            'first_layer_quantized': float(self.quantize_first),
            'last_layer_quantized': float(self.quantize_last),
            'effective_avg_weight_bits': float(self.effective_avg_weight_bits()),
        }


def collect_linear_activation_means(model: nn.Module, physics: ScalarPhysics, device: torch.device,
                                    batches: int, batch: int) -> List[torch.Tensor]:
    """Collect per-input-channel mean absolute activations for every Linear layer."""

    model.eval()
    linear_modules = get_fp_linear_layers(model)
    sums: List[Optional[torch.Tensor]] = [None] * len(linear_modules)
    counts = [0] * len(linear_modules)
    handles = []

    def make_hook(idx: int):
        def hook(module: nn.Module, inputs: Tuple[torch.Tensor, ...]) -> None:
            x = inputs[0].detach()
            x2 = x.reshape(-1, x.shape[-1]).abs()
            value = x2.sum(dim=0).float().cpu()
            sums[idx] = value if sums[idx] is None else sums[idx] + value
            counts[idx] += x2.shape[0]
        return hook

    for idx, module in enumerate(linear_modules):
        handles.append(module.register_forward_pre_hook(make_hook(idx)))
    with torch.no_grad():
        for _ in range(max(1, int(batches))):
            xt = physics.sample_interior(int(batch), device)
            _ = model(xt)
    for h in handles:
        h.remove()

    means: List[torch.Tensor] = []
    for idx, module in enumerate(linear_modules):
        if sums[idx] is None or counts[idx] <= 0:
            means.append(torch.ones(module.in_features))
        else:
            means.append((sums[idx] / float(counts[idx])).clamp_min(1e-6))
    return means


def _awq_objective(q_model: AWQPDEMLP, fp_model: nn.Module, physics: ScalarPhysics,
                   xt_mse: torch.Tensor, teacher_y: torch.Tensor, xt_pde: torch.Tensor,
                   boundary: Optional[torch.Tensor], config: AWQPDEConfig) -> Tuple[float, Dict[str, float]]:
    q_model.eval()
    with torch.no_grad():
        pred = q_model(xt_mse)
        mse = F.mse_loss(pred, teacher_y)
    pde = torch.tensor(0.0, device=xt_mse.device)
    if float(config.pde_w) != 0.0:
        pde = physics.pde_residual(q_model, xt_pde).pow(2).mean()
    bc = torch.tensor(0.0, device=xt_mse.device)
    if boundary is not None and float(config.boundary_w) != 0.0:
        bc = physics.periodic_boundary_error(q_model, boundary)
    total = float(config.mse_w) * mse + float(config.pde_w) * pde + float(config.boundary_w) * bc
    comps = {
        'mse': float(mse.detach().item()),
        'pde': float(pde.detach().item()),
        'boundary': float(bc.detach().item()),
        'total': float(total.detach().item()),
    }
    return comps['total'], comps


def build_awq_pde_model(fp_model: nn.Module, physics: ScalarPhysics, device: torch.device,
                        config: AWQPDEConfig) -> Tuple[AWQPDEMLP, Dict[str, float]]:
    """Build an AWQ-PDE model by grid-searching scales and clipping on calibration data."""

    fp_model.eval()
    q_model = AWQPDEMLP(
        fp_model,
        bits=config.bits,
        group_size=config.group_size,
        quantize_first=config.quantize_first,
        quantize_last=config.quantize_last,
    ).to(device)
    q_model.eval()

    act_means = collect_linear_activation_means(
        fp_model, physics, device,
        batches=config.calib_batches,
        batch=config.calib_batch,
    )
    xt_mse = physics.sample_interior(int(config.calib_batch), device)
    with torch.no_grad():
        teacher_y = fp_model(xt_mse).detach()
    xt_pde = physics.sample_interior(int(config.calib_batch), device)
    boundary = None
    if float(config.boundary_w) != 0.0:
        boundary = physics.sample_boundary_times(max(8, int(config.calib_batch) // 4), device)

    scale_grid = torch.linspace(0.0, 1.0, max(1, int(config.search_grid))).tolist()
    if int(config.clip_grid) <= 1:
        clip_grid = [1.0]
    else:
        clip_grid = torch.linspace(1.0, float(config.clip_min), int(config.clip_grid)).tolist()

    layer_stats: List[Dict[str, float]] = []
    awq_layers = q_model.awq_layers()
    for layer_idx, layer in enumerate(awq_layers):
        if not layer.quantize:
            layer_stats.append({
                'layer': float(layer_idx),
                'quantized': 0.0,
                'ratio': 0.0,
                'clip_shrink': 1.0,
                'loss': 0.0,
                'mse': 0.0,
                'pde': 0.0,
                'boundary': 0.0,
            })
            continue

        mean_abs = act_means[layer_idx].to(device)
        best_ratio = 0.0
        best_scale = awq_input_scale(mean_abs, 0.0).to(device)
        best_loss = math.inf
        best_comps: Dict[str, float] = {}
        for ratio in scale_grid:
            candidate_scale = awq_input_scale(mean_abs, float(ratio)).to(device)
            layer.set_awq_params(candidate_scale, 1.0)
            loss, comps = _awq_objective(q_model, fp_model, physics, xt_mse, teacher_y, xt_pde, boundary, config)
            if loss < best_loss:
                best_loss = loss
                best_ratio = float(ratio)
                best_scale = candidate_scale.detach().clone()
                best_comps = comps
        layer.set_awq_params(best_scale, 1.0)

        best_clip = 1.0
        for clip in clip_grid:
            layer.set_awq_params(best_scale, float(clip))
            loss, comps = _awq_objective(q_model, fp_model, physics, xt_mse, teacher_y, xt_pde, boundary, config)
            if loss < best_loss:
                best_loss = loss
                best_clip = float(clip)
                best_comps = comps
        layer.set_awq_params(best_scale, best_clip)
        layer_stats.append({
            'layer': float(layer_idx),
            'quantized': 1.0,
            'ratio': float(best_ratio),
            'clip_shrink': float(best_clip),
            'loss': float(best_loss),
            'mse': float(best_comps.get('mse', math.nan)),
            'pde': float(best_comps.get('pde', math.nan)),
            'boundary': float(best_comps.get('boundary', math.nan)),
        })
        print(
            f"[AWQ-PDE] layer={layer_idx} ratio={best_ratio:.3f} "
            f"clip={best_clip:.3f} loss={best_loss:.3e} "
            f"mse={best_comps.get('mse', math.nan):.3e} "
            f"pde={best_comps.get('pde', math.nan):.3e}",
            flush=True,
        )

    quantized = [s for s in layer_stats if s['quantized'] > 0.0]
    stats = {
        'awq_bits': float(config.bits),
        'awq_group_size': float(config.group_size),
        'awq_calib_batches': float(config.calib_batches),
        'awq_calib_batch': float(config.calib_batch),
        'awq_search_grid': float(config.search_grid),
        'awq_clip_grid': float(config.clip_grid),
        'awq_mse_w': float(config.mse_w),
        'awq_pde_w': float(config.pde_w),
        'awq_boundary_w': float(config.boundary_w),
        'awq_mean_search_loss': float(np.mean([s['loss'] for s in quantized])) if quantized else 0.0,
        'awq_mean_mse_loss': float(np.mean([s['mse'] for s in quantized])) if quantized else 0.0,
        'awq_mean_pde_loss': float(np.mean([s['pde'] for s in quantized])) if quantized else 0.0,
        'awq_mean_clip_shrink': float(np.mean([s['clip_shrink'] for s in quantized])) if quantized else 1.0,
        'awq_mean_scale_ratio': float(np.mean([s['ratio'] for s in quantized])) if quantized else 0.0,
    }
    return q_model, stats
