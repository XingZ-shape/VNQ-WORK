"""WOQQ: weak-observable-guided post-training quantization baseline."""

from ._common import *
from .bit_allocation import (
    channel_noise_table,
    channelwise_physics_bit_allocation,
    select_channel_alphas_by_grid,
)
from .physics import ScalarPhysics
from .quantization import ChannelQuantMLP
from .sensitivity import estimate_channel_sensitivity_and_directions
from .utils import elapsed_since, freeze_module, sync_time


@dataclass(frozen=True)
class WOQQConfig:
    """Configuration for PDE-conditioned weak-observable PTQ.

    The algorithm follows `wogq_math_spec.tex`: build a PDE-conditioned weak
    observable vector, estimate channel sensitivities from that vector, allocate
    channel-wise weight bits, initialize clipping ranges by grid search, then
    calibrate only the clipping parameters with output and weak-physics losses.
    """

    bit_choices: Sequence[int] = (2, 3, 4, 6, 8)
    target_avg_bits: float = 4.0
    alpha_grid: Sequence[float] = (0.50, 0.60, 0.70, 0.80, 0.90, 1.00, 1.10, 1.20)
    hutchinson_samples: int = 8
    lowrank_rank: int = 4
    n_points: int = 192
    n_boundary: int = 96
    fourier_modes: int = 4
    temporal_modes: int = 2
    local_probes: int = 16
    local_sigma_x: float = 0.04
    local_sigma_t: float = 0.10
    sensitivity_lambda: float = 0.5
    direction_lambda: float = 1.0
    lambda_out: float = 1.0
    lambda_weak: float = 0.1
    lambda_clip: float = 1e-5
    calib_steps: int = 500
    calib_lr: float = 5e-3
    calib_batch: int = 1024
    normalize_observables: bool = True
    normalize_calibration_losses: bool = True
    include_global: bool = True
    include_lowfreq: bool = True
    include_local: bool = True
    include_boundary: bool = True
    quantize_first: bool = True
    quantize_last: bool = True


def _time_index(physics: ScalarPhysics) -> Optional[int]:
    name = getattr(physics, "time_coord_name", None)
    if name is None:
        return None
    return tuple(getattr(physics, "coord_names", ())).index(name)


def _spatial_indices(physics: ScalarPhysics) -> List[int]:
    coords = tuple(getattr(physics, "coord_names", ()))
    return [coords.index(name) for name in getattr(physics, "spatial_coord_names", ())]


def _temporal_basis(xt: torch.Tensor, physics: ScalarPhysics, modes: int) -> torch.Tensor:
    modes = max(1, int(modes))
    device = xt.device
    dtype = xt.dtype
    basis = [torch.ones(xt.shape[0], 1, device=device, dtype=dtype)]
    t_idx = _time_index(physics)
    if t_idx is None:
        return torch.cat(basis, dim=1)
    t_max = max(float(getattr(physics.cfg, "t_max", 1.0)), 1e-8)
    tau = (xt[:, t_idx:t_idx + 1] / t_max).clamp(0.0, 1.0)
    for j in range(1, modes):
        basis.append(torch.cos(float(j) * math.pi * tau))
    return torch.cat(basis, dim=1)


def _probe_project(values: torch.Tensor, probes: torch.Tensor, normalize: bool) -> torch.Tensor:
    weighted = values.reshape(values.shape[0], -1).mean(dim=1, keepdim=True) * probes
    obs = weighted.mean(dim=0)
    if normalize:
        denom = probes.pow(2).mean(dim=0).sqrt().clamp_min(1e-8)
        obs = obs / denom
    return obs.reshape(-1)


def _global_observables(residual: torch.Tensor, xt: torch.Tensor, physics: ScalarPhysics, config: WOQQConfig) -> torch.Tensor:
    probes = _temporal_basis(xt, physics, config.temporal_modes)
    return _probe_project(residual, probes, config.normalize_observables)


def _lowfreq_observables(residual: torch.Tensor, xt: torch.Tensor, physics: ScalarPhysics, config: WOQQConfig) -> torch.Tensor:
    probes: List[torch.Tensor] = []
    temporal = _temporal_basis(xt, physics, config.temporal_modes)
    for axis in _spatial_indices(physics):
        coord = xt[:, axis:axis + 1]
        for k in range(1, max(0, int(config.fourier_modes)) + 1):
            angle = 2.0 * math.pi * float(k) * coord
            probes.append(torch.sin(angle) * temporal)
            probes.append(torch.cos(angle) * temporal)
    if not probes:
        return residual.new_zeros(0)
    return _probe_project(residual, torch.cat(probes, dim=1), config.normalize_observables)


def _local_centers(physics: ScalarPhysics, count: int, device: torch.device) -> torch.Tensor:
    count = max(1, int(count))
    sampler = getattr(physics, "_deterministic_unit_points", None)
    if sampler is not None:
        return sampler(count, device).detach()
    return physics.sample_interior(count, device).detach()


def _local_observables(residual: torch.Tensor, xt: torch.Tensor, physics: ScalarPhysics, config: WOQQConfig) -> torch.Tensor:
    if int(config.local_probes) <= 0:
        return residual.new_zeros(0)
    centers = _local_centers(physics, int(config.local_probes), xt.device).to(dtype=xt.dtype)
    scales = torch.full((xt.shape[1],), float(config.local_sigma_x), device=xt.device, dtype=xt.dtype)
    t_idx = _time_index(physics)
    if t_idx is not None:
        t_scale = max(float(config.local_sigma_t) * float(getattr(physics.cfg, "t_max", 1.0)), 1e-6)
        scales[t_idx] = t_scale
    scales = scales.clamp_min(1e-6)
    delta = (xt[:, None, :] - centers[None, :, :]) / scales.view(1, 1, -1)
    probes = torch.exp(-0.5 * delta.pow(2).sum(dim=2))
    return _probe_project(residual, probes, config.normalize_observables)


def _boundary_observables(model: nn.Module, physics: ScalarPhysics, device: torch.device,
                          config: WOQQConfig, boundary: Optional[torch.Tensor] = None) -> torch.Tensor:
    if not bool(config.include_boundary) or int(config.n_boundary) <= 0:
        return next(model.parameters(), torch.empty((), device=device)).new_zeros(0)
    boundary = physics.pcjc_sample_boundary(int(config.n_boundary), device) if boundary is None else boundary
    components = physics.boundary_components(model, boundary)
    obs: List[torch.Tensor] = []
    for key in ("value_gap", "derivative_gap"):
        value = components.get(key)
        if value is None:
            continue
        flat = value.reshape(-1)
        if flat.numel() == 0:
            continue
        obs.append(flat.mean().reshape(1))
    if not obs:
        sample = boundary.new_zeros(0)
        return sample
    return torch.cat(obs, dim=0)


@torch.enable_grad()
def weak_observable_components(model: nn.Module, physics: ScalarPhysics, device: torch.device,
                               config: WOQQConfig, xt: Optional[torch.Tensor] = None,
                               boundary: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
    """Return normalized weak residual observables grouped by probe category."""

    model.eval()
    xt = physics.pcjc_sample_interior(int(config.n_points), device) if xt is None else xt
    residual = physics.pde_residual(model, xt)
    components: Dict[str, torch.Tensor] = {}
    if bool(config.include_global):
        components["global"] = _global_observables(residual, xt, physics, config)
    if bool(config.include_lowfreq):
        components["lowfreq"] = _lowfreq_observables(residual, xt, physics, config)
    if bool(config.include_local):
        components["local"] = _local_observables(residual, xt, physics, config)
    if bool(config.include_boundary):
        components["boundary"] = _boundary_observables(model, physics, device, config, boundary)
    return components


def weak_observable_vector(model: nn.Module, physics: ScalarPhysics, device: torch.device,
                           config: WOQQConfig, xt: Optional[torch.Tensor] = None,
                           boundary: Optional[torch.Tensor] = None) -> torch.Tensor:
    components = weak_observable_components(model, physics, device, config, xt=xt, boundary=boundary)
    values = [value.reshape(-1) for value in components.values() if value.numel() > 0]
    if not values:
        raise ValueError("WOQQ weak observable vector is empty")
    return torch.cat(values, dim=0)


@torch.enable_grad()
def woqq_weak_metrics(model: nn.Module, physics: ScalarPhysics, device: torch.device,
                      config: WOQQConfig) -> Dict[str, float]:
    components = weak_observable_components(model, physics, device, config)
    out: Dict[str, float] = {}
    total = 0.0
    total_dim = 0
    for name, value in components.items():
        flat = value.reshape(-1)
        defect = float(flat.pow(2).sum().detach().item()) if flat.numel() else 0.0
        out[f"woqq_{name}_defect"] = defect
        out[f"woqq_{name}_dim"] = float(flat.numel())
        total += defect
        total_dim += int(flat.numel())
    out["woqq_weak_defect"] = float(total)
    out["woqq_observable_dim"] = float(total_dim)
    return out


def _weighted_weakcalib_loss(raw: Dict[str, torch.Tensor], scales: Optional[Dict[str, torch.Tensor]],
                             config: WOQQConfig) -> torch.Tensor:
    output = raw["output"]
    weak = raw["weak"]
    if scales is not None:
        output = output / scales["output"].clamp_min(1e-8)
        weak = weak / scales["weak"].clamp_min(1e-8)
    return (
        float(config.lambda_out) * output
        + float(config.lambda_weak) * weak
        + float(config.lambda_clip) * raw["clip"]
    )


def calibrate_woqq_ranges(fp_model: nn.Module, q_model: ChannelQuantMLP, physics: ScalarPhysics,
                          device: torch.device, config: WOQQConfig) -> Dict[str, float]:
    fp_model.eval()
    freeze_module(fp_model)
    q_model.train()
    q_model.set_quant_trainable(True)
    opt = torch.optim.Adam(q_model.quant_params(), lr=float(config.calib_lr))
    scales: Optional[Dict[str, torch.Tensor]] = None
    last_raw: Dict[str, torch.Tensor] = {}

    for step in range(1, int(config.calib_steps) + 1):
        xt_out = physics.sample_interior(int(config.calib_batch), device)
        with torch.no_grad():
            teacher = fp_model(xt_out).detach()
        output_loss = F.mse_loss(q_model(xt_out), teacher)
        weak_vec = weak_observable_vector(q_model, physics, device, config)
        weak_loss = weak_vec.pow(2).sum()
        raw = {
            "output": output_loss,
            "weak": weak_loss,
            "clip": q_model.alpha_regularization(),
        }
        if step == 1 and bool(config.normalize_calibration_losses):
            scales = {
                "output": output_loss.detach().abs().clamp_min(1e-8),
                "weak": weak_loss.detach().abs().clamp_min(1e-8),
            }
        loss = _weighted_weakcalib_loss(raw, scales, config)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        last_raw = raw
        if step % max(1, int(config.calib_steps) // 5) == 0:
            print(
                f"[WOQQ WeakCalib] {step:05d} loss={loss.item():.3e} "
                f"output={output_loss.item():.3e} weak={weak_loss.item():.3e}",
                flush=True,
            )

    q_model.eval()
    q_model.set_quant_trainable(False)
    return {
        "woqq_final_output_calib_loss": float(last_raw.get("output", torch.tensor(0.0)).detach().item()),
        "woqq_final_weak_calib_loss": float(last_raw.get("weak", torch.tensor(0.0)).detach().item()),
    }


def build_woqq_model(fp_model: nn.Module, physics: ScalarPhysics, device: torch.device,
                     config: WOQQConfig) -> Tuple[ChannelQuantMLP, Dict[str, float]]:
    """Build a WOQQ PTQ model from a frozen FP32 teacher."""

    fp_model.eval()
    freeze_module(fp_model)
    bit_choices = [int(b) for b in config.bit_choices]
    alpha_grid = [float(a) for a in config.alpha_grid]

    fixed_xt = physics.pcjc_sample_interior(int(config.n_points), device).detach()
    fixed_boundary = physics.pcjc_sample_boundary(int(config.n_boundary), device).detach()

    setup_start = sync_time(device)
    sensitivity = estimate_channel_sensitivity_and_directions(
        fp_model,
        signal_fn=lambda: weak_observable_vector(fp_model, physics, device, config, xt=fixed_xt, boundary=fixed_boundary),
        hutchinson_samples=int(config.hutchinson_samples),
        lowrank_rank=int(config.lowrank_rank),
        normalize_channel_sens=True,
        reuse_signal_graph=True,
    )
    noise_tables = channel_noise_table(fp_model, bit_choices)
    allocation = channelwise_physics_bit_allocation(
        fp_model,
        sensitivity["channel_sensitivity"],
        noise_tables,
        bit_choices,
        float(config.target_avg_bits),
    )
    alpha_by_layer = select_channel_alphas_by_grid(
        fp_model,
        allocation["bits_by_layer"],
        sensitivity["channel_sensitivity"],
        sensitivity["direction_infos"],
        alpha_grid,
        float(config.sensitivity_lambda),
        float(config.direction_lambda),
        device,
    )
    setup_time = elapsed_since(setup_start, device)

    q_model = ChannelQuantMLP(
        fp_model,
        allocation["bits_by_layer"],
        alpha_by_layer,
        quantize_first=bool(config.quantize_first),
        quantize_last=bool(config.quantize_last),
    ).to(device)

    calib_start = sync_time(device)
    calib_stats = calibrate_woqq_ranges(fp_model, q_model, physics, device, config)
    calib_time = elapsed_since(calib_start, device)

    metrics = woqq_weak_metrics(q_model, physics, device, config)
    metrics.update(calib_stats)
    metrics.update({
        "woqq_ptq_only": 1.0,
        "woqq_target_avg_bits": float(config.target_avg_bits),
        "woqq_effective_avg_weight_bits": float(q_model.avg_bits()),
        "woqq_hutchinson_samples": float(config.hutchinson_samples),
        "woqq_lowrank_rank": float(config.lowrank_rank),
        "woqq_lambda_out": float(config.lambda_out),
        "woqq_lambda_weak": float(config.lambda_weak),
        "woqq_lambda_clip": float(config.lambda_clip),
        "woqq_setup_time_sec": float(setup_time),
        "woqq_calibration_time_sec": float(calib_time),
        "woqq_weighted_distortion": float(allocation["weighted_distortion"]),
        "woqq_first_layer_quantized": float(config.quantize_first),
        "woqq_last_layer_quantized": float(config.quantize_last),
    })
    return q_model, metrics
