"""Evaluation metrics and inference timing."""

from ._common import *
from .pcjc import PCJCWeights, PDECodebookGenerator
from .physics import ScalarPhysics
from .utils import elapsed_since, sync_time

DEFAULT_FORWARD_CHUNK_1D = 65536
DEFAULT_FORWARD_CHUNK_2D = 16384

@torch.no_grad()
def relative_l2(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return torch.norm(pred - target) / torch.clamp(torch.norm(target), min=1e-12)


def forward_in_chunks(model: nn.Module, xt: torch.Tensor, chunk_size: Optional[int]) -> torch.Tensor:
    """Evaluate a model on a large coordinate tensor without a single huge activation."""
    if chunk_size is None or int(chunk_size) <= 0 or xt.shape[0] <= int(chunk_size):
        return model(xt)

    outs = []
    chunk_size = max(1, int(chunk_size))
    for start in range(0, xt.shape[0], chunk_size):
        out = model(xt[start:start + chunk_size])
        outs.append(out)
        if xt.device.type == 'cuda':
            torch.cuda.empty_cache()
    return torch.cat(outs, dim=0)


def pde_residual_mse_in_chunks(model: nn.Module, physics: ScalarPhysics, xt: torch.Tensor,
                               chunk_size: int) -> float:
    params = list(model.parameters())
    requires_grad = [p.requires_grad for p in params]
    try:
        for p in params:
            p.requires_grad_(False)
        totals = []
        count = 0
        chunk_size = max(1, int(chunk_size))
        for start in range(0, xt.shape[0], chunk_size):
            chunk = xt[start:start + chunk_size].detach().clone()
            resid = physics.pde_residual(model, chunk)
            totals.append(resid.detach().pow(2).sum())
            count += resid.numel()
            del chunk, resid
            if xt.device.type == 'cuda':
                torch.cuda.empty_cache()
        return (torch.stack(totals).sum() / max(1, count)).item()
    finally:
        for p, flag in zip(params, requires_grad):
            p.requires_grad_(flag)


def boundary_error_in_chunks(model: nn.Module, physics: ScalarPhysics, boundary: torch.Tensor,
                             chunk_size: int) -> float:
    params = list(model.parameters())
    requires_grad = [p.requires_grad for p in params]
    try:
        for p in params:
            p.requires_grad_(False)
        totals = []
        count = 0
        chunk_size = max(1, int(chunk_size))
        for start in range(0, boundary.shape[0], chunk_size):
            chunk = boundary[start:start + chunk_size].detach().clone()
            err = physics.periodic_boundary_error(model, chunk)
            totals.append(err.detach() * chunk.shape[0])
            count += chunk.shape[0]
            del chunk, err
            if boundary.device.type == 'cuda':
                torch.cuda.empty_cache()
        return (torch.stack(totals).sum() / max(1, count)).item()
    finally:
        for p, flag in zip(params, requires_grad):
            p.requires_grad_(flag)


def spectral_energy_error_1d(u_pred_grid: torch.Tensor, u_true_grid: torch.Tensor) -> float:
    pred_fft = torch.fft.rfft(u_pred_grid, dim=0)
    true_fft = torch.fft.rfft(u_true_grid, dim=0)
    return (pred_fft.abs().pow(2) - true_fft.abs().pow(2)).abs().mean().item()


def spectral_energy_error(u_pred_grid: torch.Tensor, u_true_grid: torch.Tensor, spatial_dim: int) -> float:
    if int(spatial_dim) == 1:
        return spectral_energy_error_1d(u_pred_grid, u_true_grid)
    pred_fft = torch.fft.rfft2(u_pred_grid, dim=(0, 1))
    true_fft = torch.fft.rfft2(u_true_grid, dim=(0, 1))
    return (pred_fft.abs().pow(2) - true_fft.abs().pow(2)).abs().mean().item()


def spatial_mean_trajectory(u_grid: torch.Tensor, spatial_dim: int, power: int = 1) -> torch.Tensor:
    values = u_grid if int(power) == 1 else u_grid.pow(int(power))
    spatial_dim = max(1, int(spatial_dim))
    if values.dim() <= spatial_dim:
        return values.mean().reshape(1)
    return values.mean(dim=tuple(range(spatial_dim))).reshape(-1)


def trajectory_error_metrics(pred_traj: torch.Tensor, true_traj: torch.Tensor, prefix: str) -> Dict[str, float]:
    diff = pred_traj - true_traj
    pred_drift = pred_traj - pred_traj[0]
    true_drift = true_traj - true_traj[0]
    return {
        f'{prefix}_trajectory_mse': diff.pow(2).mean().item(),
        f'max_{prefix}_error_abs': diff.abs().max().item(),
        f'{prefix}_drift_error_abs': (pred_drift - true_drift).abs().max().item(),
        f'max_{prefix}_drift_abs': pred_drift.abs().max().item(),
        f'max_abs_{prefix}': pred_traj.abs().max().item(),
    }


@torch.enable_grad()
def pcjc_damage(model: nn.Module, generator: PDECodebookGenerator, physics: ScalarPhysics, device: torch.device,
                weights: PCJCWeights) -> Dict[str, float]:
    model.eval()
    xt = physics.sample_interior(generator.cfg.n_points, device)
    info = generator.decompose_residual(model, xt)
    d_A = info['r_A'].pow(2).mean()
    d_B = info['r_B'].pow(2).mean()
    d_P = info['r_perp'].pow(2).mean()
    b = generator.boundary_vector(model, device, generator.cfg.n_boundary)
    d_BC = b.pow(2).mean()
    total = weights.allowed * d_A + weights.forbidden * d_B + weights.perp * d_P + weights.boundary * d_BC

    # Top coefficient magnitudes in generated augmented codebook for diagnostics only.
    beta = info['beta_AC'].detach().cpu()
    names = info['AC_names']
    top_terms = []
    if beta.numel() > 0:
        idx = torch.argsort(beta.abs(), descending=True)[: min(8, beta.numel())].tolist()
        top_terms = [(names[i], float(beta[i].item())) for i in idx]
    return {
        'pcjc_allowed_mse': float(d_A.detach().item()),
        'pcjc_forbidden_mse': float(d_B.detach().item()),
        'pcjc_unstructured_mse': float(d_P.detach().item()),
        'pcjc_boundary_mse': float(d_BC.detach().item()),
        'pcjc_total_damage': float(total.detach().item()),
        'pcjc_allowed_dim': float(info['A'].shape[1]),
        'pcjc_candidate_dim': float(info['C'].shape[1]),
        'pcjc_top_terms_json': json.dumps(top_terms),
    }


def evaluate_model(model: nn.Module, physics: ScalarPhysics, device: torch.device,
                   generator: Optional[PDECodebookGenerator] = None,
                   pcjc_weights: Optional[PCJCWeights] = None,
                   forward_chunk_size: Optional[int] = None) -> Dict[str, float]:
    model.eval()
    xt, grid_shape = physics.evaluation_points(device)
    if forward_chunk_size is None:
        forward_chunk_size = DEFAULT_FORWARD_CHUNK_2D if physics.spatial_dim > 1 else DEFAULT_FORWARD_CHUNK_1D
    with torch.no_grad():
        u_pred = forward_in_chunks(model, xt, forward_chunk_size)
        u_true = physics.exact_solution(xt)
        mse = F.mse_loss(u_pred, u_true).item()
        rel = relative_l2(u_pred, u_true).item()
        u_pred_grid = u_pred.view(*grid_shape)
        u_true_grid = u_true.view(*grid_shape)
        spec = spectral_energy_error(u_pred_grid, u_true_grid, physics.spatial_dim)
        mass_metrics = trajectory_error_metrics(
            spatial_mean_trajectory(u_pred_grid, physics.spatial_dim, power=1),
            spatial_mean_trajectory(u_true_grid, physics.spatial_dim, power=1),
            'mass',
        )
        energy_metrics = trajectory_error_metrics(
            spatial_mean_trajectory(u_pred_grid, physics.spatial_dim, power=2),
            spatial_mean_trajectory(u_true_grid, physics.spatial_dim, power=2),
            'energy',
        )
    xt_eval = physics.sample_interior(4096, device)
    pde_chunk = 512 if physics.spatial_dim > 1 else 4096
    pde_mse = pde_residual_mse_in_chunks(model, physics, xt_eval, pde_chunk)
    boundary = physics.sample_boundary_times(512, device)
    bc_chunk = 128 if physics.spatial_dim > 1 else 512
    bc_err = boundary_error_in_chunks(model, physics, boundary, bc_chunk)
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    tv = torch.linspace(0.0, physics.cfg.t_max, int(physics.cfg.n_grid_t), device=device)
    mass = physics.mass_on_grid(model, tv, n_x=int(physics.cfg.n_grid_x)).detach()
    out: Dict[str, float] = {
        'mse_to_exact': mse,
        'rel_l2_to_exact': rel,
        'pde_residual_mse': pde_mse,
        'periodic_boundary_error': bc_err,
        'max_mass_drift_abs': (mass - mass[0]).abs().max().item(),
        'max_abs_mass': mass.abs().max().item(),
        'spectral_energy_error': spec,
    }
    out.update({
        'mass_trajectory_mse': mass_metrics['mass_trajectory_mse'],
        'max_mass_error_abs': mass_metrics['max_mass_error_abs'],
        'mass_drift_error_abs': mass_metrics['mass_drift_error_abs'],
        'energy_trajectory_mse': energy_metrics['energy_trajectory_mse'],
        'max_energy_error_abs': energy_metrics['max_energy_error_abs'],
        'energy_drift_error_abs': energy_metrics['energy_drift_error_abs'],
        'max_energy_drift_abs': energy_metrics['max_energy_drift_abs'],
        'max_abs_energy': energy_metrics['max_abs_energy'],
    })
    if generator is not None and pcjc_weights is not None:
        out.update(pcjc_damage(model, generator, physics, device, pcjc_weights))
    return out


@torch.no_grad()
def benchmark_forward_time(model: nn.Module, physics: ScalarPhysics, device: torch.device,
                           batch: int = 4096, warmup: int = 20, repeats: int = 100) -> Dict[str, float]:
    """Measure pure forward latency/throughput, separate from expensive physics evaluation.

    This is the deploy-time inference metric. It does not include PDE residual,
    boundary, mass, spectral, or PCJC diagnostic evaluation.
    """
    model.eval()
    xt = physics.sample_interior(int(batch), device)
    for _ in range(max(0, int(warmup))):
        _ = model(xt)
    start = sync_time(device)
    for _ in range(max(1, int(repeats))):
        _ = model(xt)
    elapsed = elapsed_since(start, device)
    repeats = max(1, int(repeats))
    batch = max(1, int(batch))
    return {
        'inference_total_time_sec': elapsed,
        'inference_ms_per_batch': 1000.0 * elapsed / repeats,
        'inference_us_per_sample': 1.0e6 * elapsed / (repeats * batch),
        'inference_samples_per_sec': float(repeats * batch) / max(elapsed, 1e-12),
    }


def print_metrics_table(metrics: Dict[str, Dict[str, float]]) -> None:
    names = list(metrics.keys())
    # Use the union of numeric keys so method-specific timing fields are visible.
    keys: List[str] = []
    seen = set()
    for vals in metrics.values():
        for k, v in vals.items():
            if isinstance(v, (int, float)) and k not in seen:
                keys.append(k)
                seen.add(k)
    print('\n=== Metrics ===')
    print('metric'.ljust(34) + ''.join([n.rjust(28) for n in names]))
    for k in keys:
        row = k.ljust(34)
        for n in names:
            v = metrics[n].get(k, float('nan'))
            row += f'{float(v):28.6e}'
        print(row)
