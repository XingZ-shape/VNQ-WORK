"""OutputCalib and PSC loss-calibration routines."""

from ._common import *
from .models import MLP
from .physics import ScalarPhysics
from .quantization import ChannelQuantMLP
from .utils import freeze_module

@dataclass
class CalibrationWeights:
    distill: float = 1.0
    pde_abs: float = 0.0
    pde_match: float = 0.0
    derivative: float = 0.0
    boundary: float = 0.0
    mass: float = 0.0
    spectrum: float = 0.0
    pcjc: float = 0.0
    clip_reg: float = 1e-5
    normalize: bool = True


def output_distill_losses(fp_model: MLP, q_model: ChannelQuantMLP, physics: ScalarPhysics, xt: torch.Tensor) -> Dict[str, torch.Tensor]:
    with torch.no_grad():
        u_fp = fp_model(xt)
    return {'distill': F.mse_loss(q_model(xt), u_fp), 'clip': q_model.alpha_regularization()}


def psc_loss_baseline_losses(fp_model: MLP, q_model: ChannelQuantMLP, physics: ScalarPhysics,
                             xt: torch.Tensor, t_bc: torch.Tensor, device: torch.device) -> Dict[str, torch.Tensor]:
    with torch.no_grad():
        u_fp = fp_model(xt)
    u_q = q_model(xt)
    loss_distill = F.mse_loss(u_q, u_fp)
    r_q = physics.pde_residual(q_model, xt)
    r_fp = physics.pde_residual(fp_model, xt).detach()
    loss_pde_abs = r_q.pow(2).mean()
    loss_pde_match = F.mse_loss(r_q, r_fp)
    d_fp = physics.derivative_components_for_structure(fp_model, xt)
    d_q = physics.derivative_components_for_structure(q_model, xt)
    loss_der = torch.stack([F.mse_loss(q, p.detach()) for q, p in zip(d_q, d_fp)]).sum()
    bc_q = physics.boundary_components(q_model, t_bc)
    bc_fp = physics.boundary_components(fp_model, t_bc)
    loss_bc = (bc_q['value_gap'].pow(2).mean() + bc_q['derivative_gap'].pow(2).mean()
               + F.mse_loss(bc_q['value_gap'], bc_fp['value_gap'].detach())
               + F.mse_loss(bc_q['derivative_gap'], bc_fp['derivative_gap'].detach()))
    tv = torch.linspace(0.0, physics.cfg.t_max, 8, device=device)
    mass_q = physics.mass_on_grid(q_model, tv, n_x=96)
    with torch.no_grad():
        mass_fp = physics.mass_on_grid(fp_model, tv, n_x=96)
    loss_mass = F.mse_loss(mass_q, mass_fp)
    spec_q = physics.spectral_log_energy(q_model, n_x=96, n_t=4, device=device)
    with torch.no_grad():
        spec_fp = physics.spectral_log_energy(fp_model, n_x=96, n_t=4, device=device)
    loss_spec = F.mse_loss(spec_q, spec_fp)
    return {'distill': loss_distill, 'pde_abs': loss_pde_abs, 'pde_match': loss_pde_match,
            'derivative': loss_der, 'boundary': loss_bc, 'mass': loss_mass, 'spectrum': loss_spec,
            'clip': q_model.alpha_regularization()}


def pcjc_structure_calib_losses(fp_model: MLP, q_model: ChannelQuantMLP, physics: ScalarPhysics,
                                xt: torch.Tensor, device: torch.device, generator: object,
                                pcjc_weights: object, weights: CalibrationWeights,
                                t_bc: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
    """Calibration losses for PCJC models that also penalize PDE/PCJC drift."""
    with torch.no_grad():
        u_fp = fp_model(xt)
    u_q = q_model(xt)
    loss_distill = F.mse_loss(u_q, u_fp)
    r_q = physics.pde_residual(q_model, xt)
    loss_pde_abs = r_q.pow(2).mean()
    if float(weights.pde_match) != 0.0:
        r_fp = physics.pde_residual(fp_model, xt).detach()
        loss_pde_match = F.mse_loss(r_q, r_fp)
    else:
        loss_pde_match = torch.zeros((), device=device)

    loss_boundary = torch.zeros((), device=device)
    if t_bc is not None and float(weights.boundary) != 0.0:
        loss_boundary = physics.periodic_boundary_error(q_model, t_bc)

    loss_pcjc = torch.zeros((), device=device)
    if generator is not None and pcjc_weights is not None and float(weights.pcjc) != 0.0:
        sig = generator.signature_vector(q_model, device, pcjc_weights)
        loss_pcjc = sig.pow(2).mean()

    return {
        'distill': loss_distill,
        'pde_abs': loss_pde_abs,
        'pde_match': loss_pde_match,
        'derivative': torch.zeros((), device=device),
        'boundary': loss_boundary,
        'mass': torch.zeros((), device=device),
        'spectrum': torch.zeros((), device=device),
        'pcjc': loss_pcjc,
        'clip': q_model.alpha_regularization(),
    }


def normalize_calib_losses(losses: Dict[str, torch.Tensor], scales: Optional[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    if scales is None:
        return losses
    return {k: (v if k == 'clip' or k not in scales else v / scales[k].clamp_min(1e-8)) for k, v in losses.items()}


def weighted_structure_calib_objective(losses: Dict[str, torch.Tensor], w: CalibrationWeights) -> torch.Tensor:
    return (w.distill * losses['distill'] + w.pde_abs * losses['pde_abs'] + w.pde_match * losses['pde_match']
            + w.derivative * losses['derivative'] + w.boundary * losses['boundary'] + w.mass * losses['mass']
            + w.spectrum * losses['spectrum'] + w.pcjc * losses.get('pcjc', torch.zeros_like(losses['clip']))
            + w.clip_reg * losses['clip'])


def calibrate_quant_ranges(mode: str, fp_model: MLP, q_model: ChannelQuantMLP, physics: ScalarPhysics,
                           device: torch.device, steps: int, batch: int, lr: float, weights: CalibrationWeights,
                           generator: object = None, pcjc_weights: object = None) -> None:
    fp_model.eval()
    freeze_module(fp_model)
    q_model.train()
    q_model.set_quant_trainable(True)
    opt = torch.optim.Adam(q_model.quant_params(), lr=lr)
    loss_scales: Optional[Dict[str, torch.Tensor]] = None
    for step in range(1, steps + 1):
        xt = physics.sample_interior(batch, device)
        t_bc = physics.sample_boundary_times(max(8, batch // 4), device)
        if mode == 'output':
            raw = output_distill_losses(fp_model, q_model, physics, xt)
            loss = weights.distill * raw['distill'] + weights.clip_reg * raw['clip']
        elif mode == 'structure':
            raw = pcjc_structure_calib_losses(
                fp_model, q_model, physics, xt, device,
                generator=generator, pcjc_weights=pcjc_weights, weights=weights, t_bc=t_bc,
            )
            if step == 1 and weights.normalize:
                keys = ['distill', 'pde_abs', 'pde_match', 'boundary', 'pcjc']
                loss_scales = {k: raw[k].detach().abs().clamp_min(1e-8) for k in keys}
            losses = normalize_calib_losses(raw, loss_scales)
            loss = weighted_structure_calib_objective(losses, weights)
        elif mode == 'psc':
            raw = psc_loss_baseline_losses(fp_model, q_model, physics, xt, t_bc, device)
            if step == 1 and weights.normalize:
                keys = ['distill', 'pde_abs', 'pde_match', 'derivative', 'boundary', 'mass', 'spectrum']
                loss_scales = {k: raw[k].detach().abs().clamp_min(1e-8) for k in keys}
            losses = normalize_calib_losses(raw, loss_scales)
            loss = weighted_structure_calib_objective(losses, weights)
        else:
            raise ValueError(mode)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % max(1, steps // 5) == 0:
            if mode == 'output':
                print(f'[Output calib] {step:05d} loss={loss.item():.3e}')
            elif mode == 'structure':
                print(f'[PCJC structure calib] {step:05d} loss={loss.item():.3e} dist={raw["distill"].item():.3e} pde={raw["pde_abs"].item():.3e} pcjc={raw["pcjc"].item():.3e}')
            else:
                print(f'[PSC loss calib] {step:05d} loss={loss.item():.3e} dist={raw["distill"].item():.3e} pde={raw["pde_abs"].item():.3e} bc={raw["boundary"].item():.3e}')
    q_model.eval()
    q_model.set_quant_trainable(False)
