"""Generic CPN physics-structure baseline."""

from ._common import *
from .physics import ScalarPhysics

@dataclass
class StructureConfig:
    n_pde: int = 192
    n_bc: int = 96
    n_mass_t: int = 8
    n_mass_x: int = 96
    n_spec_x: int = 96
    n_spec_t: int = 4
    include_output: bool = True
    include_pde: bool = True
    include_derivative: bool = True
    include_boundary: bool = True
    include_mass: bool = True
    include_spectrum: bool = True


def physics_structure_vector(model: nn.Module, physics: ScalarPhysics, device: torch.device, cfg: StructureConfig) -> torch.Tensor:
    chunks: List[torch.Tensor] = []
    if cfg.include_output:
        xt = physics.sample_interior(cfg.n_pde, device)
        chunks.append(model(xt).reshape(-1))
    if cfg.include_pde:
        xt = physics.sample_interior(cfg.n_pde, device)
        chunks.append(physics.pde_residual(model, xt).reshape(-1))
    if cfg.include_derivative:
        xt = physics.sample_interior(cfg.n_pde, device)
        chunks += [d.reshape(-1) for d in physics.derivative_components_for_structure(model, xt)]
    if cfg.include_boundary:
        bc = physics.boundary_components(model, physics.sample_boundary_times(cfg.n_bc, device))
        chunks += [bc['value_gap'].reshape(-1), bc['derivative_gap'].reshape(-1)]
    if cfg.include_mass:
        tv = torch.linspace(0.0, physics.cfg.t_max, cfg.n_mass_t, device=device)
        chunks.append(physics.mass_on_grid(model, tv, n_x=cfg.n_mass_x).reshape(-1))
    if cfg.include_spectrum:
        chunks.append(physics.spectral_log_energy(model, cfg.n_spec_x, cfg.n_spec_t, device).reshape(-1))
    return torch.cat([c / math.sqrt(max(1, c.numel())) for c in chunks], dim=0)
