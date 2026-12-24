"""Physics definitions and synthetic equation data for PCJC experiments."""

from ._common import *


@dataclass
class EquationConfig:
    t_max: float = 1.0
    n_grid_x: int = 256
    n_grid_y: int = 128
    n_grid_t: int = 80


@dataclass
class Burgers1DConfig(EquationConfig):
    a: float = 1.0
    nu: float = 0.02


@dataclass
class Poisson2DConfig(EquationConfig):
    kappa: float = 1.0


@dataclass
class Heat1DConfig(EquationConfig):
    kappa: float = 0.1


@dataclass
class HJB1DConfig(EquationConfig):
    nu: float = 0.05
    gamma: float = 0.5


@dataclass
class Darcy2DConfig(EquationConfig):
    permeability_scale: float = 0.5


@dataclass
class NavierStokes2DConfig(EquationConfig):
    nu: float = 0.01
    velocity_scale: float = 1.0


class ScalarPhysics:
    """Shared scalar-PINN interface used by training, evaluation, and PCJC."""

    name = 'base'
    aliases: Tuple[str, ...] = ()
    input_dim = 2
    output_dim = 1
    spatial_dim = 1
    coord_names: Tuple[str, ...] = ('x', 't')
    spatial_coord_names: Tuple[str, ...] = ('x',)
    time_coord_name: Optional[str] = 't'
    boundary_type = 'dirichlet'
    field_name = 'u'
    residual_dimension: Tuple[int, int, int] = (1, 0, -1)
    base_spatial_order = 2
    pcjc_base_spatial_order: Optional[int] = None
    pcjc_candidate_profile = 'generic'
    pcjc_sampling_profile = 'random'
    default_pcjc_weight_profile = 'fixed_coefficients'
    default_pcjc_symmetry_profile = 'local_translation'
    default_pcjc_conservation_profile = 'none'

    def __init__(self, cfg: EquationConfig):
        self.cfg = cfg

    @property
    def has_time(self) -> bool:
        return self.time_coord_name is not None

    def sample_interior(self, n: int, device: torch.device) -> torch.Tensor:
        return torch.rand(int(n), self.input_dim, device=device)

    def sample_boundary_times(self, n: int, device: torch.device) -> torch.Tensor:
        return self.sample_boundary(int(n), device)

    def sample_boundary(self, n: int, device: torch.device) -> torch.Tensor:
        pts = self.sample_interior(n, device)
        if self.spatial_dim == 1:
            side = torch.randint(0, 2, (int(n), 1), device=device).to(dtype=pts.dtype)
            pts[:, 0:1] = side
            return pts

        side = torch.randint(0, 2 * self.spatial_dim, (int(n),), device=device)
        for axis in range(self.spatial_dim):
            lo = side == 2 * axis
            hi = side == 2 * axis + 1
            pts[lo, axis] = 0.0
            pts[hi, axis] = 1.0
        return pts

    def pcjc_sample_interior(self, n: int, device: torch.device) -> torch.Tensor:
        if self.pcjc_sampling_profile == 'deterministic':
            return self._deterministic_unit_points(int(n), device)
        return self.sample_interior(int(n), device)

    def pcjc_sample_boundary(self, n: int, device: torch.device) -> torch.Tensor:
        if self.pcjc_sampling_profile != 'deterministic':
            return self.sample_boundary_times(int(n), device)

        pts = self._deterministic_unit_points(int(n), device)
        side = torch.arange(int(n), device=device) % (2 * self.spatial_dim)
        for axis in range(self.spatial_dim):
            lo = side == 2 * axis
            hi = side == 2 * axis + 1
            pts[lo, axis] = 0.0
            pts[hi, axis] = 1.0
        return pts

    def _deterministic_unit_points(self, n: int, device: torch.device) -> torch.Tensor:
        dtype = torch.get_default_dtype()
        i = torch.arange(int(n), device=device, dtype=dtype).view(-1, 1) + 0.5
        constants = torch.tensor(
            [0.61803398875, 0.41421356237, 0.73205080757, 0.2360679775],
            device=device,
            dtype=dtype,
        ).view(1, -1)
        pts = torch.frac(i * constants[:, :self.input_dim]).clamp(1e-6, 1.0 - 1e-6)
        if self.time_coord_name is not None:
            t_idx = self.coord_names.index(self.time_coord_name)
            pts[:, t_idx:t_idx + 1] = pts[:, t_idx:t_idx + 1] * float(self.cfg.t_max)
        return pts

    def exact_solution(self, xt: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def exact_u(self, *coords: torch.Tensor) -> torch.Tensor:
        return self.exact_solution(torch.cat(list(coords), dim=1))

    def forcing_from_terms(self, terms: Dict[str, torch.Tensor], **params: float) -> torch.Tensor:
        raise NotImplementedError

    def forcing(self, xt: torch.Tensor, **params: float) -> torch.Tensor:
        return self.forcing_from_terms(self.exact_terms(xt), **params)

    def exact_terms(self, xt: torch.Tensor) -> Dict[str, torch.Tensor]:
        xt_req = xt.detach().clone().requires_grad_(True)
        u = self.exact_solution(xt_req)
        return self._derivatives_from_output(xt_req, u, max_x_order=max(2, self.base_spatial_order))

    def derivatives(self, model: nn.Module, xt: torch.Tensor, max_x_order: int = 4) -> Dict[str, torch.Tensor]:
        xt_req = xt.detach().clone().requires_grad_(True)
        u = model(xt_req)
        return self._derivatives_from_output(xt_req, u, max_x_order=max_x_order)

    def _derivatives_from_output(self, xt_req: torch.Tensor, u: torch.Tensor, max_x_order: int) -> Dict[str, torch.Tensor]:
        out: Dict[str, torch.Tensor] = {self.field_name: u, 'u': u}
        grad_u = torch.autograd.grad(
            u, xt_req, grad_outputs=torch.ones_like(u), create_graph=True, retain_graph=True
        )[0]
        for idx, coord in enumerate(self.coord_names):
            out[f'u_{coord}'] = grad_u[:, idx:idx + 1]

        for axis, coord in enumerate(self.spatial_coord_names):
            cur = grad_u[:, axis:axis + 1]
            for order in range(2, int(max_x_order) + 1):
                g = torch.autograd.grad(
                    cur, xt_req, grad_outputs=torch.ones_like(cur), create_graph=True, retain_graph=True
                )[0]
                cur = g[:, axis:axis + 1]
                out[f'u_{coord}{order}'] = cur
                if order == 2:
                    out[f'u_{coord}{coord}'] = cur
        if 'u_x2' in out:
            out['u_xx'] = out['u_x2']
        if 'u_x3' in out:
            out['u_xxx'] = out['u_x3']
        if 'u_x4' in out:
            out['u_xxxx'] = out['u_x4']
        if 'u_y2' in out:
            out['u_yy'] = out['u_y2']
        return out

    def pde_residual(self, model: nn.Module, xt: torch.Tensor, **params: float) -> torch.Tensor:
        d = self.derivatives(model, xt, max_x_order=max(2, self.base_spatial_order))
        return self.residual_from_derivatives(d, xt, **params)

    def residual_from_derivatives(self, d: Dict[str, torch.Tensor], xt: torch.Tensor, **params: float) -> torch.Tensor:
        raise NotImplementedError

    def boundary_components(self, model: nn.Module, boundary: torch.Tensor) -> Dict[str, torch.Tensor]:
        if self.boundary_type == 'periodic':
            return self._periodic_boundary_components(model, boundary)
        pred = model(boundary)
        target = self.exact_solution(boundary)
        return {'value_gap': pred - target, 'derivative_gap': torch.zeros_like(pred)}

    def _periodic_boundary_components(self, model: nn.Module, boundary: torch.Tensor) -> Dict[str, torch.Tensor]:
        value_gaps = []
        derivative_gaps = []
        for axis in range(self.spatial_dim):
            lo = boundary.detach().clone()
            hi = boundary.detach().clone()
            lo[:, axis] = 0.0
            hi[:, axis] = 1.0
            lo.requires_grad_(True)
            hi.requires_grad_(True)
            u_lo = model(lo)
            u_hi = model(hi)
            g_lo = torch.autograd.grad(u_lo, lo, torch.ones_like(u_lo), create_graph=True, retain_graph=True)[0]
            g_hi = torch.autograd.grad(u_hi, hi, torch.ones_like(u_hi), create_graph=True, retain_graph=True)[0]
            value_gaps.append(u_lo - u_hi)
            derivative_gaps.append(g_lo[:, axis:axis + 1] - g_hi[:, axis:axis + 1])
        return {'value_gap': torch.cat(value_gaps, dim=0), 'derivative_gap': torch.cat(derivative_gaps, dim=0)}

    def periodic_boundary_error(self, model: nn.Module, boundary: torch.Tensor) -> torch.Tensor:
        c = self.boundary_components(model, boundary)
        return c['value_gap'].pow(2).mean() + c['derivative_gap'].pow(2).mean()

    def pcjc_boundary_vector(self, model: nn.Module, device: torch.device, n_boundary: int,
                             boundary: Optional[torch.Tensor] = None) -> torch.Tensor:
        boundary = self.pcjc_sample_boundary(n_boundary, device) if boundary is None else boundary
        bc = self.boundary_components(model, boundary)
        chunks = [bc['value_gap'].reshape(-1)]
        if self.boundary_type == 'periodic':
            chunks.append(bc['derivative_gap'].reshape(-1))
        return torch.cat(chunks, dim=0)

    def evaluation_points(self, device: torch.device) -> Tuple[torch.Tensor, Tuple[int, ...]]:
        nx = int(self.cfg.n_grid_x)
        xs = torch.linspace(0.0, 1.0, nx, device=device)
        if self.spatial_dim == 1:
            nt = int(self.cfg.n_grid_t)
            ts = torch.linspace(0.0, self.cfg.t_max, nt, device=device)
            X, T = torch.meshgrid(xs, ts, indexing='ij')
            return torch.stack([X.reshape(-1), T.reshape(-1)], dim=1), (nx, nt)

        ny = int(self.cfg.n_grid_y)
        ys = torch.linspace(0.0, 1.0, ny, device=device)
        if not self.has_time:
            X, Y = torch.meshgrid(xs, ys, indexing='ij')
            return torch.stack([X.reshape(-1), Y.reshape(-1)], dim=1), (nx, ny)

        nt = int(self.cfg.n_grid_t)
        ts = torch.linspace(0.0, self.cfg.t_max, nt, device=device)
        X, Y, T = torch.meshgrid(xs, ys, ts, indexing='ij')
        return torch.stack([X.reshape(-1), Y.reshape(-1), T.reshape(-1)], dim=1), (nx, ny, nt)

    def mass_on_grid(self, model: nn.Module, t_values: torch.Tensor, n_x: int = 128) -> torch.Tensor:
        device = t_values.device
        x = torch.linspace(0.0, 1.0, int(n_x), device=device)
        if self.spatial_dim == 1:
            xv = x.view(-1, 1)
            masses = []
            for tv in t_values.view(-1):
                tt = torch.ones_like(xv) * tv
                masses.append(model(torch.cat([xv, tt], dim=1)).mean())
            return torch.stack(masses)

        y = torch.linspace(0.0, 1.0, int(n_x), device=device)
        X, Y = torch.meshgrid(x, y, indexing='ij')
        xy = torch.stack([X.reshape(-1), Y.reshape(-1)], dim=1)
        chunk_size = 1024

        def mean_in_chunks(points: torch.Tensor) -> torch.Tensor:
            totals = []
            counts = []
            for start in range(0, points.shape[0], chunk_size):
                chunk = points[start:start + chunk_size]
                with torch.no_grad():
                    values = model(chunk)
                totals.append(values.sum())
                counts.append(values.numel())
            return torch.stack(totals).sum() / max(1, sum(counts))

        if not self.has_time:
            val = mean_in_chunks(xy)
            return val.repeat(max(1, int(t_values.numel())))
        masses = []
        for tv in t_values.view(-1):
            tt = torch.full((xy.shape[0], 1), float(tv.item()), device=device)
            masses.append(mean_in_chunks(torch.cat([xy, tt], dim=1)))
        return torch.stack(masses)

    def spectral_log_energy(self, model: nn.Module, n_x: int, n_t: int, device: torch.device) -> torch.Tensor:
        x = torch.linspace(0.0, 1.0, int(n_x), device=device)
        if self.spatial_dim == 1:
            xv = x.view(-1, 1)
            chunks = []
            for tv in torch.linspace(0.0, self.cfg.t_max, int(n_t), device=device):
                tt = torch.ones_like(xv) * tv
                u = model(torch.cat([xv, tt], dim=1)).view(int(n_x))
                chunks.append(torch.log1p(torch.fft.rfft(u).abs().pow(2)))
            return torch.cat(chunks, dim=0)

        y = torch.linspace(0.0, 1.0, int(n_x), device=device)
        X, Y = torch.meshgrid(x, y, indexing='ij')
        xy = torch.stack([X.reshape(-1), Y.reshape(-1)], dim=1)
        chunks = []
        t_iter = [None] if not self.has_time else torch.linspace(0.0, self.cfg.t_max, int(n_t), device=device)
        for tv in t_iter:
            pts = xy if tv is None else torch.cat([xy, torch.full((xy.shape[0], 1), float(tv.item()), device=device)], dim=1)
            u = model(pts).view(int(n_x), int(n_x))
            chunks.append(torch.log1p(torch.fft.rfft2(u).abs().pow(2)).reshape(-1))
        return torch.cat(chunks, dim=0)

    def derivative_components_for_structure(self, model: nn.Module, xt: torch.Tensor) -> List[torch.Tensor]:
        d = self.derivatives(model, xt, max_x_order=2)
        keys = ['u_x', 'u_y', 'u_t', 'u_xx', 'u_yy']
        return [d[k] for k in keys if k in d]

    def pcjc_parameters(self) -> List[Dict[str, object]]:
        return []


class Burgers1DPhysics(ScalarPhysics):
    """
    Forced viscous Burgers equation:
        u_t + a u u_x - nu u_xx - f(x,t) = 0.
    """

    name = 'burgers'
    aliases = ('burgers1d', 'burgers-1d')
    input_dim = 2
    spatial_dim = 1
    coord_names = ('x', 't')
    spatial_coord_names = ('x',)
    time_coord_name = 't'
    boundary_type = 'periodic'
    residual_dimension = (1, 0, -1)
    base_spatial_order = 2
    default_pcjc_weight_profile = 'coefficient_drift'
    default_pcjc_conservation_profile = 'flux_divergence'

    def __init__(self, cfg: Burgers1DConfig):
        super().__init__(cfg)

    def sample_interior(self, n: int, device: torch.device) -> torch.Tensor:
        x = torch.rand(n, 1, device=device)
        t = torch.rand(n, 1, device=device) * self.cfg.t_max
        return torch.cat([x, t], dim=1)

    def sample_boundary_times(self, n: int, device: torch.device) -> torch.Tensor:
        return torch.rand(n, 1, device=device) * self.cfg.t_max

    def exact_solution(self, xt: torch.Tensor) -> torch.Tensor:
        x = xt[:, 0:1]
        t = xt[:, 1:2]
        return self.exact_u(x, t)

    def exact_u(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return (
            torch.sin(2.0 * math.pi * x) * torch.exp(-t)
            + 0.25 * torch.cos(4.0 * math.pi * x) * torch.exp(-0.5 * t)
        )

    def exact_terms(self, x: torch.Tensor, t: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        if t is None:
            xt = x
            x = xt[:, 0:1]
            t = xt[:, 1:2]
        pi = math.pi
        e1 = torch.exp(-t)
        e2 = torch.exp(-0.5 * t)
        s1 = torch.sin(2.0 * pi * x)
        c1 = torch.cos(2.0 * pi * x)
        s2 = torch.sin(4.0 * pi * x)
        c2 = torch.cos(4.0 * pi * x)
        u = s1 * e1 + 0.25 * c2 * e2
        u_t = -s1 * e1 - 0.125 * c2 * e2
        u_x = (2.0 * pi) * c1 * e1 - pi * s2 * e2
        u_xx = -(2.0 * pi) ** 2 * s1 * e1 - 4.0 * (pi ** 2) * c2 * e2
        return {'u': u, 'u_t': u_t, 'u_x': u_x, 'u_xx': u_xx, 'u_x2': u_xx}

    def forcing_from_terms(self, terms: Dict[str, torch.Tensor], **params: float) -> torch.Tensor:
        a = float(params.get('a', self.cfg.a))
        nu = float(params.get('nu', self.cfg.nu))
        return terms['u_t'] + a * terms['u'] * terms['u_x'] - nu * terms['u_xx']

    def forcing(self, x: torch.Tensor, t: Optional[torch.Tensor] = None, **params: float) -> torch.Tensor:
        q = self.exact_terms(x, t)
        return self.forcing_from_terms(q, **params)

    def derivatives(self, model: nn.Module, xt: torch.Tensor, max_x_order: int = 4) -> Dict[str, torch.Tensor]:
        xt_req = xt.detach().clone().requires_grad_(True)
        u = model(xt_req)

        grad_u = torch.autograd.grad(
            u, xt_req, grad_outputs=torch.ones_like(u), create_graph=True, retain_graph=True
        )[0]
        u_x = grad_u[:, 0:1]
        u_t = grad_u[:, 1:2]

        out = {'u': u, 'u_x': u_x, 'u_t': u_t}
        cur = u_x
        for order in range(2, max_x_order + 1):
            g = torch.autograd.grad(
                cur, xt_req, grad_outputs=torch.ones_like(cur), create_graph=True, retain_graph=True
            )[0]
            cur = g[:, 0:1]
            out[f'u_x{order}'] = cur
        if 'u_x2' in out:
            out['u_xx'] = out['u_x2']
        if 'u_x3' in out:
            out['u_xxx'] = out['u_x3']
        if 'u_x4' in out:
            out['u_xxxx'] = out['u_x4']
        return out

    def pde_residual(self, model: nn.Module, xt: torch.Tensor,
                     a: Optional[float] = None, nu: Optional[float] = None) -> torch.Tensor:
        a_val = self.cfg.a if a is None else float(a)
        nu_val = self.cfg.nu if nu is None else float(nu)
        d = self.derivatives(model, xt, max_x_order=2)
        x = xt[:, 0:1]
        t = xt[:, 1:2]
        f = self.forcing(x, t)
        return d['u_t'] + a_val * d['u'] * d['u_x'] - nu_val * d['u_xx'] - f

    def residual_from_derivatives(self, d: Dict[str, torch.Tensor], xt: torch.Tensor, **params: float) -> torch.Tensor:
        a = float(params.get('a', self.cfg.a))
        nu = float(params.get('nu', self.cfg.nu))
        return d['u_t'] + a * d['u'] * d['u_x'] - nu * d['u_xx'] - self.forcing(xt)

    def boundary_components(self, model: nn.Module, t: torch.Tensor) -> Dict[str, torch.Tensor]:
        x0 = torch.zeros_like(t)
        x1 = torch.ones_like(t)
        xt0 = torch.cat([x0, t], dim=1).detach().clone().requires_grad_(True)
        xt1 = torch.cat([x1, t], dim=1).detach().clone().requires_grad_(True)
        u0 = model(xt0)
        u1 = model(xt1)
        g0 = torch.autograd.grad(u0, xt0, torch.ones_like(u0), create_graph=True, retain_graph=True)[0]
        g1 = torch.autograd.grad(u1, xt1, torch.ones_like(u1), create_graph=True, retain_graph=True)[0]
        return {
            'u0': u0,
            'u1': u1,
            'ux0': g0[:, 0:1],
            'ux1': g1[:, 0:1],
            'value_gap': u0 - u1,
            'derivative_gap': g0[:, 0:1] - g1[:, 0:1],
        }

    def mass_on_grid(self, model: nn.Module, t_values: torch.Tensor, n_x: int = 128) -> torch.Tensor:
        device = t_values.device
        x = torch.linspace(0.0, 1.0, n_x, device=device).view(-1, 1)
        masses = []
        for tv in t_values.view(-1):
            tt = torch.ones_like(x) * tv
            masses.append(model(torch.cat([x, tt], dim=1)).mean())
        return torch.stack(masses)

    def spectral_log_energy(self, model: nn.Module, n_x: int, n_t: int, device: torch.device) -> torch.Tensor:
        x = torch.linspace(0.0, 1.0, n_x, device=device).view(-1, 1)
        t_values = torch.linspace(0.0, self.cfg.t_max, n_t, device=device)
        chunks = []
        for tv in t_values:
            tt = torch.ones_like(x) * tv
            u = model(torch.cat([x, tt], dim=1)).view(n_x)
            energy = torch.fft.rfft(u).abs().pow(2)
            chunks.append(torch.log1p(energy))
        return torch.cat(chunks, dim=0)

    def pcjc_parameters(self) -> List[Dict[str, object]]:
        return [
            {'name': 'a', 'value': self.cfg.a, 'dim': (-1, 1, -1)},
            {'name': 'nu', 'value': self.cfg.nu, 'dim': (0, 2, -1)},
        ]


class Poisson2DPhysics(ScalarPhysics):
    """Manufactured 2D Poisson equation: -kappa * Laplace(u) = f."""

    name = 'poisson'
    aliases = ('poisson2d', 'poisson-2d')
    input_dim = 2
    spatial_dim = 2
    coord_names = ('x', 'y')
    spatial_coord_names = ('x', 'y')
    time_coord_name = None
    boundary_type = 'dirichlet'
    residual_dimension = (1, -2, 0)
    base_spatial_order = 2
    pcjc_base_spatial_order = 3
    pcjc_candidate_profile = 'poisson_laplacian'
    pcjc_sampling_profile = 'deterministic'
    default_pcjc_conservation_profile = 'flux_divergence'

    def __init__(self, cfg: Poisson2DConfig):
        super().__init__(cfg)

    def exact_solution(self, xt: torch.Tensor) -> torch.Tensor:
        x = xt[:, 0:1]
        y = xt[:, 1:2]
        return torch.sin(math.pi * x) * torch.sin(math.pi * y)

    def forcing_from_terms(self, terms: Dict[str, torch.Tensor], **params: float) -> torch.Tensor:
        kappa = float(params.get('kappa', self.cfg.kappa))
        return -kappa * (terms['u_xx'] + terms['u_yy'])

    def residual_from_derivatives(self, d: Dict[str, torch.Tensor], xt: torch.Tensor, **params: float) -> torch.Tensor:
        kappa = float(params.get('kappa', self.cfg.kappa))
        return -kappa * (d['u_xx'] + d['u_yy']) - self.forcing(xt)

    def pcjc_parameters(self) -> List[Dict[str, object]]:
        return [{'name': 'kappa', 'value': self.cfg.kappa, 'dim': (0, 0, 0)}]


class Heat1DPhysics(ScalarPhysics):
    """Manufactured 1D heat/diffusion equation: u_t - kappa u_xx = 0."""

    name = 'heat'
    aliases = ('diffusion', 'heat1d', 'diffusion1d', 'heat-diffusion')
    input_dim = 2
    spatial_dim = 1
    coord_names = ('x', 't')
    spatial_coord_names = ('x',)
    time_coord_name = 't'
    boundary_type = 'dirichlet'
    residual_dimension = (1, 0, -1)
    base_spatial_order = 2
    pcjc_base_spatial_order = 3
    pcjc_candidate_profile = 'heat_diffusion'
    pcjc_sampling_profile = 'deterministic'
    default_pcjc_conservation_profile = 'flux_divergence'

    def __init__(self, cfg: Heat1DConfig):
        super().__init__(cfg)

    def exact_solution(self, xt: torch.Tensor) -> torch.Tensor:
        x = xt[:, 0:1]
        t = xt[:, 1:2]
        return torch.sin(math.pi * x) * torch.exp(-self.cfg.kappa * (math.pi ** 2) * t)

    def forcing_from_terms(self, terms: Dict[str, torch.Tensor], **params: float) -> torch.Tensor:
        kappa = float(params.get('kappa', self.cfg.kappa))
        return terms['u_t'] - kappa * terms['u_xx']

    def residual_from_derivatives(self, d: Dict[str, torch.Tensor], xt: torch.Tensor, **params: float) -> torch.Tensor:
        kappa = float(params.get('kappa', self.cfg.kappa))
        return d['u_t'] - kappa * d['u_xx'] - self.forcing(xt)

    def pcjc_parameters(self) -> List[Dict[str, object]]:
        return [{'name': 'kappa', 'value': self.cfg.kappa, 'dim': (0, 2, -1)}]


class HJB1DPhysics(ScalarPhysics):
    """Manufactured 1D HJB equation: u_t - nu u_xx + gamma (u_x)^2 = f."""

    name = 'hjb'
    aliases = ('hamilton-jacobi-bellman', 'hamilton_jacobi_bellman')
    input_dim = 2
    spatial_dim = 1
    coord_names = ('x', 't')
    spatial_coord_names = ('x',)
    time_coord_name = 't'
    boundary_type = 'dirichlet'
    residual_dimension = (1, 0, -1)
    base_spatial_order = 2
    pcjc_base_spatial_order = 3
    pcjc_candidate_profile = 'hjb'
    pcjc_sampling_profile = 'deterministic'
    default_pcjc_conservation_profile = 'none'

    def __init__(self, cfg: HJB1DConfig):
        super().__init__(cfg)

    def exact_solution(self, xt: torch.Tensor) -> torch.Tensor:
        x = xt[:, 0:1]
        t = xt[:, 1:2]
        return 0.5 * torch.sin(math.pi * x) * torch.exp(-t)

    def forcing_from_terms(self, terms: Dict[str, torch.Tensor], **params: float) -> torch.Tensor:
        nu = float(params.get('nu', self.cfg.nu))
        gamma = float(params.get('gamma', self.cfg.gamma))
        return terms['u_t'] - nu * terms['u_xx'] + gamma * terms['u_x'].pow(2)

    def residual_from_derivatives(self, d: Dict[str, torch.Tensor], xt: torch.Tensor, **params: float) -> torch.Tensor:
        nu = float(params.get('nu', self.cfg.nu))
        gamma = float(params.get('gamma', self.cfg.gamma))
        return d['u_t'] - nu * d['u_xx'] + gamma * d['u_x'].pow(2) - self.forcing(xt)

    def pcjc_parameters(self) -> List[Dict[str, object]]:
        return [
            {'name': 'nu', 'value': self.cfg.nu, 'dim': (0, 2, -1)},
            {'name': 'gamma', 'value': self.cfg.gamma, 'dim': (-1, 2, -1)},
        ]


class Darcy2DPhysics(ScalarPhysics):
    """Manufactured 2D Darcy flow: -div(a(x,y) grad u) = f."""

    name = 'darcy2d'
    aliases = ('darcy', 'darcy-2d', '2d-darcy')
    input_dim = 2
    spatial_dim = 2
    coord_names = ('x', 'y')
    spatial_coord_names = ('x', 'y')
    time_coord_name = None
    boundary_type = 'dirichlet'
    residual_dimension = (1, -2, 0)
    base_spatial_order = 2
    pcjc_base_spatial_order = 3
    pcjc_candidate_profile = 'darcy'
    pcjc_sampling_profile = 'deterministic'
    default_pcjc_symmetry_profile = 'none'
    default_pcjc_conservation_profile = 'flux_divergence'

    def __init__(self, cfg: Darcy2DConfig):
        super().__init__(cfg)

    def exact_solution(self, xt: torch.Tensor) -> torch.Tensor:
        x = xt[:, 0:1]
        y = xt[:, 1:2]
        return torch.sin(math.pi * x) * torch.sin(math.pi * y)

    def permeability_terms(self, xt: torch.Tensor, scale: Optional[float] = None) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        s = self.cfg.permeability_scale if scale is None else float(scale)
        x = xt[:, 0:1]
        y = xt[:, 1:2]
        sx = torch.sin(2.0 * math.pi * x)
        sy = torch.sin(2.0 * math.pi * y)
        cx = torch.cos(2.0 * math.pi * x)
        cy = torch.cos(2.0 * math.pi * y)
        a = 1.0 + s * sx * sy
        a_x = s * 2.0 * math.pi * cx * sy
        a_y = s * 2.0 * math.pi * sx * cy
        return a, a_x, a_y

    def forcing_from_terms(self, terms: Dict[str, torch.Tensor], **params: float) -> torch.Tensor:
        scale = float(params.get('permeability_scale', self.cfg.permeability_scale))
        a, a_x, a_y = self.permeability_terms(terms['xt'], scale) if 'xt' in terms else (None, None, None)
        if a is None:
            raise ValueError('Darcy forcing requires xt in exact terms')
        return -(a_x * terms['u_x'] + a_y * terms['u_y'] + a * (terms['u_xx'] + terms['u_yy']))

    def exact_terms(self, xt: torch.Tensor) -> Dict[str, torch.Tensor]:
        terms = super().exact_terms(xt)
        terms['xt'] = xt
        return terms

    def residual_from_derivatives(self, d: Dict[str, torch.Tensor], xt: torch.Tensor, **params: float) -> torch.Tensor:
        scale = float(params.get('permeability_scale', self.cfg.permeability_scale))
        a, a_x, a_y = self.permeability_terms(xt, scale)
        return -(a_x * d['u_x'] + a_y * d['u_y'] + a * (d['u_xx'] + d['u_yy'])) - self.forcing(xt)

    def pcjc_parameters(self) -> List[Dict[str, object]]:
        return [{'name': 'permeability_scale', 'value': self.cfg.permeability_scale, 'dim': (0, 0, 0)}]


class NavierStokes2DPhysics(ScalarPhysics):
    """
    Manufactured 2D incompressible Navier-Stokes vorticity equation.

    The network predicts scalar vorticity omega. A divergence-free exact velocity
    field supplies the advective velocity for this scalar vorticity-form benchmark.
    """

    name = 'navier_stokes2d'
    aliases = ('navier-stokes', 'navier_stokes', 'ns2d', '2d-navier-stokes')
    input_dim = 3
    spatial_dim = 2
    coord_names = ('x', 'y', 't')
    spatial_coord_names = ('x', 'y')
    time_coord_name = 't'
    boundary_type = 'periodic'
    field_name = 'omega'
    residual_dimension = (1, 0, -1)
    base_spatial_order = 2
    pcjc_base_spatial_order = 3
    pcjc_candidate_profile = 'navier_stokes_vorticity'
    pcjc_sampling_profile = 'deterministic'
    default_pcjc_symmetry_profile = 'none'
    default_pcjc_conservation_profile = 'none'

    def __init__(self, cfg: NavierStokes2DConfig):
        super().__init__(cfg)

    def exact_solution(self, xt: torch.Tensor) -> torch.Tensor:
        x = xt[:, 0:1]
        y = xt[:, 1:2]
        t = xt[:, 2:3]
        return torch.sin(2.0 * math.pi * x) * torch.sin(2.0 * math.pi * y) * torch.exp(-t)

    def exact_velocity(self, xt: torch.Tensor, scale: Optional[float] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        s = self.cfg.velocity_scale if scale is None else float(scale)
        x = xt[:, 0:1]
        y = xt[:, 1:2]
        t = xt[:, 2:3]
        amp = s * torch.exp(-t)
        u_vel = 2.0 * math.pi * torch.sin(2.0 * math.pi * x) * torch.cos(2.0 * math.pi * y) * amp
        v_vel = -2.0 * math.pi * torch.cos(2.0 * math.pi * x) * torch.sin(2.0 * math.pi * y) * amp
        return u_vel, v_vel

    def forcing_from_terms(self, terms: Dict[str, torch.Tensor], **params: float) -> torch.Tensor:
        nu = float(params.get('nu', self.cfg.nu))
        velocity_scale = float(params.get('velocity_scale', self.cfg.velocity_scale))
        u_vel, v_vel = self.exact_velocity(terms['xt'], velocity_scale)
        return terms['u_t'] + u_vel * terms['u_x'] + v_vel * terms['u_y'] - nu * (terms['u_xx'] + terms['u_yy'])

    def exact_terms(self, xt: torch.Tensor) -> Dict[str, torch.Tensor]:
        terms = super().exact_terms(xt)
        terms['xt'] = xt
        return terms

    def residual_from_derivatives(self, d: Dict[str, torch.Tensor], xt: torch.Tensor, **params: float) -> torch.Tensor:
        nu = float(params.get('nu', self.cfg.nu))
        velocity_scale = float(params.get('velocity_scale', self.cfg.velocity_scale))
        u_vel, v_vel = self.exact_velocity(xt, velocity_scale)
        return d['u_t'] + u_vel * d['u_x'] + v_vel * d['u_y'] - nu * (d['u_xx'] + d['u_yy']) - self.forcing(xt)

    def pcjc_parameters(self) -> List[Dict[str, object]]:
        return [
            {'name': 'nu', 'value': self.cfg.nu, 'dim': (0, 2, -1)},
            {'name': 'velocity_scale', 'value': self.cfg.velocity_scale, 'dim': (0, 0, 0)},
        ]


PHYSICS_REGISTRY = {
    cls.name: cls for cls in [
        Burgers1DPhysics,
        Poisson2DPhysics,
        Heat1DPhysics,
        HJB1DPhysics,
        Darcy2DPhysics,
        NavierStokes2DPhysics,
    ]
}
for _cls in list(PHYSICS_REGISTRY.values()):
    for _alias in _cls.aliases:
        PHYSICS_REGISTRY[_alias] = _cls


def normalize_equation_name(name: str) -> str:
    key = str(name).strip().lower().replace(' ', '_')
    key = key.replace('/', '_')
    if key not in PHYSICS_REGISTRY:
        valid = sorted({cls.name for cls in set(PHYSICS_REGISTRY.values())})
        raise ValueError(f'Unknown equation={name!r}. Valid equations: {valid}')
    return PHYSICS_REGISTRY[key].name


def create_physics(name: str) -> ScalarPhysics:
    key = str(name).strip().lower().replace(' ', '_').replace('/', '_')
    cls = PHYSICS_REGISTRY[key]
    if cls is Burgers1DPhysics:
        return cls(Burgers1DConfig())
    if cls is Poisson2DPhysics:
        return cls(Poisson2DConfig())
    if cls is Heat1DPhysics:
        return cls(Heat1DConfig())
    if cls is HJB1DPhysics:
        return cls(HJB1DConfig())
    if cls is Darcy2DPhysics:
        return cls(Darcy2DConfig())
    if cls is NavierStokes2DPhysics:
        return cls(NavierStokes2DConfig())
    raise AssertionError(cls)


def available_equations() -> List[str]:
    return sorted({cls.name for cls in set(PHYSICS_REGISTRY.values())})
