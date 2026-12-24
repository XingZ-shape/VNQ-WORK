"""PCJC codebook generation and PCJC signature construction."""

from ._common import *
from .physics import ScalarPhysics

@dataclass
class PDEParameter:
    name: str
    value: float
    tangent_eps: float = 1e-3
    # Dimensions are integer exponents of (U, L, T).
    # Burgers: a * u * u_x has U/T, so [a] = L/(U T) = (-1, 1, -1).
    #          nu * u_xx has U/T, so [nu] = L^2/T = (0, 2, -1).
    dim: Tuple[int, int, int] = (0, 0, 0)


@dataclass
class TermCandidate:
    name: str
    value: torch.Tensor
    dim: Tuple[int, int, int]
    form: str
    symmetry: str
    coefficient_witness: str = ''


@dataclass
class JetCodebookConfig:
    n_points: int = 192
    n_boundary: int = 96
    ridge: float = 1e-5
    max_spatial_order_extra: int = 1
    max_poly_degree: int = 2
    include_constant: bool = True
    normalize_columns: bool = True
    tangent_fd_rel_eps: float = 1e-3
    # Terms whose empirical norm is too small are unstable and removed.
    min_column_rms: float = 1e-7

    # New PCJC filters. These are real codebook-generation filters, not diagnostics.
    use_dimension_filter: bool = True
    use_symmetry_filter: bool = True
    use_conservation_filter: bool = True

    # Dimension filter details.
    # residual_dimension is [F] = [u_t] = U/T.
    residual_dimension: Tuple[int, int, int] = (1, 0, -1)
    # If True, modified-equation coefficients may include powers of a characteristic
    # length scale ell. This admits terms such as nu * ell * u_xxx while still forcing
    # every candidate to be dimensionally interpretable.
    allow_length_scale_closure: bool = True
    max_param_dim_power: int = 2
    max_length_scale_power: int = 4

    # Symmetry filter. For this scalar 1D PDE implementation, the supported nontrivial
    # symmetry is local spatial-translation equivariance: candidates may depend on jets
    # of u but not explicitly on x or t. This matters once users add x/t-dependent terms.
    symmetry_profile: str = 'local_translation'

    # Conservation-form filter. For Burgers-type conservation laws, candidates are
    # generated as Dx(flux_monomial). This prevents the codebook from mixing conservative
    # flux errors with arbitrary source-like terms such as u or u^2.
    conservation_profile: str = 'flux_divergence'


class PDECodebookGenerator:
    """
    PDE-conditioned generator for scalar 1D PDEs.

    It does NOT receive manually labelled allowed/forbidden operators.

    Allowed space:
        generated from PDE parameter tangents dF/dlambda.

    Candidate space:
        generated from spatial jets of u, then filtered by:
            (1) dimension analysis,
            (2) symmetry profile,
            (3) conservation-form compatibility.

    Forbidden structured residual:
        P_{span(A,C)} r - P_A r.
    """

    def __init__(self, physics: ScalarPhysics, cfg: JetCodebookConfig):
        self.physics = physics
        self.cfg = cfg
        self.cfg.residual_dimension = getattr(physics, 'residual_dimension', self.cfg.residual_dimension)
        self.parameters = [
            PDEParameter(
                str(p['name']),
                float(p['value']),
                tangent_eps=float(p.get('tangent_eps', 1e-3)),
                dim=tuple(p.get('dim', (0, 0, 0))),  # type: ignore[arg-type]
            )
            for p in physics.pcjc_parameters()
        ]
        pcjc_order = getattr(physics, 'pcjc_base_spatial_order', None)
        self.base_spatial_order = int(pcjc_order if pcjc_order is not None else getattr(physics, 'base_spatial_order', 2))
        self.candidate_profile = str(getattr(physics, 'pcjc_candidate_profile', 'generic'))
        self.last_filter_report: Dict[str, object] = {}

    def max_spatial_order(self) -> int:
        return self.base_spatial_order + int(self.cfg.max_spatial_order_extra)

    @staticmethod
    def _dim_add(a: Tuple[int, int, int], b: Tuple[int, int, int]) -> Tuple[int, int, int]:
        return (a[0] + b[0], a[1] + b[1], a[2] + b[2])

    @staticmethod
    def _dim_sub(a: Tuple[int, int, int], b: Tuple[int, int, int]) -> Tuple[int, int, int]:
        return (a[0] - b[0], a[1] - b[1], a[2] - b[2])

    @staticmethod
    def _dim_mul(k: int, a: Tuple[int, int, int]) -> Tuple[int, int, int]:
        return (k * a[0], k * a[1], k * a[2])

    @staticmethod
    def _dim_str(dim: Tuple[int, int, int]) -> str:
        return f'U^{dim[0]} L^{dim[1]} T^{dim[2]}'

    def _candidate_coefficient_dimensions(self) -> Dict[Tuple[int, int, int], str]:
        """
        Build dimensions that can be used by candidate coefficients.

        The coefficient is not fixed numerically; this only checks whether a term can
        be made compatible with the PDE residual using dimensions already present in
        the PDE specification plus optional powers of a characteristic length ell.
        """
        dims: Dict[Tuple[int, int, int], str] = {(0, 0, 0): '1'}
        max_p = int(self.cfg.max_param_dim_power)
        length_range = range(0, 1)
        if self.cfg.allow_length_scale_closure:
            m = int(self.cfg.max_length_scale_power)
            length_range = range(-m, m + 1)
        power_ranges = [range(max_p + 1) for _ in self.parameters]
        for powers in (product(*power_ranges) if power_ranges else [()]):
            base = (0, 0, 0)
            base_name_parts = []
            for p, power in zip(self.parameters, powers):
                if not power:
                    continue
                base = self._dim_add(base, self._dim_mul(int(power), p.dim))
                base_name_parts.append(p.name if power == 1 else f'{p.name}^{power}')
            for ell in length_range:
                dim = self._dim_add(base, (0, ell, 0))
                parts = list(base_name_parts)
                if ell:
                    parts.append('ell' if ell == 1 else f'ell^{ell}')
                name = '*'.join(parts) if parts else '1'
                dims.setdefault(dim, name)
        return dims

    def residual_with_params(self, model: nn.Module, xt: torch.Tensor, params: Dict[str, float]) -> torch.Tensor:
        return self.physics.pde_residual(model, xt, **params)

    def allowed_tangent_matrix(self, model: nn.Module, xt: torch.Tensor) -> Tuple[torch.Tensor, List[str]]:
        """Generate A_F columns by finite-difference dF/dlambda at fixed forcing."""
        base_params = {p.name: p.value for p in self.parameters}
        cols: List[torch.Tensor] = []
        names: List[str] = []
        for p in self.parameters:
            step = self.cfg.tangent_fd_rel_eps * max(1.0, abs(p.value))
            plus = dict(base_params)
            minus = dict(base_params)
            plus[p.name] = p.value + step
            minus[p.name] = p.value - step
            r_plus = self.residual_with_params(model, xt, plus)
            r_minus = self.residual_with_params(model, xt, minus)
            col = (r_plus - r_minus) / (2.0 * step)
            cols.append(col.reshape(-1, 1))
            names.append(f'dF/d{p.name}')
        A = torch.cat(cols, dim=1) if cols else torch.empty(xt.shape[0], 0, device=xt.device)
        A, names = self._filter_and_normalize_columns(A, names)
        return A, names

    def _base_jet_variables(self, model: nn.Module, xt: torch.Tensor, max_order: int) -> Tuple[torch.Tensor, Dict[str, torch.Tensor], List[Tuple[str, torch.Tensor, Tuple[int, int, int]]]]:
        """Return a shared xt_req and spatial jet variables built on the same graph.

        We cannot call physics.derivatives here because that helper clones xt
        internally. Conservation filtering needs to differentiate a generated
        flux monomial with respect to the same coordinate tensor.
        """
        xt_req = xt.detach().clone().requires_grad_(True)
        u = model(xt_req)
        grad_u = torch.autograd.grad(
            u, xt_req, grad_outputs=torch.ones_like(u), create_graph=True, retain_graph=True
        )[0]
        d: Dict[str, torch.Tensor] = {'u': u}
        for idx, coord in enumerate(self.physics.coord_names):
            d[f'u_{coord}'] = grad_u[:, idx:idx + 1]

        for axis, coord in enumerate(self.physics.spatial_coord_names):
            cur = grad_u[:, axis:axis + 1]
            for order in range(2, max_order + 1):
                g = torch.autograd.grad(
                    cur, xt_req, grad_outputs=torch.ones_like(cur), create_graph=True, retain_graph=True
                )[0]
                cur = g[:, axis:axis + 1]
                d[f'u_{coord}{order}'] = cur
                if order == 2:
                    d[f'u_{coord}{coord}'] = cur
        if 'u_x2' in d:
            d['u_xx'] = d['u_x2']
        if 'u_x3' in d:
            d['u_xxx'] = d['u_x3']
        if 'u_x4' in d:
            d['u_xxxx'] = d['u_x4']
        if 'u_y2' in d:
            d['u_yy'] = d['u_y2']

        base_vars: List[Tuple[str, torch.Tensor, Tuple[int, int, int]]] = [('u', d['u'], (1, 0, 0))]
        for coord in self.physics.spatial_coord_names:
            for order in range(1, max_order + 1):
                key = f'u_{coord}' if order == 1 else f'u_{coord}{order}'
                if key in d:
                    base_vars.append((key, d[key], (1, -order, 0)))
        return xt_req, d, base_vars

    def _monomial_terms(self, d: Dict[str, torch.Tensor], base_vars: List[Tuple[str, torch.Tensor, Tuple[int, int, int]]]) -> List[TermCandidate]:
        terms: List[TermCandidate] = []
        if self.cfg.include_constant:
            terms.append(TermCandidate('1', torch.ones_like(d['u']), (0, 0, 0), form='source', symmetry='local_translation'))

        n = len(base_vars)
        for degree in range(1, self.cfg.max_poly_degree + 1):
            for idxs in combinations_with_replacement(range(n), degree):
                name_parts = [base_vars[i][0] for i in idxs]
                val = torch.ones_like(d['u'])
                dim = (0, 0, 0)
                for i in idxs:
                    val = val * base_vars[i][1]
                    dim = self._dim_add(dim, base_vars[i][2])
                terms.append(TermCandidate('*'.join(name_parts), val, dim, form='source', symmetry='local_translation'))
        return terms

    def _flux_divergence_terms(self, xt: torch.Tensor, d: Dict[str, torch.Tensor], base_vars: List[Tuple[str, torch.Tensor, Tuple[int, int, int]]]) -> List[TermCandidate]:
        """
        Generate conservation-compatible candidates Dx(psi).

        psi is a monomial in jets up to one order lower than the final candidate.
        For example:
            Dx(u^2)   = 2 u u_x,
            Dx(u_x)   = u_xx,
            Dx(u*u_x) = u_x^2 + u u_xx.
        """
        flux_terms = self._monomial_terms(d, base_vars)
        out: List[TermCandidate] = []
        for flux in flux_terms:
            if not flux.value.requires_grad:
                continue
            grad_flux = torch.autograd.grad(
                flux.value,
                xt,
                grad_outputs=torch.ones_like(flux.value),
                create_graph=True,
                retain_graph=True,
                allow_unused=True,
            )[0]
            if grad_flux is None:
                continue
            for axis, coord in enumerate(self.physics.spatial_coord_names):
                val = grad_flux[:, axis:axis + 1]
                dim = self._dim_add(flux.dim, (0, -1, 0))
                out.append(TermCandidate(f'D{coord}({flux.name})', val, dim, form='flux_divergence', symmetry=flux.symmetry))
        return out

    def _prior_term(self, name: str, value: torch.Tensor, dim: Tuple[int, int, int]) -> TermCandidate:
        return TermCandidate(name, value, dim, form='equation_prior', symmetry='equation_specific')

    def _physics_prior_terms(self, xt: torch.Tensor, d: Dict[str, torch.Tensor]) -> Optional[List[TermCandidate]]:
        """Equation-specific PCJC priors.

        These terms customize the generated codebook for each PDE family. The PCJC
        decomposition and weighting logic still run unchanged on the resulting
        columns.
        """
        profile = self.candidate_profile
        if profile in {'', 'generic', 'none'}:
            return None

        terms: List[TermCandidate] = []
        if profile == 'poisson_laplacian':
            # Elliptic Poisson errors are best represented as anisotropic Laplacian
            # and higher even-order elliptic defects, not first-derivative flux terms.
            if 'u_xx' in d and 'u_yy' in d:
                terms.append(self._prior_term('u_xx-u_yy', d['u_xx'] - d['u_yy'], (1, -2, 0)))
            if 'u_x4' in d:
                terms.append(self._prior_term('u_x4', d['u_x4'], (1, -4, 0)))
            if 'u_y4' in d:
                terms.append(self._prior_term('u_y4', d['u_y4'], (1, -4, 0)))
            return terms

        if profile == 'heat_diffusion':
            # Heat/diffusion has a linear parabolic residual. Keep the prior on
            # diffusion-operator perturbations instead of generic nonlinear jets.
            if 'u_x3' in d:
                terms.append(self._prior_term('u_x3', d['u_x3'], (1, -3, 0)))
            if 'u_x4' in d:
                terms.append(self._prior_term('u_x4', d['u_x4'], (1, -4, 0)))
            return terms

        if profile == 'hjb':
            # HJB is sensitive to the Hamiltonian gradient square. Candidate terms
            # therefore focus on curvature and Hamiltonian perturbations.
            if 'u_x3' in d:
                terms.append(self._prior_term('u_x3', d['u_x3'], (1, -3, 0)))
            if 'u_x4' in d:
                terms.append(self._prior_term('u_x4', d['u_x4'], (1, -4, 0)))
            if 'u_x' in d and 'u_xx' in d:
                terms.append(self._prior_term('u_x*u_xx', d['u_x'] * d['u_xx'], (2, -3, 0)))
            if 'u_xx' in d:
                terms.append(self._prior_term('u_xx*u_xx', d['u_xx'] * d['u_xx'], (2, -4, 0)))
            return terms

        if profile == 'darcy':
            # Darcy is variable-coefficient elliptic. The prior must include the
            # coefficient-weighted flux operator instead of translation-invariant jets.
            if not all(k in d for k in ['u_x', 'u_y', 'u_xx', 'u_yy']):
                return terms
            a, a_x, a_y = self.physics.permeability_terms(xt)
            flux_x = a_x * d['u_x'] + a * d['u_xx']
            flux_y = a_y * d['u_y'] + a * d['u_yy']
            terms.append(self._prior_term('Dx(a*u_x)-Dy(a*u_y)', flux_x - flux_y, (1, -2, 0)))
            if 'u_x3' in d and 'u_x4' in d:
                terms.append(self._prior_term('Dx(a*u_x3)', a_x * d['u_x3'] + a * d['u_x4'], (1, -4, 0)))
            if 'u_y3' in d and 'u_y4' in d:
                terms.append(self._prior_term('Dy(a*u_y3)', a_y * d['u_y3'] + a * d['u_y4'], (1, -4, 0)))
            return terms

        if profile == 'navier_stokes_vorticity':
            # Vorticity-form Navier-Stokes here is an advection-diffusion equation
            # with a manufactured divergence-free velocity field.
            if not all(k in d for k in ['u_x', 'u_y', 'u_xx', 'u_yy']):
                return terms
            u_vel, v_vel = self.physics.exact_velocity(xt)
            adv_x = u_vel * d['u_x']
            adv_y = v_vel * d['u_y']
            terms.append(self._prior_term('u_vel*omega_x-v_vel*omega_y', adv_x - adv_y, (1, 0, -1)))
            terms.append(self._prior_term('omega_xx-omega_yy', d['u_xx'] - d['u_yy'], (1, -2, 0)))
            if 'u_x4' in d:
                terms.append(self._prior_term('omega_x4', d['u_x4'], (1, -4, 0)))
            if 'u_y4' in d:
                terms.append(self._prior_term('omega_y4', d['u_y4'], (1, -4, 0)))
            return terms

        raise ValueError(f'Unsupported pcjc_candidate_profile={profile}')

    def _passes_dimension_filter(self, term: TermCandidate) -> Tuple[bool, str]:
        if not self.cfg.use_dimension_filter:
            return True, 'dimension filter disabled'
        needed_coeff_dim = self._dim_sub(self.cfg.residual_dimension, term.dim)
        coeff_dims = self._candidate_coefficient_dimensions()
        if needed_coeff_dim in coeff_dims:
            return True, coeff_dims[needed_coeff_dim]
        return False, f'needs coefficient dimension {self._dim_str(needed_coeff_dim)}'

    def _passes_symmetry_filter(self, term: TermCandidate) -> Tuple[bool, str]:
        if not self.cfg.use_symmetry_filter:
            return True, 'symmetry filter disabled'
        if self.cfg.symmetry_profile == 'none':
            return True, 'none'
        if self.cfg.symmetry_profile == 'local_translation':
            # Candidates generated from u_x, u_xx, ... are still translation equivariant.
            # Only explicitly coordinate-dependent candidates should be rejected.
            explicit_tokens = ['x_coord', 't_coord', 'explicit_x', 'explicit_t']
            if any(tok in term.name for tok in explicit_tokens):
                return False, 'contains explicit coordinate dependence'
            return True, 'local spatial-translation equivariant'
        raise ValueError(f'Unsupported symmetry_profile={self.cfg.symmetry_profile}')

    def _passes_conservation_filter(self, term: TermCandidate) -> Tuple[bool, str]:
        if not self.cfg.use_conservation_filter:
            return True, 'conservation filter disabled'
        if self.cfg.conservation_profile == 'none':
            return True, 'none'
        if self.cfg.conservation_profile == 'flux_divergence':
            if term.form == 'equation_prior':
                return True, 'equation-specific conservation prior'
            if term.form == 'flux_divergence':
                return True, 'flux divergence form'
            return False, 'not a flux divergence'
        raise ValueError(f'Unsupported conservation_profile={self.cfg.conservation_profile}')

    def _apply_codebook_filters(self, terms: List[TermCandidate]) -> List[TermCandidate]:
        kept: List[TermCandidate] = []
        rejected: List[Tuple[str, str]] = []
        reject_counts = {'dimension': 0, 'symmetry': 0, 'conservation': 0}
        for term in terms:
            ok_dim, dim_reason = self._passes_dimension_filter(term)
            if not ok_dim:
                rejected.append((term.name, f'dimension: {dim_reason}'))
                reject_counts['dimension'] += 1
                continue
            term.coefficient_witness = dim_reason

            ok_sym, sym_reason = self._passes_symmetry_filter(term)
            if not ok_sym:
                rejected.append((term.name, f'symmetry: {sym_reason}'))
                reject_counts['symmetry'] += 1
                continue

            ok_cons, cons_reason = self._passes_conservation_filter(term)
            if not ok_cons:
                rejected.append((term.name, f'conservation: {cons_reason}'))
                reject_counts['conservation'] += 1
                continue
            kept.append(term)

        self.last_filter_report = {
            'generated_terms': len(terms),
            'kept_terms_before_rms': len(kept),
            'rejected_terms': len(rejected),
            'reject_counts': reject_counts,
            'first_rejections': rejected[:20],
            'kept_names_before_rms': [t.name for t in kept],
            'kept_coefficient_witness': {t.name: t.coefficient_witness for t in kept},
            'filters': {
                'dimension': self.cfg.use_dimension_filter,
                'symmetry': self.cfg.use_symmetry_filter,
                'conservation': self.cfg.use_conservation_filter,
                'symmetry_profile': self.cfg.symmetry_profile,
                'conservation_profile': self.cfg.conservation_profile,
                'allow_length_scale_closure': self.cfg.allow_length_scale_closure,
            },
        }
        return kept

    def candidate_matrix(self, model: nn.Module, xt: torch.Tensor) -> Tuple[torch.Tensor, List[str]]:
        """Generate C_F from filtered jet candidates, without allowed/forbidden labels."""
        max_order = self.max_spatial_order()
        if self.candidate_profile not in {'', 'generic', 'none'}:
            xt_req, d, base_vars = self._base_jet_variables(model, xt, max_order)
            raw_terms = self._physics_prior_terms(xt_req, d)
            if raw_terms is None:
                raw_terms = []
        elif self.cfg.use_conservation_filter and self.cfg.conservation_profile == 'flux_divergence':
            # Flux monomials use one lower derivative order; Dx raises it by one.
            xt_req, d, base_vars = self._base_jet_variables(model, xt, max(0, max_order - 1))
            raw_terms = self._flux_divergence_terms(xt_req, d, base_vars)
        else:
            xt_req, d, base_vars = self._base_jet_variables(model, xt, max_order)
            raw_terms = self._monomial_terms(d, base_vars)

        terms = self._apply_codebook_filters(raw_terms)
        if not terms:
            return torch.empty(xt.shape[0], 0, device=xt.device), []
        C = torch.cat([t.value.reshape(-1, 1) for t in terms], dim=1)
        names = [f'{t.name} [{t.coefficient_witness}]' if t.coefficient_witness else t.name for t in terms]
        C, names = self._filter_and_normalize_columns(C, names)
        self.last_filter_report['kept_terms_after_rms'] = len(names)
        self.last_filter_report['kept_names_after_rms'] = names
        return C, names

    def _filter_and_normalize_columns(self, M: torch.Tensor, names: List[str]) -> Tuple[torch.Tensor, List[str]]:
        if M.numel() == 0:
            return M, names
        rms = M.pow(2).mean(dim=0).sqrt()
        keep = rms > self.cfg.min_column_rms
        M = M[:, keep]
        names = [n for n, k in zip(names, keep.detach().cpu().tolist()) if bool(k)]
        if self.cfg.normalize_columns and M.numel() > 0:
            scale = M.pow(2).mean(dim=0).sqrt().clamp_min(1e-8)
            M = M / scale.view(1, -1)
        return M, names

    def projection(self, Phi: torch.Tensor, y: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Ridge projection of y onto span(Phi). Returns fitted vector and coefficients."""
        if Phi.numel() == 0 or Phi.shape[1] == 0:
            return torch.zeros_like(y), torch.empty(0, device=y.device, dtype=y.dtype)
        n_cols = Phi.shape[1]
        eye = torch.eye(n_cols, device=Phi.device, dtype=Phi.dtype)
        A = Phi.T.matmul(Phi) / max(1, Phi.shape[0]) + self.cfg.ridge * eye
        b = Phi.T.matmul(y) / max(1, Phi.shape[0])
        beta = torch.linalg.solve(A, b).view(-1)
        fitted = Phi.matmul(beta.view(-1, 1))
        return fitted, beta

    def decompose_residual(self, model: nn.Module, xt: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Compute r_A, r_B, r_perp and return codebook names for diagnostics."""
        base_params = {p.name: p.value for p in self.parameters}
        r = self.residual_with_params(model, xt, base_params)
        A, A_names = self.allowed_tangent_matrix(model, xt)
        C, C_names = self.candidate_matrix(model, xt)

        # Structured candidate space is span(A, C), so allowed is always included.
        AC = torch.cat([A, C], dim=1) if C.numel() else A
        AC_names = A_names + C_names

        r_A, beta_A = self.projection(A, r)
        r_C, beta_AC = self.projection(AC, r)
        r_B = r_C - r_A
        r_perp = r - r_C
        return {
            'r': r,
            'A': A,
            'C': C,
            'AC': AC,
            'r_A': r_A,
            'r_B': r_B,
            'r_perp': r_perp,
            'beta_A': beta_A,
            'beta_AC': beta_AC,
            'A_names': A_names,
            'C_names': C_names,
            'AC_names': AC_names,
            'filter_report': self.last_filter_report,
        }

    def boundary_vector(self, model: nn.Module, device: torch.device, n_boundary: Optional[int] = None,
                        boundary: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Boundary signature from the active physics object."""
        n = self.cfg.n_boundary if n_boundary is None else int(n_boundary)
        return self.physics.pcjc_boundary_vector(model, device, n, boundary=boundary)

    def signature_vector(self, model: nn.Module, device: torch.device, weights: 'PCJCWeights',
                         *, xt: Optional[torch.Tensor] = None,
                         boundary: Optional[torch.Tensor] = None) -> torch.Tensor:
        xt = self.physics.pcjc_sample_interior(self.cfg.n_points, device) if xt is None else xt
        info = self.decompose_residual(model, xt)
        n = max(1, info['r'].numel())
        r_A = math.sqrt(weights.allowed) * info['r_A'].reshape(-1) / math.sqrt(n)
        r_B = math.sqrt(weights.forbidden) * info['r_B'].reshape(-1) / math.sqrt(n)
        r_P = math.sqrt(weights.perp) * info['r_perp'].reshape(-1) / math.sqrt(n)
        chunks = [r_A, r_B, r_P]
        if weights.boundary > 0.0:
            b = self.boundary_vector(model, device, self.cfg.n_boundary, boundary=boundary)
            chunks.append(math.sqrt(weights.boundary) * b / math.sqrt(max(1, b.numel())))
        return torch.cat(chunks, dim=0)


@dataclass
class PCJCWeights:
    # If coefficient drift is acceptable, set allowed < forbidden.
    allowed: float = 0.25
    forbidden: float = 1.0
    perp: float = 1.0
    # Boundary component is only used in PCJC+Boundary variants when > 0.
    boundary: float = 0.0
