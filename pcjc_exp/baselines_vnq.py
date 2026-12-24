"""VNQ: stability-certified Von Neumann quantization baseline."""

from ._common import *
from .bit_allocation import (
    channel_noise_table,
    channelwise_physics_bit_allocation,
    row_quant_mse,
    select_channel_alphas_by_grid,
)
from .pcjc import JetCodebookConfig, PDECodebookGenerator
from .physics import ScalarPhysics
from .quantization import ChannelQuantMLP, get_fp_linear_layers
from .sensitivity import estimate_channel_sensitivity_and_directions
from .utils import elapsed_since, freeze_module, sync_time


@dataclass(frozen=True)
class VNQCandidateAssessment:
    """Conservative fallback assessment for one generated modified-equation term."""

    name: str
    category: str
    reason: str


@dataclass(frozen=True)
class VNQStabilityCertificate:
    """Sampled Fourier stability certificate for one candidate coefficient vector."""

    category: str
    margin: float
    reason: str
    candidate_names: Tuple[str, ...]
    coefficients: Tuple[float, ...]
    wave_modes: int
    max_real_eigenvalue: float = math.nan
    min_elliptic_symbol: float = math.nan
    unknown_names: Tuple[str, ...] = ()
    unstable_names: Tuple[str, ...] = ()


@dataclass(frozen=True)
class VNQConfig:
    """Configuration for Von Neumann Quantization.

    VNQ reuses the PCJC modified-equation codebook but replaces the binary
    allowed/forbidden split with a stability-certified split:

        residual = allowed parameter drift
                 + stable modified-equation drift
                 + neutral structured drift
                 + unstable structured drift
                 + perpendicular remainder.

    The primary certificate freezes the local PDE coefficients and checks the
    fitted candidate coefficient combination over sampled Fourier wave vectors.
    Unsupported nonlinear terms are kept in the neutral structured bucket rather
    than being declared stable from their names.
    """

    bit_choices: Sequence[int] = (2, 3, 4, 6, 8)
    target_avg_bits: float = 4.0
    alpha_grid: Sequence[float] = (0.50, 0.60, 0.70, 0.80, 0.90, 1.00, 1.10, 1.20)
    hutchinson_samples: int = 8
    lowrank_rank: int = 4
    n_points: int = 192
    n_boundary: int = 96
    ridge: float = 1e-5
    max_spatial_order_extra: int = 1
    max_poly_degree: int = 2
    stability_profile: str = "auto"
    wave_modes: int = 16
    stability_tol: float = 1e-6
    neutral_tol: float = 1e-4
    coefficient_tol: float = 1e-10
    coefficient_bound: float = 1e6
    max_subset_candidates: int = 12
    allowed_w: float = 0.25
    stable_w: float = 0.5
    neutral_w: float = 1.0
    unstable_w: float = 2.0
    perp_w: float = 2.0
    boundary_w: float = 0.1
    sensitivity_lambda: float = 0.5
    direction_lambda: float = 1.0
    lambda_out: float = 1.0
    lambda_signature: float = 0.1
    lambda_clip: float = 1e-5
    calib_steps: int = 500
    calib_lr: float = 5e-3
    calib_batch: int = 1024
    normalize_signature: bool = True
    normalize_calibration_losses: bool = True
    include_boundary: bool = True
    quantize_first: bool = True
    quantize_last: bool = True
    alternating_rounds: int = 0
    alternating_until_converged: bool = False
    alternating_alpha_tol: float = 1e-3


def _clean_candidate_name(name: str) -> str:
    base = str(name).split("[", 1)[0].strip().lower()
    return base.replace(" ", "")


def classify_vnq_candidate(name: str, equation: str = "", profile: str = "auto") -> VNQCandidateAssessment:
    """Classify a generated candidate as stable, unstable, or unknown.

    This is a symbolic Von Neumann-inspired admissibility rule, not a numeric
    spectrum calculation. It marks conservative flux-divergence perturbations,
    elliptic/parabolic diffusion-like perturbations, and odd higher-derivative
    dispersive perturbations as stable-admissible. Explicit higher time
    derivatives are treated as unstable because they change the evolution
    character of the PDE.
    """

    raw = str(name)
    base = _clean_candidate_name(raw)
    eq = str(equation or "").lower()
    prof = str(profile or "auto").lower()

    if prof == "conservative":
        if base.startswith(("dx(", "dy(")):
            return VNQCandidateAssessment(raw, "stable", "conservative flux-divergence perturbation")
        return VNQCandidateAssessment(raw, "unknown", "outside conservative flux-divergence profile")

    time_tokens = ("u_tt", "_tt", "dtt", "t2", "utt")
    if any(tok in base for tok in time_tokens):
        return VNQCandidateAssessment(raw, "unstable", "higher time derivative changes evolution order")

    if base.startswith(("dx(", "dy(")):
        return VNQCandidateAssessment(raw, "stable", "flux-divergence modified-equation term")

    elliptic_tokens = (
        "laplace",
        "u_xx-u_yy",
        "omega_xx-omega_yy",
        "dx(a*u_x)",
        "dy(a*u_y)",
        "u_x4",
        "u_y4",
        "u_xxxx",
        "u_yyyy",
        "omega_x4",
        "omega_y4",
    )
    if any(tok in base for tok in elliptic_tokens):
        return VNQCandidateAssessment(raw, "stable", "elliptic or higher-even spatial perturbation")

    dispersive_tokens = (
        "u_x3",
        "u_y3",
        "u_xxx",
        "u_yyy",
        "omega_x3",
        "omega_y3",
        "dx(a*u_x3)",
        "dy(a*u_y3)",
    )
    if any(tok in base for tok in dispersive_tokens):
        return VNQCandidateAssessment(raw, "stable", "odd higher spatial derivative is dispersive/neutral")

    advective_tokens = ("u_vel*omega_x", "v_vel*omega_y", "u*u_x", "u_x*u_xx")
    if any(tok in base for tok in advective_tokens):
        return VNQCandidateAssessment(raw, "stable", "advective or Hamiltonian perturbation treated as neutral")

    if eq in {"poisson", "darcy2d", "darcy"} and ("u_xx" in base or "u_yy" in base):
        return VNQCandidateAssessment(raw, "stable", "elliptic second-order spatial perturbation")
    if eq in {"heat", "burgers", "hjb", "navier_stokes2d"} and ("u_xx" in base or "u_yy" in base):
        return VNQCandidateAssessment(raw, "stable", "viscous/diffusive spatial perturbation")

    source_like = base in {"1", "u"} or ("*" in base and not any(tok in base for tok in ("u_x", "u_y", "omega_x", "omega_y")))
    if source_like:
        return VNQCandidateAssessment(raw, "unknown", "source-like term lacks a stability certificate")

    return VNQCandidateAssessment(raw, "unknown", "no symbolic stability certificate")


def _is_spectral_profile(profile: str) -> bool:
    return str(profile or "auto").lower() in {"auto", "spectral", "local_fourier", "von_neumann"}


def _wave_numbers(spatial_dim: int, modes: int) -> torch.Tensor:
    spatial_dim = max(1, int(spatial_dim))
    modes = max(1, int(modes))
    scale = 2.0 * math.pi
    if spatial_dim == 1:
        return scale * torch.arange(1, modes + 1, dtype=torch.float64).view(-1, 1)
    values = []
    for multi in product(range(-modes, modes + 1), repeat=spatial_dim):
        if any(v != 0 for v in multi):
            values.append(multi)
    return scale * torch.tensor(values, dtype=torch.float64)


def _derivative_symbol(k: torch.Tensor, order_x: int = 0, order_y: int = 0) -> torch.Tensor:
    kc = k.to(torch.complex128)
    out = torch.ones(k.shape[0], dtype=torch.complex128)
    if order_x:
        out = out * (1j * kc[:, 0]).pow(int(order_x))
    if order_y:
        ky = kc[:, 1] if k.shape[1] > 1 else torch.zeros_like(kc[:, 0])
        out = out * (1j * ky).pow(int(order_y))
    return out


def _inside_first_parentheses(base: str) -> str:
    start = base.find("(")
    end = base.rfind(")")
    if start < 0 or end <= start:
        return ""
    return base[start + 1:end]


def _linear_candidate_symbol(name: str, physics: ScalarPhysics, k: torch.Tensor) -> Tuple[Optional[torch.Tensor], str]:
    """Return the frozen-coefficient Fourier symbol of a generated candidate.

    The returned symbol is the symbol of the residual-side candidate term tau_j.
    For first-order-in-time PDEs the modified evolution is
    lambda_beta(k) = lambda_0(k) - sum_j beta_j sigma_j(k), because the residual
    is F + sum beta_j tau_j = 0. Nonlinear products that require a local
    Jacobian beyond the current frozen-coefficient support are intentionally
    returned as unknown.
    """

    base = _clean_candidate_name(name)
    time_tokens = ("u_tt", "_tt", "dtt", "t2", "utt", "omega_tt")
    if any(tok in base for tok in time_tokens):
        return None, "higher time derivative changes the temporal order"

    if "u_vel*omega_x-v_vel*omega_y" in base:
        return 1j * (k[:, 0].to(torch.complex128) - k[:, 1].to(torch.complex128)), "frozen advective vorticity symbol"
    if "omega_xx-omega_yy" in base or "u_xx-u_yy" in base:
        return _derivative_symbol(k, 2, 0) - _derivative_symbol(k, 0, 2), "anisotropic second-order symbol"
    if base.startswith("dx(a*u_x)-dy(a*u_y)"):
        return _derivative_symbol(k, 2, 0) - _derivative_symbol(k, 0, 2), "frozen Darcy anisotropic flux symbol"
    if base.startswith("dx(a*u_x3)"):
        return _derivative_symbol(k, 4, 0), "frozen Darcy fourth-order x flux symbol"
    if base.startswith("dy(a*u_y3)"):
        return _derivative_symbol(k, 0, 4), "frozen Darcy fourth-order y flux symbol"

    if base.startswith("dx("):
        inner = _inside_first_parentheses(base)
        if "*" in inner and not inner.startswith("a*"):
            return None, "nonlinear flux term requires a local Jacobian"
        if "u_x2" in inner or "u_xx" in inner or "omega_xx" in inner:
            return _derivative_symbol(k, 3, 0), "third-order x flux symbol"
        if "u_x" in inner or "omega_x" in inner:
            return _derivative_symbol(k, 2, 0), "second-order x flux symbol"
        if inner in {"u", "omega"} or inner.startswith("a*u"):
            return _derivative_symbol(k, 1, 0), "first-order x flux symbol"
        return None, "unsupported x-flux candidate"

    if base.startswith("dy("):
        inner = _inside_first_parentheses(base)
        if "*" in inner and not inner.startswith("a*"):
            return None, "nonlinear flux term requires a local Jacobian"
        if "u_y2" in inner or "u_yy" in inner or "omega_yy" in inner:
            return _derivative_symbol(k, 0, 3), "third-order y flux symbol"
        if "u_y" in inner or "omega_y" in inner:
            return _derivative_symbol(k, 0, 2), "second-order y flux symbol"
        if inner in {"u", "omega"} or inner.startswith("a*u"):
            return _derivative_symbol(k, 0, 1), "first-order y flux symbol"
        return None, "unsupported y-flux candidate"

    if "u_x4" in base or "u_xxxx" in base or "omega_x4" in base:
        return _derivative_symbol(k, 4, 0), "fourth-order x symbol"
    if "u_y4" in base or "u_yyyy" in base or "omega_y4" in base:
        return _derivative_symbol(k, 0, 4), "fourth-order y symbol"
    if "u_x3" in base or "u_xxx" in base or "omega_x3" in base:
        return _derivative_symbol(k, 3, 0), "third-order x symbol"
    if "u_y3" in base or "u_yyy" in base or "omega_y3" in base:
        return _derivative_symbol(k, 0, 3), "third-order y symbol"
    if "u_xx" in base or "u_x2" in base or "omega_xx" in base:
        return _derivative_symbol(k, 2, 0), "second-order x symbol"
    if "u_yy" in base or "u_y2" in base or "omega_yy" in base:
        return _derivative_symbol(k, 0, 2), "second-order y symbol"
    if "*" in base:
        return None, "nonlinear product requires a local Jacobian"
    return None, "no frozen-coefficient Fourier symbol is implemented"


def _evolution_base_symbol(physics: ScalarPhysics, k: torch.Tensor) -> Optional[torch.Tensor]:
    eq = str(getattr(physics, "name", "")).lower()
    kx2 = k[:, 0].pow(2)
    ky2 = k[:, 1].pow(2) if k.shape[1] > 1 else torch.zeros_like(kx2)
    if eq == "heat":
        return (-float(physics.cfg.kappa) * kx2).to(torch.complex128)
    if eq == "burgers":
        return (-float(physics.cfg.nu) * kx2).to(torch.complex128)
    if eq == "hjb":
        return (-float(physics.cfg.nu) * kx2).to(torch.complex128)
    if eq == "navier_stokes2d":
        return (-float(physics.cfg.nu) * (kx2 + ky2)).to(torch.complex128)
    return None


def _elliptic_base_symbol(physics: ScalarPhysics, k: torch.Tensor) -> Optional[torch.Tensor]:
    eq = str(getattr(physics, "name", "")).lower()
    kx2 = k[:, 0].pow(2)
    ky2 = k[:, 1].pow(2) if k.shape[1] > 1 else torch.zeros_like(kx2)
    if eq == "poisson":
        return (float(physics.cfg.kappa) * (kx2 + ky2)).to(torch.complex128)
    if eq == "darcy2d":
        a_min = max(1e-6, 1.0 - abs(float(physics.cfg.permeability_scale)))
        return (a_min * (kx2 + ky2)).to(torch.complex128)
    return None


def _symbolic_combination_certificate(
    physics: ScalarPhysics,
    candidate_names: Sequence[str],
    coefficients: torch.Tensor,
    config: VNQConfig,
) -> VNQStabilityCertificate:
    active = [i for i, b in enumerate(coefficients.detach().cpu().tolist()) if abs(float(b)) > float(config.coefficient_tol)]
    assessments = [
        classify_vnq_candidate(candidate_names[i], getattr(physics, "name", ""), config.stability_profile)
        for i in active
    ]
    unstable = [a.name for a in assessments if a.category == "unstable"]
    unknown = [a.name for a in assessments if a.category == "unknown"]
    if unstable:
        category = "unstable"
        margin = float("inf")
        reason = "symbolic fallback found unstable active candidate"
    elif unknown:
        category = "neutral"
        margin = 0.0
        reason = "symbolic fallback is inconclusive for active candidate"
    else:
        category = "stable"
        margin = -float(config.stability_tol)
        reason = "symbolic fallback found only stable-admissible active candidates"
    return VNQStabilityCertificate(
        category=category,
        margin=float(margin),
        reason=reason,
        candidate_names=tuple(candidate_names),
        coefficients=tuple(float(v) for v in coefficients.detach().cpu().tolist()),
        wave_modes=0,
        unknown_names=tuple(unknown),
        unstable_names=tuple(unstable),
    )


def certify_candidate_combination(
    physics: ScalarPhysics,
    candidate_names: Sequence[str],
    coefficients: torch.Tensor,
    config: VNQConfig,
) -> VNQStabilityCertificate:
    """Certify one fitted modified-equation candidate coefficient vector.

    Evolution equations use a sampled continuous-time von Neumann condition
    max_k Re lambda_beta(k) <= stability_tol. Stationary elliptic equations use
    the analogous frozen-coefficient coercivity condition min_k Re p_beta(k) >=
    stability_tol. Unknown but structured terms are neutral unless the known
    part is already unstable.
    """

    beta = torch.as_tensor(coefficients, dtype=torch.float64, device=torch.device("cpu")).view(-1)
    names = tuple(str(n) for n in candidate_names)
    if beta.numel() != len(names):
        raise ValueError(f"VNQ certificate coefficient/name mismatch: {beta.numel()} vs {len(names)}")
    if not _is_spectral_profile(config.stability_profile):
        return _symbolic_combination_certificate(physics, names, beta, config)
    if beta.numel() == 0:
        return VNQStabilityCertificate(
            category="stable",
            margin=-float(config.stability_tol),
            reason="spectral certificate has no candidate coefficients",
            candidate_names=names,
            coefficients=(),
            wave_modes=int(config.wave_modes),
        )
    if float(beta.abs().max().item()) > float(config.coefficient_bound):
        return VNQStabilityCertificate(
            category="unstable",
            margin=float("inf"),
            reason="spectral certificate rejected unbounded candidate coefficient",
            candidate_names=names,
            coefficients=tuple(float(v) for v in beta.tolist()),
            wave_modes=int(config.wave_modes),
        )

    k = _wave_numbers(getattr(physics, "spatial_dim", 1), int(config.wave_modes))
    active = [i for i, b in enumerate(beta.tolist()) if abs(float(b)) > float(config.coefficient_tol)]
    symbols: List[Tuple[int, torch.Tensor]] = []
    unknown: List[str] = []
    for idx in active:
        symbol, reason = _linear_candidate_symbol(names[idx], physics, k)
        if symbol is None:
            unknown.append(f"{names[idx]}: {reason}")
        else:
            symbols.append((idx, symbol))

    if getattr(physics, "has_time", False):
        lam = _evolution_base_symbol(physics, k)
        if lam is None:
            return VNQStabilityCertificate(
                category="neutral",
                margin=0.0,
                reason="spectral evolution certificate has no base symbol for this equation",
                candidate_names=names,
                coefficients=tuple(float(v) for v in beta.tolist()),
                wave_modes=int(config.wave_modes),
                unknown_names=tuple(names[i] for i in active),
            )
        for idx, sigma in symbols:
            lam = lam - float(beta[idx].item()) * sigma
        max_real = float(lam.real.max().item())
        if max_real > float(config.neutral_tol):
            category = "unstable"
            reason = "spectral evolution certificate found positive growth"
        elif unknown:
            category = "neutral"
            reason = "spectral evolution certificate is incomplete for nonlinear/unsupported terms"
        elif max_real <= float(config.stability_tol):
            category = "stable"
            reason = "spectral evolution certificate passed sampled von Neumann growth bound"
        else:
            category = "neutral"
            reason = "spectral evolution certificate is near the growth tolerance"
        return VNQStabilityCertificate(
            category=category,
            margin=max_real,
            reason=reason,
            candidate_names=names,
            coefficients=tuple(float(v) for v in beta.tolist()),
            wave_modes=int(config.wave_modes),
            max_real_eigenvalue=max_real,
            unknown_names=tuple(unknown),
        )

    symbol = _elliptic_base_symbol(physics, k)
    if symbol is None:
        return VNQStabilityCertificate(
            category="neutral",
            margin=0.0,
            reason="spectral elliptic certificate has no base symbol for this equation",
            candidate_names=names,
            coefficients=tuple(float(v) for v in beta.tolist()),
            wave_modes=int(config.wave_modes),
            unknown_names=tuple(names[i] for i in active),
        )
    for idx, sigma in symbols:
        symbol = symbol + float(beta[idx].item()) * sigma
    min_real = float(symbol.real.min().item())
    margin = float(config.stability_tol) - min_real
    if min_real < -float(config.neutral_tol):
        category = "unstable"
        reason = "spectral elliptic certificate found loss of coercivity"
    elif unknown:
        category = "neutral"
        reason = "spectral elliptic certificate is incomplete for nonlinear/unsupported terms"
    elif min_real >= float(config.stability_tol):
        category = "stable"
        reason = "spectral elliptic certificate passed sampled coercivity bound"
    else:
        category = "neutral"
        reason = "spectral elliptic certificate is near the coercivity tolerance"
    return VNQStabilityCertificate(
        category=category,
        margin=margin,
        reason=reason,
        candidate_names=names,
        coefficients=tuple(float(v) for v in beta.tolist()),
        wave_modes=int(config.wave_modes),
        min_elliptic_symbol=min_real,
        unknown_names=tuple(unknown),
    )


def _zero_residual_like(r: torch.Tensor) -> torch.Tensor:
    return torch.zeros_like(r)


def _vnq_generator(physics: ScalarPhysics, config: VNQConfig) -> PDECodebookGenerator:
    symmetry_profile = str(getattr(physics, "default_pcjc_symmetry_profile", "local_translation"))
    conservation_profile = str(getattr(physics, "default_pcjc_conservation_profile", "flux_divergence"))
    cfg = JetCodebookConfig(
        n_points=int(config.n_points),
        n_boundary=int(config.n_boundary),
        ridge=float(config.ridge),
        max_spatial_order_extra=int(config.max_spatial_order_extra),
        max_poly_degree=int(config.max_poly_degree),
        residual_dimension=getattr(physics, "residual_dimension", (1, 0, -1)),
        symmetry_profile=symmetry_profile,
        conservation_profile=conservation_profile,
    )
    return PDECodebookGenerator(physics, cfg)


def _select_columns(matrix: torch.Tensor, indices: Sequence[int]) -> torch.Tensor:
    if not indices:
        return matrix.new_empty(matrix.shape[0], 0)
    return matrix[:, list(indices)]


def _cat_columns(parts: Sequence[torch.Tensor]) -> torch.Tensor:
    nonempty = [p for p in parts if p.numel() > 0 and p.shape[1] > 0]
    if not nonempty:
        first = parts[0]
        return first.new_empty(first.shape[0], 0)
    return torch.cat(nonempty, dim=1)


def _component_from_coefficients(matrix: torch.Tensor, beta: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
    if matrix.numel() == 0 or matrix.shape[1] == 0 or beta.numel() == 0:
        return _zero_residual_like(r)
    return matrix.matmul(beta.view(-1, 1))


def _certified_stable_subset(
    physics: ScalarPhysics,
    candidate_names: Sequence[str],
    beta: torch.Tensor,
    active: Sequence[int],
    config: VNQConfig,
    full_certificate: VNQStabilityCertificate,
) -> Tuple[int, ...]:
    if not active:
        return ()
    if full_certificate.category == "stable":
        return tuple(int(i) for i in active)

    active = [int(i) for i in active]
    max_subset = max(0, int(config.max_subset_candidates))
    if len(active) <= max_subset:
        best_subset: Tuple[int, ...] = ()
        best_energy = -1.0
        for mask in range(1, 1 << len(active)):
            coeff = torch.zeros_like(beta)
            subset: List[int] = []
            energy = 0.0
            for bit, idx in enumerate(active):
                if mask & (1 << bit):
                    coeff[idx] = beta[idx]
                    subset.append(idx)
                    energy += float(beta[idx].pow(2).item())
            cert = certify_candidate_combination(physics, candidate_names, coeff, config)
            if cert.category == "stable" and (energy, len(subset)) > (best_energy, len(best_subset)):
                best_energy = energy
                best_subset = tuple(subset)
        return best_subset

    stable: List[int] = []
    coeff = torch.zeros_like(beta)
    singletons = []
    for idx in active:
        trial = torch.zeros_like(beta)
        trial[idx] = beta[idx]
        cert = certify_candidate_combination(physics, candidate_names, trial, config)
        priority = 0 if cert.category == "stable" else (1 if cert.category == "neutral" else 2)
        singletons.append((priority, -float(beta[idx].abs().item()), idx))
    for _, _, idx in sorted(singletons):
        trial = coeff.clone()
        trial[idx] = beta[idx]
        cert = certify_candidate_combination(physics, candidate_names, trial, config)
        if cert.category == "stable":
            coeff = trial
            stable.append(idx)
    return tuple(stable)


def _split_candidate_indices(
    physics: ScalarPhysics,
    candidate_names: Sequence[str],
    beta_c: torch.Tensor,
    config: VNQConfig,
) -> Dict[str, object]:
    beta_cpu = beta_c.detach().cpu().to(dtype=torch.float64).view(-1)
    active = [i for i, b in enumerate(beta_cpu.tolist()) if abs(float(b)) > float(config.coefficient_tol)]
    full_cert = certify_candidate_combination(physics, candidate_names, beta_cpu, config)
    stable_idx = list(_certified_stable_subset(physics, candidate_names, beta_cpu, active, config, full_cert))
    stable_set = set(stable_idx)
    neutral_idx: List[int] = []
    unstable_idx: List[int] = []
    singleton_certs: Dict[int, VNQStabilityCertificate] = {}

    for idx in active:
        if idx in stable_set:
            continue
        coeff = torch.zeros_like(beta_cpu)
        coeff[idx] = beta_cpu[idx]
        cert = certify_candidate_combination(physics, candidate_names, coeff, config)
        singleton_certs[idx] = cert
        if cert.category == "unstable":
            unstable_idx.append(idx)
        else:
            neutral_idx.append(idx)

    def coeff_for(indices: Sequence[int]) -> torch.Tensor:
        out = torch.zeros_like(beta_cpu)
        for idx in indices:
            out[idx] = beta_cpu[idx]
        return out

    return {
        "active_idx": active,
        "stable_idx": stable_idx,
        "neutral_idx": neutral_idx,
        "unstable_idx": unstable_idx,
        "full_certificate": full_cert,
        "stable_certificate": certify_candidate_combination(physics, candidate_names, coeff_for(stable_idx), config),
        "neutral_certificate": certify_candidate_combination(physics, candidate_names, coeff_for(neutral_idx), config),
        "unstable_certificate": certify_candidate_combination(physics, candidate_names, coeff_for(unstable_idx), config),
        "singleton_certificates": singleton_certs,
    }


@torch.enable_grad()
def vnq_decompose_residual(model: nn.Module, physics: ScalarPhysics, device: torch.device,
                           config: VNQConfig, xt: Optional[torch.Tensor] = None) -> Dict[str, object]:
    """Decompose the residual into allowed, stable, neutral, unstable, and perpendicular components."""

    model.eval()
    generator = _vnq_generator(physics, config)
    xt = physics.pcjc_sample_interior(int(config.n_points), device) if xt is None else xt
    info = generator.decompose_residual(model, xt)
    A = info["A"]
    C = info["C"]
    r = info["r"]
    candidate_names = list(info["C_names"])
    AC = _cat_columns([A, C])
    _, beta_AC = generator.projection(AC, r)
    a_dim = int(A.shape[1]) if A.numel() else 0
    c_dim = int(C.shape[1]) if C.numel() else 0
    beta_A_joint = beta_AC[:a_dim] if a_dim else torch.empty(0, device=r.device, dtype=r.dtype)
    beta_C = beta_AC[a_dim:a_dim + c_dim] if c_dim else torch.empty(0, device=r.device, dtype=r.dtype)

    split = _split_candidate_indices(physics, candidate_names, beta_C, config)
    stable_idx = list(split["stable_idx"])
    neutral_idx = list(split["neutral_idx"])
    unstable_idx = list(split["unstable_idx"])
    unknown_idx = [
        i for i in neutral_idx
        if i in split["singleton_certificates"]
        and split["singleton_certificates"][i].unknown_names
    ]

    stable_mask = torch.zeros_like(beta_C)
    neutral_mask = torch.zeros_like(beta_C)
    unstable_mask = torch.zeros_like(beta_C)
    if stable_idx:
        stable_mask[torch.tensor(stable_idx, device=beta_C.device)] = 1.0
    if neutral_idx:
        neutral_mask[torch.tensor(neutral_idx, device=beta_C.device)] = 1.0
    if unstable_idx:
        unstable_mask[torch.tensor(unstable_idx, device=beta_C.device)] = 1.0

    C_stable = _select_columns(C, stable_idx)
    C_neutral = _select_columns(C, neutral_idx)
    C_unstable = _select_columns(C, unstable_idx)
    r_A = _component_from_coefficients(A, beta_A_joint, r)
    r_stable = _component_from_coefficients(C, beta_C * stable_mask, r)
    r_neutral = _component_from_coefficients(C, beta_C * neutral_mask, r)
    r_unstable = _component_from_coefficients(C, beta_C * unstable_mask, r)
    r_perp = r - r_A - r_stable - r_neutral - r_unstable

    return {
        "r": r,
        "A": A,
        "C": C,
        "AC": AC,
        "C_stable": C_stable,
        "C_neutral": C_neutral,
        "C_unstable": C_unstable,
        "r_A": r_A,
        "r_stable": r_stable,
        "r_neutral": r_neutral,
        "r_unstable": r_unstable,
        "r_perp": r_perp,
        "beta_A": beta_A_joint,
        "beta_AC": beta_AC,
        "beta_C": beta_C,
        "beta_stable": beta_C * stable_mask,
        "beta_neutral": beta_C * neutral_mask,
        "beta_unstable": beta_C * unstable_mask,
        "A_names": info["A_names"],
        "C_names": candidate_names,
        "stable_names": [candidate_names[i] for i in stable_idx],
        "neutral_names": [candidate_names[i] for i in neutral_idx],
        "unstable_names": [candidate_names[i] for i in unstable_idx],
        "unknown_names": [candidate_names[i] for i in unknown_idx],
        "active_names": [candidate_names[i] for i in split["active_idx"]],
        "full_certificate": split["full_certificate"],
        "stable_certificate": split["stable_certificate"],
        "neutral_certificate": split["neutral_certificate"],
        "unstable_certificate": split["unstable_certificate"],
        "singleton_certificates": split["singleton_certificates"],
        "filter_report": info["filter_report"],
        "generator": generator,
    }


def _weighted_component(value: torch.Tensor, weight: float, normalize: bool, n: Optional[int] = None) -> torch.Tensor:
    flat = value.reshape(-1)
    out = math.sqrt(max(float(weight), 0.0)) * flat
    if normalize:
        denom = math.sqrt(max(1, flat.numel() if n is None else int(n)))
        out = out / denom
    return out


@torch.enable_grad()
def vnq_signature_components(model: nn.Module, physics: ScalarPhysics, device: torch.device,
                             config: VNQConfig, xt: Optional[torch.Tensor] = None,
                             boundary: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
    info = vnq_decompose_residual(model, physics, device, config, xt=xt)
    n = max(1, info["r"].numel())
    components: Dict[str, torch.Tensor] = {
        "allowed": _weighted_component(info["r_A"], config.allowed_w, config.normalize_signature, n),
        "stable": _weighted_component(info["r_stable"], config.stable_w, config.normalize_signature, n),
        "neutral": _weighted_component(info["r_neutral"], config.neutral_w, config.normalize_signature, n),
        "unstable": _weighted_component(info["r_unstable"], config.unstable_w, config.normalize_signature, n),
        "perp": _weighted_component(info["r_perp"], config.perp_w, config.normalize_signature, n),
    }
    if bool(config.include_boundary) and float(config.boundary_w) > 0.0:
        generator = info["generator"]
        b = generator.boundary_vector(model, device, int(config.n_boundary), boundary=boundary)
        components["boundary"] = _weighted_component(b, config.boundary_w, config.normalize_signature)
    elif bool(config.include_boundary):
        sample = info["r"].new_zeros(0)
        components["boundary"] = sample
    return components


def vnq_signature_vector(model: nn.Module, physics: ScalarPhysics, device: torch.device,
                         config: VNQConfig, xt: Optional[torch.Tensor] = None,
                         boundary: Optional[torch.Tensor] = None) -> torch.Tensor:
    components = vnq_signature_components(model, physics, device, config, xt=xt, boundary=boundary)
    values = [value.reshape(-1) for value in components.values() if value.numel() > 0]
    if not values:
        raise ValueError("VNQ stability signature vector is empty")
    return torch.cat(values, dim=0)


@torch.enable_grad()
def vnq_signature_metrics(model: nn.Module, physics: ScalarPhysics, device: torch.device,
                          config: VNQConfig) -> Dict[str, float]:
    components = vnq_signature_components(model, physics, device, config)
    info = vnq_decompose_residual(model, physics, device, config)
    out: Dict[str, float] = {}
    total = 0.0
    total_dim = 0
    for name, value in components.items():
        flat = value.reshape(-1)
        defect = float(flat.pow(2).sum().detach().item()) if flat.numel() else 0.0
        out[f"vnq_{name}_defect"] = defect
        out[f"vnq_{name}_dim"] = float(flat.numel())
        total += defect
        total_dim += int(flat.numel())
    out["vnq_stability_defect"] = float(total)
    out["vnq_stability_signature_dim"] = float(total_dim)
    out["vnq_allowed_candidate_count"] = float(info["A"].shape[1])
    out["vnq_active_candidate_count"] = float(len(info["active_names"]))
    out["vnq_total_candidate_count"] = float(len(info["C_names"]))
    out["vnq_stable_candidate_count"] = float(len(info["stable_names"]))
    out["vnq_neutral_candidate_count"] = float(len(info["neutral_names"]))
    out["vnq_unstable_candidate_count"] = float(len(info["unstable_names"]))
    out["vnq_unknown_candidate_count"] = float(len(info["unknown_names"]))
    total_candidates = max(1, len(info["C_names"]))
    out["vnq_stable_candidate_fraction"] = float(len(info["stable_names"]) / total_candidates)
    for label in ("full", "stable", "neutral", "unstable"):
        cert = info.get(f"{label}_certificate")
        if isinstance(cert, VNQStabilityCertificate):
            out[f"vnq_{label}_stability_margin"] = float(cert.margin)
            out[f"vnq_{label}_max_real_eigenvalue"] = float(cert.max_real_eigenvalue)
            out[f"vnq_{label}_min_elliptic_symbol"] = float(cert.min_elliptic_symbol)
            out[f"vnq_{label}_certificate_stable"] = 1.0 if cert.category == "stable" else 0.0
            out[f"vnq_{label}_certificate_neutral"] = 1.0 if cert.category == "neutral" else 0.0
            out[f"vnq_{label}_certificate_unstable"] = 1.0 if cert.category == "unstable" else 0.0
    out["vnq_wave_modes"] = float(config.wave_modes)
    out["vnq_spectral_certificate"] = 1.0 if _is_spectral_profile(config.stability_profile) else 0.0
    return out


def _weighted_vnqcalib_loss(raw: Dict[str, torch.Tensor], scales: Optional[Dict[str, torch.Tensor]],
                            config: VNQConfig) -> torch.Tensor:
    output = raw["output"]
    signature = raw["signature"]
    if scales is not None:
        output = output / scales["output"].clamp_min(1e-8)
        signature = signature / scales["signature"].clamp_min(1e-8)
    return (
        float(config.lambda_out) * output
        + float(config.lambda_signature) * signature
        + float(config.lambda_clip) * raw["clip"]
    )


def calibrate_vnq_ranges(fp_model: nn.Module, q_model: ChannelQuantMLP, physics: ScalarPhysics,
                         device: torch.device, config: VNQConfig) -> Dict[str, float]:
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
        signature_vec = vnq_signature_vector(q_model, physics, device, config)
        signature_loss = signature_vec.pow(2).sum()
        raw = {
            "output": output_loss,
            "signature": signature_loss,
            "clip": q_model.alpha_regularization(),
        }
        if step == 1 and bool(config.normalize_calibration_losses):
            scales = {
                "output": output_loss.detach().abs().clamp_min(1e-8),
                "signature": signature_loss.detach().abs().clamp_min(1e-8),
            }
        loss = _weighted_vnqcalib_loss(raw, scales, config)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        last_raw = raw
        if step % max(1, int(config.calib_steps) // 5) == 0:
            print(
                f"[VNQ StabilityCalib] {step:05d} loss={loss.item():.3e} "
                f"output={output_loss.item():.3e} signature={signature_loss.item():.3e}",
                flush=True,
            )

    q_model.eval()
    q_model.set_quant_trainable(False)
    return {
        "vnq_final_output_calib_loss": float(last_raw.get("output", torch.tensor(0.0)).detach().item()),
        "vnq_final_signature_calib_loss": float(last_raw.get("signature", torch.tensor(0.0)).detach().item()),
    }


def _estimate_vnq_sensitivity(
    fp_model: nn.Module,
    physics: ScalarPhysics,
    device: torch.device,
    config: VNQConfig,
) -> Dict[str, object]:
    fixed_xt = physics.pcjc_sample_interior(int(config.n_points), device).detach()
    fixed_boundary = physics.pcjc_sample_boundary(int(config.n_boundary), device).detach()
    return estimate_channel_sensitivity_and_directions(
        fp_model,
        signal_fn=lambda: vnq_signature_vector(
            fp_model,
            physics,
            device,
            config,
            xt=fixed_xt,
            boundary=fixed_boundary,
        ),
        hutchinson_samples=int(config.hutchinson_samples),
        lowrank_rank=int(config.lowrank_rank),
        normalize_channel_sens=True,
        reuse_signal_graph=True,
    )


def _channel_noise_table_with_alphas(
    fp_model: nn.Module,
    bit_choices: Sequence[int],
    alpha_by_layer: Sequence[torch.Tensor],
) -> List[torch.Tensor]:
    tables: List[torch.Tensor] = []
    choices = [int(b) for b in bit_choices]
    for layer_idx, layer in enumerate(get_fp_linear_layers(fp_model)):
        w = layer.weight.detach()
        alpha = alpha_by_layer[layer_idx].to(device=w.device, dtype=w.dtype).view(-1).clamp_min(1e-6)
        rows = [
            [row_quant_mse(w[channel], bits, alpha[channel]) for bits in choices]
            for channel in range(w.shape[0])
        ]
        tables.append(torch.tensor(rows, dtype=torch.float32))
    return tables


def _allocate_vnq_bits_and_alphas(
    fp_model: nn.Module,
    sensitivity: Dict[str, object],
    bit_choices: Sequence[int],
    alpha_grid: Sequence[float],
    config: VNQConfig,
    device: torch.device,
    base_alpha_by_layer: Optional[Sequence[torch.Tensor]] = None,
) -> Tuple[Dict[str, object], List[torch.Tensor]]:
    noise_tables = (
        channel_noise_table(fp_model, bit_choices)
        if base_alpha_by_layer is None
        else _channel_noise_table_with_alphas(fp_model, bit_choices, base_alpha_by_layer)
    )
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
        base_alpha_by_layer=base_alpha_by_layer,
    )
    return allocation, alpha_by_layer


def _alpha_by_layer_from_quant_model(
    q_model: ChannelQuantMLP,
    fallback_alpha_by_layer: Sequence[torch.Tensor],
) -> List[torch.Tensor]:
    quant_layers = iter(q_model.quant_layers())
    out: List[torch.Tensor] = []
    for idx in range(q_model.n_linear):
        should_quantize = True
        if idx == 0 and not q_model.quantize_first:
            should_quantize = False
        if idx == q_model.n_linear - 1 and not q_model.quantize_last:
            should_quantize = False
        if should_quantize:
            out.append(next(quant_layers).alpha().detach().cpu().clone())
        else:
            out.append(fallback_alpha_by_layer[idx].detach().cpu().clone())
    return out


def _bits_equal(a: Optional[Sequence[Sequence[int]]], b: Sequence[Sequence[int]]) -> bool:
    if a is None:
        return False
    return [[int(v) for v in row] for row in a] == [[int(v) for v in row] for row in b]


def _bit_change_count(a: Optional[Sequence[Sequence[int]]], b: Sequence[Sequence[int]]) -> int:
    if a is None:
        return sum(len(row) for row in b)
    count = 0
    for prev_row, cur_row in zip(a, b):
        count += sum(1 for prev, cur in zip(prev_row, cur_row) if int(prev) != int(cur))
    return count


def _max_relative_alpha_delta(
    prev: Optional[Sequence[torch.Tensor]],
    cur: Sequence[torch.Tensor],
) -> float:
    if prev is None:
        return float("inf")
    max_delta = 0.0
    for prev_layer, cur_layer in zip(prev, cur):
        prev_t = prev_layer.detach().cpu().float()
        cur_t = cur_layer.detach().cpu().float()
        denom = prev_t.abs().clamp_min(1e-8)
        delta = ((cur_t - prev_t).abs() / denom).max().item() if cur_t.numel() else 0.0
        max_delta = max(max_delta, float(delta))
    return max_delta


def _vnq_final_metrics(
    q_model: ChannelQuantMLP,
    physics: ScalarPhysics,
    device: torch.device,
    config: VNQConfig,
    allocation: Dict[str, object],
    setup_time: float,
    calib_time: float,
    calib_stats: Dict[str, float],
) -> Dict[str, float]:
    metrics = vnq_signature_metrics(q_model, physics, device, config)
    metrics.update(calib_stats)
    metrics.update({
        "vnq_ptq_only": 1.0,
        "vnq_target_avg_bits": float(config.target_avg_bits),
        "vnq_effective_avg_weight_bits": float(q_model.avg_bits()),
        "vnq_hutchinson_samples": float(config.hutchinson_samples),
        "vnq_lowrank_rank": float(config.lowrank_rank),
        "vnq_lambda_out": float(config.lambda_out),
        "vnq_lambda_signature": float(config.lambda_signature),
        "vnq_lambda_clip": float(config.lambda_clip),
        "vnq_allowed_w": float(config.allowed_w),
        "vnq_stable_w": float(config.stable_w),
        "vnq_neutral_w": float(config.neutral_w),
        "vnq_unstable_w": float(config.unstable_w),
        "vnq_perp_w": float(config.perp_w),
        "vnq_boundary_w": float(config.boundary_w),
        "vnq_wave_modes": float(config.wave_modes),
        "vnq_stability_tol": float(config.stability_tol),
        "vnq_neutral_tol": float(config.neutral_tol),
        "vnq_coefficient_tol": float(config.coefficient_tol),
        "vnq_max_subset_candidates": float(config.max_subset_candidates),
        "vnq_setup_time_sec": float(setup_time),
        "vnq_calibration_time_sec": float(calib_time),
        "vnq_weighted_distortion": float(allocation["weighted_distortion"]),
        "vnq_first_layer_quantized": float(config.quantize_first),
        "vnq_last_layer_quantized": float(config.quantize_last),
    })
    return metrics


def build_vnq_model(fp_model: nn.Module, physics: ScalarPhysics, device: torch.device,
                    config: VNQConfig) -> Tuple[ChannelQuantMLP, Dict[str, float]]:
    """Build a VNQ PTQ model from a frozen FP32 teacher."""

    fp_model.eval()
    freeze_module(fp_model)
    bit_choices = [int(b) for b in config.bit_choices]
    alpha_grid = [float(a) for a in config.alpha_grid]

    setup_start = sync_time(device)
    sensitivity = _estimate_vnq_sensitivity(fp_model, physics, device, config)
    allocation, alpha_by_layer = _allocate_vnq_bits_and_alphas(
        fp_model,
        sensitivity,
        bit_choices,
        alpha_grid,
        config,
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
    calib_stats = calibrate_vnq_ranges(fp_model, q_model, physics, device, config)
    calib_time = elapsed_since(calib_start, device)

    metrics = _vnq_final_metrics(q_model, physics, device, config, allocation, setup_time, calib_time, calib_stats)
    return q_model, metrics


def build_alternating_vnq_model(fp_model: nn.Module, physics: ScalarPhysics, device: torch.device,
                                config: VNQConfig) -> Tuple[ChannelQuantMLP, Dict[str, float]]:
    """Build Alter-VNQ by alternating bit allocation and alpha optimization."""

    fp_model.eval()
    freeze_module(fp_model)
    bit_choices = [int(b) for b in config.bit_choices]
    alpha_grid = [float(a) for a in config.alpha_grid]
    rounds_requested = max(1, int(config.alternating_rounds))
    alpha_tol = max(0.0, float(config.alternating_alpha_tol))

    setup_start = sync_time(device)
    sensitivity = _estimate_vnq_sensitivity(fp_model, physics, device, config)
    total_setup_time = elapsed_since(setup_start, device)
    total_calib_time = 0.0

    previous_bits: Optional[List[List[int]]] = None
    previous_alpha: Optional[List[torch.Tensor]] = None
    base_alpha_by_layer: Optional[List[torch.Tensor]] = None
    q_model: Optional[ChannelQuantMLP] = None
    allocation: Dict[str, object] = {}
    calib_stats: Dict[str, float] = {}
    final_alpha_delta = float("inf")
    final_bit_changes = 0
    converged = False
    completed_rounds = 0

    for round_idx in range(1, rounds_requested + 1):
        round_setup_start = sync_time(device)
        allocation, alpha_by_layer = _allocate_vnq_bits_and_alphas(
            fp_model,
            sensitivity,
            bit_choices,
            alpha_grid,
            config,
            device,
            base_alpha_by_layer=base_alpha_by_layer,
        )
        total_setup_time += elapsed_since(round_setup_start, device)

        bits_by_layer = allocation["bits_by_layer"]
        q_model = ChannelQuantMLP(
            fp_model,
            bits_by_layer,
            alpha_by_layer,
            quantize_first=bool(config.quantize_first),
            quantize_last=bool(config.quantize_last),
        ).to(device)

        calib_start = sync_time(device)
        calib_stats = calibrate_vnq_ranges(fp_model, q_model, physics, device, config)
        total_calib_time += elapsed_since(calib_start, device)

        calibrated_alpha = _alpha_by_layer_from_quant_model(q_model, alpha_by_layer)
        final_alpha_delta = _max_relative_alpha_delta(previous_alpha, calibrated_alpha)
        final_bit_changes = _bit_change_count(previous_bits, bits_by_layer)
        completed_rounds = round_idx

        bits_converged = _bits_equal(previous_bits, bits_by_layer)
        alpha_converged = final_alpha_delta <= alpha_tol
        if bool(config.alternating_until_converged) and previous_bits is not None and bits_converged and alpha_converged:
            converged = True
            break

        previous_bits = [[int(v) for v in row] for row in bits_by_layer]
        previous_alpha = calibrated_alpha
        base_alpha_by_layer = calibrated_alpha

    if q_model is None:
        raise RuntimeError("Alter-VNQ did not build a quantized model")

    metrics = _vnq_final_metrics(
        q_model,
        physics,
        device,
        config,
        allocation,
        total_setup_time,
        total_calib_time,
        calib_stats,
    )
    metrics.update({
        "vnq_alternating": 1.0,
        "vnq_alternating_rounds_requested": float(rounds_requested),
        "vnq_alternating_rounds_completed": float(completed_rounds),
        "vnq_alternating_until_converged": 1.0 if bool(config.alternating_until_converged) else 0.0,
        "vnq_alternating_converged": 1.0 if converged else 0.0,
        "vnq_alternating_alpha_tol": float(alpha_tol),
        "vnq_alternating_final_alpha_delta": float(final_alpha_delta),
        "vnq_alternating_final_bit_changes": float(final_bit_changes),
    })
    return q_model, metrics
