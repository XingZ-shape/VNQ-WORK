"""Independent float64 numerical diagnostics for the E0--E3 pilot.

Arrays representing fields always have shape ``(Nt, Nx)``.  The periodic
spatial interval is [0, 1), and all Fourier coefficients use the ``fft / Nx``
convention.  This module does not import torch or accept a neural network.
The heat task here is the runbook's periodic, two-mode task, not the legacy
Dirichlet heat benchmark in :mod:`pcjc_exp.physics`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
import time
from typing import Any

import numpy as np


BASE_COEFFICIENTS = {
    "heat": {"a": 0.0, "nu": 0.01, "c1": 0.0, "c3": 0.0},
    "burgers": {"a": 1.0, "nu": 0.02, "c1": 0.0, "c3": 0.0},
}
COEFFICIENT_UNITS = {"a": "L/(U*T)", "nu": "L^2/T", "c1": "L/T", "c3": "L^3/T"}


def _json_safe(value: Any) -> Any:
    """Convert diagnostics to strict JSON values; undefined numbers are null."""
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, (tuple, list)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    return value


def _base(pde: str) -> dict[str, float]:
    if pde not in BASE_COEFFICIENTS:
        raise ValueError(f"Unknown pilot PDE: {pde!r}")
    return dict(BASE_COEFFICIENTS[pde])


def _grid(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 1 or x.size < 8 or not np.isfinite(x).all():
        raise ValueError("x must be a finite one-dimensional periodic grid with Nx >= 8")
    expected = np.arange(x.size, dtype=np.float64) / x.size
    if not np.allclose(x, expected, rtol=0.0, atol=2e-13):
        raise ValueError("x must be uniform on [0,1), with endpoint=False and no duplicate endpoint")
    return x


def _times(t: np.ndarray) -> np.ndarray:
    t = np.asarray(t, dtype=np.float64)
    if t.ndim != 1 or t.size == 0 or not np.isfinite(t).all():
        raise ValueError("times must be a finite nonempty one-dimensional array")
    if np.any(np.diff(t) <= 0):
        raise ValueError("times must be strictly increasing")
    return t


def _array(fields: Mapping[str, np.ndarray], name: str, shape: tuple[int, int]) -> np.ndarray:
    result = np.asarray(fields[name], dtype=np.float64)
    if result.shape != shape:
        raise ValueError(f"{name} must have shape {shape}, got {result.shape}")
    if not np.isfinite(result).all():
        raise ValueError(f"{name} contains nonfinite values")
    return result


def exact_fields(pde: str, x: np.ndarray, t: np.ndarray) -> dict[str, np.ndarray]:
    """Return the analytic solution, derivatives, and the immutable original f0.

    For Burgers, f0 is *always* manufactured with a0=1 and nu0=.02.
    There is deliberately no effective-coefficient argument to this function.
    """
    base = _base(pde)
    x, t = _grid(x), _times(t)
    k = 2.0 * np.pi
    theta = k * x[None, :]
    if pde == "heat":
        first = np.exp(-base["nu"] * k**2 * t[:, None])
        second = 0.5 * np.exp(-base["nu"] * (2 * k)**2 * t[:, None])
        first_t = -base["nu"] * k**2 * first
        second_t = -base["nu"] * (2 * k)**2 * second
    else:
        first = np.exp(-t[:, None])
        second = 0.25 * np.exp(-0.5 * t[:, None])
        first_t, second_t = -first, -0.5 * second
    u = first * np.sin(theta) + second * np.cos(2 * theta)
    ut = first_t * np.sin(theta) + second_t * np.cos(2 * theta)
    ux = k * first * np.cos(theta) - 2 * k * second * np.sin(2 * theta)
    uxx = -k**2 * first * np.sin(theta) - (2 * k)**2 * second * np.cos(2 * theta)
    uxxx = -k**3 * first * np.cos(theta) + (2 * k)**3 * second * np.sin(2 * theta)
    forcing = np.zeros_like(u) if pde == "heat" else ut + u * ux - 0.02 * uxx
    return {"u": u, "ut": ut, "ux": ux, "uxx": uxx, "uxxx": uxxx, "forcing": forcing}


def _cumtrapz(values: np.ndarray, t: np.ndarray) -> np.ndarray:
    result = np.zeros_like(values, dtype=np.float64)
    if t.size > 1:
        result[1:] = np.cumsum(0.5 * np.diff(t) * (values[:-1] + values[1:]))
    return result


def _modal(u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = u.shape[-1]
    coefficients = np.fft.rfft(u, axis=-1) / n
    weights = np.full(coefficients.shape[-1], 2.0)
    weights[0] = 1.0
    if n % 2 == 0:
        weights[-1] = 1.0
    energy = 0.5 * weights * np.abs(coefficients)**2
    return coefficients, energy


def physical_metrics(
    pde: str,
    fields: Mapping[str, np.ndarray],
    teacher_u: np.ndarray | None = None,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Compute physical observables using the original PDE and periodic quadrature.

    Normalized residual MSE divides by mean(ut^2 + (a*u*ux)^2 +
    (nu*uxx)^2 + f0^2).  Energy is .5*integral(u^2), including in the
    one-sided spectrum.  Initial absolute errors are preserved separately
    from balance defects that necessarily vanish at their starting time.
    """
    base = _base(pde)
    x, t = _grid(fields["x"]), _times(fields["t"])
    shape = (t.size, x.size)
    u, ut, ux, uxx = (_array(fields, name, shape) for name in ("u", "ut", "ux", "uxx"))
    reference = exact_fields(pde, x, t)
    exact = _array(fields, "exact", shape) if "exact" in fields else reference["u"]
    # Canonical f0 cannot be changed by a fitted coefficient or a caller's array.
    forcing = reference["forcing"]
    forcing_gap = 0.0
    if "forcing" in fields:
        forcing_gap = float(np.max(np.abs(_array(fields, "forcing", shape) - forcing)))
    residual = ut + base["a"] * u * ux - base["nu"] * uxx - forcing
    denominator = float(np.mean(ut**2 + (base["a"] * u * ux)**2 + (base["nu"] * uxx)**2 + forcing**2))
    mass, mass_exact = u.mean(axis=1), exact.mean(axis=1)
    energy, energy_exact = 0.5 * (u**2).mean(axis=1), 0.5 * (exact**2).mean(axis=1)
    forcing_mass = forcing.mean(axis=1)
    dissipation = base["nu"] * (ux**2).mean(axis=1)
    forcing_work = (u * forcing).mean(axis=1)
    accumulated_mass = _cumtrapz(forcing_mass, t)
    accumulated_dissipation = _cumtrapz(dissipation, t)
    accumulated_work = _cumtrapz(forcing_work, t)
    mass_defect = mass - mass[0] - accumulated_mass
    energy_defect = energy - energy[0] + accumulated_dissipation - accumulated_work
    coefficients, modal_energy = _modal(u)
    exact_coefficients, exact_modal_energy = _modal(exact)
    parseval_defect = modal_energy.sum(axis=1) - energy
    trajectories = {
        "t": t.copy(), "mass": mass, "mass_exact": mass_exact,
        "energy": energy, "energy_exact": energy_exact,
        "mass_balance_defect": mass_defect, "energy_balance_defect": energy_defect,
        "forcing_mass_rate": forcing_mass, "dissipation_rate": dissipation,
        "forcing_work_rate": forcing_work,
        "cumulative_forcing_mass": accumulated_mass,
        "cumulative_dissipation": accumulated_dissipation,
        "cumulative_forcing_work": accumulated_work,
        "modal_coefficients": coefficients, "modal_energy": modal_energy,
        "exact_modal_coefficients": exact_coefficients, "exact_modal_energy": exact_modal_energy,
        "mode_numbers": np.arange(coefficients.shape[-1]),
        "wavenumbers": 2.0 * np.pi * np.arange(coefficients.shape[-1]),
        "parseval_defect": parseval_defect,
        "mse_to_exact_time": ((u - exact)**2).mean(axis=1),
        "pde_residual_mse_time": (residual**2).mean(axis=1),
    }
    mse = float(np.mean((u - exact)**2))
    reference_norm = float(np.linalg.norm(exact))
    metrics: dict[str, Any] = {
        "mse_to_exact": mse,
        "rel_l2_to_exact": float(np.linalg.norm(u - exact) / reference_norm) if reference_norm else None,
        "mse_to_teacher": None,
        "pde_residual_mse": float(np.mean(residual**2)),
        "pde_residual_max_abs": float(np.max(np.abs(residual))),
        "normalized_pde_residual_mse": float(np.mean(residual**2) / denominator) if denominator > 1e-30 else None,
        "pde_residual_normalization_denominator": denominator,
        "forcing_consistency_max_abs": forcing_gap,
        "exact_consistency_max_abs": float(np.max(np.abs(exact - reference["u"]))),
        "initial_mse_to_exact": float(np.mean((u[0] - exact[0])**2)),
        "initial_mass_error_abs": float(abs(mass[0] - mass_exact[0])),
        "initial_energy_error_abs": float(abs(energy[0] - energy_exact[0])),
        "mass_trajectory_mse": float(np.mean((mass - mass_exact)**2)),
        "energy_trajectory_mse": float(np.mean((energy - energy_exact)**2)),
        "max_mass_error_abs": float(np.max(np.abs(mass - mass_exact))),
        "max_energy_error_abs": float(np.max(np.abs(energy - energy_exact))),
        "max_mass_drift_abs": float(np.max(np.abs(mass - mass[0]))),
        "max_energy_drift_abs": float(np.max(np.abs(energy - energy[0]))),
        "mass_balance_defect_max_abs": float(np.max(np.abs(mass_defect))),
        "mass_balance_defect_mse": float(np.mean(mass_defect**2)),
        "energy_balance_defect_max_abs": float(np.max(np.abs(energy_defect))),
        "energy_balance_defect_mse": float(np.mean(energy_defect**2)),
        "parseval_max_abs_error": float(np.max(np.abs(parseval_defect))),
        "spectral_energy_error": float(np.mean(np.abs(modal_energy - exact_modal_energy))),
        "fft_normalization": "rfft(u)/Nx; one-sided energy=.5*weights*abs(coefficients)^2; weights=2 except DC and even-N Nyquist",
        "spatial_quadrature": "periodic rectangular rule on [0,1), dx=1/Nx",
        "temporal_quadrature": "cumulative trapezoidal rule at saved times",
    }
    if teacher_u is not None:
        teacher = np.asarray(teacher_u, dtype=np.float64)
        if teacher.shape != shape or not np.isfinite(teacher).all():
            raise ValueError("teacher_u must be finite and have the same shape as u")
        error = ((u - teacher)**2).mean(axis=1)
        trajectories["mse_to_teacher_time"] = error
        metrics["mse_to_teacher"] = float(error.mean())
    if "u_fp32" in fields:
        inference_u = _array(fields, "u_fp32", shape)
        inference_error = ((inference_u - exact)**2).mean(axis=1)
        trajectories["fp32_inference_mse_to_exact_time"] = inference_error
        metrics["fp32_inference_mse_to_exact"] = float(inference_error.mean())
        metrics["fp32_inference_rel_l2_to_exact"] = (
            float(np.linalg.norm(inference_u - exact) / reference_norm) if reference_norm else None
        )
        metrics["fp32_inference_mse_to_float64_diagnostic"] = float(np.mean((inference_u - u)**2))
    return _json_safe(metrics), trajectories


def _split_masks(t: np.ndarray) -> dict[str, np.ndarray]:
    tolerance = 64.0 * np.finfo(np.float64).eps * max(1.0, float(np.max(np.abs(t))))
    masks = {
        "train": t <= 0.4 + tolerance,
        "validation": (t > 0.4 + tolerance) & (t <= 0.6 + tolerance),
        "test": t > 0.6 + tolerance,
    }
    if not all(mask.any() for mask in masks.values()):
        raise ValueError("Identification needs nonempty [0,.4], (.4,.6], and (.6,1] time sets")
    if t[0] < -tolerance or t[-1] > 1.0 + tolerance:
        raise ValueError("The pilot identification time domain is [0,1]")
    return masks


def _split_mse(residual: np.ndarray, masks: Mapping[str, np.ndarray]) -> dict[str, float]:
    return {name: float(np.mean(residual[mask]**2)) for name, mask in masks.items()}


def identify(
    pde: str,
    fields: Mapping[str, np.ndarray],
    rhos: Sequence[float] = (1e-7, 1e-5, 1e-3),
) -> dict[str, Any]:
    """Fit the frozen H0/H1/H2 libraries with training-only RMS scaling.

    The ridge objective is mean((r0 - (Phi/train_RMS)*z)^2) + rho*||z||^2.
    Physical coefficients are beta=z/train_RMS.  No columns or targets are
    demeaned.  Validation residual MSE selects rho; exact ties favor the
    smaller rho.  Test data never select coefficients, scaling, or rho.
    """
    base = _base(pde)
    x, t = _grid(fields["x"]), _times(fields["t"])
    shape = (t.size, x.size)
    u, ut, ux, uxx, uxxx = (_array(fields, key, shape) for key in ("u", "ut", "ux", "uxx", "uxxx"))
    forcing = exact_fields(pde, x, t)["forcing"]
    r0 = ut + base["a"] * u * ux - base["nu"] * uxx - forcing
    masks = _split_masks(t)
    rho_values = [float(rho) for rho in rhos]
    if not rho_values or any(not math.isfinite(rho) or rho <= 0 for rho in rho_values):
        raise ValueError("rhos must contain positive finite ridge parameters")
    result: dict[str, Any] = {
        "pde": pde,
        "coefficient_units": COEFFICIENT_UNITS,
        "split_definition": {"train": "[0,.4]", "validation": "(.4,.6]", "test": "(.6,1]", "boundary_tolerance": "64*float64_eps*max(1,max(abs(t)))"},
        "split_time_indices": {key: np.flatnonzero(mask) for key, mask in masks.items()},
        "split_point_counts": {key: int(mask.sum()) * x.size for key, mask in masks.items()},
        "selection_rule": "lowest validation residual MSE; exact ties favor smaller rho; keep all hypotheses",
        "H0": {"coefficients": base, "residual_mse": _split_mse(r0, masks), "rho": None,
               "columns": [], "train_column_rms": [], "per_rho": [], "identifiable": True},
    }
    h1_columns = [uxx] if pde == "heat" else [-u * ux, uxx]
    h1_names = ["delta_nu"] if pde == "heat" else ["delta_a", "delta_nu"]
    for hypothesis, columns, names in (
        ("H1", h1_columns, h1_names),
        ("H2", h1_columns + [ux, uxxx], h1_names + ["c1", "c3"]),
    ):
        phi = np.stack(columns, axis=-1)
        train = phi[masks["train"]].reshape(-1, len(names))
        target = r0[masks["train"]].reshape(-1)
        rms = np.sqrt(np.mean(train**2, axis=0))
        active = rms > max(1.0, float(np.max(rms))) * 1e-14
        scale = np.where(active, rms, 1.0)
        scaled = train[:, active] / scale[active]
        singular = np.linalg.svd(scaled, compute_uv=False) if scaled.size else np.empty(0)
        raw_singular = np.linalg.svd(train, compute_uv=False)
        threshold = (max(scaled.shape) * np.finfo(float).eps * singular[0]) if singular.size else 0.0
        rank = int(np.count_nonzero(singular > threshold))
        condition = float(singular[0] / singular[-1]) if singular.size and singular[-1] > threshold else math.inf
        identifiable = bool(active.all() and rank == len(names) and condition < 1e8)
        if scaled.size:
            left, svals, right = np.linalg.svd(scaled, full_matrices=False)
            projected_target = left.T @ target
        else:
            svals, right, projected_target = np.empty(0), np.empty((0, 0)), np.empty(0)
        candidates = []
        for rho in rho_values:
            normalized = np.zeros(len(names), dtype=np.float64)
            if svals.size:
                normalized[active] = right.T @ ((svals / (svals**2 + train.shape[0] * rho)) * projected_target)
            beta = normalized / scale
            residual = r0 - np.einsum("txc,c->tx", phi, beta)
            coefficients = dict(base)
            for name, value in zip(names, beta):
                coefficient_name = name.removeprefix("delta_")
                coefficients[coefficient_name] += float(value)
            candidates.append({"rho": rho, "coefficients": coefficients,
                               "delta_coefficients": dict(zip(names, beta)),
                               "normalized_coefficients": normalized,
                               "residual_mse": _split_mse(residual, masks)})
        selected = min(candidates, key=lambda candidate: (candidate["residual_mse"]["validation"], candidate["rho"]))
        result[hypothesis] = {
            **selected,
            "columns": names, "train_column_rms": rms,
            "normalization": "training column RMS, no demeaning; beta_physical=beta_normalized/RMS",
            "singular_values_scaled": singular, "singular_values_raw": raw_singular,
            "rank": rank, "rank_tolerance": threshold, "condition_number_scaled": condition,
            "active_columns": active, "identifiable": identifiable,
            "identifiability_note": ("full rank with scaled condition number below 1e8" if identifiable
                                     else "coefficients are not uniquely or reliably identifiable; retain replay but do not claim unique coefficients"),
            "per_rho": candidates,
        }
    return _json_safe(result)


def _multipliers(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    k = 2.0 * np.pi * np.fft.fftfreq(n, d=1.0 / n)
    first = 1j * k
    third = -1j * k**3
    if n % 2 == 0:
        # A real Nyquist cosine has zero odd derivative at the collocation nodes.
        first[n // 2] = 0.0
        third[n // 2] = 0.0
    return first, -k**2, third


def _burgers_operators(x: np.ndarray, coefficients: Mapping[str, float]):
    """Build a real collocation RHS and an analytic Jacobian for BDF.

    Quadratic products use P with the strict cutoff |m| < Nx/3, before and
    after multiplication.  No initial modes are discarded: unresolved
    nonlinear modes retain their original initial amplitudes and evolve
    through the full linear operator.  This convention is recorded in info.
    """
    n = x.size
    first, second, third = _multipliers(n)
    linear_symbol = coefficients["nu"] * second + coefficients["c1"] * first + coefficients["c3"] * third
    mode = np.rint(np.fft.fftfreq(n) * n).astype(int)
    mask = (3 * np.abs(mode) < n).astype(np.float64)
    differentiated_mask = first * mask
    identity_fft = np.fft.fft(np.eye(n), axis=0)
    projection = np.fft.ifft(mask[:, None] * identity_fft, axis=0).real
    linear_matrix = np.fft.ifft(linear_symbol[:, None] * identity_fft, axis=0).real
    a = coefficients["a"]

    def rhs(now: float, state: np.ndarray) -> np.ndarray:
        transformed = np.fft.fft(state)
        filtered = np.fft.ifft(mask * transformed).real
        nonlinear = -0.5 * a * np.fft.ifft(differentiated_mask * np.fft.fft(filtered**2)).real
        linear = np.fft.ifft(linear_symbol * transformed).real
        forcing = exact_fields("burgers", x, np.array([now]))["forcing"][0]
        return linear + nonlinear + forcing

    def jacobian(now: float, state: np.ndarray) -> np.ndarray:
        del now
        filtered = np.fft.ifft(mask * np.fft.fft(state)).real
        columns = filtered[:, None] * projection
        # Columnwise FFT avoids an additional O(N^3) dense matrix product.
        nonlinear_jac = np.fft.ifft(differentiated_mask[:, None] * np.fft.fft(columns, axis=0), axis=0).real
        return linear_matrix - a * nonlinear_jac

    return rhs, jacobian, int(np.max(np.abs(mode[mask.astype(bool)])))


def replay(
    pde: str,
    x: np.ndarray,
    times: np.ndarray,
    u0: np.ndarray,
    coefficients: Mapping[str, float],
    rtol: float = 1e-8,
    atol: float = 1e-10,
    max_step: float = 0.005,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Independently evolve an initial state; no target data enter integration.

    Negative diffusion is never clipped.  Numerical failures return all
    completed output states followed by NaNs, plus strict-JSON diagnostics.
    """
    base = _base(pde)
    x, times = _grid(x), _times(times)
    initial = np.asarray(u0, dtype=np.float64)
    if initial.shape != x.shape or not np.isfinite(initial).all():
        raise ValueError("u0 must be finite and have shape (Nx,)")
    if any(not math.isfinite(float(value)) or value <= 0 for value in (rtol, atol, max_step)):
        raise ValueError("rtol, atol, and max_step must be positive and finite")
    coeff = {key: float(coefficients.get(key, value)) for key, value in base.items()}
    if not all(math.isfinite(value) for value in coeff.values()):
        raise ValueError("Equation coefficients must be finite; failed identification is not a replay input")
    output = np.full((times.size, x.size), np.nan, dtype=np.float64)
    output[0] = initial
    start = time.perf_counter()
    info: dict[str, Any] = {
        "success": True, "status": "success", "message": "completed",
        "pde": pde, "coefficients": coeff, "t0": float(times[0]),
        "n_requested": times.size, "n_completed": 1, "nx": x.size,
        "rtol": rtol, "atol": atol, "max_step": max_step,
        "nyquist_odd_derivative": "zero for even-N real Nyquist mode",
        "fixed_forcing_coefficients": base,
        "method": "independent_numpy_fourier_exact" if pde == "heat" else "scipy_BDF_real_state_analytic_jacobian",
    }
    safe_amplitude = math.sqrt(np.finfo(np.float64).max) / 4.0

    def fail(message: str) -> None:
        info.update(success=False, status="failed", message=message)

    if times.size == 1:
        info["elapsed_seconds"] = time.perf_counter() - start
        return output, _json_safe(info)
    if pde == "heat":
        k = 2.0 * np.pi * np.fft.rfftfreq(x.size, d=1.0 / x.size)
        odd = 1j * (coeff["c1"] * k - coeff["c3"] * k**3)
        if x.size % 2 == 0:
            odd[-1] = 0.0
        symbol = -coeff["nu"] * k**2 + odd
        initial_hat = np.fft.rfft(initial)
        active = initial_hat != 0.0
        for index, now in enumerate(times[1:], start=1):
            with np.errstate(over="ignore", invalid="ignore", under="ignore"):
                evolved = np.zeros_like(initial_hat)
                evolved[active] = initial_hat[active] * np.exp(symbol[active] * (now - times[0]))
                row = np.fft.irfft(evolved, n=x.size)
            if not np.isfinite(row).all() or np.max(np.abs(row)) > safe_amplitude:
                fail(f"Fourier replay exceeded finite, square-safe float64 range at t={now:.17g}; coefficients were not clipped")
                break
            output[index] = row
            info["n_completed"] = index + 1
        info["linear_symbol_max_real"] = float(np.max(symbol.real))
    else:
        from scipy.integrate import BDF

        rhs, jacobian, cutoff = _burgers_operators(x, coeff)
        info.update(dealiasing="quadratic term P[(P u)^2], strict |m|<Nx/3; initial state and full linear modes retained",
                    largest_nonlinear_mode=cutoff, accepted_steps=0, nfev=0, njev=0, nlu=0)
        solver = None
        next_output = 1
        try:
            solver = BDF(rhs, float(times[0]), initial.copy(), float(times[-1]),
                         rtol=rtol, atol=atol, max_step=max_step, jac=jacobian)
            while solver.status == "running":
                step_message = solver.step()
                if solver.status == "failed":
                    fail(str(step_message or "BDF step failed"))
                    break
                info["accepted_steps"] += 1
                dense = solver.dense_output()
                while next_output < times.size and times[next_output] <= solver.t:
                    row = np.asarray(dense(float(times[next_output])), dtype=np.float64)
                    if not np.isfinite(row).all() or np.max(np.abs(row)) > safe_amplitude:
                        fail(f"BDF output exceeded finite, square-safe float64 range at t={times[next_output]:.17g}")
                        break
                    output[next_output] = row
                    next_output += 1
                    info["n_completed"] = next_output
                if not info["success"]:
                    break
            if info["success"] and next_output != times.size:
                fail("BDF stopped without producing every requested output time")
        except (ValueError, FloatingPointError, OverflowError, RuntimeError, np.linalg.LinAlgError) as exc:
            fail(f"{type(exc).__name__}: {exc}")
        finally:
            if solver is not None:
                info.update(nfev=solver.nfev, njev=solver.njev, nlu=solver.nlu,
                            last_internal_time=float(solver.t))
    info["last_output_time"] = float(times[int(info["n_completed"]) - 1])
    info["elapsed_seconds"] = time.perf_counter() - start
    return output, _json_safe(info)


def _control_fields(pde: str, x: np.ndarray, t: np.ndarray) -> dict[str, np.ndarray]:
    analytic = exact_fields(pde, x, t)
    return {"x": x, "t": t, "exact": analytic["u"].copy(), **analytic}


def _heat_perturbation_fixture(x: np.ndarray, t: np.ndarray, coefficients: Mapping[str, float]) -> dict[str, np.ndarray]:
    """Analytic *unit-test fixture*, never an experimental model output."""
    nu, c1, c3 = (coefficients[key] for key in ("nu", "c1", "c3"))
    k1, k2 = 2.0 * np.pi, 4.0 * np.pi
    omega1, omega2 = c1 * k1 - c3 * k1**3, c1 * k2 - c3 * k2**3
    phase1, phase2 = k1 * x[None, :] + omega1 * t[:, None], k2 * x[None, :] + omega2 * t[:, None]
    first, second = np.exp(-nu * k1**2 * t[:, None]), 0.5 * np.exp(-nu * k2**2 * t[:, None])
    u = first * np.sin(phase1) + second * np.cos(phase2)
    ut = first * (-nu * k1**2 * np.sin(phase1) + omega1 * np.cos(phase1))
    ut += second * (-nu * k2**2 * np.cos(phase2) - omega2 * np.sin(phase2))
    ux = k1 * first * np.cos(phase1) - k2 * second * np.sin(phase2)
    uxx = -k1**2 * first * np.sin(phase1) - k2**2 * second * np.cos(phase2)
    uxxx = -k1**3 * first * np.cos(phase1) + k2**3 * second * np.sin(phase2)
    return {"x": x, "t": t, "u": u, "ut": ut, "ux": ux, "uxx": uxx, "uxxx": uxxx,
            "forcing": np.zeros_like(u), "exact": exact_fields("heat", x, t)["u"]}


def _run_numerical_controls(checks: dict[str, Any]) -> dict[str, Any]:
    """Run small CPU E0 controls and return only JSON-able measured evidence.

    These synthetic fixtures are labeled controls and are not quantization
    evidence.  Full Nx=256/512 model replay convergence is a separate pilot
    task; the solver controls here use Nx=32/64 to keep CPU validation small.
    """
    x = np.arange(64, dtype=np.float64) / 64
    t = np.linspace(0.0, 1.0, 201)
    for pde in ("heat", "burgers"):
        fields = _control_fields(pde, x, t)
        metrics, trajectories = physical_metrics(pde, fields)
        fit = identify(pde, fields)
        base = _base(pde)
        coefficient_error = max(abs(fit["H1"]["coefficients"][key] - value) for key, value in base.items())
        checks[f"{pde}_analytic_residual"] = {"passed": metrics["pde_residual_max_abs"] <= 1e-10,
                                              "max_abs": metrics["pde_residual_max_abs"], "tolerance": 1e-10}
        checks[f"{pde}_parseval"] = {"passed": metrics["parseval_max_abs_error"] <= 1e-12,
                                     "max_abs": metrics["parseval_max_abs_error"], "tolerance": 1e-12}
        checks[f"{pde}_original_coefficient_recovery"] = {"passed": coefficient_error <= 1e-10,
            "max_abs_coefficient_error": coefficient_error, "tolerance": 1e-10,
            "coefficients": fit["H1"]["coefficients"], "rho": fit["H1"]["rho"]}
        coarse_metrics, _ = physical_metrics(pde, _control_fields(pde, x, t[::2]))
        coarse = coarse_metrics["energy_balance_defect_max_abs"]
        fine = metrics["energy_balance_defect_max_abs"]
        ratio = coarse / fine if fine > 1e-15 else None
        checks[f"{pde}_balance_quadrature"] = {
            "passed": metrics["mass_balance_defect_max_abs"] < 1e-12 and (fine < 1e-13 or 3.8 < ratio < 4.2),
            "mass_defect_max_abs": metrics["mass_balance_defect_max_abs"],
            "energy_defect_nt101": coarse, "energy_defect_nt201": fine,
            "error_ratio": ratio, "mass_tolerance": 1e-12, "energy_roundoff_floor": 1e-13,
            "accepted_ratio_interval": [3.8, 4.2],
            "note": "trapezoidal balance error must converge at order two, not equal roundoff"}
        if pde == "burgers":
            # Independent harmonic expansion of f0, avoiding ut+a*u*ux-nu*uxx.
            theta = 2.0 * np.pi * x[None, :]
            first, second = np.exp(-t[:, None]), 0.25 * np.exp(-0.5 * t[:, None])
            k = 2.0 * np.pi
            independent_f = (0.02 * k**2 - 1.0) * first * np.sin(theta)
            independent_f += (0.08 * k**2 - 0.5) * second * np.cos(2 * theta)
            independent_f += k * (0.5 * first**2 * np.sin(2 * theta)
                                   + first * second * (-0.5 * np.cos(theta) + 1.5 * np.cos(3 * theta))
                                   - second**2 * np.sin(4 * theta))
            forcing_error = float(np.max(np.abs(independent_f - fields["forcing"])))
            eprime = -0.5 * np.exp(-2 * t) - 0.015625 * np.exp(-t)
            instantaneous = eprime + 0.02 * (fields["ux"]**2).mean(axis=1) - (fields["u"] * independent_f).mean(axis=1)
            checks["burgers_independent_forcing_and_energy"] = {
                "passed": forcing_error < 1e-12 and float(np.max(np.abs(instantaneous))) < 1e-12,
                "forcing_max_abs_error": forcing_error, "instantaneous_energy_max_abs_error": float(np.max(np.abs(instantaneous))),
                "forcing_tolerance": 1e-12, "instantaneous_energy_tolerance": 1e-12}

    modified = {"a": 0.0, "nu": 0.014, "c1": 0.035, "c3": -4e-5}
    fixture = _heat_perturbation_fixture(x, t, modified)
    fit = identify("heat", fixture)
    normalized_error = max(abs(fit["H2"]["coefficients"][key] - modified[key]) / max(abs(modified[key]), 1e-8)
                           for key in ("nu", "c1", "c3"))
    evolved, info = replay("heat", x, t, fixture["u"][0], modified)
    replay_error = float(np.max(np.abs(evolved - fixture["u"])))
    checks["heat_modified_coefficients_and_symbol"] = {
        "passed": info["success"] and normalized_error < 1e-4 and replay_error < 1e-11,
        "expected_coefficients": modified, "identified_coefficients": fit["H2"]["coefficients"],
        "max_relative_coefficient_error": normalized_error, "replay_max_abs_error": replay_error,
        "relative_coefficient_tolerance": 1e-4, "replay_tolerance": 1e-11,
        "rho": fit["H2"]["rho"], "fixture_role": "analytic unit test only"}
    negative = {"a": 0.0, "nu": -1e-4, "c1": -0.03, "c3": 3e-5}
    negative_fixture = _heat_perturbation_fixture(x, t, negative)
    negative_replay, negative_info = replay("heat", x, t, negative_fixture["u"][0], negative)
    negative_error = float(np.max(np.abs(negative_replay - negative_fixture["u"])))
    checks["heat_negative_diffusion_sign"] = {"passed": negative_info["success"] and negative_error < 1e-10,
        "replay_max_abs_error": negative_error, "replay_tolerance": 1e-10,
        "coefficients": negative, "fixture_role": "analytic unit test only; no coefficient clipping"}

    solver_records = []
    solver_fields = []
    output_times = np.linspace(0.0, 1.0, 21)
    for nx, rtol, atol, step in ((32, 1e-8, 1e-10, 0.005), (64, 1e-8, 1e-10, 0.005), (64, 1e-10, 1e-12, 0.0025)):
        grid = np.arange(nx, dtype=np.float64) / nx
        reference = exact_fields("burgers", grid, output_times)["u"]
        solved, info = replay("burgers", grid, output_times, reference[0], _base("burgers"), rtol, atol, step)
        error = float(np.max(np.abs(solved - reference))) if info["success"] else math.inf
        solver_fields.append(solved)
        solver_records.append({"nx": nx, "rtol": rtol, "atol": atol, "max_step": step,
                               "max_abs_error": error, "solver": info})
    spatial_difference = float(np.max(np.abs(solver_fields[1][:, ::2] - solver_fields[0])))
    temporal_difference = float(np.max(np.abs(solver_fields[2] - solver_fields[1])))
    checks["burgers_independent_solver_convergence"] = {
        "passed": all(row["solver"]["success"] for row in solver_records)
                  and max(row["max_abs_error"] for row in solver_records) < 2e-6
                  and spatial_difference < 2e-6
                  and solver_records[-1]["max_abs_error"] <= max(1e-9, solver_records[1]["max_abs_error"]),
        "runs": solver_records, "spatial_field_difference_nx32_to64": spatial_difference,
        "temporal_field_difference": temporal_difference, "max_abs_error_tolerance": 2e-6,
        "spatial_difference_tolerance": 2e-6, "tighter_time_comparison_floor": 1e-9,
        "note": "Original two-mode solution is spatially resolved at both grids; tighter-time run must not worsen beyond 1e-9 floor. Model Nx256/512 checks are separate."}
    return _json_safe({"passed": all(check["passed"] for check in checks.values()),
                       "role": "E0 synthetic controls, not quantization measurements", "checks": checks})


def run_numerical_controls() -> dict[str, Any]:
    """Run E0 controls, retaining completed checks if a later control raises."""
    checks: dict[str, Any] = {}
    try:
        return _run_numerical_controls(checks)
    except Exception as exc:
        # The experiment runner must save a failed E0 report before stopping.
        # KeyboardInterrupt/SystemExit are intentionally not intercepted.
        checks["control_execution_error"] = {
            "passed": False, "exception_type": type(exc).__name__, "message": str(exc),
            "required": "every numerical control must complete without exceptions",
        }
        return _json_safe({"passed": False, "role": "E0 synthetic controls, not quantization measurements", "checks": checks})
