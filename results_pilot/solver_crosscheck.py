"""Radau crosscheck of the frozen MinMax Burgers H2 matched-start equation.

This supplemental E0 check changes only the time integrator.  It reads the
already saved BDF initial states and identified coefficients, never a network.
The original numerics.py remains unchanged.  Use ``--control-only`` to run
only the small analytic control.  Formal cases are launched explicitly by
the experiment runner/operator after that control passes.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import queue
import sys
import time
import traceback
from typing import Any

for _thread_variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_thread_variable, "1")

import numpy as np
import scipy
from scipy.integrate import solve_ivp

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from results_pilot.numerics import BASE_COEFFICIENTS, _burgers_operators, exact_fields


RTOL = 1e-9
ATOL = 1e-11
MAX_STEP = 0.005


def _safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return _safe(value.tolist())
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else None
    return value


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _array_sha(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(_safe(value), ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def _write_npz(path: Path, fields: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(temporary, **fields)
    temporary.replace(path)


def _load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def _event(run: Path, message: dict) -> None:
    record = _safe({"time": _now(), **message})
    print(json.dumps(record, ensure_ascii=False, allow_nan=False), flush=True)
    with (run / "solver_crosscheck_events.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")


def _solve_direct(
    x: np.ndarray, times: np.ndarray, initial: np.ndarray,
    coefficients: dict[str, float], progress_queue=None,
) -> tuple[np.ndarray, dict]:
    """Run unmodified SciPy Radau with the existing spatial operator/Jacobian."""
    rhs, jacobian, cutoff = _burgers_operators(x, coefficients)
    started = time.perf_counter()
    output = np.full((times.size, x.size), np.nan, dtype=np.float64)
    output[0] = initial
    progress = {"last_accepted_time": float(times[0]), "observed_accepted_steps": 0}
    last_report = [started]

    def monitor(now: float, state: np.ndarray) -> float:
        # solve_ivp evaluates nonterminal events at accepted step endpoints.
        # This constant function has no roots and cannot change the integration.
        del state
        if now > progress["last_accepted_time"]:
            progress["observed_accepted_steps"] += 1
            progress["last_accepted_time"] = float(now)
        if progress_queue is not None and time.perf_counter() - last_report[0] >= 5.0:
            progress_queue.put(("progress", dict(progress)))
            last_report[0] = time.perf_counter()
        return 1.0

    info: dict[str, Any] = {
        "method": "scipy_solve_ivp_Radau_real_state_analytic_jacobian",
        "pde": "burgers", "coefficients": coefficients,
        "fixed_forcing_coefficients": BASE_COEFFICIENTS["burgers"],
        "rtol": RTOL, "atol": ATOL, "max_step": MAX_STEP,
        "largest_nonlinear_mode": cutoff,
        "dealiasing": "quadratic term P[(P u)^2], strict |m|<Nx/3; initial state and full linear modes retained",
        "nyquist_odd_derivative": "zero for even-N real Nyquist mode",
        "n_requested": times.size, "n_completed": 1,
        "monitor": "constant nonterminal event; no roots, state changes, or step-size changes",
    }
    try:
        solution = solve_ivp(rhs, (float(times[0]), float(times[-1])), initial.copy(),
                             method="Radau", t_eval=times, rtol=RTOL, atol=ATOL,
                             max_step=MAX_STEP, jac=jacobian, events=monitor)
        available = np.asarray(solution.t)
        if available.size:
            indices = np.searchsorted(times, available)
            if np.any(indices >= times.size) or not np.array_equal(times[indices], available):
                raise ValueError("Radau returned unexpected output times")
            values = np.asarray(solution.y, dtype=np.float64).T
            if values.shape != (available.size, x.size):
                raise ValueError("Radau returned unexpected field shape")
            output[indices] = values
        # Enforce the exact shared initial bytes, avoiding interpolation roundoff.
        output[0] = initial
        complete = int(np.isfinite(output).all(axis=1).sum())
        success = bool(solution.success and complete == times.size)
        info.update(success=success, status="success" if success else "failed",
                    message=solution.message, scipy_status=solution.status,
                    nfev=solution.nfev, njev=solution.njev, nlu=solution.nlu,
                    n_completed=complete)
    except Exception as exc:
        # solve_ivp does not expose its accepted t_eval states on exceptions.
        # The initial state remains valid; unknown states must remain NaN.
        info.update(success=False, status="failed", message=f"{type(exc).__name__}: {exc}",
                    traceback=traceback.format_exc(),
                    partial_output_note="solve_ivp raised before returning; only the saved initial output is available")
    info.update(progress)
    info["elapsed_seconds"] = time.perf_counter() - started
    return output, _safe(info)


def run_control() -> dict:
    """Small CPU analytic control; does not read or launch formal case data."""
    x = np.arange(32, dtype=np.float64) / 32
    times = np.linspace(0.0, 1.0, 21)
    reference = exact_fields("burgers", x, times)["u"]
    field, info = _solve_direct(x, times, reference[0], dict(BASE_COEFFICIENTS["burgers"]))
    error = float(np.max(np.abs(field - reference))) if info["success"] else None
    return _safe({"passed": info["success"] and error is not None and error <= 2e-6,
                  "role": "E0 analytic control only, not quantization evidence",
                  "nx": 32, "nt": 21, "max_abs_error": error, "tolerance": 2e-6, "solver": info})


def _worker(x, times, initial, coefficients, result_queue) -> None:
    try:
        field, info = _solve_direct(x, times, initial, coefficients, result_queue)
        result_queue.put(("result", field, info))
    except BaseException as exc:
        result_queue.put(("worker_error", type(exc).__name__, str(exc), traceback.format_exc()))


def _solve_managed(run: Path, level: str, data: dict, coefficients: dict, timeout: float) -> tuple[np.ndarray, dict]:
    context = mp.get_context("spawn")
    result_queue = context.Queue()
    process = context.Process(target=_worker, args=(data["x"], data["t"], data["initial_state"], coefficients, result_queue))
    start = time.perf_counter()
    progress: dict[str, Any] = {"last_accepted_time": float(data["t"][0]), "observed_accepted_steps": 0}
    process.start()
    field = None
    info = None
    reason = "worker stopped without a result"
    status = "failed"
    try:
        while time.perf_counter() - start < timeout:
            remaining = timeout - (time.perf_counter() - start)
            try:
                message = result_queue.get(timeout=min(2.0, max(0.01, remaining)))
            except queue.Empty:
                if not process.is_alive():
                    break
                continue
            if message[0] == "progress":
                progress = message[1]
                _event(run, {"phase": f"radau.{level}.matched.H2", "status": "running", **progress,
                             "elapsed_seconds": time.perf_counter() - start})
            elif message[0] == "result":
                field, info = message[1], message[2]
                break
            else:
                reason = f"{message[1]}: {message[2]}"
                progress["traceback"] = message[3]
                break
        else:
            status, reason = "resource_aborted", f"process wall-time limit of {timeout:g} seconds reached"
    except KeyboardInterrupt:
        status, reason = "resource_aborted", "operator interrupted supplemental Radau check"
    finally:
        if field is None and process.is_alive():
            process.terminate()
        process.join(timeout=10.0)
        if process.is_alive():
            process.kill()
            process.join(timeout=5.0)
        result_queue.close()
    if field is None:
        field = np.full((data["t"].size, data["x"].size), np.nan, dtype=np.float64)
        field[0] = data["initial_state"]
        info = {"success": False, "status": status, "message": reason, **progress,
                "n_requested": len(data["t"]), "n_completed": 1,
                "partial_output_note": "The worker did not return t_eval states; only the exact initial state is available. Later outputs are NaN."}
    info.update(process_elapsed_seconds=time.perf_counter() - start, timeout_seconds=timeout,
                worker_exit_code=process.exitcode)
    return field, _safe(info)


def _test_mse(first: np.ndarray, second: np.ndarray, times: np.ndarray) -> float | None:
    mask = times > 0.6 + 1e-12
    if not mask.any() or not np.isfinite(first[mask]).all() or not np.isfinite(second[mask]).all():
        return None
    return float(np.mean((first[mask] - second[mask])**2))


def run_crosscheck(run: Path, resume: bool, timeout: float, control_only: bool = False) -> dict:
    run = run.resolve()
    if not run.is_dir():
        raise ValueError("--run-dir must name an existing pilot run")
    if not np.isfinite(timeout) or timeout <= 0:
        raise ValueError("--timeout-seconds must be finite and positive")
    root = Path(__file__).resolve().parents[1]
    summary_path = run / "solver_crosscheck.json"
    command = {"argv": list(getattr(sys, "orig_argv", [sys.executable, *sys.argv])),
               "cwd": str(Path.cwd()), "executable": sys.executable, "dont_write_bytecode": bool(sys.dont_write_bytecode)}
    sources = {str(path.relative_to(root)): _sha(path) for path in
               (Path(__file__).resolve(), root / "results_pilot/numerics.py")}
    _event(run, {"phase": "radau.analytic_control", "status": "running"})
    control = run_control()
    summary: dict[str, Any] = {
        "created_at": _now(), "run_dir": str(run), "command": command,
        "source_sha256": sources, "numpy": np.__version__, "scipy": scipy.__version__,
        "python": sys.version, "thread_environment": {key: os.environ.get(key) for key in
            ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")},
        "purpose": "Supplemental E0 time-integrator crosscheck after the original tight BDF check was resource-aborted; unchanged PDE, coefficients, initial samples, and tolerance",
        "control": control, "cases": {}, "status": "control_passed" if control["passed"] else "control_failed",
    }
    _write_json(summary_path, summary)
    _event(run, {"phase": "radau.analytic_control", "status": summary["status"],
                 "max_abs_error": control["max_abs_error"], "tolerance": control["tolerance"]})
    if not control["passed"] or control_only:
        return summary
    equation_path = run / "burgers/identified_equations.json"
    equation_payload = _read_json(equation_path)
    equation_hash = _sha(equation_path)
    coefficients = {key: float(value) for key, value in equation_payload["minmax"]["H2"]["coefficients"].items()}
    if set(coefficients) != {"a", "nu", "c1", "c3"} or not all(np.isfinite(value) for value in coefficients.values()):
        raise ValueError("Saved MinMax H2 equation has invalid coefficients")
    saved_radau = {}
    for level, nx in (("base", 256), ("fine", 512)):
        directory = run / "burgers/minmax/replays"
        bdf_path = directory / f"{level}_matched_H2.npz"
        bdf_info_path = bdf_path.with_suffix(".json")
        original = _load_npz(bdf_path)
        original_info = _read_json(bdf_info_path)
        if original_info["sha256"] != _sha(bdf_path):
            raise ValueError(f"BDF data content hash mismatch: {bdf_path}")
        if original_info["identity"]["coefficients"] != coefficients:
            raise ValueError("Saved BDF coefficients do not match the frozen H2 identification")
        if original["x"].size != nx or abs(original["t"][0] - 0.4) > 1e-12:
            raise ValueError("Saved BDF data do not match the required grid or matched start")
        if not np.array_equal(original["u"][0], original["initial_state"]):
            raise ValueError("Saved BDF initial state differs from its first output")
        identity = {
            "pde": "burgers", "model": "minmax", "hypothesis": "H2", "level": level,
            "start_kind": "matched", "method": "Radau", "coefficients": coefficients,
            "rtol": RTOL, "atol": ATOL, "max_step": MAX_STEP, "nx": nx,
            "initial_state_sha256": _array_sha(original["initial_state"]),
            "output_times_sha256": _array_sha(original["t"]),
            "source_sha256": sources, "identified_equations_sha256": equation_hash,
            "bdf_input_sha256": _sha(bdf_path), "bdf_info_sha256": _sha(bdf_info_path),
        }
        destination = directory / f"radau_{level}_matched_H2.npz"
        sidecar = destination.with_suffix(".json")
        if destination.exists():
            if not resume:
                raise FileExistsError(f"Radau output already exists; use --resume: {destination}")
            info = _read_json(sidecar)
            if info["identity"] != identity or info["sha256"] != _sha(destination):
                raise ValueError(f"Radau cache identity or content mismatch: {destination}")
            fields = _load_npz(destination)
        else:
            _event(run, {"phase": f"radau.{level}.matched.H2", "status": "running", "nx": nx,
                         "timeout_seconds": timeout, "coefficients": coefficients})
            field, solver_info = _solve_managed(run, level, original, coefficients, timeout)
            if not np.array_equal(field[0], original["initial_state"]):
                raise AssertionError("Radau changed the shared initial state")
            fields = {"x": original["x"], "t": original["t"], "u": field,
                      "initial_state": original["initial_state"]}
            _write_npz(destination, fields)
            info = {"identity": identity, "sha256": _sha(destination), "command": command,
                    "created_at": _now(), "coefficients": coefficients,
                    "fixed_forcing_coefficients": BASE_COEFFICIENTS["burgers"],
                    "rtol": RTOL, "atol": ATOL, "max_step": MAX_STEP, **solver_info}
            _write_json(sidecar, info)
        saved_radau[level] = fields
        reference_path = run / "burgers/minmax" / ("fields.npz" if level == "base" else "fields_fine.npz")
        target = _load_npz(reference_path)
        indices = np.searchsorted(target["t"], fields["t"])
        if not np.array_equal(target["t"][indices], fields["t"]):
            raise ValueError("Diagnostic target and replay times do not align")
        bdf_h0 = _load_npz(directory / f"{level}_matched_H0.npz")
        d_h0 = _test_mse(bdf_h0["u"], target["u"][indices], fields["t"])
        d_radau = _test_mse(fields["u"], target["u"][indices], fields["t"])
        d_bdf = _test_mse(original["u"], target["u"][indices], fields["t"])
        summary["cases"][level] = {
            "status": info["status"], "success": info["success"], "n_completed": info["n_completed"],
            "output": str(destination.relative_to(run)), "metadata": str(sidecar.relative_to(run)),
            "initial_state_sha256": identity["initial_state_sha256"], "coefficients": coefficients,
            "test_bdf_vs_radau_mse": _test_mse(original["u"], fields["u"], fields["t"]),
            "test_radau_to_quantized_field_mse": d_radau, "test_bdf_to_quantized_field_mse": d_bdf,
            "test_h0_bdf_to_quantized_field_mse": d_h0,
            "radau_improvement_vs_bdf_h0": 1.0 - d_radau / d_h0 if d_radau is not None and d_h0 is not None and d_h0 > 0 else None,
            "bdf_improvement_vs_bdf_h0": 1.0 - d_bdf / d_h0 if d_bdf is not None and d_h0 is not None and d_h0 > 0 else None,
            "solver": info,
        }
        summary["status"] = "running"
        _write_json(summary_path, summary)
        _event(run, {"phase": f"radau.{level}.matched.H2", "status": info["status"],
                     "n_completed": info["n_completed"],
                     "test_bdf_vs_radau_mse": summary["cases"][level]["test_bdf_vs_radau_mse"]})
    coarse, fine = saved_radau["base"], saved_radau["fine"]
    if not np.array_equal(coarse["t"], fine["t"][::2]) or not np.array_equal(coarse["x"], fine["x"][::2]):
        raise ValueError("Radau coarse/fine grids cannot be compared by the frozen factor-two restriction")
    summary["radau_base_fine_test_mse"] = _test_mse(coarse["u"], fine["u"][::2, ::2], coarse["t"])
    summary["status"] = "complete" if all(case["success"] for case in summary["cases"].values()) else "completed_with_failure"
    summary["completed_at"] = _now()
    _write_json(summary_path, summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--control-only", action="store_true")
    parser.add_argument("--timeout-seconds", type=float, default=600.0,
                        help="Recorded process wall-time cap per formal Radau case; does not change PDE or tolerances")
    args = parser.parse_args()
    summary = run_crosscheck(args.run_dir, args.resume, args.timeout_seconds, args.control_only)
    if not summary["control"]["passed"] or summary["status"] == "completed_with_failure":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
