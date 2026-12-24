"""Matched W4 heat calibration objectives, with the original VNQ core unchanged.

The paper-facing name is a calibration-objective ablation. This module does not
run VNQ's sensitivity initialization, mixed-bit allocation, or alpha grid search.
"""
from __future__ import annotations

import argparse
import copy
import csv
import io
from dataclasses import asdict, replace
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time
import traceback
from typing import Any

import numpy as np
import torch

from pcjc_exp.baselines_vnq import (
    VNQConfig, vnq_decompose_residual, vnq_signature_components, vnq_signature_vector,
)
from pcjc_exp.physics import Heat1DConfig, Heat1DPhysics
from pcjc_exp.quantization import make_uniform_channel_quant_model
from results_pilot.io import (
    append_event, atomic_npz, atomic_torch_save, hash_json, load_npz,
    read_json, require_identity, sha256_file, write_json,
)
from results_pilot.networks import (
    _check_frozen_quantizer_state, _hard_snapshot, _prediction, _restore_rng,
    _rng_state, _validation, boundary_metrics, evaluate_fields, make_teacher,
    model_sha256, torch_exact,
)
from results_pilot.numerics import physical_metrics

ROOT = Path(__file__).resolve().parents[1]
COMPONENTS = ("r_A", "r_stable", "r_neutral", "r_unstable", "r_perp")


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


class PeriodicTwoModeHeat(Heat1DPhysics):
    """Explicit pilot input adapter; retains the original heat candidate prior."""
    boundary_type = "periodic"

    def exact_solution(self, xt: torch.Tensor) -> torch.Tensor:
        return torch_exact("heat", xt)

    def forcing(self, xt: torch.Tensor, **params: float) -> torch.Tensor:
        # Fixed zero forcing also applies while finite-differencing kappa.
        return torch.zeros_like(xt[:, :1])


def load_inputs(config: dict) -> tuple[torch.nn.Module, dict[str, np.ndarray], dict]:
    pilot = ROOT / config["pilot_directory"]
    teacher_path = pilot / "heat/fp32/model.pt"
    data_path = pilot / "heat/data.npz"
    if sha256_file(teacher_path) != config["teacher_sha256"]:
        raise ValueError("The frozen heat teacher checkpoint changed")
    if sha256_file(data_path) != config["data_sha256"]:
        raise ValueError("The frozen heat calibration data changed")
    teacher = make_teacher(96, 5).to(config["runtime"]["device"]).eval().requires_grad_(False)
    teacher.load_state_dict(torch.load(teacher_path, map_location=config["runtime"]["device"], weights_only=True))
    if model_sha256(teacher) != config["teacher_state_sha256"]:
        raise ValueError("The heat teacher tensor state changed")
    data = load_npz(data_path)
    expected = {"calibration_interior": (4096, 2), "calibration_batches": (500, 1024),
                "boundary_t": (512, 1), "initial_x": (512, 1), "validation": (8192, 2)}
    if any(data[k].shape != shape for k, shape in expected.items()):
        raise ValueError("Pilot data shape differs from the frozen protocol")
    indices = data["calibration_batches"]
    if indices.min() < 0 or indices.max() >= 4096 or not np.issubdtype(indices.dtype, np.integer):
        raise ValueError("Invalid saved calibration batch schedule")
    return teacher, data, {"teacher_path": str(teacher_path), "data_path": str(data_path),
                           "pilot_output_metadata": read_json(pilot / "heat/output_ptq/metadata.json"),
                           "pilot_minmax_metadata": read_json(pilot / "heat/minmax/metadata.json")}


def source_identity(config: dict) -> dict:
    paths = ["results_supplement/__init__.py", "results_supplement/heat_calibration.py",
             "scripts/run_heat_calibration_supplement.py", "pcjc_exp/baselines_vnq.py",
             "pcjc_exp/pcjc.py", "pcjc_exp/physics.py", "pcjc_exp/quantization.py",
             "pcjc_exp/models.py", "pcjc_exp/_common.py", "pcjc_exp/runtime/hard_weight.py",
             "results_pilot/networks.py", "results_pilot/numerics.py", "results_pilot/io.py"]
    return {"protocol": config["protocol"], "config_sha256": hash_json(config),
            "teacher_sha256": config["teacher_sha256"], "data_sha256": config["data_sha256"],
            "source_sha256": {p: sha256_file(ROOT / p) for p in paths}}


def setup_runtime(config: dict) -> dict:
    torch.set_num_threads(config["runtime"]["torch_threads"])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    if config["runtime"]["device"] != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("The frozen CUDA runtime is required")
    return {"time": now(), "python": sys.version, "torch": torch.__version__,
            "cuda_build": torch.version.cuda, "device": torch.cuda.get_device_name(0),
            "tf32": False, "amp": False, "deterministic_algorithms": True,
            "torch_threads": torch.get_num_threads(),
            "CUBLAS_WORKSPACE_CONFIG": os.environ.get("CUBLAS_WORKSPACE_CONFIG")}


def signature_config(config: dict, method: str) -> VNQConfig:
    cfg = VNQConfig(**config["signature"])
    if method == "ungraded_signature":
        cfg = replace(cfg, **config["ungraded_overrides"])
    return cfg


def tensors(data: dict, device: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    points = torch.as_tensor(data["calibration_interior"], dtype=torch.float32, device=device)
    val = torch.as_tensor(data["validation"], dtype=torch.float32, device=device)
    bt = torch.as_tensor(data["boundary_t"], dtype=torch.float32, device=device)
    return points, val, torch.cat([torch.zeros_like(bt), bt], dim=1)


def objective(model: torch.nn.Module, points: torch.Tensor, targets: torch.Tensor,
              boundary: torch.Tensor, physics: PeriodicTwoModeHeat,
              method: str, config: dict) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    output = (model(points) - targets).square().mean()
    physical = output.new_zeros(())
    if method == "output_pde_boundary":
        residual = physics.pde_residual(model, points).square().mean()
        b = physics.pcjc_boundary_vector(model, points.device, len(boundary), boundary=boundary)
        physical = residual + config["objective"]["boundary_w"] * b.square().mean()
    elif method in {"ungraded_signature", "graded_vnq_signature"}:
        vector = vnq_signature_vector(model, physics, points.device, signature_config(config, method),
                                      xt=points, boundary=boundary)
        physical = vector.square().sum()
    elif method != "output_only":
        raise ValueError(f"Unknown frozen method: {method}")
    total = config["objective"]["lambda_out"] * output + config["objective"]["lambda_physics"] * physical
    return total, {"output_mse": output, "physical_penalty": physical, "total_loss": total}


def signature_audit(model: torch.nn.Module, points: torch.Tensor, boundary: torch.Tensor,
                    physics: PeriodicTwoModeHeat, config: dict) -> dict:
    cfg = signature_config(config, "graded_vnq_signature")
    info = vnq_decompose_residual(model, physics, points.device, cfg, xt=points)
    parts = vnq_signature_components(model, physics, points.device, cfg, xt=points, boundary=boundary)
    bc = physics.pcjc_boundary_vector(model, points.device, len(boundary), boundary=boundary)
    result = {"total_residual_mse": float(info["r"].detach().square().mean()),
              "raw_component_mse": {k: float(info[k].detach().square().mean()) for k in COMPONENTS},
              "weighted_graded_component_squares": {k: float(v.detach().square().sum()) for k, v in parts.items()},
              "A_names": info["A_names"], "C_names": info["C_names"],
              "beta_A_normalized": info["beta_A"].detach().cpu().tolist(),
              "beta_C_normalized": info["beta_C"].detach().cpu().tolist(),
              "category_names": {k: info[k + "_names"] for k in ("stable", "neutral", "unstable")},
              "category_counts": {k: len(info[k + "_names"]) for k in ("stable", "neutral", "unstable")},
              "boundary_concat_mse": float(bc.detach().square().mean()),
              "full_certificate": asdict(info["full_certificate"]),
              "max_reconstruction_error": float((info["r"] - sum(info[k] for k in COMPONENTS)).detach().abs().max()),
              "note": "Component squared norms need not sum to total-residual MSE: joint ridge components are not orthogonal."}
    return result


def smoke(teacher: torch.nn.Module, data: dict, config: dict, references: dict) -> dict:
    device = torch.device(config["runtime"]["device"])
    physics = PeriodicTwoModeHeat(Heat1DConfig(kappa=.01, t_max=1.0))
    points, _, boundary = tensors(data, str(device))
    first = torch.as_tensor(data["calibration_batches"][0], dtype=torch.long, device=device)
    xt = points[first]
    cfg = signature_config(config, "graded_vnq_signature")
    rng_generator = torch.Generator(device=device).manual_seed(7)
    original_rng = _rng_state(rng_generator, str(device))
    serialized_rng = io.BytesIO()
    torch.save(original_rng, serialized_rng)
    serialized_rng.seek(0)
    loaded_rng = torch.load(serialized_rng, map_location="cpu", weights_only=True)
    _restore_rng(loaded_rng, rng_generator, str(device))
    restored_rng = _rng_state(rng_generator, str(device))
    if not all(torch.equal(original_rng[k].cpu(), restored_rng[k].cpu()) for k in original_rng):
        raise AssertionError("Checkpoint RNG state did not survive CPU-load and CUDA restore")
    sig = vnq_signature_vector(teacher, physics, device, cfg, xt=xt, boundary=boundary)
    clone_sig = vnq_signature_vector(copy.deepcopy(teacher), physics, device, cfg, xt=xt, boundary=boundary)
    difference = float((sig - clone_sig).detach().abs().max())
    if difference != 0.0:
        raise AssertionError("Identical teacher signature difference must be exactly zero")
    q = make_uniform_channel_quant_model(teacher, 4, device, True, True)
    hard, _ = _hard_snapshot(q, teacher)
    initialization_hash = model_sha256(hard)
    if initialization_hash != references["pilot_minmax_metadata"]["state_sha256"]:
        raise AssertionError("Supplement initialization does not reproduce pilot MinMax")
    init_hashes, grad_checks = {}, {}
    with torch.no_grad():
        target = teacher(xt).detach()
    for method in config["methods"]:
        candidate = make_uniform_channel_quant_model(teacher, 4, device, True, True)
        candidate.set_quant_trainable(True)
        snapshot, _ = _hard_snapshot(candidate, teacher)
        init_hashes[method] = model_sha256(snapshot)
        loss, raw = objective(candidate, xt, target, boundary, physics, method, config)
        loss.backward()
        gradients = [p.grad for p in candidate.quant_params()]
        finite = all(g is not None and bool(torch.isfinite(g).all()) for g in gradients)
        nonzero = sum(int(torch.count_nonzero(g).item()) for g in gradients if g is not None)
        if not finite or nonzero == 0:
            raise AssertionError(f"{method}: objective does not reach log_alpha with finite gradients")
        grad_checks[method] = {"finite": finite, "nonzero_entries": nonzero,
                               "raw_losses": {k: float(v.detach()) for k, v in raw.items()}}
    if len(set(init_hashes.values())) != 1:
        raise AssertionError("Methods have unequal initial quantized weights")
    exact = lambda p: torch_exact("heat", p)
    exact_residual = physics.pde_residual(exact, xt.double())
    exact_boundary = physics.pcjc_boundary_vector(exact, device, len(boundary), boundary=boundary.double())
    if float(exact_residual.detach().abs().max()) > 1e-12 or float(exact_boundary.detach().abs().max()) > 1e-12:
        raise AssertionError("Periodic heat adapter does not reproduce exact PDE and boundary")
    return {"time": now(), "passed": True, "teacher_identical_signature_difference_max": difference,
            "serialized_rng_cpu_load_cuda_restore_identical": True,
            "teacher_total_signature_square": float(sig.detach().square().sum()),
            "teacher_signature_note": "Identity difference is zero; the total teacher residual signature itself is not zero.",
            "initial_hard_state_sha256": initialization_hash, "initial_hashes": init_hashes,
            "shared_batch_schedule_sha256": hash_json(data["calibration_batches"].tolist()),
            "same_batch_schedule_for_all_methods": True, "data_sha256": config["data_sha256"],
            "gradient_checks": grad_checks, "exact_residual_max": float(exact_residual.detach().abs().max()),
            "exact_boundary_max": float(exact_boundary.detach().abs().max())}


def run_method(method: str, run: Path, teacher: torch.nn.Module, data: dict,
               config: dict, identity: dict, resume: bool, references: dict) -> dict:
    directory = run / method
    method_identity = {**identity, "method": method}
    if directory.exists() and (directory / "last.pt").exists() and not resume:
        raise ValueError("Existing calibration checkpoint requires --resume")
    require_identity(directory / "identity.json", method_identity)
    device = torch.device(config["runtime"]["device"])
    torch.manual_seed(config["quantization"]["seed"])
    generator = torch.Generator(device=device).manual_seed(config["quantization"]["seed"])
    q = make_uniform_channel_quant_model(teacher, 4, device, True, True)
    q.set_quant_trainable(True)
    q.eval()
    if any(p.requires_grad and not n.endswith(".log_alpha") for n, p in q.named_parameters()):
        raise AssertionError("Only log_alpha may be trainable")
    optimizer = torch.optim.Adam(q.quant_params(), lr=config["quantization"]["lr"])
    points, val, boundary = tensors(data, str(device))
    targets, val_targets = _prediction(teacher, points), _prediction(teacher, val)
    physics = PeriodicTwoModeHeat(Heat1DConfig(kappa=.01, t_max=1.0))
    start_step, best_score, best_step, elapsed_previous = 0, math.inf, 0, 0.0
    if (directory / "last.pt").exists():
        # RNG states must stay CPU ByteTensors. Model/optimizer loaders move their
        # own tensors to the corresponding CUDA parameters after this load.
        saved = torch.load(directory / "last.pt", map_location="cpu", weights_only=True)
        if saved["identity"] != method_identity:
            raise ValueError("Checkpoint identity mismatch")
        q.load_state_dict(saved["state_dict"], strict=True)
        optimizer.load_state_dict(saved["optimizer_state"])
        _restore_rng(saved["rng_state"], generator, str(device))
        start_step, best_score, best_step = saved["step"], saved["best_score"], saved["best_step"]
        elapsed_previous = saved["elapsed_sec"]
    _check_frozen_quantizer_state(q, teacher)
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    started = time.perf_counter()
    fixed_indices = torch.as_tensor(data["calibration_batches"][0], dtype=torch.long, device=device)

    def checkpoint(step: int, raw: dict) -> None:
        nonlocal best_score, best_step
        _check_frozen_quantizer_state(q, teacher)
        hard, quantization = _hard_snapshot(q, teacher)
        validation = _validation(hard, val, val_targets)
        if not math.isfinite(validation["mse"]):
            raise FloatingPointError("Nonfinite hard validation score")
        better = validation["mse"] < best_score
        if better:
            best_score, best_step = validation["mse"], step
        if model_sha256(teacher) != config["teacher_state_sha256"]:
            raise AssertionError("Teacher changed during calibration")
        audit = signature_audit(hard, points[fixed_indices], boundary, physics, config)
        torch.cuda.synchronize()
        payload = {"identity": method_identity, "step": step, "state_dict": q.state_dict(),
                   "hard_state_dict": hard.state_dict(), "quantization": quantization,
                   "optimizer_state": optimizer.state_dict(), "rng_state": _rng_state(generator, str(device)),
                   "batch_cursor": step, "best_score": best_score, "best_step": best_step,
                   "validation": validation, "hard_state_sha256": model_sha256(hard),
                   "elapsed_sec": elapsed_previous + time.perf_counter() - started,
                   "peak_gpu_memory_bytes": torch.cuda.max_memory_allocated()}
        if better:
            atomic_torch_save(payload, directory / "best.pt")
        atomic_torch_save(payload, directory / "last.pt")
        atomic_torch_save(payload, directory / f"step_{step:04d}.pt")
        append_event(directory / "checkpoints.jsonl", {"time": now(), "step": step, "validation": validation,
                     "best_step": best_step, "raw_training_losses": raw, "signature_on_fixed_first_batch": audit,
                     "elapsed_sec": payload["elapsed_sec"], "peak_gpu_memory_bytes": payload["peak_gpu_memory_bytes"]})
        print(f"[{method}] step={step} validation_teacher_mse={validation['mse']:.8g} best_step={best_step} elapsed={payload['elapsed_sec']:.1f}s", flush=True)

    if not (directory / "last.pt").exists():
        checkpoint(0, {})
    for step in range(start_step + 1, config["quantization"]["steps"] + 1):
        idx = torch.as_tensor(data["calibration_batches"][step - 1], dtype=torch.long, device=device)
        loss, raw_tensors = objective(q, points[idx], targets[idx], boundary, physics, method, config)
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError(f"Nonfinite {method} loss at step {step}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        raw = {k: float(v.detach()) for k, v in raw_tensors.items()}
        append_event(directory / "training.jsonl", {"step": step, **raw})
        if step % config["quantization"]["save_every"] == 0 or step == config["quantization"]["steps"]:
            checkpoint(step, raw)
    best = torch.load(directory / "best.pt", map_location=device, weights_only=True)
    last = torch.load(directory / "last.pt", map_location=device, weights_only=True)
    hard = copy.deepcopy(teacher)
    hard.load_state_dict(best["hard_state_dict"])
    hard.eval().requires_grad_(False)
    atomic_torch_save({k: v.detach().cpu() for k, v in hard.state_dict().items()}, directory / "model.pt")
    atomic_torch_save({"identity": method_identity, "layers": best["quantization"]}, directory / "quantization.pt")
    metadata = {"method": method, "identity": method_identity, "status": "completed",
                "selected_step": best["step"], "completed_steps": last["step"], "validation": best["validation"],
                "state_sha256": model_sha256(hard), "checkpoint_sha256": sha256_file(directory / "model.pt"),
                "elapsed_sec": last["elapsed_sec"], "peak_gpu_memory_bytes": last["peak_gpu_memory_bytes"],
                "weight_bits": 4, "activation_bits": 32, "bias_bits": 32, "scale_bits": 32,
                "selection": config["quantization"]["selection"], "teacher_unchanged": True,
                "signature_config": asdict(signature_config(config, method))}
    if method == "output_only":
        previous = references["pilot_output_metadata"]
        metadata["pilot_reproduction"] = {
            "identical_selected_hard_weights": metadata["state_sha256"] == previous["state_sha256"],
            "identical_selected_step": best["step"] == previous["selected_step"],
            "validation_mse_absolute_difference": abs(best["validation"]["mse"] - previous["validation"]["mse"])}
        if not metadata["pilot_reproduction"]["identical_selected_hard_weights"]:
            write_json(directory / "metadata.json", metadata)
            raise AssertionError("Output-only objective did not exactly reproduce frozen pilot hard weights")
    write_json(directory / "metadata.json", metadata)
    return metadata


def evaluate(run: Path, teacher: torch.nn.Module, config: dict) -> None:
    device = config["runtime"]["device"]
    diagnostic = config["diagnostics"]
    x = np.arange(diagnostic["Nx"], dtype=np.float64) / diagnostic["Nx"]
    t = np.linspace(0, 1, diagnostic["Nt"])
    teacher_fields = evaluate_fields(teacher, "heat", x, t, device, diagnostic["chunk"])
    atomic_npz(run / "fp32/fields.npz", **teacher_fields)
    atomic_torch_save({k: v.detach().cpu() for k, v in teacher.state_dict().items()}, run / "fp32/model.pt")
    models = {"fp32": teacher}
    for method in config["methods"]:
        path = run / method / "model.pt"
        if path.exists() and read_json(run / method / "metadata.json")["status"] == "completed":
            model = copy.deepcopy(teacher)
            model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
            models[method] = model
    for method, model in models.items():
        fields = teacher_fields if method == "fp32" else evaluate_fields(model, "heat", x, t, device, diagnostic["chunk"])
        atomic_npz(run / method / "fields.npz", **fields)
        metrics, curves = physical_metrics("heat", fields, teacher_fields["u"])
        metrics.update(boundary_metrics(model, "heat", t, device))
        metrics.update(method=method, pde="heat", teacher_seed=7, teacher_count=1, weight_bits=32 if method == "fp32" else 4,
                       state_sha256=model_sha256(model), scope=config["interpretation"]["label"])
        if method != "fp32":
            metadata = read_json(run / method / "metadata.json")
            metrics.update(selected_step=metadata["selected_step"], completed_steps=metadata["completed_steps"],
                           validation_mse_to_teacher=metadata["validation"]["mse"], elapsed_sec=metadata["elapsed_sec"])
        write_json(run / method / "metrics.json", metrics)
        atomic_npz(run / method / "physical_curves.npz", **curves)
        write_json(run / method / "field_identity.json", {"source_model_state_sha256": model_sha256(model),
                   "fields_sha256": sha256_file(run / method / "fields.npz"), "Nx": len(x), "Nt": len(t),
                   "dtype": diagnostic["dtype"]})


def report_and_plot(run: Path, config: dict) -> None:
    rows = [read_json(path) for path in [run / name / "metrics.json" for name in ["fp32", *config["methods"]]] if path.exists()]
    if not rows:
        raise ValueError("No saved evaluation metrics to plot")
    columns = sorted({k for row in rows for k, v in row.items() if isinstance(v, (int, float, str, bool))})
    with (run / "metrics.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    os.environ.setdefault("MPLCONFIGDIR", str(run / "matplotlib_cache"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    keys = ["mse_to_teacher", "pde_residual_mse", "energy_balance_defect_mse", "derivative_mse"]
    labels = ["Output MSE to teacher", "Total PDE residual MSE", "Energy balance defect MSE", "Periodic derivative gap MSE"]
    fig, axes = plt.subplots(1, 4, figsize=(14, 4), constrained_layout=True)
    for ax, key, label in zip(axes, keys, labels):
        ax.bar(np.arange(len(rows)), [max(float(row.get(key, 0)), 1e-15) for row in rows], color=["#64748b", "#86a6c6", "#b2c4a7", "#c6af89", "#ae7892"][:len(rows)])
        ax.set_yscale("log")
        ax.set_title(label, fontsize=10)
        ax.set_xticks(np.arange(len(rows)), [r["method"].replace("_", " ") for r in rows], rotation=60, ha="right", fontsize=8)
    fig.suptitle("Frozen teacher seed 7: W4 calibration-objective ablation", fontsize=12)
    fig.savefig(run / "objective_ablation.svg")
    fig.savefig(run / "objective_ablation.png", dpi=200)
    plt.close(fig)
    write_json(run / "summary.json", {"time": now(), "rows": rows, "interpretation": config["interpretation"],
                                      "objective": config["objective"], "config_sha256": hash_json(config)})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/heat_calibration_supplement.json")
    parser.add_argument("--run-dir")
    parser.add_argument("--mode", choices=("smoke", "run", "plot-only"), default="run")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    config = read_json(ROOT / args.config)
    identity = source_identity(config)
    run = Path(args.run_dir).resolve() if args.run_dir else ROOT / "results_story" / ("heat_calibration_supplement_" + hash_json(identity)[:12])
    run.mkdir(parents=True, exist_ok=True)
    require_identity(run / "identity.json", identity)
    require_identity(run / "config.json", config)
    append_event(run / "commands.jsonl", {"time": now(), "argv": [sys.executable, *sys.argv], "cwd": str(ROOT), "mode": args.mode})
    print(f"Run directory: {run}", flush=True)
    if args.mode == "plot-only":
        report_and_plot(run, config)
        return
    write_json(run / "runtime.json", setup_runtime(config))
    for relative in identity["source_sha256"]:
        destination = run / "source_snapshots" / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not destination.exists():
            shutil.copy2(ROOT / relative, destination)
    teacher, data, references = load_inputs(config)
    atomic_npz(run / "data.npz", **data)
    require_identity(run / "references.json", references)
    write_json(run / "smoke_checks.json", smoke(teacher, data, config, references))
    print("Smoke checks passed: identical teacher signature, fixed MinMax and batches, finite alpha gradients, exact periodic physics.", flush=True)
    if args.mode == "smoke":
        return
    failures = {}
    for method in config["methods"]:
        try:
            write_json(run / "status.json", {"time": now(), "phase": "calibrating", "method": method, "failures": failures})
            run_method(method, run, teacher, data, config, identity, args.resume, references)
        except Exception as exc:
            failures[method] = {"type": type(exc).__name__, "message": str(exc), "traceback": traceback.format_exc()}
            write_json(run / method / "failure.json", failures[method])
            print(f"{method} failed: {exc}", flush=True)
    write_json(run / "status.json", {"time": now(), "phase": "evaluating", "failures": failures})
    evaluate(run, teacher, config)
    report_and_plot(run, config)
    write_json(run / "status.json", {"time": now(), "phase": "completed", "failures": failures,
                                      "no_post_result_tuning": True})
    print(f"Completed; failures={list(failures)}; results={run}", flush=True)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
