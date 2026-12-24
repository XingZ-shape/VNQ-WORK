"""Run management for the approved single-teacher E0-E3 pilot."""
from __future__ import annotations

import argparse
import atexit
import copy
import csv
import datetime as dt
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time
import traceback

import numpy as np

from .io import (append_event, atomic_npz, atomic_torch_save, hash_json,
                 json_safe, load_npz, read_json, require_identity, sha256_file, write_json)

ROOT = Path(__file__).resolve().parents[1]
MODELS = ("fp32", "minmax", "output_ptq")
HYPOTHESES = ("H0", "H1", "H2")


class _ConsoleTee:
    def __init__(self, original, handle):
        self.original, self.handle = original, handle

    def write(self, value):
        self.original.write(value)
        self.handle.write(value)
        self.handle.flush()
        return len(value)

    def flush(self):
        self.original.flush()
        self.handle.flush()

    def isatty(self):
        return False


def now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def source_files() -> list[Path]:
    return sorted(list((ROOT / "results_pilot").glob("*.py")) + list((ROOT / "tests").glob("test_results_pilot_*.py")) + [
        ROOT / "scripts/run_results_pilot.py", ROOT / "scripts/check_results_pilot_reproducibility.py",
        ROOT / "configs/results_pilot.json", ROOT / "pcjc_exp/models.py", ROOT / "pcjc_exp/pcjc.py",
        ROOT / "pcjc_exp/physics.py", ROOT / "pcjc_exp/_common.py",
        ROOT / "pcjc_exp/quantization.py", ROOT / "pcjc_exp/runtime/hard_weight.py",
        ROOT / "VNQ_Results_Experiment_Runbook.md"])


def snapshot_sources(run: Path) -> dict:
    manifest = {str(path.relative_to(ROOT)).replace("\\", "/"): sha256_file(path) for path in source_files()}
    digest = hash_json(manifest)
    destination = run / "source_snapshots" / digest
    for path in source_files():
        target = destination / path.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() and sha256_file(target) != sha256_file(path):
            raise ValueError("Source snapshot content mismatch")
        if not target.exists():
            shutil.copyfile(path, target)
    write_json(destination / "manifest.json", manifest)
    return {"sha256": digest, "manifest": manifest, "path": str(destination.relative_to(run)), "git_commit": None,
            "git_note": "Audit found an empty .git directory; content hashes identify the actual source."}


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    names = list(dict.fromkeys(key for row in rows for key in row))
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=names)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: (json.dumps(json_safe(value), ensure_ascii=False) if isinstance(value, (dict, list)) else json_safe(value)) for key, value in row.items()})
    os.replace(temporary, path)


def merge_csv(path: Path, rows: list[dict], keys: tuple[str, ...]) -> None:
    combined = {}
    if path.exists():
        with path.open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                combined[tuple(str(row[k]) for k in keys)] = row
    for row in rows:
        combined[tuple(str(row[k]) for k in keys)] = row
    write_csv(path, list(combined.values()))


def recover_uncommitted(path: Path, sidecar: Path, run: Path) -> None:
    """Keep an interrupted payload for audit, then rebuild from frozen inputs."""
    if not path.exists() or sidecar.exists():
        return
    if not path.resolve().is_relative_to(run.resolve()):
        raise ValueError("Uncommitted artifact is outside the run directory")
    digest = sha256_file(path)
    archived = path.with_name(path.name + ".uncommitted." + str(time.time_ns()))
    path.rename(archived)
    append_event(run / "logs/events.jsonl", {"time": now(), "status": "uncommitted_payload_preserved",
                 "path": str(path.relative_to(run)), "preserved_as": str(archived.relative_to(run)), "sha256": digest})


def acquire_run_lock(run: Path) -> None:
    import psutil
    lock = run / ".run.lock"
    if lock.exists():
        previous = read_json(lock)
        active = False
        try:
            process = psutil.Process(previous["pid"])
            active = abs(process.create_time() - previous["process_created"]) < .01
        except psutil.NoSuchProcess:
            pass
        if active:
            raise RuntimeError(f"Run already has an active process: {previous['pid']}")
        recover_uncommitted(lock, run / ".never_committed_lock_sidecar", run)
    identity = {"pid": os.getpid(), "process_created": psutil.Process().create_time(), "time": now()}
    with lock.open("x", encoding="utf-8") as handle:
        json.dump(identity, handle)

    def release():
        if lock.exists() and read_json(lock) == identity:
            lock.unlink()

    atexit.register(release)


def record_command(run: Path, args: argparse.Namespace, source: dict) -> None:
    command = list(getattr(sys, "orig_argv", [sys.executable, *sys.argv]))
    event = {"time": now(), "cwd": str(Path.cwd()), "argv": command,
             "mode": args.mode, "experiments": args.experiments, "source_sha256": source["sha256"]}
    append_event(run / "logs/commands.jsonl", event)
    # PowerShell representation, reconstructed from the real process argv.
    quoted = "& " + " ".join("'" + str(arg).replace("'", "''") + "'" for arg in command)
    with (run / "RUN_COMMANDS.md").open("a", encoding="utf-8") as handle:
        handle.write(f"\nExecuted at {event['time']} from `{event['cwd']}`:\n\n```powershell\n{quoted}\n```\n")


def configure_runtime(config: dict) -> dict:
    import torch
    import psutil
    torch.set_num_threads(config["runtime"]["torch_threads"])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    device = config["runtime"]["device"]
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Approved CUDA device unavailable; no silent device substitution")
    packages = {}
    for package in ("torch", "numpy", "scipy", "matplotlib", "pandas", "psutil"):
        packages[package] = importlib.metadata.version(package)
    return {"time": now(), "python": sys.version, "executable": sys.executable,
            "platform": platform.platform(), "packages": packages, "cuda_build": torch.version.cuda,
            "device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
            "gpu_memory_free_total": list(torch.cuda.mem_get_info()) if device == "cuda" else None,
            "cpu_physical": psutil.cpu_count(logical=False), "ram_available": psutil.virtual_memory().available,
            "disk_free": shutil.disk_usage(ROOT).free, "matmul_tf32": False, "cudnn_tf32": False,
            "amp": False, "deterministic_algorithms": True, "torch_threads": torch.get_num_threads(),
            "CUBLAS_WORKSPACE_CONFIG": os.environ.get("CUBLAS_WORKSPACE_CONFIG")}


def build_data(run: Path, pde: str, config: dict) -> dict[str, np.ndarray]:
    directory = run / pde
    directory.mkdir(parents=True, exist_ok=True)
    identity = {"pde": pde, "protocol_hash": hash_json(config), "data_config": config["data"]}
    require_identity(directory / "data_identity.json", identity)
    path = directory / "data.npz"
    digest_path = directory / "data_sha256.json"
    recover_uncommitted(path, digest_path, run)
    if path.exists():
        if not digest_path.exists() or read_json(digest_path)["sha256"] != sha256_file(path):
            raise ValueError(f"Data content mismatch: {path}")
        return load_npz(path)
    cfg = config["data"]
    rng = np.random.default_rng(cfg["calibration_seed"])
    validation_rng = np.random.default_rng(cfg["validation_seed"])
    batch_rng = np.random.default_rng(cfg["batch_seed"])
    arrays = {
        "calibration_interior": rng.random((cfg["calibration_points"], 2), dtype=np.float64).astype(np.float32),
        "boundary_t": rng.random((cfg["boundary_times"], 1), dtype=np.float64).astype(np.float32),
        "initial_x": rng.random((cfg["initial_points"], 1), dtype=np.float64).astype(np.float32),
        "validation": validation_rng.random((cfg["validation_points"], 2), dtype=np.float64).astype(np.float32),
        "calibration_batches": batch_rng.integers(0, cfg["calibration_points"], size=(config["quantization"]["steps"], config["quantization"]["batch"])),
    }
    atomic_npz(path, **arrays)
    write_json(digest_path, {"sha256": sha256_file(path)})
    return arrays


def phase(run: Path, name: str, function):
    started = time.perf_counter()
    print(f"[{now()}] START {name}", flush=True)
    event = {"time": now(), "phase": name, "status": "running"}
    write_json(run / "status.json", event)
    append_event(run / "logs/events.jsonl", event)
    try:
        value = function()
    except BaseException as exc:
        event.update(time=now(), status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                     elapsed_seconds=time.perf_counter() - started, exception=repr(exc), traceback=traceback.format_exc())
        write_json(run / "status.json", event)
        append_event(run / "logs/events.jsonl", event)
        print(f"[{now()}] {event['status'].upper()} {name}: {exc}", flush=True)
        raise
    event.update(time=now(), status="complete", elapsed_seconds=time.perf_counter() - started)
    append_event(run / "logs/events.jsonl", event)
    write_json(run / "status.json", event)
    print(f"[{now()}] DONE {name} ({event['elapsed_seconds']:.2f}s)", flush=True)
    return value


def numeric_controls(run: Path, config: dict, resume: bool) -> dict:
    from .numerics import run_numerical_controls
    identity = {"protocol_hash": hash_json(config), "numerics_sha256": sha256_file(ROOT / "results_pilot/numerics.py")}
    directory = run / "E0"
    directory.mkdir(exist_ok=True)
    require_identity(directory / "identity.json", identity)
    target = directory / "numerical_controls.json"
    if resume and target.exists():
        checks = read_json(target)
    else:
        checks = run_numerical_controls()
        write_json(target, checks)
    if checks.get("passed", checks.get("all_passed")) is not True:
        raise RuntimeError("E0 numerical controls failed; see E0/numerical_controls.json")
    return checks


def save_fp32_model(run: Path, pde: str, model, metadata: dict, config: dict) -> dict:
    from .networks import model_sha256
    path = run / pde / "fp32"
    path.mkdir(parents=True, exist_ok=True)
    identity = {"protocol_hash": hash_json(config), "task_id": config["pdes"][pde]["task_id"],
                "source_checkpoint_sha256": metadata.get("sha256", metadata.get("checkpoint_sha256", metadata.get("legacy_source_sha256"))), "model": "fp32"}
    require_identity(path / "artifact_identity.json", identity)
    checkpoint = path / "model.pt"
    integrity_path = path / "checkpoint_integrity.json"
    recover_uncommitted(checkpoint, integrity_path, run)
    state_hash = model_sha256(model)
    if checkpoint.exists():
        if not integrity_path.exists():
            raise ValueError("FP32 checkpoint has no verified integrity sidecar")
        integrity = read_json(integrity_path)
        if integrity["state_sha256"] != state_hash or integrity["sha256"] != sha256_file(checkpoint):
            raise ValueError("FP32 checkpoint state/content mismatch")
    if not checkpoint.exists():
        atomic_torch_save({k: value.detach().cpu() for k, value in model.state_dict().items()}, checkpoint)
        write_json(integrity_path, {"state_sha256": state_hash, "sha256": sha256_file(checkpoint)})
    result = {**metadata, "model": "fp32", "pde": pde, "state_sha256": state_hash, "artifact_sha256": sha256_file(checkpoint), "artifact_path": str(checkpoint.relative_to(run))}
    write_json(path / "artifact.json", result)
    return result


def get_models(run: Path, pde: str, config: dict, data: dict, resume: bool):
    from .networks import load_burgers, make_quantized, train_heat, evaluate_fields, boundary_metrics
    from .numerics import physical_metrics
    device = config["runtime"]["device"]
    cfg = copy.deepcopy(config)
    cfg["_identity"] = {"protocol_hash": hash_json(config), "pde": pde, "task_id": config["pdes"][pde]["task_id"]}
    if pde == "burgers":
        teacher, metadata = load_burgers(ROOT / config["burgers_teacher"]["path"], config["burgers_teacher"]["sha256"], device)
        metadata.update(seed=None, seed_evidence=config["burgers_teacher"]["seed_evidence"],
                        legacy_source_sha256=config["burgers_teacher"]["sha256"])
    else:
        teacher, metadata = phase(run, "E2.heat_teacher", lambda: train_heat(run / pde / "teacher_training", cfg, data, device, resume))
    metadata = save_fp32_model(run, pde, teacher, metadata, config)
    validation = validation_outputs(run, pde, "fp32", teacher, teacher, data, config)
    check_fields = evaluate_fields(teacher, pde, np.arange(64, dtype=np.float64) / 64,
                                  np.linspace(0, 1, 21), device, chunk=512)
    check_metrics, _ = physical_metrics(pde, check_fields, check_fields["u"])
    limit = config["burgers_teacher"]["quality_rel_l2_target"] if pde == "burgers" else config["teacher_training"]["quality_rel_l2_target"]
    quality = {**validation, **check_metrics, **boundary_metrics(teacher, pde, check_fields["t"], device),
               "relative_l2_target": limit, "meets_output_quality_target": validation["validation_rel_l2_to_exact"] <= limit,
               "source_checkpoint_sha256": metadata["artifact_sha256"],
               "note": "Quality targets do not certify operator accuracy; FP32 is identified and replayed as well"}
    write_json(run / pde / "teacher_quality.json", quality)
    atomic_npz(run / pde / "teacher_preflight_fields.npz", **check_fields)
    if pde == "burgers" and not quality["meets_output_quality_target"]:
        raise ValueError("Legacy Burgers teacher failed its predeclared task/quality check; no replacement is selected")
    if not np.isfinite(check_fields["u"]).all():
        raise ValueError("Nonfinite teacher outputs; quantization is blocked")
    teacher_hash = metadata["artifact_sha256"]
    result = {"fp32": (teacher, metadata)}
    for method in ("minmax", "output_ptq"):
        identity = {"protocol_hash": hash_json(config), "task_id": config["pdes"][pde]["task_id"],
                    "teacher_sha256": teacher_hash, "pde": pde, "method": method, "bits": 4}
        model, meta = phase(run, f"{pde}.{method}", lambda method=method, identity=identity: make_quantized(
            teacher, pde, method, run / pde / method, identity, cfg, data, device, resume))
        artifact = run / pde / method / "model.pt"
        if not artifact.exists():
            atomic_torch_save({k: value.detach().cpu() for k, value in model.state_dict().items()}, artifact)
        meta.update(teacher_sha256=teacher_hash, artifact_sha256=sha256_file(artifact), pde=pde, model=method,
                    artifact_path=str(artifact.relative_to(run)))
        write_json(run / pde / method / "artifact.json", meta)
        result[method] = (model, meta)
    return result


def cache_fields(run: Path, pde: str, name: str, model, metadata: dict, config: dict, level: str, resume: bool) -> dict:
    from .networks import evaluate_fields
    cfg = config["diagnostics"]
    nx, nt = (cfg["Nx"], cfg["Nt"]) if level == "base" else (cfg["fine_Nx"], cfg["fine_Nt"])
    directory = run / pde / name
    path = directory / ("fields.npz" if level == "base" else "fields_fine.npz")
    sidecar = path.with_suffix(".json")
    recover_uncommitted(path, sidecar, run)
    identity = {"protocol_hash": hash_json(config), "pde": pde, "model": name, "model_sha256": metadata["artifact_sha256"],
                "network_source_sha256": sha256_file(ROOT / "results_pilot/networks.py"), "Nx": nx, "Nt": nt}
    if resume and path.exists():
        saved = read_json(sidecar)
        if saved["identity"] != identity or saved["sha256"] != sha256_file(path):
            raise ValueError(f"Field identity/content mismatch: {path}")
        return load_npz(path)
    x = np.arange(nx, dtype=np.float64) / nx
    t = np.linspace(0, 1, nt, dtype=np.float64)
    fields = evaluate_fields(model, pde, x, t, config["runtime"]["device"], chunk=cfg["chunk"])
    atomic_npz(path, **fields)
    write_json(sidecar, {"identity": identity, "sha256": sha256_file(path), "diagnostic_note": "Continuous fixed FP32 weights cast to float64, with input AD; no requantization and no INT4 kernel claim"})
    return fields


def validation_outputs(run: Path, pde: str, name: str, model, teacher, data: dict, config: dict) -> dict:
    import torch
    from .networks import torch_exact
    xt = torch.from_numpy(data["validation"]).to(config["runtime"]["device"])
    values, targets, exact = [], [], []
    with torch.no_grad():
        for chunk in xt.split(config["diagnostics"]["chunk"]):
            values.append(model(chunk).cpu().numpy())
            targets.append(teacher(chunk).cpu().numpy())
            exact.append(torch_exact(pde, chunk).cpu().numpy())
    u, uf, ue = (np.concatenate(v).astype(np.float64) for v in (values, targets, exact))
    atomic_npz(run / pde / name / "validation_predictions.npz", xt=data["validation"], u=u, teacher=uf, exact=ue)
    return {"validation_mse_to_exact": float(np.mean((u - ue)**2)),
            "validation_mse_to_teacher": float(np.mean((u - uf)**2)),
            "validation_rel_l2_to_exact": float(np.linalg.norm(u - ue) / np.linalg.norm(ue))}


def get_replay(run: Path, pde: str, name: str, hypothesis: str, level: str, start: str,
               fields: dict, coefficients: dict, config: dict, resume: bool) -> tuple[dict, dict]:
    from .numerics import exact_fields, replay
    directory = run / pde / name / "replays"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{level}_{start}_{hypothesis}.npz"
    info_path = path.with_suffix(".json")
    recover_uncommitted(path, info_path, run)
    start_time = config["replay"]["matched_start"] if start == "matched" else 0.0
    index = int(np.argmin(np.abs(fields["t"] - start_time)))
    if abs(fields["t"][index] - start_time) > 1e-12:
        raise ValueError("Replay start missing from output grid")
    times = fields["t"][index:]
    u0 = fields["u"][index].copy() if start == "matched" else exact_fields(pde, fields["x"], np.array([0.0]))["u"][0]
    rcfg = config["replay"]
    rtol = rcfg["tight_rtol"] if level == "tight" else rcfg["rtol"]
    atol = rcfg["tight_atol"] if level == "tight" else rcfg["atol"]
    identity = {"pde": pde, "model": name, "hypothesis": hypothesis, "level": level, "start_kind": start,
                "protocol_hash": hash_json(config), "coefficients": coefficients,
                "initial_state_sha256": __import__("hashlib").sha256(u0.tobytes()).hexdigest(),
                "numerics_sha256": sha256_file(ROOT / "results_pilot/numerics.py"),
                "Nx": len(fields["x"]), "Nt": len(times), "rtol": rtol, "atol": atol, "max_step": rcfg["max_step"]}
    if resume and path.exists():
        saved = read_json(info_path)
        if saved["identity"] != json_safe(identity) or saved["sha256"] != sha256_file(path):
            raise ValueError(f"Replay identity/content mismatch: {path}")
        return load_npz(path), saved
    started = time.perf_counter()
    u, solver = replay(pde, fields["x"], times, u0, coefficients, rtol=rtol, atol=atol, max_step=rcfg["max_step"])
    saved_fields = {"x": fields["x"], "t": times, "u": u, "initial_state": u0}
    atomic_npz(path, **saved_fields)
    info = {"identity": identity, "sha256": sha256_file(path), "elapsed_seconds": time.perf_counter() - started, **solver}
    if not np.array_equal(saved_fields["u"][0], u0):
        if np.max(np.abs(saved_fields["u"][0] - u0)) > 1e-12:
            raise AssertionError("Solver changed common initial state")
    write_json(info_path, info)
    return saved_fields, info


def replay_error(saved: dict, target: dict, teacher_floor: float, info: dict) -> dict:
    indices = np.searchsorted(target["t"], saved["t"])
    difference = saved["u"] - target["u"][indices]
    masks = {"validation": (saved["t"] > .4 + 1e-12) & (saved["t"] <= .6 + 1e-12), "test": saved["t"] > .6 + 1e-12}
    row = {"status": info.get("status", "success" if np.isfinite(saved["u"]).all() else "failed"),
           "all_times_finite": bool(np.isfinite(saved["u"]).all()), "teacher_error_floor": teacher_floor,
           "solver_elapsed_seconds": info.get("elapsed_seconds"), "valid_time_count": int(np.isfinite(saved["u"]).all(axis=1).sum())}
    for key, mask in masks.items():
        row[key + "_mse"] = float(np.mean(difference[mask]**2)) if mask.any() and np.isfinite(difference[mask]).all() else None
    return row


def process_pde(run: Path, pde: str, config: dict, resume: bool, do_identification: bool) -> None:
    from .networks import boundary_metrics, precision_check
    from .numerics import physical_metrics, identify
    data = build_data(run, pde, config)
    models = get_models(run, pde, config, data, resume)
    teacher = models["fp32"][0]
    all_fields = {}
    rows = []
    equations = {}
    precision = {}
    for name in MODELS:
        model, metadata = models[name]
        coarse = phase(run, f"{pde}.{name}.fields", lambda: cache_fields(run, pde, name, model, metadata, config, "base", resume))
        fine = phase(run, f"{pde}.{name}.fields_fine", lambda: cache_fields(run, pde, name, model, metadata, config, "fine", resume))
        all_fields[name] = {"base": coarse, "fine": fine}
        metrics, trajectories = physical_metrics(pde, coarse, all_fields["fp32"]["base"]["u"])
        fine_metrics, _ = physical_metrics(pde, fine, all_fields["fp32"]["fine"]["u"])
        trajectories["t"] = coarse["t"]
        atomic_npz(run / pde / name / "trajectories.npz", **trajectories)
        validation = validation_outputs(run, pde, name, model, teacher, data, config)
        boundary = boundary_metrics(model, pde, coarse["t"], config["runtime"]["device"])
        precision[name] = precision_check(model, pde, data["validation"][:256], config["runtime"]["device"])
        row = {"pde": pde, "model": name, "pilot": True, "teacher_count": 1,
               "teacher_seed": 7 if pde == "heat" else None, "bits": 32 if name == "fp32" else 4,
               "model_sha256": metadata["artifact_sha256"], **metrics, **boundary, **validation}
        rows.append(row)
        write_json(run / pde / name / "metrics.json", row)
        write_json(run / pde / name / "metrics_fine.json", fine_metrics)
        if do_identification:
            equations[name] = identify(pde, coarse, rhos=tuple(config["identification"]["ridge_candidates"]))
            write_json(run / pde / name / "identified_equations.json", equations[name])
    write_json(run / pde / "precision_checks.json", precision)
    write_csv(run / pde / "metrics.csv", rows)
    # Pairing is based only on independent validation output error, never test physics.
    v = [row["validation_mse_to_exact"] for row in rows if row["model"] != "fp32"]
    relative_gap = abs(v[0] - v[1]) / max((v[0] + v[1]) / 2, config["diagnostics"]["ratio_absolute_floor"])
    write_json(run / pde / "validation_pairing.json", {"models": ["minmax", "output_ptq"],
               "metric": "validation_mse_to_exact", "relative_gap_denominator": "mean_of_pair", "relative_gap": relative_gap,
               "threshold": .1, "matched": relative_gap <= .1, "candidate_count": 2, "selection_uses_test": False})
    if not do_identification:
        return
    for name in MODELS:
        for h in HYPOTHESES:
            coefficients = equations[name][h]["coefficients"]
            reference = equations["fp32"][h]["coefficients"]
            equations[name][h]["coefficients_relative_to_teacher"] = {key: coefficients[key] - reference[key] for key in coefficients}
    write_json(run / pde / "identified_equations.json", equations)
    replay_rows = []
    convergence = []
    teacher_floor = float(np.mean((all_fields["fp32"]["base"]["u"] - all_fields["fp32"]["base"]["exact"])**2))
    for name in MODELS:
        saved_replays = {}
        for level in (("base", "fine", "tight") if pde == "burgers" else ("base", "fine")):
            fields = all_fields[name]["base" if level == "base" else "fine"]
            for start in ("matched", "physical"):
                family = []
                for h in HYPOTHESES:
                    saved, info = phase(run, f"{pde}.{name}.replay.{level}.{start}.{h}", lambda h=h: get_replay(
                        run, pde, name, h, level, start, fields, equations[name][h]["coefficients"], config, resume))
                    saved_replays[level, start, h] = saved
                    row = {"pde": pde, "model": name, "hypothesis": h, "start_kind": start, "level": level,
                           **replay_error(saved, fields, teacher_floor, info)}
                    family.append(row)
                baseline = family[0]["test_mse"]
                floor = max(config["diagnostics"]["ratio_absolute_floor"], teacher_floor * config["diagnostics"]["ratio_noise_floor_fraction_of_teacher_error"])
                for row in family:
                    row["improvement_vs_H0"] = 1 - row["test_mse"] / baseline if row["test_mse"] is not None and baseline is not None and baseline > 0 else None
                    row["improvement_interpretable"] = baseline is not None and baseline > floor
                    row["ratio_floor"] = floor
                replay_rows.extend(family)
                merge_csv(run / pde / "replay_metrics.csv", replay_rows, ("pde", "model", "hypothesis", "start_kind", "level"))
        for start in ("matched", "physical"):
            for h in HYPOTHESES:
                coarse = saved_replays["base", start, h]["u"]
                fine = saved_replays["fine", start, h]["u"][::2, ::2]
                grid_mse = float(np.mean((coarse - fine)**2)) if np.isfinite(coarse).all() and np.isfinite(fine).all() else None
                test_mask = saved_replays["base", start, h]["t"] > .6 + 1e-12
                grid_test_mse = float(np.mean((coarse[test_mask] - fine[test_mask])**2)) if grid_mse is not None else None
                tight_mse = None
                if pde == "burgers":
                    normal = saved_replays["fine", start, h]["u"]
                    tight = saved_replays["tight", start, h]["u"]
                    if np.isfinite(normal).all() and np.isfinite(tight).all():
                        tight_mse = float(np.mean((normal - tight)**2))
                err = next(r["test_mse"] for r in replay_rows if r["model"] == name and r["hypothesis"] == h and r["start_kind"] == start and r["level"] == "base")
                h0_err = next(r["test_mse"] for r in replay_rows if r["model"] == name and r["hypothesis"] == "H0" and r["start_kind"] == start and r["level"] == "base")
                explained = abs(h0_err - err) if h0_err is not None and err is not None else None
                convergence.append({"pde": pde, "model": name, "hypothesis": h, "start_kind": start,
                    "coarse_fine_mse": grid_mse, "coarse_fine_test_mse": grid_test_mse,
                    "fine_tight_tolerance_mse": tight_mse, "base_test_mse": err,
                    "absolute_explained_test_mse": explained,
                    "grid_error_relative_to_explained_effect": grid_test_mse / explained if grid_test_mse is not None and explained is not None and explained > 0 else None,
                    "grid_error_relative_to_target_error": grid_mse / err if grid_mse is not None and err is not None and err > 0 else None,
                    "numerically_resolved": grid_mse is not None and err is not None and grid_mse < max(1e-12, .01 * err) and (pde != "burgers" or (tight_mse is not None and tight_mse < max(1e-12, .01 * err)))})
    for name in MODELS:
        candidates = [r for r in replay_rows if r["model"] == name and r["start_kind"] == "matched" and r["level"] == "base" and r["validation_mse"] is not None]
        selected = min(candidates, key=lambda r: (r["validation_mse"], HYPOTHESES.index(r["hypothesis"]))) if candidates else None
        equations[name]["selected_complexity"] = selected["hypothesis"] if selected else None
        equations[name]["selection_uses_test"] = False
    write_json(run / pde / "identified_equations.json", equations)
    write_json(run / pde / "solver_checks.json", convergence)


def aggregate(run: Path) -> None:
    metric_rows, replay_rows, equations, checks = [], [], {}, {}
    for pde in ("burgers", "heat"):
        for name in MODELS:
            path = run / pde / name / "metrics.json"
            if path.exists():
                metric_rows.append(read_json(path))
        path = run / pde / "replay_metrics.csv"
        if path.exists():
            with path.open(encoding="utf-8", newline="") as handle:
                replay_rows.extend(csv.DictReader(handle))
        path = run / pde / "identified_equations.json"
        if path.exists():
            equations[pde] = read_json(path)
        path = run / pde / "solver_checks.json"
        if path.exists():
            checks[pde] = read_json(path)
    write_csv(run / "metrics.csv", metric_rows)
    write_csv(run / "replay_metrics.csv", replay_rows)
    write_json(run / "identified_equations.json", equations)
    write_json(run / "solver_checks.json", checks)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/results_pilot.json")
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--mode", choices=("audit", "pilot", "plot-only"), default="pilot")
    parser.add_argument("--experiments", default="E0,E1,E2,E3")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if (args.resume or args.mode == "plot-only") and args.run_dir is None:
        parser.error("--resume and --mode plot-only require an explicit --run-dir")
    config = read_json(args.config.resolve())
    experiments = set(args.experiments.split(","))
    if not experiments <= {"E0", "E1", "E2", "E3"}:
        parser.error("Only the approved E0-E3 scope is supported")
    run = args.run_dir.resolve() if args.run_dir else ROOT / "results_story" / (dt.datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + hash_json(config)[:12])
    if run.exists() and (run / "config.json").exists() and not args.resume and args.mode != "plot-only":
        raise FileExistsError("Existing run requires --resume; outputs will not be overwritten")
    run.mkdir(parents=True, exist_ok=True)
    acquire_run_lock(run)
    (run / "logs").mkdir(exist_ok=True)
    console = (run / "logs/console.log").open("a", encoding="utf-8", buffering=1)
    sys.stdout = _ConsoleTee(sys.stdout, console)
    sys.stderr = _ConsoleTee(sys.stderr, console)
    require_identity(run / "config.json", config)
    source = snapshot_sources(run)
    record_command(run, args, source)
    print(f"RUN_DIR={run}", flush=True)
    if args.mode == "plot-only":
        from .plotting import make_figures
        phase(run, "plot-only", lambda: make_figures(run))
        return
    environment = configure_runtime(config)
    provenance_path = run / "provenance.json"
    provenance = read_json(provenance_path) if provenance_path.exists() else {"created_at": now(), "run_id": run.name, "protocol_hash": hash_json(config), "scope": "single_teacher_E0_E3_pilot"}
    provenance.update(environment=environment, latest_source=source, updated_at=now(),
                      teacher_seed_note=config["burgers_teacher"]["seed_evidence"],
                      teacher_and_quantizer_time_domain=[0, 1], identification_is_not_network_extrapolation=True)
    write_json(provenance_path, provenance)
    phase(run, "E0.numerical_controls", lambda: numeric_controls(run, config, args.resume))
    if args.mode == "audit":
        return
    for pde, relevant in (("burgers", {"E1", "E3"}), ("heat", {"E2"})):
        if experiments & relevant:
            phase(run, pde, lambda pde=pde: process_pde(run, pde, config, args.resume, pde == "heat" or "E3" in experiments))
            aggregate(run)
    aggregate(run)
    from .plotting import make_figures
    phase(run, "figures", lambda: make_figures(run))
    write_json(run / "status.json", {"time": now(), "phase": "pilot", "status": "complete", "scope": sorted(experiments), "note": "Protocol completion does not imply that scientific hypotheses were supported"})


if __name__ == "__main__":
    main()
