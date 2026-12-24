"""Audit and summarize saved Results pilot artifacts without model imports.

This module reads only the selected run and never trains, infers, fits an
equation, or reruns a solver.  Solver comparisons use saved float64 arrays.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path
import sys

import numpy as np

from .io import hash_json, json_safe, write_json

PDES = ("burgers", "heat")
MODELS = ("fp32", "minmax", "output_ptq")
HYPOTHESES = ("H0", "H1", "H2")
STARTS = ("matched", "physical")
LABELS = {"fp32": "FP32", "minmax": "MinMax W4A32", "output_ptq": "Output-PTQ W4A32"}


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _number(value) -> float | None:
    try:
        result = float(value)
    except (ValueError, TypeError):
        return None
    return result if math.isfinite(result) else None


def _fmt(value) -> str:
    result = _number(value)
    return "—" if result is None else f"{result:.5g}"


def _cell(value) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")


def _table(headers: list[str], rows: list[list]) -> list[str]:
    return ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |",
            *["| " + " | ".join(_cell(value) for value in row) + " |" for row in rows], ""]


def _mse(first: np.ndarray, second: np.ndarray) -> float | None:
    if first.shape != second.shape or first.size == 0 or not np.isfinite(first).all() or not np.isfinite(second).all():
        return None
    with np.errstate(over="ignore", invalid="ignore"):
        value = float(np.mean((first-second)**2))
    return value if math.isfinite(value) else None


def _indices(available: np.ndarray, requested: np.ndarray) -> np.ndarray:
    if available.ndim != 1 or requested.ndim != 1 or len(available) == 0:
        raise ValueError("Invalid saved coordinate vectors")
    positions = np.searchsorted(available, requested)
    if np.any(positions >= len(available)) or not np.allclose(available[positions], requested, rtol=0, atol=1e-12):
        raise ValueError("Saved grids do not contain the requested common coordinates")
    return positions


def _on_grid(source: dict, target: dict) -> np.ndarray:
    return source["u"][np.ix_(_indices(source["t"], target["t"]), _indices(source["x"], target["x"]))]


def _test_mask(times: np.ndarray) -> np.ndarray:
    # Match the frozen split while excluding the representation of exactly .6.
    return times > 0.6 + 64*np.finfo(np.float64).eps*max(1.0, float(np.max(np.abs(times))))


class _Audit:
    def __init__(self, root: Path):
        self.root = root.resolve()
        self.issues: list[dict] = []
        self.hashes: dict[str, str] = {}
        self.config = self.read("config.json", required=True) or {}
        self.protocol_hash = hash_json(self.config)
        self.models: dict[tuple, dict] = {}
        self.fields: dict[tuple, dict] = {}
        self.replays: dict[tuple, tuple[dict, dict, dict]] = {}
        self.records: list[dict] = []

    def path(self, relative: str) -> Path:
        path = (self.root / relative).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError(f"Artifact path leaves the selected run: {relative}")
        return path

    def issue(self, relative: str, message: str, required: bool = True) -> None:
        item = {"path": relative, "message": message, "required": required}
        if item not in self.issues:
            self.issues.append(item)

    def read(self, relative: str, required: bool = False):
        try:
            return json.loads(self.path(relative).read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError) as exc:
            if required:
                self.issue(relative, f"Unavailable JSON: {exc}")
            return None

    def digest(self, relative: str) -> str:
        if relative not in self.hashes:
            self.hashes[relative] = _sha(self.path(relative))
        return self.hashes[relative]

    def checked_npz(self, relative: str, expected: dict, required: bool = True) -> tuple[dict, dict, dict] | None:
        record = {"path": relative, "present": self.path(relative).is_file(), "verified": False}
        self.records.append(record)
        sidecar = str(Path(relative).with_suffix(".json")).replace("\\", "/")
        info = self.read(sidecar, required=required)
        if not record["present"] or not isinstance(info, dict):
            if required and not record["present"]:
                self.issue(relative, "Missing saved array artifact")
            return None
        record.update(sidecar=sidecar, status=info.get("status", "saved"))
        try:
            record["sha256"] = self.digest(relative)
            if info.get("sha256") != record["sha256"]:
                raise ValueError("NPZ checksum differs from its sidecar")
            identity = info.get("identity", {})
            for key, value in expected.items():
                if identity.get(key) != value:
                    raise ValueError(f"Identity mismatch for {key}")
            with np.load(self.path(relative), allow_pickle=False) as archive:
                arrays = {key: archive[key] for key in archive.files}
            for key in ("x", "t", "u"):
                if key not in arrays:
                    raise ValueError(f"Missing array {key}")
            if arrays["u"].shape != (len(arrays["t"]), len(arrays["x"])):
                raise ValueError("Expected u.shape == (Nt, Nx)")
            if identity.get("Nx", identity.get("nx")) != len(arrays["x"]) or ("Nt" in identity and identity["Nt"] != len(arrays["t"])):
                raise ValueError("Grid dimensions differ from the identity")
            if "/replays/" in relative and "initial_state" not in arrays:
                raise ValueError("Replay is missing its supplied initial state")
            if "output_times_sha256" in identity and hashlib.sha256(arrays["t"].tobytes()).hexdigest() != identity["output_times_sha256"]:
                raise ValueError("Saved Radau output times differ from their identity")
            if "initial_state" in arrays:
                initial = arrays["initial_state"]
                initial_hash = hashlib.sha256(initial.tobytes()).hexdigest()
                record["initial_state_sha256"] = initial_hash
                if identity.get("initial_state_sha256") != initial_hash or not np.array_equal(arrays["u"][0], initial):
                    raise ValueError("Saved replay initial state does not match its identity/first sample")
                if info.get("subsequent_samples_returned_by_solver") == 0 and not np.isnan(arrays["u"][1:]).all():
                    raise ValueError("Aborted solver claims no subsequent samples but contains a non-NaN tail")
            record["all_times_finite"] = bool(np.isfinite(arrays["u"]).all())
            record["valid_time_count"] = int(np.isfinite(arrays["u"]).all(axis=1).sum())
            record["solver_success"] = bool(info.get("success", info.get("status") == "success")) and record["all_times_finite"]
            record["verified"] = True
            return arrays, info, record
        except (OSError, ValueError, TypeError, KeyError, IndexError) as exc:
            self.issue(relative, str(exc), required)
            record["error"] = str(exc)
            return None

    def collect(self) -> dict:
        provenance = self.read("provenance.json", required=True) or {}
        if provenance.get("protocol_hash") != self.protocol_hash:
            self.issue("provenance.json", "Protocol hash differs from config.json")
        source = provenance.get("latest_source", {})
        manifest = source.get("manifest", {})
        if not manifest or source.get("sha256") != hash_json(manifest):
            self.issue("provenance.json", "Source snapshot manifest is absent or has a wrong digest")
        for relative, digest in manifest.items():
            snapshot = f"{source.get('path', '')}/{relative}"
            try:
                if self.digest(snapshot) != digest:
                    self.issue(snapshot, "Saved source snapshot checksum mismatch")
            except (OSError, ValueError) as exc:
                self.issue(snapshot, str(exc))
        controls = self.read("E0/numerical_controls.json", required=True) or {}
        if controls.get("passed", controls.get("all_passed")) is not True:
            self.issue("E0/numerical_controls.json", "E0 has not passed")
        for pde in PDES:
            for model in MODELS:
                directory = f"{pde}/{model}"
                artifact = self.read(f"{directory}/artifact.json", required=True)
                record = {"path": f"{directory}/model.pt", "kind": "model", "present": self.path(f"{directory}/model.pt").is_file(), "verified": False}
                self.records.append(record)
                if artifact and record["present"]:
                    try:
                        digest = self.digest(record["path"])
                        record["sha256"] = digest
                        if artifact.get("artifact_sha256") != digest or artifact.get("pde") != pde or artifact.get("model") != model:
                            raise ValueError("Model artifact checksum/PDE/name mismatch")
                        if model == "fp32":
                            model_identity = self.read(f"{directory}/artifact_identity.json", required=True) or {}
                        else:
                            model_identity = artifact.get("identity", {}).get("provided_identity", {})
                            if model_identity.get("teacher_sha256") != self.models.get((pde, "fp32"), {}).get("artifact_sha256"):
                                raise ValueError("Quantized artifact refers to another teacher")
                        if model_identity.get("protocol_hash") != self.protocol_hash or model_identity.get("task_id") != self.config.get("pdes", {}).get(pde, {}).get("task_id"):
                            raise ValueError("Model protocol/task identity mismatch")
                        record["verified"] = True
                        self.models[pde, model] = artifact
                    except (OSError, ValueError) as exc:
                        self.issue(record["path"], str(exc))
                else:
                    self.issue(record["path"], "Missing model or model artifact sidecar")
                for level in ("base", "fine"):
                    relative = f"{directory}/fields{'_fine' if level == 'fine' else ''}.npz"
                    expected = {"protocol_hash": self.protocol_hash, "pde": pde, "model": model}
                    if artifact:
                        expected["model_sha256"] = artifact.get("artifact_sha256")
                    saved = self.checked_npz(relative, expected)
                    if saved:
                        if not all(key in saved[0] for key in ("exact", "forcing", "u_fp32", "ut", "ux", "uxx", "uxxx")):
                            self.issue(relative, "Missing actual FP32 output or float64 operator diagnostics")
                        self.fields[pde, model, level] = saved[0]
                self.read(f"{directory}/metrics.json", required=True)
                self.read(f"{directory}/identified_equations.json", required=True)
                for level in (("base", "fine", "tight") if pde == "burgers" else ("base", "fine")):
                    for start in STARTS:
                        for hypothesis in HYPOTHESES:
                            relative = f"{directory}/replays/{level}_{start}_{hypothesis}.npz"
                            saved = self.checked_npz(relative, {"protocol_hash": self.protocol_hash, "pde": pde,
                                "model": model, "hypothesis": hypothesis, "level": level, "start_kind": start})
                            if saved:
                                self.replays[pde, model, hypothesis, level, start] = saved
        groups = defaultdict(list)
        for (pde, model, hypothesis, level, start), saved in self.replays.items():
            groups[pde, model, level, start].append(saved[2].get("initial_state_sha256"))
        for key, hashes in groups.items():
            if len(set(hashes)) != 1:
                self.issue("/".join(key), "H0/H1/H2 did not share exactly the same supplied initial state")
        catalog = self.read("figures/figure_catalog.json", required=True) or {}
        if catalog.get("complete_expected_panels") is not True:
            self.issue("figures/figure_catalog.json", "Not all expected figure panels are available")
        figure_checks = []
        for figure in catalog.get("figures", []):
            check = {"name": figure.get("name"), "source_checks": [], "output_checks": []}
            for relative in figure.get("source_paths", []):
                try:
                    okay = self.digest(relative) == figure.get("source_sha256", {}).get(relative)
                except (OSError, ValueError):
                    okay = False
                check["source_checks"].append({"path": relative, "verified": okay})
                if not okay:
                    self.issue(relative, f"Figure source missing or changed since plotting: {figure.get('name')}")
            for relative in figure.get("files", []):
                okay = self.path(relative).is_file()
                check["output_checks"].append({"path": relative, "present": okay})
                if not okay:
                    self.issue(relative, "Missing cataloged figure output")
            figure_checks.append(check)
        # Radau remains supplementary. Its files never replace a BDF record.
        radau = {}
        for pde in PDES:
            for model in MODELS:
                directory = self.path(f"{pde}/{model}/replays")
                if not directory.exists():
                    continue
                for path in sorted(directory.glob("radau_*.npz")):
                    relative = path.relative_to(self.root).as_posix()
                    saved = self.checked_npz(relative, {"pde": pde, "model": model}, required=True)
                    if saved:
                        identity = saved[1].get("identity", {})
                        linked_ok = True
                        tokens = path.stem.split("_")
                        level = identity.get("level", tokens[1])
                        if str(level).startswith("radau_"):
                            level = str(level).removeprefix("radau_")
                        start = identity.get("start_kind", tokens[2])
                        hypothesis = identity.get("hypothesis", tokens[-1])
                        bdf_relative = f"{pde}/{model}/replays/{level}_{start}_{hypothesis}.npz"
                        for key, linked in (("bdf_input_sha256", bdf_relative),
                                            ("bdf_info_sha256", str(Path(bdf_relative).with_suffix(".json"))),
                                            ("identified_equations_sha256", f"{pde}/identified_equations.json")):
                            if identity.get(key) != self.digest(linked):
                                self.issue(relative, f"Radau linked artifact checksum mismatch: {key}")
                                linked_ok = False
                        bdf = self.replays.get((pde, model, hypothesis, str(level), str(start)))
                        if bdf and (identity.get("coefficients") != bdf[1]["identity"].get("coefficients") or not np.array_equal(saved[0]["initial_state"], bdf[0]["initial_state"])):
                            self.issue(relative, "Radau changed the frozen equation coefficients or supplied initial state")
                            linked_ok = False
                        if not linked_ok:
                            saved[2]["verified"] = False
                        radau[pde, model, hypothesis, str(level), str(start)] = saved
        raw = []
        for path in sorted(self.root.rglob("*.npz")):
            relative = path.relative_to(self.root).as_posix()
            raw.append({"path": relative, "bytes": path.stat().st_size, "sha256": self.digest(relative)})
        required_replays = [record for record in self.records if "/replays/" in record["path"] and "/radau_" not in record["path"]]
        model_records = [record for record in self.records if record.get("kind") == "model"]
        field_records = [record for record in self.records if Path(record["path"]).name in {"fields.npz", "fields_fine.npz"}]
        complete = not any(issue["required"] for issue in self.issues)
        inventory = {"schema_version": 1, "run_id": self.root.name, "complete": complete,
                     "protocol_sha256": self.protocol_hash, "config_file_sha256": self.digest("config.json") if self.path("config.json").exists() else None,
                     "expected_models": 6, "verified_models": sum(r["verified"] for r in model_records),
                     "expected_field_archives": 12, "verified_field_archives": sum(r["verified"] for r in field_records),
                     "expected_primary_replays": 90, "present_primary_replays": sum(r["present"] for r in required_replays),
                     "verified_primary_replays": sum(r["verified"] for r in required_replays),
                     "successful_primary_replays": sum(bool(r.get("solver_success")) for r in required_replays),
                     "supplementary_radau_records": len(radau),
                     "successful_supplementary_radau_records": sum(_usable(saved) for saved in radau.values()),
                     "completion_definition": "All required artifacts and figure sources verified; a documented failed solver is an existing record, not a successful solve",
                     "initial_state_groups_checked": len(groups), "artifacts": self.records,
                     "raw_npz_archives": raw, "figure_checks": figure_checks, "issues": self.issues,
                     "source_snapshot": source, "e0_passed": controls.get("passed", controls.get("all_passed")),
                     "solver_crosscheck_available": self.path("solver_crosscheck.json").is_file()}
        return {"inventory": inventory, "catalog": catalog, "controls": controls, "radau": radau,
                "crosscheck": self.read("solver_crosscheck.json"), "provenance": provenance,
                "reproducibility": self.read("E0/reproducibility_checks.json") or {},
                "filter_mapping": self.read("candidate_filter_mapping.json") or {}}


def _usable(saved: tuple | None) -> bool:
    return bool(saved and saved[2].get("verified") and saved[2].get("solver_success"))


def _error_to_target(audit: _Audit, key: tuple, collection: dict) -> float | None:
    saved = collection.get(key)
    if not _usable(saved):
        return None
    pde, model, _, level, _ = key
    target = audit.fields.get((pde, model, "base" if level == "base" else "fine"))
    if target is None:
        return None
    try:
        aligned = _on_grid(target, saved[0])
        mask = _test_mask(saved[0]["t"])
        return _mse(saved[0]["u"][mask], aligned[mask])
    except (ValueError, IndexError):
        return None


def _compare(first: tuple | None, second: tuple | None) -> float | None:
    if not _usable(first) or not _usable(second):
        return None
    try:
        aligned = _on_grid(second[0], first[0])
        mask = _test_mask(first[0]["t"])
        return _mse(first[0]["u"][mask], aligned[mask])
    except (ValueError, IndexError):
        return None


def _cross_term_bound(audit: _Audit, first_key: tuple, second_key: tuple) -> float | None:
    first, second = audit.replays.get(first_key), audit.replays.get(second_key)
    if not _usable(first) or not _usable(second):
        return None
    pde, model, _, level, _ = first_key
    target_a = audit.fields.get((pde, model, "base" if level == "base" else "fine"))
    target_b = audit.fields.get((pde, model, "base" if second_key[3] == "base" else "fine"))
    if target_a is None or target_b is None:
        return None
    try:
        mask = _test_mask(first[0]["t"])
        error_a = (first[0]["u"] - _on_grid(target_a, first[0]))[mask]
        error_b = (_on_grid(second[0], first[0]) - _on_grid(target_b, first[0]))[mask]
        difference_mse = _mse(error_a, error_b)
        target_mse = _mse(error_a, np.zeros_like(error_a))
        if difference_mse is None or target_mse is None:
            return None
        return 2*math.sqrt(target_mse*difference_mse) + difference_mse
    except (ValueError, IndexError):
        return None


def _solver_evidence(audit: _Audit, supplements: dict) -> dict:
    rows = []
    fraction = 0.01
    floor = float(audit.config.get("diagnostics", {}).get("ratio_absolute_floor", 1e-12))
    for pde in PDES:
        for model in MODELS:
            for start in STARTS:
                for hypothesis in HYPOTHESES:
                    keys = {level: (pde, model, hypothesis, level, start) for level in ("base", "fine", "tight")}
                    errors = {level: _error_to_target(audit, key, audit.replays) for level, key in keys.items()}
                    h0_errors = {level: _error_to_target(audit, (pde, model, "H0", level, start), audit.replays) for level in keys}
                    deltas = {level: h0_errors[level] - errors[level] if h0_errors[level] is not None and errors[level] is not None else None for level in keys}
                    ratios = {level: deltas[level]/h0_errors[level] if deltas[level] is not None and h0_errors[level] > 0 else None for level in keys}
                    coarse_fine = _compare(audit.replays.get(keys["base"]), audit.replays.get(keys["fine"]))
                    fine_tight = _compare(audit.replays.get(keys["fine"]), audit.replays.get(keys["tight"])) if pde == "burgers" else None
                    delta = deltas["base"]
                    magnitude = abs(delta) if delta is not None else None
                    scale_change = abs(deltas["base"]-deltas["fine"]) if deltas["base"] is not None and deltas["fine"] is not None else None
                    sign_stable = bool(deltas["base"]*deltas["fine"] > 0) if deltas["base"] is not None and deltas["fine"] is not None else None
                    needed_errors = [coarse_fine] + ([fine_tight] if pde == "burgers" else [])
                    # A small field error alone does not bound an error-MSE change.
                    # Include the observed D0-DH change across grids/tolerances.
                    tight_delta_change = abs(deltas["fine"]-deltas["tight"]) if deltas["fine"] is not None and deltas["tight"] is not None else None
                    effect_checks = [scale_change] + ([tight_delta_change] if pde == "burgers" else [])
                    cross_bounds = {}
                    for first_level, second_level, label in (("base", "fine", "coarse_fine"), ("fine", "tight", "fine_tight")):
                        h_bound = _cross_term_bound(audit, keys[first_level], keys[second_level])
                        h0_bound = _cross_term_bound(audit, (pde, model, "H0", first_level, start), (pde, model, "H0", second_level, start))
                        cross_bounds[label] = h_bound+h0_bound if h_bound is not None and h0_bound is not None else None
                    needed_bounds = [cross_bounds["coarse_fine"]] + ([cross_bounds["fine_tight"]] if pde == "burgers" else [])
                    adequate = None
                    precise = None
                    if hypothesis != "H0" and magnitude is not None and magnitude > floor and all(v is not None for v in needed_errors+effect_checks+needed_bounds):
                        adequate = bool(sign_stable and sum(needed_bounds) < magnitude and all(v < magnitude for v in effect_checks))
                        precise = bool(adequate and sum(needed_bounds) < fraction*magnitude and all(v < fraction*magnitude for v in effect_checks))
                    trajectory_resolved = None
                    if errors["base"] is not None and all(v is not None for v in needed_errors):
                        trajectory_resolved = bool(all(v < max(floor, fraction*errors["base"]) for v in needed_errors))
                    row = {"pde": pde, "model": model, "hypothesis": hypothesis, "start_kind": start,
                           "test_mse_to_target": errors, "h0_test_mse_to_target": h0_errors,
                           "absolute_improvement_signed_D0_minus_DH": deltas, "relative_improvement": ratios,
                           "base_improvement_magnitude": magnitude, "coarse_fine_test_mse": coarse_fine,
                           "fine_tight_test_mse": fine_tight, "absolute_improvement_change_base_to_fine": scale_change,
                           "absolute_improvement_change_fine_to_tight": tight_delta_change,
                           "improvement_sign_stable_across_grids": sign_stable,
                           "coarse_fine_relative_to_improvement_magnitude": coarse_fine/magnitude if coarse_fine is not None and magnitude is not None and magnitude > floor else None,
                           "fine_tight_relative_to_improvement_magnitude": fine_tight/magnitude if fine_tight is not None and magnitude is not None and magnitude > floor else None,
                           "trajectory_resolution_sufficient": trajectory_resolved,
                           "mechanism_effect_resolution_sufficient": adequate,
                           "mechanism_effect_precise_at_one_percent": precise,
                           "cross_term_bounds_on_D0_minus_DH": cross_bounds,
                           "combined_cross_term_bound_relative_to_effect": sum(needed_bounds)/magnitude if magnitude is not None and magnitude > floor and all(v is not None for v in needed_bounds) else None,
                           "positive_test_improvement": bool(delta > 0) if delta is not None else None,
                           "primary_statuses": {level: audit.replays[key][1].get("status", "unknown") if key in audit.replays else "missing" for level, key in keys.items() if level != "tight" or pde == "burgers"}}
                    radau = {level: supplements.get(key) for level, key in keys.items()}
                    if any(radau.values()):
                        radau_errors = {level: _error_to_target(audit, key, supplements) for level, key in keys.items() if key in supplements}
                        row["radau_separate_evidence"] = {
                            "test_mse_to_target": radau_errors,
                            "absolute_improvement_signed_D0_minus_DH_using_primary_H0": {level: h0_errors[level]-value if h0_errors[level] is not None and value is not None else None for level, value in radau_errors.items()},
                            "relative_improvement_using_primary_H0": {level: 1-value/h0_errors[level] if h0_errors[level] is not None and h0_errors[level] > 0 and value is not None else None for level, value in radau_errors.items()},
                            "coarse_fine_test_mse": _compare(radau["base"], radau["fine"]),
                            "bdf_radau_test_mse": {level: _compare(audit.replays.get(key), radau[level]) for level, key in keys.items() if radau[level]},
                            "statuses": {level: saved[1].get("status", "unknown") for level, saved in radau.items() if saved},
                            "tolerances": {level: {key: saved[1].get("identity", {}).get(key) for key in ("rtol", "atol", "max_step")} for level, saved in radau.items() if saved},
                            "does_not_replace_primary_bdf_failure": True}
                    rows.append(row)
    failures = [{"path": record["path"], "status": info.get("status"), "message": info.get("message"),
                 "elapsed_seconds": info.get("elapsed_seconds"), "n_completed": info.get("n_completed"),
                 "subsequent_samples_returned_by_solver": info.get("subsequent_samples_returned_by_solver"),
                 "all_times_finite": record.get("all_times_finite")}
                for _, info, record in audit.replays.values() if not record.get("solver_success")]
    return {"schema_version": 1, "run_id": audit.root.name, "protocol_sha256": audit.protocol_hash,
            "computed_from": "Saved NPZ arrays, independently of runner solver_checks.json and replay_metrics.csv",
            "test_interval": "t > 0.6 (float64 boundary tolerance), through t=1",
            "comparison_grid": "Exact common saved times and spatial nodes; no interpolation or network evaluation",
            "resolution_fraction": fraction, "absolute_floor": floor,
            "resolution_rule_role": "Descriptive numerical evidence audit, not hypothesis/regularization selection or a confidence interval",
            "mechanism_rule": "Nonzero D0-DH keeps its sign across grids. Sum the cross-term bounds for H0 and H: |D(v+e)-D(v)| <= 2 sqrt(D(v)*mean(e^2)) + mean(e^2), using residual vectors on common TEST nodes. The combined grid/tolerance bound and observed D0-DH changes must be below the effect magnitude; one-percent precision is reported separately. Burgers needs primary BDF fine/tight evidence; missing gives null. This bounds differences between saved discrete solutions, not error against the unknown exact effective-PDE solution.",
            "primary_failures": failures, "rows": rows}


def _render(audit: _Audit, collected: dict, evidence: dict) -> str:
    inventory, config = collected["inventory"], audit.config
    lines = ["# E0–E3 pilot 实验报告", "", f"运行：`{audit.root.name}`。存档核验状态：**{'完整' if inventory['complete'] else '未完整 / partial'}**。",
             "每个 PDE 只有一个教师；Burgers 历史教师种子未验证，heat 新教师种子为 7。没有独立重复、置信区间或显著性检验。实验完成不等于假设成立。", "",
             f"已核验模型 {inventory['verified_models']}/6、诊断场 {inventory['verified_field_archives']}/12、预定回放 {inventory['verified_primary_replays']}/90；其中成功求解 {inventory['successful_primary_replays']} 个。失败记录的存在不计为成功求解。",
             f"补充 Radau 存档 {inventory.get('supplementary_radau_records', 0)} 个，成功 {inventory.get('successful_supplementary_radau_records', 0)} 个；与原 BDF 成败分别计数。",
             "详见 [artifact_inventory.json](artifact_inventory.json)、[solver_evidence.json](solver_evidence.json)、[原始配置](config.json)。", ""]
    pairs = {pde: audit.read(f"{pde}/validation_pairing.json") or {} for pde in PDES}
    if all(pair.get("matched") is False for pair in pairs.values()):
        lines += ["**主要结果：E1 Burgers 没有达到验证输出 MSE 相近的配对阈值，因此没有获得 matched-pair 对照。** heat 的额外配对检查也未达到该阈值。", ""]
    indexed = {(r['pde'], r['model'], r['hypothesis']): r for r in evidence['rows'] if r['start_kind'] == 'matched'}
    def improvement(pde, model, hypothesis):
        value = indexed.get((pde, model, hypothesis), {}).get('relative_improvement', {}).get('base')
        return '尚缺' if value is None else f'{100*value:+.2f}%'
    if any(indexed.get((pde, model, 'H2'), {}).get('relative_improvement', {}).get('base') is not None for pde in PDES for model in MODELS):
        lines += [f"matched 测试回放：heat H2 对 MinMax/Output 的改善分别为 **{improvement('heat', 'minmax', 'H2')} / {improvement('heat', 'output_ptq', 'H2')}**。Burgers MinMax H1/H2 为 **{improvement('burgers', 'minmax', 'H1')} / {improvement('burgers', 'minmax', 'H2')}**，Output H1/H2 为 **{improvement('burgers', 'output_ptq', 'H1')} / {improvement('burgers', 'output_ptq', 'H2')}**。这些方向不一致，不支持“有效方程普遍改善”的结论。", ""]
    heat_quality = audit.read("heat/teacher_quality.json") or {}
    if heat_quality.get("meets_output_quality_target") is False:
        lines += [f"**heat 教师质量目标未达到**：验证 relL2={_fmt(heat_quality.get('validation_rel_l2_to_exact'))}，阈值={_fmt(heat_quality.get('relative_l2_target'))}；heat 的量化结果应在此限制下解释。", ""]
    lines += ["## E0 与真实配置", ""]
    if config.get("pdes"):
        lines += ["两任务均为 x∈[0,1) 周期边界、t∈[0,1]。方程使用演化侧符号：heat 为 u_t=nu·u_xx+c1·u_x+c3·u_xxx；Burgers 为 u_t=−a·u·u_x+nu·u_xx+c1·u_x+c3·u_xxx+f0。H0 固定原系数，H1 只拟合原系数，H2 额外加入 c1、c3。", "",
                  "heat 原方程 nu=.01、c1=c3=0，解析参考为 sin(2πx)exp[−.01(2π)^2t]+.5cos(4πx)exp[−.01(4π)^2t]。Burgers 原系数 a=1、nu=.02，参考 u*=sin(2πx)exp(−t)+.25cos(4πx)exp(−.5t)，固定 f0=u*_t+u*·u*_x−.02u*_xx。", "",
                  "教师为 5 层、每层 96 单元的 tanh MLP。量化使用所有线性层逐输出通道对称 MinMax，整数范围 [−7,7]；权重为 4-bit，偏置、激活与 scale 为 FP32。Output-PTQ 仅优化 log_alpha，使用教师输出 MSE，预算 500 步；全部配置见 config.json。", ""]
    checks = collected["controls"].get("checks", {})
    lines += _table(["检查", "结果", "保存的数值证据"], [[name, "通过" if check.get("passed") else "未通过",
        "; ".join(f"{key}={_fmt(value)}" for key, value in check.items() if isinstance(value, (int, float)) and not isinstance(value, bool))]
        for name, check in checks.items()])
    lines += ["E0 解析控制是数值单元测试，不是量化模型的观测值；[完整控制记录](E0/numerical_controls.json)。", ""]
    for pde in PDES:
        task = config.get("pdes", {}).get(pde, {})
        teacher = audit.models.get((pde, "fp32"), {})
        lines += [f"**{pde}**：`{json.dumps(task, ensure_ascii=False, sort_keys=True)}`。",
                  f"教师来源见 [{pde}/fp32/artifact.json]({pde}/fp32/artifact.json)，文件 SHA256 `{teacher.get('artifact_sha256', '尚缺')}`，seed `{teacher.get('seed', None)}`。", ""]
        quality = audit.read(f"{pde}/teacher_quality.json") or {}
        if pde == "heat":
            training = audit.read("heat/teacher_training/metadata.json") or teacher
            rel = training.get("validation", {}).get("rel_l2")
            limit = config.get("teacher_training", {}).get("quality_rel_l2_target", 0.001)
            if _number(rel) is not None:
                lines += [f"heat 教师保存的验证 relL2={_fmt(rel)}，目标={_fmt(limit)}：**{'达到目标' if rel <= limit else '未达到目标'}**。完成 {training.get('completed_steps', '尚缺')} 步，选择第 {training.get('selected_step', '尚缺')} 步；没有扩展 10,000 步预算。", ""]
        elif quality:
            lines += [f"Burgers 当前验证 relL2={_fmt(quality.get('validation_rel_l2_to_exact'))}，质量目标状态={quality.get('meets_output_quality_target', '未知')}。", ""]
    lines += ["Burgers forcing 始终使用原始 a=1、nu=0.02；拟合系数不改变 forcing。教师与校准器覆盖 [0,1]，识别/选择/测试时间区间分别为 [0,.4]、(.4,.6]、(.6,1]，不称为网络训练域外外推。", "",
              "## 输出和物理指标", "",
              "“实际 FP32”来自各模型的 float32 前向，量化模型使用固定 W4A32 权重；“AD64”来自同一批已固定 FP32 权重转 float64 后的连续函数诊断。后者没有重新量化，也不是 INT4 内核性能测量。BC 两列分别为周期值与一阶导数 MSE；平衡列为含原 forcing 的最大绝对缺陷，保留初值误差。", ""]
    metric_rows = []
    for pde in PDES:
        for model in MODELS:
            row = audit.read(f"{pde}/{model}/metrics.json") or {}
            metric_rows.append([pde, LABELS[model], _fmt(row.get("fp32_inference_mse_to_exact")),
                _fmt(row.get("mse_to_exact")), _fmt(row.get("rel_l2_to_exact")), _fmt(row.get("normalized_pde_residual_mse")),
                _fmt(row.get("value_mse")), _fmt(row.get("derivative_mse")),
                _fmt(row.get("mass_balance_defect_max_abs")), _fmt(row.get("energy_balance_defect_max_abs"))])
    lines += _table(["PDE", "模型", "实际 FP32 MSE", "AD64 MSE", "AD64 relL2", "归一化 PDE MSE", "BC值", "BC导数", "质量平衡", "能量平衡"], metric_rows)
    for pde in PDES:
        pairing = audit.read(f"{pde}/validation_pairing.json") or {}
        if pairing:
            lines += [f"{pde} 验证输出 MSE 配对：relative gap={_fmt(pairing.get('relative_gap'))}，阈值={_fmt(pairing.get('threshold'))}，**{'满足配对阈值' if pairing.get('matched') else '没有 MSE 相近配对'}**；不按测试物理差距另挑配对。", ""]
    lines += ["原始未归一化残差、初值误差、全谱和轨迹分别保存在各模型 `metrics.json`、`fields.npz`、`trajectories.npz`；[汇总指标](metrics.csv)。", "",
              "## 系数识别", "",
              "下表保留 H0/H1/H2；Δ列相对于同假设下 FP32 的拟合系数。列缩放只使用识别集 RMS，rho 和解释复杂度只按验证集选择。不可辨识项不解释为唯一物理系数。", ""]
    for pde in PDES:
        equations = audit.read(f"{pde}/identified_equations.json") or {}
        coefficient_rows = []
        for model in MODELS:
            info = equations.get(model) or audit.read(f"{pde}/{model}/identified_equations.json") or {}
            lines += [f"{pde}/{model} 验证选择复杂度：**{info.get('selected_complexity', '尚未保存')}**。"]
            for h in HYPOTHESES:
                entry = info.get(h, {})
                coefficients = entry.get("coefficients", {})
                delta = entry.get("coefficients_relative_to_teacher", {})
                coefficient_rows.append([LABELS[model], h, _fmt(entry.get("rho")), str(entry.get("identifiable", "未知")),
                    _fmt(entry.get("condition_number_scaled")), ", ".join(f"{k}={_fmt(coefficients.get(k))}" for k in ("a", "nu", "c1", "c3")),
                    ", ".join(f"{k}={_fmt(delta.get(k))}" for k in ("a", "nu", "c1", "c3"))])
        lines += [""] + _table([f"{pde} 模型", "假设", "rho", "可辨识", "缩放条件数", "有效系数", "相对 FP32 Δ"], coefficient_rows)
    lines += ["全部正则候选、奇异值、列单位和训练/验证/测试残差见 [identified_equations.json](identified_equations.json) 及各模型原始识别记录。", "",
              "## 独立回放与解释边界", "",
              "matched 从该目标的 t=.4 状态出发；physical 从规定 t=0 初值出发。表中 D 是最终 t>.6 区间 MSE；Δ=D0−DH 与 1−DH/D0 保留负值。—表示缺失、失败或不可计算，不能解读为零。", ""]
    replay_rows = []
    for row in evidence["rows"]:
        replay_rows.append([row["pde"], LABELS[row["model"]], row["start_kind"], row["hypothesis"],
            _fmt(row["test_mse_to_target"]["base"]), _fmt(row["absolute_improvement_signed_D0_minus_DH"]["base"]),
            _fmt(row["relative_improvement"]["base"]), _fmt(row["test_mse_to_target"]["fine"]),
            row["primary_statuses"].get("tight", "不适用"), str(row["mechanism_effect_resolution_sufficient"])])
    lines += _table(["PDE", "模型", "初值", "假设", "D base", "Δ base", "改善率", "D fine", "tight BDF", "机制效应可分辨"], replay_rows)
    lines += ["轨迹分辨率与机制改善可分辨性是两个问题。本报告从原始数组独立计算 **TEST** coarse/fine MSE、fine/tight MSE，并比较 D0−DH 的跨网格/容差变化。旧 runner 的 `numerically_resolved` 仅相对目标误差，不能单独证明较小的解释改善可分辨。",
              "机制标记额外使用交叉项界：|D(v+e)−D(v)| ≤ 2√(D(v)·MSE(e))+MSE(e)，对 H0/H 的界相加；合并的网格/容差界小于 |D0−DH| 才区分效应符号，1%精度另存。该界约束保存的离散解差异，不是对未知真实有效方程解的严格误差界，也不用于重新选择假设或正则。缺少 tight BDF 证据时机制标记为 null，Radau 成功不改写原失败。", ""]
    failures = evidence["primary_failures"]
    if failures:
        for failure in failures:
            sidecar = str(Path(failure["path"]).with_suffix(".json")).replace("\\", "/")
            lines += [f"- **{failure['status']}** [{sidecar}]({sidecar})：{failure.get('message', '')} 保存耗时 {_fmt(failure.get('elapsed_seconds'))} 秒，n_completed={failure.get('n_completed')}，求解器返回的后续样本数={failure.get('subsequent_samples_returned_by_solver')}。"]
        lines += [""]
    else:
        lines += ["现有已验证回放中没有保存的失败记录；缺失文件仍列为未完成。", ""]
    supplement_rows = []
    for row in evidence["rows"]:
        supplement = row.get("radau_separate_evidence")
        if supplement:
            supplement_rows.append([row["pde"], row["model"], row["start_kind"], row["hypothesis"],
                _fmt(supplement["test_mse_to_target"].get("base")), _fmt(supplement["test_mse_to_target"].get("fine")),
                _fmt(supplement["coarse_fine_test_mse"]), json.dumps(supplement["statuses"], sort_keys=True)])
    if supplement_rows:
        lines += ["Radau 使用独立存档，单列为补充数值证据；[solver_crosscheck.json](solver_crosscheck.json)。", ""]
        lines += _table(["PDE", "模型", "初值", "假设", "Radau D base", "Radau D fine", "Radau TEST coarse/fine", "状态"], supplement_rows)
    negative = sum(row["positive_test_improvement"] is False for row in evidence["rows"] if row["hypothesis"] != "H0")
    unidentified = sum((audit.read(f"{pde}/{model}/identified_equations.json") or {}).get(h, {}).get("identifiable") is False for pde in PDES for model in MODELS for h in ("H1", "H2"))
    lines += [f"现有证据中，非 H0 的模型×初值×假设组合有 {negative} 项没有正的 base 测试改善；{unidentified} 个系数模型标记为不可辨识。全部配置保留，不据此扩大候选库或重训以获得预期方向。", "",
              "## 执行预算与来源", "",
              "新增 heat 教师预算最多 10,000 步，校准预算每个 Output-PTQ 500 步；选择较早 checkpoint 不等于提前停止训练。历史 Burgers 教师训练与耗时不计入本批新增工作。耗时使用模型元数据及求解器原始 sidecar；阶段 cache 加载日志不作为计算耗时。", ""]
    budget_rows = []
    for pde in PDES:
        for model in MODELS:
            meta = audit.models.get((pde, model), {})
            budget_rows.append([pde, LABELS[model], "复用历史教师" if pde == "burgers" and model == "fp32" else meta.get("completed_steps", "尚缺"),
                meta.get("selected_step", "—"), _fmt(meta.get("elapsed_sec")), _fmt(meta.get("peak_gpu_memory_bytes")),
                meta.get("training_status", "既有资产" if pde == "burgers" and model == "fp32" else "尚缺")])
    lines += _table(["PDE", "模型", "实际完成步", "选中步", "保存计算耗时/s", "PyTorch峰值分配/bytes", "状态"], budget_rows)
    reproducibility = collected["reproducibility"]
    before = reproducibility.get("before", {}).get("assets", {})
    for stage in ("after-resume", "after-plot-only"):
        after = reproducibility.get(stage, {}).get("assets", {})
        if before and after:
            equal = all(after.get(path) == evidence for path, evidence in before.items())
            lines += [f"{stage}：保存的 {len(before)} 个模型/原场 hash 与 mtime 对照{'一致' if equal else '不一致'}；[逐文件证据和实际argv](E0/reproducibility_checks.json)。", ""]
    plot_check = reproducibility.get("after-plot-only", {})
    if "all_figure_bytes_identical" in plot_check:
        lines += [f"plot-only 图文件字节一致检查：{plot_check['all_figure_bytes_identical']}；逐张 PNG/SVG hash 保存在上述复现记录中。", ""]
    if audit.path("E0/final_unit_tests.log").is_file():
        lines += ["[30 项主链路单元测试原始日志](E0/final_unit_tests.log)；[6 项 reporting fixture 测试](E0/reporting_tests.log)单独记录，不计入该历史日志。", ""]
    mapping = collected["filter_mapping"]
    if mapping:
        lines += ["[候选项静态映射](candidate_filter_mapping.json)仅描述现有代码：heat 的 ux 未由旧候选库生成，不等于被过滤器拒绝；旧 heat prior 生成 uxxx，当前平移/守恒过滤允许它，但未检查反射对称。新的周期 heat 未执行 VNQ 物理过滤或稳定性认证，VNQ 候选库未修改；E4 没有执行。", ""]
    provenance = collected["provenance"]
    source = collected.get("reporting_source_snapshot") or provenance.get("latest_source", {})
    source = {**source, "path": source.get("path", "source_snapshots").replace("\\", "/")}
    lines += [f"配置内容 hash：`{audit.protocol_hash}`；源代码快照 hash：`{source.get('sha256', '尚缺')}`。",
              f"[源代码清单]({source.get('path', 'source_snapshots')}/manifest.json)、[真实运行命令](RUN_COMMANDS.md)、[原始argv日志](logs/commands.jsonl)、[环境与来源](provenance.json)。", "",
              "## 图与缺项", ""]
    for figure in collected["catalog"].get("figures", []):
        svg = next((path for path in figure.get("files", []) if path.endswith(".svg")), None)
        if svg:
            lines.append(f"- [{figure.get('name', svg)}]({svg})：{figure.get('content', '')}")
    lines += ["", "[完整图目录、原始绘图数组和限制](figures/figure_catalog.json)。图的 source hash 已与当前存档逐项比对。", ""]
    lines += ["C1 白色虚线标记 t=.6 测试起点；C3 极小谱尾属于浮点舍入量级，不能解读为相应数量级的物理精度。", ""]
    if inventory["issues"]:
        lines += ["以下问题使报告保持 partial，或需要单独解释：", ""]
        lines += [f"- `{issue['path']}`：{issue['message']}" for issue in inventory["issues"]]
        lines += [""]
    return "\n".join(lines).rstrip() + "\n"


def _record_commands(root: Path, records: list[tuple[str, dict]]) -> None:
    destination = root / "RUN_COMMANDS.md"
    existing = destination.read_text(encoding="utf-8") if destination.exists() else "# Actual executed commands\n"
    for label, record in records:
        argv = record.get("argv")
        if not isinstance(argv, list) or not argv:
            continue
        quoted = "& " + " ".join("'" + str(arg).replace("'", "''") + "'" for arg in argv)
        marker = f"<!-- actual-argv-sha256:{hash_json(argv)} -->"
        if marker in existing or quoted in existing:
            continue
        existing += f"\n{marker}\n{label}; cwd: `{record.get('cwd', '')}`\n\n```powershell\n{quoted}\n```\n"
    destination.write_text(existing, encoding="utf-8")


def write_report(run_dir: Path) -> dict:
    """Write a complete or explicitly partial report from immutable run inputs."""
    # This entry point only imports the runner's light run-management code.
    # Keep provenance unchanged: it is already a hashed figure input.
    from .runner import snapshot_sources
    root = Path(run_dir).resolve()
    source = snapshot_sources(root)
    write_json(root / "reporting_source_snapshot.json", source)
    audit = _Audit(root)
    collected = audit.collect()
    collected["reporting_source_snapshot"] = source
    collected["inventory"]["final_reporting_source_snapshot"] = source
    evidence = _solver_evidence(audit, collected["radau"])
    records = [("Saved Radau crosscheck command", (collected.get("crosscheck") or {}).get("command", {}))]
    records += [(f"Saved reproducibility command: {stage}", record) for stage, record in collected["reproducibility"].items() if isinstance(record, dict)]
    _record_commands(root, records)
    stamp = dt.datetime.now(dt.timezone.utc).isoformat()
    source_hash = _sha(Path(__file__))
    for payload in (collected["inventory"], evidence):
        payload.update(generated_at=stamp, reporting_source_sha256=source_hash)
    report = _render(audit, collected, evidence)
    write_json(audit.root / "artifact_inventory.json", collected["inventory"])
    write_json(audit.root / "solver_evidence.json", evidence)
    destination = audit.root / "EXPERIMENT_REPORT.md"
    temporary = destination.with_name(destination.name + ".tmp")
    temporary.write_text(report, encoding="utf-8")
    os.replace(temporary, destination)
    return {"complete": collected["inventory"]["complete"], "report": "EXPERIMENT_REPORT.md",
            "inventory": "artifact_inventory.json", "solver_evidence": "solver_evidence.json",
            "verified_primary_replays": collected["inventory"]["verified_primary_replays"],
            "successful_primary_replays": collected["inventory"]["successful_primary_replays"],
            "failure_count": len(evidence["primary_failures"]), "issue_count": len(audit.issues)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    stamp = dt.datetime.now(dt.timezone.utc).isoformat()
    command = list(getattr(sys, "orig_argv", [sys.executable, *sys.argv]))
    record = {"time": stamp, "cwd": os.getcwd(), "argv": command, "mode": "reporting"}
    args.run_dir.mkdir(parents=True, exist_ok=True)
    _record_commands(args.run_dir, [(f"Reporting command executed at {stamp}", record)])
    log = args.run_dir / "logs/commands.jsonl"
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    result = write_report(args.run_dir)
    with (args.run_dir / "logs/reporting.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({**record, "completed_at": dt.datetime.now(dt.timezone.utc).isoformat(), "result": result}, ensure_ascii=False) + "\n")
    print(json.dumps(json_safe(result), ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
