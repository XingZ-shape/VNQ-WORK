"""CPU-only synthetic archive checks; no pilot models or solvers are run."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from results_pilot.io import hash_json, write_json
from results_pilot.reporting import (
    _Audit, _compare, _record_commands, _sha, _solver_evidence, write_report,
)


def saved(level: str, value: float, *, failed: bool = False):
    x = np.arange(2 if level == "base" else 4, dtype=np.float64)/(2 if level == "base" else 4)
    t = np.array([0., .4, .6, 1.] if level == "base" else [0., .2, .4, .5, .6, .8, 1.])
    u = np.full((len(t), len(x)), value, dtype=np.float64)
    u[0] = 0.
    if failed:
        u[1:] = np.nan
    arrays = {"x": x, "t": t, "u": u, "initial_state": u[0].copy()}
    info = {"status": "resource_aborted" if failed else "success", "success": not failed,
            "n_completed": 1 if failed else len(t), "elapsed_seconds": 523.318627 if failed else 1.,
            "subsequent_samples_returned_by_solver": 0 if failed else len(t)-1,
            "message": "fixture interrupted; no subsequent solver output" if failed else "fixture success"}
    record = {"verified": True, "solver_success": not failed, "path": "fixture/replays/saved.npz",
              "all_times_finite": not failed}
    return arrays, info, record


def populated_audit(root: Path) -> _Audit:
    write_json(root/"config.json", {"diagnostics": {"ratio_absolute_floor": 1e-12}})
    audit = _Audit(root)
    for pde in ("burgers", "heat"):
        for model in ("fp32", "minmax", "output_ptq"):
            for level in ("base", "fine"):
                audit.fields[pde, model, level] = saved(level, 0.)[0]
            for start in ("matched", "physical"):
                for hypothesis, value in (("H0", 1.), ("H1", 2.), ("H2", .5)):
                    for level in (("base", "fine", "tight") if pde == "burgers" else ("base", "fine")):
                        increment = {"base": 0., "fine": .001, "tight": .0011}[level]
                        failed = (pde, model, start, hypothesis, level) == ("burgers", "minmax", "matched", "H2", "tight")
                        entry = saved(level, value+increment, failed=failed)
                        entry[2]["path"] = f"{pde}/{model}/replays/{level}_{start}_{hypothesis}.npz"
                        audit.replays[pde, model, hypothesis, level, start] = entry
    return audit


class ReportingTests(unittest.TestCase):
    def test_compare_restricts_saved_grid_and_uses_test_only(self):
        first, second = saved("base", 3.), saved("fine", 3.25)
        # Exactly .6 is excluded even if its discrepancy is enormous.
        second[0]["u"][second[0]["t"] == .6] = 1e9
        self.assertAlmostEqual(_compare(first, second), .25**2)
        self.assertIsNone(_compare(first, saved("fine", 3., failed=True)))

    def test_signed_improvement_and_primary_failure_remain_separate(self):
        with tempfile.TemporaryDirectory() as directory:
            audit = populated_audit(Path(directory))
            supplements = {( "burgers", "minmax", "H2", level, "matched"): saved(level, .5+.001*(level == "fine"))
                           for level in ("base", "fine")}
            evidence = _solver_evidence(audit, supplements)
        self.assertEqual(len(evidence["rows"]), 36)
        self.assertEqual(len(evidence["primary_failures"]), 1)
        negative = next(r for r in evidence["rows"] if (r["pde"], r["model"], r["hypothesis"], r["start_kind"]) == ("heat", "minmax", "H1", "matched"))
        self.assertAlmostEqual(negative["absolute_improvement_signed_D0_minus_DH"]["base"], -3.)
        self.assertAlmostEqual(negative["relative_improvement"]["base"], -3.)
        self.assertGreater(negative["coarse_fine_test_mse"], 0.)
        self.assertTrue(negative["mechanism_effect_resolution_sufficient"])
        failed = next(r for r in evidence["rows"] if "radau_separate_evidence" in r)
        self.assertIsNone(failed["fine_tight_test_mse"])
        self.assertIsNone(failed["mechanism_effect_resolution_sufficient"])
        self.assertEqual(failed["primary_statuses"]["tight"], "resource_aborted")
        self.assertGreater(failed["radau_separate_evidence"]["coarse_fine_test_mse"], 0.)
        self.assertTrue(failed["radau_separate_evidence"]["does_not_replace_primary_bdf_failure"])

    def test_cross_term_bound_blocks_tiny_unresolved_effect(self):
        with tempfile.TemporaryDirectory() as directory:
            audit = populated_audit(Path(directory))
            audit.replays["heat", "minmax", "H1", "base", "matched"] = saved("base", 1.0001)
            audit.replays["heat", "minmax", "H1", "fine", "matched"] = saved("fine", 1.005)
            rows = _solver_evidence(audit, {})["rows"]
        row = next(r for r in rows if (r["pde"], r["model"], r["hypothesis"], r["start_kind"]) == ("heat", "minmax", "H1", "matched"))
        self.assertTrue(row["trajectory_resolution_sufficient"])
        self.assertFalse(row["mechanism_effect_resolution_sufficient"])
        self.assertGreater(row["combined_cross_term_bound_relative_to_effect"], 1.)

    def test_aborted_archive_verifies_but_is_not_success_and_rejects_tail(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_json(root/"config.json", {})
            relative = "burgers/minmax/replays/tight_matched_H2.npz"
            path = root/relative
            path.parent.mkdir(parents=True)
            arrays, info, _ = saved("fine", .5, failed=True)
            identity = {"pde": "burgers", "Nx": len(arrays["x"]), "Nt": len(arrays["t"]),
                        "initial_state_sha256": hashlib.sha256(arrays["initial_state"].tobytes()).hexdigest()}
            np.savez(path, **arrays)
            write_json(path.with_suffix(".json"), {**info, "identity": identity, "sha256": _sha(path)})
            checked = _Audit(root).checked_npz(relative, {"pde": "burgers"})
            self.assertTrue(checked[2]["verified"])
            self.assertFalse(checked[2]["solver_success"])
            self.assertIsNone(_Audit(root).checked_npz(relative, {"pde": "heat"}))
            arrays["u"][1, 0] = 1.
            np.savez(path, **arrays)
            write_json(path.with_suffix(".json"), {**info, "identity": identity, "sha256": _sha(path)})
            tampered = _Audit(root)
            self.assertIsNone(tampered.checked_npz(relative, {"pde": "burgers"}))
            self.assertIn("non-NaN tail", tampered.issues[0]["message"])

    def test_incomplete_run_writes_explicit_partial_and_preserves_provenance(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_json(root/"config.json", {})
            manifest = {"fixture.py": hashlib.sha256(b"fixture\n").hexdigest()}
            snapshot = {"sha256": hash_json(manifest), "path": "source_snapshots/fixture", "manifest": manifest}
            folder = root/snapshot["path"]
            folder.mkdir(parents=True)
            (folder/"fixture.py").write_bytes(b"fixture\n")
            write_json(root/"provenance.json", {"protocol_hash": hash_json({}), "latest_source": snapshot})
            before = (root/"provenance.json").read_bytes()
            with patch("results_pilot.runner.snapshot_sources", return_value=snapshot):
                result = write_report(root)
            self.assertFalse(result["complete"])
            self.assertEqual(result["verified_primary_replays"], 0)
            self.assertIn("partial", (root/"EXPERIMENT_REPORT.md").read_text(encoding="utf-8"))
            inventory = json.loads((root/"artifact_inventory.json").read_text(encoding="utf-8"))
            self.assertFalse(inventory["complete"])
            self.assertEqual((root/"provenance.json").read_bytes(), before)
            self.assertTrue((root/"solver_evidence.json").is_file())

    def test_actual_command_append_deduplicates_and_quotes_arguments(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            record = {"argv": ["python", "-B", "a'b.py"], "cwd": "fixture"}
            _record_commands(root, [("fixture", record)])
            _record_commands(root, [("fixture again", record)])
            output = (root/"RUN_COMMANDS.md").read_text(encoding="utf-8")
        self.assertEqual(output.count("actual-argv-sha256:"), 1)
        self.assertIn("'a''b.py'", output)


if __name__ == "__main__":
    unittest.main()
