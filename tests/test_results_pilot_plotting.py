"""Temporary synthetic fixtures test plotting only; none are experiment results."""

import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from results_pilot.plotting import HYPOTHESES, MODELS, STYLE, _PlotRun, _axis_scale, _replay_physics, make_figures


def _write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _fixture(root: Path) -> None:
    """Write small, explicitly labeled file-format fixtures into a temporary run."""
    (root / "config.json").write_text(json.dumps({"test_fixture": True, "diagnostics": {"modal_amplitude_floor": 1e-8}}))
    (root / "provenance.json").write_text(json.dumps({"role": "plotting unit-test fixture; not empirical PDE data"}))
    x, t = np.arange(16) / 16, np.linspace(0, 1, 21)
    reference = np.exp(-0.4 * t[:, None]) * np.sin(2 * np.pi * x)[None, :]
    reference += 0.5 * np.exp(-1.6 * t[:, None]) * np.cos(4 * np.pi * x)[None, :]
    metrics, replay_metrics, equations = [], [], {}
    for pde in ("heat", "burgers"):
        equations[pde] = {}
        for model_index, model in enumerate(MODELS):
            directory = root / pde / model
            (directory / "replays").mkdir(parents=True)
            perturbation = model_index * 0.01 * t[:, None] * np.cos(6 * np.pi * x)[None, :]
            u = reference + perturbation
            fields = {"x": x, "t": t, "u": u, "exact": reference, "forcing": np.zeros_like(u)}
            np.savez_compressed(directory / "fields.npz", **fields)
            trajectories = _replay_physics(fields, fields["forcing"], 0.01)
            trajectories["modal_coefficients"] = np.fft.rfft(u, axis=1, norm="forward")
            np.savez_compressed(directory / "trajectories.npz", **trajectories)
            metrics.append({"pde": pde, "model": model, "mse_to_teacher": float(np.square(perturbation).mean()),
                            "pde_residual_mse": 0.001 * (model_index + 1), "pilot": True})
            equations[pde][model] = {}
            for h_index, hypothesis in enumerate(HYPOTHESES):
                equations[pde][model][hypothesis] = {
                    "coefficients": {"a": 1.0, "nu": 0.01 + h_index * model_index * 0.001,
                                     "c1": (model_index * 0.002 if hypothesis == "H2" else 0.0),
                                     "c3": (model_index * -0.0001 if hypothesis == "H2" else 0.0)},
                    "residual_mse": {"train": 0.001, "validation": 0.002, "test": 0.003},
                }
                for start_kind in ("matched", "physical"):
                    keep = t >= (0.4 if start_kind == "matched" else 0)
                    replay_t = t[keep]
                    replay_u = u[keep] + 0.002 * (h_index + 1) * (replay_t[:, None] - replay_t[0])
                    stem = directory / "replays" / f"base_{start_kind}_{hypothesis}"
                    np.savez_compressed(stem.with_suffix(".npz"), x=x, t=replay_t, u=replay_u, initial_state=replay_u[0])
                    stem.with_suffix(".json").write_text(json.dumps({"status": "success", "role": "unit-test fixture"}))
                    error = [1e-4, 5e-5, 1.5e-4][h_index]
                    replay_metrics.append({"pde": pde, "model": model, "hypothesis": hypothesis,
                                           "start_kind": start_kind, "level": "base", "status": "success",
                                           "test_mse": error, "validation_mse": error,
                                           "improvement_vs_H0": 1 - error / 1e-4, "improvement_interpretable": True})
    _write_csv(root / "metrics.csv", metrics)
    _write_csv(root / "replay_metrics.csv", replay_metrics)
    (root / "identified_equations.json").write_text(json.dumps(equations))


class ResultsPilotPlottingTests(unittest.TestCase):
    def test_repeated_svg_and_png_exports_are_identical(self):
        with tempfile.TemporaryDirectory(prefix="vnq_plot_repeat_fixture_") as directory:
            root = Path(directory)
            (root / "figures").mkdir()
            exported = []
            with plt.rc_context(STYLE):
                for _ in range(2):
                    fig, ax = plt.subplots(figsize=(4, 3))
                    ax.plot([0.0, 0.5, 1.0], [0.0, 0.2, 0.1], marker="o", label="fixture")
                    ax.set(xlabel="t", ylabel="u")
                    _PlotRun(root).save(fig, "repeat_fixture", "test", "Plotting test fixture", [])
                    exported.append(tuple((root / f"figures/repeat_fixture.{suffix}").read_bytes()
                                          for suffix in ("svg", "png")))
            self.assertEqual(exported[0], exported[1])
            self.assertNotIn(b"<dc:date>", exported[0][0])

    def test_nonnegative_symlog_keeps_zero_without_negative_margin_artifact(self):
        fig, ax = plt.subplots()
        try:
            values = np.array([0.0, 1e-9, 1e-5])
            ax.plot(np.arange(3), values)
            description = _axis_scale(ax, values)
            self.assertEqual(description["scale"], "symlog")
            self.assertEqual(ax.get_ylim()[0], 0)
            np.testing.assert_array_equal(ax.lines[0].get_ydata(), values)
        finally:
            plt.close(fig)

    def test_plot_module_does_not_import_torch(self):
        completed = subprocess.run(
            [sys.executable, "-B", "-c", "import sys; import results_pilot.plotting; assert 'torch' not in sys.modules"],
            cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)

    def test_saved_replay_balances_and_parseval_do_not_change_data(self):
        x, t = np.arange(32) / 32, np.linspace(0, 1, 21)
        u = np.broadcast_to(t[:, None], (len(t), len(x))).copy()
        original = u.copy()
        diagnostics = _replay_physics({"x": x, "t": t, "u": u}, np.ones_like(u), 0.01)
        np.testing.assert_array_equal(u, original)
        np.testing.assert_allclose(diagnostics["mass_balance_defect"], 0, atol=1e-14)
        np.testing.assert_allclose(diagnostics["energy_balance_defect"], 0, atol=1e-14)
        np.testing.assert_allclose(diagnostics["modal_energy"].sum(axis=1), diagnostics["energy"], atol=1e-14)

    def test_empty_run_records_missing_panels_without_fabricating_data(self):
        with tempfile.TemporaryDirectory(prefix="vnq_plot_empty_fixture_") as directory:
            root = Path(directory)
            outputs = make_figures(root)
            self.assertEqual(outputs, ["figures/figure_catalog.json"])
            catalog = json.loads((root / outputs[0]).read_text(encoding="utf-8"))
            self.assertFalse(catalog["complete_panel_families"])
            self.assertFalse(catalog["complete_expected_panels"])
            self.assertEqual(catalog["figures"], [])
            self.assertTrue(catalog["issues"])

    def test_failed_replay_retains_reason_and_is_not_drawn_as_success(self):
        with tempfile.TemporaryDirectory(prefix="vnq_plot_failed_fixture_") as directory:
            root = Path(directory)
            replay_dir = root / "heat/output_ptq/replays"
            replay_dir.mkdir(parents=True)
            (replay_dir / "base_matched_H2.json").write_text(json.dumps({"status": "failed", "message": "Known test failure"}))
            np.savez_compressed(replay_dir / "base_matched_H2.npz", x=np.arange(4), t=np.arange(3), u=np.full((3, 4), np.nan))
            run = _PlotRun(root)
            self.assertIsNone(run.replay("heat", "output_ptq", "H2"))
            self.assertIn("Known test failure", run.issues[0]["reason"])

    def test_partial_run_reads_persisted_model_results_before_root_aggregation(self):
        with tempfile.TemporaryDirectory(prefix="vnq_plot_partial_fixture_") as directory:
            root = Path(directory)
            model = root / "heat" / "fp32"
            model.mkdir(parents=True)
            (model / "metrics.json").write_text(json.dumps({"mse_to_teacher": 0, "pde_residual_mse": 0.001}))
            (model / "identified_equations.json").write_text(json.dumps({"H0": {"coefficients": {"nu": 0.01}}}))
            _write_csv(root / "heat" / "replay_metrics.csv", [{"pde": "heat", "model": "fp32", "hypothesis": "H0",
                       "start_kind": "matched", "level": "base", "status": "success", "test_mse": 0.001}])
            run = _PlotRun(root)
            run.prepare()
            self.assertEqual(run.metrics[0]["model"], "fp32")
            self.assertEqual(run.equations["heat"]["fp32"]["H0"]["coefficients"]["nu"], 0.01)
            self.assertEqual(len(run.replay_metrics), 1)
            self.assertEqual(run.source_aliases["metrics.csv"], ["heat/fp32/metrics.json"])
            self.assertEqual(run.source_aliases["replay_metrics.csv"], ["heat/replay_metrics.csv"])

    def test_complete_fixture_exports_all_models_negative_improvement_and_plot_data(self):
        with tempfile.TemporaryDirectory(prefix="vnq_plot_complete_fixture_") as directory:
            root = Path(directory)
            _fixture(root)
            outputs = make_figures(root)
            catalog = json.loads((root / "figures/figure_catalog.json").read_text(encoding="utf-8"))
            self.assertTrue(catalog["complete_panel_families"], catalog["issues"])
            self.assertTrue(catalog["complete_expected_panels"], catalog["issues"])
            self.assertEqual(len(catalog["figures"]), 21)
            self.assertTrue(all((root / path).is_file() for path in outputs))
            scatter = next(item for item in catalog["figures"] if item["panel"] == "A3")
            self.assertEqual(scatter["details"]["x_axis"]["scale"], "symlog")
            self.assertEqual({point["model"] for point in scatter["details"]["points"]}, set(MODELS))
            self.assertEqual(next(point["x"] for point in scatter["details"]["points"] if point["model"] == "fp32"), 0)
            errors = next(item for item in catalog["figures"] if item["panel"] == "B4")
            self.assertTrue(any(point["improvement_vs_H0"] < 0 for point in errors["details"]["points"]))
            for item in catalog["figures"]:
                self.assertIn("Legacy Burgers seed not verified", item["caption"])
                self.assertTrue(item["source_sha256"])
                with np.load(root / item["plot_data"]["path"], allow_pickle=False) as arrays:
                    self.assertTrue(arrays.files)


if __name__ == "__main__":
    unittest.main()
