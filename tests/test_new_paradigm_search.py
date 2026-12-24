import argparse
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch

import scripts.new_paradigm_search as nps


class NewParadigmSearchTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.old_root = nps.ROOT
        self.old_out = nps.OUT_DIR
        self.old_ckpt = nps.CKPT_DIR
        self.old_log = nps.LOG_DIR
        self.old_summary_json = nps.SUMMARY_JSON
        self.old_summary_csv = nps.SUMMARY_CSV
        self.old_commands = nps.COMMANDS_JSONL
        nps.ROOT = self.root
        nps.OUT_DIR = self.root / "outputs"
        nps.CKPT_DIR = nps.OUT_DIR / "checkpoints"
        nps.LOG_DIR = nps.OUT_DIR / "logs"
        nps.SUMMARY_JSON = nps.OUT_DIR / "summary.json"
        nps.SUMMARY_CSV = nps.OUT_DIR / "summary.csv"
        nps.COMMANDS_JSONL = nps.OUT_DIR / "commands.jsonl"
        nps.OUT_DIR.mkdir(parents=True, exist_ok=True)
        nps.CKPT_DIR.mkdir(parents=True, exist_ok=True)

    def tearDown(self):
        nps.ROOT = self.old_root
        nps.OUT_DIR = self.old_out
        nps.CKPT_DIR = self.old_ckpt
        nps.LOG_DIR = self.old_log
        nps.SUMMARY_JSON = self.old_summary_json
        nps.SUMMARY_CSV = self.old_summary_csv
        nps.COMMANDS_JSONL = self.old_commands
        self.tmp.cleanup()

    def _args(self, model_arch="siren"):
        return argparse.Namespace(
            model_arch=model_arch,
            width=None,
            depth=None,
            fourier_features=64,
            fourier_sigma=10.0,
            siren_omega0=30.0,
            pirate_alpha_init=-4.0,
        )

    def test_validate_fp32_teacher_rejects_missing_scoped_checkpoint(self):
        with self.assertRaises(FileNotFoundError):
            nps.validate_fp32_teacher("burgers", self._args("siren"))

    def test_validate_fp32_teacher_rejects_mismatched_metadata(self):
        ckpt = nps.CKPT_DIR / "burgers_siren_fp32_converged.pt"
        ckpt.write_bytes(b"placeholder")
        log = nps.OUT_DIR / "burgers_siren_fp32_convergence.json"
        log.write_text(
            json.dumps(
                {
                    "equation": "heat",
                    "model_arch": "siren",
                    "model_config": {
                        "model_arch": "siren",
                        "width": 512,
                        "depth": 5,
                        "fourier_features": 64,
                        "fourier_sigma": 10.0,
                        "siren_omega0": 30.0,
                        "pirate_alpha_init": -4.0,
                    },
                    "checkpoint": str(ckpt),
                }
            ),
            encoding="utf-8",
        )

        with self.assertRaises(ValueError):
            nps.validate_fp32_teacher("burgers", self._args("siren"))

    def test_validate_fp32_teacher_accepts_relocated_checkpoint_metadata(self):
        args = self._args("siren")
        ckpt = nps.CKPT_DIR / "burgers_siren_fp32_converged.pt"
        ckpt.write_bytes(b"placeholder")
        old_checkout_ckpt = Path("D:/mycode/PCJC_new/outputs/new_paradigm_search/checkpoints/burgers_siren_fp32_converged.pt")
        log = nps.OUT_DIR / "burgers_siren_fp32_convergence.json"
        log.write_text(
            json.dumps(
                {
                    "equation": "burgers",
                    "model_arch": "siren",
                    "model_config": nps.resolved_model_config(args),
                    "checkpoint": str(old_checkout_ckpt),
                }
            ),
            encoding="utf-8",
        )

        payload = nps.validate_fp32_teacher("burgers", args)

        self.assertEqual(payload["checkpoint"], str(old_checkout_ckpt))

    def test_write_best_filters_to_requested_equation_and_architecture(self):
        nps.SUMMARY_JSON.write_text(
            json.dumps(
                [
                    {
                        "equation": "heat",
                        "model_arch": "mlp",
                        "combo": "old_heat",
                        "method": "PCJC+OutputCalib",
                        "score": 1.0,
                        "physics_wins": 0.0,
                        "accuracy_gate": 1.0,
                        "mse_ratio_vs_pdeqat": 1.0,
                        "rel_ratio_vs_pdeqat": 1.0,
                        "ratio_pde_residual_mse": 1.0,
                    },
                    {
                        "equation": "burgers",
                        "model_arch": "siren",
                        "combo": "burgers_original_output",
                        "method": "PCJC+OutputCalib",
                        "score": -1.0,
                        "physics_wins": 3.0,
                        "accuracy_gate": 1.0,
                        "mse_ratio_vs_pdeqat": 0.9,
                        "rel_ratio_vs_pdeqat": 0.95,
                        "ratio_pde_residual_mse": 0.8,
                    },
                ]
            ),
            encoding="utf-8",
        )

        nps.write_best(equations=["burgers"], model_arch="siren")

        best = json.loads((nps.OUT_DIR / "best_by_equation.json").read_text(encoding="utf-8"))
        self.assertEqual(list(best), ["burgers_siren"])
        self.assertEqual(best["burgers_siren"][0]["combo"], "burgers_original_output")

    def test_collect_rows_includes_timing_metric_family(self):
        keys = nps.ACCURACY_KEYS + nps.PHYSICS_KEYS + nps.TIMING_KEYS

        def metrics(scale):
            return {key: float(scale) for key in keys}

        baseline = {
            "metrics": {
                "FP32": metrics(0.5),
                "PDE-QAT-W4A8": metrics(2.0),
                "TensorCompress-QAT-SMX-W8A8G12-SE-DiffQuant": metrics(4.0),
                "AWQ-PDE-W4G128": metrics(5.0),
            }
        }
        baseline_w4a32 = {
            "metrics": {
                "FP32": metrics(0.5),
                "PDE-QAT-W4A32": metrics(3.0),
            }
        }
        (nps.OUT_DIR / "burgers_siren_baseline_w4a8.json").write_text(json.dumps(baseline), encoding="utf-8")
        (nps.OUT_DIR / "burgers_siren_baseline_w4a32.json").write_text(json.dumps(baseline_w4a32), encoding="utf-8")
        result_path = nps.OUT_DIR / "burgers_siren_burgers_original_output.json"
        result_path.write_text(
            json.dumps(
                {
                    "args": {"target_avg_bits": 4.0},
                    "metrics": {
                        "FP32": metrics(0.5),
                        "PCJC+OutputCalib-avg4.00bit": metrics(1.0),
                    },
                }
            ),
            encoding="utf-8",
        )

        rows = nps.collect_rows(
            "burgers",
            "siren",
            nps.Combo("burgers_original_output", 0.25, 1.0, 1.0, 0.1),
            result_path,
        )

        row = rows[0]
        self.assertEqual(row["algorithm_total_time_sec"], 1.0)
        self.assertEqual(row["pdeqat_w4a8_algorithm_total_time_sec"], 2.0)
        self.assertEqual(row["pdeqat_w4a32_algorithm_total_time_sec"], 3.0)
        self.assertEqual(row["pdeqat_best_algorithm_total_time_sec"], 2.0)
        self.assertEqual(row["fp32_algorithm_total_time_sec"], 0.5)
        self.assertEqual(row["tc_qat_algorithm_total_time_sec"], 4.0)
        self.assertEqual(row["awq_pde_algorithm_total_time_sec"], 5.0)
        self.assertEqual(row["ratio_vs_pdeqat_best_algorithm_total_time_sec"], 0.5)
        self.assertEqual(row["ratio_vs_tc_qat_algorithm_total_time_sec"], 0.25)
        self.assertEqual(row["ratio_vs_awq_pde_algorithm_total_time_sec"], 0.2)
        self.assertIn("periodic_boundary_error", row)
        self.assertIn("energy_trajectory_mse", row)
        self.assertEqual(row["periodic_boundary_error"], 1.0)
        self.assertEqual(row["pdeqat_best_energy_trajectory_mse"], 2.0)

    def test_search_cli_accepts_woqq_baseline_toggle(self):
        with mock.patch.object(nps, "write_scoped_summaries") as write_summaries, mock.patch.object(nps, "write_best") as write_best:
            try:
                code = nps.main(
                    [
                        "--equations",
                        "burgers",
                        "--skip_baseline",
                        "--skip_sweep",
                        "--include_woqq",
                    ]
                )
            except SystemExit as exc:
                self.fail(f"WOQQ search toggle is not accepted: {exc}")

        self.assertEqual(code, 0)
        write_summaries.assert_called_once()
        write_best.assert_called_once()

    def test_search_cli_accepts_vnq_baseline_toggle(self):
        with mock.patch.object(nps, "write_scoped_summaries") as write_summaries, mock.patch.object(nps, "write_best") as write_best:
            try:
                code = nps.main(
                    [
                        "--equations",
                        "burgers",
                        "--skip_baseline",
                        "--skip_sweep",
                        "--include_vnq",
                    ]
                )
            except SystemExit as exc:
                self.fail(f"VNQ search toggle is not accepted: {exc}")

        self.assertEqual(code, 0)
        write_summaries.assert_called_once()
        write_best.assert_called_once()

    def test_woqq_only_merges_existing_baseline_and_refreshes_summary(self):
        def metrics(value):
            return {key: float(value) for key in nps.SUMMARY_METRIC_KEYS}

        baseline_a8 = nps.OUT_DIR / "burgers_siren_baseline_w4a8.json"
        baseline_a8.write_text(
            json.dumps(
                {
                    "metrics": {
                        "FP32": metrics(0.5),
                        "PDE-QAT-W4A8": metrics(2.0),
                    }
                }
            ),
            encoding="utf-8",
        )
        (nps.OUT_DIR / "burgers_siren_baseline_w4a32.json").write_text(
            json.dumps(
                {
                    "metrics": {
                        "FP32": metrics(0.5),
                        "PDE-QAT-W4A32": metrics(2.5),
                    }
                }
            ),
            encoding="utf-8",
        )
        pcjc = metrics(1.0)
        pcjc["effective_avg_weight_bits"] = 4.0
        (nps.OUT_DIR / "burgers_siren_burgers_original_output.json").write_text(
            json.dumps(
                {
                    "args": {"target_avg_bits": 4.0, "seed": 7},
                    "metrics": {
                        "FP32": metrics(0.5),
                        "PCJC+OutputCalib-avg4.00bit": pcjc,
                    },
                }
            ),
            encoding="utf-8",
        )
        calls = []

        def fake_run_command(eq, model_arch, kind, name, cmd, output_json, log_path):
            calls.append((eq, model_arch, kind, name, cmd, output_json, log_path))
            self.assertEqual(kind, "baseline")
            self.assertEqual(name, "woqq_only")
            self.assertEqual(cmd[cmd.index("--methods") + 1], "woqq")
            output_json.write_text(
                json.dumps(
                    {
                        "metrics": {
                            "FP32": metrics(0.5),
                            "WOQQ-PTQ+WeakCalib-avg4.00bit": metrics(3.0),
                        },
                        "woqq_config": {"n_points": 192},
                    }
                ),
                encoding="utf-8",
            )

        with mock.patch.object(nps, "validate_fp32_teacher", return_value={}), \
             mock.patch.object(nps, "run_command", side_effect=fake_run_command):
            code = nps.main(
                [
                    "--woqq_only",
                    "--skip_fp32",
                    "--equations",
                    "burgers",
                    "--model_archs",
                    "siren",
                    "--combo_names",
                    "burgers_original_output",
                ]
            )

        self.assertEqual(code, 0)
        self.assertEqual(len(calls), 1)
        merged = json.loads(baseline_a8.read_text(encoding="utf-8"))
        self.assertIn("PDE-QAT-W4A8", merged["metrics"])
        self.assertIn("WOQQ-PTQ+WeakCalib-avg4.00bit", merged["metrics"])
        rows = json.loads(nps.SUMMARY_JSON.read_text(encoding="utf-8"))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["woqq_method"], "WOQQ-PTQ+WeakCalib-avg4.00bit")
        self.assertEqual(rows[0]["woqq_rel_l2_to_exact"], 3.0)
        self.assertAlmostEqual(rows[0]["ratio_vs_woqq_rel_l2_to_exact"], 1.0 / 3.0)
        self.assertTrue((nps.OUT_DIR / "siren_burgers_summary.csv").exists())

    def test_vnq_only_merges_existing_baseline_and_refreshes_summary(self):
        def metrics(value):
            return {key: float(value) for key in nps.SUMMARY_METRIC_KEYS}

        baseline_a8 = nps.OUT_DIR / "burgers_siren_baseline_w4a8.json"
        baseline_a8.write_text(
            json.dumps(
                {
                    "metrics": {
                        "FP32": metrics(0.5),
                        "PDE-QAT-W4A8": metrics(2.0),
                    }
                }
            ),
            encoding="utf-8",
        )
        (nps.OUT_DIR / "burgers_siren_baseline_w4a32.json").write_text(
            json.dumps(
                {
                    "metrics": {
                        "FP32": metrics(0.5),
                        "PDE-QAT-W4A32": metrics(2.5),
                    }
                }
            ),
            encoding="utf-8",
        )
        pcjc = metrics(1.0)
        pcjc["effective_avg_weight_bits"] = 4.0
        (nps.OUT_DIR / "burgers_siren_burgers_original_output.json").write_text(
            json.dumps(
                {
                    "args": {"target_avg_bits": 4.0, "seed": 7},
                    "metrics": {
                        "FP32": metrics(0.5),
                        "PCJC+OutputCalib-avg4.00bit": pcjc,
                    },
                }
            ),
            encoding="utf-8",
        )
        calls = []

        def fake_run_command(eq, model_arch, kind, name, cmd, output_json, log_path):
            calls.append((eq, model_arch, kind, name, cmd, output_json, log_path))
            self.assertEqual(kind, "baseline")
            self.assertEqual(name, "vnq_only")
            self.assertEqual(cmd[cmd.index("--methods") + 1], "vnq")
            self.assertIn("--vnq_alternating", cmd)
            self.assertIn("--vnq_alternating_until_converged", cmd)
            self.assertEqual(cmd[cmd.index("--vnq_alternating_rounds") + 1], "3")
            self.assertEqual(cmd[cmd.index("--vnq_alternating_alpha_tol") + 1], "0.002")
            output_json.write_text(
                json.dumps(
                    {
                        "metrics": {
                            "FP32": metrics(0.5),
                            "VNQ-PTQ+StabilityCalib-avg4.00bit": metrics(3.0),
                        },
                        "vnq_config": {"n_points": 192},
                    }
                ),
                encoding="utf-8",
            )

        with mock.patch.object(nps, "validate_fp32_teacher", return_value={}), \
             mock.patch.object(nps, "run_command", side_effect=fake_run_command):
            code = nps.main(
                [
                    "--vnq_only",
                    "--skip_fp32",
                    "--equations",
                    "burgers",
                    "--model_archs",
                    "siren",
                    "--combo_names",
                    "burgers_original_output",
                    "--vnq_alternating",
                    "--vnq_alternating_rounds",
                    "3",
                    "--vnq_alternating_until_converged",
                    "--vnq_alternating_alpha_tol",
                    "0.002",
                ]
            )

        self.assertEqual(code, 0)
        self.assertEqual(len(calls), 1)
        merged = json.loads(baseline_a8.read_text(encoding="utf-8"))
        self.assertIn("PDE-QAT-W4A8", merged["metrics"])
        self.assertIn("VNQ-PTQ+StabilityCalib-avg4.00bit", merged["metrics"])
        rows = json.loads(nps.SUMMARY_JSON.read_text(encoding="utf-8"))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["vnq_method"], "VNQ-PTQ+StabilityCalib-avg4.00bit")
        self.assertEqual(rows[0]["vnq_rel_l2_to_exact"], 3.0)
        self.assertAlmostEqual(rows[0]["ratio_vs_vnq_rel_l2_to_exact"], 1.0 / 3.0)
        self.assertTrue((nps.OUT_DIR / "siren_burgers_summary.csv").exists())

    def test_vnq_tuning_profiles_expose_expected_sweep_knobs(self):
        profiles = {profile.name: profile for profile in nps.vnq_tuning_profiles()}

        self.assertEqual(len(profiles), 12)
        self.assertIn("vnq_default", profiles)
        self.assertIn("pcjc_more_samples", profiles)
        self.assertIn("vnq_neutral_permissive", profiles)
        self.assertEqual(profiles["pcjc_more_samples"].overrides["vnq_n_points"], 512)
        self.assertEqual(profiles["pcjc_more_samples"].overrides["vnq_lowrank_rank"], 6)
        self.assertEqual(profiles["pcjc_tight_alpha"].overrides["vnq_sensitivity_lambda"], 1.0)
        self.assertEqual(profiles["pcjc_tight_alpha"].overrides["vnq_direction_lambda"], 2.0)
        self.assertLess(profiles["vnq_neutral_permissive"].overrides["vnq_neutral_w"], 1.0)

    def test_vnq_tuning_writes_scoped_and_global_csv_without_merging_baseline(self):
        def metrics(value):
            return {key: float(value) for key in nps.SUMMARY_METRIC_KEYS}

        baseline_a8 = nps.OUT_DIR / "burgers_siren_baseline_w4a8.json"
        baseline_a8.write_text(
            json.dumps(
                {
                    "metrics": {
                        "FP32": metrics(0.5),
                        "PDE-QAT-W4A8": metrics(2.0),
                        "AWQ-PDE-W4G128": metrics(5.0),
                    }
                }
            ),
            encoding="utf-8",
        )
        (nps.OUT_DIR / "burgers_siren_baseline_w4a32.json").write_text(
            json.dumps({"metrics": {"FP32": metrics(0.5), "PDE-QAT-W4A32": metrics(3.0)}}),
            encoding="utf-8",
        )
        calls = []

        def fake_run_command(eq, model_arch, kind, name, cmd, output_json, log_path):
            calls.append((eq, model_arch, kind, name, cmd, output_json, log_path))
            self.assertEqual(kind, "vnq_tuning")
            self.assertEqual(cmd[cmd.index("--methods") + 1], "vnq")
            profile_idx = len(calls)
            vals = metrics(float(profile_idx))
            vals["effective_avg_weight_bits"] = 4.0
            output_json.write_text(
                json.dumps(
                    {
                        "metrics": {
                            "FP32": metrics(0.5),
                            f"VNQ-PTQ+StabilityCalib-avg4.00bit-profile{profile_idx}": vals,
                        },
                        "vnq_config": {"profile_idx": profile_idx},
                    }
                ),
                encoding="utf-8",
            )

        with mock.patch.object(nps, "validate_fp32_teacher", return_value={}), \
             mock.patch.object(nps, "run_command", side_effect=fake_run_command):
            code = nps.main(
                [
                    "--vnq_tuning",
                    "--skip_fp32",
                    "--equations",
                    "burgers",
                    "--model_archs",
                    "siren",
                    "--vnq_tuning_profiles",
                    "vnq_default,vnq_mse_guard",
                ]
            )

        self.assertEqual(code, 0)
        self.assertEqual(len(calls), 2)
        merged = json.loads(baseline_a8.read_text(encoding="utf-8"))
        self.assertNotIn("VNQ-PTQ+StabilityCalib-avg4.00bit-profile1", merged["metrics"])
        scoped_csv = nps.OUT_DIR / "vnq_tuning_siren_burgers_summary.csv"
        global_csv = nps.OUT_DIR / "vnq_tuning_summary.csv"
        self.assertTrue(scoped_csv.exists())
        self.assertTrue(global_csv.exists())
        scoped_text = scoped_csv.read_text(encoding="utf-8")
        self.assertIn("vnq_profile", scoped_text)
        self.assertIn("vnq_default", scoped_text)
        self.assertIn("vnq_mse_guard", scoped_text)
        self.assertIn("pdeqat_accuracy_damage", scoped_text)

    def test_mlp_v2_gate_rejects_any_solution_metric_baseline_loss(self):
        candidate = {
            "mse_to_exact": 0.8,
            "rel_l2_to_exact": 1.1,
            "effective_avg_weight_bits": 4.0,
        }
        fp32 = {"mse_to_exact": 0.5, "rel_l2_to_exact": 0.5}
        baselines = {
            "pde_qat": {"mse_to_exact": 1.0, "rel_l2_to_exact": 1.0},
            "awq_pde": {"mse_to_exact": 1.2, "rel_l2_to_exact": 1.0},
        }
        score = nps.score_mlp_v2_candidate(candidate, fp32, baselines, 4.0)
        self.assertEqual(score["mlp_v2_eligible"], 0.0)
        self.assertIn("pde_qat:rel_l2_to_exact", score["mlp_v2_failed_gates"])

    def test_mlp_v2_passing_candidate_ranks_by_fp32_degradation(self):
        fp32 = {"mse_to_exact": 0.5, "rel_l2_to_exact": 0.5}
        baselines = {"pde_qat": {"mse_to_exact": 2.0, "rel_l2_to_exact": 2.0}}
        close = nps.score_mlp_v2_candidate(
            {"mse_to_exact": 0.6, "rel_l2_to_exact": 0.7, "effective_avg_weight_bits": 4.0},
            fp32,
            baselines,
            4.0,
        )
        far = nps.score_mlp_v2_candidate(
            {"mse_to_exact": 1.0, "rel_l2_to_exact": 1.2, "effective_avg_weight_bits": 4.0},
            fp32,
            baselines,
            4.0,
        )
        self.assertEqual(close["mlp_v2_eligible"], 1.0)
        self.assertLess(close["fp32_degradation_objective"], far["fp32_degradation_objective"])
        self.assertEqual(close["score"], close["fp32_degradation_objective"])

    def test_mlp_v2_boundary_gate_is_separate_and_combined(self):
        candidate = {
            "mse_to_exact": 0.8,
            "rel_l2_to_exact": 0.8,
            "periodic_boundary_error": 0.5,
            "effective_avg_weight_bits": 4.0,
        }
        fp32 = {"mse_to_exact": 0.5, "rel_l2_to_exact": 0.5}
        baselines = {
            "pde_qat": {
                "mse_to_exact": 1.0,
                "rel_l2_to_exact": 1.0,
                "periodic_boundary_error": 0.7,
            },
            "awq_pde": {
                "mse_to_exact": 1.0,
                "rel_l2_to_exact": 1.0,
                "periodic_boundary_error": 0.4,
            },
        }
        score = nps.score_mlp_v2_candidate(candidate, fp32, baselines, 4.0)
        self.assertEqual(score["mlp_v2_solution_eligible"], 1.0)
        self.assertEqual(score["mlp_v2_boundary_eligible"], 0.0)
        self.assertEqual(score["mlp_v2_eligible"], 0.0)
        self.assertIn("awq_pde:periodic_boundary_error", score["mlp_v2_failed_gates"])

    def test_mlp_v2_boundary_gate_ignores_unavailable_baseline_metrics(self):
        score = nps.score_mlp_v2_candidate(
            {"mse_to_exact": 0.8, "rel_l2_to_exact": 0.8, "effective_avg_weight_bits": 4.0},
            {"mse_to_exact": 0.5, "rel_l2_to_exact": 0.5},
            {"pde_qat": {"mse_to_exact": 1.0, "rel_l2_to_exact": 1.0}},
            4.0,
        )
        self.assertEqual(score["mlp_v2_boundary_eligible"], 1.0)
        self.assertEqual(score["mlp_v2_eligible"], 1.0)

    def test_adaptive_v2_physics_gate_rejects_any_baseline_loss(self):
        candidate = {
            "mse_to_exact": 0.8,
            "rel_l2_to_exact": 0.8,
            "periodic_boundary_error": 0.2,
            "pde_residual_mse": 1.1,
            "spectral_energy_error": 0.5,
            "pcjc_forbidden_mse": 0.5,
            "pcjc_unstructured_mse": 0.5,
            "effective_avg_weight_bits": 4.0,
        }
        fp32 = {"mse_to_exact": 0.5, "rel_l2_to_exact": 0.5}
        baseline = {
            "mse_to_exact": 1.0,
            "rel_l2_to_exact": 1.0,
            "periodic_boundary_error": 0.3,
            "pde_residual_mse": 1.0,
            "spectral_energy_error": 1.0,
            "pcjc_forbidden_mse": 1.0,
            "pcjc_unstructured_mse": 1.0,
        }
        score = nps.score_mlp_v2_candidate(
            candidate, fp32, {"pde_qat": baseline}, 4.0, equation="poisson"
        )
        self.assertEqual(score["adaptive_v2_physics_eligible"], 0.0)
        self.assertEqual(score["mlp_v2_eligible"], 0.0)
        self.assertIn("pde_qat:pde_residual_mse", score["adaptive_v2_physics_failed_gates"])

    def test_adaptive_v2_applies_absolute_accuracy_cap(self):
        candidate = {
            "mse_to_exact": 1e-4,
            "rel_l2_to_exact": 0.02,
            "effective_avg_weight_bits": 4.0,
        }
        baseline = {"mse_to_exact": 2e-4, "rel_l2_to_exact": 0.03}
        score = nps.score_mlp_v2_candidate(
            candidate, {"mse_to_exact": 1e-6, "rel_l2_to_exact": 1e-3},
            {"pde_qat": baseline}, 4.0, equation="heat",
        )
        self.assertEqual(score["mlp_v2_solution_eligible"], 0.0)
        self.assertIn("absolute:rel_l2_to_exact", score["mlp_v2_solution_failed_gates"])

    def test_pcjc_v2_arch_profile_overrides_fourier_and_siren_hjb(self):
        args = argparse.Namespace(
            model_arch="fourier_mlp",
            width=None,
            depth=None,
            fourier_features=64,
            fourier_sigma=10.0,
            siren_omega0=30.0,
            pirate_alpha_init=-4.0,
            arch_equation_profile="pcjc_v2",
            teacher_profile="auto",
        )
        fourier = nps.apply_arch_equation_profile(args, "poisson")
        self.assertEqual(fourier.width, 192)
        self.assertEqual(fourier.fourier_sigma, 1.0)
        self.assertEqual(fourier.teacher_profile, "pcjc_v2")

        args.model_arch = "siren"
        siren = nps.apply_arch_equation_profile(args, "hjb")
        self.assertEqual(siren.width, 512)
        self.assertEqual(siren.siren_omega0, 10.0)

    def test_run_tag_scopes_quantized_artifacts_but_not_teacher(self):
        old = nps.RUN_TAG
        try:
            nps.RUN_TAG = nps.normalize_run_tag("seed_17")
            self.assertEqual(nps.arch_prefix("heat", "fourier_mlp"), "heat_fourier_mlp_seed_17")
            checkpoint, metadata = nps.fp32_artifacts("heat", "fourier_mlp")
            self.assertEqual(checkpoint.name, "heat_fourier_mlp_fp32_converged.pt")
            self.assertEqual(metadata.name, "heat_fourier_mlp_fp32_convergence.json")
            with self.assertRaisesRegex(ValueError, "run tag"):
                nps.normalize_run_tag("../bad")
        finally:
            nps.RUN_TAG = old

    def test_collect_rows_accepts_non_mlp_adaptive_v2_label(self):
        keys = nps.SUMMARY_METRIC_KEYS
        metrics = lambda value: {key: float(value) for key in keys}
        (nps.OUT_DIR / "heat_fourier_mlp_baseline_w4a8.json").write_text(
            json.dumps({"metrics": {"FP32": metrics(0.5), "PDE-QAT-W4A8": metrics(2.0)}}),
            encoding="utf-8",
        )
        (nps.OUT_DIR / "heat_fourier_mlp_baseline_w4a32.json").write_text(
            json.dumps({"metrics": {"FP32": metrics(0.5), "PDE-QAT-W4A32": metrics(3.0)}}),
            encoding="utf-8",
        )
        result = nps.OUT_DIR / "heat_fourier_mlp_fixed_output.json"
        candidate = metrics(1.0)
        candidate["effective_avg_weight_bits"] = 4.0
        result.write_text(
            json.dumps({
                "args": {"target_avg_bits": 4.0, "seed": 7},
                "pcjc_variant_resolved": "fourier_v2",
                "metrics": {"FP32": metrics(0.5), "Fourier-PCJC-v2-PTQ+StructCalib-avg4.00bit": candidate},
            }),
            encoding="utf-8",
        )
        rows = nps.collect_rows("heat", "fourier_mlp", nps.Combo("fixed_output", 1, 2, 2, 1), result)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["pcjc_variant_resolved"], "fourier_v2")
        self.assertIn("adaptive_v2_physics_eligible", rows[0])

    def test_write_best_does_not_promote_ineligible_adaptive_candidate(self):
        nps.SUMMARY_JSON.write_text(
            json.dumps([{
                "equation": "heat",
                "model_arch": "mlp",
                "combo": "failed",
                "method": "MLP-PCJC-v2-PTQ+StructCalib-avg4.00bit",
                "pcjc_variant_resolved": "mlp_v2",
                "score": 10.0,
                "fp32_degradation_objective": 10.0,
                "physics_wins": 2.0,
                "mlp_v2_eligible": 0.0,
                "mse_ratio_vs_pdeqat": 0.5,
                "rel_ratio_vs_pdeqat": 0.5,
                "ratio_pde_residual_mse": 2.0,
            }]),
            encoding="utf-8",
        )
        nps.write_best(equations=["heat"], model_archs=["mlp"])
        best = json.loads((nps.OUT_DIR / "best_by_equation.json").read_text(encoding="utf-8"))
        self.assertEqual(best["heat"], [])

    def test_burgers_has_forbidden_high_rank_candidate(self):
        combos = {combo.name: combo for combo in nps.equation_combos("burgers")}
        combo = combos["burgers_forbidden_high_rank_output"]
        self.assertEqual(combo.rank, 8)
        self.assertGreater(combo.forbidden, 1.0)

    def test_legacy_siren_scoring_is_unchanged(self):
        candidate = {key: 1.0 for key in nps.SCORE_PHYSICS_KEYS}
        candidate.update({"mse_to_exact": 1.0, "rel_l2_to_exact": 1.0})
        fp32 = dict(candidate)
        pde_qat = {key: 2.0 for key in candidate}
        legacy = nps.score_candidate(candidate, fp32, pde_qat)
        self.assertNotIn("mlp_v2_eligible", legacy)
        self.assertEqual(legacy["accuracy_gate"], 1.0)

    def test_write_scoped_summaries_creates_one_file_per_architecture_equation(self):
        nps.SUMMARY_JSON.write_text(
            json.dumps(
                [
                    {"equation": "burgers", "model_arch": "siren", "combo": "a", "score": 1.0},
                    {"equation": "heat", "model_arch": "siren", "combo": "b", "score": 2.0},
                    {"equation": "heat", "model_arch": "mlp", "combo": "c", "score": 3.0},
                ]
            ),
            encoding="utf-8",
        )

        nps.write_scoped_summaries(equations=["burgers", "heat"], model_archs=["siren"])

        burgers_csv = nps.OUT_DIR / "siren_burgers_summary.csv"
        heat_csv = nps.OUT_DIR / "siren_heat_summary.csv"
        self.assertTrue(burgers_csv.exists())
        self.assertTrue(heat_csv.exists())
        self.assertIn("a", burgers_csv.read_text(encoding="utf-8"))
        self.assertIn("b", heat_csv.read_text(encoding="utf-8"))
        self.assertFalse((nps.OUT_DIR / "mlp_heat_summary.csv").exists())

    def test_only_fp32_trains_each_requested_architecture_equation_pair(self):
        calls = []

        def fake_train(eq, device, args, force=False):
            calls.append((eq, args.model_arch, force, args.fp32_stage_profile))
            return {"equation": eq, "model_arch": args.model_arch}

        with mock.patch.object(nps, "train_converged_fp32", side_effect=fake_train), \
             mock.patch.object(nps, "validate_fp32_teacher", return_value={}):
            code = nps.main(
                [
                    "--model_archs", "siren,fourier_mlp",
                    "--equations", "heat,poisson",
                    "--only_fp32",
                    "--force_fp32",
                    "--fp32_stage_profile", "burgers",
                ]
            )

        self.assertEqual(code, 0)
        self.assertEqual(
            calls,
            [
                ("heat", "siren", True, "burgers"),
                ("poisson", "siren", True, "burgers"),
                ("heat", "fourier_mlp", True, "burgers"),
                ("poisson", "fourier_mlp", True, "burgers"),
            ],
        )

    def test_train_converged_fp32_retrains_stale_metadata(self):
        args = argparse.Namespace(
            **{
                **vars(self._args("mlp")),
                "fp32_stage_profile": "burgers",
            }
        )
        ckpt = nps.CKPT_DIR / "burgers_fp32_converged.pt"
        ckpt.write_bytes(b"stale checkpoint placeholder")
        stale_log = nps.OUT_DIR / "burgers_fp32_convergence.json"
        stale_log.write_text(
            json.dumps(
                {
                    "equation": "burgers",
                    "checkpoint": "D:\\mycode\\PCJC-EXP\\outputs\\new_paradigm_search\\checkpoints\\burgers_fp32_converged.pt",
                    "model_config": {"width": 96, "depth": 5},
                }
            ),
            encoding="utf-8",
        )

        class FakePhysics:
            input_dim = 1
            output_dim = 1

            def sample_interior(self, n, device):
                return torch.ones(int(n), 1, device=device)

            def exact_solution(self, xt):
                return torch.zeros(xt.shape[0], 1, device=xt.device)

            def pde_residual(self, model, xt):
                return model(xt) * 0.0

            def sample_boundary_times(self, n, device):
                return torch.zeros(int(n), 1, device=device)

            def periodic_boundary_error(self, model, boundary):
                return model(boundary).pow(2).mean() * 0.0

        trained_models = []

        def fake_build_model(_args, physics):
            model = torch.nn.Linear(physics.input_dim, physics.output_dim)
            trained_models.append(model)
            return model

        with mock.patch.object(nps, "create_physics", return_value=FakePhysics()), \
             mock.patch.object(nps, "build_sweep_model", side_effect=fake_build_model), \
             mock.patch.object(nps, "fixed_validation_sets", return_value={}), \
             mock.patch.object(nps, "resolve_stages_for_args", return_value=[(1, 1e-3)]), \
             mock.patch.object(
                 nps,
                 "validation_metrics",
                 return_value={
                     "val_mse": 0.0,
                     "val_rel_l2": 0.0,
                     "val_pde_mse": 0.0,
                     "val_bc": 0.0,
                     "val_total_default_loss": 0.0,
                 },
             ):
            payload = nps.train_converged_fp32("burgers", torch.device("cpu"), args, force=False)

        self.assertEqual(payload["model_arch"], "mlp")
        self.assertEqual(payload["model_config"]["model_arch"], "mlp")
        self.assertEqual(payload["checkpoint"], str(ckpt))
        self.assertIn("fp32_training_time_sec", payload)
        self.assertGreaterEqual(payload["fp32_training_time_sec"], 0.0)
        self.assertFalse(payload["fp32_teacher_reused"])
        self.assertEqual(len(trained_models), 1)

    def test_only_fp32_writes_training_time_summary(self):
        def fake_train(eq, device, args, force=False):
            return {
                "equation": eq,
                "model_arch": args.model_arch,
                "checkpoint": str(nps.CKPT_DIR / f"{eq}_{args.model_arch}_fp32_converged.pt"),
                "fp32_training_time_sec": 12.5 if eq == "heat" else 7.25,
                "fp32_teacher_reused": False,
                "best_metrics": {
                    "val_total_default_loss": 0.1,
                    "val_mse": 0.2,
                    "val_rel_l2": 0.3,
                    "val_pde_mse": 0.4,
                    "val_bc": 0.5,
                },
            }

        with mock.patch.object(nps, "train_converged_fp32", side_effect=fake_train), \
             mock.patch.object(nps, "validate_fp32_teacher", return_value={}):
            code = nps.main(
                [
                    "--model_archs", "siren",
                    "--equations", "heat,poisson",
                    "--only_fp32",
                    "--fp32_stage_profile", "burgers",
                ]
            )

        self.assertEqual(code, 0)
        summary_json = nps.OUT_DIR / "fp32_training_times.json"
        summary_csv = nps.OUT_DIR / "fp32_training_times.csv"
        self.assertTrue(summary_json.exists())
        self.assertTrue(summary_csv.exists())
        rows = json.loads(summary_json.read_text(encoding="utf-8"))
        self.assertEqual([row["equation"] for row in rows], ["heat", "poisson"])
        self.assertEqual(rows[0]["fp32_training_time_sec"], 12.5)
        self.assertIn("fp32_training_time_sec", summary_csv.read_text(encoding="utf-8"))

    def test_missing_baseline_json_does_not_force_method_checkpoint_retraining(self):
        commands = []

        def fake_run_command(eq, model_arch, group, name, cmd, output_json, log_path):
            commands.append(cmd)
            output_json.write_text(json.dumps({"metrics": {}}), encoding="utf-8")

        with mock.patch.object(nps, "validate_fp32_teacher", return_value={}), \
             mock.patch.object(nps, "run_command", side_effect=fake_run_command):
            code = nps.main(
                [
                    "--model_archs", "siren",
                    "--equations", "navier_stokes2d",
                    "--skip_fp32",
                    "--skip_sweep",
                    "--include_tc_qat",
                    "--include_awq_pde",
                ]
            )

        self.assertEqual(code, 0)
        self.assertGreaterEqual(len(commands), 1)
        w4a8_cmd = commands[0]
        self.assertNotIn("--force_pde_qat_train", w4a8_cmd)
        self.assertNotIn("--force_tc_qat_train", w4a8_cmd)
        self.assertNotIn("--force_awq_pde", w4a8_cmd)


if __name__ == "__main__":
    unittest.main()
