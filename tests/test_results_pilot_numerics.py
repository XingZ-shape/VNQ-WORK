"""CPU controls for the independent Results pilot numerical implementation."""

import json
import unittest
from unittest.mock import patch

import numpy as np

from results_pilot.numerics import (
    BASE_COEFFICIENTS,
    _burgers_operators,
    _heat_perturbation_fixture,
    exact_fields,
    identify,
    physical_metrics,
    replay,
    run_numerical_controls,
)


class ResultsPilotNumericsTests(unittest.TestCase):
    def setUp(self):
        self.x = np.arange(32, dtype=np.float64) / 32
        self.t = np.linspace(0.0, 1.0, 101)

    def test_periodic_endpoint_and_nyquist_conventions(self):
        with self.assertRaisesRegex(ValueError, "endpoint=False"):
            exact_fields("heat", np.linspace(0.0, 1.0, 32), self.t)
        initial = (-1.0) ** np.arange(32)
        coefficients = {"nu": 0.01, "c1": 0.2, "c3": 0.01}
        times = np.array([0.0, 0.003])
        evolved, info = replay("heat", self.x, times, initial, coefficients)
        expected = initial * np.exp(-0.01 * (np.pi * 32) ** 2 * times[-1])
        self.assertTrue(info["success"])
        np.testing.assert_allclose(evolved[-1], expected, atol=1e-13, rtol=1e-13)

    def test_physical_energy_mean_and_initial_bias_are_preserved(self):
        exact = exact_fields("heat", self.x, self.t)
        fields = {"x": self.x, "t": self.t, "exact": exact["u"].copy(), **exact}
        fields["u"] = fields["u"] + 0.2
        fields["u_fp32"] = fields["u"].astype(np.float32)
        metrics, trajectories = physical_metrics("heat", fields, teacher_u=exact["u"])
        self.assertAlmostEqual(metrics["initial_mse_to_exact"], 0.04, places=13)
        self.assertAlmostEqual(metrics["initial_mass_error_abs"], 0.2, places=13)
        self.assertAlmostEqual(trajectories["energy"][0], 0.3125 + 0.02, places=13)
        self.assertLess(metrics["mass_balance_defect_max_abs"], 1e-13)
        self.assertLess(metrics["parseval_max_abs_error"], 1e-13)
        self.assertIn("fp32_inference_rel_l2_to_exact", metrics)
        self.assertGreater(metrics["fp32_inference_mse_to_float64_diagnostic"], 0.0)
        np.testing.assert_allclose(trajectories["modal_energy"].sum(axis=1), trajectories["energy"], atol=1e-13)
        json.dumps(metrics, allow_nan=False)

    def test_identification_uses_time_holdout_and_physical_units(self):
        coefficients = {"a": 0.0, "nu": 0.014, "c1": 0.035, "c3": -4e-5}
        fields = _heat_perturbation_fixture(self.x, self.t, coefficients)
        fitted = identify("heat", fields)
        self.assertTrue(fitted["H2"]["identifiable"])
        self.assertEqual(fitted["split_time_indices"]["train"][-1], 40)
        self.assertEqual(fitted["split_time_indices"]["validation"][-1], 60)
        for name in ("nu", "c1", "c3"):
            self.assertAlmostEqual(fitted["H2"]["coefficients"][name] / coefficients[name], 1.0, delta=1e-4)
        changed = {key: value.copy() for key, value in fields.items()}
        changed["ut"][61:] += 100.0
        refitted = identify("heat", changed)
        self.assertEqual(fitted["H2"]["coefficients"], refitted["H2"]["coefficients"])
        self.assertEqual(fitted["H2"]["rho"], refitted["H2"]["rho"])
        self.assertGreater(refitted["H2"]["residual_mse"]["test"], 1000)
        json.dumps(refitted, allow_nan=False)

    def test_exact_ridge_tie_prefers_smallest_rho(self):
        exact = exact_fields("heat", self.x, self.t)
        fields = {"x": self.x, "t": self.t, **exact}
        fields["ut"] = 0.01 * fields["uxx"]
        fit = identify("heat", fields, rhos=(1e-3, 1e-7, 1e-5))
        self.assertEqual(fit["H1"]["rho"], 1e-7)
        self.assertEqual(fit["H2"]["rho"], 1e-7)

    def test_single_mode_identifiability_failure_is_reported(self):
        theta = 2.0 * np.pi * self.x[None, :]
        decay = np.exp(-0.01 * (2.0 * np.pi)**2 * self.t[:, None])
        u = decay * np.sin(theta)
        ux = 2.0 * np.pi * decay * np.cos(theta)
        uxx = -(2.0 * np.pi)**2 * u
        fields = {"x": self.x, "t": self.t, "u": u, "ut": 0.01 * uxx, "ux": ux,
                  "uxx": uxx, "uxxx": -(2.0 * np.pi)**2 * ux, "forcing": np.zeros_like(u)}
        fit = identify("heat", fields)
        self.assertFalse(fit["H2"]["identifiable"])
        self.assertLess(fit["H2"]["rank"], 3)
        json.dumps(fit, allow_nan=False)

    def test_common_initial_state_and_failure_partial_outputs(self):
        times = np.array([0.4, 0.400001, 0.8])
        initial = np.sin(2 * np.pi * self.x) + 1e-5 * (-1.0) ** np.arange(32)
        h0, _ = replay("heat", self.x, times, initial, {"nu": 0.01})
        failing, info = replay("heat", self.x, times, initial, {"nu": -1.0})
        np.testing.assert_array_equal(h0[0], initial)
        np.testing.assert_array_equal(failing[0], initial)
        self.assertFalse(info["success"])
        self.assertEqual(info["n_completed"], 2)
        self.assertTrue(np.isnan(failing[2]).all())
        self.assertEqual(info["coefficients"]["nu"], -1.0)
        json.dumps(info, allow_nan=False)

    def test_burgers_jacobian_and_fixed_forcing(self):
        coefficients = {"a": 1.2, "nu": 0.03, "c1": 0.01, "c3": 2e-5}
        rhs, jacobian, cutoff = _burgers_operators(self.x, coefficients)
        state = exact_fields("burgers", self.x, np.array([0.2]))["u"][0]
        direction = np.cos(6 * np.pi * self.x) + 0.3 * np.sin(2 * np.pi * self.x)
        epsilon = 1e-6
        finite_difference = (rhs(0.2, state + epsilon * direction) - rhs(0.2, state - epsilon * direction)) / (2 * epsilon)
        np.testing.assert_allclose(jacobian(0.2, state) @ direction, finite_difference, atol=2e-8, rtol=2e-8)
        self.assertEqual(cutoff, 10)
        np.testing.assert_allclose(rhs(0.2, np.zeros_like(state)), exact_fields("burgers", self.x, np.array([0.2]))["forcing"][0], atol=0, rtol=0)
        self.assertAlmostEqual(float(rhs(0.2, state).mean()), 0.0, places=12)

    def test_complete_small_numerical_controls(self):
        result = run_numerical_controls()
        json.dumps(result, allow_nan=False)
        failures = {name: check for name, check in result["checks"].items() if not check["passed"]}
        self.assertTrue(result["passed"], failures)

    def test_control_exception_retains_completed_checks(self):
        with patch("results_pilot.numerics.replay", side_effect=RuntimeError("deliberate control failure")):
            result = run_numerical_controls()
        self.assertFalse(result["passed"])
        self.assertTrue(result["checks"]["heat_parseval"]["passed"])
        self.assertEqual(result["checks"]["control_execution_error"]["exception_type"], "RuntimeError")
        json.dumps(result, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
