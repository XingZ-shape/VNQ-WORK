import importlib
import unittest

import torch

from pcjc_exp.config import parse_args
from pcjc_exp.models import create_coordinate_model
from pcjc_exp.physics import create_physics
from pcjc_exp.quantization import ChannelQuantLinear, get_fp_linear_layers


class VNQBaselineTests(unittest.TestCase):
    def _vnq_module(self):
        try:
            return importlib.import_module("pcjc_exp.baselines_vnq")
        except ModuleNotFoundError as exc:
            self.fail(f"VNQ baseline module is missing: {exc}")

    def test_cli_exposes_vnq_options(self):
        try:
            args = parse_args(
                [
                    "--config",
                    "none",
                    "--methods",
                    "vnq",
                    "--vnq_stable_w",
                    "0.75",
                    "--vnq_unstable_w",
                    "3.5",
                    "--vnq_calib_steps",
                    "3",
                    "--vnq_stability_profile",
                    "spectral",
                    "--vnq_neutral_w",
                    "1.25",
                    "--vnq_wave_modes",
                    "5",
                    "--vnq_stability_tol",
                    "1e-4",
                    "--vnq_neutral_tol",
                    "2e-3",
                ]
            )
        except SystemExit as exc:
            self.fail(f"VNQ CLI options are not accepted: {exc}")

        self.assertEqual(args.methods, "vnq")
        self.assertEqual(args.vnq_stable_w, 0.75)
        self.assertEqual(args.vnq_unstable_w, 3.5)
        self.assertEqual(args.vnq_calib_steps, 3)
        self.assertEqual(args.vnq_stability_profile, "spectral")
        self.assertEqual(args.vnq_neutral_w, 1.25)
        self.assertEqual(args.vnq_wave_modes, 5)
        self.assertEqual(args.vnq_stability_tol, 1e-4)
        self.assertEqual(args.vnq_neutral_tol, 2e-3)
        self.assertFalse(args.vnq_alternating)

    def test_cli_exposes_alternating_vnq_options(self):
        try:
            args = parse_args(
                [
                    "--config",
                    "none",
                    "--methods",
                    "vnq",
                    "--vnq_alternating",
                    "--vnq_alternating_rounds",
                    "3",
                    "--vnq_alternating_until_converged",
                    "--vnq_alternating_alpha_tol",
                    "2e-3",
                ]
            )
        except SystemExit as exc:
            self.fail(f"Alternating VNQ CLI options are not accepted: {exc}")

        self.assertTrue(args.vnq_alternating)
        self.assertEqual(args.vnq_alternating_rounds, 3)
        self.assertTrue(args.vnq_alternating_until_converged)
        self.assertEqual(args.vnq_alternating_alpha_tol, 2e-3)

    def test_spectral_certificate_checks_candidate_combination_for_heat(self):
        vnq = self._vnq_module()
        physics = create_physics("heat")
        config = vnq.VNQConfig(
            stability_profile="spectral",
            wave_modes=4,
            stability_tol=1e-6,
            neutral_tol=1e-4,
        )
        candidate_names = ["u_x3 [kappa*ell]", "u_x4 [kappa*ell^2]"]

        stable = vnq.certify_candidate_combination(
            physics,
            candidate_names,
            torch.tensor([0.0, 0.1]),
            config,
        )
        unstable = vnq.certify_candidate_combination(
            physics,
            candidate_names,
            torch.tensor([0.0, -0.1]),
            config,
        )

        self.assertEqual(stable.category, "stable")
        self.assertLessEqual(stable.margin, config.stability_tol)
        self.assertEqual(unstable.category, "unstable")
        self.assertGreater(unstable.margin, config.neutral_tol)
        self.assertIn("spectral", stable.reason)

    def test_candidate_classifier_splits_stable_and_temporal_terms(self):
        vnq = self._vnq_module()

        dispersive = vnq.classify_vnq_candidate("u_x3 [nu*ell]", equation="heat")
        time_like = vnq.classify_vnq_candidate("u_tt", equation="burgers")
        elliptic = vnq.classify_vnq_candidate("u_xx-u_yy", equation="poisson")

        self.assertEqual(dispersive.category, "stable")
        self.assertIn(time_like.category, {"unstable", "unknown"})
        self.assertEqual(elliptic.category, "stable")

    def test_vnq_signature_vector_reports_stability_components(self):
        vnq = self._vnq_module()
        torch.manual_seed(7)
        device = torch.device("cpu")
        physics = create_physics("burgers")
        model = create_coordinate_model(
            "mlp",
            width=8,
            depth=1,
            input_dim=physics.input_dim,
            output_dim=physics.output_dim,
        ).to(device)
        config = vnq.VNQConfig(
            n_points=12,
            n_boundary=8,
            max_spatial_order_extra=1,
            max_poly_degree=2,
            include_boundary=True,
        )

        components = vnq.vnq_signature_components(model, physics, device, config)
        vector = vnq.vnq_signature_vector(model, physics, device, config)
        metrics = vnq.vnq_signature_metrics(model, physics, device, config)

        for key in ("allowed", "stable", "neutral", "unstable", "perp", "boundary"):
            self.assertIn(key, components)
        total_dim = sum(value.numel() for value in components.values())
        self.assertEqual(vector.numel(), total_dim)
        self.assertGreater(vector.numel(), 1)
        self.assertTrue(torch.isfinite(vector).all())
        self.assertIn("vnq_stability_signature_dim", metrics)
        self.assertIn("vnq_stable_dim", metrics)
        self.assertIn("vnq_neutral_dim", metrics)
        self.assertIn("vnq_unstable_dim", metrics)
        self.assertIn("vnq_full_stability_margin", metrics)

    def test_build_vnq_model_from_teacher_uses_channel_quantization(self):
        vnq = self._vnq_module()
        torch.manual_seed(7)
        device = torch.device("cpu")
        physics = create_physics("heat")
        fp_model = create_coordinate_model(
            "siren",
            width=8,
            depth=1,
            input_dim=physics.input_dim,
            output_dim=physics.output_dim,
        ).to(device)
        config = vnq.VNQConfig(
            n_points=8,
            n_boundary=4,
            hutchinson_samples=1,
            lowrank_rank=1,
            calib_steps=1,
            calib_batch=8,
            bit_choices=(2, 4),
            target_avg_bits=4.0,
        )

        q_model, stats = vnq.build_vnq_model(fp_model, physics, device, config)

        xt = physics.sample_interior(5, device)
        self.assertEqual(tuple(q_model(xt).shape), (5, physics.output_dim))
        quantized_layers = [m for m in q_model.modules() if isinstance(m, ChannelQuantLinear)]
        self.assertEqual(len(quantized_layers), len(get_fp_linear_layers(fp_model)))
        self.assertLess(q_model.avg_bits(), 32.0)
        self.assertIn("vnq_stability_signature_dim", stats)
        self.assertIn("vnq_stable_dim", stats)
        self.assertEqual(stats["vnq_ptq_only"], 1.0)

    def test_build_alternating_vnq_model_reports_round_diagnostics(self):
        vnq = self._vnq_module()
        torch.manual_seed(7)
        device = torch.device("cpu")
        physics = create_physics("burgers")
        fp_model = create_coordinate_model(
            "mlp",
            width=8,
            depth=1,
            input_dim=physics.input_dim,
            output_dim=physics.output_dim,
        ).to(device)
        config = vnq.VNQConfig(
            n_points=8,
            n_boundary=4,
            hutchinson_samples=1,
            lowrank_rank=1,
            calib_steps=1,
            calib_batch=8,
            bit_choices=(2, 4),
            target_avg_bits=4.0,
            alternating_rounds=2,
            alternating_until_converged=False,
        )

        q_model, stats = vnq.build_alternating_vnq_model(fp_model, physics, device, config)

        xt = physics.sample_interior(5, device)
        self.assertEqual(tuple(q_model(xt).shape), (5, physics.output_dim))
        self.assertEqual(stats["vnq_alternating"], 1.0)
        self.assertEqual(stats["vnq_alternating_rounds_requested"], 2.0)
        self.assertEqual(stats["vnq_alternating_rounds_completed"], 2.0)
        self.assertIn("vnq_alternating_final_alpha_delta", stats)
        self.assertIn("vnq_alternating_final_bit_changes", stats)
        self.assertIn("vnq_stability_signature_dim", stats)


if __name__ == "__main__":
    unittest.main()
