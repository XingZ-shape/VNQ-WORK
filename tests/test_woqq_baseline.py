import importlib
import unittest

import torch

from pcjc_exp.config import parse_args
from pcjc_exp.models import create_coordinate_model
from pcjc_exp.physics import create_physics
from pcjc_exp.quantization import ChannelQuantLinear, get_fp_linear_layers


class WOQQBaselineTests(unittest.TestCase):
    def _woqq_module(self):
        try:
            return importlib.import_module("pcjc_exp.baselines_woqq")
        except ModuleNotFoundError as exc:
            self.fail(f"WOQQ baseline module is missing: {exc}")

    def test_cli_exposes_woqq_options(self):
        try:
            args = parse_args(
                [
                    "--config",
                    "none",
                    "--methods",
                    "woqq",
                    "--woqq_lambda_weak",
                    "0.25",
                    "--woqq_fourier_modes",
                    "2",
                    "--woqq_calib_steps",
                    "3",
                ]
            )
        except SystemExit as exc:
            self.fail(f"WOQQ CLI options are not accepted: {exc}")

        self.assertEqual(args.methods, "woqq")
        self.assertEqual(args.woqq_lambda_weak, 0.25)
        self.assertEqual(args.woqq_fourier_modes, 2)
        self.assertEqual(args.woqq_calib_steps, 3)

    def test_weak_observable_vector_reports_category_dimensions(self):
        woqq = self._woqq_module()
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
        config = woqq.WOQQConfig(
            n_points=12,
            n_boundary=8,
            fourier_modes=1,
            local_probes=3,
            include_boundary=True,
        )

        components = woqq.weak_observable_components(model, physics, device, config)
        vector = woqq.weak_observable_vector(model, physics, device, config)

        self.assertIn("global", components)
        self.assertIn("lowfreq", components)
        self.assertIn("local", components)
        self.assertIn("boundary", components)
        total_dim = sum(value.numel() for value in components.values())
        self.assertEqual(vector.numel(), total_dim)
        self.assertGreater(vector.numel(), 1)
        self.assertTrue(torch.isfinite(vector).all())

    def test_build_woqq_model_from_teacher_uses_channel_quantization(self):
        woqq = self._woqq_module()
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
        config = woqq.WOQQConfig(
            n_points=8,
            n_boundary=4,
            fourier_modes=1,
            local_probes=2,
            hutchinson_samples=1,
            lowrank_rank=1,
            calib_steps=1,
            calib_batch=8,
            bit_choices=(2, 4),
            target_avg_bits=4.0,
        )

        q_model, stats = woqq.build_woqq_model(fp_model, physics, device, config)

        xt = physics.sample_interior(5, device)
        self.assertEqual(tuple(q_model(xt).shape), (5, physics.output_dim))
        quantized_layers = [m for m in q_model.modules() if isinstance(m, ChannelQuantLinear)]
        self.assertEqual(len(quantized_layers), len(get_fp_linear_layers(fp_model)))
        self.assertLess(q_model.avg_bits(), 32.0)
        self.assertIn("woqq_weak_defect", stats)
        self.assertIn("woqq_observable_dim", stats)
        self.assertEqual(stats["woqq_ptq_only"], 1.0)


if __name__ == "__main__":
    unittest.main()
