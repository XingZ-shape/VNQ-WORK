import unittest

import torch

from pcjc_exp.baselines_awq_pde import AWQPDEConfig, AWQPDELinear, build_awq_pde_model
from pcjc_exp.config import parse_args
from pcjc_exp.models import create_coordinate_model
from pcjc_exp.physics import create_physics
from pcjc_exp.quantization import get_fp_linear_layers


class AWQPDETests(unittest.TestCase):
    def test_awq_pde_builds_quantized_model_from_burgers_teacher(self):
        torch.manual_seed(7)
        device = torch.device("cpu")
        physics = create_physics("burgers")
        fp_model = create_coordinate_model(
            "siren",
            width=8,
            depth=1,
            input_dim=physics.input_dim,
            output_dim=physics.output_dim,
        ).to(device)
        config = AWQPDEConfig(
            bits=4,
            group_size=4,
            calib_batches=1,
            calib_batch=8,
            search_grid=3,
            clip_grid=2,
            mse_w=1.0,
            pde_w=0.01,
            boundary_w=0.0,
        )

        q_model, stats = build_awq_pde_model(fp_model, physics, device, config)

        xt = physics.sample_interior(5, device)
        self.assertEqual(tuple(q_model(xt).shape), (5, physics.output_dim))
        quantized_layers = [m for m in q_model.modules() if isinstance(m, AWQPDELinear) and m.quantize]
        self.assertEqual(len(quantized_layers), len(get_fp_linear_layers(fp_model)))
        self.assertLess(q_model.effective_avg_weight_bits(), 32.0)
        self.assertIn("awq_mean_search_loss", stats)
        self.assertIn("awq_mean_pde_loss", stats)

    def test_awq_pde_first_last_policy_can_exclude_edges(self):
        torch.manual_seed(7)
        device = torch.device("cpu")
        physics = create_physics("burgers")
        fp_model = create_coordinate_model(
            "mlp",
            width=8,
            depth=2,
            input_dim=physics.input_dim,
            output_dim=physics.output_dim,
        ).to(device)
        config = AWQPDEConfig(
            bits=4,
            group_size=4,
            calib_batches=1,
            calib_batch=8,
            search_grid=2,
            clip_grid=1,
            mse_w=1.0,
            pde_w=0.0,
            quantize_first=False,
            quantize_last=False,
        )

        q_model, _ = build_awq_pde_model(fp_model, physics, device, config)

        policy = q_model.first_last_policy()
        self.assertEqual(policy["first_layer_quantized"], 0.0)
        self.assertEqual(policy["last_layer_quantized"], 0.0)
        self.assertGreater(policy["effective_avg_weight_bits"], 4.0)

    def test_cli_exposes_awq_pde_options(self):
        args = parse_args(
            [
                "--config",
                "none",
                "--methods",
                "awq_pde",
                "--awq_bits",
                "3",
                "--awq_group_size",
                "16",
                "--awq_search_grid",
                "5",
                "--awq_pde_w",
                "0.25",
            ]
        )

        self.assertEqual(args.methods, "awq_pde")
        self.assertEqual(args.awq_bits, 3)
        self.assertEqual(args.awq_group_size, 16)
        self.assertEqual(args.awq_search_grid, 5)
        self.assertEqual(args.awq_pde_w, 0.25)


if __name__ == "__main__":
    unittest.main()
