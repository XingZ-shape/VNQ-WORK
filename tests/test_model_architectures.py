import unittest

import torch

from pcjc_exp.baselines_pde_qat import PDEQATMLP
from pcjc_exp.config import parse_args
from pcjc_exp.models import MODEL_ARCH_CHOICES, create_coordinate_model
from pcjc_exp.physics import create_physics
from pcjc_exp.quantization import get_fp_linear_layers, make_uniform_channel_quant_model


class ModelArchitectureTests(unittest.TestCase):
    def test_factory_exposes_coordinate_pde_architectures(self):
        for arch in ("siren", "fourier_mlp", "piratenet"):
            self.assertIn(arch, MODEL_ARCH_CHOICES)
            model = create_coordinate_model(
                arch,
                width=16,
                depth=2,
                input_dim=3,
                output_dim=2,
                fourier_features=8,
            )

            xt = torch.randn(5, 3)
            out = model(xt)

            self.assertEqual(tuple(out.shape), (5, 2))
            self.assertGreaterEqual(len(get_fp_linear_layers(model)), 3)

    def test_siren_cli_uses_requested_default_size(self):
        args = parse_args(["--config", "none", "--model_arch", "siren"])

        self.assertEqual(args.model_arch, "siren")
        self.assertEqual(args.width, 512)
        self.assertEqual(args.depth, 5)

        explicit = parse_args(
            [
                "--config",
                "none",
                "--model_arch",
                "siren",
                "--width",
                "32",
                "--depth",
                "2",
            ]
        )
        self.assertEqual(explicit.width, 32)
        self.assertEqual(explicit.depth, 2)

    def test_pde_residual_backpropagates_for_new_architectures(self):
        physics = create_physics("burgers")
        for arch in ("siren", "fourier_mlp", "piratenet"):
            torch.manual_seed(7)
            model = create_coordinate_model(
                arch,
                width=16,
                depth=2,
                input_dim=physics.input_dim,
                output_dim=physics.output_dim,
                fourier_features=8,
            )
            xt = physics.sample_interior(6, torch.device("cpu"))

            loss = physics.pde_residual(model, xt).pow(2).mean()
            loss.backward()

            grads = [p.grad for p in model.parameters() if p.requires_grad]
            self.assertTrue(any(g is not None and torch.isfinite(g).all() for g in grads))

    def test_quantization_wrappers_support_new_architectures(self):
        for arch in ("siren", "fourier_mlp", "piratenet"):
            torch.manual_seed(7)
            model = create_coordinate_model(
                arch,
                width=16,
                depth=2,
                input_dim=2,
                output_dim=1,
                fourier_features=8,
            )
            xt = torch.randn(4, 2)

            q_pcjc = make_uniform_channel_quant_model(
                model,
                bits=4,
                device=torch.device("cpu"),
                quantize_first=True,
                quantize_last=True,
            )
            q_pde = PDEQATMLP(
                model,
                weight_bits=4,
                activation_bits=8,
                quantize_first=True,
                quantize_last=True,
            )

            self.assertEqual(tuple(q_pcjc(xt).shape), (4, 1))
            self.assertEqual(tuple(q_pde(xt).shape), (4, 1))
            self.assertLess(q_pcjc.avg_bits(), 32.0)
            self.assertLess(q_pde.effective_avg_weight_bits(), 32.0)


if __name__ == "__main__":
    unittest.main()
