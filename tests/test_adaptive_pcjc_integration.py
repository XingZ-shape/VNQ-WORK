import argparse
import unittest

import torch

from pcjc_exp.experiment import maybe_build_adaptive_pcjc_v2
from pcjc_exp.models import create_coordinate_model
from pcjc_exp.physics import create_physics


class OutputGenerator:
    def signature_vector(self, model, device, weights, **kwargs):
        return model(torch.zeros(8, 2, device=device)).reshape(-1)


class AdaptivePCJCIntegrationTests(unittest.TestCase):
    def test_all_adaptive_routes_build_hardened_strict_ptq_models(self):
        cases = {
            "mlp": "mlp_v2",
            "fourier_mlp": "fourier_v2",
            "piratenet": "pirate_v2",
            "siren": "siren_v2",
        }
        for arch, variant in cases.items():
            with self.subTest(arch=arch):
                torch.manual_seed(13)
                teacher = create_coordinate_model(
                    arch, width=8, depth=2, input_dim=2, output_dim=1, fourier_features=4
                )
                args = argparse.Namespace(
                    pcjc_n_points=8,
                    pcjc_hutchinson_samples=1,
                    pcjc_lowrank_rank=1,
                    pcjc_runtime_mode="reference",
                    batch=8,
                )
                result = maybe_build_adaptive_pcjc_v2(
                    variant,
                    teacher=teacher,
                    physics=create_physics("heat"),
                    device=torch.device("cpu"),
                    requested_methods={"pcjc"},
                    generator=OutputGenerator(),
                    pcjc_weights=object(),
                    pcjc_boundary_weights=object(),
                    bit_choices=[3, 4, 6, 8],
                    alpha_grid=[0.8, 1.0],
                    target_avg_bits=8.0,
                    args=args,
                )
                self.assertTrue(result.models["pcjc"].is_hardened)
                self.assertTrue(result.diagnostics["teacher_unchanged"])
                self.assertTrue(result.diagnostics["ptq_parameter_boundary_ok"])

    def test_fourier_route_builds_hardened_ptq_model_with_specific_label(self):
        torch.manual_seed(3)
        teacher = create_coordinate_model(
            "fourier_mlp", width=8, depth=1, input_dim=2, output_dim=1, fourier_features=4
        )
        args = argparse.Namespace(
            pcjc_n_points=8,
            pcjc_hutchinson_samples=1,
            pcjc_lowrank_rank=1,
            pcjc_runtime_mode="reference",
            batch=8,
        )
        result = maybe_build_adaptive_pcjc_v2(
            "fourier_v2",
            teacher=teacher,
            physics=create_physics("heat"),
            device=torch.device("cpu"),
            requested_methods={"pcjc"},
            generator=OutputGenerator(),
            pcjc_weights=object(),
            pcjc_boundary_weights=object(),
            bit_choices=[3, 4, 6, 8],
            alpha_grid=[0.8, 1.0],
            target_avg_bits=8.0,
            args=args,
        )
        self.assertIsNotNone(result)
        self.assertTrue(result.models["pcjc"].is_hardened)
        self.assertTrue(result.labels["pcjc"].startswith("Fourier-PCJC-v2-PTQ"))
        self.assertTrue(result.diagnostics["teacher_unchanged"])


if __name__ == "__main__":
    unittest.main()
