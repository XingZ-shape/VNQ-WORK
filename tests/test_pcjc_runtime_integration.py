import unittest
from types import SimpleNamespace

import torch

from pcjc_exp.mlp_pcjc.pipeline import build_mlp_pcjc_v2
from pcjc_exp.models import MLP


class _DeterministicPhysics:
    pcjc_sampling_profile = "deterministic"

    def pcjc_sample_interior(self, n, device):
        x = torch.linspace(0.0, 1.0, int(n), device=device)
        return torch.stack((x, 1.0 - x), dim=1)

    def derivative_components_for_structure(self, model, interior):
        return [model(interior)]


class _Generator:
    def signature_vector(self, model, device, weights, **kwargs):
        points = torch.tensor([[0.2, 0.8], [0.7, 0.3]], device=device)
        return model(points).reshape(-1)


def _args(runtime_mode):
    return SimpleNamespace(
        pcjc_runtime_mode=runtime_mode,
        mlp_pcjc_sensitivity_batches=1,
        mlp_pcjc_validation_batches=1,
        pcjc_n_points=8,
        mlp_pcjc_output_w=1.0,
        mlp_pcjc_derivative_w=0.25,
        mlp_pcjc_pcjc_w=1.0,
        pcjc_hutchinson_samples=1,
        pcjc_lowrank_rank=1,
        mlp_pcjc_sensitivity_floor_ratio=1e-3,
        mlp_pcjc_first_layer_min_bits=3,
        mlp_pcjc_last_layer_min_bits=3,
        mlp_pcjc_hidden_min_bits=3,
        mlp_pcjc_allow_two_bit=False,
        mlp_pcjc_reconstruction_w=1.0,
        mlp_pcjc_direction_w=0.5,
    )


class PCJCRuntimeIntegrationTests(unittest.TestCase):
    def test_mlp_reference_and_accelerated_are_exactly_equivalent(self):
        torch.manual_seed(23)
        teacher = MLP(width=4, depth=1)
        common = dict(
            teacher=teacher,
            physics=_DeterministicPhysics(),
            device=torch.device("cpu"),
            requested_methods={"pcjc"},
            generator=_Generator(),
            pcjc_weights=object(),
            pcjc_boundary_weights=object(),
            bit_choices=[3, 4, 8],
            alpha_grid=[0.75, 1.0, 1.2],
            target_avg_bits=4.0,
        )

        torch.manual_seed(101)
        reference = build_mlp_pcjc_v2(**common, args=_args("reference"))
        torch.manual_seed(101)
        accelerated = build_mlp_pcjc_v2(**common, args=_args("accelerated"))

        ref_profile = reference.diagnostics["profiles"]["pcjc"]
        acc_profile = accelerated.diagnostics["profiles"]["pcjc"]
        self.assertEqual(
            ref_profile["allocation"]["bits_by_layer"],
            acc_profile["allocation"]["bits_by_layer"],
        )
        self.assertEqual(
            ref_profile["allocation"]["alpha_by_layer"],
            acc_profile["allocation"]["alpha_by_layer"],
        )
        points = torch.tensor([[0.1, 0.9], [0.4, 0.6]])
        self.assertTrue(torch.equal(reference.models["pcjc"](points), accelerated.models["pcjc"](points)))
        self.assertEqual(
            set(ref_profile["stage_timings_sec"]),
            {"sensitivity", "allocation", "hardening"},
        )


if __name__ == "__main__":
    unittest.main()
