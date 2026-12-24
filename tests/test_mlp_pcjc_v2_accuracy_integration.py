import unittest
from types import SimpleNamespace

import torch

from pcjc_exp.mlp_pcjc.pipeline import build_mlp_pcjc_v2
from pcjc_exp.mlp_pcjc.quantization import teacher_fingerprint
from pcjc_exp.models import MLP
from pcjc_exp.physics import create_physics


class _Generator:
    cfg = SimpleNamespace(n_points=2, n_boundary=2)

    def signature_vector(self, model, device, weights, **kwargs):
        points = torch.tensor([[0.2, 0.8], [0.7, 0.3]], device=device)
        return model(points).reshape(-1)


class MLPPCJCV2AccuracyIntegrationTests(unittest.TestCase):
    def test_plain_mlp_records_boundary_selection_and_remains_ptq(self):
        torch.manual_seed(37)
        teacher = MLP(width=4, depth=1)
        fingerprint = teacher_fingerprint(teacher)
        args = SimpleNamespace(
            pcjc_runtime_mode="accelerated",
            pcjc_n_points=8,
            pcjc_hutchinson_samples=1,
            pcjc_lowrank_rank=1,
            mlp_pcjc_sensitivity_batches=1,
            mlp_pcjc_validation_batches=1,
            mlp_pcjc_sensitivity_floor_ratio=1e-3,
            mlp_pcjc_output_w=1.0,
            mlp_pcjc_derivative_w=0.25,
            mlp_pcjc_pcjc_w=1.0,
            mlp_pcjc_sens_output_w=None,
            mlp_pcjc_sens_derivative_w=None,
            mlp_pcjc_sens_pcjc_w=None,
            mlp_pcjc_calib_output_w=2.0,
            mlp_pcjc_calib_pde_w=0.1,
            mlp_pcjc_calib_derivative_w=0.25,
            mlp_pcjc_calib_boundary_w=0.2,
            mlp_pcjc_calib_pcjc_w=0.5,
            mlp_pcjc_snapshot_output_slack=0.05,
            mlp_pcjc_reconstruction_w=1.0,
            mlp_pcjc_direction_w=0.5,
            mlp_pcjc_first_layer_min_bits=3,
            mlp_pcjc_last_layer_min_bits=3,
            mlp_pcjc_hidden_min_bits=3,
            mlp_pcjc_allow_two_bit=False,
            mlp_pcjc_reconstruction_steps=1,
            mlp_pcjc_structure_steps=1,
            batch=8,
            calib_lr=1e-3,
        )
        result = build_mlp_pcjc_v2(
            teacher=teacher,
            physics=create_physics("heat"),
            device=torch.device("cpu"),
            requested_methods={"pcjc_output"},
            generator=_Generator(),
            pcjc_weights=object(),
            pcjc_boundary_weights=object(),
            bit_choices=[3, 4, 8],
            alpha_grid=[0.75, 1.0, 1.2],
            target_avg_bits=4.0,
            args=args,
        )

        diagnostics = result.diagnostics
        calibration = diagnostics["profiles"]["pcjc"]["calibration"]["pcjc_output"]
        self.assertEqual(diagnostics["resolved_config"]["calib_boundary_weight"], 0.2)
        self.assertEqual(len(calibration["validation_records"]), 2)
        self.assertGreaterEqual(calibration["selected_step"], 0)
        self.assertEqual(calibration["snapshot_output_slack"], 0.05)
        self.assertEqual(fingerprint, teacher_fingerprint(teacher))
        self.assertTrue(diagnostics["teacher_unchanged"])
        self.assertTrue(diagnostics["ptq_parameter_boundary_ok"])
        self.assertTrue(result.models["pcjc_output"].is_hardened)


if __name__ == "__main__":
    unittest.main()
