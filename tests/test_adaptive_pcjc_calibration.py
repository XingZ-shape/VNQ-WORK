import unittest

import torch

from pcjc_exp.mlp_pcjc.calibration import HardValidationRecord, _structure_terms, select_pareto_hard_state
from pcjc_exp.mlp_pcjc.quantization import MLPPCJCV2QuantModel
from pcjc_exp.mlp_pcjc.pipeline import _signal_callbacks
from pcjc_exp.models import MLP
from pcjc_exp.physics import create_physics


class RecordingGenerator:
    def __init__(self):
        self.point_ids = []

    def signature_vector(self, model, device, weights, *, xt=None, boundary=None):
        self.point_ids.append((id(xt), id(boundary)))
        return model(xt).reshape(-1)


class AdaptivePCJCCalibrationTests(unittest.TestCase):
    def test_sensitivity_callback_reuses_fixed_pcjc_points(self):
        teacher = MLP(width=8, depth=1)
        physics = create_physics("burgers")
        generator = RecordingGenerator()
        callback = _signal_callbacks(
            teacher, physics, generator, object(), torch.device("cpu"),
            count=1, points=8, output_weight=0.0, derivative_weight=0.0, pcjc_weight=1.0,
        )[0]
        callback()
        callback()
        self.assertEqual(generator.point_ids[0], generator.point_ids[1])

    def test_structure_terms_share_pcjc_points_between_quantized_and_teacher(self):
        torch.manual_seed(7)
        teacher = MLP(width=8, depth=1)
        quant = MLPPCJCV2QuantModel(teacher, [[4] * 8, [4]])
        physics = create_physics("burgers")
        interior = physics.sample_interior(8, torch.device("cpu")).detach()
        boundary = physics.sample_boundary_times(4, torch.device("cpu")).detach()
        pcjc_interior = physics.pcjc_sample_interior(6, torch.device("cpu")).detach()
        pcjc_boundary = physics.pcjc_sample_boundary(3, torch.device("cpu")).detach()
        generator = RecordingGenerator()
        _structure_terms(
            teacher,
            quant,
            physics,
            {
                "interior": interior,
                "boundary": boundary,
                "pcjc_interior": pcjc_interior,
                "pcjc_boundary": pcjc_boundary,
            },
            torch.device("cpu"),
            generator,
            object(),
        )
        self.assertEqual(generator.point_ids, [(id(pcjc_interior), id(pcjc_boundary))] * 2)

    def test_selector_uses_physics_after_output_slack(self):
        records = [
            HardValidationRecord(
                1, {"x": torch.tensor(1)}, 1.00, 0.1, 0.1,
                pde_loss=10.0, derivative_loss=10.0, pcjc_loss=10.0,
            ),
            HardValidationRecord(
                2, {"x": torch.tensor(2)}, 1.04, 0.2, 0.2,
                pde_loss=0.1, derivative_loss=0.1, pcjc_loss=0.1,
            ),
        ]
        selected = select_pareto_hard_state(records, output_slack=0.05)
        self.assertEqual(selected.step, 2)


if __name__ == "__main__":
    unittest.main()
