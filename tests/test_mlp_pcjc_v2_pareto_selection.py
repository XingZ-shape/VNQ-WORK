import unittest

import torch

from pcjc_exp.mlp_pcjc.calibration import (
    HardValidationRecord,
    calibrate_mlp_pcjc_ptq,
    evaluate_hard_validation_record,
    select_pareto_hard_state,
)
from pcjc_exp.mlp_pcjc.quantization import MLPPCJCV2QuantModel, teacher_fingerprint
from pcjc_exp.models import MLP
from pcjc_exp.physics import create_physics
from pcjc_exp.runtime.frozen_teacher_cache import build_frozen_teacher_batch


class MLPPCJCV2ParetoSelectionTests(unittest.TestCase):
    def test_selector_minimizes_boundary_within_output_slack(self):
        records = [
            HardValidationRecord(1, {"x": torch.tensor(1)}, 1.00, 4.0, 1.0),
            HardValidationRecord(2, {"x": torch.tensor(2)}, 1.04, 0.2, 0.1),
            HardValidationRecord(3, {"x": torch.tensor(3)}, 1.06, 0.0, 0.0),
            HardValidationRecord(4, {"x": torch.tensor(4)}, 1.04, 0.2, 0.1),
        ]
        selected = select_pareto_hard_state(records, output_slack=0.05)
        self.assertEqual(selected.step, 2)
        self.assertEqual(selected.state["x"].item(), 2)

    def test_hard_validation_is_deterministic_on_frozen_batches(self):
        torch.manual_seed(7)
        teacher = MLP(width=8, depth=1)
        quant = MLPPCJCV2QuantModel(teacher, [[4] * 8, [4]])
        physics = create_physics("heat")
        interior = physics.sample_interior(8, torch.device("cpu")).detach()
        boundary = physics.sample_boundary_times(4, torch.device("cpu")).detach()
        validation = [{
            "interior": interior,
            "boundary": boundary,
            "teacher": build_frozen_teacher_batch(teacher, physics, interior, boundary),
        }]
        first = evaluate_hard_validation_record(teacher, quant, physics, validation, step=0)
        second = evaluate_hard_validation_record(teacher, quant, physics, validation, step=0)
        self.assertEqual(first.output_loss, second.output_loss)
        self.assertEqual(first.boundary_value_loss, second.boundary_value_loss)
        self.assertEqual(first.boundary_derivative_loss, second.boundary_derivative_loss)

    def test_calibration_records_selected_hard_state_and_preserves_teacher(self):
        torch.manual_seed(11)
        teacher = MLP(width=8, depth=1)
        quant = MLPPCJCV2QuantModel(teacher, [[4] * 8, [4]])
        before = teacher_fingerprint(teacher)
        diagnostics = calibrate_mlp_pcjc_ptq(
            teacher,
            quant,
            create_physics("heat"),
            torch.device("cpu"),
            reconstruction_steps=1,
            structure_steps=2,
            batch=8,
            validation_batches=1,
            snapshot_output_slack=0.05,
        )
        self.assertEqual(before, teacher_fingerprint(teacher))
        self.assertEqual(len(diagnostics.validation_records), 3)
        self.assertIn(diagnostics.selected_step, [record["step"] for record in diagnostics.validation_records])
        self.assertEqual(diagnostics.snapshot_output_slack, 0.05)
        self.assertTrue(quant.is_hardened)


if __name__ == "__main__":
    unittest.main()
