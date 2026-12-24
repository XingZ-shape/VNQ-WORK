import unittest

import torch

from pcjc_exp.models import MLP
from pcjc_exp.physics import create_physics
from pcjc_exp.mlp_pcjc.calibration import calibrate_mlp_pcjc_ptq
from pcjc_exp.mlp_pcjc.quantization import MLPPCJCV2QuantModel, teacher_fingerprint


class TestMLPPCJCV2Calibration(unittest.TestCase):
    def test_calibration_never_changes_teacher(self):
        teacher = MLP(width=8, depth=1)
        quant = MLPPCJCV2QuantModel(teacher, [[8] * 8, [8]])
        physics = create_physics("heat")
        before = teacher_fingerprint(teacher)
        diagnostics = calibrate_mlp_pcjc_ptq(
            teacher,
            quant,
            physics,
            torch.device("cpu"),
            reconstruction_steps=1,
            structure_steps=1,
            batch=8,
        )
        self.assertEqual(before, teacher_fingerprint(teacher))
        self.assertEqual(before, diagnostics.teacher_fingerprint)
        self.assertTrue(quant.is_hardened)

    def test_reconstruction_only_calibration_keeps_optimized_quantizer_state(self):
        teacher = MLP(width=8, depth=1)
        quant = MLPPCJCV2QuantModel(teacher, [[4] * 8, [4]])
        before_logits = [layer.rounding_logits.detach().clone() for layer in quant.quant_layers()]
        calibrate_mlp_pcjc_ptq(
            teacher,
            quant,
            create_physics("heat"),
            torch.device("cpu"),
            reconstruction_steps=2,
            structure_steps=0,
            batch=8,
            lr=0.1,
        )
        self.assertTrue(
            any(
                not torch.equal(before, layer.rounding_logits.detach())
                for before, layer in zip(before_logits, quant.quant_layers())
            )
        )


if __name__ == "__main__":
    unittest.main()
