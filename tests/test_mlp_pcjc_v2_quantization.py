import unittest

from pcjc_exp.models import MLP
from pcjc_exp.mlp_pcjc.quantization import MLPPCJCV2QuantModel, teacher_fingerprint


class TestMLPPCJCV2Quantization(unittest.TestCase):
    def test_only_quantizer_state_is_trainable_and_teacher_is_immutable(self):
        teacher = MLP(width=8, depth=2)
        before = teacher_fingerprint(teacher)
        bits = [[8] * 8, [4] * 8, [8]]
        quant = MLPPCJCV2QuantModel(teacher, bits)
        names = [name for name, parameter in quant.named_parameters() if parameter.requires_grad]
        self.assertTrue(names)
        self.assertTrue(all("log_alpha" in name or "rounding_logits" in name for name in names))
        quant.assert_ptq_parameter_boundary()
        self.assertEqual(before, teacher_fingerprint(teacher))

    def test_hardening_disables_soft_rounding(self):
        teacher = MLP(width=8, depth=1)
        quant = MLPPCJCV2QuantModel(teacher, [[8] * 8, [8]])
        quant.harden()
        self.assertTrue(quant.is_hardened)
        with self.assertRaisesRegex(RuntimeError, "hardened"):
            quant.enable_soft_rounding()

    def test_temporary_hard_rounding_restores_soft_state(self):
        teacher = MLP(width=8, depth=1)
        quant = MLPPCJCV2QuantModel(teacher, [[4] * 8, [4]])
        with quant.temporary_hard_rounding():
            self.assertTrue(all(layer.is_hardened for layer in quant.quant_layers()))
            self.assertFalse(quant.is_hardened)
        self.assertTrue(all(not layer.is_hardened for layer in quant.quant_layers()))
        self.assertFalse(quant.is_hardened)


if __name__ == "__main__":
    unittest.main()
