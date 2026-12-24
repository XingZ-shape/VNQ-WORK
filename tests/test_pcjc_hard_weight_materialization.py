import unittest

import torch
import torch.nn as nn

from pcjc_exp.mlp_pcjc.quantization import MLPPCJCV2QuantLinear
from pcjc_exp.poseidon_l.quantization import SwitchableQuantWrapper
from pcjc_exp.poseidon_l.pcjc_quant import apply_bits_and_alphas
from pcjc_exp.quantization import ChannelQuantLinear


class PCJCHardWeightMaterializationTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(11)
        self.inputs = torch.randn(5, 3)

    def test_coordinate_quant_linear_materializes_exact_weight_and_output(self):
        quant = ChannelQuantLinear(nn.Linear(3, 4), [4, 4, 4, 4])
        weight = quant.quantized_weight().detach().clone()
        output = quant(self.inputs).detach().clone()
        quant.materialize_hard_weight()
        self.assertTrue(torch.equal(weight, quant.hard_weight))
        self.assertTrue(torch.equal(output, quant(self.inputs)))

    def test_mlp_v2_hardening_materializes_exact_weight(self):
        quant = MLPPCJCV2QuantLinear(nn.Linear(3, 4), [4, 4, 4, 4])
        quant.harden()
        self.assertIsNotNone(quant.hard_weight)
        self.assertTrue(torch.equal(quant.hard_weight, quant.quantized_weight()))
        self.assertTrue(torch.equal(quant(self.inputs), torch.nn.functional.linear(self.inputs, quant.hard_weight, quant.bias_fp)))

    def test_poseidon_wrapper_materializes_exact_weight_and_output(self):
        wrapper = SwitchableQuantWrapper(nn.Linear(3, 4), "linear")
        wrapper.enabled = True
        wrapper.set_uniform_bits(4)
        weight = wrapper.quantized_weight().detach().clone()
        output = wrapper(self.inputs).detach().clone()
        wrapper.materialize_hard_weight()
        self.assertTrue(torch.equal(weight, wrapper.hard_weight))
        self.assertTrue(torch.equal(output, wrapper(self.inputs)))

    def test_poseidon_pcjc_finalization_materializes_weight(self):
        model = nn.Sequential(SwitchableQuantWrapper(nn.Linear(3, 4), "linear"))
        wrapper = model[0]
        self.assertFalse(wrapper.enabled)
        apply_bits_and_alphas(
            model,
            [[3, 4, 5, 6]],
            [torch.tensor([0.4, 0.5, 0.6, 0.7])],
        )
        self.assertIsNotNone(wrapper.hard_weight)
        wrapper.enabled = True
        self.assertTrue(torch.equal(wrapper.hard_weight, wrapper.quantized_weight()))


if __name__ == "__main__":
    unittest.main()
