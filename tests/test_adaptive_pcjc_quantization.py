import unittest

import torch
import torch.nn as nn

from pcjc_exp.models import create_coordinate_model
from pcjc_exp.mlp_pcjc.quantization import MLPPCJCV2QuantLinear, MLPPCJCV2QuantModel, teacher_fingerprint


class AdaptivePCJCQuantizationTests(unittest.TestCase):
    def test_recursive_wrapper_supports_every_coordinate_architecture(self):
        for arch in ("mlp", "fourier_mlp", "piratenet", "siren"):
            with self.subTest(arch=arch):
                teacher = create_coordinate_model(
                    arch, width=12, depth=3, input_dim=2, output_dim=1, fourier_features=8
                )
                fp_layers = [module for module in teacher.modules() if isinstance(module, nn.Linear)]
                bits = [[4] * layer.out_features for layer in fp_layers]
                before = teacher_fingerprint(teacher)
                quant = MLPPCJCV2QuantModel(teacher, bits)
                self.assertEqual(len(quant.quant_layers()), len(fp_layers))
                self.assertFalse(any(isinstance(module, nn.Linear) for module in quant.modules()))
                self.assertEqual(tuple(quant(torch.randn(5, 2)).shape), (5, 1))
                quant.assert_ptq_parameter_boundary()
                self.assertEqual(before, teacher_fingerprint(teacher))

    def test_pirate_gate_parameters_are_frozen_buffers_in_quantized_replica(self):
        teacher = create_coordinate_model("piratenet", width=8, depth=3)
        layers = [module for module in teacher.modules() if isinstance(module, nn.Linear)]
        quant = MLPPCJCV2QuantModel(teacher, [[4] * layer.out_features for layer in layers])
        trainable = [name for name, value in quant.named_parameters() if value.requires_grad]
        self.assertTrue(trainable)
        self.assertFalse(any("alpha_raw" in name for name in trainable))
        self.assertTrue(all("log_alpha" in name or "rounding_logits" in name for name in trainable))


if __name__ == "__main__":
    unittest.main()
