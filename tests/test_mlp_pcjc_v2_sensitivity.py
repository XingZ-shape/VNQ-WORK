import unittest

import torch

from pcjc_exp.mlp_pcjc.sensitivity import globally_normalize_channel_sensitivity


class TestMLPPCJCV2Sensitivity(unittest.TestCase):
    def test_global_normalization_preserves_layer_ratio(self):
        raw = [torch.tensor([1.0, 2.0]), torch.tensor([100.0, 200.0])]
        normalized = globally_normalize_channel_sensitivity(raw, floor_ratio=0.0)
        self.assertAlmostEqual(
            normalized[1].mean().item() / normalized[0].mean().item(),
            100.0,
            places=5,
        )

    def test_floor_is_global_not_per_layer(self):
        raw = [torch.tensor([0.0]), torch.tensor([10.0])]
        normalized = globally_normalize_channel_sensitivity(raw, floor_ratio=0.1)
        self.assertGreater(normalized[0].item(), 0.0)
        self.assertLess(normalized[0].item(), normalized[1].item())


if __name__ == "__main__":
    unittest.main()
