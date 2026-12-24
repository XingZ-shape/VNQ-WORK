import unittest

import torch

from pcjc_exp.bit_allocation import channel_noise_table, channelwise_physics_bit_allocation
from pcjc_exp.calibration import CalibrationWeights, pcjc_structure_calib_losses
from pcjc_exp.models import MLP


class PCJCImprovementTests(unittest.TestCase):
    def test_bit_allocation_honors_first_and_last_layer_min_bits(self):
        model = MLP(width=4, depth=2)
        noise_tables = channel_noise_table(model, [2, 4, 8])
        channel_sens = [torch.ones(table.shape[0]) for table in noise_tables]

        alloc = channelwise_physics_bit_allocation(
            model,
            channel_sens,
            noise_tables,
            [2, 4, 8],
            target_avg_bits=2.0,
            first_layer_min_bits=8,
            last_layer_min_bits=4,
        )

        bits = alloc["bits_by_layer"]
        self.assertTrue(all(bit >= 8 for bit in bits[0]))
        self.assertTrue(all(bit >= 4 for bit in bits[-1]))
        self.assertTrue(all(bit == 2 for bit in bits[1]))
        self.assertEqual(alloc["first_layer_min_bits"], 8)
        self.assertEqual(alloc["last_layer_min_bits"], 4)

    def test_pcjc_structure_losses_include_generator_signature_damage(self):
        class FakePhysics:
            cfg = type("Cfg", (), {"t_max": 1.0})()

            def pde_residual(self, model, xt):
                return model(xt)

        class FakeQuant(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.scale = torch.nn.Parameter(torch.tensor(2.0))

            def forward(self, xt):
                return self.scale * xt[:, :1]

            def alpha_regularization(self):
                return self.scale.pow(2)

        class FakeGenerator:
            def __init__(self):
                self.called = False

            def signature_vector(self, model, device, weights):
                self.called = True
                xt = torch.ones(3, 2, device=device)
                return model(xt).reshape(-1)

        fp_model = FakeQuant()
        q_model = FakeQuant()
        generator = FakeGenerator()
        xt = torch.ones(4, 2)

        losses = pcjc_structure_calib_losses(
            fp_model,
            q_model,
            FakePhysics(),
            xt,
            device=torch.device("cpu"),
            generator=generator,
            pcjc_weights=object(),
            weights=CalibrationWeights(pcjc=0.25),
        )

        self.assertTrue(generator.called)
        self.assertIn("pcjc", losses)
        self.assertGreater(losses["pcjc"].item(), 0.0)


if __name__ == "__main__":
    unittest.main()
