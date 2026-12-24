import unittest

import torch
import torch.nn as nn

from pcjc_exp.runtime.candidate_kernels import candidate_cost_grid
from pcjc_exp.sensitivity import DirectionInfo
from pcjc_exp.poseidon_l.pcjc_quant import select_channel_alphas_by_grid
from pcjc_exp.poseidon_l.quantization import SwitchableQuantWrapper


class PCJCCandidateKernelTests(unittest.TestCase):
    def test_vector_grid_matches_scalar_indices_and_costs(self):
        rows = torch.tensor([[0.31, -0.83, 0.17], [-0.52, 0.11, 0.77]])
        sensitivity = torch.tensor([2.0, 0.5])
        directions = torch.tensor([[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]])
        info = DirectionInfo(directions, torch.tensor([1.0]))
        ratios = [0.5, 0.75, 1.0, 1.2]
        bits = [3, 4, 8]
        result = candidate_cost_grid(
            rows,
            sensitivity,
            info,
            bits,
            ratios,
            reconstruction_weight=1.0,
            direction_weight=0.7,
            chunk_size=1,
        )

        for channel, row in enumerate(rows):
            base = row.abs().max().clamp_min(1e-6)
            for bit_index, bit in enumerate(bits):
                scalar = []
                for ratio in ratios:
                    alpha = base * ratio
                    qmax = 2 ** (bit - 1) - 1
                    scale = alpha / qmax
                    quant = torch.round(row.clamp(-alpha, alpha) / scale).clamp(-qmax, qmax) * scale
                    delta = quant - row
                    mse = delta.square().mean()
                    projection = (directions[:, channel, :] @ delta).square().sum()
                    scalar.append((1.0 + sensitivity[channel]) * mse + 0.7 * projection)
                expected = torch.stack(scalar)
                self.assertEqual(result.alpha_indices[channel, bit_index].item(), expected.argmin().item())
                self.assertTrue(torch.allclose(result.costs[channel, bit_index], expected.min(), atol=1e-7, rtol=1e-7))

    def test_exact_tie_selects_first_alpha(self):
        result = candidate_cost_grid(
            torch.zeros(1, 3),
            torch.zeros(1),
            DirectionInfo(torch.empty(0, 1, 3), torch.empty(0)),
            [4],
            [0.5, 1.0],
            reconstruction_weight=1.0,
            direction_weight=0.0,
        )
        self.assertEqual(result.alpha_indices.item(), 0)
        self.assertEqual(result.scalar_fallback_count, 1)

    def test_near_tie_uses_scalar_fallback(self):
        result = candidate_cost_grid(
            torch.tensor([[0.125, -0.25, 0.375]]),
            torch.tensor([0.5]),
            DirectionInfo(torch.empty(0, 1, 3), torch.empty(0)),
            [8],
            [0.99999999, 1.0],
            reconstruction_weight=1.0,
            direction_weight=0.0,
            near_tie_threshold=1e-7,
        )
        self.assertGreater(result.scalar_fallback_count, 0)

    def test_poseidon_alpha_search_matches_reference(self):
        torch.manual_seed(3)
        model = nn.Sequential(SwitchableQuantWrapper(nn.Linear(3, 4), "linear"))
        wrapper = model[0]
        directions = DirectionInfo(
            torch.randn(2, 4, 3),
            torch.tensor([2.0, 0.5]),
        )
        kwargs = dict(
            model=model,
            bits_by_layer=[[3, 4, 3, 4]],
            channel_sens=[torch.tensor([0.5, 1.0, 2.0, 0.25])],
            direction_infos=[directions],
            alpha_grid=[0.5, 0.75, 1.0, 1.2],
            sensitivity_lambda=0.5,
            direction_lambda=0.7,
            device=torch.device("cpu"),
        )
        reference = select_channel_alphas_by_grid(**kwargs, runtime_mode="reference")
        accelerated = select_channel_alphas_by_grid(**kwargs, runtime_mode="accelerated")
        self.assertTrue(torch.equal(reference[0], accelerated[0]))


if __name__ == "__main__":
    unittest.main()
