import unittest
from unittest import mock

import torch

from pcjc_exp.models import MLP
from pcjc_exp.sensitivity import DirectionInfo
from pcjc_exp.mlp_pcjc.allocation import allocate_mlp_pcjc_bits
import pcjc_exp.mlp_pcjc.allocation as allocation_module
from pcjc_exp.runtime.candidate_kernels import CandidateCostGrid


def empty_direction(layer):
    return DirectionInfo(torch.empty(0, *layer.weight.shape), torch.empty(0))


class TestMLPPCJCV2Allocation(unittest.TestCase):
    def test_budget_and_endpoint_floors(self):
        model = MLP(width=4, depth=2)
        linear = [module for module in model.net if isinstance(module, torch.nn.Linear)]
        sensitivity = [torch.ones(4), torch.ones(4), torch.ones(1)]
        result = allocate_mlp_pcjc_bits(
            model,
            sensitivity,
            [empty_direction(layer) for layer in linear],
            [3, 4, 6, 8],
            6.0,
            first_min_bits=8,
            last_min_bits=8,
            hidden_min_bits=3,
        )
        self.assertTrue(all(bits == 8 for bits in result.bits_by_layer[0]))
        self.assertEqual(result.bits_by_layer[-1], [8])
        self.assertLessEqual(result.average_bits, 6.0 + 1e-9)

    def test_infeasible_floor_budget_is_rejected(self):
        model = MLP(width=4, depth=2)
        linear = [module for module in model.net if isinstance(module, torch.nn.Linear)]
        with self.assertRaisesRegex(ValueError, "infeasible"):
            allocate_mlp_pcjc_bits(
                model,
                [torch.ones(4), torch.ones(4), torch.ones(1)],
                [empty_direction(layer) for layer in linear],
                [3, 4, 6, 8],
                4.5,
                first_min_bits=8,
                last_min_bits=8,
                hidden_min_bits=3,
            )

    def test_direction_penalty_prioritizes_aligned_channel(self):
        model = MLP(width=4, depth=1)
        linear = [module for module in model.net if isinstance(module, torch.nn.Linear)]
        with torch.no_grad():
            linear[0].weight[:] = torch.tensor([0.31, -0.83])
        directions = torch.zeros(1, *linear[0].weight.shape)
        directions[0, 0] = torch.tensor([1.0, 0.0])
        result = allocate_mlp_pcjc_bits(
            model,
            [torch.zeros(4), torch.zeros(1)],
            [DirectionInfo(directions, torch.tensor([10.0])), empty_direction(linear[1])],
            [3, 8],
            4.0,
            hidden_min_bits=3,
            reconstruction_weight=0.0,
            direction_weight=10.0,
        )
        self.assertGreater(result.bits_by_layer[0][0], result.bits_by_layer[0][1])

    def test_verify_mode_falls_back_when_vector_costs_change_assignments(self):
        model = MLP(width=4, depth=1)
        linear = [module for module in model.net if isinstance(module, torch.nn.Linear)]
        directions = torch.zeros(1, *linear[0].weight.shape)
        directions[0, 0] = torch.tensor([1.0, 0.0])
        kwargs = dict(
            model=model,
            channel_sensitivity=[torch.zeros(4), torch.zeros(1)],
            direction_infos=[DirectionInfo(directions, torch.tensor([10.0])), empty_direction(linear[1])],
            bit_choices=[3, 8],
            target_avg_bits=4.0,
            hidden_min_bits=3,
            reconstruction_weight=0.0,
            direction_weight=10.0,
        )
        reference = allocate_mlp_pcjc_bits(**kwargs, runtime_mode="reference")
        original = allocation_module.candidate_cost_grid

        def distorted(*args, **inner_kwargs):
            grid = original(*args, **inner_kwargs)
            costs = torch.zeros_like(grid.costs)
            costs[:, 0] = torch.arange(1, costs.shape[0] + 1, device=costs.device)
            return CandidateCostGrid(costs, grid.alpha_indices, grid.alphas, grid.scalar_fallback_count)

        with mock.patch.object(allocation_module, "candidate_cost_grid", side_effect=distorted):
            accelerated = allocate_mlp_pcjc_bits(**kwargs, runtime_mode="accelerated")
            verified = allocate_mlp_pcjc_bits(**kwargs, runtime_mode="verify")
        self.assertNotEqual(accelerated.bits_by_layer, reference.bits_by_layer)
        self.assertEqual(verified.bits_by_layer, reference.bits_by_layer)
        self.assertEqual(
            [value.tolist() for value in verified.alpha_by_layer],
            [value.tolist() for value in reference.alpha_by_layer],
        )


if __name__ == "__main__":
    unittest.main()
