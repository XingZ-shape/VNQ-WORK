import unittest

import torch

from pcjc_exp.models import MLP
from pcjc_exp.mlp_pcjc.calibration import calibrate_mlp_pcjc_ptq
from pcjc_exp.mlp_pcjc.quantization import MLPPCJCV2QuantModel
from pcjc_exp.physics import create_physics
from pcjc_exp.runtime.equivalence import rng_fingerprint
from pcjc_exp.runtime.frozen_teacher_cache import build_frozen_teacher_batch


class PCJCTeacherCacheTests(unittest.TestCase):
    def test_cache_matches_direct_teacher_targets_and_preserves_rng(self):
        torch.manual_seed(5)
        teacher = MLP(width=8, depth=1)
        physics = create_physics("heat")
        interior = physics.sample_interior(8, torch.device("cpu"))
        boundary = physics.sample_boundary_times(4, torch.device("cpu"))
        before = rng_fingerprint()
        cached = build_frozen_teacher_batch(teacher, physics, interior, boundary)
        self.assertEqual(before, rng_fingerprint())
        self.assertTrue(torch.equal(cached.output, teacher(interior).detach()))
        self.assertTrue(torch.equal(cached.residual, physics.pde_residual(teacher, interior).detach()))
        direct_derivatives = physics.derivative_components_for_structure(teacher, interior)
        self.assertEqual(len(cached.derivatives), len(direct_derivatives))
        for expected, actual in zip(direct_derivatives, cached.derivatives):
            self.assertTrue(torch.equal(expected.detach(), actual))
        direct_boundary = physics.boundary_components(teacher, boundary)
        self.assertTrue(torch.equal(cached.boundary_value, direct_boundary["value_gap"].detach()))
        self.assertTrue(torch.equal(cached.boundary_derivative, direct_boundary["derivative_gap"].detach()))

    def test_teacher_forward_count_is_independent_of_calibration_steps(self):
        class CountingMLP(MLP):
            def __init__(self):
                super().__init__(width=8, depth=1)
                self.forward_calls = 0

            def forward(self, inputs):
                self.forward_calls += 1
                return super().forward(inputs)

        def run(steps):
            torch.manual_seed(9)
            teacher = CountingMLP()
            quant = MLPPCJCV2QuantModel(teacher, [[4] * 8, [4]])
            calibrate_mlp_pcjc_ptq(
                teacher,
                quant,
                create_physics("heat"),
                torch.device("cpu"),
                reconstruction_steps=steps,
                structure_steps=steps,
                calibration_batches=1,
                validation_batches=1,
                batch=8,
                generator=None,
                pcjc_weights=None,
            )
            return teacher.forward_calls

        self.assertEqual(run(1), run(3))


if __name__ == "__main__":
    unittest.main()
