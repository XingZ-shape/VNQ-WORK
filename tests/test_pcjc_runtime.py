import unittest

import torch

from pcjc_exp.config import parse_args
from pcjc_exp.runtime.equivalence import (
    assert_exact_structure,
    rng_fingerprint,
    tensor_equivalent,
)
from pcjc_exp.runtime.timings import StageTimings


class PCJCRuntimeTests(unittest.TestCase):
    def test_runtime_mode_defaults_to_accelerated(self):
        self.assertEqual(parse_args([]).pcjc_runtime_mode, "accelerated")

    def test_exact_structure_and_tensor_comparison(self):
        assert_exact_structure([[3, 4], [8]], [[3, 4], [8]])
        with self.assertRaisesRegex(AssertionError, "structure mismatch"):
            assert_exact_structure([[3, 4]], [[4, 3]])
        self.assertTrue(tensor_equivalent(torch.tensor([1.0]), torch.tensor([1.0])))
        self.assertFalse(tensor_equivalent(torch.tensor([1.0]), torch.tensor([1.1])))

    def test_timing_does_not_consume_rng(self):
        torch.manual_seed(123)
        before = rng_fingerprint()
        timings = StageTimings()
        with timings.measure("noop", torch.device("cpu")):
            _ = 1 + 1
        self.assertEqual(before, rng_fingerprint())
        self.assertIn("noop", timings.as_dict())
        self.assertGreaterEqual(timings.as_dict()["noop"], 0.0)


if __name__ == "__main__":
    unittest.main()
