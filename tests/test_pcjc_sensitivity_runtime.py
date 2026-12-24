import unittest

import torch

from pcjc_exp.runtime.sensitivity import hutchinson_gradients


class PCJCSensitivityRuntimeTests(unittest.TestCase):
    def test_reuse_calls_deterministic_signal_once_and_preserves_gradients(self):
        def run(reuse):
            torch.manual_seed(17)
            parameter = torch.nn.Parameter(torch.tensor([2.0]))
            calls = 0

            def signal():
                nonlocal calls
                calls += 1
                return torch.cat([parameter.square(), 3.0 * parameter])

            gradients = hutchinson_gradients(
                signal, [parameter], samples=4, reuse_signal_graph=reuse
            )
            return calls, torch.stack([values[0] for values in gradients])

        reference_calls, reference = run(False)
        accelerated_calls, accelerated = run(True)
        self.assertEqual(reference_calls, 4)
        self.assertEqual(accelerated_calls, 1)
        self.assertTrue(torch.equal(reference, accelerated))


if __name__ == "__main__":
    unittest.main()
