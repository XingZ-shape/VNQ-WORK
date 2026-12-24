import unittest

from pcjc_exp.runtime.heap_allocation import allocate_incremental_bits


class PCJCHeapAllocationTests(unittest.TestCase):
    def test_preserves_scan_order_ties_and_budget(self):
        costs = {
            (0, 0, 3): 10.0, (0, 0, 4): 8.0, (0, 0, 6): 7.0,
            (0, 1, 3): 10.0, (0, 1, 4): 8.0, (0, 1, 6): 6.0,
            (1, 0, 3): 5.0, (1, 0, 4): 4.5, (1, 0, 6): 4.0,
        }
        result = allocate_incremental_bits(
            initial_bits=[[3, 3], [3]],
            bit_choices=[3, 4, 6],
            row_params=[2, 4],
            bit_budget=28,
            distortion=lambda layer, channel, bits: costs[(layer, channel, bits)],
            full_tie_break=False,
        )
        self.assertEqual(result, [[4, 4], [3]])

    def test_full_tuple_tie_break_matches_mlp_order(self):
        costs = {
            (0, 0, 3): 10.0, (0, 0, 4): 8.0,
            (0, 1, 3): 10.0, (0, 1, 4): 8.0,
        }
        result = allocate_incremental_bits(
            initial_bits=[[3, 3]],
            bit_choices=[3, 4],
            row_params=[1],
            bit_budget=7,
            distortion=lambda layer, channel, bits: costs[(layer, channel, bits)],
            full_tie_break=True,
        )
        self.assertEqual(result, [[4, 3]])


if __name__ == "__main__":
    unittest.main()
