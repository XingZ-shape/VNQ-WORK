import unittest
from argparse import Namespace

from pcjc_exp.config import parse_args
from pcjc_exp.mlp_pcjc.config import resolve_mlp_pcjc_config, resolve_mlp_pcjc_variant


class MLPPCJCV2ConfigIsolationTests(unittest.TestCase):
    def test_parser_separates_sensitivity_and_calibration_defaults(self):
        args = parse_args([])
        self.assertIsNone(args.mlp_pcjc_sens_output_w)
        self.assertIsNone(args.mlp_pcjc_sens_derivative_w)
        self.assertIsNone(args.mlp_pcjc_sens_pcjc_w)
        self.assertEqual(args.mlp_pcjc_calib_output_w, 1.5)
        self.assertEqual(args.mlp_pcjc_calib_pde_w, 0.5)
        self.assertEqual(args.mlp_pcjc_calib_derivative_w, 0.75)
        self.assertEqual(args.mlp_pcjc_calib_boundary_w, 0.5)
        self.assertEqual(args.mlp_pcjc_calib_pcjc_w, 1.0)
        self.assertEqual(args.mlp_pcjc_snapshot_output_slack, 0.05)

    def test_legacy_flags_alias_only_sensitivity_and_explicit_flags_win(self):
        args = parse_args(
            [
                "--mlp_pcjc_output_w", "3.0",
                "--mlp_pcjc_derivative_w", "4.0",
                "--mlp_pcjc_pcjc_w", "5.0",
                "--mlp_pcjc_sens_output_w", "6.0",
                "--mlp_pcjc_calib_output_w", "7.0",
            ]
        )
        config = resolve_mlp_pcjc_config(args)
        self.assertEqual(config.sens_output_weight, 6.0)
        self.assertEqual(config.sens_derivative_weight, 4.0)
        self.assertEqual(config.sens_pcjc_weight, 5.0)
        self.assertEqual(config.calib_output_weight, 7.0)
        self.assertEqual(config.calib_pcjc_weight, 1.0)

    def test_non_plain_mlp_resolves_to_isolated_adaptive_route(self):
        expected = {"siren": "siren_v2", "fourier_mlp": "fourier_v2", "piratenet": "pirate_v2"}
        for arch, variant in expected.items():
            self.assertEqual(resolve_mlp_pcjc_variant("auto", "mlp", arch), variant)
        self.assertEqual(resolve_mlp_pcjc_variant("auto", "poseidon_l", "mlp"), "legacy")


if __name__ == "__main__":
    unittest.main()
