import unittest

from pcjc_exp.config import parse_args
from pcjc_exp.mlp_pcjc.config import resolve_mlp_pcjc_variant


class TestMLPPCJCV2Routing(unittest.TestCase):
    def test_auto_uses_architecture_specific_v2_routes(self):
        self.assertEqual(resolve_mlp_pcjc_variant("auto", "mlp", "mlp"), "mlp_v2")
        self.assertEqual(resolve_mlp_pcjc_variant("auto", "mlp", "siren"), "siren_v2")
        self.assertEqual(resolve_mlp_pcjc_variant("auto", "mlp", "fourier_mlp"), "fourier_v2")
        self.assertEqual(resolve_mlp_pcjc_variant("auto", "piratenet", "mlp"), "legacy")
        self.assertEqual(resolve_mlp_pcjc_variant("auto", "poseidon", "mlp"), "legacy")

    def test_explicit_v2_rejects_non_plain_mlp(self):
        with self.assertRaisesRegex(ValueError, "model_arch=mlp"):
            resolve_mlp_pcjc_variant("mlp_v2", "mlp", "siren")

    def test_cli_defaults_to_auto(self):
        args = parse_args([])
        self.assertEqual(args.pcjc_variant, "auto")


if __name__ == "__main__":
    unittest.main()
