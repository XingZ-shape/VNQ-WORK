import argparse
import unittest

from pcjc_exp.adaptive_pcjc.config import (
    resolve_adaptive_pcjc_config,
    resolve_adaptive_pcjc_variant,
)


class AdaptivePCJCRoutingTests(unittest.TestCase):
    def test_auto_resolves_each_coordinate_architecture_to_its_v2_route(self):
        expected = {
            "mlp": "mlp_v2",
            "fourier_mlp": "fourier_v2",
            "piratenet": "pirate_v2",
            "siren": "siren_v2",
        }
        for arch, variant in expected.items():
            with self.subTest(arch=arch):
                self.assertEqual(resolve_adaptive_pcjc_variant("auto", "mlp", arch), variant)

    def test_legacy_is_preserved_for_every_architecture(self):
        for arch in ("mlp", "fourier_mlp", "piratenet", "siren"):
            self.assertEqual(resolve_adaptive_pcjc_variant("legacy", "mlp", arch), "legacy")

    def test_explicit_route_rejects_wrong_architecture(self):
        with self.assertRaisesRegex(ValueError, "fourier_mlp"):
            resolve_adaptive_pcjc_variant("fourier_v2", "mlp", "siren")

    def test_model_specific_defaults(self):
        args = argparse.Namespace()
        mlp = resolve_adaptive_pcjc_config(args, "mlp_v2")
        fourier = resolve_adaptive_pcjc_config(args, "fourier_v2")
        pirate = resolve_adaptive_pcjc_config(args, "pirate_v2")
        siren = resolve_adaptive_pcjc_config(args, "siren_v2")
        self.assertEqual(mlp.structure_steps, 500)
        self.assertEqual(fourier.reconstruction_steps, 300)
        self.assertEqual(fourier.structure_steps, 700)
        self.assertGreater(fourier.calib_pde_weight, mlp.calib_pde_weight)
        self.assertEqual(pirate.structure_steps, 500)
        self.assertEqual(siren.structure_steps, 500)
        for cfg in (mlp, fourier, pirate, siren):
            self.assertEqual(cfg.first_layer_min_bits, 8)
            self.assertEqual(cfg.last_layer_min_bits, 8)
            self.assertFalse(cfg.allow_two_bit)


if __name__ == "__main__":
    unittest.main()
