import unittest
from argparse import Namespace
from unittest.mock import patch

from pcjc_exp.experiment import maybe_build_mlp_pcjc_v2, resolve_experiment_pcjc_variant


class TestMLPPCJCV2Integration(unittest.TestCase):
    def test_auto_route_is_isolated_per_coordinate_architecture(self):
        self.assertEqual(
            resolve_experiment_pcjc_variant(
                Namespace(pcjc_variant="auto", model_backend="mlp", model_arch="mlp")
            ),
            "mlp_v2",
        )
        for backend, arch, expected in (
            ("mlp", "siren", "siren_v2"),
            ("mlp", "fourier_mlp", "fourier_v2"),
            ("mlp", "piratenet", "pirate_v2"),
            ("poseidon_l", "mlp", "legacy"),
        ):
            self.assertEqual(
                resolve_experiment_pcjc_variant(
                    Namespace(pcjc_variant="auto", model_backend=backend, model_arch=arch)
                ),
                expected,
            )

    @patch("pcjc_exp.mlp_pcjc.pipeline.build_mlp_pcjc_v2")
    def test_guarded_builder_never_calls_v2_for_legacy(self, build):
        self.assertIsNone(maybe_build_mlp_pcjc_v2("legacy", sentinel=1))
        build.assert_not_called()

    @patch("pcjc_exp.mlp_pcjc.pipeline.build_mlp_pcjc_v2", return_value="built")
    def test_guarded_builder_calls_v2_for_plain_mlp(self, build):
        self.assertEqual(maybe_build_mlp_pcjc_v2("mlp_v2", sentinel=1), "built")
        build.assert_called_once_with(resolved_variant="mlp_v2", sentinel=1)


if __name__ == "__main__":
    unittest.main()
