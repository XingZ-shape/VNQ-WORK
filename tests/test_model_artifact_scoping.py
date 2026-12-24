import unittest
from pathlib import Path

from pcjc_exp.experiment import _model_scoped_artifact


class ModelArtifactScopingTests(unittest.TestCase):
    def test_already_scoped_fourier_path_is_not_scoped_twice(self):
        path = "outputs/checkpoints/heat_fourier_mlp_fp32_converged.pt"
        resolved = _model_scoped_artifact(path, "heat", "fourier_mlp")
        self.assertEqual(Path(resolved).name, "heat_fourier_mlp_fp32_converged.pt")

    def test_scoping_is_idempotent_for_architectures_with_underscores(self):
        path = "outputs/checkpoints/heat_fp32_converged.pt"
        once = _model_scoped_artifact(path, "heat", "fourier_mlp")
        twice = _model_scoped_artifact(once, "heat", "fourier_mlp")
        self.assertEqual(Path(once).name, "heat_fp32_converged_fourier_mlp.pt")
        self.assertEqual(twice, once)

    def test_existing_single_token_architectures_keep_their_paths(self):
        for architecture in ("siren", "piratenet"):
            path = f"outputs/checkpoints/heat_{architecture}_fp32_converged.pt"
            resolved = _model_scoped_artifact(path, "heat", architecture)
            self.assertEqual(resolved, path)

    def test_plain_mlp_keeps_only_equation_scoping(self):
        resolved = _model_scoped_artifact(
            "outputs/checkpoints/burgers_fp32_converged.pt",
            "heat",
            "mlp",
        )
        self.assertEqual(Path(resolved).name, "heat_fp32_converged.pt")


if __name__ == "__main__":
    unittest.main()
