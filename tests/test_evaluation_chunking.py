import unittest

import torch

from pcjc_exp.evaluation import evaluate_model


class EvaluationChunkingTests(unittest.TestCase):
    def test_evaluate_model_chunks_solution_forward_pass(self):
        class BatchLimitedModel(torch.nn.Module):
            def __init__(self, max_batch: int):
                super().__init__()
                self.max_batch = int(max_batch)
                self.max_seen = 0

            def forward(self, xt):
                self.max_seen = max(self.max_seen, int(xt.shape[0]))
                if xt.shape[0] > self.max_batch:
                    raise RuntimeError("forward batch too large")
                return 2.0 * xt[:, :1]

        class FakePhysics:
            spatial_dim = 1
            cfg = type("Cfg", (), {"t_max": 1.0, "n_grid_t": 3, "n_grid_x": 5})()

            def evaluation_points(self, device):
                xt = torch.linspace(0.0, 1.0, 10, device=device).view(-1, 1)
                return xt, (10,)

            def exact_solution(self, xt):
                return 2.0 * xt[:, :1]

            def sample_interior(self, n, device):
                return torch.zeros(int(n), 1, device=device)

            def pde_residual(self, model, xt):
                return torch.zeros(xt.shape[0], 1, device=xt.device)

            def sample_boundary_times(self, n, device):
                return torch.zeros(int(n), 1, device=device)

            def periodic_boundary_error(self, model, boundary):
                return torch.tensor(0.0, device=boundary.device)

            def mass_on_grid(self, model, t_values, n_x=128):
                return torch.zeros_like(t_values)

        model = BatchLimitedModel(max_batch=4)
        metrics = evaluate_model(
            model,
            FakePhysics(),
            torch.device("cpu"),
            forward_chunk_size=4,
        )

        self.assertLessEqual(model.max_seen, 4)
        self.assertAlmostEqual(metrics["mse_to_exact"], 0.0)
        self.assertIn("energy_trajectory_mse", metrics)
        self.assertIn("max_energy_error_abs", metrics)
        self.assertIn("mass_trajectory_mse", metrics)

    def test_evaluate_model_returns_finite_conservation_metrics_for_timeless_physics(self):
        class ConstantModel(torch.nn.Module):
            def forward(self, xt):
                return torch.ones(xt.shape[0], 1, device=xt.device)

        class TimelessPhysics:
            spatial_dim = 2
            cfg = type("Cfg", (), {"t_max": 1.0, "n_grid_t": 3, "n_grid_x": 2, "n_grid_y": 2})()

            def evaluation_points(self, device):
                x = torch.tensor([0.0, 1.0], device=device)
                y = torch.tensor([0.0, 1.0], device=device)
                X, Y = torch.meshgrid(x, y, indexing="ij")
                return torch.stack([X.reshape(-1), Y.reshape(-1)], dim=1), (2, 2)

            def exact_solution(self, xt):
                return torch.zeros(xt.shape[0], 1, device=xt.device)

            def sample_interior(self, n, device):
                return torch.zeros(int(n), 2, device=device)

            def pde_residual(self, model, xt):
                return torch.zeros(xt.shape[0], 1, device=xt.device)

            def sample_boundary_times(self, n, device):
                return torch.zeros(int(n), 2, device=device)

            def periodic_boundary_error(self, model, boundary):
                return torch.tensor(0.0, device=boundary.device)

            def mass_on_grid(self, model, t_values, n_x=128):
                return torch.ones_like(t_values)

        metrics = evaluate_model(ConstantModel(), TimelessPhysics(), torch.device("cpu"))

        for key in [
            "mass_trajectory_mse",
            "max_mass_error_abs",
            "mass_drift_error_abs",
            "energy_trajectory_mse",
            "max_energy_error_abs",
            "energy_drift_error_abs",
            "max_energy_drift_abs",
            "max_abs_energy",
        ]:
            self.assertTrue(torch.isfinite(torch.tensor(metrics[key])), key)

        self.assertAlmostEqual(metrics["mass_trajectory_mse"], 1.0)
        self.assertAlmostEqual(metrics["energy_trajectory_mse"], 1.0)
        self.assertAlmostEqual(metrics["mass_drift_error_abs"], 0.0)
        self.assertAlmostEqual(metrics["energy_drift_error_abs"], 0.0)


if __name__ == "__main__":
    unittest.main()
