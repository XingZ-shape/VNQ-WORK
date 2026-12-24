"""CPU tests of scientific derivatives, PTQ boundaries and resumable state."""

from __future__ import annotations

import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from pcjc_exp.quantization import ChannelQuantLinear, make_uniform_channel_quant_model
from results_pilot import networks as net


def small_config() -> dict:
    return {
        "teacher_training": {"seed": 7, "width": 4, "depth": 1, "steps": 4, "batch": 4,
                             "lr": 0.001, "validate_every": 2, "save_every": 2,
                             "pde_weight": 0.1, "bc_weight": 0.1, "ic_weight": 0.1},
        "quantization": {"bits": 4, "steps": 4, "batch": 4, "lr": 0.005,
                         "clip_reg": 0.0, "seed": 7, "save_every": 2},
        "_identity": {"protocol_hash": "test", "task_id": "periodic_heat_two_mode_v1"},
    }


def small_data() -> dict:
    generator = np.random.default_rng(1927)
    return {"calibration_interior": generator.random((8, 2)),
            "boundary_t": generator.random((4, 1)), "initial_x": generator.random((4, 1)),
            "validation": generator.random((11, 2)),
            "calibration_batches": generator.integers(0, 8, size=(4, 4))}


class PilotNetworkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.old_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls) -> None:
        torch.set_num_threads(cls.old_threads)

    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.directory = Path(self.temporary.name)
        self.config, self.data = small_config(), small_data()
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(123)
            self.teacher = net.make_teacher(4, 1).eval()

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def assert_states_equal(self, first: dict, second: dict) -> None:
        self.assertEqual(set(first), set(second))
        for name in first:
            self.assertTrue(torch.equal(first[name], second[name]), name)

    def test_analytic_derivatives_and_fixed_original_forcing(self) -> None:
        points = torch.tensor([[0.07, 0.0], [0.31, 0.37], [0.83, 1.0]], dtype=torch.float64)
        for pde in ("heat", "burgers"):
            fields = net.derivatives(lambda value: net.torch_exact(pde, value), points)
            residual = net._residual(pde, fields, points)
            self.assertLess(float(residual.detach().abs().max()), 1e-10)
            self.assertTrue(bool(torch.isfinite(fields["uxxx"]).all()))
        a = torch.tensor(2.0, dtype=torch.float64, requires_grad=True)
        fields = net.derivatives(lambda z: a*z[:, :1]**3 + z[:, 1:2], points)
        torch.testing.assert_close(fields["uxxx"], torch.full((3, 1), 12.0, dtype=torch.float64))
        fields["uxxx"].sum().backward()
        self.assertEqual(float(a.grad), 18.0)
        self.teacher.requires_grad_(False)
        frozen = net.derivatives(self.teacher, points.float())
        self.assertGreater(float(frozen["ux"].detach().abs().max()), 0.0)

    def test_output_ptq_only_changes_quantizer_parameters(self) -> None:
        before = net.model_sha256(self.teacher)
        model, metadata = net.make_quantized(self.teacher, "burgers", "output_ptq", self.directory / "quant",
                                              {"teacher": "test"}, self.config, self.data, "cpu")
        self.assertEqual(before, net.model_sha256(self.teacher))
        self.assertTrue(metadata["teacher_unchanged"])
        self.assertTrue(all(name.endswith(".log_alpha") for name in metadata["trainable_parameters"]))
        self.assertFalse(any(parameter.requires_grad for parameter in model.parameters()))
        self.assertFalse(any(isinstance(layer, ChannelQuantLinear) for layer in model.modules()))
        saved = torch.load(self.directory / "quant/last.pt", weights_only=True, map_location="cpu")
        qstate = saved["state_dict"]
        for name, value in self.teacher.state_dict().items():
            self.assertTrue(torch.equal(value, qstate[name.replace(".weight", ".weight_fp").replace(".bias", ".bias_fp")]))
        artifact = torch.load(self.directory / "quant/quantization.pt", weights_only=True, map_location="cpu")
        for record in artifact["layers"].values():
            self.assertTrue(torch.equal(record["bits_per_channel"], torch.full_like(record["bits_per_channel"], 4)))
            self.assertEqual(record["hard_weight"].dtype, torch.float32)
        self.assertEqual(metadata["completed_steps"], 4)

    def test_float64_diagnostics_do_not_round_hard_weights_again(self) -> None:
        quantized = make_uniform_channel_quant_model(self.teacher, 4, torch.device("cpu"))
        weights = [layer.hard_weight.clone() for layer in quantized.quant_layers()]
        with patch("pcjc_exp.quantization.fake_quant_symmetric_channelwise", side_effect=AssertionError("requantized")):
            diagnostic = net._fixed_copy(quantized, "cpu", torch.float64)
            for expected, layer in zip(weights, diagnostic.quant_layers()):
                self.assertTrue(torch.equal(expected.double(), layer.hard_weight))
            fields = net.evaluate_fields(quantized, "heat", np.arange(8)/8, np.array([0.0, 0.4, 1.0]), "cpu", chunk=5)
        self.assertEqual(fields["u"].shape, (3, 8))
        self.assertEqual(fields["u_fp32"].shape, (3, 8))
        self.assertTrue(all(fields[name].dtype == np.float64 for name in fields))
        quantized.set_quant_trainable(True)
        with self.assertRaisesRegex(ValueError, "already materialized"):
            net.evaluate_fields(quantized, "heat", np.arange(4)/4, np.array([0.0]), "cpu")

    def test_identity_rejects_changed_config_teacher_or_data(self) -> None:
        path = self.directory / "quant"
        args = (self.teacher, "heat", "minmax", path, {"source_hash": "first"})
        net.make_quantized(*args, self.config, self.data, "cpu")
        changed = copy.deepcopy(self.config)
        changed["quantization"]["lr"] *= 2
        with self.assertRaisesRegex(ValueError, "identity mismatch"):
            net.make_quantized(*args, changed, self.data, "cpu", resume=True)
        changed_data = copy.deepcopy(self.data)
        changed_data["validation"][0, 0] += 0.1
        with self.assertRaisesRegex(ValueError, "identity mismatch"):
            net.make_quantized(*args, self.config, changed_data, "cpu", resume=True)
        changed_teacher = copy.deepcopy(self.teacher)
        with torch.no_grad():
            next(changed_teacher.parameters()).add_(0.01)
        with self.assertRaisesRegex(ValueError, "identity mismatch"):
            net.make_quantized(changed_teacher, "heat", "minmax", path, {"source_hash": "first"},
                               self.config, self.data, "cpu", resume=True)
        with self.assertRaises(FileExistsError):
            net.make_quantized(*args, self.config, self.data, "cpu", resume=False)

    def _interrupt_after_second_step(self, value: dict, path: Path) -> None:
        self.original_save(value, path)
        if path.name == "last.pt" and value.get("step") == 2:
            raise InterruptedError("Simulated interruption after a durable checkpoint")

    def test_heat_checkpoint_resume_matches_uninterrupted_training(self) -> None:
        full, full_meta = net.train_heat(self.directory / "full", self.config, self.data, "cpu")
        self.original_save = net._atomic_torch_save
        with patch.object(net, "_atomic_torch_save", side_effect=self._interrupt_after_second_step):
            with self.assertRaises(InterruptedError):
                net.train_heat(self.directory / "resumed", self.config, self.data, "cpu")
        resumed, resumed_meta = net.train_heat(self.directory / "resumed", self.config, self.data, "cpu", resume=True)
        self.assert_states_equal(full.state_dict(), resumed.state_dict())
        self.assertEqual(full_meta["selected_step"], resumed_meta["selected_step"])
        self.assertEqual(resumed_meta["completed_steps"], 4)
        first = torch.load(self.directory / "full/last.pt", weights_only=True, map_location="cpu")
        second = torch.load(self.directory / "resumed/last.pt", weights_only=True, map_location="cpu")
        self.assert_states_equal(first["state_dict"], second["state_dict"])
        self.assertTrue(torch.equal(first["rng_state"]["sampling"], second["rng_state"]["sampling"]))
        for key, state in first["optimizer_state"]["state"].items():
            self.assert_states_equal(state, second["optimizer_state"]["state"][key])

    def test_output_ptq_checkpoint_resume_matches_uninterrupted_calibration(self) -> None:
        args = (self.teacher, "burgers", "output_ptq")
        full, full_meta = net.make_quantized(*args, self.directory / "full", {}, self.config, self.data, "cpu")
        self.original_save = net._atomic_torch_save
        with patch.object(net, "_atomic_torch_save", side_effect=self._interrupt_after_second_step):
            with self.assertRaises(InterruptedError):
                net.make_quantized(*args, self.directory / "resumed", {}, self.config, self.data, "cpu")
        resumed, resumed_meta = net.make_quantized(*args, self.directory / "resumed", {}, self.config, self.data, "cpu", resume=True)
        self.assert_states_equal(full.state_dict(), resumed.state_dict())
        self.assertEqual(full_meta["selected_step"], resumed_meta["selected_step"])
        first = torch.load(self.directory / "full/last.pt", weights_only=True, map_location="cpu")
        second = torch.load(self.directory / "resumed/last.pt", weights_only=True, map_location="cpu")
        self.assert_states_equal(first["state_dict"], second["state_dict"])
        for key, state in first["optimizer_state"]["state"].items():
            self.assert_states_equal(state, second["optimizer_state"]["state"][key])

    def test_burgers_loader_validates_hash_shape_and_dtype(self) -> None:
        path = self.directory / "teacher.pt"
        net._atomic_torch_save(dict(self.teacher.state_dict()), path)
        with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
            net.load_burgers(path, "0"*64, "cpu")
        with self.assertRaisesRegex(ValueError, "96x5|tensor mismatch"):
            net.load_burgers(path, net._file_hash(path), "cpu")
        model = net.make_teacher().double()
        net._atomic_torch_save(dict(model.state_dict()), path)
        with self.assertRaisesRegex(ValueError, "tensor mismatch"):
            net.load_burgers(path, net._file_hash(path), "cpu")
        model = model.float()
        net._atomic_torch_save(dict(model.state_dict()), path)
        loaded, metadata = net.load_burgers(path, net._file_hash(path), "cpu")
        self.assert_states_equal(model.state_dict(), loaded.state_dict())
        self.assertIsNone(metadata["seed"])

    def test_completed_resume_reuses_serialized_model_and_detects_state_corruption(self) -> None:
        run = self.directory / "heat"
        net.train_heat(run, self.config, self.data, "cpu")
        model_path = run / "teacher_fp32.pt"
        original = (net._file_hash(model_path), model_path.stat().st_mtime_ns)
        net.train_heat(run, self.config, self.data, "cpu", resume=True)
        self.assertEqual(original, (net._file_hash(model_path), model_path.stat().st_mtime_ns))
        checkpoint = torch.load(run / "last.pt", map_location="cpu", weights_only=True)
        checkpoint["state_dict"]["net.0.weight"][0, 0] += 1
        net._atomic_torch_save(checkpoint, run / "last.pt")
        with self.assertRaisesRegex(ValueError, "state checksum mismatch"):
            net.train_heat(run, self.config, self.data, "cpu", resume=True)


if __name__ == "__main__":
    unittest.main()
