"""Identity, data separation and persistence tests for the Results pilot."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from results_pilot.io import (atomic_npz, hash_json, load_npz, read_json,
                              require_identity, sha256_file, write_json)
from results_pilot.runner import ROOT, build_data, replay_error, recover_uncommitted


class PilotManagementTests(unittest.TestCase):
    def test_identity_requires_all_fields_and_refuses_mismatch(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "identity.json"
            identity = {"pde": "heat", "teacher_sha256": "frozen", "bits": 4, "seed": 7}
            require_identity(path, identity)
            require_identity(path, dict(reversed(list(identity.items()))))
            for key, value in (("pde", "burgers"), ("teacher_sha256", "other"), ("bits", 8), ("seed", 17)):
                with self.assertRaises(ValueError):
                    require_identity(path, {**identity, key: value})

    def test_saved_data_and_batch_order_resume_exactly(self):
        config = read_json(ROOT / "configs/results_pilot.json")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            first = build_data(path, "heat", config)
            second = build_data(path, "heat", config)
            for key in first:
                np.testing.assert_array_equal(first[key], second[key])
            self.assertEqual(first["calibration_interior"].shape, (4096, 2))
            self.assertEqual(first["validation"].shape, (8192, 2))
            self.assertEqual(first["calibration_batches"].shape, (500, 1024))
            calibration = {tuple(x) for x in first["calibration_interior"]}
            self.assertFalse(any(tuple(x) in calibration for x in first["validation"]))
            corrupted = {**first, "initial_x": first["initial_x"] + 1}
            atomic_npz(path / "heat/data.npz", **corrupted)
            with self.assertRaises(ValueError):
                build_data(path, "heat", config)

    def test_interrupted_payload_is_preserved_then_rebuilt(self):
        config = read_json(ROOT / "configs/results_pilot.json")
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            first = build_data(run, "heat", config)
            (run / "heat/data_sha256.json").unlink()
            second = build_data(run, "heat", config)
            self.assertEqual(len(list((run / "heat").glob("data.npz.uncommitted.*"))), 1)
            for key in first:
                np.testing.assert_array_equal(first[key], second[key])
            self.assertTrue((run / "logs/events.jsonl").exists())

    def test_json_null_and_npz_preserve_failed_raw_values(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            write_json(path / "failure.json", {"value": float("nan"), "status": "failed"})
            self.assertIsNone(read_json(path / "failure.json")["value"])
            original = np.array([1., np.nan, np.inf])
            atomic_npz(path / "field.npz", u=original)
            np.testing.assert_array_equal(load_npz(path / "field.npz")["u"], original)

    def test_failed_replay_not_scored_as_zero_or_partial_success(self):
        times = np.linspace(.4, 1, 121)
        target = {"t": times, "u": np.zeros((121, 8))}
        replayed = np.zeros((121, 8))
        replayed[-1] = np.nan
        metrics = replay_error({"t": times, "u": replayed}, target, 1e-6, {"status": "failed"})
        self.assertIsNone(metrics["test_mse"])
        self.assertEqual(metrics["validation_mse"], 0)
        self.assertFalse(metrics["all_times_finite"])


if __name__ == "__main__":
    unittest.main()
