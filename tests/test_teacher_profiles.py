import argparse
import json
import tempfile
import unittest
from pathlib import Path

import scripts.new_paradigm_search as nps
from pcjc_exp.teacher_profiles import (
    parse_stage_schedule,
    resolve_teacher_profile,
    teacher_quality_failures,
)


class TeacherProfileTests(unittest.TestCase):
    def test_parse_stage_schedule(self):
        self.assertEqual(
            parse_stage_schedule("25000:5e-4,20000:2e-4"),
            [(25000, 5e-4), (20000, 2e-4)],
        )
        with self.assertRaisesRegex(ValueError, "steps:lr"):
            parse_stage_schedule("25000")

    def test_fourier_v2_profile_changes_model_and_schedule(self):
        profile = resolve_teacher_profile("poisson", "fourier_mlp", "pcjc_v2")
        self.assertEqual(profile.model_overrides["width"], 192)
        self.assertEqual(profile.model_overrides["fourier_sigma"], 1.0)
        self.assertEqual(sum(steps for steps, _ in profile.stages), 100000)

    def test_siren_hjb_profile_reduces_omega(self):
        profile = resolve_teacher_profile("hjb", "siren", "pcjc_v2")
        self.assertEqual(profile.model_overrides["siren_omega0"], 10.0)
        self.assertEqual(sum(steps for steps, _ in profile.stages), 80000)

    def test_explicit_teacher_profile_rejects_wrong_architecture(self):
        with self.assertRaisesRegex(ValueError, "fourier_mlp"):
            resolve_teacher_profile("heat", "siren", "fourier_v2")
        with self.assertRaisesRegex(ValueError, "siren/hjb"):
            resolve_teacher_profile("heat", "siren", "siren_hjb_v2")

    def test_quality_gate_rejects_weak_fourier_teacher(self):
        failures = teacher_quality_failures(
            "heat",
            {"val_rel_l2": 0.29, "val_pde_mse": 0.12, "val_bc": 0.028},
        )
        self.assertIn("val_rel_l2", failures)
        self.assertIn("val_pde_mse", failures)
        self.assertIn("val_bc", failures)


class SearchTeacherGateTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.saved = (nps.ROOT, nps.OUT_DIR, nps.CKPT_DIR, nps.LOG_DIR)
        nps.ROOT = self.root
        nps.OUT_DIR = self.root / "outputs"
        nps.CKPT_DIR = nps.OUT_DIR / "checkpoints"
        nps.LOG_DIR = nps.OUT_DIR / "logs"
        nps.CKPT_DIR.mkdir(parents=True)

    def tearDown(self):
        nps.ROOT, nps.OUT_DIR, nps.CKPT_DIR, nps.LOG_DIR = self.saved
        self.tmp.cleanup()

    def test_validate_teacher_checks_numerical_quality_when_required(self):
        args = argparse.Namespace(
            model_arch="fourier_mlp",
            width=192,
            depth=5,
            fourier_features=64,
            fourier_sigma=1.0,
            siren_omega0=30.0,
            pirate_alpha_init=-4.0,
            require_teacher_quality=True,
        )
        ckpt, metadata = nps.fp32_artifacts("heat", "fourier_mlp")
        ckpt.write_bytes(b"checkpoint")
        payload = {
            "equation": "heat",
            "model_arch": "fourier_mlp",
            "model_config": nps.resolved_model_config(args),
            "checkpoint": str(ckpt),
            "best_metrics": {
                "val_rel_l2": 0.29,
                "val_pde_mse": 0.12,
                "val_bc": 0.028,
            },
        }
        metadata.write_text(json.dumps(payload), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "quality gate"):
            nps.validate_fp32_teacher("heat", args)


if __name__ == "__main__":
    unittest.main()
