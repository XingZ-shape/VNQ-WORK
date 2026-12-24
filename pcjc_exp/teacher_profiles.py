"""Reproducible architecture/equation FP32 teacher presets and quality gates."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Mapping, Sequence, Tuple

from .models import normalize_model_arch

Stage = Tuple[int, float]


@dataclass(frozen=True)
class TeacherQualityGate:
    max_rel_l2: float
    max_pde_mse: float
    max_boundary: float


@dataclass(frozen=True)
class TeacherProfile:
    name: str
    stages: Tuple[Stage, ...]
    model_overrides: Mapping[str, object] = field(default_factory=dict)


QUALITY_GATES: Dict[str, TeacherQualityGate] = {
    "burgers": TeacherQualityGate(5e-3, 5e-3, 2e-4),
    "heat": TeacherQualityGate(5e-3, 1e-4, 1e-4),
    "hjb": TeacherQualityGate(5e-3, 1e-3, 1e-4),
    "poisson": TeacherQualityGate(5e-3, 1e-3, 1e-4),
    "darcy2d": TeacherQualityGate(5e-3, 1e-3, 1e-4),
    "navier_stokes2d": TeacherQualityGate(5e-3, 5e-4, 1e-4),
}


def parse_stage_schedule(value: str) -> list[Stage]:
    text = str(value or "").strip()
    if not text:
        return []
    stages: list[Stage] = []
    for item in text.split(","):
        parts = item.strip().split(":")
        if len(parts) != 2:
            raise ValueError("FP32 stage schedule must use steps:lr entries")
        try:
            steps, lr = int(parts[0]), float(parts[1])
        except ValueError as exc:
            raise ValueError("FP32 stage schedule must use steps:lr entries") from exc
        if steps <= 0 or lr <= 0.0:
            raise ValueError("FP32 stage steps and learning rate must be positive")
        stages.append((steps, lr))
    return stages


def _default_stages(eq: str) -> Tuple[Stage, ...]:
    if eq == "poisson":
        return ((20000, 1e-3), (10000, 3e-4), (10000, 1e-4), (10000, 1e-5))
    return ((15000, 1e-3), (7500, 3e-4), (7500, 1e-4), (5000, 3e-5))


def resolve_teacher_profile(eq: str, model_arch: str, requested: str = "auto") -> TeacherProfile:
    arch = normalize_model_arch(model_arch)
    key = str(requested or "auto").strip().lower()
    if key not in {"auto", "pcjc_v2", "fourier_v2", "siren_hjb_v2"}:
        raise ValueError(f"Unsupported teacher profile: {requested}")
    if key == "fourier_v2" and arch != "fourier_mlp":
        raise ValueError("teacher profile fourier_v2 requires model_arch=fourier_mlp")
    if key == "siren_hjb_v2" and not (arch == "siren" and eq == "hjb"):
        raise ValueError("teacher profile siren_hjb_v2 requires siren/hjb")
    use_v2 = key in {"pcjc_v2", "fourier_v2", "siren_hjb_v2"}
    if use_v2 and arch == "fourier_mlp":
        if eq in {"burgers", "hjb"}:
            stages = ((20000, 1e-3), (15000, 3e-4), (15000, 1e-4), (10000, 3e-5))
        elif eq == "heat":
            stages = ((25000, 1e-3), (20000, 3e-4), (20000, 1e-4), (15000, 3e-5))
        else:
            stages = ((30000, 5e-4), (25000, 2e-4), (25000, 1e-4), (20000, 3e-5))
        return TeacherProfile(
            "fourier_v2", stages,
            {"width": 192, "depth": 5, "fourier_features": 64, "fourier_sigma": 1.0},
        )
    if use_v2 and arch == "siren" and eq == "hjb":
        return TeacherProfile(
            "siren_hjb_v2",
            ((25000, 5e-4), (20000, 2e-4), (20000, 1e-4), (15000, 3e-5)),
            {"width": 512, "depth": 5, "siren_omega0": 10.0},
        )
    return TeacherProfile("default", _default_stages(eq), {})


def teacher_quality_failures(eq: str, metrics: Mapping[str, object]) -> Dict[str, str]:
    if eq not in QUALITY_GATES:
        raise ValueError(f"No FP32 teacher quality gate for equation={eq}")
    gate = QUALITY_GATES[eq]
    limits = {
        "val_rel_l2": gate.max_rel_l2,
        "val_pde_mse": gate.max_pde_mse,
        "val_bc": gate.max_boundary,
    }
    failures: Dict[str, str] = {}
    for name, limit in limits.items():
        try:
            value = float(metrics[name])
        except (KeyError, TypeError, ValueError):
            failures[name] = "missing or invalid"
            continue
        if not value <= limit:
            failures[name] = f"{value:.6g} > {limit:.6g}"
    return failures
