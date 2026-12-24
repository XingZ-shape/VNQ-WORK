"""Model-specific defaults layered over the shared strict-PTQ v2 core."""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Dict

from pcjc_exp.mlp_pcjc.config import MLPPCJCV2Config, resolve_mlp_pcjc_config
from pcjc_exp.models import normalize_model_arch

ADAPTIVE_PCJC_VARIANTS = ("mlp_v2", "fourier_v2", "pirate_v2", "siren_v2")
_VARIANT_BY_ARCH = {
    "mlp": "mlp_v2",
    "fourier_mlp": "fourier_v2",
    "piratenet": "pirate_v2",
    "siren": "siren_v2",
}
_ARCH_BY_VARIANT = {variant: arch for arch, variant in _VARIANT_BY_ARCH.items()}


def resolve_adaptive_pcjc_variant(requested: str, backend: str, arch: str) -> str:
    key = str(requested).strip().lower()
    backend_key = str(backend).strip().lower().replace("-", "_")
    if backend_key != "mlp":
        if key in {"auto", "legacy"}:
            return "legacy"
        raise ValueError(f"--pcjc_variant {key} is valid only for coordinate-model backend=mlp")
    normalized_arch = normalize_model_arch(arch)
    if key == "auto":
        return _VARIANT_BY_ARCH[normalized_arch]
    if key == "legacy":
        return "legacy"
    if key not in ADAPTIVE_PCJC_VARIANTS:
        raise ValueError(f"Unsupported PCJC variant: {requested}")
    expected_arch = _ARCH_BY_VARIANT[key]
    if normalized_arch != expected_arch:
        raise ValueError(
            f"--pcjc_variant {key} requires model_arch={expected_arch}, got {normalized_arch}"
        )
    return key


def _base_defaults(variant: str) -> MLPPCJCV2Config:
    common = dict(
        sensitivity_batches=4,
        sensitivity_floor_ratio=1e-3,
        sens_output_weight=1.0,
        sens_pcjc_weight=1.0,
        snapshot_output_slack=0.05,
        reconstruction_weight=1.0,
        direction_weight=1.0,
        hidden_min_bits=3,
        first_layer_min_bits=8,
        last_layer_min_bits=8,
        allow_two_bit=False,
        validation_batches=2,
        calibration_lr=3e-3,
    )
    if variant == "mlp_v2":
        return MLPPCJCV2Config(
            **common, sens_derivative_weight=0.5,
            calib_output_weight=1.5, calib_pde_weight=0.5,
            calib_derivative_weight=0.75, calib_boundary_weight=0.5,
            calib_pcjc_weight=1.0, reconstruction_steps=250, structure_steps=500,
        )
    if variant == "fourier_v2":
        specific = {**common, "sensitivity_batches": 6, "validation_batches": 3,
                    "calibration_lr": 1e-3}
        return MLPPCJCV2Config(
            **specific, sens_derivative_weight=1.0,
            calib_output_weight=1.5, calib_pde_weight=1.0,
            calib_derivative_weight=1.0, calib_boundary_weight=0.5,
            calib_pcjc_weight=1.0, reconstruction_steps=300, structure_steps=700,
        )
    if variant == "pirate_v2":
        specific = {**common, "calibration_lr": 2e-3}
        return MLPPCJCV2Config(
            **specific, sens_derivative_weight=0.75,
            calib_output_weight=1.5, calib_pde_weight=0.75,
            calib_derivative_weight=0.75, calib_boundary_weight=0.5,
            calib_pcjc_weight=1.0, reconstruction_steps=250, structure_steps=500,
        )
    if variant == "siren_v2":
        specific = {**common, "sensitivity_batches": 6, "validation_batches": 3,
                    "calibration_lr": 1e-3}
        return MLPPCJCV2Config(
            **specific, sens_derivative_weight=1.0,
            calib_output_weight=1.5, calib_pde_weight=0.5,
            calib_derivative_weight=1.0, calib_boundary_weight=0.5,
            calib_pcjc_weight=1.0, reconstruction_steps=250, structure_steps=500,
        )
    raise ValueError(f"Not an adaptive PCJC variant: {variant}")


def resolve_adaptive_pcjc_config(args: Any, variant: str) -> MLPPCJCV2Config:
    if variant == "mlp_v2":
        return resolve_mlp_pcjc_config(args)
    config = _base_defaults(variant)
    overrides: Dict[str, object] = {}
    for field_name in config.__dataclass_fields__:
        value = getattr(args, f"adaptive_pcjc_{field_name}", None)
        if value is not None:
            overrides[field_name] = value
    return replace(config, **overrides)
