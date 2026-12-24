"""Configuration and architecture guard for the plain-MLP PCJC v2 path."""

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class MLPPCJCV2Config:
    sensitivity_batches: int = 4
    sensitivity_floor_ratio: float = 1e-3
    sens_output_weight: float = 1.0
    sens_derivative_weight: float = 0.5
    sens_pcjc_weight: float = 1.0
    calib_output_weight: float = 1.5
    calib_pde_weight: float = 0.5
    calib_derivative_weight: float = 0.75
    calib_boundary_weight: float = 0.5
    calib_pcjc_weight: float = 1.0
    snapshot_output_slack: float = 0.05
    reconstruction_weight: float = 1.0
    direction_weight: float = 1.0
    hidden_min_bits: int = 3
    first_layer_min_bits: int = 8
    last_layer_min_bits: int = 8
    allow_two_bit: bool = False
    reconstruction_steps: int = 250
    structure_steps: int = 500
    validation_batches: int = 2
    calibration_lr: float = 3e-3


def resolve_mlp_pcjc_config(args: Any) -> MLPPCJCV2Config:
    """Resolve plain-MLP settings without consulting any non-MLP route."""
    legacy_output = float(getattr(args, "mlp_pcjc_output_w", 1.0))
    legacy_derivative = float(getattr(args, "mlp_pcjc_derivative_w", 0.5))
    legacy_pcjc = float(getattr(args, "mlp_pcjc_pcjc_w", 1.0))

    def sensitivity_value(name: str, legacy: float) -> float:
        explicit = getattr(args, name, None)
        return legacy if explicit is None else float(explicit)

    return MLPPCJCV2Config(
        sensitivity_batches=int(getattr(args, "mlp_pcjc_sensitivity_batches", 4)),
        sensitivity_floor_ratio=float(getattr(args, "mlp_pcjc_sensitivity_floor_ratio", 1e-3)),
        sens_output_weight=sensitivity_value("mlp_pcjc_sens_output_w", legacy_output),
        sens_derivative_weight=sensitivity_value("mlp_pcjc_sens_derivative_w", legacy_derivative),
        sens_pcjc_weight=sensitivity_value("mlp_pcjc_sens_pcjc_w", legacy_pcjc),
        calib_output_weight=float(getattr(args, "mlp_pcjc_calib_output_w", 1.5)),
        calib_pde_weight=float(getattr(args, "mlp_pcjc_calib_pde_w", 0.5)),
        calib_derivative_weight=float(getattr(args, "mlp_pcjc_calib_derivative_w", 0.75)),
        calib_boundary_weight=float(getattr(args, "mlp_pcjc_calib_boundary_w", 0.5)),
        calib_pcjc_weight=float(getattr(args, "mlp_pcjc_calib_pcjc_w", 1.0)),
        snapshot_output_slack=float(getattr(args, "mlp_pcjc_snapshot_output_slack", 0.05)),
        reconstruction_weight=float(getattr(args, "mlp_pcjc_reconstruction_w", 1.0)),
        direction_weight=float(getattr(args, "mlp_pcjc_direction_w", 1.0)),
        hidden_min_bits=int(getattr(args, "mlp_pcjc_hidden_min_bits", 3)),
        first_layer_min_bits=int(getattr(args, "mlp_pcjc_first_layer_min_bits", 8)),
        last_layer_min_bits=int(getattr(args, "mlp_pcjc_last_layer_min_bits", 8)),
        allow_two_bit=bool(getattr(args, "mlp_pcjc_allow_two_bit", False)),
        reconstruction_steps=int(getattr(args, "mlp_pcjc_reconstruction_steps", 250)),
        structure_steps=int(getattr(args, "mlp_pcjc_structure_steps", 500)),
        validation_batches=int(getattr(args, "mlp_pcjc_validation_batches", 2)),
        calibration_lr=float(getattr(args, "calib_lr", 3e-3)),
    )


def resolve_mlp_pcjc_variant(requested: str, backend: str, arch: str) -> str:
    """Backward-compatible import point for the adaptive route resolver."""
    from pcjc_exp.adaptive_pcjc.config import resolve_adaptive_pcjc_variant
    return resolve_adaptive_pcjc_variant(requested, backend, arch)
