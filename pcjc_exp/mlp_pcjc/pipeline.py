"""End-to-end strictly-PTQ pipeline used only by plain MLP experiments."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from typing import Dict, Sequence, Set

import torch
import torch.nn as nn

from .allocation import MLPPCJCAllocationResult, allocate_mlp_pcjc_bits
from .calibration import calibrate_mlp_pcjc_ptq
from pcjc_exp.adaptive_pcjc.config import resolve_adaptive_pcjc_config
from .quantization import MLPPCJCV2QuantModel, teacher_fingerprint
from .sensitivity import MLPPCJCSensitivityResult, estimate_mlp_pcjc_sensitivity
from pcjc_exp.runtime.timings import StageTimings


@dataclass
class MLPPCJCV2PipelineResult:
    models: Dict[str, nn.Module]
    labels: Dict[str, str]
    preparation_time_sec: Dict[str, float]
    diagnostics: Dict[str, object]


def _balanced_component(component: torch.Tensor) -> torch.Tensor:
    flat = component.reshape(-1)
    return flat / flat.detach().square().mean().sqrt().clamp_min(1e-8)


def _signal_callbacks(
    teacher: nn.Module,
    physics: object,
    generator: object,
    weights: object,
    device: torch.device,
    count: int,
    points: int,
    output_weight: float,
    derivative_weight: float,
    pcjc_weight: float,
):
    fixed_points = [
        physics.pcjc_sample_interior(max(8, int(points)), device).detach()
        for _ in range(max(1, int(count)))
    ]
    boundary_sampler = getattr(physics, "pcjc_sample_boundary", None)
    if boundary_sampler is None:
        boundary_sampler = getattr(physics, "sample_boundary_times", physics.pcjc_sample_interior)
    fixed_boundaries = [
        boundary_sampler(max(4, int(points) // 2), device).detach()
        for _ in range(max(1, int(count)))
    ]
    callbacks = []
    for interior, boundary in zip(fixed_points, fixed_boundaries):
        def signal(interior=interior, boundary=boundary):
            components = []
            if output_weight > 0:
                components.append(float(output_weight) * _balanced_component(teacher(interior)))
            if derivative_weight > 0:
                derivatives = physics.derivative_components_for_structure(teacher, interior)
                components.extend(
                    float(derivative_weight) * _balanced_component(value)
                    for value in derivatives
                )
            if pcjc_weight > 0:
                signature = generator.signature_vector(
                    teacher, device, weights, xt=interior, boundary=boundary
                )
                components.append(float(pcjc_weight) * _balanced_component(signature))
            if not components:
                raise ValueError("MLP-PCJC v2 composite sensitivity has no enabled component")
            return torch.cat(components)
        callbacks.append(signal)
    return callbacks


def _sensitivity_json(result: MLPPCJCSensitivityResult) -> dict:
    return {
        "layer_names": result.layer_names,
        "raw_sensitivity": [value.tolist() for value in result.raw_sensitivity],
        "global_sensitivity": [value.tolist() for value in result.channel_sensitivity],
        "variability": [value.tolist() for value in result.variability],
        "direction_info": [
            {
                "directions_shape": list(info.directions.shape),
                "singular_values": info.singular_values.tolist(),
            }
            for info in result.direction_infos
        ],
    }


def _allocation_json(result: MLPPCJCAllocationResult) -> dict:
    return {
        "bits_by_layer": result.bits_by_layer,
        "alpha_by_layer": [value.tolist() for value in result.alpha_by_layer],
        "average_bits": result.average_bits,
        "target_average_bits": result.target_average_bits,
        "minimum_feasible_bits": result.minimum_feasible_bits,
        "weighted_distortion": result.weighted_distortion,
    }


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def build_mlp_pcjc_v2(
    *,
    teacher: nn.Module,
    physics: object,
    device: torch.device,
    requested_methods: Set[str],
    generator: object,
    pcjc_weights: object,
    pcjc_boundary_weights: object,
    bit_choices: Sequence[int],
    alpha_grid: Sequence[float],
    target_avg_bits: float,
    args: object,
    resolved_variant: str = "mlp_v2",
) -> MLPPCJCV2PipelineResult:
    """Build an architecture-adaptive PCJC-v2 model without changing its teacher."""
    expected_fingerprint = teacher_fingerprint(teacher)
    mlp_config = resolve_adaptive_pcjc_config(args, resolved_variant)
    label_prefix = {
        "mlp_v2": "MLP",
        "fourier_v2": "Fourier",
        "pirate_v2": "Pirate",
        "siren_v2": "SIREN",
    }[resolved_variant]
    models: Dict[str, nn.Module] = {}
    labels: Dict[str, str] = {}
    preparation: Dict[str, float] = {}
    diagnostics: Dict[str, object] = {
        "teacher_fingerprint": expected_fingerprint,
        "ptq_only": True,
        "profiles": {},
        "resolved_config": asdict(mlp_config),
        "resolved_variant": resolved_variant,
    }

    profiles = []
    if requested_methods.intersection({"pcjc", "pcjc_output"}):
        profiles.append(("pcjc", pcjc_weights, ("pcjc", "pcjc_output")))
    if requested_methods.intersection({"pcjc_boundary", "pcjc_boundary_output"}):
        profiles.append(
            ("pcjc_boundary", pcjc_boundary_weights, ("pcjc_boundary", "pcjc_boundary_output"))
        )

    for profile_name, profile_weights, method_keys in profiles:
        stage_timings = StageTimings()
        _sync(device)
        profile_start = time.perf_counter()
        callbacks = _signal_callbacks(
            teacher,
            physics,
            generator,
            profile_weights,
            device,
            mlp_config.sensitivity_batches,
            getattr(args, "pcjc_n_points", 192),
            mlp_config.sens_output_weight,
            mlp_config.sens_derivative_weight,
            mlp_config.sens_pcjc_weight,
        )
        with stage_timings.measure("sensitivity", device):
            sensitivity = estimate_mlp_pcjc_sensitivity(
                teacher,
                callbacks,
                hutchinson_samples=getattr(args, "pcjc_hutchinson_samples", 8),
                lowrank_rank=getattr(args, "pcjc_lowrank_rank", 4),
                floor_ratio=mlp_config.sensitivity_floor_ratio,
                reuse_signal_graph=(
                    getattr(physics, "pcjc_sampling_profile", "random") == "deterministic"
                ),
            )
        with stage_timings.measure("allocation", device):
            allocation = allocate_mlp_pcjc_bits(
                teacher,
                sensitivity.channel_sensitivity,
                sensitivity.direction_infos,
                bit_choices,
                target_avg_bits,
                first_min_bits=mlp_config.first_layer_min_bits,
                last_min_bits=mlp_config.last_layer_min_bits,
                hidden_min_bits=mlp_config.hidden_min_bits,
                allow_two_bit=mlp_config.allow_two_bit,
                alpha_grid=alpha_grid,
                reconstruction_weight=mlp_config.reconstruction_weight,
                direction_weight=mlp_config.direction_weight,
                runtime_mode=getattr(args, "pcjc_runtime_mode", "accelerated"),
            )
        _sync(device)
        setup_time = time.perf_counter() - profile_start
        profile_diagnostics = {
            "sensitivity": _sensitivity_json(sensitivity),
            "allocation": _allocation_json(allocation),
            "calibration": {},
        }

        base_key, calibrated_key = method_keys
        if base_key in requested_methods:
            quantized = MLPPCJCV2QuantModel(
                teacher, allocation.bits_by_layer, allocation.alpha_by_layer
            ).to(device)
            with stage_timings.measure("hardening", device):
                quantized.harden()
            quantized.eval()
            models[base_key] = quantized
            boundary_suffix = "+Boundary" if profile_name == "pcjc_boundary" else ""
            labels[base_key] = (
                f"{label_prefix}-PCJC-v2-PTQ{boundary_suffix}-avg{quantized.avg_bits():.2f}bit"
            )
            preparation[base_key] = setup_time

        if calibrated_key in requested_methods:
            quantized = MLPPCJCV2QuantModel(
                teacher, allocation.bits_by_layer, allocation.alpha_by_layer
            ).to(device)
            _sync(device)
            calibration_start = time.perf_counter()
            with stage_timings.measure("calibration", device):
                calibration = calibrate_mlp_pcjc_ptq(
                    teacher,
                    quantized,
                    physics,
                    device,
                    reconstruction_steps=mlp_config.reconstruction_steps,
                    structure_steps=mlp_config.structure_steps,
                    batch=getattr(args, "batch", 256),
                    lr=mlp_config.calibration_lr,
                    calibration_batches=mlp_config.sensitivity_batches,
                    validation_batches=mlp_config.validation_batches,
                    output_weight=mlp_config.calib_output_weight,
                    derivative_weight=mlp_config.calib_derivative_weight,
                    pde_weight=mlp_config.calib_pde_weight,
                    boundary_weight=mlp_config.calib_boundary_weight,
                    pcjc_weight=mlp_config.calib_pcjc_weight,
                    snapshot_output_slack=mlp_config.snapshot_output_slack,
                    generator=generator,
                    pcjc_weights=profile_weights,
                )
            _sync(device)
            calibration_time = time.perf_counter() - calibration_start
            models[calibrated_key] = quantized
            boundary_suffix = "+Boundary" if profile_name == "pcjc_boundary" else ""
            labels[calibrated_key] = (
                f"{label_prefix}-PCJC-v2-PTQ+StructCalib{boundary_suffix}-avg{quantized.avg_bits():.2f}bit"
            )
            preparation[calibrated_key] = setup_time + calibration_time
            profile_diagnostics["calibration"][calibrated_key] = asdict(calibration)

        profile_diagnostics["stage_timings_sec"] = stage_timings.as_dict()
        diagnostics["profiles"][profile_name] = profile_diagnostics

    actual_fingerprint = teacher_fingerprint(teacher)
    diagnostics["teacher_fingerprint_after"] = actual_fingerprint
    diagnostics["teacher_unchanged"] = actual_fingerprint == expected_fingerprint
    diagnostics["ptq_parameter_boundary_ok"] = all(
        all(
            "log_alpha" in name or "rounding_logits" in name
            for name, parameter in model.named_parameters()
            if parameter.requires_grad
        )
        for model in models.values()
    )
    if actual_fingerprint != expected_fingerprint:
        raise RuntimeError("Adaptive PCJC-v2 modified the FP32 teacher")
    return MLPPCJCV2PipelineResult(models, labels, preparation, diagnostics)
