"""Teacher-anchored, quantizer-only calibration for MLP-PCJC v2."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .quantization import MLPPCJCV2QuantModel, teacher_fingerprint
from pcjc_exp.runtime.frozen_teacher_cache import (
    FrozenTeacherBatch,
    build_frozen_teacher_batch,
)


@dataclass
class MLPPCJCCalibrationDiagnostics:
    teacher_fingerprint: str
    reconstruction_losses: List[float] = field(default_factory=list)
    structure_losses: List[float] = field(default_factory=list)
    best_validation_loss: float = float("inf")
    validation_records: List[Dict[str, object]] = field(default_factory=list)
    selected_step: int = -1
    selected_output_loss: float = float("inf")
    selected_boundary_value_loss: float = float("inf")
    selected_boundary_derivative_loss: float = float("inf")
    selected_boundary_loss: float = float("inf")
    snapshot_output_slack: float = 0.05
    ptq_parameter_boundary_ok: bool = False
    hardened: bool = False


@dataclass
class HardValidationRecord:
    step: int
    state: Dict[str, torch.Tensor]
    output_loss: float
    boundary_value_loss: float
    boundary_derivative_loss: float
    pde_loss: float = 0.0
    derivative_loss: float = 0.0
    pcjc_loss: float = 0.0

    @property
    def boundary_loss(self) -> float:
        return float(self.boundary_value_loss + self.boundary_derivative_loss)


def select_pareto_hard_state(
    records: List[HardValidationRecord],
    output_slack: float,
) -> HardValidationRecord:
    if not records:
        raise ValueError("At least one hard-validation record is required")
    if float(output_slack) < 0.0:
        raise ValueError("output_slack must be non-negative")
    best_output = min(record.output_loss for record in records)
    output_limit = best_output * (1.0 + float(output_slack))
    eligible = [record for record in records if record.output_loss <= output_limit]
    component_names = ("boundary_loss", "pde_loss", "derivative_loss", "pcjc_loss")
    scales = {}
    for name in component_names:
        values = torch.tensor([max(float(getattr(record, name)), 0.0) for record in eligible])
        positive = values[values > 0]
        scales[name] = float(positive.median().item()) if positive.numel() else 1.0

    def physics_score(record: HardValidationRecord) -> float:
        return sum(float(getattr(record, name)) / max(scales[name], 1e-12) for name in component_names)

    return min(eligible, key=lambda record: (physics_score(record), record.step))


def _rounding_regularizer(model: MLPPCJCV2QuantModel) -> torch.Tensor:
    values = []
    for layer in model.quant_layers():
        probability = layer.rounding_logits.sigmoid()
        values.append((1.0 - (2.0 * probability - 1.0).abs()).mean())
    return torch.stack(values).mean()


def _fixed_batches(physics: object, count: int, batch: int, device: torch.device) -> list[dict]:
    batches = []
    for _ in range(max(1, int(count))):
        batches.append(
            {
                "interior": physics.sample_interior(int(batch), device).detach(),
                "boundary": physics.sample_boundary_times(max(4, int(batch) // 4), device).detach(),
            }
        )
    return batches


def _reconstruction_loss(
    teacher: nn.Module,
    quant_model: MLPPCJCV2QuantModel,
    interior: torch.Tensor,
    target: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if target is None:
        with torch.no_grad():
            target = teacher(interior)
    return F.mse_loss(quant_model(interior), target)


def evaluate_hard_validation_record(
    teacher: nn.Module,
    quant_model: MLPPCJCV2QuantModel,
    physics: object,
    validation: list[dict],
    step: int,
    generator: Optional[object] = None,
    pcjc_weights: Optional[object] = None,
) -> HardValidationRecord:
    with quant_model.temporary_hard_rounding():
        output_losses = []
        boundary_value_losses = []
        boundary_derivative_losses = []
        pde_losses = []
        derivative_losses = []
        pcjc_losses = []
        for fixed in validation:
            frozen = fixed.get("teacher")
            output_losses.append(
                float(
                    _reconstruction_loss(
                        teacher,
                        quant_model,
                        fixed["interior"],
                        frozen.output if frozen is not None else None,
                    ).detach().item()
                )
            )
            quant_boundary = physics.boundary_components(quant_model, fixed["boundary"])
            teacher_boundary = (
                physics.boundary_components(teacher, fixed["boundary"])
                if frozen is None
                else {
                    "value_gap": frozen.boundary_value,
                    "derivative_gap": frozen.boundary_derivative,
                }
            )
            boundary_value_losses.append(
                float(
                    F.mse_loss(
                        quant_boundary["value_gap"], teacher_boundary["value_gap"].detach()
                    ).detach().item()
                )
            )
            boundary_derivative_losses.append(
                float(
                    F.mse_loss(
                        quant_boundary["derivative_gap"],
                        teacher_boundary["derivative_gap"].detach(),
                    ).detach().item()
                )
            )
            terms = _structure_terms(
                teacher, quant_model, physics, fixed, fixed["interior"].device,
                generator, pcjc_weights, frozen,
            )
            pde_losses.append(float(terms["pde"].detach().item()))
            derivative_losses.append(float(terms["derivative"].detach().item()))
            pcjc_losses.append(float(terms["pcjc"].detach().item()))
    return HardValidationRecord(
        step=int(step),
        state=copy.deepcopy(quant_model.state_dict()),
        output_loss=sum(output_losses) / len(output_losses),
        boundary_value_loss=sum(boundary_value_losses) / len(boundary_value_losses),
        boundary_derivative_loss=sum(boundary_derivative_losses) / len(boundary_derivative_losses),
        pde_loss=sum(pde_losses) / len(pde_losses),
        derivative_loss=sum(derivative_losses) / len(derivative_losses),
        pcjc_loss=sum(pcjc_losses) / len(pcjc_losses),
    )


def _structure_terms(
    teacher: nn.Module,
    quant_model: MLPPCJCV2QuantModel,
    physics: object,
    batch: dict,
    device: torch.device,
    generator: Optional[object],
    pcjc_weights: Optional[object],
    frozen_teacher: Optional[FrozenTeacherBatch] = None,
) -> Dict[str, torch.Tensor]:
    interior = batch["interior"]
    boundary = batch["boundary"]
    output = _reconstruction_loss(
        teacher,
        quant_model,
        interior,
        None if frozen_teacher is None else frozen_teacher.output,
    )

    residual_quant = physics.pde_residual(quant_model, interior)
    residual_teacher = (
        physics.pde_residual(teacher, interior).detach()
        if frozen_teacher is None
        else frozen_teacher.residual
    )
    pde = F.mse_loss(residual_quant, residual_teacher)

    derivative_quant = physics.derivative_components_for_structure(quant_model, interior)
    derivative_teacher = (
        physics.derivative_components_for_structure(teacher, interior)
        if frozen_teacher is None
        else frozen_teacher.derivatives
    )
    if derivative_quant:
        derivative = torch.stack(
            [F.mse_loss(current, reference.detach()) for current, reference in zip(derivative_quant, derivative_teacher)]
        ).mean()
    else:
        derivative = torch.zeros((), device=device)

    boundary_quant = physics.boundary_components(quant_model, boundary)
    boundary_teacher = (
        physics.boundary_components(teacher, boundary)
        if frozen_teacher is None
        else {
            "value_gap": frozen_teacher.boundary_value,
            "derivative_gap": frozen_teacher.boundary_derivative,
        }
    )
    boundary_loss = F.mse_loss(
        boundary_quant["value_gap"], boundary_teacher["value_gap"].detach()
    )
    boundary_loss = boundary_loss + F.mse_loss(
        boundary_quant["derivative_gap"], boundary_teacher["derivative_gap"].detach()
    )

    pcjc = torch.zeros((), device=device)
    if generator is not None and pcjc_weights is not None:
        pcjc_interior = batch.get("pcjc_interior")
        pcjc_boundary = batch.get("pcjc_boundary")
        signature_quant = generator.signature_vector(
            quant_model, device, pcjc_weights, xt=pcjc_interior, boundary=pcjc_boundary
        )
        signature_teacher = generator.signature_vector(
            teacher, device, pcjc_weights, xt=pcjc_interior, boundary=pcjc_boundary
        ).detach()
        pcjc = F.mse_loss(signature_quant, signature_teacher)
    return {
        "output": output,
        "pde": pde,
        "derivative": derivative,
        "boundary": boundary_loss,
        "pcjc": pcjc,
    }


def _assert_teacher_unchanged(teacher: nn.Module, expected: str, stage: str) -> None:
    actual = teacher_fingerprint(teacher)
    if actual != expected:
        raise RuntimeError(f"FP32 teacher changed during {stage}: {expected} != {actual}")


def calibrate_mlp_pcjc_ptq(
    teacher: nn.Module,
    quant_model: MLPPCJCV2QuantModel,
    physics: object,
    device: torch.device,
    *,
    reconstruction_steps: int = 250,
    structure_steps: int = 250,
    batch: int = 256,
    lr: float = 5e-3,
    calibration_batches: int = 4,
    validation_batches: int = 2,
    output_weight: float = 1.0,
    derivative_weight: float = 0.25,
    pde_weight: float = 1.0,
    boundary_weight: float = 0.1,
    pcjc_weight: float = 1.0,
    snapshot_output_slack: float = 0.05,
    generator: Optional[object] = None,
    pcjc_weights: Optional[object] = None,
) -> MLPPCJCCalibrationDiagnostics:
    """Calibrate clipping/rounding only, then return an integer-hard model."""
    fingerprint = teacher_fingerprint(teacher)
    diagnostics = MLPPCJCCalibrationDiagnostics(
        teacher_fingerprint=fingerprint,
        snapshot_output_slack=float(snapshot_output_slack),
    )
    teacher.eval()
    quant_model.train()
    quant_model.assert_ptq_parameter_boundary()
    parameters = quant_model.ptq_calibration_parameters()
    if not parameters:
        raise RuntimeError("No PTQ calibration parameters are trainable")
    teacher_parameter_ids = {id(parameter) for parameter in teacher.parameters()}
    if any(id(parameter) in teacher_parameter_ids for parameter in parameters):
        raise RuntimeError("Teacher parameter leaked into the PTQ optimizer")
    diagnostics.ptq_parameter_boundary_ok = True

    train_batches = _fixed_batches(physics, calibration_batches, batch, device)
    validation = _fixed_batches(physics, validation_batches, batch, device)
    for fixed in train_batches + validation:
        if generator is not None:
            fixed["pcjc_interior"] = physics.pcjc_sample_interior(generator.cfg.n_points, device).detach()
            fixed["pcjc_boundary"] = physics.pcjc_sample_boundary(generator.cfg.n_boundary, device).detach()
        fixed["teacher"] = build_frozen_teacher_batch(
            teacher, physics, fixed["interior"], fixed["boundary"]
        )
    optimizer = torch.optim.Adam(parameters, lr=float(lr))
    validation_records: List[HardValidationRecord] = []

    _assert_teacher_unchanged(teacher, fingerprint, "reconstruction setup")
    for step in range(max(0, int(reconstruction_steps))):
        current = train_batches[step % len(train_batches)]
        reconstruction = _reconstruction_loss(
            teacher, quant_model, current["interior"], current["teacher"].output
        )
        progress = (step + 1) / max(1, int(reconstruction_steps))
        loss = reconstruction + (1e-3 * progress) * _rounding_regularizer(quant_model)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        diagnostics.reconstruction_losses.append(float(reconstruction.detach().item()))
    _assert_teacher_unchanged(teacher, fingerprint, "reconstruction calibration")

    validation_records.append(
        evaluate_hard_validation_record(
            teacher,
            quant_model,
            physics,
            validation,
            step=max(0, int(reconstruction_steps)),
            generator=generator,
            pcjc_weights=pcjc_weights,
        )
    )

    if int(structure_steps) > 0:
        initial_terms = _structure_terms(
            teacher, quant_model, physics, train_batches[0], device, generator, pcjc_weights,
            train_batches[0]["teacher"],
        )
        scales = {name: value.detach().abs().clamp_min(1e-8) for name, value in initial_terms.items()}
        for step in range(int(structure_steps)):
            current = train_batches[step % len(train_batches)]
            terms = _structure_terms(
                teacher, quant_model, physics, current, device, generator, pcjc_weights,
                current["teacher"],
            )
            loss = (
                float(output_weight) * terms["output"] / scales["output"]
                + float(pde_weight) * terms["pde"] / scales["pde"]
                + float(derivative_weight) * terms["derivative"] / scales["derivative"]
                + float(boundary_weight) * terms["boundary"] / scales["boundary"]
                + float(pcjc_weight) * terms["pcjc"] / scales["pcjc"]
            )
            progress = (step + 1) / max(1, int(structure_steps))
            loss = loss + (1e-2 * progress) * _rounding_regularizer(quant_model)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            diagnostics.structure_losses.append(float(loss.detach().item()))

            validation_records.append(
                evaluate_hard_validation_record(
                    teacher,
                    quant_model,
                    physics,
                    validation,
                    step=max(0, int(reconstruction_steps)) + step + 1,
                    generator=generator,
                    pcjc_weights=pcjc_weights,
                )
            )
    _assert_teacher_unchanged(teacher, fingerprint, "structure calibration")

    selected = select_pareto_hard_state(validation_records, float(snapshot_output_slack))
    best_output = min(record.output_loss for record in validation_records)
    output_limit = best_output * (1.0 + float(snapshot_output_slack))
    diagnostics.best_validation_loss = best_output
    diagnostics.validation_records = [
        {
            "step": record.step,
            "output_loss": record.output_loss,
            "boundary_value_loss": record.boundary_value_loss,
            "boundary_derivative_loss": record.boundary_derivative_loss,
            "boundary_loss": record.boundary_loss,
            "pde_loss": record.pde_loss,
            "derivative_loss": record.derivative_loss,
            "pcjc_loss": record.pcjc_loss,
            "output_eligible": record.output_loss <= output_limit,
        }
        for record in validation_records
    ]
    diagnostics.selected_step = selected.step
    diagnostics.selected_output_loss = selected.output_loss
    diagnostics.selected_boundary_value_loss = selected.boundary_value_loss
    diagnostics.selected_boundary_derivative_loss = selected.boundary_derivative_loss
    diagnostics.selected_boundary_loss = selected.boundary_loss
    quant_model.load_state_dict(selected.state)
    quant_model.harden()
    quant_model.eval()
    diagnostics.hardened = quant_model.is_hardened
    _assert_teacher_unchanged(teacher, fingerprint, "hardening")
    return diagnostics
