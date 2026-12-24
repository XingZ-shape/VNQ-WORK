"""Poseidon-L experiment orchestration.

This module mirrors the existing MLP experiment at the method level while
keeping all Poseidon-specific model, quantization, and training code isolated in
``pcjc_exp.poseidon_l``.
"""

from __future__ import annotations

import gc
import json
import math
import os
import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch import nn

from .._common import argparse
from ..evaluation import benchmark_forward_time, evaluate_model, print_metrics_table
from ..pcjc import JetCodebookConfig, PCJCWeights
from ..physics import ScalarPhysics, create_physics, normalize_equation_name
from ..utils import (
    add_timing,
    elapsed_since,
    freeze_module,
    parse_float_list,
    parse_int_list,
    safe_mkdir_for_file,
    set_seed,
    sync_time,
)
from .adapter import (
    load_poseidon_adapter,
    set_poseidon_trainable,
    trainable_parameter_count,
)
from .grid_physics import (
    PoseidonPDECodebookGenerator,
    create_poseidon_grid_physics,
)
from .pcjc_quant import (
    apply_bits_and_alphas,
    channel_noise_table,
    channelwise_physics_bit_allocation,
    estimate_channel_sensitivity_and_directions,
    print_channel_bit_summary,
    select_channel_alphas_by_grid,
)
from .parallel import maybe_data_parallel, unwrap_model
from .quantization import (
    alpha_regularization,
    effective_avg_bits,
    freeze_quant_params,
    install_switchable_quant_wrappers,
    layer_infos,
    quant_params,
    quant_wrappers,
    quantization_state,
    set_quant_enabled,
    set_uniform_bits,
    set_uniform_bits_for_scope,
)


_FLOAT32_DTYPE_NAMES = {"float32", "fp32", "32", "torch.float32"}


def _is_float32_dtype_name(name: str) -> bool:
    return str(name).lower() in _FLOAT32_DTYPE_NAMES


def resolve_layer_quant_policy(args: argparse.Namespace, prefix: str) -> Tuple[bool, bool]:
    first_override = getattr(args, f"{prefix}_quantize_first_layer", None)
    last_override = getattr(args, f"{prefix}_quantize_last_layer", None)
    q_first = bool(args.quantize_first_layer) if first_override is None else bool(first_override)
    q_last = bool(args.quantize_last_layer) if last_override is None else bool(last_override)
    return q_first, q_last


def resolve_pcjc_weight_profile(args: argparse.Namespace, physics: object) -> Tuple[str, PCJCWeights, PCJCWeights]:
    default_weights = (0.25, 1.0, 1.0, 0.1)
    requested_weights = (
        float(args.pcjc_allowed_w),
        float(args.pcjc_forbidden_w),
        float(args.pcjc_perp_w),
        float(args.pcjc_boundary_w),
    )
    profile = str(getattr(args, "pcjc_weight_profile", "auto"))
    if profile == "auto":
        if requested_weights != default_weights:
            profile = "manual"
        else:
            profile = str(getattr(physics, "default_pcjc_weight_profile", "fixed_coefficients"))

    if profile == "manual":
        allowed, forbidden, perp, boundary = requested_weights
    elif profile == "coefficient_drift":
        allowed, forbidden, perp, boundary = default_weights
    elif profile == "fixed_coefficients":
        allowed, forbidden, perp, boundary = (1.0, 2.0, 2.0, 1.0)
    else:
        raise ValueError(f"Unsupported pcjc_weight_profile={profile}")

    pcjc_weights = PCJCWeights(allowed=allowed, forbidden=forbidden, perp=perp, boundary=0.0)
    pcjc_boundary_weights = PCJCWeights(allowed=allowed, forbidden=forbidden, perp=perp, boundary=boundary)
    return profile, pcjc_weights, pcjc_boundary_weights


def _selected_trainable_state(model: nn.Module) -> Dict[str, torch.Tensor]:
    return {name: p.detach().cpu().clone() for name, p in model.named_parameters() if p.requires_grad}


def _checkpoint_name_alias(name: str) -> str:
    return name.replace(".module.", ".")


def _restore_selected_trainable_state(model: nn.Module, state: Dict[str, torch.Tensor]) -> None:
    params = dict(model.named_parameters())
    alias_params: Dict[str, Optional[Tuple[str, nn.Parameter]]] = {}
    for param_name, param in params.items():
        alias = _checkpoint_name_alias(param_name)
        if alias in alias_params:
            alias_params[alias] = None
        else:
            alias_params[alias] = (param_name, param)

    with torch.no_grad():
        for name, value in state.items():
            target = params.get(name)
            if target is None:
                alias_target = alias_params.get(_checkpoint_name_alias(name))
                if alias_target is None:
                    continue
                _, target = alias_target
            if target is not None:
                if tuple(target.shape) != tuple(value.shape):
                    print(
                        f"Skipping Poseidon checkpoint tensor with mismatched shape: "
                        f"{name} checkpoint={tuple(value.shape)} model={tuple(target.shape)}"
                    )
                    continue
                target.copy_(value.to(device=target.device, dtype=target.dtype))


def _load_trainable_checkpoint(model: nn.Module, path: str) -> bool:
    if not path or not os.path.exists(path):
        return False
    ckpt = torch.load(path, map_location="cpu")
    state = ckpt.get("trainable_state", ckpt)
    _restore_selected_trainable_state(model, state)
    print(f"Loaded Poseidon trainable checkpoint: {path}")
    return True


def _save_trainable_checkpoint(model: nn.Module, path: str, metadata: Dict[str, object]) -> None:
    _save_trainable_checkpoint_state(_selected_trainable_state(model), path, metadata)


def _save_trainable_checkpoint_state(state: Dict[str, torch.Tensor], path: str, metadata: Dict[str, object]) -> None:
    safe_mkdir_for_file(path)
    torch.save({"trainable_state": state, "metadata": metadata}, path)
    print(f"Saved Poseidon trainable checkpoint: {path}")


def _release_cuda_memory(model: Optional[nn.Module] = None) -> None:
    if model is not None:
        model.zero_grad(set_to_none=True)
    gc.collect()
    if not torch.cuda.is_available():
        return
    for idx in range(torch.cuda.device_count()):
        with torch.cuda.device(idx):
            torch.cuda.empty_cache()


def train_poseidon_fp32(
    model: nn.Module,
    physics: ScalarPhysics,
    device: torch.device,
    steps: int,
    batch: int,
    lr: float,
    pde_w: float,
    bc_w: float,
    track_best_state: bool = True,
) -> None:
    if int(steps) <= 0:
        return
    set_quant_enabled(model, False)
    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        print("[Poseidon FP32] no trainable parameters; skipping fine-tuning")
        return
    model.train()
    opt = torch.optim.AdamW(params, lr=float(lr))
    best_loss = float("inf")
    best_state = [p.detach().clone() for p in params] if bool(track_best_state) else []

    def restore_best(step: int, reason: str) -> None:
        if best_state:
            with torch.no_grad():
                for p, saved in zip(params, best_state):
                    p.copy_(saved)
            print(f"[Poseidon FP32] stopped at step {step:05d}: {reason}; restored best finite state")
        else:
            print(f"[Poseidon FP32] stopped at step {step:05d}: {reason}")

    for step in range(1, int(steps) + 1):
        opt.zero_grad(set_to_none=True)
        xt = physics.sample_interior(int(batch), device)
        target = physics.exact_solution(xt).to(dtype=next(model.parameters()).dtype)
        pred = model(xt)
        loss_data = F.mse_loss(pred.float(), target.float())
        if not bool(torch.isfinite(loss_data).item()):
            restore_best(step, "non-finite data loss")
            break
        loss_data.backward()

        loss_pde = physics.pde_residual(model, xt).float().pow(2).mean()
        if not bool(torch.isfinite(loss_pde).item()):
            restore_best(step, "non-finite PDE loss")
            break
        if float(pde_w) != 0.0:
            (float(pde_w) * loss_pde).backward()

        loss_bc = physics.periodic_boundary_error(model, physics.sample_boundary_times(int(max(8, batch // 4)), device)).float()
        if not bool(torch.isfinite(loss_bc).item()):
            restore_best(step, "non-finite boundary loss")
            break
        if float(bc_w) != 0.0:
            (float(bc_w) * loss_bc).backward()

        loss_value = float(loss_data.detach().item()) + float(pde_w) * float(loss_pde.detach().item()) + float(bc_w) * float(loss_bc.detach().item())
        if best_state and loss_value < best_loss:
            best_loss = loss_value
            best_state = [p.detach().clone() for p in params]
        opt.step()
        if step % max(1, int(steps) // 5) == 0 or step == 1:
            print(
                f"[Poseidon FP32] {step:05d} loss={loss_value:.3e} "
                f"data={loss_data.item():.3e} pde={loss_pde.item():.3e} bc={loss_bc.item():.3e}"
            )
    if best_state:
        with torch.no_grad():
            for p, saved in zip(params, best_state):
                p.copy_(saved)
    if best_state and best_loss < float("inf"):
        print(f"[Poseidon FP32] restored best finite state with loss={best_loss:.3e}")
    model.eval()


def calibrate_output_ranges(
    model: nn.Module,
    physics: ScalarPhysics,
    device: torch.device,
    steps: int,
    batch: int,
    lr: float,
) -> None:
    freeze_module(model)
    qparams = quant_params(model, include_activation=False)
    if not qparams or int(steps) <= 0:
        return
    model.train()
    opt = torch.optim.Adam(qparams, lr=float(lr))
    best_loss = float("inf")
    best_state = [p.detach().clone() for p in qparams]
    for step in range(1, int(steps) + 1):
        xt = physics.sample_interior(int(batch), device)
        with quantization_state(model, enabled=False):
            with torch.no_grad():
                teacher = model(xt).detach()
        with quantization_state(model, enabled=True, activation_enabled=False):
            pred = model(xt)
            loss_distill = F.mse_loss(pred.float(), teacher.float())
            loss_clip = alpha_regularization(model)
            loss = loss_distill + 1e-5 * loss_clip
        if not bool(torch.isfinite(loss).item()):
            with torch.no_grad():
                for p, saved in zip(qparams, best_state):
                    p.copy_(saved)
            print(f"[Poseidon OutputCalib] stopped at step {step:05d}: non-finite loss; restored best finite alpha state")
            break
        loss_value = float(loss.detach().item())
        if loss_value < best_loss:
            best_loss = loss_value
            best_state = [p.detach().clone() for p in qparams]
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        with torch.no_grad():
            for p in qparams:
                p.clamp_(math.log(1e-8), math.log(1e3))
        if step % max(1, int(steps) // 5) == 0 or step == 1:
            print(f"[Poseidon OutputCalib] {step:05d} loss={loss.item():.3e} distill={loss_distill.item():.3e}")
    with torch.no_grad():
        for p, saved in zip(qparams, best_state):
            p.copy_(saved)
    freeze_quant_params(model)
    model.eval()


def train_uniform_qat_baseline(
    model: nn.Module,
    physics: ScalarPhysics,
    device: torch.device,
    steps: int,
    batch: int,
    lr: float,
    pde_w: float,
    bc_w: float,
    gradient_bits: Optional[int] = None,
) -> None:
    params = [p for p in model.parameters() if p.requires_grad]
    params += quant_params(model, include_activation=True)
    params = list(dict.fromkeys(params))
    if not params or int(steps) <= 0:
        return
    model.train()
    opt = torch.optim.AdamW(params, lr=float(lr))
    best_loss = float("inf")
    best_state = [p.detach().clone() for p in params]
    for step in range(1, int(steps) + 1):
        xt = physics.sample_interior(int(batch), device)
        target = physics.exact_solution(xt).to(dtype=next(model.parameters()).dtype)
        with quantization_state(model, enabled=True, activation_enabled=True):
            pred = model(xt)
            loss_data = F.mse_loss(pred.float(), target.float())
            loss_pde = physics.pde_residual(model, xt).float().pow(2).mean()
            loss_bc = physics.periodic_boundary_error(model, physics.sample_boundary_times(int(max(8, batch // 4)), device)).float()
            loss = loss_data + float(pde_w) * loss_pde + float(bc_w) * loss_bc + 1e-6 * alpha_regularization(model)
        if not bool(torch.isfinite(loss).item()):
            with torch.no_grad():
                for p, saved in zip(params, best_state):
                    p.copy_(saved)
            print(f"[Poseidon QAT] stopped at step {step:05d}: non-finite loss; restored best finite state")
            break
        loss_value = float(loss.detach().item())
        if loss_value < best_loss:
            best_loss = loss_value
            best_state = [p.detach().clone() for p in params]
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if gradient_bits is not None and int(gradient_bits) < 32:
            _quantize_gradients_(model, int(gradient_bits))
        opt.step()
        with torch.no_grad():
            for wrapper in quant_wrappers(model):
                wrapper.log_alpha.clamp_(math.log(1e-8), math.log(1e3))
                wrapper.act_log_alpha.clamp_(math.log(1e-8), math.log(1e3))
        if step % max(1, int(steps) // 5) == 0 or step == 1:
            print(f"[Poseidon QAT] {step:05d} loss={loss.item():.3e} data={loss_data.item():.3e} pde={loss_pde.item():.3e}")
    with torch.no_grad():
        for p, saved in zip(params, best_state):
            p.copy_(saved)
    freeze_quant_params(model)
    model.eval()


def _quantize_gradients_(model: nn.Module, bits: int) -> None:
    from .quantization import fake_quant_symmetric_tensor

    for p in model.parameters():
        if p.grad is None:
            continue
        alpha = p.grad.detach().abs().amax().clamp_min(1e-8)
        p.grad.copy_(fake_quant_symmetric_tensor(p.grad, alpha, int(bits)))


def _method_aliases(methods: str) -> set:
    aliases = {
        "pde-qat": "pde_qat",
        "pdeqat": "pde_qat",
        "tc": "tc_qat",
        "tensorcompress": "tc_qat",
        "tensor-compress": "tc_qat",
        "pcjc+outputcalib": "pcjc_output",
        "pcjc+boundary": "pcjc_boundary",
        "pcjc+outputcalib+boundary": "pcjc_boundary_output",
        "pcjc_boundary_outputcalib": "pcjc_boundary_output",
    }
    out = {m.strip().lower() for m in str(methods).split(",") if m.strip()}
    return {aliases.get(m, m) for m in out}


def run_poseidon_l_experiment(args: argparse.Namespace) -> Dict[str, object]:
    fsdp_requested = str(getattr(args, "poseidon_parallel", "none")).lower() == "fsdp"
    fsdp_info: Dict[str, object] = {}
    if fsdp_requested:
        if not bool(getattr(args, "poseidon_teacher_only", False)):
            raise ValueError("--poseidon_parallel fsdp is only supported with --poseidon_teacher_only.")
        from .fsdp import setup_fsdp_distributed

        device, fsdp_info = setup_fsdp_distributed(args.device)
    else:
        device = torch.device(args.device)

    seed_offset = int(fsdp_info.get("rank", 0)) if fsdp_requested else 0
    set_seed(int(args.seed) + seed_offset)
    args.equation = normalize_equation_name(args.equation)
    base_physics = create_physics(args.equation)
    physics = create_poseidon_grid_physics(base_physics)
    if int(args.poseidon_eval_grid_size) > 0:
        physics.cfg.n_grid_x = int(args.poseidon_eval_grid_size)
        physics.cfg.n_grid_y = int(args.poseidon_eval_grid_size)
    if physics.has_time:
        physics.cfg.n_grid_t = max(2, int(args.poseidon_time_slices))

    print(f"Using {device}")
    print(f"Equation: {physics.name} with Poseidon-L backend")
    print(f"Args: {vars(args)}")

    requested_methods = _method_aliases(args.methods)
    valid_methods = {
        "fp32",
        "standard",
        "output",
        "pde_qat",
        "tc_qat",
        "pcjc",
        "pcjc_output",
        "pcjc_boundary",
        "pcjc_boundary_output",
    }
    unknown = sorted(requested_methods - valid_methods)
    if unknown:
        raise ValueError(f"Unknown Poseidon-L methods: {unknown}. Valid: {sorted(valid_methods)}")
    if not requested_methods:
        raise ValueError("No methods selected.")
    quantized_methods = requested_methods - {"fp32"}
    if getattr(args, "require_fp32_teacher", False) and quantized_methods and not _is_float32_dtype_name(args.poseidon_dtype):
        raise ValueError(
            "--require_fp32_teacher requires --poseidon_dtype float32/fp32 so all quantized methods are guided by an FP32 teacher."
        )
    if getattr(args, "require_fp32_teacher", False) and quantized_methods and bool(args.poseidon_allow_random_init):
        raise ValueError("--require_fp32_teacher cannot be combined with --poseidon_allow_random_init.")

    base_model, load_info = load_poseidon_adapter(
        physics,
        model_id=args.poseidon_model_id,
        grid_size=args.poseidon_grid_size,
        time_slices=args.poseidon_time_slices,
        device=device,
        dtype_name=args.poseidon_dtype,
        trainable_scope=args.poseidon_trainable_scope,
        local_files_only=args.poseidon_local_files_only,
        allow_random_init=args.poseidon_allow_random_init,
    )
    print(f"Poseidon load info: {asdict(load_info)}")
    print(f"Poseidon trainable parameters: {trainable_parameter_count(base_model)}")

    if fsdp_requested:
        from .fsdp import barrier, cleanup_distributed, full_trainable_state_dict, is_rank0, wrap_fsdp_teacher_model

        parallel_info = {
            **fsdp_info,
            "min_num_params": int(args.poseidon_fsdp_min_num_params),
            "cpu_offload": bool(args.poseidon_fsdp_cpu_offload),
            "activation_checkpointing": bool(args.poseidon_fsdp_activation_checkpointing),
        }
        print(f"Poseidon parallel info: {parallel_info}")

        loaded_teacher = _load_trainable_checkpoint(base_model, args.checkpoint)
        needs_fp32_train = (not loaded_teacher) or bool(args.force_train)
        if needs_fp32_train and int(args.poseidon_train_steps) <= 0:
            raise ValueError("--poseidon_parallel fsdp teacher training requires positive --poseidon_train_steps.")
        if not needs_fp32_train:
            if is_rank0():
                print(f"[Poseidon FP32] teacher checkpoint already exists: {args.checkpoint}")
            barrier()
            cleanup_distributed()
            return {"teacher_only": True, "checkpoint": args.checkpoint, "poseidon_parallel": parallel_info}

        trainable_names = [name for name, p in base_model.named_parameters() if p.requires_grad]
        model = wrap_fsdp_teacher_model(
            base_model,
            min_num_params=int(args.poseidon_fsdp_min_num_params),
            cpu_offload=bool(args.poseidon_fsdp_cpu_offload),
            activation_checkpointing=bool(args.poseidon_fsdp_activation_checkpointing),
        )
        world_size = max(1, int(fsdp_info.get("world_size", 1)))
        local_batch = max(1, int(math.ceil(float(args.poseidon_batch) / float(world_size))))
        if is_rank0():
            print(f"[Poseidon FP32] FSDP global batch target={args.poseidon_batch}, local batch per rank={local_batch}")
        train_poseidon_fp32(
            model,
            physics,
            device,
            steps=args.poseidon_train_steps,
            batch=local_batch,
            lr=args.poseidon_train_lr,
            pde_w=args.fp32_pde_w,
            bc_w=args.fp32_bc_w,
            track_best_state=False,
        )
        state = full_trainable_state_dict(model, trainable_names)
        if state is not None:
            metadata = {**asdict(load_info), "poseidon_parallel": parallel_info}
            _save_trainable_checkpoint_state(state, args.checkpoint, metadata)
        barrier()
        cleanup_distributed()
        return {"teacher_only": True, "checkpoint": args.checkpoint, "poseidon_parallel": parallel_info}

    q_first, q_last = resolve_layer_quant_policy(args, "pcjc")
    quant_infos = install_switchable_quant_wrappers(
        base_model,
        scope=args.poseidon_quant_scope,
        quantize_first=q_first,
        quantize_last=q_last,
        max_layers=args.poseidon_max_quant_layers,
    )
    print(f"Installed Poseidon quant wrappers: {len(quant_infos)}")
    if not quant_infos:
        raise ValueError("No Poseidon quantization layers selected. Adjust --poseidon_quant_scope.")

    loaded_teacher = _load_trainable_checkpoint(base_model, args.checkpoint)
    needs_fp32_train = (not loaded_teacher) or bool(args.force_train)
    if getattr(args, "require_fp32_teacher", False) and quantized_methods and needs_fp32_train and int(args.poseidon_train_steps) <= 0:
        raise ValueError(
            "--require_fp32_teacher with quantized Poseidon methods requires an existing --checkpoint "
            "or a positive --poseidon_train_steps value to create the FP32 teacher first."
        )

    model, parallel_info = maybe_data_parallel(
        base_model,
        mode=getattr(args, "poseidon_parallel", "none"),
        gpu_ids=getattr(args, "poseidon_gpu_ids", ""),
    )
    print(f"Poseidon parallel info: {parallel_info}")

    if needs_fp32_train:
        train_poseidon_fp32(
            model,
            physics,
            device,
            steps=args.poseidon_train_steps,
            batch=args.poseidon_batch,
            lr=args.poseidon_train_lr,
            pde_w=args.fp32_pde_w,
            bc_w=args.fp32_bc_w,
        )
        _save_trainable_checkpoint(base_model, args.checkpoint, asdict(load_info))
    if bool(getattr(args, "poseidon_teacher_only", False)):
        return {"teacher_only": True, "checkpoint": args.checkpoint, "poseidon_parallel": parallel_info}
    set_poseidon_trainable(base_model, args.poseidon_trainable_scope)
    base_trainable_state = _selected_trainable_state(base_model)
    model.eval()
    freeze_module(base_model)

    bit_choices = parse_int_list(args.bit_choices)
    alpha_grid = parse_float_list(args.alpha_grid)
    timings: Dict[str, Dict[str, float]] = {}

    pcjc_symmetry_profile = physics.default_pcjc_symmetry_profile if args.pcjc_symmetry_profile == "auto" else args.pcjc_symmetry_profile
    pcjc_conservation_profile = physics.default_pcjc_conservation_profile if args.pcjc_conservation_profile == "auto" else args.pcjc_conservation_profile
    pcjc_cfg = JetCodebookConfig(
        n_points=args.pcjc_n_points,
        n_boundary=args.pcjc_n_boundary,
        ridge=args.pcjc_ridge,
        max_spatial_order_extra=args.pcjc_max_spatial_order_extra,
        max_poly_degree=args.pcjc_max_poly_degree,
        use_dimension_filter=args.pcjc_use_dimension_filter,
        use_symmetry_filter=args.pcjc_use_symmetry_filter,
        use_conservation_filter=args.pcjc_use_conservation_filter,
        allow_length_scale_closure=args.pcjc_allow_length_scale_closure,
        max_param_dim_power=args.pcjc_max_param_dim_power,
        max_length_scale_power=args.pcjc_max_length_scale_power,
        residual_dimension=physics.residual_dimension,
        symmetry_profile=pcjc_symmetry_profile,
        conservation_profile=pcjc_conservation_profile,
    )
    pcjc_weight_profile, pcjc_weights, pcjc_boundary_weights = resolve_pcjc_weight_profile(args, physics)
    pcjc_eval_weights = pcjc_boundary_weights
    pcjc_generator = PoseidonPDECodebookGenerator(physics, pcjc_cfg)

    with quantization_state(model, enabled=False):
        xt_probe = physics.pcjc_sample_interior(min(16, args.pcjc_n_points), device)
        pcjc_info = pcjc_generator.decompose_residual(model, xt_probe)
    print("\n=== Poseidon-L PCJC generated codebook ===")
    print("Allowed tangent columns from PDE parameters:", pcjc_info["A_names"])
    print("Candidate jet columns after filters:", pcjc_info["C_names"])
    print("PCJC filter report:", json.dumps(pcjc_info["filter_report"], indent=2))

    metrics: Dict[str, Dict[str, float]] = {}

    def evaluate_and_record(method_name: str, quant_enabled: bool, activation_enabled: bool = False, extra: Optional[Dict[str, float]] = None) -> None:
        eval_start = sync_time(device)
        with quantization_state(model, enabled=quant_enabled, activation_enabled=activation_enabled):
            out = evaluate_model(model, physics, device, pcjc_generator, pcjc_eval_weights)
            add_timing(timings, method_name, "evaluation_time_sec", elapsed_since(eval_start, device))
            out.update(
                benchmark_forward_time(
                    model,
                    physics,
                    device,
                    batch=args.timing_batch,
                    warmup=args.timing_warmup,
                    repeats=args.timing_repeats,
                )
            )
        out.update(timings.get(method_name, {}))
        out.update(
            {
                "poseidon_quant_layers": float(len(quant_wrappers(model))),
                "poseidon_effective_avg_weight_bits": float(effective_avg_bits(model)) if quant_enabled else 32.0,
                "poseidon_quant_scope": args.poseidon_quant_scope,
            }
        )
        if extra:
            out.update(extra)
        prep_time = float(out.get("method_preparation_time_sec", 0.0))
        infer_time = float(out.get("inference_total_time_sec", 0.0))
        out["algorithm_total_time_sec"] = prep_time + infer_time
        metrics[method_name] = out

    if "fp32" in requested_methods:
        evaluate_and_record("FP32-Poseidon-L", quant_enabled=False)

    if "standard" in requested_methods or "output" in requested_methods:
        _restore_selected_trainable_state(base_model, base_trainable_state)
        set_uniform_bits(model, args.uniform_bits, activation_bits=32)
        if "standard" in requested_methods:
            name = f"Poseidon-Standard-{args.uniform_bits}bit"
            add_timing(timings, name, "method_preparation_time_sec", 0.0)
            evaluate_and_record(name, quant_enabled=True)
        if "output" in requested_methods:
            name = f"Poseidon-OutputCalib-{args.uniform_bits}bit"
            start = sync_time(device)
            calibrate_output_ranges(model, physics, device, args.calib_steps, args.poseidon_batch, args.calib_lr)
            add_timing(timings, name, "calibration_time_sec", elapsed_since(start, device))
            add_timing(timings, name, "method_preparation_time_sec", timings[name]["calibration_time_sec"])
            evaluate_and_record(name, quant_enabled=True)

    if "pde_qat" in requested_methods:
        _restore_selected_trainable_state(base_model, base_trainable_state)
        pde_w_bits = int(args.pde_qat_bits if args.pde_qat_bits is not None else args.pde_qat_weight_bits)
        pde_a_bits = int(args.pde_qat_bits if args.pde_qat_bits is not None else args.pde_qat_activation_bits)
        pde_qat_layers = set_uniform_bits_for_scope(model, args.poseidon_qat_quant_scope, pde_w_bits, activation_bits=pde_a_bits)
        print(f"Poseidon PDE-QAT active quant layers: {pde_qat_layers} scope={args.poseidon_qat_quant_scope}")
        set_poseidon_trainable(base_model, args.poseidon_trainable_scope)
        name = f"Poseidon-PDE-QAT-{args.poseidon_qat_quant_scope}-W{pde_w_bits}A{pde_a_bits}"
        start = sync_time(device)
        steps = int(args.pde_qat_steps if args.pde_qat_steps is not None else args.calib_steps)
        train_uniform_qat_baseline(model, physics, device, steps, args.poseidon_batch, args.pde_qat_lr, args.fp32_pde_w, args.fp32_bc_w)
        add_timing(timings, name, "qat_training_time_sec", elapsed_since(start, device))
        add_timing(timings, name, "method_preparation_time_sec", timings[name]["qat_training_time_sec"])
        evaluate_and_record(
            name,
            quant_enabled=True,
            activation_enabled=True,
            extra={"poseidon_qat_quant_layers": float(pde_qat_layers), "poseidon_qat_quant_scope": args.poseidon_qat_quant_scope},
        )
        set_poseidon_trainable(base_model, args.poseidon_trainable_scope)

    if "tc_qat" in requested_methods:
        _restore_selected_trainable_state(base_model, base_trainable_state)
        tc_qat_layers = set_uniform_bits_for_scope(model, args.poseidon_qat_quant_scope, args.tc_weight_bits, activation_bits=args.tc_activation_bits)
        print(f"Poseidon TensorCompress-QAT active quant layers: {tc_qat_layers} scope={args.poseidon_qat_quant_scope}")
        set_poseidon_trainable(base_model, args.poseidon_trainable_scope)
        name = f"Poseidon-TensorCompress-QAT-{args.poseidon_qat_quant_scope}-W{args.tc_weight_bits}A{args.tc_activation_bits}G{args.tc_gradient_bits}"
        start = sync_time(device)
        steps = int(args.tc_qat_steps if args.tc_qat_steps is not None else args.poseidon_train_steps)
        lr = float(args.tc_qat_lr if args.tc_qat_lr is not None else args.poseidon_train_lr)
        train_uniform_qat_baseline(
            model,
            physics,
            device,
            steps,
            args.poseidon_batch,
            lr,
            args.fp32_pde_w,
            args.fp32_bc_w,
            gradient_bits=args.tc_gradient_bits,
        )
        add_timing(timings, name, "qat_training_time_sec", elapsed_since(start, device))
        add_timing(timings, name, "method_preparation_time_sec", timings[name]["qat_training_time_sec"])
        evaluate_and_record(
            name,
            quant_enabled=True,
            activation_enabled=True,
            extra={"poseidon_qat_quant_layers": float(tc_qat_layers), "poseidon_qat_quant_scope": args.poseidon_qat_quant_scope},
        )
        set_poseidon_trainable(base_model, args.poseidon_trainable_scope)

    need_pcjc = any(m in requested_methods for m in ["pcjc", "pcjc_output"])
    need_pcjc_boundary = any(m in requested_methods for m in ["pcjc_boundary", "pcjc_boundary_output"])
    if need_pcjc or need_pcjc_boundary:
        _restore_selected_trainable_state(base_model, base_trainable_state)
        set_quant_enabled(base_model, False, activation_enabled=False)
        _release_cuda_memory(model)
        pcjc_model = unwrap_model(model)
        print("Poseidon PCJC sensitivity runs on the unwrapped single-device model to avoid DataParallel replica OOM.")
        noise_tables = channel_noise_table(pcjc_model, bit_choices)
    else:
        pcjc_model = unwrap_model(model)

    def prepare_pcjc(weights, title: str):
        setup_start = sync_time(device)
        est = estimate_channel_sensitivity_and_directions(
            pcjc_model,
            signal_fn=lambda: pcjc_generator.signature_vector(pcjc_model, device, weights),
            hutchinson_samples=args.pcjc_hutchinson_samples,
            lowrank_rank=args.pcjc_lowrank_rank,
            normalize_channel_sens=True,
            max_direction_params=args.poseidon_direction_max_params,
            reuse_signal_graph=(
                getattr(physics, "pcjc_sampling_profile", "random") == "deterministic"
            ),
        )
        alloc = channelwise_physics_bit_allocation(pcjc_model, est["channel_sensitivity"], noise_tables, bit_choices, args.target_avg_bits)
        bits = alloc["bits_by_layer"]
        print_channel_bit_summary(title, est["layer_names"], bits, est["channel_sensitivity"])
        alphas = select_channel_alphas_by_grid(
            pcjc_model,
            bits,
            est["channel_sensitivity"],
            est["direction_infos"],
            alpha_grid,
            args.pcjc_sensitivity_lambda,
            args.pcjc_direction_lambda,
            device,
            runtime_mode=getattr(args, "pcjc_runtime_mode", "accelerated"),
        )
        apply_bits_and_alphas(pcjc_model, bits, alphas)
        _release_cuda_memory(model)
        return elapsed_since(setup_start, device), alloc

    if need_pcjc:
        setup_time, alloc = prepare_pcjc(pcjc_weights, "Poseidon PCJC-PTQ")
        if "pcjc" in requested_methods:
            name = f"Poseidon-PCJC-PTQ-avg{effective_avg_bits(model):.2f}bit"
            add_timing(timings, name, "ptq_setup_time_sec", setup_time)
            add_timing(timings, name, "method_preparation_time_sec", setup_time)
            evaluate_and_record(name, quant_enabled=True)
        if "pcjc_output" in requested_methods:
            name = f"Poseidon-PCJC+OutputCalib-avg{effective_avg_bits(model):.2f}bit"
            start = sync_time(device)
            calibrate_output_ranges(model, physics, device, args.calib_steps, args.poseidon_batch, args.calib_lr)
            calib_time = elapsed_since(start, device)
            add_timing(timings, name, "ptq_setup_time_sec", setup_time)
            add_timing(timings, name, "calibration_time_sec", calib_time)
            add_timing(timings, name, "method_preparation_time_sec", setup_time + calib_time)
            evaluate_and_record(name, quant_enabled=True)

    if need_pcjc_boundary:
        setup_time, alloc = prepare_pcjc(pcjc_boundary_weights, "Poseidon PCJC+Boundary")
        if "pcjc_boundary" in requested_methods:
            name = f"Poseidon-PCJC+Boundary-avg{effective_avg_bits(model):.2f}bit"
            add_timing(timings, name, "ptq_setup_time_sec", setup_time)
            add_timing(timings, name, "method_preparation_time_sec", setup_time)
            evaluate_and_record(name, quant_enabled=True)
        if "pcjc_boundary_output" in requested_methods:
            name = f"Poseidon-PCJC+OutputCalib+Boundary-avg{effective_avg_bits(model):.2f}bit"
            start = sync_time(device)
            calibrate_output_ranges(model, physics, device, args.calib_steps, args.poseidon_batch, args.calib_lr)
            calib_time = elapsed_since(start, device)
            add_timing(timings, name, "ptq_setup_time_sec", setup_time)
            add_timing(timings, name, "calibration_time_sec", calib_time)
            add_timing(timings, name, "method_preparation_time_sec", setup_time + calib_time)
            evaluate_and_record(name, quant_enabled=True)

    print_metrics_table(metrics)

    results = {
        "args": vars(args),
        "equation": physics.name,
        "model_backend": "poseidon_l",
        "poseidon_load_info": asdict(load_info),
        "poseidon_parallel": parallel_info,
        "fp32_teacher": {
            "checkpoint": args.checkpoint,
            "loaded_existing_checkpoint": bool(loaded_teacher and not args.force_train),
            "trained_this_run": bool(needs_fp32_train),
            "dtype": str(args.poseidon_dtype),
            "require_fp32_teacher": bool(getattr(args, "require_fp32_teacher", False)),
        },
        "poseidon_trainable_parameters": trainable_parameter_count(unwrap_model(model)),
        "poseidon_quant_layers": [asdict(info) for info in layer_infos(model)],
        "pcjc_cfg": asdict(pcjc_cfg),
        "pcjc_weight_profile": pcjc_weight_profile,
        "pcjc_weights": asdict(pcjc_weights),
        "pcjc_boundary_weights": asdict(pcjc_boundary_weights),
        "pcjc_allowed_names": pcjc_info["A_names"],
        "pcjc_candidate_names": pcjc_info["C_names"],
        "pcjc_filter_report": pcjc_info["filter_report"],
        "selected_methods": sorted(requested_methods),
        "metrics": metrics,
    }
    safe_mkdir_for_file(args.output_json)
    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved Poseidon-L results to: {args.output_json}")
    return results
