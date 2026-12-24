"""New-paradigm PCJC sweep.

For each equation:
1. Train an FP32 teacher to empirical convergence.
2. Train PDE-QAT from that fixed teacher.
3. Sweep PCJC hyperparameters at a fixed 4-bit weight budget.

This script is an experiment runner only; it does not change algorithm code.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pcjc_exp.models import MODEL_ARCH_CHOICES, create_coordinate_model, normalize_model_arch, resolve_model_size
from pcjc_exp.physics import create_physics
from pcjc_exp.teacher_profiles import parse_stage_schedule, resolve_teacher_profile, teacher_quality_failures
from pcjc_exp.utils import elapsed_since, sync_time


OUT_DIR = ROOT / 'outputs' / 'new_paradigm_search'
CKPT_DIR = OUT_DIR / 'checkpoints'
LOG_DIR = OUT_DIR / 'logs'

ACCURACY_KEYS = ('mse_to_exact', 'rel_l2_to_exact')
SCORE_PHYSICS_KEYS = (
    'pde_residual_mse',
    'max_abs_mass',
    'spectral_energy_error',
    'pcjc_allowed_mse',
    'pcjc_forbidden_mse',
    'pcjc_unstructured_mse',
)
EQUATION_PRIMARY_PHYSICS_KEYS = {
    'burgers': ('pde_residual_mse', 'periodic_boundary_error', 'mass_trajectory_mse',
                'spectral_energy_error', 'pcjc_forbidden_mse', 'pcjc_unstructured_mse'),
    'heat': ('pde_residual_mse', 'periodic_boundary_error', 'energy_trajectory_mse',
             'spectral_energy_error', 'pcjc_forbidden_mse', 'pcjc_unstructured_mse'),
    'hjb': ('pde_residual_mse', 'periodic_boundary_error',
            'pcjc_forbidden_mse', 'pcjc_unstructured_mse'),
    'poisson': ('pde_residual_mse', 'periodic_boundary_error', 'spectral_energy_error',
                'pcjc_forbidden_mse', 'pcjc_unstructured_mse'),
    'darcy2d': ('pde_residual_mse', 'periodic_boundary_error', 'spectral_energy_error',
                'pcjc_forbidden_mse', 'pcjc_unstructured_mse'),
    'navier_stokes2d': ('pde_residual_mse', 'periodic_boundary_error', 'mass_trajectory_mse',
                        'energy_trajectory_mse', 'spectral_energy_error',
                        'pcjc_forbidden_mse', 'pcjc_unstructured_mse'),
}
PHYSICS_KEYS = SCORE_PHYSICS_KEYS + (
    'periodic_boundary_error',
    'max_mass_drift_abs',
    'mass_trajectory_mse',
    'max_mass_error_abs',
    'mass_drift_error_abs',
    'energy_trajectory_mse',
    'max_energy_error_abs',
    'energy_drift_error_abs',
    'max_energy_drift_abs',
    'max_abs_energy',
)
TIMING_KEYS = (
    'inference_total_time_sec',
    'evaluation_time_sec',
    'method_preparation_time_sec',
    'algorithm_total_time_sec',
    'algorithm_full_run_time_sec',
)
SUMMARY_METRIC_KEYS = ACCURACY_KEYS + PHYSICS_KEYS + TIMING_KEYS
SUMMARY_CSV = OUT_DIR / 'summary.csv'
SUMMARY_JSON = OUT_DIR / 'summary.json'
COMMANDS_JSONL = OUT_DIR / 'commands.jsonl'
RUN_TAG = ''


@dataclass(frozen=True)
class Combo:
    name: str
    allowed: float
    forbidden: float
    perp: float
    boundary: float
    method: str = 'pcjc_output'
    n_points: int = 192
    n_boundary: int = 96
    hutchinson: int = 8
    rank: int = 4
    sens_lambda: float = 0.5
    dir_lambda: float = 1.0
    alpha_grid: str = '0.50,0.60,0.70,0.80,0.90,1.00,1.10,1.20'
    max_spatial_order_extra: int = 1
    max_poly_degree: int = 2


@dataclass(frozen=True)
class VNQTuningProfile:
    name: str
    description: str
    overrides: Dict[str, object]


BEST_VNQ_PROFILE_BY_MODEL_EQ: Dict[Tuple[str, str], str] = {
    ('mlp', 'burgers'): 'vnq_mse_guard',
    ('mlp', 'heat'): 'pcjc_tight_alpha',
    ('mlp', 'hjb'): 'pcjc_more_samples',
    ('mlp', 'poisson'): 'pcjc_tight_alpha',
    ('mlp', 'darcy2d'): 'vnq_mse_guard',
    ('mlp', 'navier_stokes2d'): 'vnq_mse_guard',
    ('siren', 'burgers'): 'pcjc_tight_alpha',
    ('siren', 'heat'): 'vnq_mse_guard',
    ('siren', 'hjb'): 'pcjc_more_samples',
    ('siren', 'poisson'): 'vnq_mse_strong',
    ('siren', 'darcy2d'): 'pcjc_more_samples',
    ('siren', 'navier_stokes2d'): 'vnq_mse_strong',
    ('fourier_mlp', 'burgers'): 'pcjc_low_allowed',
    ('fourier_mlp', 'heat'): 'pcjc_more_samples',
    ('fourier_mlp', 'hjb'): 'pcjc_fixed',
    ('fourier_mlp', 'poisson'): 'pcjc_boundary',
    ('fourier_mlp', 'darcy2d'): 'pcjc_boundary',
    ('fourier_mlp', 'navier_stokes2d'): 'pcjc_boundary',
    ('piratenet', 'burgers'): 'vnq_neutral_permissive',
    ('piratenet', 'heat'): 'pcjc_boundary',
    ('piratenet', 'hjb'): 'pcjc_more_samples',
    ('piratenet', 'poisson'): 'vnq_physics_guard',
    ('piratenet', 'darcy2d'): 'vnq_physics_guard',
    ('piratenet', 'navier_stokes2d'): 'pcjc_no_direction',
}


def normalize_run_tag(value: str) -> str:
    tag = str(value or '').strip()
    if tag and not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*', tag):
        raise ValueError('Invalid run tag; use letters, digits, underscores, or hyphens')
    return tag


def arch_prefix(eq: str, model_arch: str, *, include_run_tag: bool = True) -> str:
    arch = normalize_model_arch(model_arch)
    prefix = eq if arch == 'mlp' else f'{eq}_{arch}'
    if include_run_tag and RUN_TAG:
        prefix = f'{prefix}_{RUN_TAG}'
    return prefix


def fp32_artifacts(eq: str, model_arch: str) -> Tuple[Path, Path]:
    prefix = arch_prefix(eq, model_arch, include_run_tag=False)
    return CKPT_DIR / f'{prefix}_fp32_converged.pt', OUT_DIR / f'{prefix}_fp32_convergence.json'


def resolved_model_config(args: argparse.Namespace) -> Dict[str, object]:
    arch = normalize_model_arch(getattr(args, 'model_arch', 'mlp'))
    width, depth = resolve_model_size(
        arch,
        getattr(args, 'width', None),
        getattr(args, 'depth', None),
    )
    return {
        'model_arch': arch,
        'width': width,
        'depth': depth,
        'fourier_features': int(getattr(args, 'fourier_features', 64)),
        'fourier_sigma': float(getattr(args, 'fourier_sigma', 10.0)),
        'siren_omega0': float(getattr(args, 'siren_omega0', 30.0)),
        'pirate_alpha_init': float(getattr(args, 'pirate_alpha_init', -4.0)),
    }


def apply_arch_equation_profile(args: argparse.Namespace, eq: str) -> argparse.Namespace:
    """Apply reproducible model/teacher overrides to an equation-scoped copy."""
    values = dict(vars(args))
    arch_profile = str(values.get('arch_equation_profile', 'none') or 'none')
    teacher_profile = str(values.get('teacher_profile', 'auto') or 'auto')
    profile_key = 'pcjc_v2' if arch_profile == 'pcjc_v2' else teacher_profile
    if profile_key != 'auto':
        profile = resolve_teacher_profile(eq, values.get('model_arch', 'mlp'), profile_key)
        values.update(profile.model_overrides)
        if arch_profile == 'pcjc_v2' and teacher_profile == 'auto':
            values['teacher_profile'] = 'pcjc_v2'
    return argparse.Namespace(**values)


def build_sweep_model(args: argparse.Namespace, physics: object) -> torch.nn.Module:
    cfg = resolved_model_config(args)
    return create_coordinate_model(
        model_arch=str(cfg['model_arch']),
        width=int(cfg['width']),
        depth=int(cfg['depth']),
        input_dim=physics.input_dim,
        output_dim=physics.output_dim,
        fourier_features=int(cfg['fourier_features']),
        fourier_sigma=float(cfg['fourier_sigma']),
        siren_omega0=float(cfg['siren_omega0']),
        pirate_alpha_init=float(cfg['pirate_alpha_init']),
    )


def _same_config_value(actual: object, expected: object) -> bool:
    if isinstance(expected, float):
        try:
            return math.isclose(float(actual), float(expected), rel_tol=1e-9, abs_tol=1e-12)
        except (TypeError, ValueError):
            return False
    if isinstance(expected, int):
        try:
            return int(actual) == int(expected)
        except (TypeError, ValueError):
            return False
    return actual == expected


def _same_checkpoint_path(actual: object, expected: Path) -> bool:
    if actual is None:
        return False
    try:
        actual_path = os.path.normcase(os.path.abspath(os.fspath(actual)))
        expected_path = os.path.normcase(os.path.abspath(os.fspath(expected)))
    except (TypeError, ValueError):
        return False
    if actual_path == expected_path:
        return True
    # FP32 artifacts are often copied between checkouts; the metadata may keep
    # the source checkout root while the local checkpoint path is otherwise the
    # same scoped artifact.
    return Path(os.fspath(actual)).name == expected.name


def validate_fp32_teacher(eq: str, args: argparse.Namespace) -> Dict[str, object]:
    """Require a converged teacher that matches the current equation and architecture.

    This prevents quantized runs from silently falling back to a short main.py
    FP32 training run or from reusing a checkpoint from another equation/model.
    """

    model_cfg = resolved_model_config(args)
    model_arch = str(model_cfg['model_arch'])
    ckpt, log_path = fp32_artifacts(eq, model_arch)
    if not ckpt.exists():
        raise FileNotFoundError(
            f'Missing converged FP32 teacher checkpoint for {eq}/{model_arch}: {ckpt}. '
            f'Run without --skip_fp32 or use --force_fp32 to train the correct teacher first.'
        )
    if not log_path.exists():
        raise FileNotFoundError(
            f'Missing FP32 convergence metadata for {eq}/{model_arch}: {log_path}. '
            f'Run without --skip_fp32 so the checkpoint can be tied to its equation and architecture.'
        )

    payload = json.loads(log_path.read_text(encoding='utf-8'))
    if payload.get('equation') != eq:
        raise ValueError(f'FP32 teacher metadata mismatch: expected equation={eq}, got {payload.get("equation")}')
    if normalize_model_arch(str(payload.get('model_arch', 'mlp'))) != model_arch:
        raise ValueError(
            f'FP32 teacher metadata mismatch: expected model_arch={model_arch}, got {payload.get("model_arch")}'
        )
    if not _same_checkpoint_path(payload.get('checkpoint'), ckpt):
        raise ValueError(
            f'FP32 teacher metadata mismatch for {eq}/{model_arch}: '
            f'checkpoint expected {str(ckpt)!r}, got {payload.get("checkpoint")!r}'
        )
    stored_cfg = payload.get('model_config', {})
    for key, expected in model_cfg.items():
        if not _same_config_value(stored_cfg.get(key), expected):
            raise ValueError(
                f'FP32 teacher metadata mismatch for {eq}/{model_arch}: '
                f'{key} expected {expected!r}, got {stored_cfg.get(key)!r}'
            )
    if bool(getattr(args, 'require_teacher_quality', False)):
        failures = teacher_quality_failures(eq, payload.get('best_metrics', {}))
        if failures:
            detail = ', '.join(f'{key}: {value}' for key, value in failures.items())
            raise ValueError(f'FP32 teacher quality gate failed for {eq}/{model_arch}: {detail}')
    return payload


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def stages_for_equation(eq: str) -> List[Tuple[int, float]]:
    # Long enough to remove the under-trained FP32 artifact, short enough to run
    # all six equations in a practical sweep.
    if eq == 'poisson':
        return [(20000, 1e-3), (10000, 3e-4), (10000, 1e-4), (10000, 1e-5)]
    if eq in {'darcy2d', 'navier_stokes2d'}:
        return [(15000, 1e-3), (7500, 3e-4), (7500, 1e-4), (5000, 3e-5)]
    return [(15000, 1e-3), (7500, 3e-4), (7500, 1e-4), (5000, 3e-5)]


def resolve_stages_for_args(eq: str, args: argparse.Namespace) -> List[Tuple[int, float]]:
    explicit = parse_stage_schedule(str(getattr(args, 'fp32_stages', '') or ''))
    if explicit:
        return explicit
    teacher_profile = str(getattr(args, 'teacher_profile', 'auto') or 'auto')
    if teacher_profile != 'auto':
        return list(resolve_teacher_profile(eq, getattr(args, 'model_arch', 'mlp'), teacher_profile).stages)
    profile = str(getattr(args, 'fp32_stage_profile', 'auto'))
    if profile == 'burgers':
        return stages_for_equation('burgers')
    if profile != 'auto':
        raise ValueError(f'Unsupported fp32_stage_profile={profile}')
    return stages_for_equation(eq)


def fixed_validation_sets(physics, device: torch.device) -> Dict[str, torch.Tensor]:
    state = torch.random.get_rng_state()
    cuda_state = torch.cuda.get_rng_state(device) if device.type == 'cuda' else None
    set_seed(12345)
    val = {
        'interior_loss': physics.sample_interior(4096, device),
        'interior_pde': physics.sample_interior(8192, device),
        'boundary': physics.sample_boundary_times(2048, device),
    }
    torch.random.set_rng_state(state)
    if cuda_state is not None:
        torch.cuda.set_rng_state(cuda_state, device)
    return val


@torch.enable_grad()
def validation_metrics(model, physics, val: Dict[str, torch.Tensor]) -> Dict[str, float]:
    model.eval()
    xt = val['interior_loss']
    with torch.no_grad():
        pred = model(xt)
        true = physics.exact_solution(xt)
        mse = F.mse_loss(pred, true)
        rel = torch.norm(pred - true) / torch.clamp(torch.norm(true), min=1e-12)
    pde = physics.pde_residual(model, val['interior_pde']).pow(2).mean()
    bc = physics.periodic_boundary_error(model, val['boundary'])
    total = mse + 0.1 * pde + 0.1 * bc
    return {
        'val_mse': float(mse.detach().item()),
        'val_rel_l2': float(rel.detach().item()),
        'val_pde_mse': float(pde.detach().item()),
        'val_bc': float(bc.detach().item()),
        'val_total_default_loss': float(total.detach().item()),
    }


def train_converged_fp32(eq: str, device: torch.device, args: argparse.Namespace,
                         force: bool = False) -> Dict[str, object]:
    model_cfg = resolved_model_config(args)
    model_arch = str(model_cfg['model_arch'])
    prefix = arch_prefix(eq, model_arch)
    ckpt, log_path = fp32_artifacts(eq, model_arch)
    if ckpt.exists() and log_path.exists() and not force:
        try:
            payload = dict(validate_fp32_teacher(eq, args))
            payload.setdefault('fp32_training_time_sec', 0.0)
            payload['fp32_teacher_reused'] = True
            return payload
        except (ValueError, TypeError, json.JSONDecodeError) as exc:
            print(f'[{prefix} FP32] existing teacher metadata invalid; retraining: {exc}', flush=True)

    train_start = sync_time(device)
    set_seed(7)
    physics = create_physics(eq)
    model = build_sweep_model(args, physics).to(device)
    val = fixed_validation_sets(physics, device)
    stages = resolve_stages_for_args(eq, args)
    batch = 1024
    pde_w = 0.1
    bc_w = 0.1
    eval_every = 2500
    history: List[Dict[str, float]] = []
    best_total = math.inf
    global_step = 0
    opt = torch.optim.Adam(model.parameters(), lr=stages[0][1])

    for stage_idx, (stage_steps, lr) in enumerate(stages, start=1):
        for group in opt.param_groups:
            group['lr'] = lr
        for _ in range(stage_steps):
            global_step += 1
            xt = physics.sample_interior(batch, device)
            u_true = physics.exact_solution(xt)
            u_pred = model(xt)
            loss_data = F.mse_loss(u_pred, u_true)
            loss_pde = physics.pde_residual(model, xt).pow(2).mean()
            loss_bc = physics.periodic_boundary_error(model, physics.sample_boundary_times(max(8, batch // 4), device))
            loss = loss_data + pde_w * loss_pde + bc_w * loss_bc
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

            if global_step == 1 or global_step % eval_every == 0:
                metrics = validation_metrics(model, physics, val)
                metrics.update({
                    'step': float(global_step),
                    'stage': float(stage_idx),
                    'lr': float(lr),
                    'train_loss': float(loss.detach().item()),
                    'train_data': float(loss_data.detach().item()),
                    'train_pde': float(loss_pde.detach().item()),
                    'train_bc': float(loss_bc.detach().item()),
                })
                history.append(metrics)
                print(
                    f"[{prefix} FP32] step={global_step:05d} lr={lr:.1e} "
                    f"total={metrics['val_total_default_loss']:.3e} "
                    f"mse={metrics['val_mse']:.3e} rel={metrics['val_rel_l2']:.3e} "
                    f"pde={metrics['val_pde_mse']:.3e} bc={metrics['val_bc']:.3e}",
                    flush=True,
                )
                if metrics['val_total_default_loss'] < best_total:
                    best_total = metrics['val_total_default_loss']
                    CKPT_DIR.mkdir(parents=True, exist_ok=True)
                    torch.save(model.state_dict(), ckpt)

    model.load_state_dict(torch.load(ckpt, map_location=device))
    best_metrics = validation_metrics(model, physics, val)
    quality_failures = teacher_quality_failures(eq, best_metrics)
    training_time_sec = elapsed_since(train_start, device)
    payload: Dict[str, object] = {
        'equation': eq,
        'model_arch': model_arch,
        'model_config': model_cfg,
        'checkpoint': str(ckpt),
        'device': str(device),
        'fp32_training_time_sec': float(training_time_sec),
        'fp32_teacher_reused': False,
        'stages': [{'steps': s, 'lr': lr} for s, lr in stages],
        'batch': batch,
        'pde_w': pde_w,
        'bc_w': bc_w,
        'eval_every': eval_every,
        'history': history,
        'best_metrics': best_metrics,
        'teacher_profile': str(getattr(args, 'teacher_profile', 'auto')),
        'teacher_quality_passed': not quality_failures,
        'teacher_quality_failures': quality_failures,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    log_path.write_text(json.dumps(payload, indent=2), encoding='utf-8')
    print(f'[{prefix} FP32] training_time_sec={training_time_sec:.3f}', flush=True)
    return payload


def equation_combos(eq: str) -> List[Combo]:
    generic = [
        Combo('fixed_output', 1.0, 2.0, 2.0, 1.0, method='pcjc_output'),
        Combo('fixed_boundary_output', 1.0, 2.0, 2.0, 1.0, method='pcjc_boundary_output'),
        Combo('low_allowed_output', 0.10, 3.0, 3.0, 1.0, method='pcjc_output'),
        Combo('low_allowed_boundary_output', 0.10, 3.0, 3.0, 1.0, method='pcjc_boundary_output'),
        Combo('strong_output', 0.50, 4.0, 4.0, 1.0, method='pcjc_output'),
        Combo('strong_boundary_output', 0.50, 4.0, 4.0, 1.0, method='pcjc_boundary_output'),
        Combo('no_direction_output', 0.25, 4.0, 4.0, 1.0, method='pcjc_output', dir_lambda=0.0),
        Combo('no_direction_boundary_output', 0.25, 4.0, 4.0, 1.0, method='pcjc_boundary_output', dir_lambda=0.0),
        Combo('tight_alpha_output', 0.25, 4.0, 4.0, 1.0, method='pcjc_output',
              sens_lambda=1.0, dir_lambda=2.0, alpha_grid='0.40,0.50,0.60,0.70,0.80,0.90,1.00'),
        Combo('more_samples_boundary_output', 0.25, 4.0, 4.0, 1.0, method='pcjc_boundary_output',
              n_points=512, n_boundary=256, hutchinson=12, rank=6),
    ]
    if eq == 'burgers':
        return [
            Combo('burgers_original_output', 0.25, 1.0, 1.0, 0.1, method='pcjc_output'),
            Combo('burgers_original_boundary_output', 0.25, 1.0, 1.0, 0.1, method='pcjc_boundary_output'),
            Combo('burgers_balanced_output', 0.25, 2.0, 2.0, 0.25, method='pcjc_output'),
            Combo('burgers_balanced_boundary_output', 0.25, 2.0, 2.0, 1.0, method='pcjc_boundary_output'),
            Combo('burgers_low_allowed_output', 0.10, 1.0, 1.0, 0.1, method='pcjc_output'),
            Combo('burgers_forbidden_output', 0.25, 2.0, 1.0, 0.1, method='pcjc_output'),
            Combo('burgers_tight_alpha_output', 0.25, 1.0, 1.0, 0.1, method='pcjc_output',
                  sens_lambda=1.0, dir_lambda=2.0, alpha_grid='0.40,0.50,0.60,0.70,0.80,0.90,1.00'),
            Combo('burgers_high_rank_output', 0.25, 1.0, 1.0, 0.1, method='pcjc_output',
                  n_points=256, n_boundary=128, hutchinson=16, rank=8),
            Combo('burgers_forbidden_high_rank_output', 0.25, 2.0, 1.0, 0.1,
                  method='pcjc_output', n_points=256, n_boundary=128, hutchinson=16, rank=8),
        ]
    if eq == 'hjb':
        return generic + [
            Combo('hjb_hamiltonian_output', 0.25, 6.0, 2.0, 1.0, method='pcjc_output'),
            Combo('hjb_hamiltonian_boundary_output', 0.25, 6.0, 2.0, 1.0, method='pcjc_boundary_output'),
        ]
    if eq == 'navier_stokes2d':
        return generic + [
            Combo('ns_spectrum_output', 0.25, 3.0, 5.0, 1.0, method='pcjc_output', dir_lambda=0.0),
            Combo('ns_spectrum_boundary_output', 0.25, 3.0, 5.0, 1.0, method='pcjc_boundary_output', dir_lambda=0.0),
        ]
    return generic


def log_command(eq: str, model_arch: str, kind: str, name: str, cmd: Sequence[str],
                output_json: Path, log_path: Path) -> None:
    COMMANDS_JSONL.parent.mkdir(parents=True, exist_ok=True)
    entry = {
        'equation': eq,
        'model_arch': normalize_model_arch(model_arch),
        'kind': kind,
        'name': name,
        'cmd': list(cmd),
        'output_json': str(output_json),
        'log_path': str(log_path),
    }
    with COMMANDS_JSONL.open('a', encoding='utf-8') as f:
        f.write(json.dumps(entry) + '\n')


def run_command(eq: str, model_arch: str, kind: str, name: str, cmd: Sequence[str],
                output_json: Path, log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_command(eq, model_arch, kind, name, cmd, output_json, log_path)
    print('RUN', ' '.join(cmd), flush=True)
    with log_path.open('w', encoding='utf-8') as log:
        proc = subprocess.run(list(cmd), cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, text=True)
    if proc.returncode != 0:
        print(log_path.read_text(encoding='utf-8', errors='replace')[-5000:])
        raise RuntimeError(f'Command failed: {log_path}')


def base_cmd(eq: str, args: argparse.Namespace, methods: str, output_json: Path,
             pde_activation_bits: int = 8, pde_checkpoint: Path | None = None) -> List[str]:
    model_cfg = resolved_model_config(args)
    model_arch = str(model_cfg['model_arch'])
    prefix = arch_prefix(eq, model_arch)
    pde_checkpoint = pde_checkpoint or CKPT_DIR / f'{prefix}_pde_qat_w4a{pde_activation_bits}_from_converged.pt'
    cmd = [
        sys.executable, '-B', 'main.py',
        '--config', 'configs/default.json',
        '--device', 'cuda',
        '--equation', eq,
        '--model_arch', model_arch,
        '--width', str(int(model_cfg['width'])),
        '--depth', str(int(model_cfg['depth'])),
        '--fourier_features', str(int(model_cfg['fourier_features'])),
        '--fourier_sigma', str(float(model_cfg['fourier_sigma'])),
        '--siren_omega0', str(float(model_cfg['siren_omega0'])),
        '--pirate_alpha_init', str(float(model_cfg['pirate_alpha_init'])),
        '--methods', methods,
        '--checkpoint', str(fp32_artifacts(eq, model_arch)[0]),
        '--pde_qat_checkpoint', str(pde_checkpoint),
        '--tc_qat_checkpoint', str(CKPT_DIR / f'{prefix}_tc_qat_from_converged.pt'),
        '--awq_pde_checkpoint', str(CKPT_DIR / f'{prefix}_awq_pde_w{int(args.awq_bits)}g{int(args.awq_group_size)}_from_converged.pt'),
        '--output_json', str(output_json),
        '--target_avg_bits', str(float(args.target_avg_bits)),
        '--alpha_grid', str(getattr(args, 'alpha_grid', '0.50,0.60,0.70,0.80,0.90,1.00,1.10,1.20')),
        '--seed', str(int(getattr(args, 'seed', 7))),
        '--pde_qat_weight_bits', '4',
        '--pde_qat_activation_bits', str(int(pde_activation_bits)),
        '--pde_qat_steps', str(int(args.pde_qat_steps)),
        '--pde_qat_lr', str(float(args.pde_qat_lr)),
        '--tc_qat_init', 'fp32',
        '--tc_qat_steps', str(int(args.tc_qat_steps)),
        '--tc_qat_lr', str(float(args.tc_qat_lr)),
        '--awq_bits', str(int(args.awq_bits)),
        '--awq_group_size', str(int(args.awq_group_size)),
        '--awq_calib_batches', str(int(args.awq_calib_batches)),
        '--awq_calib_batch', str(int(args.awq_calib_batch)),
        '--awq_search_grid', str(int(args.awq_search_grid)),
        '--awq_clip_grid', str(int(args.awq_clip_grid)),
        '--awq_clip_min', str(float(args.awq_clip_min)),
        '--awq_mse_w', str(float(args.awq_mse_w)),
        '--awq_pde_w', str(float(args.awq_pde_w)),
        '--awq_boundary_w', str(float(args.awq_boundary_w)),
        '--woqq_n_points', str(int(getattr(args, 'woqq_n_points', 192))),
        '--woqq_n_boundary', str(int(getattr(args, 'woqq_n_boundary', 96))),
        '--woqq_fourier_modes', str(int(getattr(args, 'woqq_fourier_modes', 4))),
        '--woqq_temporal_modes', str(int(getattr(args, 'woqq_temporal_modes', 2))),
        '--woqq_local_probes', str(int(getattr(args, 'woqq_local_probes', 16))),
        '--woqq_local_sigma_x', str(float(getattr(args, 'woqq_local_sigma_x', 0.04))),
        '--woqq_local_sigma_t', str(float(getattr(args, 'woqq_local_sigma_t', 0.10))),
        '--woqq_hutchinson_samples', str(int(getattr(args, 'woqq_hutchinson_samples', 8))),
        '--woqq_lowrank_rank', str(int(getattr(args, 'woqq_lowrank_rank', 4))),
        '--woqq_sensitivity_lambda', str(float(getattr(args, 'woqq_sensitivity_lambda', 0.5))),
        '--woqq_direction_lambda', str(float(getattr(args, 'woqq_direction_lambda', 1.0))),
        '--woqq_lambda_out', str(float(getattr(args, 'woqq_lambda_out', 1.0))),
        '--woqq_lambda_weak', str(float(getattr(args, 'woqq_lambda_weak', 0.1))),
        '--woqq_lambda_clip', str(float(getattr(args, 'woqq_lambda_clip', 1e-5))),
        '--woqq_calib_steps', str(int(getattr(args, 'woqq_calib_steps', 500))),
        '--woqq_calib_lr', str(float(getattr(args, 'woqq_calib_lr', 5e-3))),
        '--woqq_calib_batch', str(int(getattr(args, 'woqq_calib_batch', 1024))),
        '--vnq_n_points', str(int(getattr(args, 'vnq_n_points', 192))),
        '--vnq_n_boundary', str(int(getattr(args, 'vnq_n_boundary', 96))),
        '--vnq_ridge', str(float(getattr(args, 'vnq_ridge', 1e-5))),
        '--vnq_max_spatial_order_extra', str(int(getattr(args, 'vnq_max_spatial_order_extra', 1))),
        '--vnq_max_poly_degree', str(int(getattr(args, 'vnq_max_poly_degree', 2))),
        '--vnq_stability_profile', str(getattr(args, 'vnq_stability_profile', 'auto')),
        '--vnq_wave_modes', str(int(getattr(args, 'vnq_wave_modes', 16))),
        '--vnq_stability_tol', str(float(getattr(args, 'vnq_stability_tol', 1e-6))),
        '--vnq_neutral_tol', str(float(getattr(args, 'vnq_neutral_tol', 1e-4))),
        '--vnq_coefficient_tol', str(float(getattr(args, 'vnq_coefficient_tol', 1e-10))),
        '--vnq_coefficient_bound', str(float(getattr(args, 'vnq_coefficient_bound', 1e6))),
        '--vnq_max_subset_candidates', str(int(getattr(args, 'vnq_max_subset_candidates', 12))),
        '--vnq_allowed_w', str(float(getattr(args, 'vnq_allowed_w', 0.25))),
        '--vnq_stable_w', str(float(getattr(args, 'vnq_stable_w', 0.5))),
        '--vnq_neutral_w', str(float(getattr(args, 'vnq_neutral_w', 1.0))),
        '--vnq_unstable_w', str(float(getattr(args, 'vnq_unstable_w', 2.0))),
        '--vnq_perp_w', str(float(getattr(args, 'vnq_perp_w', 2.0))),
        '--vnq_boundary_w', str(float(getattr(args, 'vnq_boundary_w', 0.1))),
        '--vnq_hutchinson_samples', str(int(getattr(args, 'vnq_hutchinson_samples', 8))),
        '--vnq_lowrank_rank', str(int(getattr(args, 'vnq_lowrank_rank', 4))),
        '--vnq_sensitivity_lambda', str(float(getattr(args, 'vnq_sensitivity_lambda', 0.5))),
        '--vnq_direction_lambda', str(float(getattr(args, 'vnq_direction_lambda', 1.0))),
        '--vnq_lambda_out', str(float(getattr(args, 'vnq_lambda_out', 1.0))),
        '--vnq_lambda_signature', str(float(getattr(args, 'vnq_lambda_signature', 0.1))),
        '--vnq_lambda_clip', str(float(getattr(args, 'vnq_lambda_clip', 1e-5))),
        '--vnq_calib_steps', str(int(getattr(args, 'vnq_calib_steps', 500))),
        '--vnq_calib_lr', str(float(getattr(args, 'vnq_calib_lr', 5e-3))),
        '--vnq_calib_batch', str(int(getattr(args, 'vnq_calib_batch', 1024))),
        '--vnq_alternating_rounds', str(int(getattr(args, 'vnq_alternating_rounds', 2))),
        '--vnq_alternating_alpha_tol', str(float(getattr(args, 'vnq_alternating_alpha_tol', 1e-3))),
        '--pcjc_first_layer_min_bits', str(int(args.pcjc_first_layer_min_bits)),
        '--pcjc_last_layer_min_bits', str(int(args.pcjc_last_layer_min_bits)),
        '--pcjc_variant', str(getattr(args, 'pcjc_variant', 'auto')),
        '--pcjc_calib_mode', str(args.pcjc_calib_mode),
        '--pcjc_calib_distill_w', str(float(args.pcjc_calib_distill_w)),
        '--pcjc_calib_pde_w', str(float(args.pcjc_calib_pde_w)),
        '--pcjc_calib_pde_match_w', str(float(args.pcjc_calib_pde_match_w)),
        '--pcjc_calib_boundary_w', str(float(args.pcjc_calib_boundary_w)),
        '--pcjc_calib_pcjc_w', str(float(args.pcjc_calib_pcjc_w)),
        '--pcjc_calib_clip_w', str(float(args.pcjc_calib_clip_w)),
        '--mlp_pcjc_calib_output_w', str(float(getattr(args, 'mlp_pcjc_calib_output_w', 1.5))),
        '--mlp_pcjc_calib_pde_w', str(float(getattr(args, 'mlp_pcjc_calib_pde_w', 0.5))),
        '--mlp_pcjc_calib_derivative_w', str(float(getattr(args, 'mlp_pcjc_calib_derivative_w', 0.75))),
        '--mlp_pcjc_calib_boundary_w', str(float(getattr(args, 'mlp_pcjc_calib_boundary_w', 0.5))),
        '--mlp_pcjc_calib_pcjc_w', str(float(getattr(args, 'mlp_pcjc_calib_pcjc_w', 1.0))),
        '--mlp_pcjc_snapshot_output_slack', str(float(getattr(args, 'mlp_pcjc_snapshot_output_slack', 0.05))),
        '--timing_warmup', '0',
        '--timing_repeats', '1',
    ]
    if not bool(args.pcjc_calib_normalize):
        cmd += ['--no_pcjc_calib_normalize']
    if not bool(getattr(args, 'woqq_include_global', True)):
        cmd += ['--no_woqq_global_probes']
    if not bool(getattr(args, 'woqq_include_lowfreq', True)):
        cmd += ['--no_woqq_lowfreq_probes']
    if not bool(getattr(args, 'woqq_include_local', True)):
        cmd += ['--no_woqq_local_probes']
    if not bool(getattr(args, 'woqq_include_boundary', True)):
        cmd += ['--no_woqq_boundary_probes']
    if not bool(getattr(args, 'woqq_normalize_observables', True)):
        cmd += ['--no_woqq_observable_normalize']
    if not bool(getattr(args, 'woqq_normalize_calibration_losses', True)):
        cmd += ['--no_woqq_calib_normalize']
    if not bool(getattr(args, 'vnq_normalize_signature', True)):
        cmd += ['--no_vnq_signature_normalize']
    if not bool(getattr(args, 'vnq_include_boundary', True)):
        cmd += ['--no_vnq_boundary']
    if not bool(getattr(args, 'vnq_normalize_calibration_losses', True)):
        cmd += ['--no_vnq_calib_normalize']
    if bool(getattr(args, 'vnq_alternating', False)):
        cmd += ['--vnq_alternating']
    if bool(getattr(args, 'vnq_alternating_until_converged', False)):
        cmd += ['--vnq_alternating_until_converged']
    if not bool(args.full_quant):
        cmd += ['--no_quantize_first_layer', '--no_quantize_last_layer']
    return cmd


def combo_args(combo: Combo) -> List[str]:
    return [
        '--pcjc_weight_profile', 'manual',
        '--pcjc_allowed_w', str(combo.allowed),
        '--pcjc_forbidden_w', str(combo.forbidden),
        '--pcjc_perp_w', str(combo.perp),
        '--pcjc_boundary_w', str(combo.boundary),
        '--pcjc_n_points', str(combo.n_points),
        '--pcjc_n_boundary', str(combo.n_boundary),
        '--pcjc_hutchinson_samples', str(combo.hutchinson),
        '--pcjc_lowrank_rank', str(combo.rank),
        '--pcjc_sensitivity_lambda', str(combo.sens_lambda),
        '--pcjc_direction_lambda', str(combo.dir_lambda),
        '--alpha_grid', combo.alpha_grid,
        '--pcjc_max_spatial_order_extra', str(combo.max_spatial_order_extra),
        '--pcjc_max_poly_degree', str(combo.max_poly_degree),
    ]


def find_method(metrics: Dict[str, Dict[str, float]], prefix: str) -> str:
    for name in metrics:
        if name.startswith(prefix):
            return name
    raise KeyError(prefix)


def find_method_optional(metrics: Dict[str, Dict[str, float]], prefix: str) -> str | None:
    for name in metrics:
        if name.startswith(prefix):
            return name
    return None


def metric_ratio(candidate: Dict[str, float], baseline: Dict[str, float], key: str) -> float:
    a = max(float(candidate.get(key, math.nan)), 1e-20)
    b = max(float(baseline.get(key, math.nan)), 1e-20)
    return a / b


def score_candidate(candidate: Dict[str, float], fp32: Dict[str, float], pde_qat: Dict[str, float]) -> Dict[str, float]:
    weights = {
        'pde_residual_mse': 2.0,
        'spectral_energy_error': 1.5,
        'max_abs_mass': 0.5,
        'pcjc_allowed_mse': 0.75,
        'pcjc_forbidden_mse': 1.25,
        'pcjc_unstructured_mse': 1.25,
    }
    physics_score = 0.0
    physics_wins = 0
    for key in SCORE_PHYSICS_KEYS:
        ratio = metric_ratio(candidate, pde_qat, key)
        if ratio < 1.0:
            physics_wins += 1
        physics_score += weights[key] * math.log(max(ratio, 1e-20))
    mse_ratio = metric_ratio(candidate, pde_qat, 'mse_to_exact')
    rel_ratio = metric_ratio(candidate, pde_qat, 'rel_l2_to_exact')
    fp32_mse_ratio = metric_ratio(candidate, fp32, 'mse_to_exact')
    fp32_rel_ratio = metric_ratio(candidate, fp32, 'rel_l2_to_exact')
    # Accuracy should not be much worse than PDE-QAT; allow a modest 2x/1.5x margin.
    accuracy_penalty = 6.0 * max(0.0, math.log(mse_ratio / 2.0))
    accuracy_penalty += 6.0 * max(0.0, math.log(rel_ratio / 1.5))
    accuracy_gate = float(mse_ratio <= 2.0 and rel_ratio <= 1.5)
    return {
        'score': physics_score + accuracy_penalty,
        'physics_score': physics_score,
        'accuracy_penalty': accuracy_penalty,
        'physics_wins': float(physics_wins),
        'accuracy_gate': accuracy_gate,
        'mse_ratio_vs_pdeqat': mse_ratio,
        'rel_ratio_vs_pdeqat': rel_ratio,
        'mse_ratio_vs_fp32': fp32_mse_ratio,
        'rel_ratio_vs_fp32': fp32_rel_ratio,
    }


def score_mlp_v2_candidate(
    candidate: Dict[str, float],
    fp32: Dict[str, float],
    baselines: Dict[str, Dict[str, float]],
    target_avg_bits: float,
    budget_tolerance: float = 0.05,
    equation: str | None = None,
) -> Dict[str, object]:
    """Apply the strict MLP-v2 gate, then minimize degradation from FP32."""
    solution_failed: List[str] = []
    boundary_failed: List[str] = []
    budget_failed: List[str] = []
    physics_failed: List[str] = []
    solution_keys = ('mse_to_exact', 'rel_l2_to_exact')
    boundary_keys = ('periodic_boundary_error',)
    for baseline_name, baseline in baselines.items():
        if not baseline:
            continue
        for key in solution_keys:
            candidate_value = float(candidate.get(key, math.nan))
            baseline_value = float(baseline.get(key, math.nan))
            if not math.isfinite(baseline_value):
                continue
            if not math.isfinite(candidate_value) or candidate_value > baseline_value:
                solution_failed.append(f'{baseline_name}:{key}')
        for key in boundary_keys:
            candidate_value = float(candidate.get(key, math.nan))
            baseline_value = float(baseline.get(key, math.nan))
            if not math.isfinite(baseline_value):
                continue
            if not math.isfinite(candidate_value) or candidate_value > baseline_value:
                boundary_failed.append(f'{baseline_name}:{key}')
        if equation is not None:
            for key in EQUATION_PRIMARY_PHYSICS_KEYS.get(equation, SCORE_PHYSICS_KEYS):
                candidate_value = float(candidate.get(key, math.nan))
                baseline_value = float(baseline.get(key, math.nan))
                if not math.isfinite(baseline_value):
                    continue
                if not math.isfinite(candidate_value) or candidate_value > baseline_value:
                    physics_failed.append(f'{baseline_name}:{key}')

    accuracy_cap = 0.02 if equation == 'navier_stokes2d' else 0.01
    if equation is not None:
        candidate_rel = float(candidate.get('rel_l2_to_exact', math.nan))
        if not math.isfinite(candidate_rel) or candidate_rel > accuracy_cap:
            solution_failed.append('absolute:rel_l2_to_exact')

    effective_bits = float(candidate.get('effective_avg_weight_bits', math.nan))
    if not math.isfinite(effective_bits):
        budget_failed.append('missing:effective_avg_weight_bits')
    elif effective_bits > float(target_avg_bits) + float(budget_tolerance):
        budget_failed.append('budget:effective_avg_weight_bits')

    mse_ratio_fp32 = metric_ratio(candidate, fp32, 'mse_to_exact')
    rel_ratio_fp32 = metric_ratio(candidate, fp32, 'rel_l2_to_exact')
    degradation = max(mse_ratio_fp32, rel_ratio_fp32)

    pde_reference = baselines.get('pde_qat_best', baselines.get('pde_qat', {}))
    mse_ratio_pde = metric_ratio(candidate, pde_reference, 'mse_to_exact') if pde_reference else math.nan
    rel_ratio_pde = metric_ratio(candidate, pde_reference, 'rel_l2_to_exact') if pde_reference else math.nan
    physics_wins = 0
    if pde_reference:
        for key in SCORE_PHYSICS_KEYS:
            ratio = metric_ratio(candidate, pde_reference, key)
            if math.isfinite(ratio) and ratio < 1.0:
                physics_wins += 1
    solution_eligible = float(not solution_failed)
    boundary_eligible = float(not boundary_failed)
    physics_eligible = float(not physics_failed)
    failed = solution_failed + boundary_failed + physics_failed + budget_failed
    eligible = float(not failed)
    return {
        'score': float(degradation),
        'physics_score': math.nan,
        'accuracy_penalty': 0.0,
        'physics_wins': float(physics_wins),
        'accuracy_gate': eligible,
        'mse_ratio_vs_pdeqat': mse_ratio_pde,
        'rel_ratio_vs_pdeqat': rel_ratio_pde,
        'mse_ratio_vs_fp32': mse_ratio_fp32,
        'rel_ratio_vs_fp32': rel_ratio_fp32,
        'mlp_v2_eligible': eligible,
        'mlp_v2_solution_eligible': solution_eligible,
        'mlp_v2_boundary_eligible': boundary_eligible,
        'mlp_v2_budget_eligible': float(not budget_failed),
        'adaptive_v2_physics_eligible': physics_eligible,
        'mlp_v2_failed_gates': failed,
        'mlp_v2_solution_failed_gates': solution_failed,
        'mlp_v2_boundary_failed_gates': boundary_failed,
        'mlp_v2_budget_failed_gates': budget_failed,
        'adaptive_v2_physics_failed_gates': physics_failed,
        'fp32_degradation_objective': float(degradation),
        'adaptive_v2_rel_l2_cap': accuracy_cap if equation is not None else math.nan,
    }


def load_baselines(eq: str, model_arch: str) -> Tuple[
    Dict[str, float], Dict[str, float], Dict[str, float], Dict[str, float], str, str,
    Dict[str, float], str, Dict[str, float], str, Dict[str, float], str, Dict[str, float], str,
    str, str, str
]:
    prefix = arch_prefix(eq, model_arch)
    path_a8 = OUT_DIR / f'{prefix}_baseline_w4a8.json'
    path_a32 = OUT_DIR / f'{prefix}_baseline_w4a32.json'
    data_a8 = json.loads(path_a8.read_text(encoding='utf-8'))
    data_a32 = json.loads(path_a32.read_text(encoding='utf-8'))
    fp32 = data_a8['metrics']['FP32']
    pde_name_a8 = find_method(data_a8['metrics'], 'PDE-QAT')
    pde_name_a32 = find_method(data_a32['metrics'], 'PDE-QAT')
    pde_a8 = data_a8['metrics'][pde_name_a8]
    pde_a32 = data_a32['metrics'][pde_name_a32]
    pde_best = dict(pde_a8)
    for key in set(pde_a8.keys()) | set(pde_a32.keys()):
        a = pde_a8.get(key, math.nan)
        b = pde_a32.get(key, math.nan)
        if isinstance(a, (int, float)) and isinstance(b, (int, float)):
            pde_best[key] = min(float(a), float(b))
    tc_name = find_method_optional(data_a8['metrics'], 'TensorCompress-QAT')
    awq_name = find_method_optional(data_a8['metrics'], 'AWQ-PDE')
    woqq_name = find_method_optional(data_a8['metrics'], 'WOQQ')
    vnq_name = find_method_optional(data_a8['metrics'], 'VNQ')
    tc = data_a8['metrics'][tc_name] if tc_name else {}
    awq = data_a8['metrics'][awq_name] if awq_name else {}
    woqq = data_a8['metrics'][woqq_name] if woqq_name else {}
    vnq = data_a8['metrics'][vnq_name] if vnq_name else {}
    vnq_profile = str(data_a8.get('vnq_selected_profile', data_a8.get('vnq_profile', '')) or '')
    vnq_profile_description = str(
        data_a8.get('vnq_selected_profile_description', data_a8.get('vnq_profile_description', '')) or ''
    )
    vnq_profile_overrides = data_a8.get(
        'vnq_selected_profile_overrides',
        data_a8.get('vnq_profile_overrides', ''),
    )
    if isinstance(vnq_profile_overrides, dict):
        vnq_profile_overrides = json.dumps(vnq_profile_overrides, sort_keys=True)
    else:
        vnq_profile_overrides = str(vnq_profile_overrides or '')
    return (
        fp32, pde_a8, pde_a32, pde_best, pde_name_a8, pde_name_a32,
        tc, tc_name or '', awq, awq_name or '', woqq, woqq_name or '',
        vnq, vnq_name or '', vnq_profile, vnq_profile_description, vnq_profile_overrides,
    )


def collect_rows(eq: str, model_arch: str, combo: Combo, result_path: Path) -> List[Dict[str, object]]:
    model_arch = normalize_model_arch(model_arch)
    (
        fp32, pde_a8, pde_a32, pde_best, pde_name_a8, pde_name_a32,
        tc, tc_name, awq, awq_name, woqq, woqq_name, vnq, vnq_name,
        vnq_profile, vnq_profile_description, vnq_profile_overrides,
    ) = load_baselines(eq, model_arch)
    data = json.loads(result_path.read_text(encoding='utf-8'))
    result_args = data.get('args', {})
    resolved_variant = str(data.get('pcjc_variant_resolved', result_args.get('pcjc_variant', 'legacy')))
    rows: List[Dict[str, object]] = []
    for method, vals in data['metrics'].items():
        is_adaptive_v2 = (
            resolved_variant in {'mlp_v2', 'fourier_v2', 'pirate_v2', 'siren_v2'}
            and '-PCJC-v2' in method
        )
        if not method.startswith('PCJC') and not is_adaptive_v2:
            continue
        target_avg_bits = float(result_args.get('target_avg_bits', 4.0))
        if is_adaptive_v2:
            scores = score_mlp_v2_candidate(
                vals,
                fp32,
                {
                    'pde_qat_best': pde_best,
                    'pde_qat_w4a8': pde_a8,
                    'pde_qat_w4a32': pde_a32,
                    'tensorcompress': tc,
                    'awq_pde': awq,
                    'woqq': woqq,
                    'vnq': vnq,
                },
                target_avg_bits,
                equation=eq,
            )
        else:
            scores = score_candidate(vals, fp32, pde_best)
        row: Dict[str, object] = {
            'equation': eq,
            'model_arch': model_arch,
            'combo': combo.name,
            'selected_method': combo.method,
            'method': method,
            'pde_qat_w4a8_method': pde_name_a8,
            'pde_qat_w4a32_method': pde_name_a32,
            'tc_qat_method': tc_name,
            'awq_pde_method': awq_name,
            'woqq_method': woqq_name,
            'vnq_method': vnq_name,
            'vnq_selected_profile': vnq_profile,
            'vnq_selected_profile_description': vnq_profile_description,
            'vnq_selected_profile_overrides': vnq_profile_overrides,
            'result_json': str(result_path.relative_to(ROOT)),
            'allowed': combo.allowed,
            'forbidden': combo.forbidden,
            'perp': combo.perp,
            'boundary': combo.boundary,
            'n_points': combo.n_points,
            'n_boundary': combo.n_boundary,
            'hutchinson': combo.hutchinson,
            'rank': combo.rank,
            'sens_lambda': combo.sens_lambda,
            'dir_lambda': combo.dir_lambda,
            'alpha_grid': combo.alpha_grid,
            'target_avg_bits': target_avg_bits,
            'pcjc_variant_resolved': resolved_variant,
            'seed': int(result_args.get('seed', 7)),
            'run_tag': str(result_args.get('run_tag', RUN_TAG)),
        }
        row.update(scores)
        for key in SUMMARY_METRIC_KEYS:
            row[key] = vals.get(key, math.nan)
            row[f'pdeqat_w4a8_{key}'] = pde_a8.get(key, math.nan)
            row[f'pdeqat_w4a32_{key}'] = pde_a32.get(key, math.nan)
            row[f'pdeqat_best_{key}'] = pde_best.get(key, math.nan)
            row[f'fp32_{key}'] = fp32.get(key, math.nan)
            row[f'tc_qat_{key}'] = tc.get(key, math.nan)
            row[f'awq_pde_{key}'] = awq.get(key, math.nan)
            row[f'woqq_{key}'] = woqq.get(key, math.nan)
            row[f'vnq_{key}'] = vnq.get(key, math.nan)
            row[f'ratio_vs_pdeqat_best_{key}'] = metric_ratio(vals, pde_best, key)
            row[f'ratio_vs_pdeqat_w4a8_{key}'] = metric_ratio(vals, pde_a8, key)
            row[f'ratio_vs_pdeqat_w4a32_{key}'] = metric_ratio(vals, pde_a32, key)
            row[f'ratio_vs_tc_qat_{key}'] = metric_ratio(vals, tc, key) if tc else math.nan
            row[f'ratio_vs_awq_pde_{key}'] = metric_ratio(vals, awq, key) if awq else math.nan
            row[f'ratio_vs_woqq_{key}'] = metric_ratio(vals, woqq, key) if woqq else math.nan
            row[f'ratio_vs_vnq_{key}'] = metric_ratio(vals, vnq, key) if vnq else math.nan
            # Backward-compatible alias used by the ranking printout.
            row[f'ratio_{key}'] = row[f'ratio_vs_pdeqat_best_{key}']
        rows.append(row)
    return rows


def read_summary() -> List[Dict[str, object]]:
    if SUMMARY_JSON.exists():
        return json.loads(SUMMARY_JSON.read_text(encoding='utf-8'))
    return []


def _write_rows(rows: Iterable[Dict[str, object]], json_path: Path, csv_path: Path) -> None:
    rows = list(rows)
    json_path.write_text(json.dumps(rows, indent=2), encoding='utf-8')
    if not rows:
        return
    fieldnames: List[str] = []
    seen = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fieldnames.append(key)
    with csv_path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def write_summary(rows: Iterable[Dict[str, object]]) -> None:
    _write_rows(rows, SUMMARY_JSON, SUMMARY_CSV)


def vnq_tuning_profiles() -> List[VNQTuningProfile]:
    return [
        VNQTuningProfile(
            'vnq_default',
            'Current VNQ defaults.',
            {},
        ),
        VNQTuningProfile(
            'pcjc_fixed',
            'PCJC-like balanced residual weights.',
            {
                'vnq_allowed_w': 1.0,
                'vnq_stable_w': 1.0,
                'vnq_neutral_w': 2.0,
                'vnq_unstable_w': 2.0,
                'vnq_perp_w': 2.0,
                'vnq_boundary_w': 1.0,
            },
        ),
        VNQTuningProfile(
            'pcjc_low_allowed',
            'Prefer original and stable directions less aggressively than violations.',
            {
                'vnq_allowed_w': 0.1,
                'vnq_stable_w': 1.0,
                'vnq_neutral_w': 3.0,
                'vnq_unstable_w': 3.0,
                'vnq_perp_w': 3.0,
                'vnq_boundary_w': 1.0,
            },
        ),
        VNQTuningProfile(
            'pcjc_strong',
            'Stronger penalty on neutral, unstable, and orthogonal residual parts.',
            {
                'vnq_allowed_w': 0.5,
                'vnq_stable_w': 1.0,
                'vnq_neutral_w': 4.0,
                'vnq_unstable_w': 4.0,
                'vnq_perp_w': 4.0,
                'vnq_boundary_w': 1.0,
            },
        ),
        VNQTuningProfile(
            'pcjc_boundary',
            'PCJC-like residual weights with a stronger boundary term.',
            {
                'vnq_allowed_w': 1.0,
                'vnq_stable_w': 1.0,
                'vnq_neutral_w': 2.0,
                'vnq_unstable_w': 2.0,
                'vnq_perp_w': 2.0,
                'vnq_boundary_w': 2.0,
            },
        ),
        VNQTuningProfile(
            'pcjc_tight_alpha',
            'Tighter alpha search with stronger sensitivity and direction terms.',
            {
                'alpha_grid': '0.40,0.50,0.60,0.70,0.80,0.90,1.00',
                'vnq_sensitivity_lambda': 1.0,
                'vnq_direction_lambda': 2.0,
            },
        ),
        VNQTuningProfile(
            'pcjc_no_direction',
            'Ablate directional low-rank guidance.',
            {
                'vnq_direction_lambda': 0.0,
            },
        ),
        VNQTuningProfile(
            'pcjc_more_samples',
            'Increase VNQ signature samples and low-rank rank.',
            {
                'vnq_n_points': 512,
                'vnq_n_boundary': 256,
                'vnq_hutchinson_samples': 12,
                'vnq_lowrank_rank': 6,
                'vnq_wave_modes': 24,
            },
        ),
        VNQTuningProfile(
            'vnq_mse_guard',
            'Increase output distillation to guard solution error.',
            {
                'vnq_lambda_out': 2.0,
                'vnq_lambda_signature': 0.05,
            },
        ),
        VNQTuningProfile(
            'vnq_mse_strong',
            'Strong output distillation guard.',
            {
                'vnq_lambda_out': 4.0,
                'vnq_lambda_signature': 0.05,
            },
        ),
        VNQTuningProfile(
            'vnq_physics_guard',
            'Prioritize VNQ signature and unstable-space suppression.',
            {
                'vnq_lambda_out': 1.0,
                'vnq_lambda_signature': 0.25,
                'vnq_unstable_w': 4.0,
                'vnq_perp_w': 4.0,
                'vnq_boundary_w': 1.0,
            },
        ),
        VNQTuningProfile(
            'vnq_neutral_permissive',
            'Allow more neutral-space drift while still penalizing unstable/perp parts.',
            {
                'vnq_neutral_w': 0.5,
                'vnq_unstable_w': 3.0,
                'vnq_perp_w': 3.0,
            },
        ),
    ]


def _selected_vnq_tuning_profiles(args: argparse.Namespace) -> List[VNQTuningProfile]:
    profiles = vnq_tuning_profiles()
    raw = str(getattr(args, 'vnq_tuning_profiles', '') or '').strip()
    if not raw:
        return profiles
    by_name = {profile.name: profile for profile in profiles}
    selected: List[VNQTuningProfile] = []
    missing: List[str] = []
    for name in [part.strip() for part in raw.split(',') if part.strip()]:
        profile = by_name.get(name)
        if profile is None:
            missing.append(name)
        else:
            selected.append(profile)
    if missing:
        raise ValueError(f'Unknown VNQ tuning profile(s): {", ".join(missing)}')
    if not selected:
        raise ValueError('--vnq_tuning_profiles did not select any profiles')
    return selected


def apply_vnq_tuning_profile(args: argparse.Namespace, profile: VNQTuningProfile) -> argparse.Namespace:
    values = dict(vars(args))
    values.update(profile.overrides)
    values['vnq_tuning_profile'] = profile.name
    return argparse.Namespace(**values)


def best_vnq_tuning_profile(eq: str, model_arch: str) -> VNQTuningProfile:
    model_arch = normalize_model_arch(model_arch)
    profile_name = BEST_VNQ_PROFILE_BY_MODEL_EQ.get((model_arch, eq))
    if not profile_name:
        raise ValueError(f'No best VNQ profile configured for {model_arch}/{eq}')
    profiles = {profile.name: profile for profile in vnq_tuning_profiles()}
    try:
        return profiles[profile_name]
    except KeyError as exc:
        raise ValueError(f'Best VNQ profile {profile_name!r} is not defined') from exc


def annotate_vnq_profile_metadata(vnq_json: Path, profile: VNQTuningProfile,
                                  selection: str = 'best_mse_guarded_physics') -> None:
    data = json.loads(vnq_json.read_text(encoding='utf-8'))
    data['vnq_selected_profile'] = profile.name
    data['vnq_selected_profile_description'] = profile.description
    data['vnq_selected_profile_overrides'] = profile.overrides
    data['vnq_best_profile_selection'] = selection
    config = data.setdefault('vnq_config', {})
    if isinstance(config, dict):
        config['vnq_selected_profile'] = profile.name
        config['vnq_best_profile_selection'] = selection
    vnq_json.write_text(json.dumps(data, indent=2), encoding='utf-8')


def _finite_ratio(candidate: Dict[str, float], baseline: Dict[str, float], key: str) -> float:
    try:
        a = float(candidate.get(key, math.nan))
        b = float(baseline.get(key, math.nan))
    except (TypeError, ValueError):
        return math.nan
    if not math.isfinite(a) or not math.isfinite(b):
        return math.nan
    return max(a, 1e-20) / max(b, 1e-20)


def _median_finite(values: Iterable[float]) -> float:
    finite: List[float] = []
    for value in values:
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(number):
            finite.append(number)
    finite.sort()
    if not finite:
        return math.nan
    mid = len(finite) // 2
    if len(finite) % 2:
        return finite[mid]
    return 0.5 * (finite[mid - 1] + finite[mid])


def _max_finite(values: Iterable[float]) -> float:
    finite: List[float] = []
    for value in values:
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(number):
            finite.append(number)
    if not finite:
        return math.nan
    return max(finite)


def _sort_float(value: object, fallback: float = 1e100) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return fallback
    return out if math.isfinite(out) else fallback


def find_vnq_result(data: Dict[str, object]) -> Tuple[str, Dict[str, float]]:
    metrics = data.get('metrics', {})
    if not isinstance(metrics, dict):
        raise ValueError('VNQ tuning output does not contain a metrics object')
    for name, vals in metrics.items():
        if str(name).startswith('VNQ'):
            if not isinstance(vals, dict):
                raise ValueError(f'VNQ metrics for {name} are not a dictionary')
            return str(name), vals
    raise KeyError('VNQ')


def score_vnq_tuning_candidate(
    eq: str,
    candidate: Dict[str, float],
    fp32: Dict[str, float],
    pde_qat_best: Dict[str, float],
    *,
    accuracy_gate: float,
    budget_warning_bits: float,
) -> Dict[str, float]:
    accuracy_damage = _max_finite((
        _finite_ratio(candidate, fp32, 'mse_to_exact'),
        _finite_ratio(candidate, fp32, 'rel_l2_to_exact'),
    ))
    pdeqat_accuracy_damage = _max_finite((
        _finite_ratio(candidate, pde_qat_best, 'mse_to_exact'),
        _finite_ratio(candidate, pde_qat_best, 'rel_l2_to_exact'),
    ))
    physics_ratios = [
        _finite_ratio(candidate, pde_qat_best, key)
        for key in EQUATION_PRIMARY_PHYSICS_KEYS.get(eq, SCORE_PHYSICS_KEYS)
    ]
    physics_wins = sum(1 for value in physics_ratios if math.isfinite(value) and value < 1.0)
    physics_median_ratio = _median_finite(physics_ratios)
    try:
        avg_bits = float(candidate.get('effective_avg_weight_bits', candidate.get('vnq_effective_avg_weight_bits', math.nan)))
    except (TypeError, ValueError):
        avg_bits = math.nan
    budget_warning = 1.0 if math.isfinite(avg_bits) and avg_bits > budget_warning_bits else 0.0
    accuracy_gate_pass = 1.0 if math.isfinite(pdeqat_accuracy_damage) and pdeqat_accuracy_damage <= accuracy_gate else 0.0
    eligible = 1.0 if accuracy_gate_pass and not budget_warning else 0.0
    return {
        'accuracy_damage': float(accuracy_damage),
        'pdeqat_accuracy_damage': float(pdeqat_accuracy_damage),
        'physics_median_ratio': float(physics_median_ratio),
        'physics_wins': float(physics_wins),
        'accuracy_gate': float(accuracy_gate),
        'accuracy_gate_pass': accuracy_gate_pass,
        'budget_warning_bits': float(budget_warning_bits),
        'budget_warning': budget_warning,
        'vnq_tuning_eligible': eligible,
    }


def collect_vnq_tuning_row(
    eq: str,
    model_arch: str,
    profile: VNQTuningProfile,
    profile_args: argparse.Namespace,
    result_path: Path,
) -> Dict[str, object]:
    model_arch = normalize_model_arch(model_arch)
    (
        fp32, pde_a8, pde_a32, pde_best, pde_name_a8, pde_name_a32,
        _tc, _tc_name, _awq, _awq_name, _woqq, _woqq_name, _vnq, _vnq_name,
        _vnq_profile, _vnq_profile_description, _vnq_profile_overrides,
    ) = load_baselines(eq, model_arch)
    data = json.loads(result_path.read_text(encoding='utf-8'))
    method, vals = find_vnq_result(data)
    result_args = data.get('args', {})
    if not isinstance(result_args, dict):
        result_args = {}
    row: Dict[str, object] = {
        'equation': eq,
        'model_arch': model_arch,
        'seed': int(result_args.get('seed', getattr(profile_args, 'seed', 7))),
        'run_tag': str(result_args.get('run_tag', RUN_TAG)),
        'vnq_profile': profile.name,
        'vnq_profile_description': profile.description,
        'vnq_profile_overrides': json.dumps(profile.overrides, sort_keys=True),
        'vnq_method': method,
        'result_json': str(result_path.relative_to(ROOT)),
        'pde_qat_w4a8_method': pde_name_a8,
        'pde_qat_w4a32_method': pde_name_a32,
        'target_avg_bits': float(getattr(profile_args, 'target_avg_bits', 4.0)),
        'alpha_grid': str(getattr(profile_args, 'alpha_grid', '0.50,0.60,0.70,0.80,0.90,1.00,1.10,1.20')),
    }
    for key in (
        'vnq_allowed_w',
        'vnq_stable_w',
        'vnq_neutral_w',
        'vnq_unstable_w',
        'vnq_perp_w',
        'vnq_boundary_w',
        'vnq_n_points',
        'vnq_n_boundary',
        'vnq_wave_modes',
        'vnq_hutchinson_samples',
        'vnq_lowrank_rank',
        'vnq_sensitivity_lambda',
        'vnq_direction_lambda',
        'vnq_lambda_out',
        'vnq_lambda_signature',
        'vnq_lambda_clip',
        'vnq_calib_steps',
        'vnq_calib_lr',
        'vnq_calib_batch',
    ):
        row[key] = getattr(profile_args, key, math.nan)
    scores = score_vnq_tuning_candidate(
        eq,
        vals,
        fp32,
        pde_best,
        accuracy_gate=float(getattr(profile_args, 'vnq_tuning_accuracy_gate', 2.0)),
        budget_warning_bits=float(getattr(profile_args, 'vnq_tuning_budget_warning_bits', 4.5)),
    )
    row.update(scores)
    row['vnq_avg_bits'] = vals.get('effective_avg_weight_bits', vals.get('vnq_effective_avg_weight_bits', math.nan))
    for key in SUMMARY_METRIC_KEYS:
        row[f'vnq_{key}'] = vals.get(key, math.nan)
        row[f'fp32_{key}'] = fp32.get(key, math.nan)
        row[f'pdeqat_w4a8_{key}'] = pde_a8.get(key, math.nan)
        row[f'pdeqat_w4a32_{key}'] = pde_a32.get(key, math.nan)
        row[f'pdeqat_best_{key}'] = pde_best.get(key, math.nan)
        row[f'ratio_vs_fp32_{key}'] = _finite_ratio(vals, fp32, key)
        row[f'ratio_vs_pdeqat_best_{key}'] = _finite_ratio(vals, pde_best, key)
    return row


def _rank_vnq_tuning_rows(rows: List[Dict[str, object]]) -> List[Dict[str, object]]:
    def key(row: Dict[str, object]) -> Tuple[float, float, float, float, float]:
        eligible = int(float(row.get('vnq_tuning_eligible', 0.0)) > 0.0)
        if eligible:
            return (
                0.0,
                -_sort_float(row.get('physics_wins'), 0.0),
                _sort_float(row.get('physics_median_ratio')),
                _sort_float(row.get('accuracy_damage')),
                _sort_float(row.get('pdeqat_accuracy_damage')),
            )
        return (
            1.0,
            _sort_float(row.get('pdeqat_accuracy_damage')),
            _sort_float(row.get('accuracy_damage')),
            _sort_float(row.get('physics_median_ratio')),
            -_sort_float(row.get('physics_wins'), 0.0),
        )

    ranked = sorted(rows, key=key)
    recommended = ranked[0]['vnq_profile'] if ranked else ''
    for idx, row in enumerate(ranked, start=1):
        row['selection_rank'] = idx
        row['recommended_vnq_profile'] = recommended
        row['vnq_tuning_recommended'] = 1.0 if idx == 1 else 0.0
    return ranked


def _read_rows(path: Path) -> List[Dict[str, object]]:
    if not path.exists():
        return []
    data = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(data, list):
        return []
    return [row for row in data if isinstance(row, dict)]


def write_vnq_tuning_outputs(rows: List[Dict[str, object]], eq: str, model_arch: str) -> None:
    ranked = _rank_vnq_tuning_rows(rows)
    scoped_stem = f'vnq_tuning_{normalize_model_arch(model_arch)}_{eq}_summary'
    _write_rows(ranked, OUT_DIR / f'{scoped_stem}.json', OUT_DIR / f'{scoped_stem}.csv')

    global_json = OUT_DIR / 'vnq_tuning_summary.json'
    global_csv = OUT_DIR / 'vnq_tuning_summary.csv'
    profile_names = {str(row.get('vnq_profile')) for row in ranked}
    seeds = {int(row.get('seed', 7)) for row in ranked}
    run_tags = {str(row.get('run_tag', RUN_TAG)) for row in ranked}
    existing = _read_rows(global_json)
    existing = [
        row for row in existing
        if not (
            row.get('equation') == eq
            and normalize_model_arch(str(row.get('model_arch', 'mlp'))) == normalize_model_arch(model_arch)
            and str(row.get('vnq_profile')) in profile_names
            and int(row.get('seed', 7)) in seeds
            and str(row.get('run_tag', '')) in run_tags
        )
    ]
    existing.extend(ranked)
    _write_rows(existing, global_json, global_csv)


def run_vnq_tuning(eq: str, args: argparse.Namespace) -> None:
    model_arch = normalize_model_arch(args.model_arch)
    prefix = arch_prefix(eq, model_arch)
    validate_fp32_teacher(eq, args)
    baseline_json_a8 = OUT_DIR / f'{prefix}_baseline_w4a8.json'
    baseline_json_a32 = OUT_DIR / f'{prefix}_baseline_w4a32.json'
    if not baseline_json_a8.exists():
        raise FileNotFoundError(f'Missing W4A8 baseline for VNQ tuning reference: {baseline_json_a8}')
    if not baseline_json_a32.exists():
        raise FileNotFoundError(f'Missing W4A32 baseline for VNQ tuning reference: {baseline_json_a32}')

    rows: List[Dict[str, object]] = []
    profiles = _selected_vnq_tuning_profiles(args)
    for profile in profiles:
        profile_args = apply_vnq_tuning_profile(args, profile)
        vnq_json = OUT_DIR / f'{prefix}_vnq_tuning_{profile.name}.json'
        cmd = base_cmd(eq, profile_args, 'vnq', vnq_json, pde_activation_bits=8)
        run_command(
            eq,
            model_arch,
            'vnq_tuning',
            profile.name,
            cmd,
            vnq_json,
            LOG_DIR / f'{prefix}_vnq_tuning_{profile.name}.log',
        )
        rows.append(collect_vnq_tuning_row(eq, model_arch, profile, profile_args, vnq_json))
    write_vnq_tuning_outputs(rows, eq, model_arch)
    print(f'[{prefix}] VNQ tuning wrote {len(rows)} profile row(s).', flush=True)


def fp32_training_time_rows(records: Iterable[Dict[str, object]]) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    for payload in records:
        best = payload.get('best_metrics', {})
        if not isinstance(best, dict):
            best = {}
        rows.append({
            'model_arch': payload.get('model_arch', 'mlp'),
            'equation': payload.get('equation'),
            'fp32_training_time_sec': float(payload.get('fp32_training_time_sec', 0.0) or 0.0),
            'fp32_teacher_reused': bool(payload.get('fp32_teacher_reused', False)),
            'checkpoint': payload.get('checkpoint', ''),
            'val_total_default_loss': best.get('val_total_default_loss', ''),
            'val_mse': best.get('val_mse', ''),
            'val_rel_l2': best.get('val_rel_l2', ''),
            'val_pde_mse': best.get('val_pde_mse', ''),
            'val_bc': best.get('val_bc', ''),
        })
    return rows


def write_fp32_training_time_summary(records: Iterable[Dict[str, object]]) -> None:
    rows = fp32_training_time_rows(records)
    _write_rows(rows, OUT_DIR / 'fp32_training_times.json', OUT_DIR / 'fp32_training_times.csv')
    if not rows:
        return
    print('\n=== FP32 Teacher Training Times ===')
    for row in rows:
        reused = 'reused' if row['fp32_teacher_reused'] else 'trained'
        print(
            f"{row['model_arch']}/{row['equation']} "
            f"{float(row['fp32_training_time_sec']):.3f}s {reused}"
        )


def _selected_combos(eq: str, args: argparse.Namespace) -> List[Combo]:
    combos = equation_combos(eq)
    if args.combo_names:
        wanted = {x.strip() for x in args.combo_names.split(',') if x.strip()}
        combos = [c for c in combos if c.name in wanted]
    if args.limit_combos > 0:
        combos = combos[: args.limit_combos]
    return combos


def merge_method_into_baseline(baseline_json: Path, method_json: Path, method_prefix: str,
                               source_key: str, config_key: str) -> None:
    baseline = json.loads(baseline_json.read_text(encoding='utf-8'))
    method_data = json.loads(method_json.read_text(encoding='utf-8'))
    method_metrics = {
        name: values
        for name, values in method_data.get('metrics', {}).items()
        if str(name).startswith(method_prefix)
    }
    if not method_metrics:
        raise KeyError(f'No {method_prefix} metric found in {method_json}')
    metrics = baseline.setdefault('metrics', {})
    for name in list(metrics):
        if str(name).startswith(method_prefix):
            del metrics[name]
    metrics.update(method_metrics)
    baseline[source_key] = str(method_json.relative_to(ROOT))
    if config_key in method_data:
        baseline[config_key] = method_data[config_key]
    baseline_json.write_text(json.dumps(baseline, indent=2), encoding='utf-8')


def merge_woqq_into_baseline(baseline_json: Path, woqq_json: Path) -> None:
    merge_method_into_baseline(baseline_json, woqq_json, 'WOQQ', 'woqq_source_json', 'woqq_config')


def merge_vnq_into_baseline(baseline_json: Path, vnq_json: Path) -> None:
    merge_method_into_baseline(baseline_json, vnq_json, 'VNQ', 'vnq_source_json', 'vnq_config')
    baseline = json.loads(baseline_json.read_text(encoding='utf-8'))
    method_data = json.loads(vnq_json.read_text(encoding='utf-8'))
    for key in (
        'vnq_selected_profile',
        'vnq_selected_profile_description',
        'vnq_selected_profile_overrides',
        'vnq_best_profile_selection',
    ):
        if key in method_data:
            baseline[key] = method_data[key]
    baseline_json.write_text(json.dumps(baseline, indent=2), encoding='utf-8')


def refresh_existing_summary_rows(eq: str, args: argparse.Namespace, label: str = 'method-only') -> int:
    model_arch = normalize_model_arch(args.model_arch)
    prefix = arch_prefix(eq, model_arch)
    rows: List[Dict[str, object]] = []
    refreshed_combos: List[str] = []
    missing_combos: List[str] = []
    for combo in _selected_combos(eq, args):
        result_json = OUT_DIR / f'{prefix}_{combo.name}.json'
        if not result_json.exists():
            missing_combos.append(combo.name)
            continue
        rows.extend(collect_rows(eq, model_arch, combo, result_json))
        refreshed_combos.append(combo.name)
    if missing_combos:
        print(
            f"[{prefix}] {label} summary refresh skipped {len(missing_combos)} "
            f"missing PCJC result files.",
            flush=True,
        )
    if not refreshed_combos:
        print(f'[{prefix}] {label} found no existing PCJC result files to refresh.', flush=True)
        return 0
    all_rows = read_summary()
    refreshed = set(refreshed_combos)
    seed = int(getattr(args, 'seed', 7))
    all_rows = [
        r for r in all_rows
        if not (
            r.get('equation') == eq
            and normalize_model_arch(str(r.get('model_arch', 'mlp'))) == model_arch
            and str(r.get('combo')) in refreshed
            and int(r.get('seed', 7)) == seed
        )
    ]
    all_rows.extend(rows)
    write_summary(all_rows)
    return len(rows)


def run_woqq_only(eq: str, args: argparse.Namespace) -> None:
    model_arch = normalize_model_arch(args.model_arch)
    prefix = arch_prefix(eq, model_arch)
    validate_fp32_teacher(eq, args)
    baseline_json_a8 = OUT_DIR / f'{prefix}_baseline_w4a8.json'
    baseline_json_a32 = OUT_DIR / f'{prefix}_baseline_w4a32.json'
    if not baseline_json_a8.exists():
        raise FileNotFoundError(f'Missing W4A8 baseline for WOQQ merge: {baseline_json_a8}')
    if not baseline_json_a32.exists():
        raise FileNotFoundError(f'Missing W4A32 baseline for summary comparison: {baseline_json_a32}')
    woqq_json = OUT_DIR / f'{prefix}_woqq_only.json'
    cmd = base_cmd(eq, args, 'woqq', woqq_json, pde_activation_bits=8)
    run_command(eq, model_arch, 'baseline', 'woqq_only', cmd, woqq_json, LOG_DIR / f'{prefix}_woqq_only.log')
    merge_woqq_into_baseline(baseline_json_a8, woqq_json)
    refreshed = refresh_existing_summary_rows(eq, args, label='WOQQ-only')
    print(f'[{prefix}] WOQQ-only refreshed {refreshed} summary row(s).', flush=True)


def run_vnq_only(eq: str, args: argparse.Namespace) -> None:
    model_arch = normalize_model_arch(args.model_arch)
    prefix = arch_prefix(eq, model_arch)
    validate_fp32_teacher(eq, args)
    baseline_json_a8 = OUT_DIR / f'{prefix}_baseline_w4a8.json'
    baseline_json_a32 = OUT_DIR / f'{prefix}_baseline_w4a32.json'
    if not baseline_json_a8.exists():
        raise FileNotFoundError(f'Missing W4A8 baseline for VNQ merge: {baseline_json_a8}')
    if not baseline_json_a32.exists():
        raise FileNotFoundError(f'Missing W4A32 baseline for summary comparison: {baseline_json_a32}')
    vnq_json = OUT_DIR / f'{prefix}_vnq_only.json'
    cmd = base_cmd(eq, args, 'vnq', vnq_json, pde_activation_bits=8)
    run_command(eq, model_arch, 'baseline', 'vnq_only', cmd, vnq_json, LOG_DIR / f'{prefix}_vnq_only.log')
    merge_vnq_into_baseline(baseline_json_a8, vnq_json)
    refreshed = refresh_existing_summary_rows(eq, args, label='VNQ-only')
    print(f'[{prefix}] VNQ-only refreshed {refreshed} summary row(s).', flush=True)


def run_vnq_best_only(eq: str, args: argparse.Namespace) -> None:
    model_arch = normalize_model_arch(args.model_arch)
    prefix = arch_prefix(eq, model_arch)
    profile = best_vnq_tuning_profile(eq, model_arch)
    profile_args = apply_vnq_tuning_profile(args, profile)
    validate_fp32_teacher(eq, profile_args)
    baseline_json_a8 = OUT_DIR / f'{prefix}_baseline_w4a8.json'
    baseline_json_a32 = OUT_DIR / f'{prefix}_baseline_w4a32.json'
    if not baseline_json_a8.exists():
        raise FileNotFoundError(f'Missing W4A8 baseline for best-profile VNQ merge: {baseline_json_a8}')
    if not baseline_json_a32.exists():
        raise FileNotFoundError(f'Missing W4A32 baseline for summary comparison: {baseline_json_a32}')
    vnq_json = OUT_DIR / f'{prefix}_vnq_best_{profile.name}.json'
    cmd = base_cmd(eq, profile_args, 'vnq', vnq_json, pde_activation_bits=8)
    run_command(
        eq,
        model_arch,
        'baseline',
        f'vnq_best_{profile.name}',
        cmd,
        vnq_json,
        LOG_DIR / f'{prefix}_vnq_best_{profile.name}.log',
    )
    annotate_vnq_profile_metadata(vnq_json, profile)
    merge_vnq_into_baseline(baseline_json_a8, vnq_json)
    refreshed = refresh_existing_summary_rows(eq, profile_args, label=f'VNQ-best:{profile.name}')
    print(
        f'[{prefix}] VNQ-best profile={profile.name} refreshed {refreshed} summary row(s).',
        flush=True,
    )


def run_equation(eq: str, args: argparse.Namespace) -> None:
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model_arch = normalize_model_arch(args.model_arch)
    prefix = arch_prefix(eq, model_arch)
    if not args.skip_fp32:
        train_converged_fp32(eq, device, args, force=args.force_fp32)
    validate_fp32_teacher(eq, args)
    if not args.skip_baseline:
        baseline_json_a8 = OUT_DIR / f'{prefix}_baseline_w4a8.json'
        if not baseline_json_a8.exists() or args.force_baseline:
            baseline_methods = ['fp32', 'pde_qat']
            if args.include_tc_qat:
                baseline_methods.append('tc_qat')
            if args.include_awq_pde:
                baseline_methods.append('awq_pde')
            if args.include_woqq:
                baseline_methods.append('woqq')
            if args.include_vnq:
                baseline_methods.append('vnq')
            cmd = base_cmd(eq, args, ','.join(baseline_methods), baseline_json_a8, pde_activation_bits=8)
            if args.force_baseline:
                cmd += ['--force_pde_qat_train']
                if args.include_tc_qat:
                    cmd += ['--force_tc_qat_train']
                if args.include_awq_pde:
                    cmd += ['--force_awq_pde']
            run_command(eq, model_arch, 'baseline', 'fp32_pde_qat_w4a8', cmd, baseline_json_a8, LOG_DIR / f'{prefix}_baseline_w4a8.log')
        baseline_json_a32 = OUT_DIR / f'{prefix}_baseline_w4a32.json'
        if not baseline_json_a32.exists() or args.force_baseline:
            cmd = base_cmd(eq, args, 'fp32,pde_qat', baseline_json_a32, pde_activation_bits=32)
            if args.force_baseline:
                cmd += ['--force_pde_qat_train']
            run_command(eq, model_arch, 'baseline', 'fp32_pde_qat_w4a32', cmd, baseline_json_a32, LOG_DIR / f'{prefix}_baseline_w4a32.log')

    if args.skip_sweep:
        return
    combos = _selected_combos(eq, args)

    all_rows = read_summary()
    for combo in combos:
        result_json = OUT_DIR / f'{prefix}_{combo.name}.json'
        if result_json.exists() and not args.force_sweep:
            rows = collect_rows(eq, model_arch, combo, result_json)
        else:
            cmd = base_cmd(eq, args, f'fp32,{combo.method}', result_json)
            cmd += combo_args(combo)
            run_command(eq, model_arch, 'pcjc_sweep', combo.name, cmd, result_json, LOG_DIR / f'{prefix}_{combo.name}.log')
            rows = collect_rows(eq, model_arch, combo, result_json)
        all_rows = [
            r for r in all_rows
            if not (
                r.get('equation') == eq
                and r.get('model_arch', 'mlp') == model_arch
                and r.get('combo') == combo.name
                and int(r.get('seed', 7)) == int(getattr(args, 'seed', 7))
            )
        ]
        all_rows.extend(rows)
        write_summary(all_rows)


def _filter_rows_for_scope(rows: List[Dict[str, object]], equations: Sequence[str] | None,
                           model_arch: str | None = None,
                           model_archs: Sequence[str] | None = None) -> List[Dict[str, object]]:
    eq_set = None if equations is None else {str(eq) for eq in equations}
    if model_archs is None and model_arch is not None:
        model_archs = [model_arch]
    arch_set = None if model_archs is None else {normalize_model_arch(arch) for arch in model_archs}
    scoped = []
    for row in rows:
        if eq_set is not None and str(row.get('equation')) not in eq_set:
            continue
        if arch_set is not None and normalize_model_arch(str(row.get('model_arch', 'mlp'))) not in arch_set:
            continue
        scoped.append(row)
    return scoped


def write_scoped_summaries(equations: Sequence[str], model_archs: Sequence[str]) -> None:
    rows = read_summary()
    for arch in model_archs:
        normalized_arch = normalize_model_arch(arch)
        for eq in equations:
            scoped = _filter_rows_for_scope(rows, [eq], model_archs=[normalized_arch])
            if not scoped:
                continue
            stem = f'{normalized_arch}_{eq}_summary'
            _write_rows(scoped, OUT_DIR / f'{stem}.json', OUT_DIR / f'{stem}.csv')


def write_best(equations: Sequence[str] | None = None, model_arch: str | None = None,
               model_archs: Sequence[str] | None = None) -> None:
    rows = read_summary()
    rows = _filter_rows_for_scope(rows, equations, model_arch=model_arch, model_archs=model_archs)
    best: Dict[str, List[Dict[str, object]]] = {}
    groups = sorted({(str(r.get('model_arch', 'mlp')), str(r['equation'])) for r in rows})
    for model_arch, eq in groups:
        eq_rows = [
            r for r in rows
            if str(r['equation']) == eq and str(r.get('model_arch', 'mlp')) == model_arch
        ]
        feasible = [
            r for r in eq_rows
            if float(r.get('mlp_v2_eligible', r.get('accuracy_gate', 0.0))) >= 1.0
        ]
        adaptive_group = any(
            str(r.get('pcjc_variant_resolved', 'legacy'))
            in {'mlp_v2', 'fourier_v2', 'pirate_v2', 'siren_v2'}
            for r in eq_rows
        )
        ranked = sorted(
            feasible if adaptive_group else (feasible or eq_rows),
            key=lambda r: (
                float(r.get('fp32_degradation_objective', r['score'])),
                float(r['score']),
                -float(r['physics_wins']),
            ),
        )
        key = eq if model_arch == 'mlp' else f'{eq}_{model_arch}'
        best[key] = ranked[:10]
    (OUT_DIR / 'best_by_equation.json').write_text(json.dumps(best, indent=2), encoding='utf-8')
    print('Top candidates by equation:')
    for eq, items in best.items():
        print(f'\n{eq}')
        if not items:
            print('NO ELIGIBLE ADAPTIVE-PCJC-v2 CANDIDATE')
        for r in items[:5]:
            print(
                r['combo'],
                r['method'],
                'score=', f"{float(r['score']):.3f}",
                'wins=', int(float(r['physics_wins'])),
                'mseR=', f"{float(r['mse_ratio_vs_pdeqat']):.3f}",
                'relR=', f"{float(r['rel_ratio_vs_pdeqat']):.3f}",
                'pdeR=', f"{float(r['ratio_pde_residual_mse']):.3f}",
            )


def resolve_model_archs_arg(args: argparse.Namespace) -> List[str]:
    raw = str(getattr(args, 'model_archs', '') or '').strip()
    if not raw:
        return [normalize_model_arch(args.model_arch)]
    archs = [normalize_model_arch(part.strip()) for part in raw.split(',') if part.strip()]
    if not archs:
        raise ValueError('--model_archs was provided but no architecture names were found')
    return archs


def main(argv: Sequence[str] | None = None) -> int:
    global RUN_TAG
    parser = argparse.ArgumentParser()
    parser.add_argument('--equations', default='burgers,heat,hjb,poisson,darcy2d,navier_stokes2d')
    parser.add_argument('--seed', type=int, default=7)
    parser.add_argument('--run_tag', default='')
    parser.add_argument('--model_arch', default='mlp', choices=MODEL_ARCH_CHOICES)
    parser.add_argument('--model_archs', default='',
                        help='Comma-separated architectures. If set, this overrides --model_arch.')
    parser.add_argument('--width', type=int, default=None)
    parser.add_argument('--depth', type=int, default=None)
    parser.add_argument('--fourier_features', type=int, default=64)
    parser.add_argument('--fourier_sigma', type=float, default=10.0)
    parser.add_argument('--siren_omega0', type=float, default=30.0)
    parser.add_argument('--pirate_alpha_init', type=float, default=-4.0)
    parser.add_argument('--skip_fp32', action='store_true')
    parser.add_argument('--force_fp32', action='store_true')
    parser.add_argument('--only_fp32', action='store_true',
                        help='Train/validate converged FP32 teachers for requested equations/architectures, then exit.')
    parser.add_argument('--fp32_stage_profile', default='auto', choices=['auto', 'burgers'],
                        help='auto keeps equation-specific FP32 schedules; burgers uses the Burgers schedule for every requested equation.')
    parser.add_argument('--teacher_profile', default='auto',
                        choices=['auto', 'pcjc_v2', 'fourier_v2', 'siren_hjb_v2'])
    parser.add_argument('--fp32_stages', default='',
                        help='Explicit comma-separated FP32 schedule in steps:lr form.')
    parser.add_argument('--require_teacher_quality', action='store_true')
    parser.add_argument('--arch_equation_profile', default='none', choices=['none', 'pcjc_v2'])
    parser.add_argument('--skip_baseline', action='store_true')
    parser.add_argument('--force_baseline', action='store_true')
    parser.add_argument('--skip_sweep', action='store_true')
    parser.add_argument('--force_sweep', action='store_true')
    parser.add_argument('--limit_combos', type=int, default=0)
    parser.add_argument('--combo_names', default='')
    parser.add_argument('--full_quant', action='store_true',
                        help='Quantize first and last Linear layers in baseline and PCJC runs.')
    parser.add_argument('--include_awq_pde', action='store_true',
                        help='Include AWQ-PDE in the W4A8 baseline run used for comparison columns.')
    parser.add_argument('--include_tc_qat', action='store_true',
                        help='Include TC-QAT initialized from the FP32 teacher in the W4A8 baseline run.')
    parser.add_argument('--include_woqq', action='store_true',
                        help='Include WOQQ in the W4A8 baseline run and summary comparison columns.')
    parser.add_argument('--woqq_only', action='store_true',
                        help='Run only WOQQ from existing FP32/baseline/PCJC artifacts, merge it into W4A8 baseline JSON, and refresh summary CSVs.')
    parser.add_argument('--include_vnq', action='store_true',
                        help='Include VNQ in the W4A8 baseline run and summary comparison columns.')
    parser.add_argument('--vnq_only', action='store_true',
                        help='Run only VNQ from existing FP32/baseline/PCJC artifacts, merge it into W4A8 baseline JSON, and refresh summary CSVs.')
    parser.add_argument('--vnq_best_only', action='store_true',
                        help='Run VNQ once per model/equation with the fixed best profile map, merge it, and refresh summary CSVs.')
    parser.add_argument('--vnq_tuning', action='store_true',
                        help='Run VNQ hyperparameter profiles from existing FP32/baseline artifacts and write VNQ-only tuning CSVs.')
    parser.add_argument('--vnq_tuning_profiles', default='',
                        help='Comma-separated VNQ tuning profile names. Empty runs the full profile grid.')
    parser.add_argument('--vnq_tuning_accuracy_gate', type=float, default=2.0,
                        help='A VNQ profile is accuracy-gate eligible when max(mse,rel) damage vs PDE-QAT-best is at most this value.')
    parser.add_argument('--vnq_tuning_budget_warning_bits', type=float, default=4.5,
                        help='Flag VNQ tuning rows whose effective average weight bits exceed this value.')
    parser.add_argument('--target_avg_bits', type=float, default=4.0)
    parser.add_argument('--alpha_grid', default='0.50,0.60,0.70,0.80,0.90,1.00,1.10,1.20')
    parser.add_argument('--pcjc_variant', default='auto',
                        choices=['auto', 'legacy', 'mlp_v2', 'fourier_v2', 'pirate_v2', 'siren_v2'])
    parser.add_argument('--pde_qat_steps', type=int, default=500)
    parser.add_argument('--pde_qat_lr', type=float, default=1e-4)
    parser.add_argument('--tc_qat_steps', type=int, default=500)
    parser.add_argument('--tc_qat_lr', type=float, default=1e-4)
    parser.add_argument('--pcjc_first_layer_min_bits', type=int, default=0)
    parser.add_argument('--pcjc_last_layer_min_bits', type=int, default=0)
    parser.add_argument('--pcjc_calib_mode', default='output', choices=['output', 'structure'])
    parser.add_argument('--pcjc_calib_distill_w', type=float, default=1.0)
    parser.add_argument('--pcjc_calib_pde_w', type=float, default=0.1)
    parser.add_argument('--pcjc_calib_pde_match_w', type=float, default=0.0)
    parser.add_argument('--pcjc_calib_boundary_w', type=float, default=0.05)
    parser.add_argument('--pcjc_calib_pcjc_w', type=float, default=0.1)
    parser.add_argument('--pcjc_calib_clip_w', type=float, default=1e-5)
    parser.add_argument('--mlp_pcjc_calib_output_w', type=float, default=1.5)
    parser.add_argument('--mlp_pcjc_calib_pde_w', type=float, default=0.5)
    parser.add_argument('--mlp_pcjc_calib_derivative_w', type=float, default=0.75)
    parser.add_argument('--mlp_pcjc_calib_boundary_w', type=float, default=0.5)
    parser.add_argument('--mlp_pcjc_calib_pcjc_w', type=float, default=1.0)
    parser.add_argument('--mlp_pcjc_snapshot_output_slack', type=float, default=0.05)
    parser.add_argument('--no_pcjc_calib_normalize', dest='pcjc_calib_normalize', action='store_false')
    parser.set_defaults(pcjc_calib_normalize=True)
    parser.add_argument('--awq_bits', type=int, default=4)
    parser.add_argument('--awq_group_size', type=int, default=128)
    parser.add_argument('--awq_calib_batches', type=int, default=8)
    parser.add_argument('--awq_calib_batch', type=int, default=512)
    parser.add_argument('--awq_search_grid', type=int, default=20)
    parser.add_argument('--awq_clip_grid', type=int, default=10)
    parser.add_argument('--awq_clip_min', type=float, default=0.5)
    parser.add_argument('--awq_mse_w', type=float, default=1.0)
    parser.add_argument('--awq_pde_w', type=float, default=0.1)
    parser.add_argument('--awq_boundary_w', type=float, default=0.0)
    parser.add_argument('--woqq_n_points', type=int, default=192)
    parser.add_argument('--woqq_n_boundary', type=int, default=96)
    parser.add_argument('--woqq_fourier_modes', type=int, default=4)
    parser.add_argument('--woqq_temporal_modes', type=int, default=2)
    parser.add_argument('--woqq_local_probes', type=int, default=16)
    parser.add_argument('--woqq_local_sigma_x', type=float, default=0.04)
    parser.add_argument('--woqq_local_sigma_t', type=float, default=0.10)
    parser.add_argument('--woqq_hutchinson_samples', type=int, default=8)
    parser.add_argument('--woqq_lowrank_rank', type=int, default=4)
    parser.add_argument('--woqq_sensitivity_lambda', type=float, default=0.5)
    parser.add_argument('--woqq_direction_lambda', type=float, default=1.0)
    parser.add_argument('--woqq_lambda_out', type=float, default=1.0)
    parser.add_argument('--woqq_lambda_weak', type=float, default=0.1)
    parser.add_argument('--woqq_lambda_clip', type=float, default=1e-5)
    parser.add_argument('--woqq_calib_steps', type=int, default=500)
    parser.add_argument('--woqq_calib_lr', type=float, default=5e-3)
    parser.add_argument('--woqq_calib_batch', type=int, default=1024)
    parser.add_argument('--no_woqq_global_probes', dest='woqq_include_global', action='store_false')
    parser.set_defaults(woqq_include_global=True)
    parser.add_argument('--no_woqq_lowfreq_probes', dest='woqq_include_lowfreq', action='store_false')
    parser.set_defaults(woqq_include_lowfreq=True)
    parser.add_argument('--no_woqq_local_probes', dest='woqq_include_local', action='store_false')
    parser.set_defaults(woqq_include_local=True)
    parser.add_argument('--no_woqq_boundary_probes', dest='woqq_include_boundary', action='store_false')
    parser.set_defaults(woqq_include_boundary=True)
    parser.add_argument('--no_woqq_observable_normalize', dest='woqq_normalize_observables', action='store_false')
    parser.set_defaults(woqq_normalize_observables=True)
    parser.add_argument('--no_woqq_calib_normalize', dest='woqq_normalize_calibration_losses', action='store_false')
    parser.set_defaults(woqq_normalize_calibration_losses=True)
    parser.add_argument('--vnq_n_points', type=int, default=192)
    parser.add_argument('--vnq_n_boundary', type=int, default=96)
    parser.add_argument('--vnq_ridge', type=float, default=1e-5)
    parser.add_argument('--vnq_max_spatial_order_extra', type=int, default=1)
    parser.add_argument('--vnq_max_poly_degree', type=int, default=2)
    parser.add_argument('--vnq_stability_profile', default='auto',
                        choices=['auto', 'spectral', 'local_fourier', 'von_neumann', 'symbolic', 'conservative'])
    parser.add_argument('--vnq_wave_modes', type=int, default=16)
    parser.add_argument('--vnq_stability_tol', type=float, default=1e-6)
    parser.add_argument('--vnq_neutral_tol', type=float, default=1e-4)
    parser.add_argument('--vnq_coefficient_tol', type=float, default=1e-10)
    parser.add_argument('--vnq_coefficient_bound', type=float, default=1e6)
    parser.add_argument('--vnq_max_subset_candidates', type=int, default=12)
    parser.add_argument('--vnq_allowed_w', type=float, default=0.25)
    parser.add_argument('--vnq_stable_w', type=float, default=0.5)
    parser.add_argument('--vnq_neutral_w', type=float, default=1.0)
    parser.add_argument('--vnq_unstable_w', type=float, default=2.0)
    parser.add_argument('--vnq_perp_w', type=float, default=2.0)
    parser.add_argument('--vnq_boundary_w', type=float, default=0.1)
    parser.add_argument('--vnq_hutchinson_samples', type=int, default=8)
    parser.add_argument('--vnq_lowrank_rank', type=int, default=4)
    parser.add_argument('--vnq_sensitivity_lambda', type=float, default=0.5)
    parser.add_argument('--vnq_direction_lambda', type=float, default=1.0)
    parser.add_argument('--vnq_lambda_out', type=float, default=1.0)
    parser.add_argument('--vnq_lambda_signature', type=float, default=0.1)
    parser.add_argument('--vnq_lambda_clip', type=float, default=1e-5)
    parser.add_argument('--vnq_calib_steps', type=int, default=500)
    parser.add_argument('--vnq_calib_lr', type=float, default=5e-3)
    parser.add_argument('--vnq_calib_batch', type=int, default=1024)
    parser.add_argument('--vnq_alternating', action='store_true')
    parser.add_argument('--vnq_alternating_rounds', type=int, default=2)
    parser.add_argument('--vnq_alternating_until_converged', action='store_true')
    parser.add_argument('--vnq_alternating_alpha_tol', type=float, default=1e-3)
    parser.add_argument('--no_vnq_signature_normalize', dest='vnq_normalize_signature', action='store_false')
    parser.set_defaults(vnq_normalize_signature=True)
    parser.add_argument('--no_vnq_boundary', dest='vnq_include_boundary', action='store_false')
    parser.set_defaults(vnq_include_boundary=True)
    parser.add_argument('--no_vnq_calib_normalize', dest='vnq_normalize_calibration_losses', action='store_false')
    parser.set_defaults(vnq_normalize_calibration_losses=True)
    args = parser.parse_args(argv)
    RUN_TAG = normalize_run_tag(args.run_tag)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    args.model_arch = normalize_model_arch(args.model_arch)
    model_archs = resolve_model_archs_arg(args)
    equations = [x.strip() for x in args.equations.split(',') if x.strip()]
    if args.vnq_tuning and (args.only_fp32 or args.woqq_only or args.vnq_only or args.vnq_best_only):
        raise ValueError('--vnq_tuning cannot be used with --only_fp32, --woqq_only, --vnq_only, or --vnq_best_only')
    if args.only_fp32:
        if args.woqq_only or args.vnq_only or args.vnq_best_only:
            raise ValueError('--only_fp32 cannot be used with --woqq_only, --vnq_only, or --vnq_best_only')
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        fp32_records: List[Dict[str, object]] = []
        for model_arch in model_archs:
            arch_args = argparse.Namespace(**{**vars(args), 'model_arch': model_arch})
            for eq in equations:
                eq_args = apply_arch_equation_profile(arch_args, eq)
                payload = train_converged_fp32(eq, device, eq_args, force=args.force_fp32)
                validate_fp32_teacher(eq, eq_args)
                fp32_records.append(payload)
        write_fp32_training_time_summary(fp32_records)
        return 0

    if sum(bool(flag) for flag in (args.woqq_only, args.vnq_only, args.vnq_best_only)) > 1:
        raise ValueError('--woqq_only, --vnq_only, and --vnq_best_only cannot be used together')

    if args.vnq_tuning:
        for model_arch in model_archs:
            base_arch_args = argparse.Namespace(**{**vars(args), 'model_arch': model_arch, 'skip_fp32': True})
            for eq in equations:
                arch_args = apply_arch_equation_profile(base_arch_args, eq)
                run_vnq_tuning(eq, arch_args)
        return 0

    if args.woqq_only:
        for model_arch in model_archs:
            base_arch_args = argparse.Namespace(**{**vars(args), 'model_arch': model_arch, 'skip_fp32': True})
            for eq in equations:
                arch_args = apply_arch_equation_profile(base_arch_args, eq)
                run_woqq_only(eq, arch_args)
        write_scoped_summaries(equations=equations, model_archs=model_archs)
        write_best(equations=equations, model_archs=model_archs)
        return 0

    if args.vnq_only:
        for model_arch in model_archs:
            base_arch_args = argparse.Namespace(**{**vars(args), 'model_arch': model_arch, 'skip_fp32': True})
            for eq in equations:
                arch_args = apply_arch_equation_profile(base_arch_args, eq)
                run_vnq_only(eq, arch_args)
        write_scoped_summaries(equations=equations, model_archs=model_archs)
        write_best(equations=equations, model_archs=model_archs)
        return 0

    if args.vnq_best_only:
        for model_arch in model_archs:
            base_arch_args = argparse.Namespace(**{**vars(args), 'model_arch': model_arch, 'skip_fp32': True})
            for eq in equations:
                arch_args = apply_arch_equation_profile(base_arch_args, eq)
                run_vnq_best_only(eq, arch_args)
        write_scoped_summaries(equations=equations, model_archs=model_archs)
        write_best(equations=equations, model_archs=model_archs)
        return 0

    for model_arch in model_archs:
        base_arch_args = argparse.Namespace(**{**vars(args), 'model_arch': model_arch})
        for eq in equations:
            arch_args = apply_arch_equation_profile(base_arch_args, eq)
            prefix = arch_prefix(eq, model_arch)
            if arch_args.skip_baseline and not arch_args.skip_sweep and not (OUT_DIR / f'{prefix}_baseline_w4a8.json').exists():
                raise FileNotFoundError(f'Missing baseline for {eq}/{model_arch}')
            if arch_args.skip_baseline and not arch_args.skip_sweep and not (OUT_DIR / f'{prefix}_baseline_w4a32.json').exists():
                raise FileNotFoundError(f'Missing W4A32 baseline for {eq}/{model_arch}')
            if not arch_args.skip_baseline:
                run_equation(eq, argparse.Namespace(**{**vars(arch_args), 'skip_sweep': True}))
            if not arch_args.skip_sweep:
                run_equation(eq, argparse.Namespace(**{**vars(arch_args), 'skip_fp32': True, 'skip_baseline': True}))
    write_scoped_summaries(equations=equations, model_archs=model_archs)
    write_best(equations=equations, model_archs=model_archs)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
