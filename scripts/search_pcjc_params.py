"""Run PCJC parameter sweeps for selected equation benchmarks.

This is an experiment driver only. It does not change any model, baseline, or
PCJC algorithm implementation.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / 'outputs' / 'pcjc_search'
CKPT_DIR = OUT_DIR / 'checkpoints'
LOG_DIR = OUT_DIR / 'logs'

ACCURACY_KEYS = ('mse_to_exact', 'rel_l2_to_exact')
PHYSICS_KEYS = (
    'pde_residual_mse',
    'max_abs_mass',
    'spectral_energy_error',
    'pcjc_allowed_mse',
    'pcjc_forbidden_mse',
    'pcjc_unstructured_mse',
)
PCJC_METHOD_PREFIXES = (
    'PCJC-PTQ',
    'PCJC+OutputCalib',
    'PCJC+Boundary',
    'PCJC+OutputCalib+Boundary',
)


@dataclass(frozen=True)
class Combo:
    name: str
    allowed: float
    forbidden: float
    perp: float
    boundary: float
    n_points: int = 192
    n_boundary: int = 96
    hutchinson: int = 8
    rank: int = 4
    sens_lambda: float = 0.5
    dir_lambda: float = 1.0
    alpha_grid: str = '0.50,0.60,0.70,0.80,0.90,1.00,1.10,1.20'
    max_spatial_order_extra: int = 1
    max_poly_degree: int = 2
    target_bits: float = 4.0


def common_combos() -> List[Combo]:
    return [
        Combo('legacy', 0.25, 1.0, 1.0, 0.1),
        Combo('fixed', 1.0, 2.0, 2.0, 1.0),
        Combo('low_allowed', 0.10, 2.0, 2.0, 0.5),
        Combo('forbidden_guard', 0.25, 4.0, 2.0, 0.5),
        Combo('perp_guard', 0.25, 2.0, 4.0, 0.5),
        Combo('strong_physics', 0.50, 4.0, 4.0, 1.0),
        Combo('boundary_guard', 0.25, 2.0, 2.0, 4.0),
        Combo('tight_alpha', 0.25, 3.0, 3.0, 1.0, sens_lambda=1.0, dir_lambda=2.0,
              alpha_grid='0.40,0.50,0.60,0.70,0.80,0.90,1.00'),
        Combo('more_samples', 0.25, 3.0, 3.0, 1.0, n_points=512, n_boundary=256,
              hutchinson=12, rank=6),
        Combo('high_rank', 0.25, 2.0, 2.0, 1.0, n_points=256, n_boundary=128,
              hutchinson=16, rank=8),
        Combo('low_direction', 0.25, 2.0, 2.0, 1.0, dir_lambda=0.25),
        Combo('no_direction', 0.25, 2.0, 2.0, 1.0, dir_lambda=0.0),
    ]


def equation_combos(equation: str) -> List[Combo]:
    if equation == 'burgers':
        return [
            Combo('burgers_original', 0.25, 1.0, 1.0, 0.1),
            Combo('burgers_low_allowed', 0.10, 1.0, 1.0, 0.1),
            Combo('burgers_forbidden2', 0.25, 2.0, 1.0, 0.1),
            Combo('burgers_perp2', 0.25, 1.0, 2.0, 0.1),
            Combo('burgers_balanced2', 0.25, 2.0, 2.0, 0.25),
            Combo('burgers_boundary1', 0.25, 2.0, 2.0, 1.0),
            Combo('burgers_tight_alpha', 0.25, 1.0, 1.0, 0.1, sens_lambda=1.0,
                  dir_lambda=2.0, alpha_grid='0.40,0.50,0.60,0.70,0.80,0.90,1.00'),
            Combo('burgers_high_rank', 0.25, 1.0, 1.0, 0.1, n_points=256,
                  n_boundary=128, hutchinson=16, rank=8),
            Combo('burgers_balanced2_45', 0.25, 2.0, 2.0, 0.25, target_bits=4.5),
            Combo('burgers_boundary1_45', 0.25, 2.0, 2.0, 1.0, target_bits=4.5),
        ]
    if equation == 'heat':
        return [
            Combo('heat_fixed', 1.0, 2.0, 2.0, 1.0),
            Combo('heat_low_allowed', 0.10, 3.0, 3.0, 1.0),
            Combo('heat_forbidden', 0.25, 6.0, 2.0, 1.0),
            Combo('heat_perp', 0.25, 2.0, 6.0, 1.0),
            Combo('heat_strong', 0.50, 4.0, 4.0, 1.0),
            Combo('heat_boundary', 0.25, 3.0, 3.0, 4.0),
            Combo('heat_tight_alpha', 0.25, 4.0, 4.0, 1.0, sens_lambda=1.0,
                  dir_lambda=2.0, alpha_grid='0.40,0.50,0.60,0.70,0.80,0.90,1.00'),
            Combo('heat_more_samples', 0.25, 4.0, 4.0, 1.0, n_points=512,
                  n_boundary=256, hutchinson=12, rank=6),
            Combo('heat_no_direction', 0.25, 4.0, 4.0, 1.0, dir_lambda=0.0),
            Combo('heat_low_allowed_45', 0.10, 3.0, 3.0, 1.0, target_bits=4.5),
            Combo('heat_low_allowed_50', 0.10, 3.0, 3.0, 1.0, target_bits=5.0),
            Combo('heat_fixed_45', 1.0, 2.0, 2.0, 1.0, target_bits=4.5),
            Combo('heat_fixed_50', 1.0, 2.0, 2.0, 1.0, target_bits=5.0),
            Combo('heat_fixed_60', 1.0, 2.0, 2.0, 1.0, target_bits=6.0),
            Combo('heat_low_allowed_60', 0.10, 3.0, 3.0, 1.0, target_bits=6.0),
            Combo('heat_low_allowed_80', 0.10, 3.0, 3.0, 1.0, target_bits=8.0),
        ]
    if equation == 'hjb':
        return [
            Combo('hjb_fixed', 1.0, 2.0, 2.0, 1.0),
            Combo('hjb_legacy', 0.25, 1.0, 1.0, 0.1),
            Combo('hjb_low_allowed', 0.10, 3.0, 3.0, 1.0),
            Combo('hjb_forbidden', 0.25, 6.0, 2.0, 1.0),
            Combo('hjb_perp', 0.25, 2.0, 6.0, 1.0),
            Combo('hjb_strong', 0.50, 4.0, 4.0, 1.0),
            Combo('hjb_boundary', 0.25, 3.0, 3.0, 4.0),
            Combo('hjb_tight_alpha', 0.25, 4.0, 4.0, 1.0, sens_lambda=1.0,
                  dir_lambda=2.0, alpha_grid='0.40,0.50,0.60,0.70,0.80,0.90,1.00'),
            Combo('hjb_more_samples', 0.25, 4.0, 4.0, 1.0, n_points=512,
                  n_boundary=256, hutchinson=12, rank=6),
            Combo('hjb_no_direction', 0.25, 4.0, 4.0, 1.0, dir_lambda=0.0),
            Combo('hjb_strong_45', 0.50, 4.0, 4.0, 1.0, target_bits=4.5),
            Combo('hjb_strong_50', 0.50, 4.0, 4.0, 1.0, target_bits=5.0),
            Combo('hjb_more_samples_45', 0.25, 4.0, 4.0, 1.0, n_points=512,
                  n_boundary=256, hutchinson=12, rank=6, target_bits=4.5),
            Combo('hjb_more_samples_50', 0.25, 4.0, 4.0, 1.0, n_points=512,
                  n_boundary=256, hutchinson=12, rank=6, target_bits=5.0),
            Combo('hjb_no_direction_45', 0.25, 4.0, 4.0, 1.0, dir_lambda=0.0, target_bits=4.5),
            Combo('hjb_no_direction_50', 0.25, 4.0, 4.0, 1.0, dir_lambda=0.0, target_bits=5.0),
            Combo('hjb_strong_60', 0.50, 4.0, 4.0, 1.0, target_bits=6.0),
            Combo('hjb_no_direction_60', 0.25, 4.0, 4.0, 1.0, dir_lambda=0.0, target_bits=6.0),
            Combo('hjb_no_direction_80', 0.25, 4.0, 4.0, 1.0, dir_lambda=0.0, target_bits=8.0),
        ]
    return common_combos()


def run_command(cmd: Sequence[str], log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print('RUN', ' '.join(cmd), flush=True)
    with log_path.open('w', encoding='utf-8') as log:
        proc = subprocess.run(
            list(cmd),
            cwd=ROOT,
            stdout=log,
            stderr=subprocess.STDOUT,
            text=True,
        )
    if proc.returncode != 0:
        print(log_path.read_text(encoding='utf-8', errors='replace')[-5000:])
        raise RuntimeError(f'Command failed with exit code {proc.returncode}: {log_path}')


def base_args(equation: str, output_json: Path, methods: str) -> List[str]:
    return [
        sys.executable,
        '-B',
        'main.py',
        '--config', 'configs/default.json',
        '--device', 'cuda',
        '--equation', equation,
        '--methods', methods,
        '--checkpoint', str(CKPT_DIR / f'{equation}_fp32.pt'),
        '--pde_qat_checkpoint', str(CKPT_DIR / f'{equation}_pde_qat_w4a8.pt'),
        '--tc_qat_checkpoint', str(CKPT_DIR / f'{equation}_tc_unused.pt'),
        '--output_json', str(output_json),
        '--pde_qat_steps', '500',
        '--pde_qat_lr', '1e-4',
        '--target_avg_bits', '4.0',
        '--timing_warmup', '0',
        '--timing_repeats', '1',
        '--no_quantize_first_layer',
        '--no_quantize_last_layer',
    ]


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
        '--target_avg_bits', str(combo.target_bits),
    ]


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
    for key in PHYSICS_KEYS:
        ratio = metric_ratio(candidate, pde_qat, key)
        if ratio < 1.0:
            physics_wins += 1
        physics_score += weights[key] * math.log(max(ratio, 1e-20))

    mse_ratio = metric_ratio(candidate, pde_qat, 'mse_to_exact')
    rel_ratio = metric_ratio(candidate, pde_qat, 'rel_l2_to_exact')
    fp32_mse_ratio = metric_ratio(candidate, fp32, 'mse_to_exact')
    fp32_rel_ratio = metric_ratio(candidate, fp32, 'rel_l2_to_exact')
    accuracy_penalty = 0.0
    accuracy_penalty += 6.0 * max(0.0, math.log(mse_ratio / 2.0))
    accuracy_penalty += 6.0 * max(0.0, math.log(rel_ratio / 1.5))
    accuracy_gate = float(mse_ratio <= 2.0 and rel_ratio <= 1.5)
    total_score = physics_score + accuracy_penalty
    return {
        'score': total_score,
        'physics_score': physics_score,
        'accuracy_penalty': accuracy_penalty,
        'physics_wins': float(physics_wins),
        'accuracy_gate': accuracy_gate,
        'mse_ratio_vs_pdeqat': mse_ratio,
        'rel_ratio_vs_pdeqat': rel_ratio,
        'mse_ratio_vs_fp32': fp32_mse_ratio,
        'rel_ratio_vs_fp32': fp32_rel_ratio,
    }


def find_method(metrics: Dict[str, Dict[str, float]], prefix: str) -> str:
    for name in metrics:
        if name.startswith(prefix):
            return name
    raise KeyError(prefix)


def collect_rows(equation: str, combo: Combo, result_path: Path) -> List[Dict[str, object]]:
    data = json.loads(result_path.read_text(encoding='utf-8'))
    metrics = data['metrics']
    fp32 = metrics['FP32']
    pde_name = find_method(metrics, 'PDE-QAT')
    pde_qat = metrics[pde_name]
    rows: List[Dict[str, object]] = []
    for method, vals in metrics.items():
        if not method.startswith(PCJC_METHOD_PREFIXES):
            continue
        scores = score_candidate(vals, fp32, pde_qat)
        row: Dict[str, object] = {
            'equation': equation,
            'combo': combo.name,
            'method': method,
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
            'target_bits': combo.target_bits,
        }
        for key, value in scores.items():
            row[key] = value
        for key in ACCURACY_KEYS + PHYSICS_KEYS:
            row[key] = vals.get(key, math.nan)
            row[f'pdeqat_{key}'] = pde_qat.get(key, math.nan)
            row[f'fp32_{key}'] = fp32.get(key, math.nan)
            row[f'ratio_{key}'] = metric_ratio(vals, pde_qat, key)
        rows.append(row)
    return rows


def write_rows(rows: Iterable[Dict[str, object]], path: Path) -> None:
    rows = list(rows)
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: List[str] = []
    seen = set()
    for row in rows:
        for key in row.keys():
            if key not in seen:
                fieldnames.append(key)
                seen.add(key)
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument('--equations', type=str, default='burgers,heat,hjb')
    parser.add_argument('--skip_baseline', action='store_true')
    parser.add_argument('--skip_sweep', action='store_true')
    parser.add_argument('--limit_combos', type=int, default=0)
    parser.add_argument('--combo_names', type=str, default='')
    parser.add_argument('--start_index', type=int, default=0)
    parser.add_argument('--end_index', type=int, default=0)
    args = parser.parse_args(argv)

    equations = [x.strip() for x in args.equations.split(',') if x.strip()]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    summary_json = OUT_DIR / 'summary.json'
    if summary_json.exists():
        all_rows: List[Dict[str, object]] = json.loads(summary_json.read_text(encoding='utf-8'))
    else:
        all_rows = []
    for equation in equations:
        baseline_json = OUT_DIR / f'{equation}_baseline.json'
        if not args.skip_baseline:
            cmd = base_args(equation, baseline_json, 'fp32,pde_qat')
            cmd += ['--force_train', '--force_pde_qat_train']
            run_command(cmd, LOG_DIR / f'{equation}_baseline.log')

        combos = equation_combos(equation)
        if args.combo_names.strip():
            wanted = {x.strip() for x in args.combo_names.split(',') if x.strip()}
            combos = [c for c in combos if c.name in wanted]
        if args.start_index or args.end_index:
            start = max(0, int(args.start_index))
            end = int(args.end_index) if int(args.end_index) > 0 else len(combos)
            combos = combos[start:end]
        if args.limit_combos and args.limit_combos > 0:
            combos = combos[: args.limit_combos]
        if args.skip_sweep:
            continue

        for combo in combos:
            result_json = OUT_DIR / f'{equation}_{combo.name}.json'
            cmd = base_args(
                equation,
                result_json,
                'fp32,pde_qat,pcjc,pcjc_output,pcjc_boundary,pcjc_boundary_output',
            )
            cmd += combo_args(combo)
            run_command(cmd, LOG_DIR / f'{equation}_{combo.name}.log')
            rows = collect_rows(equation, combo, result_json)
            all_rows = [
                r for r in all_rows
                if not (r.get('equation') == equation and r.get('combo') == combo.name)
            ]
            all_rows.extend(rows)
            write_rows(all_rows, OUT_DIR / 'summary.csv')
            summary_json.write_text(json.dumps(all_rows, indent=2), encoding='utf-8')

    if all_rows:
        feasible = [r for r in all_rows if float(r['accuracy_gate']) >= 1.0]
        ranked = sorted(feasible or all_rows, key=lambda r: (float(r['score']), -float(r['physics_wins'])))
        (OUT_DIR / 'best.json').write_text(json.dumps(ranked[:20], indent=2), encoding='utf-8')
        print('Top candidates:')
        for row in ranked[:10]:
            print(
                row['equation'],
                row['combo'],
                row['method'],
                'score=', f"{float(row['score']):.3f}",
                'wins=', int(float(row['physics_wins'])),
                'mse_ratio=', f"{float(row['mse_ratio_vs_pdeqat']):.3f}",
                'rel_ratio=', f"{float(row['rel_ratio_vs_pdeqat']):.3f}",
            )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
