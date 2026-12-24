"""Train Poisson FP32 to empirical convergence and save the best checkpoint."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
OUT_DIR = ROOT / 'outputs' / 'poisson_converged'
CKPT = OUT_DIR / 'fp32_poisson_converged.pt'
LOG_JSON = OUT_DIR / 'fp32_poisson_convergence.json'

from pcjc_exp.models import MLP
from pcjc_exp.physics import create_physics


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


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


def train() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    set_seed(7)
    physics = create_physics('poisson')
    model = MLP(width=96, depth=5, input_dim=physics.input_dim, output_dim=physics.output_dim).to(device)
    val = fixed_validation_sets(physics, device)

    stages: List[Tuple[int, float]] = [
        (20000, 1.0e-3),
        (10000, 3.0e-4),
        (10000, 1.0e-4),
        (5000, 3.0e-5),
    ]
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
        model.train()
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
                    f"[Poisson FP32] step={global_step:05d} lr={lr:.1e} "
                    f"val_total={metrics['val_total_default_loss']:.3e} "
                    f"mse={metrics['val_mse']:.3e} rel={metrics['val_rel_l2']:.3e} "
                    f"pde={metrics['val_pde_mse']:.3e} bc={metrics['val_bc']:.3e}",
                    flush=True,
                )
                if metrics['val_total_default_loss'] < best_total:
                    best_total = metrics['val_total_default_loss']
                    torch.save(model.state_dict(), CKPT)

    final_metrics = validation_metrics(model, physics, val)
    best_state = torch.load(CKPT, map_location=device)
    model.load_state_dict(best_state)
    best_metrics = validation_metrics(model, physics, val)
    payload = {
        'checkpoint': str(CKPT),
        'device': str(device),
        'stages': [{'steps': s, 'lr': lr} for s, lr in stages],
        'batch': batch,
        'pde_w': pde_w,
        'bc_w': bc_w,
        'eval_every': eval_every,
        'history': history,
        'final_metrics': final_metrics,
        'best_metrics': best_metrics,
    }
    LOG_JSON.write_text(json.dumps(payload, indent=2), encoding='utf-8')
    print(f"Saved best checkpoint: {CKPT}")
    print(f"Saved convergence log: {LOG_JSON}")


if __name__ == '__main__':
    train()
