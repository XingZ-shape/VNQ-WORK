"""Low-LR continuation check for the converged Poisson FP32 checkpoint."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pcjc_exp.models import MLP
from pcjc_exp.physics import create_physics

OUT_DIR = ROOT / 'outputs' / 'poisson_converged'
CKPT = OUT_DIR / 'fp32_poisson_converged.pt'
LOG_JSON = OUT_DIR / 'fp32_poisson_convergence.json'


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def fixed_validation_sets(physics, device: torch.device):
    set_seed(12345)
    return {
        'interior_loss': physics.sample_interior(4096, device),
        'interior_pde': physics.sample_interior(8192, device),
        'boundary': physics.sample_boundary_times(2048, device),
    }


@torch.enable_grad()
def validation_metrics(model, physics, val):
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


def main() -> None:
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    set_seed(777)
    physics = create_physics('poisson')
    model = MLP(width=96, depth=5, input_dim=physics.input_dim, output_dim=physics.output_dim).to(device)
    model.load_state_dict(torch.load(CKPT, map_location=device))
    val = fixed_validation_sets(physics, device)
    payload = json.loads(LOG_JSON.read_text(encoding='utf-8'))
    history = payload.setdefault('continuation_history', [])
    best = validation_metrics(model, physics, val)
    best_total = best['val_total_default_loss']
    print(f"[Continue] start total={best_total:.3e} mse={best['val_mse']:.3e} pde={best['val_pde_mse']:.3e}")

    opt = torch.optim.Adam(model.parameters(), lr=1.0e-5)
    batch = 1024
    for step in range(1, 10001):
        xt = physics.sample_interior(batch, device)
        u_true = physics.exact_solution(xt)
        u_pred = model(xt)
        loss_data = F.mse_loss(u_pred, u_true)
        loss_pde = physics.pde_residual(model, xt).pow(2).mean()
        loss_bc = physics.periodic_boundary_error(model, physics.sample_boundary_times(max(8, batch // 4), device))
        loss = loss_data + 0.1 * loss_pde + 0.1 * loss_bc
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 2500 == 0:
            metrics = validation_metrics(model, physics, val)
            metrics.update({'continuation_step': float(step), 'lr': 1.0e-5})
            history.append(metrics)
            print(
                f"[Continue] step={step:05d} total={metrics['val_total_default_loss']:.3e} "
                f"mse={metrics['val_mse']:.3e} pde={metrics['val_pde_mse']:.3e}",
                flush=True,
            )
            if metrics['val_total_default_loss'] < best_total:
                best_total = metrics['val_total_default_loss']
                torch.save(model.state_dict(), CKPT)
                payload['best_metrics_after_continuation'] = metrics

    LOG_JSON.write_text(json.dumps(payload, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
