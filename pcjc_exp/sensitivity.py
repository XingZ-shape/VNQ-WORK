"""Sensitivity and low-rank direction estimation for channel-wise PTQ."""

from ._common import *
from .models import MLP
from .utils import freeze_module, unfreeze_module

@dataclass
class DirectionInfo:
    directions: torch.Tensor
    singular_values: torch.Tensor


def linear_weight_params_with_names(model: nn.Module) -> List[Tuple[str, torch.nn.Parameter]]:
    out = []
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            out.append((f'{name}.weight', module.weight))
    return out


@torch.enable_grad()
def estimate_channel_sensitivity_and_directions(fp_model: MLP, signal_fn: Callable[[], torch.Tensor],
                                                hutchinson_samples: int, lowrank_rank: int,
                                                normalize_channel_sens: bool = True,
                                                reuse_signal_graph: bool = False) -> Dict[str, object]:
    """Generic estimator from any differentiable structure/signature vector."""
    fp_model.eval()
    unfreeze_module(fp_model)
    params = linear_weight_params_with_names(fp_model)
    layer_names = [n for n, _ in params]
    weight_params = [p for _, p in params]
    device = weight_params[0].device
    channel_accum = [torch.zeros(p.shape[0], device=device) for p in weight_params]
    grad_bank: List[List[torch.Tensor]] = [[] for _ in weight_params]

    shared_signal = signal_fn() if reuse_signal_graph else None
    for k in range(hutchinson_samples):
        fp_model.zero_grad(set_to_none=True)
        sig_vec = shared_signal if shared_signal is not None else signal_fn()
        v = torch.randint_like(sig_vec, low=0, high=2, dtype=torch.int64).float().mul_(2.0).sub_(1.0)
        scalar = torch.dot(sig_vec, v)
        grads = torch.autograd.grad(
            scalar,
            weight_params,
            retain_graph=bool(reuse_signal_graph and k + 1 < hutchinson_samples),
            create_graph=False,
            allow_unused=False,
        )
        for i, g in enumerate(grads):
            gd = g.detach()
            channel_accum[i] += gd.pow(2).sum(dim=1) / max(1, gd.shape[1])
            grad_bank[i].append(gd.reshape(-1).detach().cpu())
        print(f'[Sensitivity] probe {k+1}/{hutchinson_samples}, signature_dim={sig_vec.numel()}')

    channel_sens: List[torch.Tensor] = []
    direction_infos: List[DirectionInfo] = []
    for i, p in enumerate(weight_params):
        sens = channel_accum[i] / max(1, hutchinson_samples)
        if normalize_channel_sens:
            sens = sens / sens.mean().clamp_min(1e-12)
        channel_sens.append(sens.detach().cpu())

        G = torch.stack(grad_bank[i], dim=0)
        rank = min(lowrank_rank, G.shape[0], G.shape[1])
        if rank <= 0:
            dirs = torch.empty(0, *p.shape)
            sig = torch.empty(0)
        else:
            try:
                _, sig_all, vh = torch.linalg.svd(G, full_matrices=False)
            except RuntimeError:
                _, sig_all, vh = torch.linalg.svd(G.cpu(), full_matrices=False)
            dirs = vh[:rank].reshape(rank, *p.shape).contiguous().cpu()
            sig = sig_all[:rank].contiguous().cpu()
            flat = dirs.reshape(rank, -1)
            flat = flat / flat.norm(dim=1, keepdim=True).clamp_min(1e-12)
            dirs = flat.reshape(rank, *p.shape).contiguous()
        direction_infos.append(DirectionInfo(directions=dirs, singular_values=sig))

    freeze_module(fp_model)
    return {'layer_names': layer_names, 'channel_sensitivity': channel_sens, 'direction_infos': direction_infos}
