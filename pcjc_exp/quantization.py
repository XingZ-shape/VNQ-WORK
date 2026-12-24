"""Uniform/channel-wise fake quantization modules and helpers."""

from ._common import *
from .runtime.hard_weight import clear_hard_weight, set_hard_weight

def ste_round(x: torch.Tensor) -> torch.Tensor:
    return (torch.round(x) - x).detach() + x


def fake_quant_symmetric_tensor(x: torch.Tensor, alpha: torch.Tensor, bits: int) -> torch.Tensor:
    if bits >= 32:
        return x
    qmax = 2 ** (bits - 1) - 1
    alpha = torch.clamp(alpha, min=torch.tensor(1e-8, device=x.device, dtype=x.dtype))
    scale = alpha / qmax
    x_clip = torch.clamp(x, -alpha, alpha)
    q = ste_round(x_clip / scale)
    return torch.clamp(q, -qmax, qmax) * scale


def fake_quant_symmetric_channelwise(w: torch.Tensor, alpha: torch.Tensor, bits_per_channel: torch.Tensor) -> torch.Tensor:
    """Vectorized per-output-channel symmetric fake quantization.

    This is mathematically equivalent to the previous row-by-row implementation:
        rows[c] = fake_quant_symmetric_tensor(w[c], alpha[c], bits[c])
    but it computes all output channels in one tensor program. Channels with
    bits >= 32 are passed through exactly as floating point weights.
    """
    if w.dim() != 2:
        raise ValueError(f'Expected a 2D weight matrix, got shape={tuple(w.shape)}')
    bits = bits_per_channel.to(device=w.device, dtype=torch.long).view(-1, 1)
    if bits.shape[0] != w.shape[0]:
        raise ValueError('bits_per_channel length mismatch')

    quant_mask = bits < 32
    if not bool(quant_mask.any().item()):
        return w

    alpha_v = alpha.to(device=w.device, dtype=w.dtype).view(-1, 1).clamp_min(1e-8)
    bits_f = bits.to(dtype=w.dtype)
    qmax = (torch.pow(torch.tensor(2.0, device=w.device, dtype=w.dtype), bits_f - 1.0) - 1.0).clamp_min(1.0)
    scale = alpha_v / qmax

    w_clip = torch.minimum(torch.maximum(w, -alpha_v), alpha_v)
    q = ste_round(w_clip / scale)
    q = torch.minimum(torch.maximum(q, -qmax), qmax)
    wq = q * scale
    return torch.where(quant_mask, wq, w)


def fake_quant_symmetric_channelwise_grid(w: torch.Tensor, alpha_grid_per_channel: torch.Tensor,
                                         bits_per_channel: torch.Tensor) -> torch.Tensor:
    """Vectorized fake quantization for alpha search.

    Args:
        w: [C, I] weight matrix.
        alpha_grid_per_channel: [C, G] candidate alphas for every channel.
        bits_per_channel: [C] bit-widths.

    Returns:
        Quantized weights with shape [C, G, I]. This exactly represents the
        previous nested loop over channel c and alpha-grid candidate g.
    """
    if w.dim() != 2 or alpha_grid_per_channel.dim() != 2:
        raise ValueError('Expected w=[C,I] and alpha_grid_per_channel=[C,G]')
    C, I = w.shape
    if alpha_grid_per_channel.shape[0] != C:
        raise ValueError('alpha_grid_per_channel channel dimension mismatch')

    bits = bits_per_channel.to(device=w.device, dtype=torch.long).view(C, 1, 1)
    quant_mask = bits < 32
    w_expanded = w[:, None, :]
    if not bool(quant_mask.any().item()):
        return w_expanded.expand(C, alpha_grid_per_channel.shape[1], I)

    alpha = alpha_grid_per_channel.to(device=w.device, dtype=w.dtype).clamp_min(1e-8).unsqueeze(-1)
    bits_f = bits.to(dtype=w.dtype)
    qmax = (torch.pow(torch.tensor(2.0, device=w.device, dtype=w.dtype), bits_f - 1.0) - 1.0).clamp_min(1.0)
    scale = alpha / qmax

    w_clip = torch.minimum(torch.maximum(w_expanded, -alpha), alpha)
    q = ste_round(w_clip / scale)
    q = torch.minimum(torch.maximum(q, -qmax), qmax)
    wq = q * scale
    return torch.where(quant_mask, wq, w_expanded)


class ChannelQuantLinear(nn.Module):
    def __init__(self, fp: nn.Linear, bits_per_channel: Sequence[int], init_alpha_per_channel: Optional[torch.Tensor] = None):
        super().__init__()
        out_features = fp.weight.shape[0]
        if len(bits_per_channel) != out_features:
            raise ValueError('bits_per_channel length mismatch')
        self.register_buffer('weight_fp', fp.weight.detach().clone())
        if fp.bias is not None:
            self.register_buffer('bias_fp', fp.bias.detach().clone())
        else:
            self.bias_fp = None
        self.register_buffer('bits_per_channel', torch.tensor([int(b) for b in bits_per_channel], dtype=torch.long))
        self.register_buffer('hard_weight', None)
        if init_alpha_per_channel is None:
            init_alpha = fp.weight.detach().abs().amax(dim=1).clamp_min(1e-6)
        else:
            init_alpha = init_alpha_per_channel.detach().clone().float().clamp_min(1e-6)
        self.log_alpha = nn.Parameter(torch.log(init_alpha))

    def alpha(self) -> torch.Tensor:
        return torch.exp(self.log_alpha)

    def quantized_weight(self) -> torch.Tensor:
        if self.hard_weight is not None:
            return self.hard_weight
        return fake_quant_symmetric_channelwise(self.weight_fp, self.alpha(), self.bits_per_channel)

    def materialize_hard_weight(self) -> None:
        reference = fake_quant_symmetric_channelwise(self.weight_fp, self.alpha(), self.bits_per_channel)
        set_hard_weight(self, reference)

    def clear_materialized_weight(self) -> None:
        clear_hard_weight(self)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.quantized_weight(), self.bias_fp)


class FrozenLinear(nn.Module):
    """Floating-point Linear layer used when a first/last layer is deliberately excluded from quantization."""
    def __init__(self, fp: nn.Linear):
        super().__init__()
        self.register_buffer('weight_fp', fp.weight.detach().clone())
        if fp.bias is not None:
            self.register_buffer('bias_fp', fp.bias.detach().clone())
        else:
            self.bias_fp = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight_fp, self.bias_fp)


def _model_net(model: nn.Module) -> nn.Module:
    if not hasattr(model, 'net'):
        raise TypeError(f'Expected a coordinate model with a .net module, got {type(model)}')
    return model.net


def _replace_linear_children(module: nn.Module, replace_fn: Callable[[nn.Linear, int], nn.Module],
                             idx: int = 0) -> int:
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Linear):
            setattr(module, name, replace_fn(child, idx))
            idx += 1
        else:
            idx = _replace_linear_children(child, replace_fn, idx)
    return idx


class ChannelQuantMLP(nn.Module):
    def __init__(self, fp_model: nn.Module, bits_by_layer: Sequence[Sequence[int]],
                 alpha_by_layer: Optional[Sequence[torch.Tensor]] = None,
                 quantize_first: bool = True, quantize_last: bool = True):
        super().__init__()
        linear_layers = get_fp_linear_layers(fp_model)
        if len(bits_by_layer) != len(linear_layers):
            raise ValueError('bits_by_layer length mismatch')
        self.quantize_first = bool(quantize_first)
        self.quantize_last = bool(quantize_last)
        self.n_linear = len(linear_layers)
        self.net = copy.deepcopy(_model_net(fp_model))

        def replace(layer: nn.Linear, idx: int) -> nn.Module:
            should_quantize = True
            if idx == 0 and not self.quantize_first:
                should_quantize = False
            if idx == self.n_linear - 1 and not self.quantize_last:
                should_quantize = False
            if should_quantize:
                init_alpha = None if alpha_by_layer is None else alpha_by_layer[idx]
                return ChannelQuantLinear(layer, bits_by_layer[idx], init_alpha)
            return FrozenLinear(layer)

        replaced = _replace_linear_children(self.net, replace)
        if replaced != self.n_linear:
            raise RuntimeError('Linear replacement count mismatch')

    def forward(self, xt: torch.Tensor) -> torch.Tensor:
        return self.net(xt)

    def quant_layers(self) -> List[ChannelQuantLinear]:
        return [m for m in self.modules() if isinstance(m, ChannelQuantLinear)]

    def quant_params(self) -> List[nn.Parameter]:
        return [m.log_alpha for m in self.quant_layers()]

    def set_quant_trainable(self, trainable: bool) -> None:
        if trainable:
            for layer in self.quant_layers():
                layer.clear_materialized_weight()
        for name, p in self.named_parameters():
            p.requires_grad_(trainable and ('log_alpha' in name))
        if not trainable:
            self.materialize_hard_weights()

    def materialize_hard_weights(self) -> None:
        for layer in self.quant_layers():
            layer.materialize_hard_weight()

    def alpha_regularization(self) -> torch.Tensor:
        return torch.stack([torch.log1p(m.alpha()).pow(2).mean() for m in self.quant_layers()]).mean()

    def avg_bits(self) -> float:
        """Effective average weight bits over all Linear weights; unquantized layers count as 32-bit."""
        total_bits = 0
        total_params = 0
        for layer in self.modules():
            if isinstance(layer, ChannelQuantLinear):
                w = layer.weight_fp
                bits = layer.bits_per_channel.to(w.device)
                total_bits += int((bits * w.shape[1]).sum().item())
                total_params += w.numel()
            elif isinstance(layer, FrozenLinear):
                w = layer.weight_fp
                total_bits += int(32 * w.numel())
                total_params += w.numel()
        return total_bits / max(1, total_params)

    def first_last_policy(self) -> Dict[str, float]:
        return {
            'first_layer_quantized': float(self.quantize_first),
            'last_layer_quantized': float(self.quantize_last),
            'effective_avg_weight_bits': float(self.avg_bits()),
        }


def get_fp_linear_layers(model: nn.Module) -> List[nn.Linear]:
    return [m for m in _model_net(model).modules() if isinstance(m, nn.Linear)]


def make_uniform_channel_quant_model(fp_model: nn.Module, bits: int, device: torch.device,
                                     quantize_first: bool = True, quantize_last: bool = True) -> ChannelQuantMLP:
    bits_by_layer = [[int(bits)] * layer.weight.shape[0] for layer in get_fp_linear_layers(fp_model)]
    q = ChannelQuantMLP(fp_model, bits_by_layer=bits_by_layer,
                        quantize_first=quantize_first, quantize_last=quantize_last).to(device)
    q.set_quant_trainable(False)
    q.eval()
    return q
