"""Switchable fake-quantization wrappers for Poseidon-L modules."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from ..runtime.hard_weight import clear_hard_weight, set_hard_weight
from torch import nn

from ..quantization import ste_round


SUPPORTED_QUANT_MODULES = (nn.Linear, nn.Conv2d, nn.ConvTranspose2d)


def fake_quant_symmetric_tensor(x: torch.Tensor, alpha: torch.Tensor, bits: int) -> torch.Tensor:
    if int(bits) >= 32:
        return x
    qmax = 2 ** (int(bits) - 1) - 1
    qmin = -qmax - 1
    alpha = alpha.to(device=x.device, dtype=x.dtype).clamp_min(1e-8)
    scale = alpha / max(1, qmax)
    x_clip = torch.clamp(x, -alpha, alpha)
    q = ste_round(x_clip / scale)
    q = torch.clamp(q, qmin, qmax)
    return q * scale


def _move_channel_to_front(w: torch.Tensor, channel_dim: int) -> torch.Tensor:
    return w if channel_dim == 0 else torch.movedim(w, channel_dim, 0)


def _move_channel_back(w: torch.Tensor, channel_dim: int) -> torch.Tensor:
    return w if channel_dim == 0 else torch.movedim(w, 0, channel_dim)


def fake_quant_symmetric_channelwise(
    w: torch.Tensor,
    alpha: torch.Tensor,
    bits_per_channel: torch.Tensor,
    channel_dim: int,
) -> torch.Tensor:
    if w.numel() == 0:
        return w
    wf = _move_channel_to_front(w, channel_dim)
    original_shape = wf.shape
    rows = wf.reshape(wf.shape[0], -1)
    bits = bits_per_channel.to(device=w.device, dtype=torch.long).view(-1, 1)
    if bits.shape[0] != rows.shape[0]:
        raise ValueError("bits_per_channel length mismatch")
    mask = bits < 32
    if not bool(mask.any().item()):
        return w
    alpha_v = alpha.to(device=w.device, dtype=w.dtype).view(-1, 1).clamp_min(1e-8)
    bits_f = bits.to(dtype=w.dtype)
    qmax = (torch.pow(torch.tensor(2.0, device=w.device, dtype=w.dtype), bits_f - 1.0) - 1.0).clamp_min(1.0)
    qmin = -qmax - 1.0
    scale = alpha_v / qmax
    clipped = torch.minimum(torch.maximum(rows, -alpha_v), alpha_v)
    q = ste_round(clipped / scale)
    q = torch.minimum(torch.maximum(q, qmin), qmax)
    q_rows = torch.where(mask, q * scale, rows)
    q_w = q_rows.reshape(original_shape)
    return _move_channel_back(q_w, channel_dim)


@dataclass
class QuantLayerInfo:
    name: str
    module_type: str
    weight_shape: Tuple[int, ...]
    channels: int
    parameters: int


class SwitchableQuantWrapper(nn.Module):
    """Wrap a Linear/Conv module without copying its FP weights."""

    def __init__(self, module: nn.Module, qualified_name: str):
        super().__init__()
        if not isinstance(module, SUPPORTED_QUANT_MODULES):
            raise TypeError(type(module))
        self.module = module
        self.qualified_name = qualified_name
        self.enabled = False
        self.activation_enabled = False
        self.activation_bits = 32
        channel_dim = 1 if isinstance(module, nn.ConvTranspose2d) else 0
        self.channel_dim = int(channel_dim)
        channels = int(module.weight.shape[channel_dim])
        self.register_buffer("bits_per_channel", torch.full((channels,), 32, dtype=torch.long, device=module.weight.device))
        init_alpha = _move_channel_to_front(module.weight.detach(), channel_dim).reshape(channels, -1).abs().amax(dim=1).clamp_min(1e-6)
        self.log_alpha = nn.Parameter(torch.log(init_alpha.float()), requires_grad=False)
        self.act_log_alpha = nn.Parameter(
            torch.zeros((), device=module.weight.device, dtype=torch.float32),
            requires_grad=False,
        )
        self.register_buffer("hard_weight", None)

    @property
    def weight(self) -> torch.nn.Parameter:
        return self.module.weight

    @property
    def bias(self) -> Optional[torch.nn.Parameter]:
        return self.module.bias

    def channels(self) -> int:
        return int(self.bits_per_channel.numel())

    def alpha(self) -> torch.Tensor:
        return torch.exp(self.log_alpha)

    def activation_alpha(self) -> torch.Tensor:
        return torch.exp(self.act_log_alpha).clamp_min(1e-8)

    def set_uniform_bits(self, bits: int) -> None:
        clear_hard_weight(self)
        self.bits_per_channel.fill_(int(bits))

    def set_channel_bits(self, bits: Sequence[int]) -> None:
        if len(bits) != self.channels():
            raise ValueError(f"{self.qualified_name}: expected {self.channels()} bits, got {len(bits)}")
        clear_hard_weight(self)
        self.bits_per_channel.copy_(torch.tensor([int(b) for b in bits], dtype=torch.long, device=self.bits_per_channel.device))

    def set_alpha(self, alpha: torch.Tensor) -> None:
        if alpha.numel() != self.channels():
            raise ValueError(f"{self.qualified_name}: alpha length mismatch")
        with torch.no_grad():
            clear_hard_weight(self)
            self.log_alpha.copy_(torch.log(alpha.detach().float().clamp_min(1e-6)).to(self.log_alpha.device))

    def set_activation_bits(self, bits: int) -> None:
        self.activation_bits = int(bits)
        self.activation_enabled = int(bits) < 32

    def calibrate_activation_alpha(self, x: torch.Tensor) -> None:
        if self.activation_bits >= 32:
            return
        alpha = x.detach().abs().amax().float().clamp_min(1e-6)
        with torch.no_grad():
            self.act_log_alpha.copy_(torch.log(alpha).to(self.act_log_alpha.device))

    def quantized_weight(self) -> torch.Tensor:
        if not self.enabled:
            return self.module.weight
        if self.hard_weight is not None:
            return self.hard_weight
        return fake_quant_symmetric_channelwise(
            self.module.weight,
            self.alpha(),
            self.bits_per_channel,
            self.channel_dim,
        )

    def materialize_hard_weight(self) -> None:
        reference = fake_quant_symmetric_channelwise(
            self.module.weight,
            self.alpha(),
            self.bits_per_channel,
            self.channel_dim,
        )
        set_hard_weight(self, reference)

    def clear_materialized_weight(self) -> None:
        clear_hard_weight(self)

    def quantized_input(self, x: torch.Tensor) -> torch.Tensor:
        if not self.enabled or not self.activation_enabled or self.activation_bits >= 32:
            return x
        return fake_quant_symmetric_tensor(x, self.activation_alpha(), self.activation_bits)

    def alpha_regularization(self) -> torch.Tensor:
        regs = [torch.log1p(self.alpha()).pow(2).mean()]
        if self.activation_enabled:
            regs.append(torch.log1p(self.activation_alpha()).pow(2).reshape(()))
        return torch.stack([r.reshape(()) for r in regs]).mean()

    def avg_bits(self) -> Tuple[int, int]:
        wf = _move_channel_to_front(self.module.weight, self.channel_dim)
        row_params = int(wf[0].numel()) if wf.shape[0] else 0
        used = int((self.bits_per_channel.to(torch.long) * row_params).sum().item())
        total = int(self.module.weight.numel())
        return used, total

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xq = self.quantized_input(x)
        wq = self.quantized_weight()
        if wq.device != xq.device:
            wq = wq.to(device=xq.device)
        bias = self.module.bias
        if bias is not None and bias.device != xq.device:
            bias = bias.to(device=xq.device)
        if isinstance(self.module, nn.Linear):
            return F.linear(xq, wq, bias)
        if isinstance(self.module, nn.Conv2d):
            return F.conv2d(
                xq,
                wq,
                bias,
                self.module.stride,
                self.module.padding,
                self.module.dilation,
                self.module.groups,
            )
        if isinstance(self.module, nn.ConvTranspose2d):
            return F.conv_transpose2d(
                xq,
                wq,
                bias,
                self.module.stride,
                self.module.padding,
                self.module.output_padding,
                self.module.groups,
                self.module.dilation,
            )
        raise TypeError(type(self.module))


def _scope_matches(name: str, scope: str) -> bool:
    key = str(scope).lower()
    if key in {"all", "*"}:
        return True
    if key == "recovery":
        return "recovery" in name
    if key in {"io", "embedding_recovery", "embed_recovery"}:
        return "embeddings" in name or "recovery" in name
    if key == "residual_recovery":
        return "residual_blocks" in name or "recovery" in name
    if key == "attention":
        return "attention" in name
    return any(part and part in name for part in key.split(","))


def install_switchable_quant_wrappers(
    model: nn.Module,
    scope: str = "recovery",
    quantize_first: bool = True,
    quantize_last: bool = True,
    max_layers: Optional[int] = None,
) -> List[QuantLayerInfo]:
    """Replace selected Linear/Conv modules with switchable wrappers in-place."""

    candidates: List[str] = []
    for name, module in model.named_modules():
        if isinstance(module, SUPPORTED_QUANT_MODULES) and _scope_matches(name, scope):
            candidates.append(name)
    if not quantize_first and candidates:
        candidates = candidates[1:]
    if not quantize_last and candidates:
        candidates = candidates[:-1]
    if max_layers is not None and int(max_layers) > 0:
        candidates = candidates[: int(max_layers)]
    candidate_set = set(candidates)

    infos: List[QuantLayerInfo] = []

    def visit(parent: nn.Module, prefix: str = "") -> None:
        for child_name, child in list(parent.named_children()):
            qname = f"{prefix}.{child_name}" if prefix else child_name
            if qname in candidate_set and isinstance(child, SUPPORTED_QUANT_MODULES):
                wrapper = SwitchableQuantWrapper(child, qname)
                setattr(parent, child_name, wrapper)
                infos.append(
                    QuantLayerInfo(
                        name=qname,
                        module_type=type(child).__name__,
                        weight_shape=tuple(int(x) for x in child.weight.shape),
                        channels=wrapper.channels(),
                        parameters=int(child.weight.numel()),
                    )
                )
            else:
                visit(child, qname)

    visit(model)
    return infos


def quant_wrappers(model: nn.Module) -> List[SwitchableQuantWrapper]:
    return [m for m in model.modules() if isinstance(m, SwitchableQuantWrapper)]


def set_quant_enabled(model: nn.Module, enabled: bool, activation_enabled: Optional[bool] = None) -> None:
    for w in quant_wrappers(model):
        w.enabled = bool(enabled)
        if activation_enabled is not None:
            w.activation_enabled = bool(activation_enabled) and w.activation_bits < 32


@contextmanager
def quantization_state(model: nn.Module, enabled: bool, activation_enabled: Optional[bool] = None) -> Iterator[None]:
    wrappers = quant_wrappers(model)
    old = [(w.enabled, w.activation_enabled) for w in wrappers]
    set_quant_enabled(model, enabled, activation_enabled)
    try:
        yield
    finally:
        for w, (old_enabled, old_act) in zip(wrappers, old):
            w.enabled = old_enabled
            w.activation_enabled = old_act


def set_uniform_bits(model: nn.Module, bits: int, activation_bits: int = 32) -> None:
    for w in quant_wrappers(model):
        w.set_uniform_bits(int(bits))
        w.set_activation_bits(int(activation_bits))


def _wrapper_has_weight_quant(wrapper: SwitchableQuantWrapper) -> bool:
    return bool((wrapper.bits_per_channel.to(torch.long) < 32).any().item())


def wrapper_has_quant(wrapper: SwitchableQuantWrapper) -> bool:
    return _wrapper_has_weight_quant(wrapper) or int(wrapper.activation_bits) < 32


def set_uniform_bits_for_scope(
    model: nn.Module,
    scope: str,
    bits: int,
    activation_bits: int = 32,
    inactive_bits: int = 32,
) -> int:
    """Set low-bit quantization only on wrappers matching ``scope``."""

    active = 0
    for w in quant_wrappers(model):
        if _scope_matches(w.qualified_name, scope):
            w.set_uniform_bits(int(bits))
            w.set_activation_bits(int(activation_bits))
            active += 1
        else:
            w.set_uniform_bits(int(inactive_bits))
            w.set_activation_bits(32)
    return active


def quant_params(model: nn.Module, include_activation: bool = False) -> List[nn.Parameter]:
    params: List[nn.Parameter] = []
    for w in quant_wrappers(model):
        if _wrapper_has_weight_quant(w):
            w.log_alpha.requires_grad_(True)
            params.append(w.log_alpha)
        else:
            w.log_alpha.requires_grad_(False)
        if include_activation and w.activation_bits < 32:
            w.act_log_alpha.requires_grad_(True)
            params.append(w.act_log_alpha)
        else:
            w.act_log_alpha.requires_grad_(False)
    return params


def freeze_quant_params(model: nn.Module) -> None:
    for w in quant_wrappers(model):
        w.log_alpha.requires_grad_(False)
        w.act_log_alpha.requires_grad_(False)


def alpha_regularization(model: nn.Module) -> torch.Tensor:
    wrappers = [w for w in quant_wrappers(model) if wrapper_has_quant(w)]
    if not wrappers:
        return torch.tensor(0.0, device=next(model.parameters()).device)
    return torch.stack([w.alpha_regularization() for w in wrappers]).mean()


def effective_avg_bits(model: nn.Module) -> float:
    used = 0
    total = 0
    for w in quant_wrappers(model):
        u, t = w.avg_bits()
        used += u
        total += t
    return float(used) / max(1, total)


def layer_infos(model: nn.Module) -> List[QuantLayerInfo]:
    infos = []
    for w in quant_wrappers(model):
        infos.append(
            QuantLayerInfo(
                name=w.qualified_name,
                module_type=type(w.module).__name__,
                weight_shape=tuple(int(x) for x in w.module.weight.shape),
                channels=w.channels(),
                parameters=int(w.module.weight.numel()),
            )
        )
    return infos


def linear_weight_params_with_names(model: nn.Module) -> List[Tuple[str, torch.nn.Parameter]]:
    out = []
    for w in quant_wrappers(model):
        out.append((f"{w.qualified_name}.weight", w.weight))
    return out
