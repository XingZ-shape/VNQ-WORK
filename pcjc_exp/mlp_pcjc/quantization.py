"""Frozen-weight adaptive-rounding quantizer for coordinate-model PCJC v2.

This module is deliberately PTQ-only: the teacher is never attached as a
trainable submodule and its weights/biases are copied into immutable buffers.
"""

from __future__ import annotations

import copy
import hashlib
from contextlib import contextmanager
from typing import List, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from pcjc_exp.runtime.hard_weight import clear_hard_weight, set_hard_weight


def teacher_fingerprint(model: nn.Module) -> str:
    """Return a stable SHA-256 digest of all ordered teacher parameters."""
    digest = hashlib.sha256()
    for name, parameter in model.named_parameters():
        tensor = parameter.detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(str(tuple(tensor.shape)).encode("ascii"))
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


class MLPPCJCV2QuantLinear(nn.Module):
    """Per-output-channel clipping plus AdaRound-style weight decisions."""

    def __init__(
        self,
        fp: nn.Linear,
        bits_per_channel: Sequence[int],
        init_alpha_per_channel: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        out_features = fp.weight.shape[0]
        if len(bits_per_channel) != out_features:
            raise ValueError("bits_per_channel length mismatch")
        self.register_buffer("weight_fp", fp.weight.detach().clone())
        if fp.bias is None:
            self.bias_fp = None
        else:
            self.register_buffer("bias_fp", fp.bias.detach().clone())
        self.register_buffer(
            "bits_per_channel",
            torch.tensor([int(bits) for bits in bits_per_channel], dtype=torch.long),
        )
        if init_alpha_per_channel is None:
            init_alpha = fp.weight.detach().abs().amax(dim=1).clamp_min(1e-6)
        else:
            init_alpha = init_alpha_per_channel.detach().clone().to(fp.weight).clamp_min(1e-6)
        self.log_alpha = nn.Parameter(init_alpha.log())

        with torch.no_grad():
            scaled, _ = self._scaled_weight(init_alpha)
            fraction = (scaled - scaled.floor()).clamp(1e-4, 1.0 - 1e-4)
            logits = torch.logit(fraction)
        self.rounding_logits = nn.Parameter(logits)
        self.register_buffer("hard_round_up", torch.zeros_like(fp.weight, dtype=torch.bool))
        self.register_buffer("hard_weight", None)
        self.is_hardened = False

    def alpha(self) -> torch.Tensor:
        return self.log_alpha.exp().clamp_min(1e-8)

    def _scaled_weight(self, alpha: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        bits = self.bits_per_channel.to(self.weight_fp.device).view(-1, 1)
        qmax = (2.0 ** (bits.to(self.weight_fp.dtype) - 1.0) - 1.0).clamp_min(1.0)
        alpha_v = alpha.to(self.weight_fp).view(-1, 1).clamp_min(1e-8)
        scale = alpha_v / qmax
        clipped = self.weight_fp.clamp(min=-alpha_v, max=alpha_v)
        return clipped / scale, scale

    def quantized_weight(self) -> torch.Tensor:
        if self.hard_weight is not None:
            return self.hard_weight
        bits = self.bits_per_channel.to(self.weight_fp.device).view(-1, 1)
        quant_mask = bits < 32
        if not bool(quant_mask.any().item()):
            return self.weight_fp
        scaled, scale = self._scaled_weight(self.alpha())
        floor = scaled.floor()
        if self.is_hardened:
            rounded = floor + self.hard_round_up.to(scaled.dtype)
        else:
            rounded = floor + self.rounding_logits.sigmoid()
        qmax = (2.0 ** (bits.to(self.weight_fp.dtype) - 1.0) - 1.0).clamp_min(1.0)
        quantized = rounded.clamp(min=-qmax, max=qmax) * scale
        return torch.where(quant_mask, quantized, self.weight_fp)

    def harden(self) -> None:
        if not self.is_hardened:
            with torch.no_grad():
                self.hard_round_up.copy_(self.rounding_logits >= 0)
                self.is_hardened = True
                reference = self.quantized_weight()
                set_hard_weight(self, reference)
            self.rounding_logits.requires_grad_(False)
            self.log_alpha.requires_grad_(False)

    def enable_soft_rounding(self) -> None:
        if self.is_hardened:
            raise RuntimeError("Cannot enable soft rounding after the quantizer is hardened")
        self.rounding_logits.requires_grad_(True)
        self.log_alpha.requires_grad_(True)
        clear_hard_weight(self)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return F.linear(inputs, self.quantized_weight(), self.bias_fp)


class MLPPCJCV2QuantModel(nn.Module):
    """Coordinate-model replica whose only trainable state belongs to PTQ."""

    def __init__(
        self,
        teacher: nn.Module,
        bits_by_layer: Sequence[Sequence[int]],
        alpha_by_layer: Optional[Sequence[torch.Tensor]] = None,
    ) -> None:
        super().__init__()
        if not hasattr(teacher, "net") or not isinstance(teacher.net, nn.Sequential):
            raise TypeError("Adaptive PCJC-v2 requires a coordinate model with a Sequential .net")
        fp_layers = [module for module in teacher.net.modules() if isinstance(module, nn.Linear)]
        if len(bits_by_layer) != len(fp_layers):
            raise ValueError("bits_by_layer length mismatch")
        if alpha_by_layer is not None and len(alpha_by_layer) != len(fp_layers):
            raise ValueError("alpha_by_layer length mismatch")

        copied = copy.deepcopy(teacher.net)
        for parameter in copied.parameters():
            parameter.requires_grad_(False)
        linear_index = 0

        def replace_linears(module: nn.Module) -> None:
            nonlocal linear_index
            for name, child in list(module.named_children()):
                if isinstance(child, nn.Linear):
                    alpha = None if alpha_by_layer is None else alpha_by_layer[linear_index]
                    setattr(
                        module,
                        name,
                        MLPPCJCV2QuantLinear(child, bits_by_layer[linear_index], alpha),
                    )
                    linear_index += 1
                else:
                    replace_linears(child)

        replace_linears(copied)
        if linear_index != len(fp_layers):
            raise RuntimeError("Linear replacement count mismatch")
        self.net = copied
        self.is_hardened = False
        self.assert_ptq_parameter_boundary()

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.net(inputs)

    def quant_layers(self) -> List[MLPPCJCV2QuantLinear]:
        return [module for module in self.modules() if isinstance(module, MLPPCJCV2QuantLinear)]

    def ptq_calibration_parameters(self) -> List[nn.Parameter]:
        return [
            parameter
            for name, parameter in self.named_parameters()
            if parameter.requires_grad
            and ("log_alpha" in name or "rounding_logits" in name)
        ]

    def assert_ptq_parameter_boundary(self) -> None:
        invalid = [
            name
            for name, parameter in self.named_parameters()
            if parameter.requires_grad
            and "log_alpha" not in name
            and "rounding_logits" not in name
        ]
        if invalid:
            raise RuntimeError(f"PTQ parameter boundary violated by: {invalid}")

    def harden(self) -> None:
        for layer in self.quant_layers():
            layer.harden()
        self.is_hardened = True

    def enable_soft_rounding(self) -> None:
        if self.is_hardened:
            raise RuntimeError("Cannot enable soft rounding after the model is hardened")
        for layer in self.quant_layers():
            layer.enable_soft_rounding()

    @contextmanager
    def temporary_hard_rounding(self):
        """Evaluate thresholded deployment weights without finalizing the model."""
        if self.is_hardened:
            yield self
            return
        layers = self.quant_layers()
        saved = [(layer.is_hardened, layer.hard_round_up.detach().clone()) for layer in layers]
        try:
            with torch.no_grad():
                for layer in layers:
                    layer.hard_round_up.copy_(layer.rounding_logits >= 0)
                    layer.is_hardened = True
            yield self
        finally:
            with torch.no_grad():
                for layer, (was_hardened, hard_round_up) in zip(layers, saved):
                    layer.hard_round_up.copy_(hard_round_up)
                    layer.is_hardened = was_hardened

    def avg_bits(self) -> float:
        total_bits = 0
        total_weights = 0
        for layer in self.quant_layers():
            bits = layer.bits_per_channel.to(layer.weight_fp.device)
            total_bits += int((bits * layer.weight_fp.shape[1]).sum().item())
            total_weights += layer.weight_fp.numel()
        return total_bits / max(total_weights, 1)
