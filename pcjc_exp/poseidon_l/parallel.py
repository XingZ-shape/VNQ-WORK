"""Small multi-GPU helpers for the Poseidon-L experiment path."""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import torch
from torch import nn


class _MethodProxy(nn.Module):
    """Forward proxy that lets DataParallel scatter adapter custom methods."""

    def __init__(self, module: nn.Module, method_name: str) -> None:
        super().__init__()
        self.module = module
        self.method_name = method_name

    def forward(self, *args, **kwargs):
        return getattr(self.module, self.method_name)(*args, **kwargs)


class _AttributeDataParallel(nn.DataParallel):
    """DataParallel variant that exposes adapter methods on the wrapped module."""

    def __getattr__(self, name: str):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.module, name)

    def call_method(self, method_name: str, *inputs, **kwargs):
        if not inputs:
            return getattr(self.module, method_name)(**kwargs)

        scattered_inputs, scattered_kwargs = self.scatter(inputs, kwargs, self.device_ids)
        if not scattered_inputs:
            return getattr(self.module, method_name)(*inputs, **kwargs)
        if not scattered_kwargs:
            scattered_kwargs = [{} for _ in scattered_inputs]

        used_device_ids = self.device_ids[: len(scattered_inputs)]
        if len(used_device_ids) == 1:
            return getattr(self.module, method_name)(*scattered_inputs[0], **scattered_kwargs[0])

        replicas = self.replicate(self.module, used_device_ids)
        proxies = [_MethodProxy(replica, method_name) for replica in replicas]
        outputs = self.parallel_apply(proxies, scattered_inputs, scattered_kwargs)
        output_device = getattr(self, "output_device", used_device_ids[0])
        return self.gather(outputs, output_device)


class MaybeDataParallel(nn.Module):
    """Use DataParallel on CUDA when requested, otherwise behave like the module."""

    def __init__(
        self,
        module: nn.Module,
        enabled: bool = False,
        device_ids: Optional[Sequence[int]] = None,
        output_device: Optional[int] = None,
    ) -> None:
        super().__init__()
        ids = [int(x) for x in (device_ids or [])]
        available_count = torch.cuda.device_count() if torch.cuda.is_available() else 0
        use_parallel = bool(enabled) and available_count > 0
        if use_parallel and not ids:
            ids = list(range(available_count))
        if use_parallel:
            ids = [idx for idx in ids if 0 <= idx < available_count]
        use_parallel = use_parallel and len(ids) > 1
        self.available_gpu_count = int(available_count)
        self.parallel_device_ids = ids if use_parallel else []
        self.is_data_parallel = bool(use_parallel)
        if self.is_data_parallel:
            self.inner = _AttributeDataParallel(module, device_ids=ids, output_device=output_device)
        else:
            self.inner = module

    @property
    def module(self) -> nn.Module:
        if isinstance(self.inner, nn.DataParallel):
            return self.inner.module
        return self.inner

    def __getattr__(self, name: str):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.module, name)

    def forward(self, *args, **kwargs):
        return self.inner(*args, **kwargs)

    def _call_adapter_method(self, method_name: str, *args, **kwargs):
        if isinstance(self.inner, _AttributeDataParallel):
            return self.inner.call_method(method_name, *args, **kwargs)
        return getattr(self.module, method_name)(*args, **kwargs)

    def derivative_dict(self, *args, **kwargs):
        return self._call_adapter_method("derivative_dict", *args, **kwargs)


def parse_gpu_ids(raw: str) -> List[int]:
    text = str(raw or "").strip()
    if not text:
        return []
    ids: List[int] = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        ids.append(int(part))
    return ids


def unwrap_model(model: nn.Module) -> nn.Module:
    cur = model
    while True:
        if isinstance(cur, MaybeDataParallel):
            cur = cur.module
            continue
        if isinstance(cur, nn.DataParallel):
            cur = cur.module
            continue
        return cur


def maybe_data_parallel(
    model: nn.Module,
    mode: str,
    gpu_ids: str = "",
) -> Tuple[nn.Module, dict]:
    key = str(mode).lower()
    if key not in {"none", "data_parallel"}:
        raise ValueError(f"Unsupported Poseidon parallel mode: {mode!r}")
    ids = parse_gpu_ids(gpu_ids)
    wrapped = MaybeDataParallel(model, enabled=(key == "data_parallel"), device_ids=ids)
    return wrapped, {
        "mode": key,
        "requested_gpu_ids": ids,
        "active_gpu_ids": list(wrapped.parallel_device_ids),
        "available_gpu_count": int(wrapped.available_gpu_count),
        "active": bool(wrapped.is_data_parallel),
    }
