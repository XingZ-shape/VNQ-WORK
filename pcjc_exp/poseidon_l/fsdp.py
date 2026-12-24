"""FSDP helpers for memory-limited Poseidon-L teacher training."""

from __future__ import annotations

import functools
import os
from typing import Dict, Iterable, Optional, Tuple

import torch
from torch import nn


def env_world_size() -> int:
    return int(os.environ.get("WORLD_SIZE", "1") or "1")


def env_rank() -> int:
    return int(os.environ.get("RANK", "0") or "0")


def is_rank0() -> bool:
    return env_rank() == 0


def setup_fsdp_distributed(device_arg: str) -> Tuple[torch.device, Dict[str, object]]:
    """Initialize torch.distributed from torchrun environment variables."""

    if env_world_size() <= 1:
        raise RuntimeError("--poseidon_parallel fsdp must be launched with torchrun and WORLD_SIZE > 1.")
    if not torch.cuda.is_available():
        raise RuntimeError("--poseidon_parallel fsdp requires CUDA.")

    import torch.distributed as dist

    local_rank = int(os.environ.get("LOCAL_RANK", "0") or "0")
    torch.cuda.set_device(local_rank)
    if not dist.is_initialized():
        dist.init_process_group(backend="nccl")
    device = torch.device("cuda", local_rank)
    return device, {
        "mode": "fsdp",
        "rank": env_rank(),
        "local_rank": local_rank,
        "world_size": env_world_size(),
        "device": str(device),
        "requested_device": str(device_arg),
    }


class _FSDPAdapterDispatch(nn.Module):
    """Root module whose forward can dispatch adapter methods through FSDP."""

    def __init__(self, adapter: nn.Module) -> None:
        super().__init__()
        self.adapter = adapter

    def forward(self, *args, _pcjc_method: str = "forward", **kwargs):
        if _pcjc_method == "forward":
            return self.adapter(*args, **kwargs)
        if _pcjc_method == "derivative_dict":
            return self.adapter.derivative_dict(*args, **kwargs)
        raise AttributeError(_pcjc_method)


class FSDPAdapterProxy(nn.Module):
    """Expose adapter methods while routing calls through root FSDP hooks."""

    def __init__(self, fsdp_module: nn.Module) -> None:
        super().__init__()
        self.fsdp_module = fsdp_module

    @property
    def module(self) -> nn.Module:
        return self.fsdp_module.module.adapter

    def forward(self, *args, **kwargs):
        return self.fsdp_module(*args, **kwargs)

    def derivative_dict(self, *args, **kwargs):
        return self.fsdp_module(*args, _pcjc_method="derivative_dict", **kwargs)


def _apply_activation_checkpointing(model: nn.Module, min_num_params: int) -> None:
    try:
        from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
            CheckpointImpl,
            apply_activation_checkpointing,
            checkpoint_wrapper,
        )
    except Exception as exc:  # pragma: no cover - version dependent.
        raise RuntimeError("FSDP activation checkpointing is unavailable in this PyTorch build.") from exc

    wrapper = functools.partial(checkpoint_wrapper, checkpoint_impl=CheckpointImpl.NO_REENTRANT)

    def check_fn(module: nn.Module) -> bool:
        local_params = sum(p.numel() for p in module.parameters(recurse=False))
        return local_params >= int(min_num_params)

    apply_activation_checkpointing(model, checkpoint_wrapper_fn=wrapper, check_fn=check_fn)


def wrap_fsdp_teacher_model(
    model: nn.Module,
    *,
    min_num_params: int,
    cpu_offload: bool = False,
    activation_checkpointing: bool = False,
) -> FSDPAdapterProxy:
    """Shard a Poseidon adapter for full-parameter FP32 teacher training."""

    from torch.distributed.fsdp import (
        CPUOffload,
        FullyShardedDataParallel as FSDP,
        ShardingStrategy,
    )
    from torch.distributed.fsdp.wrap import size_based_auto_wrap_policy

    if activation_checkpointing:
        _apply_activation_checkpointing(model, int(min_num_params))

    auto_wrap_policy = functools.partial(size_based_auto_wrap_policy, min_num_params=int(min_num_params))
    dispatch_model = _FSDPAdapterDispatch(model)
    fsdp_model = FSDP(
        dispatch_model,
        auto_wrap_policy=auto_wrap_policy,
        sharding_strategy=ShardingStrategy.FULL_SHARD,
        cpu_offload=CPUOffload(offload_params=bool(cpu_offload)),
        # This training step performs several FSDP forwards before one backward
        # (data loss, PDE finite-difference residual, boundary loss). PyTorch
        # 2.0-era FSDP backward prefetch can see an incomplete execution order in
        # that pattern and fail with ``NoneType`` handle-key errors.
        backward_prefetch=None,
        device_id=torch.cuda.current_device(),
        use_orig_params=True,
    )
    return FSDPAdapterProxy(fsdp_model)


def barrier() -> None:
    import torch.distributed as dist

    if dist.is_available() and dist.is_initialized():
        dist.barrier()


def cleanup_distributed() -> None:
    import torch.distributed as dist

    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def clear_fsdp_gradients(fsdp_proxy: FSDPAdapterProxy) -> None:
    """Drop FSDP/original-parameter grads before full-state checkpointing."""

    fsdp_proxy.zero_grad(set_to_none=True)
    fsdp_proxy.fsdp_module.zero_grad(set_to_none=True)
    for module in (fsdp_proxy.fsdp_module, fsdp_proxy.module):
        for param in module.parameters(recurse=True):
            param.grad = None
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def full_trainable_state_dict(
    fsdp_proxy: FSDPAdapterProxy,
    trainable_names: Iterable[str],
) -> Optional[Dict[str, torch.Tensor]]:
    """Gather a rank-0 CPU checkpoint state with original parameter names."""

    from torch.distributed.fsdp import (
        FullStateDictConfig,
        FullyShardedDataParallel as FSDP,
        StateDictType,
    )

    # PyTorch 2.0 FSDP with ``use_orig_params=True`` can fail during full
    # state-dict unshard if sharded/original grad views remain after the final
    # optimizer step. The checkpoint only needs parameters, so clear gradients
    # before FSDP writes back orig params.
    clear_fsdp_gradients(fsdp_proxy)
    barrier()

    wanted = set(trainable_names)
    cfg = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
    with FSDP.state_dict_type(fsdp_proxy.fsdp_module, StateDictType.FULL_STATE_DICT, cfg):
        state = fsdp_proxy.fsdp_module.state_dict()
    if not is_rank0():
        return None
    out: Dict[str, torch.Tensor] = {}
    for name, value in state.items():
        clean_name = name[len("adapter.") :] if name.startswith("adapter.") else name
        if clean_name in wanted:
            out[clean_name] = value.detach().cpu().clone()
    return out
