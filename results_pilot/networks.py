"""Traceable FP32 teachers and fixed-weight W4A32 pilot models.

Training checkpoints contain only tensors and basic Python types.  Diagnostics
differentiate a fixed continuous network; they do not measure an INT4 kernel.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
import time
from typing import Callable

import numpy as np
import torch
from torch import nn

from pcjc_exp.models import MLP
from pcjc_exp.quantization import ChannelQuantLinear, make_uniform_channel_quant_model


def _hash_json(value: dict) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def _file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _tensor_hash(values: dict[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(values.items()):
        array = tensor.detach().cpu().contiguous().numpy()
        digest.update(name.encode())
        digest.update(str(array.dtype).encode())
        digest.update(str(array.shape).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def model_sha256(model: nn.Module) -> str:
    """Hash named tensor values, independent of torch serialization metadata."""
    return _tensor_hash(dict(model.state_dict()))


def _data_hash(data: dict) -> str:
    digest = hashlib.sha256()
    for name, value in sorted(data.items()):
        array = np.ascontiguousarray(value)
        if array.dtype.hasobject:
            raise TypeError(f"Object arrays are not permitted: {name}")
        digest.update(name.encode())
        digest.update(str(array.dtype).encode())
        digest.update(str(array.shape).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def _source_hashes() -> dict:
    import pcjc_exp.models as models
    import pcjc_exp.quantization as quantization
    import pcjc_exp.runtime.hard_weight as hard_weight
    return {name: _file_hash(Path(path)) for name, path in {
        "networks.py": __file__, "models.py": models.__file__,
        "quantization.py": quantization.__file__, "hard_weight.py": hard_weight.__file__,
    }.items()}


def _cpu(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: _cpu(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_cpu(item) for item in value]
    return value


def _atomic_torch_save(value: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name + ".", delete=False) as handle:
            temporary = Path(handle.name)
            torch.save(_cpu(value), handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def _write_json(value: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix=path.name + ".", delete=False) as handle:
            temporary = Path(handle.name)
            json.dump(value, handle, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def _prepare(directory: Path, identity: dict, resume: bool) -> None:
    identity_path = directory / "identity.json"
    if identity_path.exists():
        saved = json.loads(identity_path.read_text(encoding="utf-8"))
        if saved != identity:
            raise ValueError(f"Checkpoint identity mismatch: {directory}")
        if not resume:
            raise FileExistsError(f"Run already exists; explicit resume is required: {directory}")
    else:
        if directory.exists() and any(directory.iterdir()):
            raise ValueError(f"Refusing artifacts without an identity sidecar: {directory}")
        _write_json(identity, identity_path)


def _load_progress(path: Path, identity: dict) -> dict:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict) or checkpoint.get("identity") != identity:
        raise ValueError(f"Checkpoint identity mismatch: {path}")
    if checkpoint.get("state_sha256") != _tensor_hash(checkpoint["state_dict"]):
        raise ValueError(f"Checkpoint state checksum mismatch: {path}")
    if "hard_state_dict" in checkpoint and checkpoint.get("hard_state_sha256") != _tensor_hash(checkpoint["hard_state_dict"]):
        raise ValueError(f"Checkpoint hard state checksum mismatch: {path}")
    return checkpoint


def _publish_model(state: dict, path: Path) -> None:
    """Keep the original serialized artifact when a completed run is resumed."""
    if path.exists():
        previous = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(previous, dict) or _tensor_hash(previous) != _tensor_hash(state):
            raise ValueError(f"Published model does not match the selected checkpoint: {path}")
        return
    _atomic_torch_save(state, path)


def _append_log(directory: Path, record: dict) -> None:
    with (directory / "training.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def _identity(config: dict, data: dict, task: str, supplied: dict | None = None) -> dict:
    frozen_config = {key: value for key, value in config.items() if key != "_identity"}
    result = {"schema_version": 1, "task": task, "config_sha256": _hash_json(frozen_config),
              "source_sha256": _source_hashes(), "data_sha256": _data_hash(data),
              "provided_identity": supplied if supplied is not None else config.get("_identity", {})}
    return json.loads(json.dumps(result, sort_keys=True, allow_nan=False))


def make_teacher(width: int = 96, depth: int = 5) -> MLP:
    return MLP(width=int(width), depth=int(depth), input_dim=2, output_dim=1)


def _check_pde(pde: str) -> None:
    if pde not in {"heat", "burgers"}:
        raise ValueError(f"Unsupported pilot PDE: {pde}")


def torch_exact(pde: str, xt: torch.Tensor) -> torch.Tensor:
    """Periodic two-mode heat, or the original forced Burgers solution."""
    _check_pde(pde)
    x, t = xt[:, :1], xt[:, 1:2]
    k = 2.0 * math.pi
    if pde == "heat":
        return torch.sin(k * x) * torch.exp(-0.01 * k**2 * t) + 0.5 * torch.cos(2*k*x) * torch.exp(-0.01 * (2*k)**2 * t)
    return torch.sin(k*x) * torch.exp(-t) + 0.25 * torch.cos(2*k*x) * torch.exp(-0.5*t)


def torch_forcing(pde: str, xt: torch.Tensor) -> torch.Tensor:
    """Original forcing, explicitly independent of any fitted coefficients."""
    _check_pde(pde)
    if pde == "heat":
        return torch.zeros_like(xt[:, :1])
    x, t = xt[:, :1], xt[:, 1:2]
    k = 2.0 * math.pi
    first = torch.sin(k*x) * torch.exp(-t)
    second = 0.25 * torch.cos(2*k*x) * torch.exp(-0.5*t)
    u = first + second
    ut = -first - 0.5*second
    ux = k*torch.cos(k*x)*torch.exp(-t) - 0.5*k*torch.sin(2*k*x)*torch.exp(-0.5*t)
    uxx = -k*k*first - 4*k*k*second
    return ut + u*ux - 0.02*uxx


def _gradient(value: torch.Tensor, xt: torch.Tensor) -> torch.Tensor:
    if not value.requires_grad:
        return torch.zeros_like(xt)
    result = torch.autograd.grad(value, xt, torch.ones_like(value), create_graph=True,
                                 retain_graph=True, allow_unused=True)[0]
    return torch.zeros_like(xt) if result is None else result


@torch.enable_grad()
def derivatives(model: nn.Module | Callable, xt: torch.Tensor, order: int = 3) -> dict[str, torch.Tensor]:
    if order not in {1, 2, 3}:
        raise ValueError("Derivative order must be 1, 2 or 3")
    points = xt.detach().clone().requires_grad_(True)
    u = model(points)
    gradient = _gradient(u, points)
    ux, ut = gradient[:, :1], gradient[:, 1:2]
    uxx = _gradient(ux, points)[:, :1] if order >= 2 else torch.zeros_like(u)
    uxxx = _gradient(uxx, points)[:, :1] if order >= 3 else torch.zeros_like(u)
    return {"u": u, "ut": ut, "ux": ux, "uxx": uxx, "uxxx": uxxx}


def _residual(pde: str, fields: dict, xt: torch.Tensor) -> torch.Tensor:
    if pde == "heat":
        return fields["ut"] - 0.01*fields["uxx"]
    return fields["ut"] + fields["u"]*fields["ux"] - 0.02*fields["uxx"] - torch_forcing(pde, xt)


def _state_is_fp32(model: nn.Module) -> None:
    for name, tensor in model.state_dict().items():
        if tensor.is_floating_point() and tensor.dtype != torch.float32:
            raise ValueError(f"Expected FP32 fixed weights, got {name}: {tensor.dtype}")
        if tensor.is_floating_point() and not bool(torch.isfinite(tensor).all()):
            raise ValueError(f"Non-finite model state: {name}")


def _fixed_copy(model: nn.Module, device: str, dtype: torch.dtype) -> nn.Module:
    _state_is_fp32(model)
    for layer in model.modules():
        if isinstance(layer, ChannelQuantLinear) and layer.hard_weight is None:
            raise ValueError("Diagnostics require already materialized FP32 hard weights")
    # Do not call set_quant_trainable(False): it would round weights again.
    return copy.deepcopy(model).to(device=device, dtype=dtype).eval().requires_grad_(False)


def load_burgers(checkpoint: Path, expected_sha256: str, device: str) -> tuple[MLP, dict]:
    checkpoint = Path(checkpoint)
    actual = _file_hash(checkpoint)
    if actual != expected_sha256.lower():
        raise ValueError(f"Burgers teacher SHA256 mismatch: {checkpoint}")
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = make_teacher()
    expected = model.state_dict()
    if not isinstance(state, dict) or set(state) != set(expected):
        raise ValueError("Burgers checkpoint is not the expected 96x5 MLP state_dict")
    for name, reference in expected.items():
        value = state[name]
        if not isinstance(value, torch.Tensor) or value.shape != reference.shape or value.dtype != torch.float32:
            raise ValueError(f"Burgers checkpoint tensor mismatch: {name}")
    if _file_hash(checkpoint) != actual:
        raise ValueError("Burgers teacher file changed while loading")
    model.load_state_dict(state, strict=True)
    _state_is_fp32(model)
    model = model.to(device).eval().requires_grad_(False)
    return model, {"task": "forced_periodic_burgers_v1", "checkpoint": str(checkpoint.resolve()),
                   "checkpoint_sha256": actual, "state_sha256": model_sha256(model),
                   "architecture": [2, 96, 96, 96, 96, 96, 1], "activation": "Tanh",
                   "parameter_count": 37633, "seed": None,
                   "seed_evidence": "Associated legacy code/logs suggest 7; checkpoint has no embedded seed",
                   "historical_metrics_revalidated": False}


def _prediction(model: nn.Module, points: torch.Tensor, chunk: int = 1024) -> torch.Tensor:
    with torch.no_grad():
        return torch.cat([model(part).detach() for part in points.split(chunk)])


def _validation(model: nn.Module, points: torch.Tensor, targets: torch.Tensor) -> dict:
    pred = _prediction(model, points)
    error = pred.double() - targets.double()
    return {"mse": float(error.square().mean()),
            "rel_l2": float(torch.linalg.vector_norm(error) / torch.linalg.vector_norm(targets.double()).clamp_min(1e-30))}


def _peak_start(device: str) -> None:
    if torch.device(device).type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)


def _peak_bytes(device: str) -> int:
    return int(torch.cuda.max_memory_allocated(device)) if torch.device(device).type == "cuda" else 0


def _sync(device: str) -> None:
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


def _rng_state(generator: torch.Generator, device: str) -> dict:
    result = {"sampling": generator.get_state(), "torch_cpu": torch.get_rng_state()}
    if torch.device(device).type == "cuda":
        result["torch_cuda"] = torch.cuda.get_rng_state(device)
    return result


def _restore_rng(state: dict, generator: torch.Generator, device: str) -> None:
    generator.set_state(state["sampling"])
    torch.set_rng_state(state["torch_cpu"])
    if "torch_cuda" in state and torch.device(device).type == "cuda":
        torch.cuda.set_rng_state(state["torch_cuda"], device)


def _runtime_metadata(device: str) -> dict:
    return {"device": str(device), "torch_version": str(torch.__version__),
            "cuda_version": torch.version.cuda, "amp_enabled": False,
            "tf32_matmul_allowed": bool(torch.backends.cuda.matmul.allow_tf32),
            "tf32_cudnn_allowed": bool(torch.backends.cudnn.allow_tf32)}


def train_heat(run_dir: Path, config: dict, data: dict, device: str, resume: bool = False) -> tuple[MLP, dict]:
    run_dir = Path(run_dir)
    cfg = config["teacher_training"]
    steps, batch = int(cfg["steps"]), int(cfg["batch"])
    if not 1 <= steps <= 10000 or batch < 1:
        raise ValueError("Heat training requires 1..10000 steps and a positive batch")
    validate_every, save_every = int(cfg["validate_every"]), int(cfg["save_every"])
    if validate_every < 1 or save_every != validate_every:
        raise ValueError("Teacher save_every must equal validate_every")
    identity = _identity(config, data, "periodic_heat_two_mode_v1")
    _prepare(run_dir, identity, resume)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(int(cfg["seed"]))
        model = make_teacher(cfg["width"], cfg["depth"]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(cfg["lr"]))
    generator = torch.Generator(device=device).manual_seed(int(cfg["seed"]))
    val = torch.as_tensor(data["validation"], dtype=torch.float32, device=device)
    target = torch_exact("heat", val).detach()
    start_step, best_score, best_step, prior_elapsed, prior_peak = 0, math.inf, 0, 0.0, 0
    if (run_dir / "last.pt").exists():
        saved = _load_progress(run_dir / "last.pt", identity)
        model.load_state_dict(saved["state_dict"], strict=True)
        optimizer.load_state_dict(saved["optimizer_state"])
        _restore_rng(saved["rng_state"], generator, device)
        start_step, best_score, best_step = saved["step"], saved["best_score"], saved["best_step"]
        prior_elapsed, prior_peak = saved["elapsed_sec"], saved["peak_gpu_memory_bytes"]
    if start_step > steps:
        raise ValueError("Checkpoint step exceeds the frozen heat budget")
    _peak_start(device)
    _sync(device)
    started = time.perf_counter()
    for step in range(start_step + 1, steps + 1):
        model.train()
        xt = torch.rand((batch, 2), generator=generator, device=device)
        fields = derivatives(model, xt, order=2)
        data_loss = (fields["u"] - torch_exact("heat", xt)).square().mean()
        pde_loss = _residual("heat", fields, xt).square().mean()
        boundary_t = torch.rand((max(1, batch // 2), 1), generator=generator, device=device)
        left = derivatives(model, torch.cat([torch.zeros_like(boundary_t), boundary_t], dim=1), order=1)
        right = derivatives(model, torch.cat([torch.ones_like(boundary_t), boundary_t], dim=1), order=1)
        bc_loss = (left["u"]-right["u"]).square().mean() + (left["ux"]-right["ux"]).square().mean()
        initial_x = torch.rand((max(1, batch // 2), 1), generator=generator, device=device)
        initial = torch.cat([initial_x, torch.zeros_like(initial_x)], dim=1)
        ic_loss = (model(initial) - torch_exact("heat", initial)).square().mean()
        loss = data_loss + float(cfg["pde_weight"])*pde_loss + float(cfg["bc_weight"])*bc_loss + float(cfg["ic_weight"])*ic_loss
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError(f"Non-finite heat training loss at step {step}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step % validate_every == 0 or step == steps:
            model.eval()
            metrics = _validation(model, val, target)
            better = metrics["rel_l2"] < best_score
            if better:
                best_score, best_step = metrics["rel_l2"], step
            _sync(device)
            elapsed = prior_elapsed + time.perf_counter() - started
            peak = max(prior_peak, _peak_bytes(device))
            record = {"step": step, "train_loss": float(loss.detach()), "data_loss": float(data_loss.detach()),
                      "pde_loss": float(pde_loss.detach()), "bc_loss": float(bc_loss.detach()),
                      "ic_loss": float(ic_loss.detach()), "validation": metrics,
                      "best_step": best_step, "elapsed_sec": elapsed, "peak_gpu_memory_bytes": peak}
            payload = {"identity": identity, "step": step, "state_dict": model.state_dict(),
                       "state_sha256": model_sha256(model),
                       "optimizer_state": optimizer.state_dict(), "rng_state": _rng_state(generator, device),
                       "best_score": best_score, "best_step": best_step, "validation": metrics,
                       "elapsed_sec": elapsed, "peak_gpu_memory_bytes": peak}
            _append_log(run_dir, record)
            if better:
                _atomic_torch_save(payload, run_dir / "best.pt")
            _atomic_torch_save(payload, run_dir / "last.pt")
    best = _load_progress(run_dir / "best.pt", identity)
    last = _load_progress(run_dir / "last.pt", identity)
    model.load_state_dict(best["state_dict"], strict=True)
    model.eval().requires_grad_(False)
    _state_is_fp32(model)
    _publish_model(dict(model.state_dict()), run_dir / "teacher_fp32.pt")
    metadata = {"task": "periodic_heat_two_mode_v1", "identity": identity, "seed": int(cfg["seed"]),
                "training_status": "completed", "training_budget_steps": steps,
                "automatic_budget_extension": False,
                "history_paths": [str((run_dir / "training.jsonl").resolve())],
                "selected_step": best["step"], "completed_steps": last["step"],
                "selection_rule": "minimum validation relative L2; earliest step on exact ties",
                "validation": best["validation"], "training_config": cfg,
                "checkpoint": str((run_dir / "teacher_fp32.pt").resolve()),
                "checkpoint_sha256": _file_hash(run_dir / "teacher_fp32.pt"),
                "state_sha256": model_sha256(model), "elapsed_sec": last["elapsed_sec"],
                "quality_rel_l2_target": float(cfg.get("quality_rel_l2_target", 0.001)),
                "quality_target_met": best["validation"]["rel_l2"] <= float(cfg.get("quality_rel_l2_target", 0.001)),
                "peak_gpu_memory_bytes": last["peak_gpu_memory_bytes"], **_runtime_metadata(device)}
    _write_json(metadata, run_dir / "metadata.json")
    return model, metadata


def _hard_snapshot(qmodel: nn.Module, teacher: MLP) -> tuple[MLP, dict]:
    _state_is_fp32(qmodel)
    hard = copy.deepcopy(teacher).eval().requires_grad_(False)
    fp_layers = [(name, layer) for name, layer in hard.named_modules() if isinstance(layer, nn.Linear)]
    qlayers = qmodel.quant_layers()
    if len(fp_layers) != len(qlayers):
        raise ValueError("Pilot requires quantization of every linear weight")
    quantization = {}
    with torch.no_grad():
        for (name, dest), source in zip(fp_layers, qlayers):
            weight = source.quantized_weight().detach().clone()
            dest.weight.copy_(weight)
            if dest.bias is not None:
                dest.bias.copy_(source.bias_fp)
            quantization[name] = {"alpha": source.alpha().detach().cpu().clone(),
                                  "log_alpha": source.log_alpha.detach().cpu().clone(),
                                  "bits_per_channel": source.bits_per_channel.detach().cpu().clone(),
                                  "hard_weight": weight.cpu(),
                                  "bias_fp": None if source.bias_fp is None else source.bias_fp.detach().cpu().clone()}
    return hard, quantization


def _check_frozen_quantizer_state(qmodel: nn.Module, teacher: MLP) -> None:
    original = [layer for layer in teacher.modules() if isinstance(layer, nn.Linear)]
    quantized = qmodel.quant_layers()
    if len(original) != len(quantized):
        raise ValueError("Quantizer layer structure no longer matches the teacher")
    for fp, quant in zip(original, quantized):
        if not torch.equal(fp.weight, quant.weight_fp):
            raise ValueError("Quantizer frozen FP32 weights differ from the teacher")
        if fp.bias is not None and not torch.equal(fp.bias, quant.bias_fp):
            raise ValueError("Quantizer frozen FP32 biases differ from the teacher")
        if not bool((quant.bits_per_channel == 4).all()):
            raise ValueError("Quantizer bit assignment differs from the W4 pilot")


def make_quantized(teacher: MLP, pde: str, method: str, model_dir: Path, identity: dict,
                   config: dict, data: dict, device: str, resume: bool = False) -> tuple[MLP, dict]:
    _check_pde(pde)
    if method not in {"minmax", "output_ptq"}:
        raise ValueError(f"Unsupported pilot PTQ method: {method}")
    cfg = config["quantization"]
    if int(cfg["bits"]) != 4 or float(cfg.get("clip_reg", 0)) != 0.0:
        raise ValueError("Pilot requires W4A32 and pure output MSE without clip regularization")
    steps = 0 if method == "minmax" else int(cfg["steps"])
    if not 0 <= steps <= 500 or int(cfg["save_every"]) < 1:
        raise ValueError("Invalid frozen PTQ budget or checkpoint interval")
    _state_is_fp32(teacher)
    teacher_hash = model_sha256(teacher)
    model_dir = Path(model_dir)
    run_identity = _identity(config, data, f"{pde}_{method}_w4a32", identity)
    run_identity["teacher_state_sha256"] = teacher_hash
    _prepare(model_dir, run_identity, resume)
    local_teacher = copy.deepcopy(teacher).to(device).eval().requires_grad_(False)
    qmodel = make_uniform_channel_quant_model(local_teacher, 4, torch.device(device), True, True)
    qmodel.set_quant_trainable(True)
    qmodel.eval()
    trainable = [name for name, parameter in qmodel.named_parameters() if parameter.requires_grad]
    if not trainable or any(not name.endswith(".log_alpha") for name in trainable):
        raise RuntimeError("PTQ must optimize only log_alpha")
    optimizer = torch.optim.Adam(qmodel.quant_params(), lr=float(cfg["lr"]))
    generator = torch.Generator(device=device).manual_seed(int(cfg["seed"]))
    points = torch.as_tensor(data["calibration_interior"], dtype=torch.float32, device=device)
    val = torch.as_tensor(data["validation"], dtype=torch.float32, device=device)
    targets, val_targets = _prediction(local_teacher, points), _prediction(local_teacher, val)
    batches = np.asarray(data["calibration_batches"])
    if method == "output_ptq" and (batches.ndim != 2 or batches.shape[0] < steps or batches.shape[1] != int(cfg["batch"])):
        raise ValueError("Calibration batch index schedule does not match the frozen configuration")
    if batches.size and (not np.issubdtype(batches.dtype, np.integer) or batches.min() < 0 or batches.max() >= len(points)):
        raise ValueError("Invalid calibration point indices")
    start_step, best_score, best_step, prior_elapsed, prior_peak = 0, math.inf, 0, 0.0, 0
    if (model_dir / "last.pt").exists():
        saved = _load_progress(model_dir / "last.pt", run_identity)
        qmodel.load_state_dict(saved["state_dict"], strict=True)
        optimizer.load_state_dict(saved["optimizer_state"])
        _restore_rng(saved["rng_state"], generator, device)
        start_step, best_score, best_step = saved["step"], saved["best_score"], saved["best_step"]
        prior_elapsed, prior_peak = saved["elapsed_sec"], saved["peak_gpu_memory_bytes"]
    if start_step > steps:
        raise ValueError("Checkpoint step exceeds the frozen PTQ budget")
    _check_frozen_quantizer_state(qmodel, local_teacher)
    _peak_start(device)
    _sync(device)
    started = time.perf_counter()

    def save_progress(step: int, training_loss: float) -> None:
        nonlocal best_score, best_step
        _check_frozen_quantizer_state(qmodel, local_teacher)
        hard, quantization = _hard_snapshot(qmodel, local_teacher)
        metrics = _validation(hard, val, val_targets)
        if not math.isfinite(metrics["mse"]):
            raise FloatingPointError(f"Non-finite hard PTQ validation at step {step}")
        better = metrics["mse"] < best_score
        if better:
            best_score, best_step = metrics["mse"], step
        if model_sha256(teacher) != teacher_hash or model_sha256(local_teacher) != teacher_hash:
            raise RuntimeError("Teacher state changed during PTQ")
        _sync(device)
        elapsed, peak = prior_elapsed + time.perf_counter() - started, max(prior_peak, _peak_bytes(device))
        payload = {"identity": run_identity, "step": step, "state_dict": qmodel.state_dict(),
                   "state_sha256": model_sha256(qmodel), "hard_state_sha256": model_sha256(hard),
                   "hard_state_dict": hard.state_dict(), "quantization": quantization,
                   "optimizer_state": optimizer.state_dict(), "rng_state": _rng_state(generator, device),
                   "best_score": best_score, "best_step": best_step, "validation": metrics,
                   "elapsed_sec": elapsed, "peak_gpu_memory_bytes": peak}
        _append_log(model_dir, {"step": step, "train_loss": training_loss, "validation": metrics,
                                "best_step": best_step, "elapsed_sec": elapsed, "peak_gpu_memory_bytes": peak})
        if better:
            _atomic_torch_save(payload, model_dir / "best.pt")
        _atomic_torch_save(payload, model_dir / "last.pt")

    if not (model_dir / "last.pt").exists():
        initial_hard, _ = _hard_snapshot(qmodel, local_teacher)
        save_progress(0, _validation(initial_hard, points, targets)["mse"])
    for step in range(start_step + 1, steps + 1):
        indices = torch.as_tensor(batches[step - 1], dtype=torch.long, device=device)
        loss = (qmodel(points[indices]) - targets[indices]).square().mean()
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError(f"Non-finite output PTQ loss at step {step}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step % int(cfg["save_every"]) == 0 or step == steps:
            save_progress(step, float(loss.detach()))
    best = _load_progress(model_dir / "best.pt", run_identity)
    last = _load_progress(model_dir / "last.pt", run_identity)
    hard = copy.deepcopy(local_teacher)
    hard.load_state_dict(best["hard_state_dict"], strict=True)
    hard.eval().requires_grad_(False)
    _publish_model(dict(hard.state_dict()), model_dir / "model.pt")
    if not (model_dir / "quantization.pt").exists():
        _atomic_torch_save({"identity": run_identity, "layers": best["quantization"]}, model_dir / "quantization.pt")
    else:
        published_quantization = torch.load(model_dir / "quantization.pt", map_location="cpu", weights_only=True)
        if published_quantization.get("identity") != run_identity:
            raise ValueError("Published quantization identity mismatch")
        for name, expected in best["quantization"].items():
            if _tensor_hash({k: v for k, v in published_quantization["layers"][name].items() if isinstance(v, torch.Tensor)}) != _tensor_hash({k: v for k, v in expected.items() if isinstance(v, torch.Tensor)}):
                raise ValueError("Published quantization tensors differ from the selected checkpoint")
    nweights = sum(layer.weight.numel() for layer in hard.modules() if isinstance(layer, nn.Linear))
    nbias = sum(layer.bias.numel() for layer in hard.modules() if isinstance(layer, nn.Linear) and layer.bias is not None)
    nscales = sum(record["alpha"].numel() for record in best["quantization"].values())
    metadata = {"identity": run_identity, "pde": pde, "method": method, "seed": int(cfg["seed"]),
                "training_status": "completed", "calibration_status": "completed",
                "history_paths": [str((model_dir / "training.jsonl").resolve())],
                "teacher_state_sha256": teacher_hash, "state_sha256": model_sha256(hard),
                "completed_steps": last["step"], "selected_step": best["step"],
                "selection_rule": "minimum hard validation teacher-output MSE; earliest step on exact ties",
                "validation": best["validation"], "trainable_parameters": trainable,
                "teacher_unchanged": model_sha256(teacher) == teacher_hash,
                "weight_bits": 4, "activation_bits": 32, "bias_bits": 32,
                "effective_avg_weight_bits": 4.0, "quantize_first": True, "quantize_last": True,
                "weight_count": nweights, "bias_count": nbias, "scale_count": nscales,
                "conceptual_packed_weight_bytes": (nweights*4 + 7)//8,
                "bias_storage_bytes": nbias*4, "scale_storage_bytes": nscales*4,
                "integer_kernel_benchmark": False, "hard_weights_materialized_in": "float32",
                "checkpoint": str((model_dir / "model.pt").resolve()),
                "checkpoint_sha256": _file_hash(model_dir / "model.pt"),
                "hard_mlp_checkpoint_bytes": (model_dir / "model.pt").stat().st_size,
                "quantization_checkpoint_bytes": (model_dir / "quantization.pt").stat().st_size,
                "elapsed_sec": last["elapsed_sec"], "peak_gpu_memory_bytes": last["peak_gpu_memory_bytes"],
                **_runtime_metadata(device)}
    _write_json(metadata, model_dir / "metadata.json")
    return hard, metadata


def evaluate_fields(model: nn.Module, pde: str, x: np.ndarray, t: np.ndarray,
                    device: str, chunk: int = 1024) -> dict[str, np.ndarray]:
    _check_pde(pde)
    if chunk < 1:
        raise ValueError("chunk must be positive")
    x, t = np.asarray(x, dtype=np.float64), np.asarray(t, dtype=np.float64)
    if x.ndim != 1 or t.ndim != 1 or len(x) == 0 or len(t) == 0:
        raise ValueError("x and t must be nonempty one-dimensional arrays")
    diagnostic = _fixed_copy(model, device, torch.float64)
    actual_fp32 = _fixed_copy(model, device, torch.float32)
    xx, tt = np.meshgrid(x, t, indexing="xy")
    points = np.column_stack([xx.ravel(), tt.ravel()])
    parts = {name: [] for name in ("u", "u_fp32", "ut", "ux", "uxx", "uxxx", "exact", "forcing")}
    for offset in range(0, len(points), chunk):
        xt = torch.as_tensor(points[offset:offset+chunk], dtype=torch.float64, device=device)
        fields = derivatives(diagnostic, xt, order=3)
        fields.update(exact=torch_exact(pde, xt), forcing=torch_forcing(pde, xt),
                      u_fp32=_prediction(actual_fp32, xt.float()).double())
        for name, values in fields.items():
            parts[name].append(values.detach().cpu().numpy().reshape(-1))
    return {"x": x.copy(), "t": t.copy(), **{
        name: np.concatenate(values).reshape(len(t), len(x)).astype(np.float64, copy=False)
        for name, values in parts.items()}}


def boundary_metrics(model: nn.Module, pde: str, t: np.ndarray, device: str) -> dict:
    _check_pde(pde)
    diagnostic = _fixed_copy(model, device, torch.float64)
    times = torch.as_tensor(np.asarray(t).reshape(-1, 1), dtype=torch.float64, device=device)
    left = derivatives(diagnostic, torch.cat([torch.zeros_like(times), times], 1), order=1)
    right = derivatives(diagnostic, torch.cat([torch.ones_like(times), times], 1), order=1)
    value, slope = left["u"]-right["u"], left["ux"]-right["ux"]
    return {"value_mse": float(value.detach().square().mean()),
            "derivative_mse": float(slope.detach().square().mean()),
            "value_max_abs": float(value.detach().abs().max()),
            "derivative_max_abs": float(slope.detach().abs().max())}


def precision_check(model: nn.Module, pde: str, points: np.ndarray, device: str) -> dict:
    _check_pde(pde)
    points32 = np.asarray(points, dtype=np.float32)
    outputs = {}
    for dtype, label in [(torch.float32, "float32"), (torch.float64, "float64")]:
        diagnostic = _fixed_copy(model, device, dtype)
        us, rs = [], []
        for offset in range(0, len(points32), 1024):
            xt = torch.as_tensor(points32[offset:offset+1024], dtype=dtype, device=device)
            fields = derivatives(diagnostic, xt, order=2)
            us.append(fields["u"].detach().double().cpu())
            rs.append(_residual(pde, fields, xt).detach().double().cpu())
        outputs[label] = (torch.cat(us), torch.cat(rs))
    du = outputs["float32"][0] - outputs["float64"][0]
    dr = outputs["float32"][1] - outputs["float64"][1]
    return {"coordinates": "identical float32 coordinates in both precisions",
            "weights": "fixed FP32 values cast to diagnostic dtype without requantization",
            "output_max_abs_difference": float(du.abs().max()), "output_rms_difference": float(du.square().mean().sqrt()),
            "residual_max_abs_difference": float(dr.abs().max()), "residual_rms_difference": float(dr.square().mean().sqrt()),
            "residual_rms_float32": float(outputs["float32"][1].square().mean().sqrt()),
            "residual_rms_float64": float(outputs["float64"][1].square().mean().sqrt()),
            **_runtime_metadata(device)}
