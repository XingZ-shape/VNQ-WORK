"""General utilities: seeding, filesystem helpers, parameter freezing, and timing."""

from ._common import *

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def safe_mkdir_for_file(path: str) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)


def freeze_module(module: nn.Module) -> None:
    for p in module.parameters():
        p.requires_grad_(False)


def unfreeze_module(module: nn.Module) -> None:
    for p in module.parameters():
        p.requires_grad_(True)


def parse_int_list(s: str) -> List[int]:
    return [int(x.strip()) for x in s.split(',') if x.strip()]


def parse_float_list(s: str) -> List[float]:
    return [float(x.strip()) for x in s.split(',') if x.strip()]


def sync_time(device: Optional[torch.device] = None) -> float:
    """Return wall-clock time after synchronizing CUDA kernels when needed."""
    if device is not None and isinstance(device, torch.device) and device.type == 'cuda':
        torch.cuda.synchronize(device)
    return time.perf_counter()


def elapsed_since(start_time: float, device: Optional[torch.device] = None) -> float:
    if device is not None and isinstance(device, torch.device) and device.type == 'cuda':
        torch.cuda.synchronize(device)
    return float(time.perf_counter() - start_time)


def add_timing(timings: Dict[str, Dict[str, float]], method: str, key: str, value: float) -> None:
    timings.setdefault(method, {})[key] = float(value)


def add_timing_sum(timings: Dict[str, Dict[str, float]], method: str, key: str, value: float) -> None:
    timings.setdefault(method, {})[key] = float(timings.setdefault(method, {}).get(key, 0.0) + value)
