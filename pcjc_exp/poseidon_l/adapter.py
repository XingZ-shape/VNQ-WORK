"""Poseidon-L adapter for the PCJC coordinate-based benchmark interface."""

from __future__ import annotations

from dataclasses import dataclass
import types
from typing import Dict, Iterable, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import nn

from ..physics import (
    Darcy2DPhysics,
    NavierStokes2DPhysics,
    ScalarPhysics,
)


@dataclass
class PoseidonLoadInfo:
    model_id: str
    grid_size: int
    time_slices: int
    dtype: str
    trainable_scope: str
    num_parameters: int


def _dtype_from_name(name: str) -> torch.dtype:
    key = str(name).lower()
    if key in {"float32", "fp32", "32"}:
        return torch.float32
    if key in {"float16", "fp16", "half", "16"}:
        return torch.float16
    if key in {"bfloat16", "bf16"}:
        return torch.bfloat16
    raise ValueError(f"Unsupported Poseidon dtype: {name!r}")


def _normalize_channel(c: torch.Tensor) -> torch.Tensor:
    c = c.detach()
    return (c - c.mean()) / c.std().clamp_min(1e-6)


def static_2d_grid_tensors(
    physics: ScalarPhysics,
    grid_size: int,
    device: torch.device,
    dtype: torch.dtype,
) -> Dict[str, torch.Tensor]:
    """Build a fixed four-channel 2D Poseidon input for static scalar PDEs."""

    if physics.spatial_dim != 2 or physics.has_time:
        raise ValueError(f"Static 2D grid tensors require a time-independent 2D PDE, got {physics.name}")

    n = int(grid_size)
    x = torch.linspace(0.0, 1.0, n, device=device, dtype=torch.float32)
    y = torch.linspace(0.0, 1.0, n, device=device, dtype=torch.float32)
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    xt = torch.stack([xx.reshape(-1), yy.reshape(-1)], dim=1)

    with torch.enable_grad():
        xt_req = xt.detach().clone().requires_grad_(True)
        exact = physics.exact_solution(xt_req).reshape(n, n)
        terms = physics.exact_terms(xt_req)
        forcing = physics.forcing_from_terms(terms).reshape(n, n)
        if isinstance(physics, Darcy2DPhysics):
            coefficient = physics.permeability_terms(xt_req)[0].reshape(n, n)
        else:
            params = physics.pcjc_parameters()
            value = float(params[0]["value"]) if params else 1.0
            coefficient = torch.full_like(xx, value)

    channels = [
        coefficient,
        forcing,
        xx,
        yy,
    ]
    pixel_values = torch.stack([_normalize_channel(c) for c in channels], dim=0).unsqueeze(0)
    target = exact.detach().unsqueeze(0).unsqueeze(0)
    return {
        "pixel_values": pixel_values.to(device=device, dtype=dtype),
        "target_grid": target.to(device=device, dtype=dtype),
        "x_grid": xx.to(device=device, dtype=dtype),
        "y_grid": yy.to(device=device, dtype=dtype),
    }


def time1d_grid_tensors(
    physics: ScalarPhysics,
    grid_size: int,
    time_slices: int,
    device: torch.device,
    dtype: torch.dtype,
) -> Dict[str, torch.Tensor]:
    """Embed a 1D time-dependent scalar PDE into Poseidon's 2D image layout."""

    if physics.spatial_dim != 1 or not physics.has_time:
        raise ValueError(f"1D time grid tensors require a time-dependent 1D PDE, got {physics.name}")

    n = int(grid_size)
    nt = max(2, int(time_slices))
    x = torch.linspace(0.0, 1.0, n, device=device, dtype=torch.float32)
    t_values = torch.linspace(0.0, float(physics.cfg.t_max), nt, device=device, dtype=torch.float32)
    x_line = x.view(-1, 1)
    t0 = torch.zeros_like(x_line)
    initial = physics.exact_solution(torch.cat([x_line, t0], dim=1)).reshape(1, n).expand(n, n)
    xx = x.view(1, n).expand(n, n)

    channels = []
    targets = []
    for tv in t_values:
        tt_line = torch.full_like(x_line, float(tv.item()))
        xt = torch.cat([x_line, tt_line], dim=1)
        forcing = physics.forcing(xt).reshape(1, n).expand(n, n)
        t_channel = torch.full_like(xx, float(tv.item()))
        target = physics.exact_solution(xt).detach().reshape(1, n).expand(n, n)
        channels.append(torch.stack([initial, forcing, xx, t_channel], dim=0))
        targets.append(target.unsqueeze(0))

    pixel_values = torch.stack(channels, dim=0)
    normalized = [_normalize_channel(pixel_values[:, c]) for c in range(pixel_values.shape[1])]
    pixel_values = torch.stack(normalized, dim=1).to(device=device, dtype=dtype)
    target_grid = torch.stack(targets, dim=0).to(device=device, dtype=dtype)
    return {
        "pixel_values": pixel_values,
        "target_grid": target_grid,
        "time_values": t_values.to(device=device, dtype=dtype),
    }


def darcy_grid_tensors(
    physics: Darcy2DPhysics,
    grid_size: int,
    device: torch.device,
    dtype: torch.dtype,
) -> Dict[str, torch.Tensor]:
    """Build fixed Darcy2D fields on a square grid.

    Poseidon consumes image-like tensors in ``[B, C, H, W]`` order. We store the
    first spatial coordinate ``x`` along width and ``y`` along height, matching
    ``torch.nn.functional.grid_sample``'s normalized coordinate convention.
    """

    n = int(grid_size)
    x = torch.linspace(0.0, 1.0, n, device=device, dtype=torch.float32)
    y = torch.linspace(0.0, 1.0, n, device=device, dtype=torch.float32)
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    xt = torch.stack([xx.reshape(-1), yy.reshape(-1)], dim=1)

    with torch.enable_grad():
        xt_req = xt.detach().clone().requires_grad_(True)
        exact = physics.exact_solution(xt_req).reshape(n, n)
        terms = physics.exact_terms(xt_req)
        forcing = physics.forcing_from_terms(terms).reshape(n, n)
        permeability = physics.permeability_terms(xt_req)[0].reshape(n, n)

    channels = [
        permeability,
        forcing,
        xx,
        yy,
    ]
    normalized = []
    for c in channels:
        c = c.detach()
        normalized.append((c - c.mean()) / c.std().clamp_min(1e-6))

    pixel_values = torch.stack(normalized, dim=0).unsqueeze(0).to(device=device, dtype=dtype)
    target = exact.detach().unsqueeze(0).unsqueeze(0).to(device=device, dtype=dtype)
    return {
        "pixel_values": pixel_values,
        "target_grid": target,
        "x_grid": xx.to(device=device, dtype=dtype),
        "y_grid": yy.to(device=device, dtype=dtype),
    }


def navier_stokes_grid_tensors(
    physics: NavierStokes2DPhysics,
    grid_size: int,
    time_slices: int,
    device: torch.device,
    dtype: torch.dtype,
) -> Dict[str, torch.Tensor]:
    n = int(grid_size)
    nt = max(2, int(time_slices))
    x = torch.linspace(0.0, 1.0, n, device=device, dtype=torch.float32)
    y = torch.linspace(0.0, 1.0, n, device=device, dtype=torch.float32)
    t_values = torch.linspace(0.0, float(physics.cfg.t_max), nt, device=device, dtype=torch.float32)
    yy, xx = torch.meshgrid(y, x, indexing="ij")

    channels = []
    targets = []
    for tv in t_values:
        tt = torch.full_like(xx, float(tv.item()))
        xyt = torch.stack([xx.reshape(-1), yy.reshape(-1), tt.reshape(-1)], dim=1)
        u_vel, v_vel = physics.exact_velocity(xyt)
        forcing = physics.forcing(xyt)
        t_channel = tt.reshape(-1, 1)
        field_channels = [
            u_vel.reshape(n, n),
            v_vel.reshape(n, n),
            forcing.reshape(n, n),
            t_channel.reshape(n, n),
        ]
        channels.append(torch.stack([c.detach() for c in field_channels], dim=0))
        targets.append(physics.exact_solution(xyt).detach().reshape(1, n, n))

    pixel_values = torch.stack(channels, dim=0)
    normalized = []
    for c in range(pixel_values.shape[1]):
        vals = pixel_values[:, c]
        normalized.append((vals - vals.mean()) / vals.std().clamp_min(1e-6))
    pixel_values = torch.stack(normalized, dim=1).to(device=device, dtype=dtype)
    target = torch.stack(targets, dim=0).to(device=device, dtype=dtype)
    return {
        "pixel_values": pixel_values,
        "target_grid": target,
        "time_values": t_values.to(device=device, dtype=dtype),
    }


class PoseidonDarcyAdapter(nn.Module):
    """Expose Poseidon-L as ``model(xt) -> u`` for the existing physics code.

    The underlying ScOT model predicts a full Darcy solution grid from a fixed
    manufactured Darcy input field. ``forward`` samples that grid at arbitrary
    coordinates with bicubic interpolation. This keeps the public model contract
    used by PCJC, evaluation, and calibration intact.
    """

    def __init__(
        self,
        scot_model: nn.Module,
        physics: Darcy2DPhysics,
        grid_size: int,
        dtype: torch.dtype,
    ) -> None:
        super().__init__()
        self.scot_model = scot_model
        self.physics = physics
        self.grid_size = int(grid_size)
        tensors = darcy_grid_tensors(physics, self.grid_size, next(scot_model.parameters()).device, dtype)
        self.register_buffer("pixel_values", tensors["pixel_values"], persistent=False)
        self.register_buffer("target_grid", tensors["target_grid"], persistent=False)
        self.register_buffer("time_condition", torch.zeros(1, device=self.pixel_values.device, dtype=dtype), persistent=False)

    def forward_grid(self) -> torch.Tensor:
        out = self.scot_model(pixel_values=self.pixel_values, time=self.time_condition, return_dict=True)
        field = out.output if hasattr(out, "output") else out[0]
        if field.dim() != 4:
            raise RuntimeError(f"Poseidon output must be [B,C,H,W], got {tuple(field.shape)}")
        return field[:, :1]

    @staticmethod
    def _sample_grid(field: torch.Tensor, xt: torch.Tensor) -> torch.Tensor:
        coords = xt.to(device=field.device, dtype=field.dtype)
        grid = coords[:, [0, 1]].mul(2.0).sub(1.0).view(1, -1, 1, 2)
        sampled = F.grid_sample(field, grid, mode="bilinear", padding_mode="border", align_corners=True)
        return sampled.view(1, 1, -1).transpose(1, 2).reshape(-1, 1).to(dtype=xt.dtype)

    @staticmethod
    def _central_diff(field: torch.Tensor, axis: str, spacing: float) -> torch.Tensor:
        if axis == "x":
            padded = F.pad(field, (1, 1, 0, 0), mode="replicate")
            return (padded[..., 2:] - padded[..., :-2]) / (2.0 * spacing)
        if axis == "y":
            padded = F.pad(field, (0, 0, 1, 1), mode="replicate")
            return (padded[..., 2:, :] - padded[..., :-2, :]) / (2.0 * spacing)
        raise ValueError(axis)

    def derivative_grids(self, max_order: int) -> Dict[str, torch.Tensor]:
        field = self.forward_grid().float()
        spacing = 1.0 / max(1, self.grid_size - 1)
        out: Dict[str, torch.Tensor] = {"u": field, self.physics.field_name: field}

        cur = field
        for order in range(1, int(max_order) + 1):
            cur = self._central_diff(cur, "x", spacing)
            key = "u_x" if order == 1 else f"u_x{order}"
            out[key] = cur

        cur = field
        for order in range(1, int(max_order) + 1):
            cur = self._central_diff(cur, "y", spacing)
            key = "u_y" if order == 1 else f"u_y{order}"
            out[key] = cur

        if "u_x2" in out:
            out["u_xx"] = out["u_x2"]
        if "u_y2" in out:
            out["u_yy"] = out["u_y2"]
        if "u_x3" in out:
            out["u_xxx"] = out["u_x3"]
        if "u_x4" in out:
            out["u_xxxx"] = out["u_x4"]
        return out

    def derivative_dict(self, xt: torch.Tensor, max_order: int) -> Dict[str, torch.Tensor]:
        return {key: self._sample_grid(value, xt) for key, value in self.derivative_grids(max_order).items()}

    def forward(self, xt: torch.Tensor) -> torch.Tensor:
        return self._sample_grid(self.forward_grid().float(), xt)


class PoseidonStatic2DAdapter(PoseidonDarcyAdapter):
    """Generic static 2D scalar PDE adapter sampled as ``model(x,y) -> u``."""

    def __init__(
        self,
        scot_model: nn.Module,
        physics: ScalarPhysics,
        grid_size: int,
        dtype: torch.dtype,
    ) -> None:
        nn.Module.__init__(self)
        self.scot_model = scot_model
        self.physics = physics
        self.grid_size = int(grid_size)
        tensors = static_2d_grid_tensors(physics, self.grid_size, next(scot_model.parameters()).device, dtype)
        self.register_buffer("pixel_values", tensors["pixel_values"], persistent=False)
        self.register_buffer("target_grid", tensors["target_grid"], persistent=False)
        self.register_buffer("time_condition", torch.zeros(1, device=self.pixel_values.device, dtype=dtype), persistent=False)


class PoseidonTime1DAdapter(nn.Module):
    """Expose Poseidon-L as ``model(x,t) -> u`` on a 1D time stack."""

    def __init__(
        self,
        scot_model: nn.Module,
        physics: ScalarPhysics,
        grid_size: int,
        time_slices: int,
        dtype: torch.dtype,
    ) -> None:
        super().__init__()
        self.scot_model = scot_model
        self.physics = physics
        self.grid_size = int(grid_size)
        self.time_slices = max(2, int(time_slices))
        tensors = time1d_grid_tensors(
            physics,
            self.grid_size,
            self.time_slices,
            next(scot_model.parameters()).device,
            dtype,
        )
        self.register_buffer("pixel_values", tensors["pixel_values"], persistent=False)
        self.register_buffer("target_grid", tensors["target_grid"], persistent=False)
        self.register_buffer("time_condition", tensors["time_values"], persistent=False)

    def forward_grid_stack(self) -> torch.Tensor:
        out = self.scot_model(pixel_values=self.pixel_values, time=self.time_condition, return_dict=True)
        field = out.output if hasattr(out, "output") else out[0]
        if field.dim() != 4:
            raise RuntimeError(f"Poseidon output must be [B,C,H,W], got {tuple(field.shape)}")
        return field[:, :1]

    @staticmethod
    def _sample_line_stack(stack: torch.Tensor, xt: torch.Tensor, t_max: float) -> torch.Tensor:
        field = stack.float()
        if field.dim() != 4:
            raise RuntimeError(f"Expected stack [T,C,H,W], got {tuple(field.shape)}")
        t_slices, channels, _height, width = field.shape
        line = field.mean(dim=2)
        coords = xt.to(device=field.device, dtype=field.dtype)

        x = coords[:, 0].clamp(0.0, 1.0) * max(1, width - 1)
        t = coords[:, 1].div(max(float(t_max), 1e-12)).clamp(0.0, 1.0) * max(1, t_slices - 1)

        x0 = torch.floor(x).to(torch.long)
        t0 = torch.floor(t).to(torch.long)
        x1 = torch.clamp(x0 + 1, max=width - 1)
        t1 = torch.clamp(t0 + 1, max=t_slices - 1)

        wx = (x - x0.to(dtype=field.dtype)).view(-1, 1)
        wt = (t - t0.to(dtype=field.dtype)).view(-1, 1)

        c00 = line[t0, :, x0]
        c01 = line[t0, :, x1]
        c10 = line[t1, :, x0]
        c11 = line[t1, :, x1]
        c0 = c00 * (1.0 - wx) + c01 * wx
        c1 = c10 * (1.0 - wx) + c11 * wx
        sampled = c0 * (1.0 - wt) + c1 * wt
        return sampled.reshape(-1, channels).to(dtype=xt.dtype)

    @staticmethod
    def _central_diff_x(field: torch.Tensor, spacing: float) -> torch.Tensor:
        padded = F.pad(field, (1, 1, 0, 0), mode="replicate")
        return (padded[..., 2:] - padded[..., :-2]) / (2.0 * spacing)

    @staticmethod
    def _central_diff_t(field: torch.Tensor, spacing: float) -> torch.Tensor:
        padded = torch.cat([field[:1], field, field[-1:]], dim=0)
        return (padded[2:] - padded[:-2]) / (2.0 * spacing)

    def derivative_grids(self, max_order: int) -> Dict[str, torch.Tensor]:
        field = self.forward_grid_stack().float()
        dx = 1.0 / max(1, self.grid_size - 1)
        dt = float(self.physics.cfg.t_max) / max(1, self.time_slices - 1)
        out: Dict[str, torch.Tensor] = {"u": field, self.physics.field_name: field}
        out["u_t"] = self._central_diff_t(field, dt)

        cur = field
        for order in range(1, int(max_order) + 1):
            cur = self._central_diff_x(cur, dx)
            out["u_x" if order == 1 else f"u_x{order}"] = cur

        if "u_x2" in out:
            out["u_xx"] = out["u_x2"]
        if "u_x3" in out:
            out["u_xxx"] = out["u_x3"]
        if "u_x4" in out:
            out["u_xxxx"] = out["u_x4"]
        return out

    def derivative_dict(self, xt: torch.Tensor, max_order: int) -> Dict[str, torch.Tensor]:
        return {
            key: self._sample_line_stack(value, xt, float(self.physics.cfg.t_max))
            for key, value in self.derivative_grids(max_order).items()
        }

    def forward(self, xt: torch.Tensor) -> torch.Tensor:
        return self._sample_line_stack(self.forward_grid_stack(), xt, float(self.physics.cfg.t_max))


class PoseidonNavierStokesAdapter(nn.Module):
    """Expose Poseidon-L as ``model(x,y,t) -> omega`` on a time-stack grid."""

    def __init__(
        self,
        scot_model: nn.Module,
        physics: NavierStokes2DPhysics,
        grid_size: int,
        time_slices: int,
        dtype: torch.dtype,
    ) -> None:
        super().__init__()
        self.scot_model = scot_model
        self.physics = physics
        self.grid_size = int(grid_size)
        self.time_slices = max(2, int(time_slices))
        tensors = navier_stokes_grid_tensors(
            physics,
            self.grid_size,
            self.time_slices,
            next(scot_model.parameters()).device,
            dtype,
        )
        self.register_buffer("pixel_values", tensors["pixel_values"], persistent=False)
        self.register_buffer("target_grid", tensors["target_grid"], persistent=False)
        self.register_buffer("time_condition", tensors["time_values"], persistent=False)

    def forward_grid_stack(self) -> torch.Tensor:
        out = self.scot_model(pixel_values=self.pixel_values, time=self.time_condition, return_dict=True)
        field = out.output if hasattr(out, "output") else out[0]
        if field.dim() != 4:
            raise RuntimeError(f"Poseidon output must be [B,C,H,W], got {tuple(field.shape)}")
        return field[:, :1]

    @staticmethod
    def _sample_stack(stack: torch.Tensor, xt: torch.Tensor, t_max: float) -> torch.Tensor:
        # Avoid F.grid_sample's 5D path here. Some PyTorch/CUDA builds cannot
        # backpropagate through grid_sampler_3d_backward, which breaks PDE-loss
        # training for the Navier-Stokes time stack. The coordinates are sampled
        # points rather than trainable variables, so manual trilinear interpolation
        # keeps gradients to the Poseidon output grid while avoiding that op.
        field = stack.float()
        if field.dim() != 4:
            raise RuntimeError(f"Expected stack [T,C,H,W], got {tuple(field.shape)}")
        t_slices, channels, height, width = field.shape
        coords = xt.to(device=field.device, dtype=field.dtype)

        x = coords[:, 0].clamp(0.0, 1.0) * max(1, width - 1)
        y = coords[:, 1].clamp(0.0, 1.0) * max(1, height - 1)
        t = coords[:, 2].div(max(float(t_max), 1e-12)).clamp(0.0, 1.0) * max(1, t_slices - 1)

        x0 = torch.floor(x).to(torch.long)
        y0 = torch.floor(y).to(torch.long)
        t0 = torch.floor(t).to(torch.long)
        x1 = torch.clamp(x0 + 1, max=width - 1)
        y1 = torch.clamp(y0 + 1, max=height - 1)
        t1 = torch.clamp(t0 + 1, max=t_slices - 1)

        wx = (x - x0.to(dtype=field.dtype)).view(-1, 1)
        wy = (y - y0.to(dtype=field.dtype)).view(-1, 1)
        wt = (t - t0.to(dtype=field.dtype)).view(-1, 1)

        c000 = field[t0, :, y0, x0]
        c001 = field[t0, :, y0, x1]
        c010 = field[t0, :, y1, x0]
        c011 = field[t0, :, y1, x1]
        c100 = field[t1, :, y0, x0]
        c101 = field[t1, :, y0, x1]
        c110 = field[t1, :, y1, x0]
        c111 = field[t1, :, y1, x1]

        c00 = c000 * (1.0 - wx) + c001 * wx
        c01 = c010 * (1.0 - wx) + c011 * wx
        c10 = c100 * (1.0 - wx) + c101 * wx
        c11 = c110 * (1.0 - wx) + c111 * wx
        c0 = c00 * (1.0 - wy) + c01 * wy
        c1 = c10 * (1.0 - wy) + c11 * wy
        sampled = c0 * (1.0 - wt) + c1 * wt
        return sampled.reshape(-1, channels).to(dtype=xt.dtype)

    @staticmethod
    def _central_diff_xy(field: torch.Tensor, axis: str, spacing: float) -> torch.Tensor:
        if axis == "x":
            padded = F.pad(field, (1, 1, 0, 0), mode="replicate")
            return (padded[..., 2:] - padded[..., :-2]) / (2.0 * spacing)
        if axis == "y":
            padded = F.pad(field, (0, 0, 1, 1), mode="replicate")
            return (padded[..., 2:, :] - padded[..., :-2, :]) / (2.0 * spacing)
        raise ValueError(axis)

    @staticmethod
    def _central_diff_t(field: torch.Tensor, spacing: float) -> torch.Tensor:
        padded = torch.cat([field[:1], field, field[-1:]], dim=0)
        return (padded[2:] - padded[:-2]) / (2.0 * spacing)

    def derivative_grids(self, max_order: int) -> Dict[str, torch.Tensor]:
        field = self.forward_grid_stack().float()
        dx = 1.0 / max(1, self.grid_size - 1)
        dt = float(self.physics.cfg.t_max) / max(1, self.time_slices - 1)
        out: Dict[str, torch.Tensor] = {"u": field, self.physics.field_name: field}
        out["u_t"] = self._central_diff_t(field, dt)

        cur = field
        for order in range(1, int(max_order) + 1):
            cur = self._central_diff_xy(cur, "x", dx)
            out["u_x" if order == 1 else f"u_x{order}"] = cur

        cur = field
        for order in range(1, int(max_order) + 1):
            cur = self._central_diff_xy(cur, "y", dx)
            out["u_y" if order == 1 else f"u_y{order}"] = cur

        if "u_x2" in out:
            out["u_xx"] = out["u_x2"]
        if "u_y2" in out:
            out["u_yy"] = out["u_y2"]
        if "u_x3" in out:
            out["u_xxx"] = out["u_x3"]
        if "u_x4" in out:
            out["u_xxxx"] = out["u_x4"]
        return out

    def derivative_dict(self, xt: torch.Tensor, max_order: int) -> Dict[str, torch.Tensor]:
        return {
            key: self._sample_stack(value, xt, float(self.physics.cfg.t_max))
            for key, value in self.derivative_grids(max_order).items()
        }

    def forward(self, xt: torch.Tensor) -> torch.Tensor:
        return self._sample_stack(self.forward_grid_stack(), xt, float(self.physics.cfg.t_max))


def _load_scot_backbone(
    model_id: str,
    grid_size: int,
    device: torch.device,
    dtype_name: str,
    local_files_only: bool,
    allow_random_init: bool,
) -> Tuple[nn.Module, torch.dtype]:
    dtype = _dtype_from_name(dtype_name)
    try:
        from scOT.model import ScOT, ScOTConfig
    except ImportError as exc:  # pragma: no cover - depends on local env.
        raise ImportError(
            "Poseidon-L support requires the official scOT package. Install the "
            "camlab-ethz/poseidon package in the active venv."
        ) from exc

    config = ScOTConfig.from_pretrained(model_id, local_files_only=local_files_only)
    config.image_size = int(grid_size)
    config.num_channels = 4
    config.channel_slice_list_normalized_loss = None
    patch_size = int(config.patch_size[0] if isinstance(config.patch_size, (tuple, list)) else config.patch_size)
    patch_grid = max(1, int(grid_size) // max(1, patch_size))
    if int(config.window_size) > patch_grid:
        config.window_size = patch_grid

    try:
        scot_model = ScOT.from_pretrained(
            model_id,
            config=config,
            ignore_mismatched_sizes=True,
            local_files_only=local_files_only,
            torch_dtype=dtype,
        )
    except Exception:
        if not allow_random_init:
            raise
        scot_model = ScOT(config)
        scot_model.to(dtype=dtype)

    scot_model.to(device=device)
    _patch_scot_transformers_compat(scot_model)
    return scot_model, dtype


def load_poseidon_adapter(
    physics: ScalarPhysics,
    model_id: str,
    grid_size: int,
    time_slices: int,
    device: torch.device,
    dtype_name: str = "float16",
    trainable_scope: str = "recovery",
    local_files_only: bool = False,
    allow_random_init: bool = False,
) -> Tuple[nn.Module, PoseidonLoadInfo]:
    """Load Poseidon-L and select the adapter matching the equation geometry."""

    scot_model, dtype = _load_scot_backbone(
        model_id=model_id,
        grid_size=int(grid_size),
        device=device,
        dtype_name=dtype_name,
        local_files_only=local_files_only,
        allow_random_init=allow_random_init,
    )

    if isinstance(physics, NavierStokes2DPhysics):
        adapter: nn.Module = PoseidonNavierStokesAdapter(scot_model, physics, int(grid_size), int(time_slices), dtype)
        info_time_slices = max(2, int(time_slices))
    elif physics.spatial_dim == 1 and physics.has_time:
        adapter = PoseidonTime1DAdapter(scot_model, physics, int(grid_size), int(time_slices), dtype)
        info_time_slices = max(2, int(time_slices))
    elif physics.spatial_dim == 2 and not physics.has_time:
        adapter = PoseidonStatic2DAdapter(scot_model, physics, int(grid_size), dtype)
        info_time_slices = 1
    else:
        raise ValueError(f"Unsupported Poseidon adapter geometry for equation={physics.name!r}")

    adapter = adapter.to(device)
    set_poseidon_trainable(adapter, trainable_scope)
    info = PoseidonLoadInfo(
        model_id=model_id,
        grid_size=int(grid_size),
        time_slices=info_time_slices,
        dtype=str(dtype).replace("torch.", ""),
        trainable_scope=str(trainable_scope),
        num_parameters=sum(p.numel() for p in adapter.parameters()),
    )
    return adapter, info


def load_poseidon_darcy_adapter(
    physics: Darcy2DPhysics,
    model_id: str,
    grid_size: int,
    device: torch.device,
    dtype_name: str = "float16",
    trainable_scope: str = "recovery",
    local_files_only: bool = False,
    allow_random_init: bool = False,
) -> Tuple[PoseidonDarcyAdapter, PoseidonLoadInfo]:
    """Load Poseidon-L and adapt its recovery head to scalar Darcy output."""

    dtype = _dtype_from_name(dtype_name)
    try:
        from scOT.model import ScOT, ScOTConfig
    except ImportError as exc:  # pragma: no cover - depends on local env.
        raise ImportError(
            "Poseidon-L support requires the official scOT package. Install the "
            "camlab-ethz/poseidon package in the active venv."
        ) from exc

    config = ScOTConfig.from_pretrained(model_id, local_files_only=local_files_only)
    config.image_size = int(grid_size)
    config.num_channels = 4
    config.channel_slice_list_normalized_loss = None
    patch_size = int(config.patch_size[0] if isinstance(config.patch_size, (tuple, list)) else config.patch_size)
    patch_grid = max(1, int(grid_size) // max(1, patch_size))
    if int(config.window_size) > patch_grid:
        config.window_size = patch_grid

    try:
        scot_model = ScOT.from_pretrained(
            model_id,
            config=config,
            ignore_mismatched_sizes=True,
            local_files_only=local_files_only,
            torch_dtype=dtype,
        )
    except Exception:
        if not allow_random_init:
            raise
        scot_model = ScOT(config)
        scot_model.to(dtype=dtype)

    scot_model.to(device=device)
    _patch_scot_transformers_compat(scot_model)
    adapter = PoseidonDarcyAdapter(scot_model, physics, int(grid_size), dtype).to(device)
    set_poseidon_trainable(adapter, trainable_scope)
    info = PoseidonLoadInfo(
        model_id=model_id,
        grid_size=int(grid_size),
        time_slices=1,
        dtype=str(dtype).replace("torch.", ""),
        trainable_scope=str(trainable_scope),
        num_parameters=sum(p.numel() for p in adapter.parameters()),
    )
    return adapter, info


def load_poseidon_navier_stokes_adapter(
    physics: NavierStokes2DPhysics,
    model_id: str,
    grid_size: int,
    time_slices: int,
    device: torch.device,
    dtype_name: str = "float16",
    trainable_scope: str = "recovery",
    local_files_only: bool = False,
    allow_random_init: bool = False,
) -> Tuple[PoseidonNavierStokesAdapter, PoseidonLoadInfo]:
    dtype = _dtype_from_name(dtype_name)
    try:
        from scOT.model import ScOT, ScOTConfig
    except ImportError as exc:  # pragma: no cover - depends on local env.
        raise ImportError(
            "Poseidon-L support requires the official scOT package. Install the "
            "camlab-ethz/poseidon package in the active venv."
        ) from exc

    config = ScOTConfig.from_pretrained(model_id, local_files_only=local_files_only)
    config.image_size = int(grid_size)
    config.num_channels = 4
    config.channel_slice_list_normalized_loss = None
    patch_size = int(config.patch_size[0] if isinstance(config.patch_size, (tuple, list)) else config.patch_size)
    patch_grid = max(1, int(grid_size) // max(1, patch_size))
    if int(config.window_size) > patch_grid:
        config.window_size = patch_grid

    try:
        scot_model = ScOT.from_pretrained(
            model_id,
            config=config,
            ignore_mismatched_sizes=True,
            local_files_only=local_files_only,
            torch_dtype=dtype,
        )
    except Exception:
        if not allow_random_init:
            raise
        scot_model = ScOT(config)
        scot_model.to(dtype=dtype)

    scot_model.to(device=device)
    _patch_scot_transformers_compat(scot_model)
    adapter = PoseidonNavierStokesAdapter(scot_model, physics, int(grid_size), int(time_slices), dtype).to(device)
    set_poseidon_trainable(adapter, trainable_scope)
    info = PoseidonLoadInfo(
        model_id=model_id,
        grid_size=int(grid_size),
        time_slices=max(2, int(time_slices)),
        dtype=str(dtype).replace("torch.", ""),
        trainable_scope=str(trainable_scope),
        num_parameters=sum(p.numel() for p in adapter.parameters()),
    )
    return adapter, info


def _patch_scot_transformers_compat(scot_model: nn.Module) -> None:
    """Patch small API drift between official scOT and newer Transformers."""

    try:
        from transformers.models.swinv2.modeling_swinv2 import Swinv2Attention
    except Exception:  # pragma: no cover - import depends on transformers.
        Swinv2Attention = ()  # type: ignore[assignment]

    if not hasattr(scot_model, "get_head_mask"):
        def get_head_mask(self, head_mask, num_hidden_layers, is_attention_chunked=False):
            if head_mask is None:
                return [None] * int(num_hidden_layers)
            return head_mask

        scot_model.get_head_mask = types.MethodType(get_head_mask, scot_model)  # type: ignore[attr-defined]

    has_swinv2_attention = any(isinstance(module, Swinv2Attention) for module in scot_model.modules())
    if not has_swinv2_attention or getattr(Swinv2Attention, "_pcjc_forward_compat_patched", False):
        return

    original_forward = Swinv2Attention.forward

    def forward_compat(self, hidden_states, attention_mask=None, head_mask=None, output_attentions=False):
        try:
            return original_forward(
                self,
                hidden_states,
                attention_mask=attention_mask,
                head_mask=head_mask,
                output_attentions=output_attentions,
            )
        except TypeError:
            return original_forward(
                self,
                hidden_states,
                attention_mask=attention_mask,
                output_attentions=output_attentions,
            )

    # Patch the class, not each module instance. DataParallel replicas shallow-copy
    # module __dict__ entries, so an instance-level bound MethodType keeps replica
    # attention modules calling the original cuda:0 module.
    Swinv2Attention._pcjc_original_forward = original_forward  # type: ignore[attr-defined]
    Swinv2Attention.forward = forward_compat  # type: ignore[method-assign]
    Swinv2Attention._pcjc_forward_compat_patched = True  # type: ignore[attr-defined]


def set_poseidon_trainable(model: nn.Module, scope: str) -> None:
    """Select which Poseidon parameters are fine-tuned by FP32/QAT training."""

    key = str(scope).lower()
    for p in model.parameters():
        p.requires_grad_(False)
    if key in {"none", "frozen"}:
        return
    if key == "all":
        for p in model.parameters():
            p.requires_grad_(True)
        return

    train_tokens: Tuple[str, ...]
    if key == "recovery":
        train_tokens = ("recovery",)
    elif key in {"io", "embedding_recovery", "embed_recovery"}:
        train_tokens = ("embeddings", "recovery")
    elif key == "residual_recovery":
        train_tokens = ("residual_blocks", "recovery")
    else:
        raise ValueError(f"Unsupported Poseidon trainable scope: {scope!r}")

    for name, p in model.named_parameters():
        if any(token in name for token in train_tokens):
            p.requires_grad_(True)


def trainable_parameter_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
