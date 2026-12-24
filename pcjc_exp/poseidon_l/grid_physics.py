"""Grid-operator physics hooks for Poseidon-L experiments."""

from __future__ import annotations

from typing import Dict, List, Tuple

import torch
from torch import nn

from ..pcjc import PDECodebookGenerator
from ..physics import (
    Burgers1DPhysics,
    Darcy2DPhysics,
    HJB1DPhysics,
    Heat1DPhysics,
    NavierStokes2DPhysics,
    Poisson2DPhysics,
    ScalarPhysics,
)


class _PoseidonGridDerivativeMixin:
    """Mixin that lets PDE code consume adapter-supplied finite-difference jets."""

    def __init__(self, base: ScalarPhysics):
        super().__init__(base.cfg)

    def derivatives(self, model: nn.Module, xt: torch.Tensor, max_x_order: int = 4) -> Dict[str, torch.Tensor]:
        if hasattr(model, "derivative_dict"):
            return model.derivative_dict(xt, max_x_order)
        return super().derivatives(model, xt, max_x_order=max_x_order)


class PoseidonBurgersGridPhysics(_PoseidonGridDerivativeMixin, Burgers1DPhysics):
    """Burgers physics using Poseidon output-stack finite differences."""


class PoseidonPoissonGridPhysics(_PoseidonGridDerivativeMixin, Poisson2DPhysics):
    """Poisson physics using Poseidon output-grid finite differences."""


class PoseidonHeatGridPhysics(_PoseidonGridDerivativeMixin, Heat1DPhysics):
    """Heat physics using Poseidon output-stack finite differences."""


class PoseidonHJBGridPhysics(_PoseidonGridDerivativeMixin, HJB1DPhysics):
    """HJB physics using Poseidon output-stack finite differences."""


class PoseidonDarcyGridPhysics(_PoseidonGridDerivativeMixin, Darcy2DPhysics):
    """Darcy physics using Poseidon output-grid finite differences."""


class PoseidonNavierStokesGridPhysics(_PoseidonGridDerivativeMixin, NavierStokes2DPhysics):
    """Navier-Stokes physics using Poseidon output-stack finite differences."""


def create_poseidon_grid_physics(base: ScalarPhysics) -> ScalarPhysics:
    """Return the Poseidon finite-difference physics wrapper for a base equation."""

    if isinstance(base, Burgers1DPhysics):
        return PoseidonBurgersGridPhysics(base)
    if isinstance(base, Poisson2DPhysics):
        return PoseidonPoissonGridPhysics(base)
    if isinstance(base, Heat1DPhysics):
        return PoseidonHeatGridPhysics(base)
    if isinstance(base, HJB1DPhysics):
        return PoseidonHJBGridPhysics(base)
    if isinstance(base, Darcy2DPhysics):
        return PoseidonDarcyGridPhysics(base)
    if isinstance(base, NavierStokes2DPhysics):
        return PoseidonNavierStokesGridPhysics(base)
    raise TypeError(type(base))


class PoseidonPDECodebookGenerator(PDECodebookGenerator):
    """PCJC generator variant that reads Poseidon grid finite-difference jets."""

    def _base_jet_variables(
        self,
        model: nn.Module,
        xt: torch.Tensor,
        max_order: int,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor], List[Tuple[str, torch.Tensor, Tuple[int, int, int]]]]:
        if not hasattr(model, "derivative_dict"):
            return super()._base_jet_variables(model, xt, max_order)

        xt_req = xt.detach().clone().requires_grad_(True)
        d = model.derivative_dict(xt_req, max_order)
        base_vars: List[Tuple[str, torch.Tensor, Tuple[int, int, int]]] = [("u", d["u"], (1, 0, 0))]
        for coord in self.physics.spatial_coord_names:
            for order in range(1, int(max_order) + 1):
                key = f"u_{coord}" if order == 1 else f"u_{coord}{order}"
                if key in d:
                    base_vars.append((key, d[key], (1, -order, 0)))
        return xt_req, d, base_vars
