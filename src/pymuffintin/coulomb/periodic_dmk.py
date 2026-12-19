"""Cubic-periodic reference: dense Ewald sum in the cell's local frame."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import partial
from itertools import product
from math import log, pi, sqrt

import numpy as np
from numpy.typing import NDArray

from pymuffintin.tensor import contract

from .density import LeafDensity
from .dmk import _local_remainder_integral
from .kernels import GaussianBand, _tail_kernel
from .tree import PERIODIC, FloatArray


@dataclass(frozen=True)
class _PeriodicEwald:
    """Zero-mean periodic Green function for a bounded net charge residual.

    charge_tolerance is the tree quadrature budget in electrons per cell;
    if omitted, the solver tolerance is used. The caller's field is unchanged.
    """

    density: LeafDensity
    tolerance: float = 1.0e-10
    source_quadrature_order: int = 16
    charge_tolerance: float | None = None
    pre_removal_charge: float | complex = field(init=False)
    ewald_alpha: float = field(init=False)
    reciprocal_order: int = field(init=False)
    wave_numbers: FloatArray = field(init=False)
    reciprocal_coefficients: NDArray[np.complex128] = field(init=False)

    def _prepare_ewald(self, coarse: GaussianBand | None) -> None:
        tree = self.density.tree
        tree.require_boundary(PERIODIC)
        if not 0.0 < self.tolerance < 1.0:
            raise ValueError("tolerance must lie strictly between zero and one")
        logarithm = -log(self.tolerance)
        alpha = sqrt(logarithm) / tree.width if coarse is None else coarse.upper
        reciprocal_order = int(np.ceil(sqrt(logarithm) * alpha * tree.width / pi))
        minimum = max(self.density.order, 2 * reciprocal_order)
        if type(self.source_quadrature_order) is not int or self.source_quadrature_order < minimum:
            raise ValueError(f"source_quadrature_order must be an integer of at least {minimum}")
        bound = self.tolerance if self.charge_tolerance is None else self.charge_tolerance
        density, charge = self.density.neutralized(bound)
        object.__setattr__(self, "pre_removal_charge", charge)
        object.__setattr__(self, "density", density)

        indices = np.arange(-reciprocal_order, reciprocal_order + 1)
        wave_numbers = 2 * pi * indices / tree.width
        rho_hat = density.fourier_tensor(wave_numbers, self.source_quadrature_order)
        k2 = wave_numbers**2
        squared = k2[:, None, None] + k2[None, :, None] + k2
        green = np.zeros_like(squared)
        nonzero = squared > 0
        green[nonzero] = (
            (4 * pi / tree.width**3)
            * np.exp(-squared[nonzero] / (4 * alpha**2))
            / squared[nonzero]
        )
        object.__setattr__(self, "ewald_alpha", alpha)
        object.__setattr__(self, "reciprocal_order", reciprocal_order)
        object.__setattr__(self, "wave_numbers", wave_numbers)
        object.__setattr__(self, "reciprocal_coefficients", green * rho_hat)


@dataclass(frozen=True)
class PeriodicDmk(_PeriodicEwald):
    """Direct periodic Ewald oracle with pointwise real-space cubature."""

    local_quadrature_order: int = 10

    def __post_init__(self) -> None:
        minimum = self.density.order
        if type(self.local_quadrature_order) is not int or self.local_quadrature_order < minimum:
            raise ValueError(f"local_quadrature_order must be an integer of at least {minimum}")
        self._prepare_ewald(None)

    def apply(self, targets: FloatArray) -> NDArray[np.complex128]:
        """Return the potential at Cartesian targets."""
        tree = self.density.tree
        local = tree.local_coordinates(targets)
        potential = self._reciprocal_space(local)
        kernel = partial(_tail_kernel, self.ewald_alpha)
        # The reference sums images up to one cell width from the root.
        for image in product(range(-2, 3), repeat=3):
            shifted = tree.local_centers + tree.width * np.asarray(image)
            gap = np.abs(shifted - 0.5 * tree.width) - 0.5 * (tree.widths[:, None] + tree.width)
            near = np.linalg.norm(np.maximum(gap, 0), axis=1) <= tree.width
            for row in np.flatnonzero(near):
                for index, target in enumerate(local):
                    potential[index] += _local_remainder_integral(
                        self.density.coefficients[row], shifted[row], tree.widths[row],
                        target, kernel, self.local_quadrature_order,
                    )
        return potential

    def _reciprocal_space(self, targets: FloatArray) -> NDArray[np.complex128]:
        phases = np.exp(1j * targets[:, :, None] * self.wave_numbers)
        return contract(
            "ti,tj,tk,ijk->t",
            phases[:, 0], phases[:, 1], phases[:, 2], self.reciprocal_coefficients,
        )
