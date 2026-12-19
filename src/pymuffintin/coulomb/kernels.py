"""Gaussian telescoping split of the three-dimensional Coulomb kernel."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import ceil, inf, log, log10, pi, sqrt

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.special import erf, erfc


def _tail_kernel(scale: float, radii: NDArray[np.float64]) -> NDArray[np.float64]:
    """Complementary kernel, retaining the singularity at the origin."""
    return np.divide(erfc(scale * radii), radii, out=np.full_like(radii, inf), where=radii != 0)


@dataclass(frozen=True)
class GaussianBand:
    """A quadrature approximation to one interval of the Gaussian integral."""

    lower: float
    upper: float
    nodes: NDArray[np.float64]
    weights: NDArray[np.float64]
    cutoff_radius: float

    def evaluate(self, distances: ArrayLike) -> NDArray[np.float64]:
        """Evaluate this (untruncated) Gaussian band at non-negative distances."""
        radii = np.asarray(distances, dtype=np.float64)
        if np.any(radii < 0.0):
            raise ValueError("distances must be non-negative")
        return np.sum(
            self.weights * np.exp(-np.square(radii[..., None] * self.nodes)),
            axis=-1,
        )


@dataclass(frozen=True)
class CoulombKernelSplit:
    """Dyadic Gaussian-band split of ``1/r`` for a 3D multilevel hierarchy.

    With s = sqrt(-log(tolerance)), a correction on a cell of width h
    covers [s/(4h), s/(2h)]. This keeps the Gaussian interpolation cost
    independent of the level. Its cutoff is 4h and the leaf tail's is 2h.
    """

    root_width: float
    max_level: int
    tolerance: float = 1.0e-12
    gaussian_order: int = 16
    coarse_band: GaussianBand = field(init=False)
    correction_bands: tuple[GaussianBand, ...] = field(init=False)
    terminal_scale: float = field(init=False)
    local_cutoff_radius: float = field(init=False)

    def __post_init__(self) -> None:
        if not np.isfinite(self.root_width) or self.root_width <= 0.0:
            raise ValueError("root_width must be a finite positive float")
        if isinstance(self.max_level, bool) or not isinstance(self.max_level, int):
            raise TypeError("max_level must be an integer")
        if self.max_level < 0:
            raise ValueError("max_level must be non-negative")
        if not np.isfinite(self.tolerance) or not 0.0 < self.tolerance < 1.0:
            raise ValueError("tolerance must be finite and lie strictly between zero and one")
        if isinstance(self.gaussian_order, bool) or not isinstance(self.gaussian_order, int):
            raise TypeError("gaussian_order must be an integer")
        if self.gaussian_order < 1:
            raise ValueError("gaussian_order must be positive")

        root_scale = sqrt(-log(self.tolerance)) / (4 * self.root_width)
        coarse = _make_gaussian_band(0.0, root_scale, inf, self.gaussian_order)
        corrections = tuple(
            _make_gaussian_band(
                root_scale * 2.0**level,
                root_scale * 2.0 ** (level + 1),
                4 * self.root_width / 2**level,
                self.gaussian_order,
            )
            for level in range(self.max_level + 1)
        )
        terminal_scale = root_scale * 2.0 ** (self.max_level + 1)

        object.__setattr__(self, "coarse_band", coarse)
        object.__setattr__(self, "correction_bands", corrections)
        object.__setattr__(self, "terminal_scale", terminal_scale)
        object.__setattr__(
            self,
            "local_cutoff_radius",
            2 * self.root_width / 2**self.max_level,
        )

    def proxy_order(self, leaf_order: int) -> int:
        """Two nodes per decimal digit for the soft bands (16 at 1e-8, 20 at 1e-10)."""
        return max(leaf_order, 2 * ceil(-log10(self.tolerance)))

    @property
    def bands(self) -> tuple[GaussianBand, ...]:
        """All Gaussian bands, ordered from global coarse to finest correction."""
        return (self.coarse_band, *self.correction_bands)

    def local_kernel(self, distances: ArrayLike) -> NDArray[np.float64]:
        """Evaluate ``erfc(terminal_scale * r) / r`` without truncation.

        The value at zero remains infinite: treatment of the singular cell
        belongs to the downstream DMK discretization rather than this split.
        """
        radii = np.asarray(distances, dtype=np.float64)
        if np.any(radii < 0.0):
            raise ValueError("distances must be non-negative")
        return _tail_kernel(self.terminal_scale, radii)

    def coarse_kernel(self, distances: ArrayLike) -> NDArray[np.float64]:
        """Evaluate the exact coarse kernel ``erf(t_0 r) / r``."""
        radii = np.asarray(distances, dtype=np.float64)
        if np.any(radii < 0.0):
            raise ValueError("distances must be non-negative")
        result = np.empty_like(radii)
        zero = radii == 0.0
        root_scale = self.coarse_band.upper
        result[zero] = 2.0 * root_scale / sqrt(pi)
        scaled = root_scale * radii[~zero]
        result[~zero] = erf(scaled) / radii[~zero]
        return result

    def reconstruct(self, r: ArrayLike) -> NDArray[np.float64]:
        """Reconstruct the split kernel at strictly positive radii."""
        radii = np.asarray(r, dtype=np.float64)
        if np.any(radii <= 0.0):
            raise ValueError("reconstruct requires strictly positive radii")
        corrections = sum(
            (band.evaluate(radii) for band in self.correction_bands),
            np.zeros_like(radii),
        )
        return self.coarse_kernel(radii) + corrections + self.local_kernel(radii)


def _make_gaussian_band(
    lower: float, upper: float, cutoff_radius: float, order: int
) -> GaussianBand:
    abscissae, quadrature_weights = np.polynomial.legendre.leggauss(order)
    half_width = 0.5 * (upper - lower)
    midpoint = 0.5 * (upper + lower)
    nodes = midpoint + half_width * abscissae
    weights = (2.0 / sqrt(pi)) * half_width * quadrature_weights
    return GaussianBand(lower, upper, nodes, weights, cutoff_radius)
