"""Gaussian telescoping split of the three-dimensional Coulomb kernel."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from math import ceil, inf, log, log10, pi, sqrt

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.special import erf, erfc, roots_legendre

from pymuffintin.tensor import contract

from .density import _nodes


FloatArray = NDArray[np.float64]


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


@lru_cache(maxsize=8)
def _tail_rule(tolerance: float) -> tuple[FloatArray, FloatArray]:
    """Integrate (2/sqrt(pi)) u du in the inverse dimensionless Gaussian scale."""
    upper = 2.0 / sqrt(-log(tolerance))
    # A target near a face can have a thin transition at u = distance to face.
    # Geometric panels resolve it; each smaller panel carries less weight.
    panels = 12 + max(0, ceil(log(2.0 * upper) / log(3.0)))
    edges = upper * 3.0 ** np.arange(-panels, 1)
    nodes = [0.5 * edges[:1]]
    weights = [edges[:1]]
    for panel, (left, right) in enumerate(zip(edges[:-1], edges[1:])):
        x, w = roots_legendre(min(16, 5 + panel))
        half = 0.5 * (right - left)
        nodes.append(0.5 * (right + left) + half * x)
        weights.append(half * w)
    u = np.concatenate(nodes)
    return u, (2.0 / sqrt(pi)) * u * np.concatenate(weights)


def _tail_moments(order: int, offsets: FloatArray, u: FloatArray) -> FloatArray:
    """Integrate exp(-v²) T_a(2d + 2uv) over the source interval in v.

    Offsets d are measured from the source center in units of its width.
    The returned axes are offset, inverse Gaussian scale, and degree a.
    """
    # |v| > 6 contributes less than 4e-17 even before multiplication by u.
    reach = 6.0 * u
    d = offsets[:, None]
    left = np.clip(-0.5 - d, -reach, reach) / u
    right = np.clip(0.5 - d, -reach, reach) / u
    target, gaussian = np.nonzero(left < right)
    lo, hi = left[target, gaussian], right[target, gaussian]
    half = 0.5 * (hi - lo)
    # Keep at least 76 degrees of quadrature exactness for exp(-v²) after T_a.
    x, w = roots_legendre(38 + (order + 1) // 2)
    v = lo[:, None] + half[:, None] * (1.0 + x)
    weighted = half[:, None] * w * np.exp(-np.square(v))
    xi = 2.0 * np.clip(offsets[target, None] + u[gaussian, None] * v, -0.5, 0.5)

    moments = np.zeros((len(offsets), len(u), order), dtype=np.float64)
    moments[target, gaussian, 0] = weighted.sum(axis=-1)
    if order > 1:
        moments[target, gaussian, 1] = contract("iq,iq->i", weighted, xi)
        twice_xi = 2.0 * xi
        previous, current = 1.0, xi
        for degree in range(2, order):
            previous, current = current, twice_xi * current - previous
            moments[target, gaussian, degree] = contract("iq,iq->i", weighted, current)
    return moments


# The common terminal box has width H. Beyond two H the omitted tail is
# exponentially small; centers three coarse indices apart have gap >= 2H.
_TAIL_SHIFTS = np.arange(-2, 3)


@lru_cache(maxsize=16)
def _tail_tables(
    order: int, tolerance: float, source_scale: int, target_scale: int
) -> FloatArray:
    """1D coefficient-to-node maps, independent of the absolute level.

    The two scales count source and target boxes per H. One scale is 1.
    Within each shift the fine subindex varies fastest, as in the stencil.
    """
    a, b = source_scale, target_scale
    centers = (
        a * (_TAIL_SHIFTS[:, None] + (np.arange(b) + 0.5) / b)
        - (np.arange(a) + 0.5)
    )
    offsets = centers.reshape(-1, 1) + (0.5 * a / b) * _nodes(order)
    u, _ = _tail_rule(tolerance)
    # d is in source widths; convert inverse Gaussian length from H to
    # those units as well. The dimensional prefactor remains H².
    table = _tail_moments(order, offsets.ravel(), a * u)
    return table.reshape(-1, order, len(u), order).transpose(0, 2, 1, 3)
