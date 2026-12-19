"""Correctness-first continuous-source DMK-lite for free-space Coulomb.

The solver keeps the DMK telescoping kernel split, but evaluates every smooth
Gaussian band directly with tensor Gauss cubature. It does not
yet implement the short plane-wave translations or the upward/downward passes
needed for an asymptotically fast DMK implementation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product
from typing import Callable

import numpy as np
from numpy.typing import NDArray

from .density import DensityArray, LeafDensity, _evaluate, _quadrature_rule
from .kernels import CoulombKernelSplit
from .tree import OPEN


FloatArray = NDArray[np.float64]
RadialKernel = Callable[[FloatArray], FloatArray]


@dataclass(frozen=True)
class ContinuousDmk:
    """Apply ``1/r`` to first-kind Chebyshev densities on a dyadic tree.

    Smooth coarse and correction bands are continuous Gaussian convolutions;
    the singular local remainder is integrated with a Duffy transform when a
    target lies near the source leaf.
    """

    density: LeafDensity
    tolerance: float = 1.0e-10
    gaussian_order: int = 16
    source_quadrature_order: int = 16
    local_quadrature_order: int = 10
    kernel_splits: tuple[CoulombKernelSplit, ...] = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.density, LeafDensity):
            raise TypeError("density must be a LeafDensity")
        tree = self.density.tree
        tree.require_boundary(OPEN)
        if not np.isfinite(self.tolerance) or not 0.0 < self.tolerance < 1.0:
            raise ValueError("tolerance must lie strictly between zero and one")
        for name, value in (
            ("gaussian_order", self.gaussian_order),
            ("source_quadrature_order", self.source_quadrature_order),
            ("local_quadrature_order", self.local_quadrature_order),
        ):
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive int")
        if self.source_quadrature_order < self.density.order:
            raise ValueError("source_quadrature_order must cover every Chebyshev coefficient")
        if self.local_quadrature_order < self.density.order:
            raise ValueError("local_quadrature_order must cover every Chebyshev coefficient")

        splits = tuple(
            CoulombKernelSplit(
                root_width=tree.width,
                max_level=level,
                tolerance=self.tolerance,
                gaussian_order=self.gaussian_order,
            )
            for level in range(tree.max_level + 1)
        )
        object.__setattr__(self, "kernel_splits", splits)

    def apply(self, targets: FloatArray) -> DensityArray:
        """Return the free-space Coulomb potential at external xyz targets."""
        tree = self.density.tree
        local_targets = tree.local_coordinates(targets)
        coefficients_by_leaf = self.density.coefficients
        potential = np.zeros(local_targets.shape[0], dtype=coefficients_by_leaf.dtype)

        if not local_targets.shape[0]:
            return potential

        nodes, weights = _quadrature_rule(self.source_quadrature_order)
        x, y, z = np.meshgrid(nodes, nodes, nodes, indexing="ij")
        source_coordinates = np.stack((x.ravel(), y.ravel(), z.ravel()), axis=1)
        wx, wy, wz = np.meshgrid(weights, weights, weights, indexing="ij")
        quadrature_weights = (wx * wy * wz).ravel()

        for coefficients, center, width, level in zip(
            coefficients_by_leaf,
            tree.local_centers,
            tree.widths,
            tree.levels,
            strict=True,
        ):
            half_width = 0.5 * width
            source_points = center[None, :] + half_width * source_coordinates
            weighted_density = (
                half_width**3
                * quadrature_weights
                * _evaluate(coefficients, source_coordinates)
            )
            distances = np.linalg.norm(
                local_targets[:, None, :] - source_points[None, :, :], axis=2
            )
            split = self.kernel_splits[level]
            potential += split.coarse_kernel(distances) @ weighted_density

            box_distances = _distances_to_box(local_targets, center, width)
            for band in split.correction_bands:
                selected = box_distances <= band.cutoff_radius
                if np.any(selected):
                    potential[selected] += band.evaluate(distances[selected]) @ weighted_density

            for target_index in np.flatnonzero(
                box_distances <= split.local_cutoff_radius
            ):
                potential[target_index] += _local_remainder_integral(
                    coefficients,
                    center,
                    float(width),
                    local_targets[target_index],
                    split.local_kernel,
                    self.local_quadrature_order,
                )
        return potential


def _distances_to_box(targets: FloatArray, center: FloatArray, width: float) -> FloatArray:
    half_width = 0.5 * width
    displacement = np.maximum(
        np.maximum(center[None, :] - half_width - targets, targets - center[None, :] - half_width),
        0.0,
    )
    return np.linalg.norm(displacement, axis=1)


def _local_remainder_integral(
    coefficients: DensityArray,
    center: FloatArray,
    width: float,
    target: FloatArray,
    kernel: RadialKernel,
    order: int,
) -> np.generic:
    half_width = 0.5 * width
    lower = center - half_width
    upper = center + half_width
    distance = np.linalg.norm(np.maximum(np.maximum(lower - target, target - upper), 0.0))
    if distance <= width:
        return _duffy_local_integral(coefficients, center, width, target, kernel, order)
    return _smooth_local_integral(coefficients, center, width, target, kernel, order)


def _smooth_local_integral(
    coefficients: DensityArray,
    center: FloatArray,
    width: float,
    target: FloatArray,
    kernel: RadialKernel,
    order: int,
) -> np.generic:
    nodes, weights = _quadrature_rule(order)
    x, y, z = np.meshgrid(nodes, nodes, nodes, indexing="ij")
    source_coordinates = np.stack((x.ravel(), y.ravel(), z.ravel()), axis=1)
    wx, wy, wz = np.meshgrid(weights, weights, weights, indexing="ij")
    volume_weights = (0.5 * width) ** 3 * (wx * wy * wz).ravel()
    source_points = center[None, :] + 0.5 * width * source_coordinates
    distances = np.linalg.norm(source_points - target[None, :], axis=1)
    return np.sum(
        volume_weights
        * kernel(distances)
        * _evaluate(coefficients, source_coordinates)
    )


def _duffy_local_integral(
    coefficients: DensityArray,
    center: FloatArray,
    width: float,
    target: FloatArray,
    kernel: RadialKernel,
    order: int,
) -> np.generic:
    """Integrate a singular leaf by splitting at the target into Duffy charts."""
    nodes, weights = _quadrature_rule(order)
    unit_nodes = 0.5 * (nodes + 1.0)
    unit_weights = 0.5 * weights
    u, v, w = np.meshgrid(unit_nodes, unit_nodes, unit_nodes, indexing="ij")
    wu, wv, ww = np.meshgrid(unit_weights, unit_weights, unit_weights, indexing="ij")
    u = u.ravel()
    v = v.ravel()
    w = w.ravel()
    tensor_weights = (wu * wv * ww).ravel()

    half_width = 0.5 * width
    lower = center - half_width
    upper = center + half_width
    anchor = np.clip(target, lower, upper)
    negative_lengths = anchor - lower
    positive_lengths = upper - anchor
    result = np.zeros((), dtype=coefficients.dtype)

    for positive in product((False, True), repeat=3):
        lengths = np.array(
            [positive_lengths[axis] if positive[axis] else negative_lengths[axis] for axis in range(3)]
        )
        if np.any(lengths == 0.0):
            continue
        signs = np.array([1.0 if direction else -1.0 for direction in positive])
        chart_volume = float(np.prod(lengths))

        for dominant in range(3):
            remaining = [axis for axis in range(3) if axis != dominant]
            normalized = np.empty((u.size, 3), dtype=np.float64)
            normalized[:, dominant] = u
            normalized[:, remaining[0]] = u * v
            normalized[:, remaining[1]] = u * w
            points = anchor[None, :] + normalized * (signs * lengths)[None, :]
            distances = np.linalg.norm(points - target[None, :], axis=1)
            jacobian = chart_volume * np.square(u)
            source_coordinates = (points - center[None, :]) / half_width
            result += np.sum(
                tensor_weights
                * jacobian
                * kernel(distances)
                * _evaluate(coefficients, source_coordinates)
            )
    return result[()]
