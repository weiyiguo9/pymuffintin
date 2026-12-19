"""Array-based free-space DMK over the source tree and target cell paths."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import partial
from math import log, sqrt

import numpy as np

from pymuffintin.tensor import contract

from .density import DensityArray, LeafDensity, _dct_scale, _gram, _nodes
from .dmk import _local_remainder_integral
from .kernels import CoulombKernelSplit, GaussianBand, _tail_kernel
from .tree import OPEN, AdaptiveTree, FloatArray, IntArray


@dataclass(frozen=True)
class FastDmkWork:
    """Logical work performed by one :meth:`FastDmk.apply_with_work` call."""

    leaf_source_transforms: int
    upward_translations: int
    same_level_translations: int
    downward_interpolations: int
    target_interpolations: int
    local_remainder_evaluations: int

    @property
    def total_translations(self) -> int:
        return (
            self.upward_translations
            + self.same_level_translations
            + self.downward_interpolations
        )

    @property
    def total(self) -> int:
        return (
            self.leaf_source_transforms
            + self.total_translations
            + self.target_interpolations
            + self.local_remainder_evaluations
        )


@dataclass(frozen=True)
class FastDmk:
    """Free-space application, including targets outside the source cell."""

    density: LeafDensity
    tolerance: float = 1.0e-10
    gaussian_order: int = 16
    local_quadrature_order: int = 10
    kernel_split: CoulombKernelSplit = field(init=False)

    def __post_init__(self) -> None:
        tree = self.density.tree
        tree.require_boundary(OPEN)
        if (
            type(self.local_quadrature_order) is not int
            or self.local_quadrature_order < self.density.order
        ):
            raise ValueError("local_quadrature_order must cover the leaf polynomial order")
        split = CoulombKernelSplit(
            tree.width, tree.max_level, self.tolerance, self.gaussian_order
        )
        object.__setattr__(self, "kernel_split", split)

    def apply(self, targets: FloatArray) -> DensityArray:
        """Return the free-space Coulomb potential at Cartesian targets."""
        potential, _ = self.apply_with_work(targets)
        return potential

    def apply_with_work(self, targets: FloatArray) -> tuple[DensityArray, FastDmkWork]:
        split = self.kernel_split
        return _real_space(
            self.density, self.density.tree.local_coordinates(targets),
            split.correction_bands, split.coarse_band, split.proxy_order(self.density.order),
            self.local_quadrature_order, self.tolerance,
        )


def _lagrange_matrix(nodes: FloatArray, points: FloatArray) -> FloatArray:
    """Barycentric cardinal functions of ascending first-kind nodes."""
    weights = (-1.0) ** np.arange(nodes.size) * np.sqrt(1.0 - nodes**2)
    delta = points[..., None] - nodes
    hits = delta == 0.0
    values = weights / np.where(hits, 1.0, delta)
    values = np.where(hits.any(axis=-1, keepdims=True), hits, values)
    return values / values.sum(axis=-1, keepdims=True)


def _source_hierarchy(
    density: LeafDensity, nodes: FloatArray, transfer: FloatArray
) -> list[DensityArray]:
    """Integrate cardinal functions exactly and sum contiguous child blocks."""
    tree = density.tree
    q = nodes.size
    basis = np.polynomial.chebyshev.chebvander(nodes, q - 1)
    # T_k(-cos(theta)) already includes the odd-mode sign of the DCT-II.
    moments = (basis * (np.abs(_dct_scale(q)) / q)) @ _gram(q, density.order)
    upward = transfer.reshape(2 * q, q).T
    levels = []
    for layer in reversed(tree.layers):
        values = np.empty((len(layer.indices), q, q, q), dtype=density.coefficients.dtype)
        leaf = layer.leaf_ids >= 0
        ids = layer.leaf_ids[leaf]
        if ids.size:
            equivalents = contract(
                "ia,jb,kc,nabc->nijk", moments, moments, moments, density.coefficients[ids]
            )
            values[leaf] = (0.5 * tree.widths[ids, None, None, None]) ** 3 * equivalents
        if levels:
            # Interleave each child bit with its corresponding nodal index.
            children = levels[-1].reshape(-1, 2, 2, 2, q, q, q)
            cube = children.transpose(0, 1, 4, 2, 5, 3, 6).reshape(-1, 2 * q, 2 * q, 2 * q)
            values[~leaf] = contract("ia,jb,kc,nabc->nijk", upward, upward, upward, cube)
        levels.append(values)
    return levels[::-1]


def _translate_band(
    sources: DensityArray,
    cells: IntArray,
    targets: IntArray,
    tree: AdaptiveTree,
    level: int,
    band: GaussianBand,
    nodes: FloatArray,
) -> tuple[DensityArray, int]:
    """Sweep x, y, z through mixed source/target cells without a 3D pair list.

    After x the active rows are (target x, source y, source z); after y
    they are (target x, target y, source z). Discard missing target prefixes
    before the next sweep. Each image keeps its unwrapped displacement.
    """
    side = 1 << level
    width = tree.width / side
    q = nodes.size
    values = sources[:, None]
    work = 0
    # The unbounded band starts from one open root, so only displacements
    # present in the target coordinates need matrices.
    unbounded = np.isinf(band.cutoff_radius)
    if unbounded:
        shifts = np.unique(targets)
    else:
        radius = int(band.cutoff_radius / width) + 1
        shifts = np.arange(-radius, radius + 1)
    distances = shifts[:, None, None] + 0.5 * (nodes[:, None] - nodes)
    matrices = np.exp(-np.square(
        (width * band.nodes[None, :, None, None]) * distances[:, None]
    ))
    for axis in range(3):
        offsets = np.unique(targets[:, axis]) if unbounded else shifts
        axis_matrices = matrices[np.searchsorted(shifts, offsets)] if unbounded else matrices
        candidates = np.repeat(cells, offsets.size, axis=0)
        candidates[:, axis] += np.tile(offsets, len(cells))
        if tree.periodic[axis]:
            candidates[:, axis] %= side

        prefixes = np.concatenate((candidates, targets))[:, :axis + 1]
        unique, inverse = np.unique(prefixes, axis=0, return_inverse=True)
        target_rows = np.full(len(unique), -1, dtype=np.int64)
        target_rows[inverse[len(candidates):]] = np.arange(len(targets))
        destination = target_rows[inverse[:len(candidates)]]
        active = np.flatnonzero(destination >= 0)
        if not active.size:
            return np.zeros((len(targets), q, q, q), dtype=sources.dtype), work
        if axis < 2:
            cells, rows = np.unique(candidates[active], axis=0, return_inverse=True)
        else:
            cells, rows = targets, destination[active]
        work += active.size

        result = np.zeros((len(cells), band.nodes.size, q, q, q), dtype=sources.dtype)
        inputs = np.moveaxis(values, axis + 2, 2)
        outputs = np.moveaxis(result, axis + 2, 2)
        # Bound scratch for gathered tensors; all quadrature nodes stay batched.
        batch = max(1, (1 << 21) // (q**3 * band.nodes.size))
        for start in range(0, active.size, batch):
            block = slice(start, start + batch)
            src, shift = np.divmod(active[block], offsets.size)
            data = inputs[src].reshape(len(src), values.shape[1], q, q * q)
            products = axis_matrices[shift] @ data
            np.add.at(outputs, rows[block], products.reshape(len(src), -1, q, q, q))
        values = result
    return contract("g,ngijk->nijk", band.weights, values), work


def _add_local_remainders(
    potential: DensityArray,
    density: LeafDensity,
    targets: FloatArray,
    bands: tuple[GaussianBand, ...],
    order: int,
    tolerance: float,
) -> int:
    """Locate source leaves by level for the point-target cubature."""
    tree = density.tree
    count = 0
    for level, layer in enumerate(tree.layers):
        if not np.any(layer.leaf_ids >= 0):
            continue
        side = 1 << level
        width = tree.width / side
        scale = bands[level].upper
        cutoff = sqrt(-log(tolerance)) / scale
        radius = int(cutoff / width) + 1
        offsets = np.indices((2 * radius + 1,) * 3).reshape(3, -1).T - radius
        cells = np.floor(targets / width).astype(np.int64)[:, None, :] + offsets
        centers = (cells + 0.5) * width
        gap = np.maximum(np.abs(targets[:, None, :] - centers) - 0.5 * width, 0)
        np.remainder(cells, side, out=cells, where=tree.periodic)
        inside = np.all((cells >= 0) & (cells < side), axis=2)
        indices, shifts = np.nonzero(inside & (np.linalg.norm(gap, axis=2) <= cutoff))
        rows = layer.lookup(cells[indices, shifts])
        ids = np.where(rows >= 0, layer.leaf_ids[rows], -1)
        kernel = partial(_tail_kernel, scale)
        for pair in np.flatnonzero(ids >= 0):
            index = indices[pair]
            potential[index] += _local_remainder_integral(
                density.coefficients[ids[pair]], centers[index, shifts[pair]], width,
                targets[index], kernel, order,
            )
            count += 1
    return count


def _real_space(
    density: LeafDensity,
    targets: FloatArray,
    bands: tuple[GaussianBand, ...],
    coarse: GaussianBand | None,
    interpolation_order: int,
    local_quadrature_order: int,
    tolerance: float,
) -> tuple[DensityArray, FastDmkWork]:
    tree = density.tree
    nleaf = tree.levels.size
    if not len(targets):
        return np.empty(0, dtype=density.coefficients.dtype), FastDmkWork(nleaf, 0, 0, 0, 0, 0)
    nodes = _nodes(interpolation_order)
    transfer = _lagrange_matrix(nodes, 0.5 * (nodes + np.array([[-1.0], [1.0]])))
    sources = _source_hierarchy(density, nodes, transfer)
    upward = sum(len(values) for values in sources[1:])
    downward = translations = 0
    for level, layer in enumerate(tree.layers):
        width = tree.width / (1 << level)
        grid = np.floor(targets / width).astype(np.int64)
        cells, target_ids = np.unique(grid, axis=0, return_inverse=True)
        values, count = _translate_band(
            sources[level], layer.indices, cells, tree, level, bands[level], nodes
        )
        translations += count
        if level > 0:
            # Sorted unique parents have exactly the previous level's row order.
            _, parents = np.unique(cells >> 1, axis=0, return_inverse=True)
            x, y, z = (cells & 1).T
            values += contract(
                "nia,njb,nkc,nabc->nijk",
                transfer[x], transfer[y], transfer[z], parent_values[parents],
            )
            downward += len(cells)
        elif coarse is not None:
            far, count = _translate_band(sources[0], layer.indices, cells, tree, 0, coarse, nodes)
            translations += count
            values += far
        parent_values = values

    xi = 2 * (targets / width - grid) - 1
    basis = _lagrange_matrix(nodes, xi)
    potential = contract(
        "na,nb,nc,nabc->n", basis[:, 0], basis[:, 1], basis[:, 2], values[target_ids]
    )
    local = _add_local_remainders(
        potential, density, targets, bands, local_quadrature_order, tolerance
    )
    return potential, FastDmkWork(nleaf, upward, translations, downward, len(targets), local)
