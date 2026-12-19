"""Array-based free-space DMK over the source tree and target cell paths."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

from pymuffintin.tensor import contract

from .density import DensityArray, LeafDensity, LeafField, _dct_scale, _gram, _nodes
from .kernels import (
    CoulombKernelSplit,
    GaussianBand,
    _TAIL_SHIFTS,
    _tail_moments,
    _tail_rule,
    _tail_tables,
)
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
    kernel_split: CoulombKernelSplit = field(init=False)

    def __post_init__(self) -> None:
        tree = self.density.tree
        tree.require_boundary(OPEN)
        split = CoulombKernelSplit(
            tree.width, tree.max_level, self.tolerance, self.gaussian_order
        )
        object.__setattr__(self, "kernel_split", split)

    def solve(self) -> LeafField:
        """Return the potential interpolant on the source tree."""
        values, _ = _real_space(self.density, None, self.kernel_split)
        return LeafField.from_values(self.density.tree, values)

    def apply(self, targets: FloatArray) -> DensityArray:
        """Return the free-space Coulomb potential at Cartesian targets."""
        potential, _ = self.apply_with_work(targets)
        return potential

    def apply_with_work(self, targets: FloatArray) -> tuple[DensityArray, FastDmkWork]:
        return _real_space(
            self.density, self.density.tree.local_coordinates(targets), self.kernel_split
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


_AxisBatch = tuple[IntArray, IntArray, IntArray, IntArray]
_AxisStencil = tuple[int, list[_AxisBatch]]
_GAUSSIAN_BLOCK = 2
_SWEEP_SCRATCH_ELEMENTS = 1 << 19


def _band_batches(
    src: IntArray, shifts: IntArray, rows: IntArray, batch_size: int
) -> list[_AxisBatch]:
    """Group edges by destination for one write per row in each batch."""
    order = np.argsort(rows, kind="stable")
    src, shifts, rows = src[order], shifts[order], rows[order]
    batches = []
    for start in range(0, len(rows), batch_size):
        block = slice(start, start + batch_size)
        row = rows[block]
        groups = np.r_[0, np.flatnonzero(row[1:] != row[:-1]) + 1]
        batches.append((src[block], shifts[block], row[groups], groups))
    return batches


def _apply_band_block(
    sources: DensityArray,
    stencils: list[_AxisStencil],
    matrices: FloatArray,
    weights: FloatArray,
    result: DensityArray,
) -> None:
    """Apply one Gaussian block and accumulate its weighted target values."""
    q_out, q_in = matrices.shape[-2:]
    values = sources[:, None]
    for axis, (n_rows, batches) in enumerate(stencils):
        final = axis == 2
        shape = (q_out,) * (axis + 1) + (q_in,) * (2 - axis)
        following = (
            result[:, None] if final
            else np.zeros((n_rows, weights.size, *shape), dtype=result.dtype)
        )
        inputs = np.moveaxis(values, axis + 2, 2)
        outputs = np.moveaxis(following, axis + 2, 2)
        for src, shift, rows, groups in batches:
            products = matrices[shift] @ inputs[src].reshape(len(src), inputs.shape[1], q_in, -1)
            if final:
                # Once z is contracted, sum the weighted Gaussians before writing.
                products = contract("g,egij->eij", weights, products)[:, None]
            if groups.size != src.size:
                products = np.add.reduceat(products, groups, axis=0)
            outputs[rows] += products.reshape(len(rows), *outputs.shape[1:])
            del products
        values = following
        # Views must not keep an earlier stage alive during the next allocation.
        del inputs, outputs, following


def _band_stencils(
    cells: IntArray,
    targets: IntArray,
    periodic: tuple[bool, bool, bool],
    side: int,
    shifts: IntArray,
    batch_size: int,
    source_scale: int = 1,
    target_scale: int = 1,
) -> tuple[list[_AxisStencil], int]:
    """Build the x/y/z mixed-prefix sweeps once for all Gaussian blocks."""
    stencils: list[_AxisStencil] = []
    work = 0
    offsets = (target_scale * shifts[:, None] + np.arange(target_scale)).ravel()
    for axis in range(3):
        candidates = np.repeat(cells, offsets.size, axis=0)
        # Only this axis changes frame, from source to target grid.
        candidates[:, axis] = (candidates[:, axis] // source_scale) * target_scale
        candidates[:, axis] += np.tile(offsets, len(cells))
        if periodic[axis]:
            candidates[:, axis] %= side

        prefixes = np.concatenate((candidates[:, :axis + 1], targets[:, :axis + 1]))
        unique, inverse = np.unique(prefixes, axis=0, return_inverse=True)
        target_rows = np.full(len(unique), -1, dtype=np.int64)
        target_rows[inverse[len(candidates):]] = np.arange(len(targets))
        destination = target_rows[inverse[:len(candidates)]]
        active = np.flatnonzero(destination >= 0)
        if not active.size:
            break
        src, shift = np.divmod(active, offsets.size)
        shift = shift * source_scale + cells[src, axis] % source_scale
        if axis < 2:
            cells, rows = np.unique(candidates[active], axis=0, return_inverse=True)
        else:
            cells, rows = targets, destination[active]
        stencils.append((len(cells), _band_batches(src, shift, rows, batch_size)))
        work += active.size
    return stencils, work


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
    if np.isinf(band.cutoff_radius):
        # Only the interior root. Exterior points use the analytic kernel.
        shifts = np.array([0])
    else:
        radius = int(band.cutoff_radius / width) + 1
        shifts = np.arange(-radius, radius + 1)
    batch_size = max(1, _SWEEP_SCRATCH_ELEMENTS // (q**3 * _GAUSSIAN_BLOCK))
    stencils, work = _band_stencils(cells, targets, tree.periodic, side, shifts, batch_size)
    result = np.zeros((len(targets), q, q, q), dtype=sources.dtype)
    if len(stencils) == 3:
        distances = shifts[:, None, None] + 0.5 * (nodes[:, None] - nodes)
        for start in range(0, band.nodes.size, _GAUSSIAN_BLOCK):
            block = slice(start, start + _GAUSSIAN_BLOCK)
            matrices = distances[:, None] * (width * band.nodes[block, None, None])
            np.square(matrices, out=matrices)
            np.negative(matrices, out=matrices)
            np.exp(matrices, out=matrices)
            _apply_band_block(sources, stencils, matrices, band.weights[block], result)
            del matrices
    return result, work


def _point_remainders(
    potential: DensityArray, density: LeafDensity, targets: FloatArray, tolerance: float
) -> int:
    """Apply the separable tail to unstructured points in bounded batches."""
    tree = density.tree
    p = density.order
    u, weights = _tail_rule(tolerance)
    offsets = np.indices((5, 5, 5)).reshape(3, -1).T - 2
    batch = min(128, max(1, (1 << 20) // (u.size * p * p)))
    count = 0
    for level, layer in enumerate(tree.layers):
        if not np.any(layer.leaf_ids >= 0):
            continue
        side = 1 << level
        width = tree.width / side
        for first in range(0, len(targets), 1024):
            points = targets[first:first + 1024] / width
            cells = np.floor(points).astype(np.int64)[:, None, :] + offsets
            delta = points[:, None, :] - (cells + 0.5)
            np.remainder(cells, side, out=cells, where=tree.periodic)
            inside = np.all((cells >= 0) & (cells < side), axis=2)
            i, j = np.nonzero(inside)
            rows = layer.lookup(cells[i, j])
            ids = np.where(rows >= 0, layer.leaf_ids[rows], -1)
            valid = np.flatnonzero(ids >= 0)
            count += valid.size
            for start in range(0, valid.size, batch):
                block = valid[start:start + batch]
                d, inverse = np.unique(delta[i[block], j[block]], return_inverse=True)
                tables = _tail_moments(p, d, u)
                x, y, z = inverse.reshape(-1, 3).T
                sources = density.coefficients[ids[block]]
                xy = tables[x] @ sources.reshape(len(block), p, p * p)
                along_z = contract("ngbc,ngb->ngc", xy.reshape(-1, len(u), p, p), tables[y])
                values = contract("ngc,ngc,g->n", along_z, tables[z], weights)
                np.add.at(potential, first + i[block], width**2 * values)
    return count


def _tree_remainders(
    potential: DensityArray, density: LeafDensity, tolerance: float
) -> None:
    """Finish each leaf pair after its last common hierarchy level.

    Both boxes participate in the smooth sweeps through min(source level,
    target level). The complementary kernel thus starts at s/(2H) for
    H = max(source width, target width), including on unbalanced distances.
    """
    tree = density.tree
    p = density.order
    leaves = [
        (level, layer.leaf_ids[layer.leaf_ids >= 0])
        for level, layer in enumerate(tree.layers) if np.any(layer.leaf_ids >= 0)
    ]
    _, weights = _tail_rule(tolerance)
    batch = max(1, _SWEEP_SCRATCH_ELEMENTS // (p**3 * _GAUSSIAN_BLOCK))
    for source_level, sources in leaves:
        coefficients = density.coefficients[sources]
        for target_level, targets in leaves:
            level = min(source_level, target_level)
            a = 1 << (source_level - level)
            b = 1 << (target_level - level)
            stencils, _ = _band_stencils(
                tree.indices[sources], tree.indices[targets], tree.periodic,
                1 << target_level, _TAIL_SHIFTS, batch, a, b,
            )
            if len(stencils) != 3:
                continue
            tables = _tail_tables(p, tolerance, a, b)
            result = np.zeros((len(targets), p, p, p), dtype=potential.dtype)
            for start in range(0, weights.size, _GAUSSIAN_BLOCK):
                block = slice(start, start + _GAUSSIAN_BLOCK)
                _apply_band_block(coefficients, stencils, tables[:, block], weights[block], result)
            potential[targets] += (tree.width / (1 << level)) ** 2 * result


@lru_cache(maxsize=16)
def _interpolation(q: int, p: int) -> tuple[FloatArray, FloatArray]:
    nodes = _nodes(q)
    children = _lagrange_matrix(nodes, 0.5 * (nodes + np.array([[-1.0], [1.0]])))
    return children, _lagrange_matrix(nodes, _nodes(p))


def _open_root(
    values: DensityArray,
    cells: IntArray,
    sources: DensityArray,
    tree: AdaptiveTree,
    split: CoulombKernelSplit,
    nodes: FloatArray,
    targets: FloatArray | None,
) -> tuple[DensityArray | None, int]:
    """Interpolate the interior coarse band; evaluate its exact form outside.

    At large r the t-integral narrows like 1/r, so a fixed Gaussian rule
    on [0,t0] is not uniform in the exterior distance. The analytic erf/r
    kernel against the root proxy charges does not have this problem.
    """
    interior = np.all(cells == 0, axis=1)
    work = 0
    if np.any(interior):
        root = tree.layers[0].indices
        far, work = _translate_band(sources, root, root, tree, 0, split.coarse_band, nodes)
        values[interior] += far
    if targets is None:
        return None, work
    exterior = np.flatnonzero(np.any((targets < 0) | (targets >= tree.width), axis=1))
    result = np.zeros(len(targets), dtype=sources.dtype)
    if exterior.size:
        axis = 0.5 * tree.width * (1 + nodes)
        grid = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1).reshape(-1, 3)
        batch = max(1, _SWEEP_SCRATCH_ELEMENTS // len(grid))
        for start in range(0, exterior.size, batch):
            rows = exterior[start:start + batch]
            distances = np.linalg.norm(targets[rows, None, :] - grid, axis=2)
            result[rows] = split.coarse_kernel(distances) @ sources.ravel()
    return result, work


def _real_space(
    density: LeafDensity, targets: FloatArray | None, split: CoulombKernelSplit
) -> tuple[DensityArray, FastDmkWork]:
    """Sweep either the source hierarchy itself or arbitrary target paths."""
    tree = density.tree
    nleaf = tree.levels.size
    dtype = density.coefficients.dtype
    if targets is not None and not len(targets):
        return np.empty(0, dtype=dtype), FastDmkWork(nleaf, 0, 0, 0, 0, 0)
    q = split.proxy_order(density.order)
    nodes = _nodes(q)
    transfer, to_leaf = _interpolation(q, density.order)
    sources = _source_hierarchy(density, nodes, transfer)
    upward = sum(len(values) for values in sources[1:])
    downward = translations = 0
    exterior = None
    if targets is None:
        potential = np.empty_like(density.coefficients)
    for level, layer in enumerate(tree.layers):
        width = tree.width / (1 << level)
        if targets is None:
            cells = layer.indices
        else:
            grid = np.floor(targets / width).astype(np.int64)
            cells, target_ids = np.unique(grid, axis=0, return_inverse=True)
        values, count = _translate_band(
            sources[level], layer.indices, cells, tree, level, split.correction_bands[level], nodes
        )
        translations += count
        if level > 0:
            if targets is None:
                parents = np.repeat(np.flatnonzero(tree.layers[level - 1].leaf_ids < 0), 8)
            else:
                _, parents = np.unique(cells >> 1, axis=0, return_inverse=True)
            x, y, z = (cells & 1).T
            values += contract(
                "nia,njb,nkc,nabc->nijk",
                transfer[x], transfer[y], transfer[z], parent_values[parents],
            )
            downward += len(cells)
        elif tree.periodic == OPEN:
            exterior, count = _open_root(
                values, cells, sources[0], tree, split, nodes, targets
            )
            translations += count
        if targets is None:
            leaf = layer.leaf_ids >= 0
            if np.any(leaf):
                potential[layer.leaf_ids[leaf]] = contract(
                    "ia,jb,kc,nabc->nijk", to_leaf, to_leaf, to_leaf, values[leaf]
                )
        parent_values = values

    if targets is None:
        _tree_remainders(potential, density, split.tolerance)
        return potential, FastDmkWork(nleaf, upward, translations, downward, potential.size, 0)

    xi = 2 * (targets / width - grid) - 1
    basis = _lagrange_matrix(nodes, xi)
    potential = contract(
        "na,nb,nc,nabc->n", basis[:, 0], basis[:, 1], basis[:, 2], values[target_ids]
    )
    if exterior is not None:
        potential += exterior
    local = _point_remainders(potential, density, targets, split.tolerance)
    return potential, FastDmkWork(nleaf, upward, translations, downward, len(targets), local)
