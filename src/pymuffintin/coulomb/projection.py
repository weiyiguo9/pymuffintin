"""Level-batched first-kind sampling on fixed and adaptive trees."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from pymuffintin.contracts import require_array
from pymuffintin.symmetry import SymmetryDataset

from .density import DensityArray, LeafDensity, _coefficients, _tail_rms, leaf_nodes
from .symmetry import TreeSymmetry
from .tree import _MAX_LEVEL, AdaptiveTree, FloatArray, IntArray


ScalarDensity = Callable[[FloatArray], DensityArray]


@dataclass(frozen=True)
class AdaptiveProjection:
    """Projected field and its leaf-resolution report, in final Morton order."""

    density: LeafDensity
    tail_rms: FloatArray
    unresolved: IntArray
    symmetry_min_level: int
    translation_correction: float


def _sample_leaves(
    tree: AdaptiveTree,
    density: ScalarDensity,
    order: int,
    symmetry: TreeSymmetry | None,
    previous: LeafDensity | None,
) -> LeafDensity:
    """Sample only new leaves, including those added to restore 2:1 balance."""
    coefficients = None
    new = np.ones(tree.levels.size, dtype=bool)
    if previous is not None:
        old = previous.tree
        owners = np.searchsorted(old.morton, tree.morton, side="right") - 1
        new = tree.levels != old.levels[owners]
        coefficients = np.empty((len(new), order, order, order), dtype=previous.coefficients.dtype)
        coefficients[~new] = previous.coefficients[owners[~new]]

    for level, layer in enumerate(tree.layers):
        ids = layer.leaf_ids[layer.leaf_ids >= 0]
        ids = ids[new[ids]]
        if not ids.size:
            continue
        points = leaf_nodes(tree, order, ids)
        samples = density(points)
        if not isinstance(samples, np.ndarray) or samples.dtype not in (np.float64, np.complex128):
            raise TypeError("density must return a float64 or complex128 array")
        if coefficients is None:
            coefficients = np.empty((len(new), order, order, order), dtype=samples.dtype)
        require_array("density values", samples, coefficients.dtype, (len(points),))
        if not np.all(np.isfinite(samples)):
            raise ValueError(f"nonfinite density samples at tree level {level}")
        cubes = samples.reshape(-1, order, order, order)
        if symmetry is not None:
            cubes = symmetry.average(cubes, tree.indices[ids], level)
        coefficients[ids] = _coefficients(cubes)
    assert coefficients is not None
    return LeafDensity(tree, coefficients)


def project_density(tree: AdaptiveTree, density: ScalarDensity, *, order: int) -> LeafDensity:
    """Sample the prescribed partition without changing its integrated charge.

    The callable accepts Cartesian (n, 3) points and returns (n,) real or
    complex values. Each populated level is a single batch.
    """
    return _sample_leaves(tree, density, order, None, None)


def project_adaptive_density(
    tree: AdaptiveTree,
    density: ScalarDensity,
    *,
    order: int,
    tolerance: float,
    max_level: int,
    symmetry: SymmetryDataset | None = None,
    symmetry_operation_indices: IntArray | None = None,
    fractional_positions: FloatArray | None = None,
) -> AdaptiveProjection:
    """Resolve a scalar callable by the absolute RMS of its outer two mode shells.

    The estimate is local, in density units, not a bound on the true error.
    The result lists leaves still over tolerance at max_level. With symmetry,
    pass the raw IBZ callable: signed permutations and dyadic translations
    act on the sampled cubes, with no additional orbital evaluations.
    Fractional operations and site positions are relative to tree.origin.
    """
    if type(order) is not int or order < 2:
        raise ValueError("adaptive projection requires order >= 2")
    if not 0 < tolerance < np.inf:
        raise ValueError("tolerance must be finite and positive")
    if type(max_level) is not int or not tree.max_level <= max_level <= _MAX_LEVEL:
        raise ValueError(f"max_level must be in [{tree.max_level}, {_MAX_LEVEL}]")
    if symmetry is None and symmetry_operation_indices is not None:
        raise ValueError("symmetry_operation_indices requires a symmetry dataset")
    group = None
    if symmetry is not None:
        group = TreeSymmetry(symmetry, max_level, symmetry_operation_indices, fractional_positions)
    field = None
    while True:
        if group is not None:
            tree = group.cover(tree, max_level)
        field = _sample_leaves(tree, density, order, group, field)
        tail = _tail_rms(field.coefficients)
        marked = tail > tolerance
        if not np.any(marked & (tree.levels < max_level)):
            return AdaptiveProjection(
                field, tail, np.flatnonzero(marked),
                0 if group is None else group.min_level,
                0.0 if group is None else group.translation_correction,
            )
        tree = tree.refine(marked, max_level=max_level)
