"""Exact scalar-field symmetry on the periodic dyadic grid."""

from __future__ import annotations

import numpy as np

from pymuffintin.contracts import require_array
from pymuffintin.symmetry import SymmetryDataset

from .density import DensityArray
from .tree import PERIODIC, AdaptiveTree, FloatArray, IntArray, TreeLevel


class TreeSymmetry:
    """Active fractional operations, expressed in the tree's cell frame.

    Rotations act on columns. A translation is stored as integer grid
    steps at the coarsest level that represents the entire active group.
    """

    def __init__(
        self,
        dataset: SymmetryDataset,
        max_level: int,
        operation_indices: IntArray | None,
        fractional_positions: FloatArray | None,
    ) -> None:
        active = slice(None) if operation_indices is None else np.unique(operation_indices)
        rotations = dataset.rotations[active]
        translations = dataset.translations[active]
        absolute = np.abs(rotations)
        if (
            not len(rotations)
            or not np.all(absolute.sum(axis=1) == 1)
            or not np.all(absolute.sum(axis=2) == 1)
            or not np.all((absolute == 0) | (absolute == 1))
        ):
            raise ValueError("tree symmetry requires signed axis permutations")

        denominator = 1 << max_level
        exact = np.rint(translations * denominator) / denominator
        self.translation_correction = float(np.max(np.abs(exact - translations)))
        if self.translation_correction:
            # spglib can return 1/4 as 0.24999999999999978. Recover this
            # only with an exact permutation of the supplied atomic orbits;
            # closeness alone cannot authorize changing a translation.
            if (
                not self.translation_correction <= 8 * np.finfo(np.float64).eps
                or fractional_positions is None
                or not _maps_sites(rotations, exact, fractional_positions, dataset.equivalent_atoms)
            ):
                raise ValueError(
                    f"tree symmetry requires dyadic translations through level {max_level}; "
                    "the shift may differ by at most eight machine epsilons and the "
                    "dyadic candidate must permute the supplied sites exactly"
                )

        steps = (exact * denominator).astype(np.int64) % denominator
        self.min_level = max_level
        while self.min_level and not np.any(steps & 1):
            steps >>= 1
            self.min_level -= 1
        self.steps = steps
        self.rotations = rotations
        self.permutations = absolute.argmax(axis=2)
        self.signs = rotations.sum(axis=2)

    def _images(self, cells: IntArray, level: int) -> IntArray:
        # A reflection sends the lower index i to -i-1, not -i.
        offsets = (self.steps << (level - self.min_level)) + np.minimum(self.signs, 0)
        return (cells @ self.rotations.transpose(0, 2, 1) + offsets[:, None]) % (1 << level)

    def cover(self, tree: AdaptiveTree, max_level: int) -> AdaptiveTree:
        """Close split nodes under the active group before sampling."""
        tree.require_boundary(PERIODIC)
        while np.any(tree.levels < self.min_level):
            tree = tree.refine(tree.levels < self.min_level, max_level=max_level)
        for level in range(self.min_level, tree.max_level):
            layer = tree.layers[level]
            internal = layer.indices[layer.leaf_ids < 0]
            # All ancestors of the images have already been split.
            rows = layer.lookup(self._images(internal, level))
            ids = layer.leaf_ids[rows]
            missing = ids[ids >= 0]
            if missing.size:
                marked = np.zeros(tree.levels.size, dtype=bool)
                marked[missing] = True
                tree = tree.refine(marked, max_level=max_level)
        return tree

    def average(self, samples: DensityArray, cells: IntArray, level: int) -> DensityArray:
        """Scatter sampled cubes to their exact images; never re-evaluate the callable."""
        layer = TreeLevel(cells, np.arange(len(cells)))
        rows = layer.lookup(self._images(cells, level))
        if np.any(rows < 0):
            raise ValueError("sampled leaves are not closed under the active symmetry group")
        result = np.zeros_like(samples)
        for image, axes, signs in zip(rows, self.permutations, self.signs, strict=True):
            values = samples.transpose(0, *(axes + 1))
            result[image] += np.flip(values, axis=tuple(np.flatnonzero(signs < 0) + 1))
        result /= len(rows)
        return result


def _maps_sites(
    rotations: IntArray, shifts: FloatArray, positions: FloatArray, orbits: IntArray
) -> bool:
    positions = require_array("fractional_positions", positions, np.float64, (len(orbits), 3))
    images = (positions @ rotations.transpose(0, 2, 1) + shifts[:, None]) % 1.0
    matches = np.all(images[:, :, None] == positions % 1.0, axis=-1)
    matches &= orbits[:, None] == orbits
    return bool(np.all(matches.sum(axis=1) == 1) and np.all(matches.sum(axis=2) == 1))
