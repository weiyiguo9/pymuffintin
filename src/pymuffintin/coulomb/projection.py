"""Sample scalar densities on the first-kind grids of a prescribed tree."""

from __future__ import annotations

from typing import Callable

import numpy as np

from pymuffintin.contracts import require_array

from .density import DensityArray, LeafDensity, leaf_nodes
from .tree import AdaptiveTree, FloatArray


ScalarDensity = Callable[[FloatArray], DensityArray]


def project_density(tree: AdaptiveTree, density: ScalarDensity, *, order: int) -> LeafDensity:
    """Sample all leaves of each populated level together, then apply DCT-II.

    The callable accepts Cartesian (n, 3) points and returns (n,) real or
    complex values. The integral is left intact for the neutrality check.
    """
    values = None
    for layer in tree.layers:
        ids = layer.leaf_ids[layer.leaf_ids >= 0]
        if not ids.size:
            continue
        points = leaf_nodes(tree, order, ids)
        samples = density(points)
        if not isinstance(samples, np.ndarray) or samples.dtype not in (np.float64, np.complex128):
            raise TypeError("density must return a float64 or complex128 array")
        if values is None:
            values = np.empty((tree.levels.size, order, order, order), dtype=samples.dtype)
        require_array("density values", samples, values.dtype, (len(points),))
        values[ids] = samples.reshape(-1, order, order, order)
    assert values is not None
    return LeafDensity.from_values(tree, values)
