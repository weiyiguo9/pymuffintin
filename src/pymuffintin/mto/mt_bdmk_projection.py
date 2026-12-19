"""Project the corrected periodic NMTO valence density without charge scaling.

The octree projection is unaccepted. G-BDMK-1v2 failed on the earlier
fixture, which predates the continuous OMT fit: the next partition
required 8,352 leaves against a budget of 4,096. The gate has not been
rerun on the current fixture.
"""

from __future__ import annotations

import numpy as np

from pymuffintin.coulomb import AdaptiveProjection, AdaptiveTree, project_adaptive_density
from pymuffintin.coulomb.tree import PERIODIC

from .electrons import NumericArray
from .periodic_density import PeriodicNmtoBasisEvaluator


def project_nmto_density(
    evaluator: PeriodicNmtoBasisEvaluator,
    density_matrices: NumericArray,
    *,
    order: int,
    tolerance: float,
    max_level: int,
) -> AdaptiveProjection:
    """Sample raw IBZ density once per level batch and average on the tree.

    Pass unweighted matrices from nmto_density_matrices. The evaluator
    applies the k weights and blocks the orbital work internally. Its
    fractional symmetry operations refer to the zero-origin cell.
    """
    tree = AdaptiveTree.uniform(np.zeros(3), evaluator.direct_lattice, 0, periodic=PERIODIC)
    return project_adaptive_density(
        tree, lambda points: evaluator.raw_density(points, density_matrices),
        order=order, tolerance=tolerance, max_level=max_level,
        symmetry=evaluator.symmetry,
        symmetry_operation_indices=evaluator.symmetry_operation_indices,
        fractional_positions=evaluator.site_fractional,
    )
