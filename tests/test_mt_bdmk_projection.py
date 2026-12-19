"""Unit tests for replay, evaluator wiring and geometry, not acceptance.

The octree projection is unaccepted. G-BDMK-1v2 failed on the earlier
fixture, which predates the continuous OMT fit: the next partition
required 8,352 leaves against a budget of 4,096. The gate has not been
rerun on the current fixture.
"""

from dataclasses import replace

import numpy as np
import pytest

from bdmk_fixture import ARCHIVE, load_diamond
from check_bdmk_1 import quadrature
from pymuffintin.coulomb import leaf_nodes
from pymuffintin.mto.mt_bdmk_projection import project_nmto_density


def test_cubic_omt_replay_and_active_symmetry() -> None:
    pytest.importorskip("finufft")
    evaluator, matrices = load_diamond()
    assert len(evaluator.energies) == 3
    assert np.all(evaluator.potential_sphere_radii > evaluator.muffin_tin_radii)
    assert all(r.has_shell and not r.inverse_speed_of_light for r in evaluator.radial_samples.values())
    assert len(np.unique(evaluator.symmetry_operation_indices)) == 192
    with np.load(ARCHIVE) as data:
        np.testing.assert_allclose(
            evaluator.raw_density(data["replay_points"], matrices), data["replay_raw_density"],
            rtol=1e-11, atol=1e-12,
        )
    # Use the identity and one nontrivial order-two operation, not the full
    # space group. A repeated operation must not be given extra weight.
    dataset = evaluator.symmetry
    inversion = np.flatnonzero(np.all(dataset.rotations == -np.eye(3), axis=(1, 2)))[0]
    evaluator = replace(evaluator, symmetry_operation_indices=np.array([0, inversion, inversion]))
    result = project_nmto_density(evaluator, matrices, order=3, tolerance=1e-7, max_level=2)
    field = result.density
    assert result.symmetry_min_level == 2
    points = leaf_nodes(field.tree, field.order)[::43]
    np.testing.assert_allclose(
        field.evaluate(points), evaluator.density(points, matrices), rtol=1e-10, atol=1e-11,
    )


def test_independent_diamond_volume_and_spherical_cut() -> None:
    with np.load(ARCHIVE) as data:
        width = data["direct_lattice"][0, 0]
        a = data["muffin_tin_radii"][0]
        s = data["potential_sphere_radii"][0]
    points, weights = quadrature(width, a, s)
    r = np.linalg.norm(points, axis=1)
    assert np.all(weights > 0)
    np.testing.assert_allclose(weights.sum(), width**3, rtol=0, atol=1e-8)
    for radius in (.2 * a, a):
        np.testing.assert_allclose(
            weights[r < radius].sum(), 8 * 4 * np.pi * radius**3 / 3, rtol=0, atol=1e-8,
        )
