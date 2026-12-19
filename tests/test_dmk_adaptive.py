"""Synthetic projection on the conventional cube of the three-node diamond case."""

from dataclasses import replace

import numpy as np
import pytest
from scipy.integrate import lebedev_rule
from scipy.special import roots_legendre

from pymuffintin.coulomb import AdaptiveTree, project_adaptive_density
from pymuffintin.symmetry import SymmetryDataset, detect, reduce_regular_kmesh


# Conventional cube and hard sphere of tests/data/nmto/diamond.toml.gz.
# Three radial profiles stand in for the three energy nodes in omt.toml;
# neither an NMTO evaluator nor a converged electronic density is used.
WIDTH = 6.740879853675
RADIUS = 1.4
CUTOFF = 2.3
FCC = np.array([[0., 0., 0.], [0., 0.5, 0.5], [0.5, 0., 0.5], [0.5, 0.5, 0.]])
SITES = np.concatenate((FCC, FCC + 0.25))


def _radial(radius: np.ndarray) -> np.ndarray:
    profiles = np.exp(-3 * radius) + 0.4 * np.exp(-5 * radius) + 0.1 * np.exp(-8 * radius)
    return profiles * np.maximum(1 - (radius / CUTOFF)**2, 0)**6


def _distances(points: np.ndarray) -> np.ndarray:
    delta = points[:, None] / WIDTH - SITES
    return WIDTH * np.linalg.norm(delta - np.rint(delta), axis=2)


def _background(points: np.ndarray) -> np.ndarray:
    return 0.08 + 0.004 * np.cos(4 * np.pi * points / WIDTH).sum(axis=1)**2


def _symmetric(points: np.ndarray) -> np.ndarray:
    return _background(points) + _radial(_distances(points)).sum(axis=1)


def _reference_samples() -> tuple[np.ndarray, np.ndarray, float]:
    # The support of each atomic profile is inside half a cell. Integrate
    # its whole radial contribution once per site, including image tails.
    x, w = roots_legendre(64)
    r = CUTOFF * (x + 1) / 2
    charge = len(SITES) * 4 * np.pi * (CUTOFF / 2) * (w @ (r**2 * _radial(r)))

    x, w = roots_legendre(28)
    grid = np.stack(np.meshgrid(*([0.5 * WIDTH * (x + 1)] * 3), indexing="ij"), axis=-1)
    cartesian = grid.reshape(-1, 3)
    weights = (w[:, None, None] * w[None, :, None] * w * (WIDTH / 2)**3).ravel()
    charge += weights @ _background(cartesian)
    outside = _distances(cartesian).min(axis=1) >= RADIUS

    directions, angular = lebedev_rule(17)
    radii = (0.6 + 0.4 * x) * RADIUS
    shell = radii[:, None, None] * directions.T
    spherical = WIDTH * SITES[:, None, None, :] + shell
    radial_weights = (0.4 * RADIUS) * w * radii**2
    sphere_weights = np.tile((radial_weights[:, None] * angular).ravel(), len(SITES))
    return (
        np.concatenate((cartesian[outside], spherical.reshape(-1, 3))),
        np.concatenate((weights[outside], sphere_weights)),
        float(charge),
    )


def test_adaptive_cusps_on_conventional_diamond_cell() -> None:
    tree = AdaptiveTree.uniform(np.zeros(3), WIDTH * np.eye(3), 0, periodic=(True,) * 3)
    dataset = detect(tree.lattice, SITES, np.full(len(SITES), 6))
    operations = reduce_regular_kmesh(dataset, (2, 2, 2)).active_operation_indices
    batches = []

    def raw_density(points: np.ndarray) -> np.ndarray:
        batches.append(len(points))
        # This IBZ-only component cancels under the FCC translations.
        return _symmetric(points) + 0.01 * np.sin(2 * np.pi * points[:, 0] / WIDTH)

    result = project_adaptive_density(
        tree, raw_density, order=12, tolerance=1e-7, max_level=6,
        symmetry=dataset, symmetry_operation_indices=operations, fractional_positions=SITES,
    )
    density = result.density
    points, weights, charge = _reference_samples()
    reference = _symmetric(points)
    delta = density.evaluate(points) - reference
    l2 = np.sqrt((weights @ delta**2) / (weights @ reference**2))
    maximum = np.max(np.abs(delta)) / np.max(np.abs(reference))
    charge_error = abs(density.integral() - charge)
    levels = density.tree.levels
    print(
        f"synthetic diamond operations={len(operations)} "
        f"translation_correction={result.translation_correction:.4e} "
        f"leaves={levels.size} by_level={np.bincount(levels).tolist()} "
        f"unresolved={result.unresolved.size} max_tail={result.tail_rms.max():.4e} "
        f"samples={sum(batches)} batches={len(batches)} probes={len(points)} "
        f"rel_l2={l2:.4e} rel_max={maximum:.4e} charge_error={charge_error:.4e}"
    )
    assert result.symmetry_min_level == 2
    # Start with 64 boxes at level 2, then sample eight new boxes per
    # split, with no replay of surviving leaves or symmetry images.
    assert sum(batches) == (64 + 8 * ((levels.size - 64) // 7)) * 12**3
    assert levels.size <= 4096
    assert result.unresolved.size > 0
    np.testing.assert_array_equal(result.unresolved, np.flatnonzero(result.tail_rms > 1e-7))
    assert np.all(levels[result.unresolved] == 6)
    assert l2 <= 1e-7
    assert maximum <= 5e-7
    assert charge_error <= 1e-7


def _two_operations() -> SymmetryDataset:
    rotation = np.array([[0, 1, 0], [1, 0, 0], [0, 0, -1]])
    return SymmetryDataset(
        rotations=np.stack((np.eye(3, dtype=np.int64), rotation)),
        translations=np.array([[0., 0., 0.], [0., 0., 0.5]]),
        time_reversals=np.zeros(2, dtype=bool), equivalent_atoms=np.array([0]),
        spacegroup_number=None, hermann_mauguin=None, provenance="synthetic",
    )


def test_exact_axis_reversal_and_translation_on_an_asymmetric_seed() -> None:
    tree = AdaptiveTree.uniform(np.zeros(3), np.eye(3), 1, periodic=(True,) * 3)
    tree = tree.refine(np.arange(8) == 4, max_level=2)

    def raw(points: np.ndarray) -> np.ndarray:
        return points[:, 0] + 2 * points[:, 1] + points[:, 2]**2

    result = project_adaptive_density(
        tree, raw, order=5, tolerance=1e-9, max_level=2, symmetry=_two_operations()
    )
    assert result.density.tree.levels.size == 22
    assert not result.unresolved.size
    probes = np.array([[0.77, 0.11, 0.39], [0.08, 0.83, 0.32], [0.14, 0.27, 0.89]])
    x, y, z = probes.T
    transformed = np.column_stack((y, x, (0.5 - z) % 1.0))
    np.testing.assert_allclose(
        result.density.evaluate(probes), 0.5 * (raw(probes) + raw(transformed)),
        rtol=0, atol=1e-14,
    )


def test_unsupported_symmetry_is_rejected_before_sampling() -> None:
    tree = AdaptiveTree.uniform(np.zeros(3), np.eye(3), 0, periodic=(True,) * 3)
    group = _two_operations()
    shear = group.rotations.copy()
    shear[1, 0, 0] = 1
    thirds = group.translations.copy()
    thirds[1, 2] = 1 / 3

    def fail(points: np.ndarray) -> np.ndarray:
        raise AssertionError("unsupported operations must never reach the evaluator")

    for invalid, message in (
        (replace(group, rotations=shear), "signed axis permutations"),
        (replace(group, translations=thirds), "dyadic translations"),
    ):
        with pytest.raises(ValueError, match=message):
            project_adaptive_density(tree, fail, order=4, tolerance=1e-7, max_level=6, symmetry=invalid)
