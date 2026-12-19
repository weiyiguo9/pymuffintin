import numpy as np

from pymuffintin.coulomb import AdaptiveTree, LeafDensity, project_density


ORIGIN = -np.ones(3)
LATTICE = 2 * np.eye(3)


def test_union_linear_combination_and_volume_normalized_rms() -> None:
    base = AdaptiveTree.uniform(ORIGIN, LATTICE, 1)
    left = base.refine(np.arange(8) == 0, max_level=2)
    right = base.refine(np.arange(8) == 7, max_level=2)
    f = project_density(left, lambda points: 1 + points[:, 0], order=2)
    g = project_density(right, lambda points: np.full(len(points), 2 - 1j), order=1)
    h = project_density(base, lambda points: points[:, 1] ** 2, order=3)

    combined = LeafDensity.linear_combination((f, g, h), (2.0, -0.5j, -0.75))
    assert isinstance(combined, LeafDensity)
    assert combined.order == 3
    np.testing.assert_array_equal(combined.tree.morton, np.union1d(left.morton, right.morton))
    x, y, _ = combined.tree.centers.T
    np.testing.assert_allclose(
        combined.evaluate(combined.tree.centers), 2 * (1 + x) - 0.5j * (2 - 1j) - 0.75 * y**2,
        rtol=0, atol=1e-14,
    )
    np.testing.assert_allclose(combined.integral(), 10 - 8j, rtol=0, atol=1e-14)
    np.testing.assert_allclose(f.rms_difference(g), np.sqrt(7 / 3), rtol=0, atol=1e-14)


def test_sibling_coarsening_projects_complex_steps_and_preserves_charge() -> None:
    tree = AdaptiveTree.uniform(ORIGIN, LATTICE, 1)
    c, jump = 2 - 0.3j, 0.002 + 0.004j
    coefficients = np.zeros((8, 3, 3, 3), dtype=np.complex128)
    coefficients[:, 0, 0, 0] = c + jump * np.sign(tree.centers[:, 0])
    density = LeafDensity(tree, coefficients)

    merged = density.coarsened(0.1)
    assert isinstance(merged, LeafDensity)
    assert merged.tree.max_level == 0
    expected = np.zeros((1, 3, 3, 3), dtype=np.complex128)
    expected[0, 0, 0, 0], expected[0, 1, 0, 0] = c, 1.5 * jump
    np.testing.assert_allclose(merged.coefficients, expected, rtol=0, atol=1e-14)
    np.testing.assert_allclose(merged.integral(), 8 * c, rtol=0, atol=1e-14)
    np.testing.assert_allclose(density.rms_difference(merged), abs(jump) / 2, rtol=0, atol=1e-14)


def test_coarsening_rejects_lost_interchild_variation() -> None:
    tree = AdaptiveTree.uniform(ORIGIN, LATTICE, 1)
    values = 100 + 0.25 * np.sign(tree.centers[:, 0])
    density = LeafDensity(tree, values.reshape(-1, 1, 1, 1))
    assert density.coarsened(0.1) is density


def test_coarsening_rejects_large_parent_high_modes_even_without_projection_loss() -> None:
    tree = AdaptiveTree.uniform(ORIGIN, LATTICE, 1)
    density = project_density(tree, lambda points: 0.5 * points[:, 0] ** 2, order=4)
    assert density.coarsened(0.1) is density


def test_repeated_coarsening_respects_periodic_balance_and_the_level_floor() -> None:
    base = AdaptiveTree.uniform(ORIGIN, LATTICE, 1, periodic=(True,) * 3)
    tree = base.refine(np.arange(8) == 0, max_level=3)
    tree = tree.refine(np.arange(15) == 0, max_level=3)
    values = np.ones(tree.levels.size)
    constant = LeafDensity(tree, values.reshape(-1, 1, 1, 1))

    merged = constant.coarsened(0.1, min_level=1)
    np.testing.assert_array_equal(merged.tree.levels, base.levels)
    np.testing.assert_array_equal(merged.tree.morton, base.morton)
    np.testing.assert_allclose(merged.integral(), 8.0, rtol=0, atol=1e-14)

    # The varying level-3 patch blocks its coarser neighbors across all periodic seams.
    values = values.copy()
    fine = tree.levels == 3
    values[fine] += 0.25 * (2 * (tree.indices[fine, 0] & 1) - 1)
    varying = LeafDensity(tree, values.reshape(-1, 1, 1, 1))
    assert varying.coarsened(0.1) is varying
