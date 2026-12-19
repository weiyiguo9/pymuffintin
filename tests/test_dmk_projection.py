import numpy as np

from pymuffintin.coulomb import (
    AdaptiveTree,
    FastPeriodicDmk,
    LeafDensity,
    LeafField,
    leaf_nodes,
    project_density,
)


def test_projection_recovers_polynomial_on_rotated_cubic_leaves() -> None:
    origin = np.array([0.25, -0.5, 0.75])
    lattice = np.array([[0.0, 2.0, 0.0], [-2.0, 0.0, 0.0], [0.0, 0.0, 2.0]])
    tree = AdaptiveTree.uniform(origin, lattice, 1)
    tree = tree.refine(np.arange(8) == 7, max_level=2)
    batches = []

    def polynomial(points: np.ndarray) -> np.ndarray:
        x, y, z = points.T
        return 1.5 + 0.2 * x - 0.3 * y * z + 0.4 * x * x

    def sample(points: np.ndarray) -> np.ndarray:
        batches.append(len(points))
        return polynomial(points)

    density = project_density(tree, sample, order=3)
    assert batches == [7 * 27, 8 * 27]
    assert density.coefficients.dtype == np.float64
    points = origin + ((tree.indices + 0.37) / (1 << tree.levels[:, None])) @ lattice
    np.testing.assert_allclose(density.evaluate(points), polynomial(points), rtol=0, atol=1e-14)
    np.testing.assert_allclose(
        density.values().ravel(), polynomial(leaf_nodes(tree, 3)), rtol=0, atol=1e-14
    )


def test_complex_charge_and_mean_removal_on_nonuniform_leaves() -> None:
    center = np.array([0.4, -0.2, 0.3])
    tree = AdaptiveTree.uniform(center - 0.75, 1.5 * np.eye(3), 1, periodic=(True,) * 3)
    tree = tree.refine(np.arange(8) == 3, max_level=2)

    def affine(points: np.ndarray) -> np.ndarray:
        return 2.0 + 0.7j + (0.5 - 0.25j) * points[:, 0] - 0.3j * points[:, 2]

    density = project_density(tree, affine, order=2)
    assert density.coefficients.dtype == np.complex128
    mean = density.integral() / tree.width**3
    np.testing.assert_allclose(mean, affine(center[None])[0], rtol=0, atol=5e-16)
    # Add a small net charge to an otherwise neutral, nonconstant field.
    source = project_density(tree, lambda xyz: affine(xyz) - mean + 2e-10j, order=2)
    solver = FastPeriodicDmk(source, charge_tolerance=1e-9)
    np.testing.assert_allclose(
        solver.pre_removal_charge, 2e-10j * tree.width**3, rtol=0, atol=2e-15
    )
    np.testing.assert_allclose(solver.density.integral(), 0, rtol=0, atol=2e-15)
    np.testing.assert_allclose(
        source.coefficients[:, 0, 0, 0] - solver.density.coefficients[:, 0, 0, 0],
        solver.pre_removal_charge / tree.width**3, rtol=0, atol=2e-15,
    )


def test_exact_moments_gram_and_multilevel_refinement() -> None:
    root = AdaptiveTree.uniform(-np.ones(3), 2 * np.eye(3), 0)
    base = root.refine(np.array([True]), max_level=3)
    left = base.refine(np.arange(8) == 0, max_level=3)
    left = left.refine(np.arange(15) == 0, max_level=3)
    right = base.refine(np.arange(8) == 7, max_level=3)

    def polynomial(points: np.ndarray) -> np.ndarray:
        x, y, z = points.T
        return x**2 + 1j * y * z

    field = project_density(root, polynomial, order=3)
    expected = np.zeros((1, 3, 3, 3), dtype=np.complex128)
    expected[0, 0, 0, 0] = expected[0, 2, 0, 0] = 0.5
    expected[0, 0, 1, 1] = 1j
    np.testing.assert_allclose(field.coefficients, expected, rtol=0, atol=1e-14)
    np.testing.assert_allclose(field.integral(), 8 / 3, rtol=0, atol=1e-14)

    refined = field.refined(left)
    assert isinstance(refined, LeafDensity)
    np.testing.assert_allclose(
        refined.values().ravel(), polynomial(leaf_nodes(left, 3)), rtol=0, atol=1e-14
    )
    x, y, z = leaf_nodes(right, 3).T
    other = LeafField.from_values(right, (1 - 2j * x**2 + y * z).reshape(-1, 3, 3, 3))
    exact = 8 / 3 - 1j * (16 / 5 + 8 / 9)
    np.testing.assert_allclose(refined.inner(other), exact, rtol=0, atol=1e-14)
