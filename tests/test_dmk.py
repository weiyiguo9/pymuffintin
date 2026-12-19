import numpy as np
import pytest

from pymuffintin.coulomb import (
    AdaptiveTree,
    ContinuousDmk,
    CoulombKernelSplit,
    LeafDensity,
    PeriodicDmk,
)


def _unit_tree(*, periodic: bool = False) -> AdaptiveTree:
    return AdaptiveTree.uniform(
        np.full(3, -0.5, dtype=np.float64),
        np.eye(3, dtype=np.float64),
        level=0,
        periodic=(periodic, periodic, periodic),
    )


def _constant_cube_potential(target: np.ndarray) -> float:
    """Independent rectangular-prism antiderivative for unit density."""
    boundaries = [(-0.5 - target[axis], 0.5 - target[axis]) for axis in range(3)]
    result = 0.0
    for i, x in enumerate(boundaries[0]):
        for j, y in enumerate(boundaries[1]):
            for k, z in enumerate(boundaries[2]):
                radius = np.sqrt(x * x + y * y + z * z)
                primitive = (
                    x * y * np.log(z + radius)
                    + y * z * np.log(x + radius)
                    + z * x * np.log(y + radius)
                    - 0.5 * x * x * np.arctan((y * z) / (x * radius))
                    - 0.5 * y * y * np.arctan((z * x) / (y * radius))
                    - 0.5 * z * z * np.arctan((x * y) / (z * radius))
                )
                result += (-1.0 if (i + j + k) % 2 == 0 else 1.0) * primitive
    return float(result)


def test_coulomb_split_reconstructs_inverse_distance() -> None:
    split = CoulombKernelSplit(
        root_width=1.0,
        max_level=2,
        tolerance=1.0e-10,
        gaussian_order=18,
    )
    distances = np.array([0.03, 0.2, 0.7, 1.5, 1.0e3], dtype=np.float64)

    np.testing.assert_allclose(
        split.reconstruct(distances),
        1.0 / distances,
        rtol=1.0e-11,
        atol=1.0e-12,
    )


def test_continuous_dmk_constant_leaf_matches_direct_cubature() -> None:
    tree = _unit_tree()
    density = LeafDensity(tree, coefficients=np.ones((1, 1, 1, 1), dtype=np.float64))
    solver = ContinuousDmk(
        density=density,
        tolerance=1.0e-10,
        gaussian_order=18,
        source_quadrature_order=18,
        local_quadrature_order=10,
    )
    targets = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.13, -0.07, 0.21],
            [1.25, 0.1, -0.2],
            [-1.25, -0.1, 0.2],
        ],
        dtype=np.float64,
    )

    potential = solver.apply(targets)
    expected = np.array([_constant_cube_potential(target) for target in targets])

    assert np.all(np.isfinite(potential))
    np.testing.assert_allclose(potential, expected, rtol=2.0e-9, atol=1.0e-11)
    np.testing.assert_allclose(potential[2], potential[3], rtol=0.0, atol=1.0e-12)


def test_adaptive_tree_requires_a_complete_leaf_partition() -> None:
    with pytest.raises(ValueError, match="complete partition"):
        AdaptiveTree(
            np.full(3, -0.5), np.eye(3), np.array([1]), np.array([[0, 0, 0]])
        )


def test_continuous_dmk_balanced_multilevel_partition_matches_full_cube() -> None:
    tree = AdaptiveTree.uniform(np.full(3, -0.5), np.eye(3), 1)
    tree = tree.refine(np.arange(8) == 7, max_level=2)
    density = LeafDensity(tree, np.ones((tree.levels.size, 1, 1, 1)))
    solver = ContinuousDmk(
        density=density,
        tolerance=1.0e-8,
        gaussian_order=14,
        source_quadrature_order=14,
        local_quadrature_order=10,
    )
    targets = np.array([[0.0, 0.0, 0.0], [0.31, 0.27, 0.19]], dtype=np.float64)

    potential = solver.apply(targets)
    expected = np.array([_constant_cube_potential(target) for target in targets])

    np.testing.assert_allclose(potential, expected, rtol=5.0e-7, atol=2.0e-9)


def test_dmk_rejects_underresolved_polynomial() -> None:
    tree = _unit_tree()
    linear = np.zeros((1, 2, 2, 2), dtype=np.complex128)
    linear[0, 1, 0, 0] = 1j
    with pytest.raises(ValueError, match="source_quadrature_order"):
        ContinuousDmk(
            density=LeafDensity(tree, linear),
            source_quadrature_order=1,
        )


def test_periodic_dmk_removes_charge_residual_within_tolerance() -> None:
    tree = _unit_tree(periodic=True)
    small_residual = LeafDensity(
        tree,
        np.array([[[[-5.0e-9]]]], dtype=np.float64),
    )
    solver = PeriodicDmk(density=small_residual, tolerance=1.0e-8)

    assert solver.pre_removal_charge == pytest.approx(-5.0e-9)
    assert solver.density.integral() == pytest.approx(0.0, abs=1.0e-20)


def test_periodic_dmk_rejects_charge_residual_over_tolerance() -> None:
    tree = _unit_tree(periodic=True)
    over_tolerance = LeafDensity(
        tree,
        np.array([[[[2.0e-8]]]], dtype=np.float64),
    )
    with pytest.raises(ValueError, match="charge"):
        PeriodicDmk(density=over_tolerance, tolerance=1.0e-8)


def test_periodic_dmk_charge_tolerance_overrides_solver_tolerance() -> None:
    tree = _unit_tree(periodic=True)
    residual = LeafDensity(tree, np.array([[[[2.0e-8]]]], dtype=np.float64))
    solver = PeriodicDmk(
        density=residual,
        tolerance=1.0e-8,
        charge_tolerance=3.0e-8,
    )

    assert solver.pre_removal_charge == pytest.approx(2.0e-8)
    assert solver.density.integral() == pytest.approx(0.0, abs=1.0e-20)


def test_periodic_dmk_matches_sawtooth_density_fourier_series() -> None:
    tree = _unit_tree(periodic=True)
    coefficients = np.zeros((1, 2, 2, 2), dtype=np.float64)
    coefficients[0, 1, 0, 0] = 1.0
    density = LeafDensity(tree, coefficients)
    solver = PeriodicDmk(
        density=density,
        tolerance=1.0e-8,
        source_quadrature_order=16,
        local_quadrature_order=10,
    )
    targets = np.array(
        [
            [0.13, 0.11, -0.07],
            [0.13, -0.31, 0.22],
            [-0.27, 0.04, 0.19],
            [1.13, 0.11, -0.07],
            [0.5 - 1.0e-7, -0.16, 0.23],
            [-0.5 + 1.0e-7, 0.28, -0.09],
        ],
        dtype=np.float64,
    )

    potential = solver.apply(targets)
    modes = np.arange(1, 20_001, dtype=np.float64)
    expected = np.array(
        [
            -2.0
            / np.pi**2
            * np.sum(
                np.power(-1.0, modes)
                * np.sin(2.0 * np.pi * modes * target[0])
                / modes**3
            )
            for target in targets
        ]
    )

    np.testing.assert_allclose(potential.real, expected, rtol=2.0e-6, atol=2.0e-8)
    np.testing.assert_allclose(potential.imag, 0.0, rtol=0.0, atol=1.0e-12)
    np.testing.assert_allclose(potential[0], potential[1], rtol=0.0, atol=2.0e-8)
    np.testing.assert_allclose(potential[0], potential[3], rtol=0.0, atol=2.0e-8)
