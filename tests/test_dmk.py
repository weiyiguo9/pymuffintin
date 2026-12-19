import numpy as np
import pytest
from scipy.special import erf

from pymuffintin.coulomb import (
    AdaptiveTree,
    ContinuousDmk,
    CoulombKernelSplit,
    FastDmk,
    FastPeriodicDmk,
    LeafDensity,
    LeafField,
    PeriodicDmk,
    leaf_nodes,
    project_density,
)
from pymuffintin.coulomb.kernels import _tail_moments, _tail_rule, _tail_tables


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


def _constant_tail(points: np.ndarray, scale: float) -> np.ndarray:
    """Subtract independent smooth tensor cubature from the prism primitive."""
    nodes, weights = np.polynomial.legendre.leggauss(24)
    xyz = np.stack(np.meshgrid(*([nodes / 2] * 3), indexing="ij"), axis=-1)
    volume = weights[:, None, None] * weights[None, :, None] * weights / 8
    r = np.linalg.norm(xyz.reshape(-1, 3) - points[:, None, :], axis=-1)
    full = np.array([_constant_cube_potential(point) for point in points])
    return full - (erf(scale * r) / r) @ volume.ravel()


@pytest.mark.parametrize("tolerance", [1e-8, 1e-10])
def test_separable_tail_across_a_face_and_at_mixed_widths(tolerance: float) -> None:
    u, weights = _tail_rule(tolerance)
    scale = np.sqrt(-np.log(tolerance)) / 2
    points = np.array([[0., 0., 0.], [0.5 - 1e-7, 0.1, -0.2], [0.5 + 1e-7, 0.1, -0.2]])
    moments = _tail_moments(1, points.ravel(), u)
    actual = moments.reshape(len(points), 3, -1).prod(axis=1) @ weights
    face_error = np.max(np.abs(actual - _constant_tail(points, scale)))

    # A unit-width source, width-two target, same parent index. Choose
    # different subindices and different target nodes on each axis.
    table = _tail_tables(4, tolerance, 2, 1)
    rows = np.array([4, 5, 4])
    nodes = np.array([1, 2, 0])
    point = np.array([0.5, -0.5, 0.5]) - np.cos((nodes + 0.5) * np.pi / 4)
    mixed = 4 * (table[rows, :, nodes, 0].prod(axis=0) @ weights)
    mixed_error = abs(mixed - _constant_tail(point[None], scale / 2)[0])
    print(f"tail tol={tolerance:g} G={len(u)} face={face_error:.4e} mixed={mixed_error:.4e}")
    assert face_error <= tolerance and mixed_error <= tolerance


def _graded_tree(periodic: bool) -> AdaptiveTree:
    tree = AdaptiveTree.uniform(-0.5 * np.ones(3), np.eye(3), 1, periodic=(periodic,) * 3)
    return tree.refine(np.arange(8) == 7, max_level=2)


@pytest.mark.parametrize("tolerance", [1e-8, 1e-10])
def test_free_space_same_tree_and_exterior(tolerance: float) -> None:
    # V and its normal derivative vanish at every face. Its zero extension
    # therefore solves the free-space problem without a surface charge.
    def source(xyz: np.ndarray) -> np.ndarray:
        square = xyz**2
        f = (1 - 4 * square) ** 2
        second = -16 + 192 * square
        laplacian = second * np.roll(f, 1, axis=1) * np.roll(f, 2, axis=1)
        return -laplacian.sum(axis=1) / (4 * np.pi)

    tree = _graded_tree(False)
    density = project_density(tree, source, order=5)
    solver = FastDmk(density, tolerance=tolerance)
    field = solver.solve()
    assert isinstance(field, LeafField) and field.tree is tree
    nodes = leaf_nodes(tree, density.order)
    probes = np.array([[-0.28, 0.09, -0.33], [0.0, 0.0, 0.0], [0.29, 0.17, 0.24]])
    exact = np.prod((1 - 4 * np.vstack((nodes, probes)) ** 2) ** 2, axis=1)
    values = np.concatenate((field.values().ravel(), field.evaluate(probes)))
    tree_error = np.max(np.abs(values - exact))
    point_error = np.max(np.abs(solver.apply(probes) - exact[-len(probes):]))

    cube = FastDmk(LeafDensity(_unit_tree(), np.ones((1, 1, 1, 1))), tolerance=tolerance)
    exterior = np.array([[1.3, 0.17, -0.09], [8.25, -0.7, 0.28], [-16.0, 1.7, -0.9]])
    reference = np.array([_constant_cube_potential(x) for x in exterior])
    far_error = np.max(np.abs(cube.apply(exterior) - reference))
    print(f"open tol={tolerance:g} tree={tree_error:.4e} point={point_error:.4e} "
          f"exterior={far_error:.4e}")
    assert tree_error <= tolerance and point_error <= tolerance and far_error <= tolerance


@pytest.mark.parametrize("tolerance", [1e-8, 1e-10])
def test_periodic_same_tree_against_sawtooth_and_ewald(tolerance: float) -> None:
    # V'' = -8 pi x, with periodic value and derivative and zero mean.
    tree = _graded_tree(True)
    density = project_density(tree, lambda points: 2 * points[:, 0], order=4)
    solver = FastPeriodicDmk(density, tolerance=tolerance)
    field = solver.solve()
    assert isinstance(field, LeafField) and field.tree is tree
    nodes = leaf_nodes(tree, density.order)
    probes = np.array([[0.125, 0.08, -0.06], [-0.12, 0.13, 0.1], [1.125, 0.08, -0.06]])
    x = (np.vstack((nodes, probes))[:, 0] + 0.5) % 1 - 0.5
    exact = (np.pi / 3) * x * (1 - 4 * x**2)
    values = np.concatenate((field.values().ravel(), field.evaluate(probes)))
    tree_error = np.max(np.abs(values - exact))
    direct = solver.apply(probes)
    point_error = np.max(np.abs(direct - exact[-len(probes):]))
    reference = PeriodicDmk(
        project_density(_unit_tree(periodic=True), lambda points: 2 * points[:, 0], order=2),
        tolerance=tolerance, source_quadrature_order=20, local_quadrature_order=20,
    )
    ewald_error = np.max(np.abs(direct[:2] - reference.apply(probes[:2])))
    mean = abs(field.integral())
    print(f"periodic tol={tolerance:g} tree={tree_error:.4e} point={point_error:.4e} "
          f"Ewald={ewald_error:.4e} mean={mean:.4e}")
    assert tree_error <= tolerance and point_error <= tolerance
    assert ewald_error <= tolerance and mean <= tolerance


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
