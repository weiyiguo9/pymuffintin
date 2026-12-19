from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from pymuffintin.coulomb import AdaptiveTree, ContinuousDmk, FastDmk, LeafDensity


def _uniform_densities(coefficients: np.ndarray) -> LeafDensity:
    tree = AdaptiveTree.uniform(
        np.full(3, -0.5, dtype=np.float64),
        np.eye(3, dtype=np.float64),
        level=1,
    )
    leaf_coefficients = np.broadcast_to(
        coefficients,
        (tree.levels.size, *coefficients.shape),
    ).copy()
    return LeafDensity(tree, leaf_coefficients)


def _uniform_constant_densities(level: int) -> LeafDensity:
    tree = AdaptiveTree.uniform(
        np.full(3, -0.5, dtype=np.float64),
        np.eye(3, dtype=np.float64),
        level=level,
    )
    return LeafDensity(
        tree,
        np.ones((tree.levels.size, 1, 1, 1), dtype=np.float64),
    )


def _adaptive_constant_densities() -> LeafDensity:
    tree = AdaptiveTree.uniform(np.full(3, -0.5), np.eye(3), 1)
    tree = tree.refine(np.arange(8) == 7, max_level=2)
    return LeafDensity(tree, np.ones((tree.levels.size, 1, 1, 1)))


@pytest.mark.parametrize("complex_density", [False, True])
def test_fast_dmk_matches_continuous_for_low_order_inside_and_outside(
    complex_density: bool,
) -> None:
    dtype = np.complex128 if complex_density else np.float64
    coefficients = np.zeros((2, 2, 2), dtype=dtype)
    coefficients[0, 0, 0] = 0.8 + (0.25j if complex_density else 0.0)
    coefficients[1, 0, 0] = -0.17 + (0.11j if complex_density else 0.0)
    coefficients[0, 1, 0] = 0.09 - (0.08j if complex_density else 0.0)
    density = _uniform_densities(coefficients)
    settings = dict(
        density=density,
        tolerance=1.0e-8,
        gaussian_order=14,
        local_quadrature_order=9,
    )
    reference = ContinuousDmk(**settings, source_quadrature_order=14)
    solver = FastDmk(**settings)
    targets = np.array(
        [
            [-0.31, -0.27, -0.19],
            [0.0, 0.0, 0.0],
            [0.29, 0.21, 0.33],
            [1.17, -0.14, 0.08],
            [-1.31, 0.22, -0.17],
        ],
        dtype=np.float64,
    )

    potential, work = solver.apply_with_work(targets)

    assert potential.dtype == np.dtype(dtype)
    np.testing.assert_allclose(potential, reference.apply(targets), rtol=2.0e-6, atol=2.0e-8)
    np.testing.assert_array_equal(solver.apply(targets), potential)
    assert work.leaf_source_transforms == density.tree.levels.size
    assert work.target_interpolations == targets.shape[0]
    assert work.local_remainder_evaluations <= 27 * targets.shape[0]


def test_fast_dmk_matches_continuous_on_a_two_to_one_partition() -> None:
    density = _adaptive_constant_densities()
    settings = dict(
        density=density,
        tolerance=1.0e-8,
        gaussian_order=14,
        local_quadrature_order=9,
    )
    solver = FastDmk(**settings)
    targets = np.array(
        [[-0.36, 0.12, 0.04], [0.18, 0.29, 0.31], [1.2, -0.1, 0.2]],
        dtype=np.float64,
    )

    np.testing.assert_allclose(
        solver.apply(targets),
        ContinuousDmk(**settings, source_quadrature_order=14).apply(targets),
        rtol=3.0e-6,
        atol=3.0e-8,
    )


def test_fast_dmk_far_work_depends_on_target_cells_not_target_count() -> None:
    density = _uniform_densities(np.ones((1, 1, 1), dtype=np.float64))
    solver = FastDmk(
        density=density,
        tolerance=1.0e-7,
        gaussian_order=10,
        local_quadrature_order=8,
    )
    one = np.array([[-0.31, -0.29, -0.27]], dtype=np.float64)
    many = np.repeat(one, 24, axis=0)

    _, one_work = solver.apply_with_work(one)
    _, many_work = solver.apply_with_work(many)

    assert many_work.same_level_translations == one_work.same_level_translations
    assert many_work.downward_interpolations == one_work.downward_interpolations
    assert many_work.target_interpolations == 24 * one_work.target_interpolations
    assert many_work.local_remainder_evaluations == 24 * one_work.local_remainder_evaluations
    with pytest.raises(FrozenInstanceError):
        many_work.same_level_translations = 0  # type: ignore[misc]


def test_fast_dmk_work_scales_with_hierarchy_not_leaf_target_product() -> None:
    work_by_level = []
    for level in (2, 3):
        density = _uniform_constant_densities(level)
        solver = FastDmk(
            density=density,
            tolerance=1.0e-1,
            gaussian_order=1,
            local_quadrature_order=1,
        )
        target_count = density.tree.levels.size
        targets = np.column_stack(
            (
                10.0 + 2.0 * np.arange(target_count, dtype=np.float64),
                np.zeros(target_count, dtype=np.float64),
                np.zeros(target_count, dtype=np.float64),
            )
        )
        _, work = solver.apply_with_work(targets)
        assert work.leaf_source_transforms == target_count
        assert work.target_interpolations == target_count
        assert work.local_remainder_evaluations == 0
        work_by_level.append(work)

    small, large = work_by_level
    assert large.total > small.total
    assert large.total <= 12 * small.total
