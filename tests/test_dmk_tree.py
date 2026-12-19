import numpy as np
import pytest

from pymuffintin.coulomb import AdaptiveTree, FastDmk, FastPeriodicDmk, LeafDensity


ORIGIN = np.array([-0.75, -1.5, -0.25])
LATTICE = 2 * np.eye(3)


def test_morton_layers_and_sparse_lookup() -> None:
    tree = AdaptiveTree.uniform(ORIGIN, LATTICE, 1)
    tree = tree.refine(np.isin(np.arange(8), [0, 4]), max_level=2)
    np.testing.assert_array_equal(tree.locate(tree.centers), np.arange(22))
    np.testing.assert_array_equal(tree.locate(np.stack((ORIGIN, ORIGIN + 2))), [0, 21])
    np.testing.assert_array_equal(tree.widths, 2.0 / (1 << tree.levels))
    np.testing.assert_array_equal(tree.layers[1].leaf_ids, [-1, 8, 9, 10, -1, 19, 20, 21])

    # The second block starts at code 32, so its keys collide with the
    # first block in the 33-bucket hash. A third octant has no child rows.
    layer = tree.layers[2]
    np.testing.assert_array_equal(layer.lookup(layer.indices), np.arange(16))
    np.testing.assert_array_equal(layer.lookup(np.array([[0, 0, 2]])), [-1])
    np.testing.assert_array_equal(layer.indices[:8], np.indices((2, 2, 2)).reshape(3, 8).T)
    np.testing.assert_array_equal(layer.indices[8:], layer.indices[:8] + [2, 0, 0])
    np.testing.assert_array_equal(tree.siblings, layer.leaf_ids.reshape(2, 8))


def test_periodic_corner_balance_and_sibling_coarsening() -> None:
    base = AdaptiveTree.uniform(ORIGIN, LATTICE, 1, periodic=(True, True, True))
    base = base.refine(np.arange(8) == 0, max_level=3)
    tree = base.refine(np.arange(15) == 0, max_level=3)
    # All seven other octants touch this fine patch across periodic seams.
    np.testing.assert_array_equal(np.bincount(tree.levels), [0, 0, 63, 8])
    np.testing.assert_array_equal(tree.locate(tree.centers + 2.0), np.arange(71))
    assert tree.refine(tree.levels == 3, max_level=3) is tree
    assert tree.coarsen(tree.levels == 2) is tree
    restored = tree.coarsen(np.ones(71, dtype=bool))
    np.testing.assert_array_equal(restored.levels, base.levels)
    np.testing.assert_array_equal(restored.indices, base.indices)


def test_balance_and_location_wrap_only_the_periodic_axes() -> None:
    tree = AdaptiveTree.uniform(ORIGIN, LATTICE, 1, periodic=(True, True, False))
    tree = tree.refine(np.arange(8) == 0, max_level=3)
    tree = tree.refine(np.arange(15) == 0, max_level=3)
    # Only the three other bottom octants touch the refined corner.
    np.testing.assert_array_equal(np.bincount(tree.levels), [0, 4, 31, 8])
    np.testing.assert_array_equal(tree.locate(tree.centers + [2.0, -2.0, 0.0]), np.arange(43))
    with pytest.raises(ValueError, match="outside root"):
        tree.locate(tree.centers + [0.0, 0.0, 2.0])


def test_balance_propagates_across_levels_in_both_directions() -> None:
    tree = AdaptiveTree.uniform(ORIGIN, LATTICE, 1)
    tree = tree.refine(np.arange(8) == 0, max_level=4)
    tree = tree.refine(np.arange(15) == 0, max_level=4)
    np.testing.assert_array_equal(np.bincount(tree.levels), [0, 7, 7, 8])
    with pytest.raises(ValueError, match="2:1 balance"):
        AdaptiveTree(ORIGIN, LATTICE, tree.levels, tree.indices, periodic=(True, True, True))

    # Split the inner corner of the level-3 patch. Its seven level-2
    # neighbors must split, forcing splits in the level-1 ring as well.
    fine = tree.refine(np.arange(22) == 7, max_level=4)
    np.testing.assert_array_equal(np.bincount(fine.levels), [0, 0, 56, 63, 8])
    eligible = np.ones(fine.levels.size, dtype=bool)
    eligible[np.flatnonzero(fine.levels == 4)[0]] = False
    assert fine.coarsen(eligible) is fine
    restored = fine.coarsen(np.ones_like(eligible))
    np.testing.assert_array_equal(restored.morton, tree.morton)


def test_union_takes_the_finer_partition_without_extra_splits() -> None:
    base = AdaptiveTree.uniform(ORIGIN, LATTICE, 1)
    left = base.refine(np.arange(8) == 0, max_level=3)
    left = left.refine(np.arange(15) == 0, max_level=3)
    right = base.refine(np.arange(8) == 7, max_level=3)
    right = right.refine(np.arange(15) == 14, max_level=3)
    union = left.union(right)
    np.testing.assert_array_equal(
        union.levels, [3] * 8 + [2] * 7 + [1] * 6 + [2] * 7 + [3] * 8
    )
    np.testing.assert_array_equal(union.morton, np.union1d(left.morton, right.morton))
    with pytest.raises(ValueError, match="overlap"):
        AdaptiveTree(ORIGIN, LATTICE, np.array([0, 1]), np.zeros((2, 3), dtype=np.int64))


def test_cubic_geometry_and_solver_boundary_scope() -> None:
    with pytest.raises(ValueError, match="cubic"):
        AdaptiveTree.uniform(ORIGIN, np.diag([2.0, 2.0, 3.0]), 0)
    with pytest.raises(ValueError, match="cubic"):
        AdaptiveTree.uniform(ORIGIN, np.array([[1., 0., 0.], [0.6, 0.8, 0.], [0., 0., 1.]]), 0)
    tree = AdaptiveTree.uniform(ORIGIN, LATTICE, 0, periodic=(True, True, False))
    density = LeafDensity(tree, np.zeros((1, 1, 1, 1)))
    with pytest.raises(ValueError, match="periodic"):
        FastDmk(density)
    with pytest.raises(ValueError, match="periodic"):
        FastPeriodicDmk(density)
