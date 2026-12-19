"""Time a same-tree solve and print its sparse smooth-band work model."""

from __future__ import annotations

from time import perf_counter

import numpy as np

from pymuffintin.coulomb import AdaptiveTree, CoulombKernelSplit, FastDmk, FastPeriodicDmk, LeafDensity
from pymuffintin.coulomb.fast_dmk import (
    _GAUSSIAN_BLOCK,
    _SWEEP_SCRATCH_ELEMENTS,
    _band_stencils,
)


def _time_solve(periodic: bool, tolerance: float) -> None:
    # Same unit cube, densities and 512 interior nodes as the D0a baseline.
    tree = AdaptiveTree.uniform(-0.5 * np.ones(3), np.eye(3), 1, periodic=(periodic,) * 3)
    p = 4
    coefficients = np.zeros((8, p, p, p))
    coefficients[:, 0, 0, 0] = (-1.) ** tree.indices.sum(axis=1) if periodic else 1.
    density = LeafDensity(tree, coefficients)
    kernel = FastPeriodicDmk if periodic else FastDmk
    start = perf_counter()
    solver = kernel(density, tolerance=tolerance)
    setup = perf_counter()
    potential = solver.solve()
    end = perf_counter()
    assert np.isfinite(potential.coefficients).all()
    print(
        f"{kernel.__name__} tol={tolerance:g} p={p} leaves=8 nodes={8*p**3} "
        f"q={solver.kernel_split.proxy_order(p)} G={solver.gaussian_order} "
        f"setup={setup-start:.6f}s solve={end-setup:.6f}s total={end-start:.6f}s"
    )


def _sparse_cost(tolerance: float) -> None:
    tree = AdaptiveTree.uniform(np.zeros(3), np.eye(3), 2, periodic=(True,) * 3)
    corners = np.all(tree.indices < 2, axis=1) | np.all(tree.indices >= 2, axis=1)
    tree = tree.refine(corners, max_level=3)
    split = CoulombKernelSplit(tree.width, tree.max_level, tolerance)
    q = split.proxy_order(4)
    block = min(_GAUSSIAN_BLOCK, split.gaussian_order)
    batch = max(1, _SWEEP_SCRATCH_ELEMENTS // (q**3 * block))
    for level, layer in enumerate(tree.layers):
        width = tree.width / 2**level
        radius = int(split.correction_bands[level].cutoff_radius / width) + 1
        stencils, edges = _band_stencils(
            layer.indices, layer.indices, tree.periodic, 1 << level,
            np.arange(-radius, radius + 1), batch,
        )
        x, y, targets = (rows for rows, _ in stencils)
        elements = q**3 * (targets + block * (x + y))
        print(
            f"sparse tol={tolerance:g} level={level} cells={targets} mixed=({x},{y}) "
            f"edges={edges} flops={2 * split.gaussian_order * edges * q**4} "
            f"translation_bytes={8 * elements}"
        )


if __name__ == "__main__":
    for tolerance in (1e-8, 1e-10):
        _time_solve(False, tolerance)
        _time_solve(True, tolerance)
        _sparse_cost(tolerance)
