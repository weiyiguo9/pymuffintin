"""Nonmagnetic LDA-PW92 on a periodic density tree with radial core overlays."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.integrate import lebedev_rule
from scipy.special import betaincc

from pymuffintin.contracts import FloatArray, require_array
from pymuffintin.coulomb import LeafField, leaf_nodes
from pymuffintin.coulomb.tree import PERIODIC, AdaptiveTree

from .mt_bdmk import CoreTable, _Core, _images, _radial_rule


@dataclass(frozen=True)
class _Patch:
    center: FloatArray
    core: _Core
    radius: float

    def weight(self, distances: FloatArray) -> FloatArray:
        # 1-w vanishes as r^12 at the cusp, and w joins zero with six
        # continuous derivatives at the outer edge of the partition.
        return betaincc(6, 7, np.minimum(distances / self.radius, 1.0)**2)


def _radial_density(
    tree: AdaptiveTree,
    patches: tuple[_Patch, ...],
    points: FloatArray,
    *,
    partition: bool,
) -> tuple[FloatArray, FloatArray]:
    """Sum complete radial parts, including overlapping periodic tails."""
    local = tree.local_coordinates(points)
    density = np.zeros(len(points))
    weights = np.zeros(len(points))
    for patch in patches:
        support = patch.core.radii[-1]
        images = _images(tree.width, support)
        batch = max(1, (1 << 18) // len(images))
        for start in range(0, len(points), batch):
            rows = slice(start, start + batch)
            delta = local[rows] - patch.center
            delta -= tree.width * np.rint(delta / tree.width)
            if partition:
                weights[rows] += patch.weight(np.linalg.norm(delta, axis=1))
            distances = np.linalg.norm(delta[:, None] + images, axis=2)
            i, j = np.nonzero(distances <= support)
            r = distances[i, j]
            # The common core spline represents p = 4 pi r n_c. Its
            # derivative, not a division by zero, gives 4 pi n_c(0).
            p = patch.core.p
            values = np.divide(p(r), r, out=np.full_like(r, p(0., nu=1)), where=r != 0)
            np.add.at(density[rows], i, values / (4 * np.pi))
    return density, weights


def _integrands(density: FloatArray) -> FloatArray:
    from libmuffintin import evaluate_xc_points

    energy_density, potential = evaluate_xc_points("lda-pw92", density)
    return np.column_stack((energy_density, density * potential))


@dataclass(frozen=True)
class ExchangeCorrelation:
    """Cell integrals in Ha and the pointwise total-density XC potential."""

    energy: float
    density_potential_integral: float
    _valence: LeafField
    _patches: tuple[_Patch, ...]

    def evaluate(self, points: FloatArray) -> FloatArray:
        """Evaluate V_xc at Cartesian points, without interpolating the cusp."""
        from libmuffintin import evaluate_xc_points

        density = self._valence.evaluate(points)
        if self._patches:
            radial, _ = _radial_density(self._valence.tree, self._patches, points, partition=False)
            density += radial
        return evaluate_xc_points("lda-pw92", density)[1]


def evaluate_xc(
    valence: LeafField,
    positions: FloatArray,
    core_tables: Sequence[CoreTable | None],
    partition_radii: FloatArray,
    *,
    angular_order: int,
) -> ExchangeCorrelation:
    """Integrate n eps_xc and n V_xc on a periodic tree plus radial meshes.

    positions are Cartesian. Each core table is (radii, n_c) as in
    solve_electrostatics. The caller chooses nonoverlapping window radii
    inside its hard spheres. They do not truncate the physical core tables.
    Use empty site arrays for a purely smooth field.
    """
    tree = valence.tree
    tree.require_boundary(PERIODIC)
    if np.iscomplexobj(valence.coefficients):
        raise TypeError("the physical valence density must be real")
    require_array("positions", positions, np.float64, (len(core_tables), 3))
    require_array("partition_radii", partition_radii, np.float64, (len(core_tables),))
    centers = tree.local_coordinates(positions)
    patches = tuple(
        _Patch(center, _Core(table), radius)
        for center, table, radius in zip(centers, core_tables, partition_radii, strict=True)
        if table is not None
    )
    if patches:
        active = np.stack([patch.center for patch in patches])
        radii = np.array([patch.radius for patch in patches])
        delta = active[:, None] - active
        delta -= tree.width * np.rint(delta / tree.width)
        distances = np.linalg.norm(delta, axis=2)
        np.fill_diagonal(distances, tree.width)
        if not np.all(radii > 0) or np.any(radii[:, None] + radii > distances):
            raise ValueError("XC partition radii must be positive and windows must not overlap")

    # Integrate the common smooth term once. Partition only F(n)-F(n_v),
    # so a constant background cancels pointwise, not between two grids.
    smooth = valence.values().ravel()
    terms = _integrands(smooth)
    if patches:
        points = leaf_nodes(tree, valence.order)
        radial, weight = _radial_density(tree, patches, points, partition=True)
        terms += (1 - weight[:, None]) * (_integrands(smooth + radial) - terms)
    shape = valence.coefficients.shape
    totals = np.array([
        LeafField.from_values(tree, samples.reshape(shape)).integral() for samples in terms.T
    ])

    if patches:
        directions, angular = lebedev_rule(angular_order)
        for patch in patches:
            mesh = patch.core.radii
            r, dr = _radial_rule(np.r_[mesh[mesh < patch.radius], patch.radius])
            nodes = tree.cartesian(patch.center) + r[:, None, None] * directions.T
            points = nodes.reshape(-1, 3)
            smooth = valence.evaluate(points)
            radial, _ = _radial_density(tree, patches, points, partition=False)
            correction = _integrands(smooth + radial) - _integrands(smooth)
            weights = (dr * r**2 * patch.weight(r))[:, None] * angular
            totals += weights.ravel() @ correction
    return ExchangeCorrelation(float(totals[0]), float(totals[1]), valence, patches)
