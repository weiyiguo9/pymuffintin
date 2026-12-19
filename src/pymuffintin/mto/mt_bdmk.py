"""Cubic ZeroCellMean electrostatics from an input valence tree and radial cores.

Electrons have positive number density, nuclei charge -Z. Each spherical
core plus point nucleus is split into a smooth Gaussian of charge N_c - Z
and a neutral local remainder. The Gaussian and the local potential extend
across cell and sphere boundaries; no muffin-tin radius enters this split.
All lengths are in bohr and energies in Hartree.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from math import floor, pi, sqrt

import numpy as np
from scipy.integrate import lebedev_rule
from scipy.interpolate import PPoly, make_interp_spline
from scipy.special import erfc, gammainccinv, roots_legendre

from pymuffintin.contracts import FloatArray, require_array
from pymuffintin.coulomb import FastPeriodicDmk, LeafDensity, LeafField, project_density


CoreTable = tuple[FloatArray, FloatArray]


def _radial_rule(edges: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Integrate on the input mesh, including any inserted image radii."""
    x, weights = roots_legendre(8)
    half = 0.5 * np.diff(edges)[:, None]
    return (edges[:-1, None] + half * (1 + x)).ravel(), (half * weights).ravel()


def _images(width: float, cutoff: float) -> FloatArray:
    """Image centers to consider after reduction to the nearest cell."""
    n = floor(cutoff / width + 0.5)
    return width * (np.indices((2 * n + 1,) * 3).reshape(3, -1).T - n)


class _Core:
    """Free radial Poisson integrals of a tabulated spherical number density."""

    def __init__(self, table: CoreTable) -> None:
        radii, values = table
        require_array("core radii", radii, np.float64, (None,))
        require_array("core density", values, np.float64, radii.shape)
        if radii[0] < 0 or np.any(np.diff(radii) <= 0):
            raise ValueError("core radii must increase from a nonnegative first radius")
        # p = 4 pi r n_c vanishes at the origin, also on a mesh starting at r0 > 0.
        p = 4 * pi * radii * values
        if radii[0] > 0:
            radii = np.r_[0., radii]
            p = np.r_[0., p]
        self.radii = radii
        self.p = PPoly.from_spline(make_interp_spline(radii, p, k=5))
        self.at_zero = float(self.p.integrate(0, radii[-1]))
        # B(r) = integral_0^r (r-t) p(t) dt. Thus r Phi_c = r Phi_c(0) - B(r).
        self.b = self.p.antiderivative(2)
        self.b_integral = self.b.antiderivative()
        r, dr = _radial_rule(radii)
        electrons = dr * r * self.p(r)
        self.charge = float(electrons.sum())
        self.second_moment = float(electrons @ (r**2))

    def tree_integral(
        self, field: LeafField, center: FloatArray, angular_order: int
    ) -> float:
        """Integrate n_c V_tree, retaining the core's radial sampling."""
        directions, angular = lebedev_rule(angular_order)
        points = center + self.radii[1:, None, None] * directions.T
        samples = field.evaluate(points.reshape(-1, 3)).reshape(-1, len(angular))
        mean = np.r_[field.evaluate(center[None]), samples @ angular / (4 * pi)]
        average = make_interp_spline(self.radii, mean, k=5)
        r, dr = _radial_rule(self.radii)
        return float((dr * r * self.p(r)) @ average(r))


class _LocalCharge:
    """One neutral f-g, with its own radial mesh and Gaussian exponent."""

    def __init__(
        self, z: float, alpha: float, core: CoreTable | None, tolerance: float
    ) -> None:
        self.z = z
        self.alpha = alpha
        self.core = None if core is None else _Core(core)
        electrons = 0.0 if self.core is None else self.core.charge
        moment = 0.0 if self.core is None else self.core.second_moment
        self.q = electrons - z
        self.second_moment = moment - 1.5 * self.q / alpha
        self.gaussian_cutoff = sqrt(gammainccinv(1.5, tolerance) / alpha)
        self.cutoff = self.gaussian_cutoff
        self.regular_origin = -2 * self.q * sqrt(alpha / pi)
        if self.core is not None:
            self.cutoff = max(self.cutoff, self.core.radii[-1])
            self.regular_origin += self.core.at_zero

    def gaussian(self, delta: FloatArray, width: float) -> FloatArray:
        """Periodize the normalized Gaussian by a product of three image sums."""
        delta = delta - width * np.rint(delta / width)
        n = floor(self.gaussian_cutoff / width + 0.5)
        shifts = width * np.arange(-n, n + 1)
        factors = np.exp(-self.alpha * (delta[:, :, None] + shifts)**2).sum(axis=2)
        return self.q * (self.alpha / pi)**1.5 * factors.prod(axis=1)

    def radial_potential(self, r: FloatArray) -> FloatArray:
        """r V_loc(r), including the nuclear term -Z at r = 0."""
        result = self.q * erfc(sqrt(self.alpha) * r)
        if self.core is not None:
            inner = r < self.core.radii[-1]
            x = r[inner]
            result[inner] += x * self.core.at_zero - self.core.b(x) - self.core.charge
        return result

    def primitive(self, r: FloatArray) -> FloatArray:
        """Integral of t V_loc(t) from zero to r for translated spherical means."""
        x = np.minimum(r, self.cutoff)
        result = self.q * (
            x * erfc(sqrt(self.alpha) * x) - np.expm1(-self.alpha * x**2) / sqrt(pi * self.alpha)
        )
        if self.core is not None:
            x = np.minimum(x, self.core.radii[-1])
            result += 0.5 * x**2 * self.core.at_zero - self.core.b_integral(x) - x * self.core.charge
        return result

    def translated_mean(self, radii: FloatArray, distances: FloatArray) -> FloatArray:
        """Sum r <V_loc> over noncentral images, including overlapping cores."""
        # For d > 0 the angular integral is [F(d+r) - F(|d-r|)]/(2 d r).
        d, counts = np.unique(distances, return_counts=True)
        r = radii[:, None]
        return (self.primitive(d + r) - self.primitive(np.abs(d - r))) @ (counts / (2 * d))


@dataclass(frozen=True)
class Electrostatics:
    """Input-density electrostatic field and per-cell SCF energy terms."""

    tree_density: LeafDensity
    tree_potential: LeafField
    pre_removal_charge: float
    gauge_shifts: FloatArray
    energy: float
    coulomb: float
    madelung: float
    regular_nuclear_potential: FloatArray
    _centers: FloatArray
    _local: tuple[_LocalCharge, ...]

    def evaluate(self, points: FloatArray) -> FloatArray:
        """Sample V_es at Cartesian points away from the point nuclei."""
        values = self.tree_potential.evaluate(points) + self.gauge_shifts.sum()
        tree = self.tree_density.tree
        local = tree.local_coordinates(points)
        for center, site in zip(self._centers, self._local, strict=True):
            images = _images(tree.width, site.cutoff)
            # Bound the point/image distance array for extended core meshes.
            batch = max(1, (1 << 18) // len(images))
            for start in range(0, len(points), batch):
                rows = slice(start, start + batch)
                delta = local[rows] - center
                delta -= tree.width * np.rint(delta / tree.width)
                radii = np.linalg.norm(delta[:, None] + images, axis=2)
                i, j = np.nonzero(radii <= site.cutoff)
                r = radii[i, j]
                if np.any(r == 0):
                    raise ValueError("V_es is singular at a nucleus; use regular_nuclear_potential")
                np.add.at(values[rows], i, site.radial_potential(r) / r)
        return values


def _local_interactions(
    sites: tuple[_LocalCharge, ...], centers: FloatArray, width: float, shift: float
) -> tuple[float, FloatArray]:
    """Return <n_c-g, V_local> and regular local potentials at the nuclei.

    V_local includes the summed gauge shift. Only the central nuclear
    singularity is omitted in the point contraction, not the finite core
    and compensation terms at the same site.
    """
    smooth = 0.0
    regular = np.full(len(sites), shift)
    for i, site in enumerate(sites):
        regular[i] += site.regular_origin
        separations = []
        # Resolve the kink at r=d in the spherical average of each point
        # charge. Keep the original radial mesh for the central -Z/r term.
        edges = [np.arange(0., site.gaussian_cutoff, 0.5 / sqrt(site.alpha)), [site.cutoff]]
        if site.core is not None:
            edges.append(site.core.radii)
        for j, other in enumerate(sites):
            delta = centers[i] - centers[j]
            delta -= width * np.rint(delta / width)
            reach = site.cutoff + other.cutoff
            distances = np.linalg.norm(delta + _images(width, reach), axis=1)
            if i == j:
                distances = distances[distances > 0]
            elif np.any(distances == 0):
                raise ValueError("distinct nuclei coincide under periodic wrapping")
            distances = distances[distances <= reach]
            separations.append(distances)
            edges.append(distances[distances < site.cutoff])
            d = distances[distances <= other.cutoff]
            regular[i] += np.sum(other.radial_potential(d) / d)

        radii, dr = _radial_rule(np.unique(np.concatenate(edges)))
        # The angular average is stored multiplied by r. Hence the nuclear
        # contribution is integrated as -Z * 4 pi r n_c(r) dr, not sampled
        # at a singular Cartesian node.
        radial = site.radial_potential(radii)
        for other, distances in zip(sites, separations, strict=True):
            if distances.size:
                radial += other.translated_mean(radii, distances)
        density = -4 * pi * radii * site.q * (site.alpha / pi)**1.5 * np.exp(-site.alpha * radii**2)
        if site.core is not None:
            inside = radii < site.core.radii[-1]
            density[inside] += site.core.p(radii[inside])
        # n_c-g has charge Z, so use its exact coupling to the gauge.
        smooth += (dr * density) @ radial + site.z * shift
    return float(smooth), regular


def solve_electrostatics(
    valence: LeafDensity,
    positions: FloatArray,
    nuclear_charges: FloatArray,
    alpha: FloatArray,
    core_tables: Sequence[CoreTable | None],
    *,
    tolerance: float,
    charge_tolerance: float,
    angular_order: int,
) -> Electrostatics:
    """Solve the p_R=0 split on the input valence partition, in atomic units.

    positions are Cartesian. A core table contains radii and spherical
    number density n_c(r), not 4 pi r² n_c(r); None denotes no core.
    The tables cover the full radial support, not just the hard spheres.
    alpha gives the site exponents in exp(-alpha r²). The caller supplies
    a tree resolving both the valence and the compensation Gaussians.
    """
    tree = valence.tree
    if np.iscomplexobj(valence.coefficients):
        raise TypeError("the physical valence density must be real")
    require_array("positions", positions, np.float64, (len(core_tables), 3))
    require_array("nuclear_charges", nuclear_charges, np.float64, (len(core_tables),))
    require_array("alpha", alpha, np.float64, (len(core_tables),))
    if not np.all(np.isfinite(alpha) & (alpha > 0)):
        raise ValueError("compensation exponents must be positive and finite")
    sites = tuple(
        _LocalCharge(z, exponent, core, tolerance)
        for z, exponent, core in zip(nuclear_charges, alpha, core_tables, strict=True)
    )
    centers = tree.local_coordinates(positions)

    def compensation(points: FloatArray) -> FloatArray:
        local = tree.local_coordinates(points)
        values = np.zeros(len(points))
        for center, site in zip(centers, sites, strict=True):
            values += site.gaussian(local - center, tree.width)
        return values

    gaussian = project_density(tree, compensation, order=valence.order)
    source = LeafDensity(tree, valence.coefficients + gaussian.coefficients)
    solver = FastPeriodicDmk(
        source, tolerance=tolerance, charge_tolerance=charge_tolerance,
        source_quadrature_order=max(16, source.order),
    )
    potential = solver.solve()
    shifts = (2 * pi / (3 * tree.width**3)) * np.array([site.second_moment for site in sites])
    smooth_local, regular_local = _local_interactions(sites, centers, tree.width, shifts.sum())

    # T = n_v + g, D = n_c - g, L = D - Z delta. Each potential has
    # zero mean. Reciprocity gives <T,V_L> = <L,V_T> without sampling
    # nuclear singularities at the tree nodes. All terms use the input.
    tree_at_sites = potential.evaluate(positions)
    core_tree = sum(
        site.core.tree_integral(potential, position, angular_order)
        for site, position in zip(sites, positions, strict=True) if site.core is not None
    )
    tree_tree = solver.density.inner(potential)
    cross = core_tree - gaussian.inner(potential) - nuclear_charges @ tree_at_sites
    local_local = smooth_local - nuclear_charges @ regular_local
    energy = 0.5 * tree_tree + cross + 0.5 * local_local
    coulomb = valence.inner(potential) + core_tree + cross + smooth_local
    return Electrostatics(
        tree_density=solver.density,
        tree_potential=potential,
        pre_removal_charge=solver.pre_removal_charge,
        gauge_shifts=shifts,
        energy=float(energy),
        coulomb=float(coulomb),
        madelung=float(2 * energy - coulomb),
        regular_nuclear_potential=tree_at_sites + regular_local,
        _centers=centers,
        _local=sites,
    )
