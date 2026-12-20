"""Continuous periodic overlapping-muffin-tin (OMT) potential fitting.

The reference is a constant plus superposed radial wells. Each site's own
well is pinned inside its hard sphere and has a fixed-degree tail matching through
the second derivative at both shell boundaries. Lengths are in bohr and
potentials in Hartree.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from math import comb
from typing import Iterator, Sequence, TypeAlias

import numpy as np
from numpy.polynomial.legendre import leggauss
from numpy.typing import NDArray
from scipy.interpolate import BSpline

from ..tensor import contract, eigh, inv, solve
from .shell import sphere_images


# One global model choice: do not tie regularity to radial sampling.
SHELL_FREE_MODES = 2
SHELL_DEGREE = 5 + SHELL_FREE_MODES

FloatArray: TypeAlias = NDArray[np.float64]
_GaussRule: TypeAlias = tuple[FloatArray, FloatArray]


@dataclass(frozen=True)
class OmtFitMoments:
    """Volume moments of the interstitial field and hard-sphere residual.

    ``interstitial_integral`` integrates the raw field outside hard balls.
    ``target_norm_squared`` integrates its square there plus the squared
    nonspherical field inside the balls. ``shell_moments`` project this
    piecewise target onto H0, H1, H2 and the free bubbles, in that order.
    An inactive site has an empty array.
    """

    interstitial_integral: float
    target_norm_squared: float
    shell_moments: tuple[FloatArray, ...]


@dataclass(frozen=True)
class OmtFitDiagnostics:
    """Continuous residual, overlap and scaled Gram spectrum for one fit.

    Squared residuals that are negative only within the cancellation bound
    report zero; this does not resolve a residual below that bound.
    """

    weighted_residual_norm: float
    weighted_rms: float
    overlap_fractions: FloatArray
    smallest_scaled_eigenvalue: float
    largest_scaled_eigenvalue: float

    @property
    def maximum_overlap_fraction(self) -> float:
        return float(np.max(self.overlap_fractions))


def _nearest_image_distances(
    displacements: FloatArray,
    lattice: FloatArray,
    inverse_lattice: FloatArray,
) -> FloatArray:
    """Return exact nearest-image distances for a batch of displacements.

    Fractional-coordinate rounding supplies an upper bound for the nearest
    image, not necessarily the nearest image itself in a skew cell.  The
    inverse lattice turns the largest rounded-candidate norm in the batch
    into a finite translation box containing every possible improvement.
    """

    vectors = np.asarray(displacements, dtype=float)
    if len(vectors) == 0:
        return np.empty(0, dtype=float)

    fractional = solve(lattice.T, vectors.T).T
    fractional -= np.floor(fractional)
    rounded = np.rint(fractional)
    initial_images = contract("ni,ij->nj", fractional - rounded, lattice)
    initial_norms = np.linalg.norm(initial_images, axis=1)
    coordinate_bounds = np.max(initial_norms) * np.linalg.norm(inverse_lattice, axis=0)
    lower = np.ceil(-coordinate_bounds).astype(np.int64)
    upper = np.floor(1.0 + coordinate_bounds).astype(np.int64)
    translations = np.array(
        list(
            product(
                range(lower[0], upper[0] + 1),
                range(lower[1], upper[1] + 1),
                range(lower[2], upper[2] + 1),
            )
        ),
        dtype=np.int64,
    )

    distances = np.empty(len(vectors), dtype=float)
    chunk_size = max(1, 500_000 // len(translations))
    for start in range(0, len(vectors), chunk_size):
        stop = min(start + chunk_size, len(vectors))
        images = contract(
            "nki,ij->nkj",
            fractional[start:stop, None, :] - translations[None, :, :],
            lattice,
        )
        distances[start:stop] = np.min(np.linalg.norm(images, axis=2), axis=1)
    return distances


def _shortest_lattice_distance(
    lattice: FloatArray, inverse_lattice: FloatArray
) -> float:
    """Return the exact shortest nonzero lattice translation length."""

    initial_translations = np.array(
        [shift for shift in product((-1, 0, 1), repeat=3) if shift != (0, 0, 0)],
        dtype=np.int64,
    )
    initial_images = contract("ni,ij->nj", -initial_translations, lattice)
    best_norm = float(np.min(np.linalg.norm(initial_images, axis=1)))
    coordinate_bounds = best_norm * np.linalg.norm(inverse_lattice, axis=0)
    lower = np.ceil(-coordinate_bounds).astype(np.int64)
    upper = np.floor(coordinate_bounds).astype(np.int64)
    translations = np.array(
        list(
            product(
                range(lower[0], upper[0] + 1),
                range(lower[1], upper[1] + 1),
                range(lower[2], upper[2] + 1),
            )
        ),
        dtype=np.int64,
    )
    translations = translations[np.any(translations != 0, axis=1)]
    images = contract("ni,ij->nj", -translations, lattice)
    return float(np.min(np.linalg.norm(images, axis=1), initial=best_norm))


def periodic_distances(
    points: FloatArray,
    centers: FloatArray,
    lattice: FloatArray,
) -> FloatArray:
    """Return exact nearest-image distances from points to periodic centers."""

    sample_points = np.asarray(points, dtype=float)
    sites = np.asarray(centers, dtype=float)
    cell = np.asarray(lattice, dtype=float)
    inverse_cell = inv(cell)
    distances = np.empty((len(sample_points), len(sites)), dtype=float)
    if len(sample_points) == 0 or len(sites) == 0:
        return distances
    point_chunk_size = max(1, 100_000 // len(sites))
    for start in range(0, len(sample_points), point_chunk_size):
        stop = min(start + point_chunk_size, len(sample_points))
        displacements = sample_points[start:stop, None, :] - sites[None, :, :]
        distances[start:stop] = _nearest_image_distances(
            displacements.reshape(-1, 3), cell, inverse_cell
        ).reshape(stop - start, len(sites))
    return distances


def overlap_fractions(
    lattice: FloatArray,
    centers: FloatArray,
    potential_radii: FloatArray,
) -> FloatArray:
    r"""Return exact periodic sphere-overlap fractions.

    Entry ``(i,j)`` is
    :math:`\omega_{ij}=(s_i+s_j)/d_{ij}-1`, with ``d`` the exact nearest-image
    distance.  Diagonal entries compare a site with its nearest nonzero
    periodic image.
    """

    cell = np.asarray(lattice, dtype=float)
    sites = np.asarray(centers, dtype=float)
    radii = np.asarray(potential_radii, dtype=float)
    inverse_cell = inv(cell)
    result = np.empty((len(sites), len(sites)), dtype=float)
    if len(sites) == 0:
        return result
    diagonal_distance = _shortest_lattice_distance(cell, inverse_cell)
    diagonal = 2.0 * radii / diagonal_distance - 1.0
    np.fill_diagonal(result, diagonal)
    left, right = np.triu_indices(len(sites), k=1)
    if len(left):
        displacements = sites[left] - sites[right]
        distances = _nearest_image_distances(displacements, cell, inverse_cell)
        fractions = (radii[left] + radii[right]) / distances - 1.0
        result[left, right] = fractions
        result[right, left] = fractions
    return result


def nearest_neighbor_distance(lattice: FloatArray, centers: FloatArray) -> float:
    """Return the shortest exact periodic distance between any two sites or images."""

    cell = np.asarray(lattice, dtype=float)
    sites = np.asarray(centers, dtype=float)
    inverse_cell = inv(cell)
    if len(sites) == 0:
        return np.inf
    best = _shortest_lattice_distance(cell, inverse_cell)
    left, right = np.triu_indices(len(sites), k=1)
    if len(left):
        displacements = sites[left] - sites[right]
        best = min(
            best,
            float(np.min(_nearest_image_distances(displacements, cell, inverse_cell))),
        )
    return best


def overlapping_images(
    lattice: FloatArray,
    centers: FloatArray,
    site: int,
    radius: float,
    other_radii: FloatArray,
) -> Iterator[tuple[int, FloatArray]]:
    """Yield displacements from a home site to all intersecting images."""

    inverse = inv(lattice)
    inverse_lengths = np.linalg.norm(inverse, axis=0)
    for other, other_radius in enumerate(other_radii):
        reach = radius + other_radius
        delta = centers[other] - centers[site]
        fractional = delta @ inverse
        bounds = reach * inverse_lengths
        lower = np.ceil(-bounds - fractional).astype(int)
        upper = np.floor(bounds - fractional).astype(int)
        for shift in product(*(range(lo, hi + 1) for lo, hi in zip(lower, upper, strict=True))):
            if other == site and shift == (0, 0, 0):
                continue
            displacement = delta + np.asarray(shift) @ lattice
            distance_squared = displacement @ displacement
            if distance_squared == 0.0:
                raise ValueError(f"OMT sites {site} and {other} share a periodic center")
            if distance_squared < reach**2:
                yield other, displacement


def _bernstein_columns() -> FloatArray:
    """Hermite lift and free bubbles in a common Bernstein basis on [0,1]."""

    def product_column(p: int, q: int) -> FloatArray:
        # Degree elevate x^p (1-x)^q by multiplying by (x + (1-x))^(d-p-q).
        column = np.zeros(SHELL_DEGREE + 1)
        degree = SHELL_DEGREE - p - q
        for i in range(degree + 1):
            column[p + i] = comb(degree, i) / comb(SHELL_DEGREE, p + i)
        return column

    a, b, c = (product_column(i, 3) for i in range(3))
    columns = [a + 3 * b + 6 * c, b + 3 * c, 0.5 * c]
    for k in range(SHELL_FREE_MODES):
        # x^3 (1-x)^3 [x - (1-x)]^k.
        columns.append(sum(
            (-1)**(k - i) * comb(k, i) * product_column(3 + i, 3 + k - i)
            for i in range(k + 1)
        ))
    return np.column_stack(columns)


_SHELL_COLUMNS = _bernstein_columns()


def radial_basis(knots: FloatArray) -> BSpline:
    """Whole-shell H0, H1, H2 and bubble functions, independent of mesh density."""
    endpoints = np.repeat(knots[[0, -1]], SHELL_DEGREE + 1)
    return BSpline(endpoints, _SHELL_COLUMNS, SHELL_DEGREE, extrapolate=False)


@dataclass(frozen=True)
class OmtShellReference:
    """An overlapping-muffin-tin reference with pinned interiors and fitted shells.

    The reference potential is ``constant + sum_R v_R(|r-R|)``.  Inside its
    hard sphere ``a_R`` every well is pinned to the exact spherical average
    of the full potential, ``v_R = V_sph,R - constant``; between ``a_R`` and
    the potential radius ``s_R`` it is one polynomial matching the pinned
    value, slope and curvature at ``a_R`` and zero through second order at
    ``s_R``. Potential spheres may overlap; hard spheres may not. Sites
    with ``s_R == a_R`` have a single knot and no tail. The native ``shell_knots``
    are sampling and matrix integration panels, not fit breakpoints.
    """

    lattice: FloatArray
    centers: FloatArray
    hard_radii: FloatArray
    potential_radii: FloatArray
    shell_knots: tuple[FloatArray, ...]
    shell_splines: tuple[BSpline | None, ...]
    constant: float
    diagnostics: OmtFitDiagnostics

    def has_shell(self, site: int) -> bool:
        return self.shell_splines[site] is not None

    @property
    def has_any_shell(self) -> bool:
        return any(spline is not None for spline in self.shell_splines)

    def shell_potential(self, site: int, distances: FloatArray) -> FloatArray:
        """Return the tail ``v_R`` at distances from site ``R``; zero off the shell."""

        radii = np.asarray(distances, dtype=float)
        values = np.zeros_like(radii)
        spline = self.shell_splines[site]
        if spline is not None:
            knots = self.shell_knots[site]
            inside = (radii >= knots[0]) & (radii <= knots[-1])
            values[inside] = spline(radii[inside])
        return values

    def tail_field(self, points: FloatArray) -> FloatArray:
        """Return ``constant + sum`` of all periodic tails at Cartesian points."""

        sample_points = np.asarray(points, dtype=float)
        values = np.full(len(sample_points), self.constant)
        for site, indices, displacements in sphere_images(
            sample_points, self.lattice, self.centers, self.hard_radii, self.potential_radii
        ):
            np.add.at(
                values,
                indices,
                self.shell_potential(site, np.linalg.norm(displacements, axis=1)),
            )
        return values


@dataclass(frozen=True)
class _Panel:
    lower: float
    upper: float
    controls: slice
    basis: BSpline


def _mapped_gauss(
    lower: float | FloatArray, upper: float | FloatArray, rule: _GaussRule,
) -> tuple[FloatArray, FloatArray]:
    nodes, weights = rule
    span = (np.asarray(upper) - lower)[..., None]
    return (
        np.asarray(lower)[..., None] + span * (0.5 * (nodes + 1.0)),
        span * (0.5 * weights),
    )


def _lens_block(
    left: _Panel,
    right_lower: float,
    right_upper: float,
    right_basis: BSpline | None,
    distance: float,
    outer_rule: _GaussRule,
    inner_rule: _GaussRule,
) -> FloatArray | None:
    """Integrate a pair of radial panels; a missing right basis is the unit ball."""

    d, u, v = distance, right_lower, right_upper
    lower = max(left.lower, d - v, u - d)
    upper = min(left.upper, d + v)
    if lower >= upper:
        return None

    # Split where the affine bounds on t change, including at r = d.
    cuts = (d, abs(d - u), d + u, abs(d - v), d + v)
    edges = np.array([lower, *sorted({x for x in cuts if lower < x < upper}), upper])
    r, wr = _mapped_gauss(edges[:-1], edges[1:], outer_rule)
    r, wr = r.ravel(), wr.ravel()
    t, wt = _mapped_gauss(np.maximum(u, np.abs(d - r)), np.minimum(v, d + r), inner_rule)
    inner = (
        np.sum(wt * t, axis=1, keepdims=True) if right_basis is None
        else contract("rt,rtj->rj", wt * t, right_basis(t))
    )
    return contract("ri,r,rj->ij", left.basis(r), (2 * np.pi / d) * wr * r, inner)


def _shell_geometry(
    lattice: FloatArray,
    centers: FloatArray,
    hard: FloatArray,
    panels: Sequence[_Panel | None],
    size: int,
    quadrature_scale: int,
) -> tuple[FloatArray, FloatArray]:
    """Integrate all periodic basis products and their interstitial moments."""
    # For degree d, the inner and outer bipolar degrees are d+1 and 2d+3.
    outer_rule = leggauss((SHELL_DEGREE + 2) * quadrature_scale)
    inner_rule = leggauss(((SHELL_DEGREE + 3) // 2) * quadrature_scale)
    mass = np.zeros((size, size))
    indicator = np.zeros(size)
    reach = np.array([
        max(radius, panel.upper) if panel is not None else radius
        for radius, panel in zip(hard, panels, strict=True)
    ])
    for site, home in enumerate(panels):
        if home is None:
            continue
        indices = home.controls
        r, wr = _mapped_gauss(home.lower, home.upper, outer_rule)
        basis_values = home.basis(r)
        weight = 4 * np.pi * wr * r**2
        mass[indices, indices] = contract("ri,r,rj->ij", basis_values, weight, basis_values)
        indicator[indices] = weight @ basis_values
        upper = min(home.upper, hard[site])
        if home.lower < upper:
            r, wr = _mapped_gauss(home.lower, upper, outer_rule)
            indicator[indices] -= (4 * np.pi * wr * r**2) @ home.basis(r)
        for other, displacement in overlapping_images(lattice, centers, site, home.upper, reach):
            distance = float(np.linalg.norm(displacement))
            block = _lens_block(home, 0.0, hard[other], None, distance, outer_rule, inner_rule)
            if block is not None:
                indicator[indices] -= block[:, 0]
            right = panels[other]
            if other < site or right is None:
                continue
            block = _lens_block(
                home, right.lower, right.upper, right.basis, distance, outer_rule, inner_rule,
            )
            if block is not None:
                mass[indices, right.controls] += block
                if other != site:
                    mass[right.controls, indices] += block.T

    # Nonzero self images contribute both translations, without halving their sum.
    return 0.5 * (mass + mass.T), indicator


def fit_omt_shells(
    *,
    lattice: FloatArray,
    centers: FloatArray,
    hard_radii: FloatArray,
    potential_radii: FloatArray,
    shell_knots: Sequence[FloatArray],
    hard_sphere_jets: FloatArray,
    moments: OmtFitMoments,
    quadrature_scale: int = 1,
) -> OmtShellReference:
    """Fit the constant and all free controls to continuous volume moments.

    Each hard-sphere jet gives the spherical value, slope and curvature at
    the inner endpoint. The outer endpoint has a zero jet. An active shell
    has the same two free modes regardless of its native panel count.
    A single knot contributes no tail.
    """

    cell = np.asarray(lattice, dtype=float)
    sites = np.asarray(centers, dtype=float)
    hard = np.asarray(hard_radii, dtype=float)
    outer = np.asarray(potential_radii, dtype=float)
    knots = tuple(np.asarray(site_knots, dtype=float) for site_knots in shell_knots)
    jets = np.asarray(hard_sphere_jets, dtype=float)
    if not (len(sites) == len(hard) == len(outer) == len(knots)) or jets.shape != (len(sites), 3):
        raise ValueError("each site requires two radii, shell knots and a three-entry jet")
    for site, site_knots in enumerate(knots):
        if (
            site_knots.ndim != 1 or not len(site_knots)
            or not np.isfinite(site_knots).all() or np.any(np.diff(site_knots) <= 0)
        ):
            raise ValueError("shell knots must be a strictly increasing 1D array")
        if abs(site_knots[0] - hard[site]) > 1.0e-12 * max(1.0, hard[site]) or abs(
            site_knots[-1] - outer[site]
        ) > 1.0e-12 * max(1.0, outer[site]):
            raise ValueError("shell knots must run from the hard radius to the potential radius")
    counts = tuple(_SHELL_COLUMNS.shape[1] if len(nodes) > 1 else 0 for nodes in knots)
    if len(moments.shell_moments) != len(counts) or any(
        np.shape(values) != (count,)
        for values, count in zip(moments.shell_moments, counts, strict=True)
    ):
        raise ValueError("OMT shell moments must contain one value per radial basis function")

    volume = abs(np.linalg.det(cell))
    interstitial_volume = volume - (4 * np.pi / 3) * np.sum(hard**3)
    if not interstitial_volume > 0.0:
        raise ValueError("OMT fitting requires positive interstitial volume")
    overlaps = overlap_fractions(cell, sites, outer)
    if not np.isfinite(overlaps).all():
        raise ValueError("OMT sphere overlaps are not finite; check the periodic centers and radii")

    # Only the endpoint data and global trial policy determine the
    # constrained space. Geometry and field projection see the same columns.
    panels: list[_Panel | None] = []
    size = sum(counts)
    lift = np.zeros(size)
    background = np.zeros(size)
    free_mask = np.zeros(size, dtype=bool)
    target = np.concatenate(moments.shell_moments)
    start = 0
    for nodes, jet, count in zip(knots, jets, counts, strict=True):
        if not count:
            panels.append(None)
            continue
        stop = start + count
        panel = _Panel(nodes[0], nodes[-1], slice(start, stop), radial_basis(nodes))
        panels.append(panel)
        width = panel.upper - panel.lower
        lift[start : start + 3] = jet * [1.0, width, width**2]
        background[start] = 1.0  # V0 multiplies I minus the sum of the H0 lifts.
        free_mask[start + 3 : stop] = True
        start = stop

    mass, indicator = _shell_geometry(cell, sites, hard, panels, size, quadrature_scale)
    free = np.flatnonzero(free_mask)
    mass_lift = mass @ lift
    coupling = indicator - mass @ background
    gram = np.empty((len(free) + 1, len(free) + 1))
    gram[0, 0] = interstitial_volume - (indicator + coupling) @ background
    gram[0, 1:] = gram[1:, 0] = coupling[free]
    gram[1:, 1:] = mass[np.ix_(free, free)]
    rhs = np.empty(len(gram))
    rhs[0] = moments.interstitial_integral - background @ target - coupling @ lift
    rhs[1:] = (target - mass_lift)[free]

    diagonal = np.diag(gram)
    if not np.isfinite(gram).all() or np.any(diagonal <= 0.0):
        raise ValueError(f"invalid OMT Gram of size {len(gram)}; diagonal={diagonal}")
    if not np.isfinite(rhs).all():
        raise ValueError("OMT right-hand side is not finite")
    scales = np.sqrt(diagonal)
    scaled = gram / (scales[:, None] * scales[None, :])
    eigenvalues, _ = eigh(scaled)
    eps = np.finfo(float).eps
    if not np.isfinite(eigenvalues).all() or eigenvalues[0] <= len(gram) * eps * eigenvalues[-1]:
        raise ValueError(f"singular scaled OMT Gram of size {len(gram)}; spectrum={eigenvalues}")
    coefficients = solve(scaled, rhs / scales) / scales

    constant = float(coefficients[0])
    controls = lift - constant * background
    controls[free] = coefficients[1:]
    splines = tuple(
        None if panel is None else BSpline(
            panel.basis.t, panel.basis.c @ controls[panel.controls],
            panel.basis.k, extrapolate=False,
        )
        for panel in panels
    )
    terms = np.array([
        moments.target_norm_squared, -2 * (lift @ target), lift @ mass_lift,
        -2 * (coefficients @ rhs), coefficients @ (gram @ coefficients),
    ])
    residual_squared = float(np.sum(terms))
    cancellation_bound = 8 * max(1, len(lift)) * eps * np.sum(np.abs(terms))
    if not np.isfinite(residual_squared) or residual_squared < -cancellation_bound:
        raise ValueError(f"invalid OMT squared residual {residual_squared}; terms={terms}")
    residual_squared = max(0.0, residual_squared)
    diagnostics = OmtFitDiagnostics(
        weighted_residual_norm=float(np.sqrt(residual_squared)),
        weighted_rms=float(np.sqrt(residual_squared / volume)),
        overlap_fractions=overlaps,
        smallest_scaled_eigenvalue=float(eigenvalues[0]),
        largest_scaled_eigenvalue=float(eigenvalues[-1]),
    )
    return OmtShellReference(
        lattice=cell,
        centers=sites,
        hard_radii=hard,
        potential_radii=outer,
        shell_knots=knots,
        shell_splines=splines,
        constant=constant,
        diagnostics=diagnostics,
    )
