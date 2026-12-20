"""Full-potential matrix corrections in the periodic augmented NMTO basis.

The reference kink Hamiltonian contains spherical active-channel potentials
and a constant free-envelope potential.  Inactive free partial waves inside
the spheres therefore need their spherical potential correction as well as
the nonspherical correction.  The overlap and reference KH kinetic operator
are unchanged.
"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from itertools import chain
from math import pi
from typing import TYPE_CHECKING, Mapping

import numpy as np
from numpy.typing import NDArray

from ..tensor import contract
from .density import uniform_grid
from .omt import OmtShellReference
from .periodic_density import PeriodicNmtoBasisEvaluator, nearest_sites
from .usw import (
    RealHarmonic,
    complex_spherical_harmonics,
    real_spherical_harmonics,
    real_spherical_harmonics_with_gradients,
)

if TYPE_CHECKING:
    from .parallel import NmtoParallel


FloatArray = NDArray[np.float64]
ComplexArray = NDArray[np.complex128]
_QUADRATURE_BLOCK_SIZE = 8192


@dataclass(frozen=True)
class RegionalPotentialField:
    """Uncontracted scalar coefficients shared by the fit and matrix sampler."""

    g_vectors: NDArray[np.int64]
    raw_coefficients: ComplexArray
    radii: tuple[FloatArray, ...]
    channels: tuple[tuple[RealHarmonic, ...], ...]
    mt_coefficients: tuple[ComplexArray, ...]
    angular_basis: str

    @classmethod
    def from_export(cls, exported: Mapping[str, object]) -> RegionalPotentialField:
        if exported.get("raw_components_version") != 1:
            raise ValueError(
                "NMTO requires libmuffintin RegionalPotential.export_interstitial() "
                "with raw_components_version = 1"
            )
        offsets = np.asarray(exported["mt_mesh_offsets"], dtype=np.int64)
        radii = np.split(np.asarray(exported["mt_mesh_radii"], dtype=float), offsets[1:-1])
        labels = np.asarray(exported["mt_channel_labels"], dtype=np.int64)
        samples = np.asarray(exported["mt_sample_offsets"], dtype=np.int64)
        components = np.asarray(exported["mt_components"], dtype=np.complex128)
        rows = np.split(components[0], samples[1:-1])
        channels = []
        coefficients = []
        for site in range(len(radii)):
            indices = np.flatnonzero(labels[:, 0] == site)
            channels.append(tuple(
                RealHarmonic(int(labels[i, 1]), int(labels[i, 2])) for i in indices
            ))
            coefficients.append(np.stack([rows[i] for i in indices]))
        return cls(
            np.asarray(exported["g_vectors"], dtype=np.int64),
            np.asarray(exported["raw_components"], dtype=np.complex128)[0],
            tuple(radii), tuple(channels), tuple(coefficients), str(exported["angular_basis"]),
        )

    @property
    def spherical(self) -> tuple[FloatArray, ...]:
        """Physical monopoles in the native radial solver's normalization."""
        return tuple(
            _real_potential(values[channels.index(RealHarmonic(0, 0))], f"site {site} monopole")
            / np.sqrt(4.0 * pi)
            for site, (channels, values) in enumerate(
                zip(self.channels, self.mt_coefficients, strict=True)
            )
        )

    def harmonics(self, site: int, directions: FloatArray) -> ComplexArray | FloatArray:
        if self.angular_basis == "complex-condon-shortley":
            return complex_spherical_harmonics(directions, self.channels[site])
        if self.angular_basis == "real-tesseral-condon-shortley":
            return real_spherical_harmonics(directions, self.channels[site])
        raise ValueError(f"unsupported potential angular basis {self.angular_basis!r}")


@dataclass(frozen=True)
class PotentialSamples:
    """Raw full-potential samples on the fixed spatial quadrature of one iteration.

    ``interstitial_points`` lie outside every hard sphere on the
    field-compatible half-shifted uniform grid and share ``volume_weight``.
    Per site, ``full_potential[site]`` has shape ``(n_radial, n_direction)``
    on ``field.radii[site]`` times ``directions``, ``field.spherical[site]`` is its
    monopole part, and ``radial_weights[site]`` are native ``dr`` weights
    times ``r**2``.  Sphere quadrature points are ordered radial-major.
    """

    interstitial_points: FloatArray
    interstitial_values: FloatArray
    volume_weight: float
    directions: FloatArray
    angular_weights: FloatArray
    active_angular: FloatArray
    active_gradients: FloatArray
    site_centers: FloatArray
    field: RegionalPotentialField
    radial_weights: tuple[FloatArray, ...]
    full_potential: tuple[FloatArray, ...]

    def sphere_points(self, site: int) -> FloatArray:
        return (
            self.site_centers[site]
            + self.field.radii[site][:, None, None] * self.directions[None, :, :]
        ).reshape(-1, 3)

    def sphere_weights(self, site: int) -> FloatArray:
        return (self.radial_weights[site][:, None] * self.angular_weights[None, :]).reshape(-1)


def sample_potential_fields(
    direct_lattice: FloatArray,
    site_fractional: FloatArray,
    muffin_tin_radii: FloatArray,
    channels: tuple[RealHarmonic, ...],
    potential_export: Mapping[str, object],
    angular_order: int,
) -> PotentialSamples:
    """Reconstruct the unmasked field outside hard spheres and the MT field inside."""

    field = RegionalPotentialField.from_export(potential_export)
    vectors = field.g_vectors
    counts, fractional = uniform_grid(vectors)
    points = fractional @ direct_lattice
    fourier_grid = np.zeros(tuple(counts), dtype=np.complex128)
    indices = tuple((vectors % counts).T)
    half_grid_phase = np.exp(1j * pi * np.sum(vectors / counts, axis=1))
    fourier_grid[indices] = field.raw_coefficients * half_grid_phase
    full_interstitial = _real_potential(
        (np.fft.ifftn(fourier_grid) * np.prod(counts)).reshape(-1), "interstitial"
    )
    _, sphere_sites = nearest_sites(points, direct_lattice, site_fractional, muffin_tin_radii)
    outside = sphere_sites < 0
    interstitial_points = points[outside]
    volume_weight = abs(np.linalg.det(direct_lattice)) / len(points)
    interstitial_values = full_interstitial[outside]

    mesh_offsets = np.asarray(potential_export["mt_mesh_offsets"], dtype=np.int64)
    mesh_weights = np.asarray(potential_export["mt_mesh_weights"], dtype=np.float64)
    cos_theta, theta_weights = np.polynomial.legendre.leggauss(angular_order)
    phi_count = 2 * angular_order
    phi = 2.0 * pi * np.arange(phi_count) / phi_count
    directions = np.asarray(
        [
            [
                np.sqrt(1.0 - z * z) * np.cos(angle),
                np.sqrt(1.0 - z * z) * np.sin(angle),
                z,
            ]
            for z in cos_theta
            for angle in phi
        ]
    )
    angular_weights = np.repeat(theta_weights, phi_count) * (2.0 * pi / phi_count)
    active_angular, active_gradients = real_spherical_harmonics_with_gradients(
        directions, channels
    )
    site_centers = site_fractional @ direct_lattice
    radial_weights_by_site = []
    full_by_site = []
    for site, radii in enumerate(field.radii):
        weights = mesh_weights[mesh_offsets[site]:mesh_offsets[site + 1]]
        radial_weights_by_site.append(weights * radii**2)
        harmonics = field.harmonics(site, directions)
        full_by_site.append(_real_potential(
            field.mt_coefficients[site].T @ harmonics.T, f"site {site}"
        ))
    return PotentialSamples(
        interstitial_points=interstitial_points,
        interstitial_values=interstitial_values,
        volume_weight=float(volume_weight),
        directions=directions,
        angular_weights=angular_weights,
        active_angular=active_angular,
        active_gradients=active_gradients,
        site_centers=site_centers,
        field=field,
        radial_weights=tuple(radial_weights_by_site),
        full_potential=tuple(full_by_site),
    )


def quadrature_overlap(
    evaluator: PeriodicNmtoBasisEvaluator,
    samples: PotentialSamples,
) -> ComplexArray:
    """Integrate the physical basis overlap on the full-potential quadrature.

    The k-major diagnostic uses the same exterior grid and hard-sphere
    points and bare quadrature weights, with all four KH small components.
    It includes any shell augmentation of the orbitals, but not the separate
    shell integrals for reference-potential subtraction. It does not change
    the kink overlap used by the solver.
    """

    basis_size = len(evaluator.site_fractional) * len(evaluator.channels)
    k_count = len(evaluator.k_cartesian)
    overlap = np.zeros((k_count, basis_size, basis_size), dtype=np.complex128)
    interstitial = (
        samples.interstitial_points,
        np.full(len(samples.interstitial_points), samples.volume_weight),
    )
    spheres = (
        (samples.sphere_points(site), samples.sphere_weights(site))
        for site in range(len(samples.site_centers))
    )
    for points, weights in chain((interstitial,), spheres):
        for start in range(0, len(points), _QUADRATURE_BLOCK_SIZE):
            block = slice(start, start + _QUADRATURE_BLOCK_SIZE)
            for k_index in range(k_count):
                large, small = evaluator.basis_values(points[block], k_index)
                overlap[k_index] += contract(
                    "pa,p,pb->ab", large.conj(), weights[block], large
                ) + contract("pca,p,pcb->ab", small.conj(), weights[block], small)
    return overlap


@dataclass(frozen=True)
class _FullPotentialQuadrature:
    interstitial_points: FloatArray
    interstitial_weights: FloatArray
    volume_weight: float
    directions: FloatArray
    angular_weights: FloatArray
    active_angular: FloatArray
    active_gradients: FloatArray
    site_centers: FloatArray
    radial_offsets: NDArray[np.int64]
    radii: FloatArray
    point_offsets: NDArray[np.int64]
    full_weights: FloatArray
    active_weights: FloatArray
    small_weights: FloatArray


def _real_potential(values: ComplexArray, region: str) -> FloatArray:
    """Require a scalar Hermitian potential before constructing its matrix."""

    real = np.real_if_close(values)
    if np.iscomplexobj(real):
        raise ValueError(
            f"{region} scalar potential has imaginary residual "
            f"{np.max(np.abs(values.imag))}"
        )
    return np.asarray(real, dtype=np.float64)


def _active_sphere_values(
    evaluator: PeriodicNmtoBasisEvaluator,
    site: int,
    radial_indices: NDArray[np.int64],
    angular: FloatArray,
    angular_gradients: FloatArray,
    k_index: int,
) -> tuple[ComplexArray, ComplexArray]:
    """Active radial components on a sphere centered at its original site.

    The quadrature points are ``site_cartesian + r * direction``, including
    points outside the chosen primitive parallelepiped.  Their image relative
    to this site is zero, so their Bloch image phase is exactly one.
    """

    channel_count = len(evaluator.channels)
    basis_size = len(evaluator.site_fractional) * channel_count
    point_count = len(radial_indices)
    large = np.zeros((point_count, basis_size), dtype=np.complex128)
    small = np.zeros((point_count, 4, basis_size), dtype=np.complex128)
    site_rows = slice(site * channel_count, (site + 1) * channel_count)
    for node, lagrange in enumerate(evaluator.results[k_index].lagrange_matrices):
        radial_large = np.empty((point_count, channel_count))
        radial_small = np.empty_like(radial_large)
        radial_tangential = np.empty_like(radial_large)
        for column, channel in enumerate(evaluator.channels):
            radial = evaluator.radial_samples[(site, channel.l)]
            boundary = radial.boundary_values[node]
            radial_large[:, column] = radial.large[node, radial_indices] / boundary
            radial_small[:, column] = radial.small[node, radial_indices] / boundary
            radial_tangential[:, column] = (
                radial.inverse_speed_of_light
                * radial.large[node, radial_indices]
                * radial.inverse_mass[node, radial_indices]
                / radial.mesh_radii[radial_indices]
                / boundary
            )
        coefficients = lagrange[site_rows]
        large += contract("pl,pl,lb->pb", radial_large, angular, coefficients)
        small[:, 0] += contract(
            "pl,pl,lb->pb", radial_small, angular, coefficients
        )
        small[:, 1:] += contract(
            "pl,pcl,lb->pcb", radial_tangential, angular_gradients, coefficients
        )
    return large, small


def _prepare_full_potential_quadrature(
    samples: PotentialSamples, interstitial_zero: float
) -> _FullPotentialQuadrature:
    """Form the fixed potential-weighted quadrature data for one reference constant."""

    interstitial_weights = samples.volume_weight * (
        samples.interstitial_values - interstitial_zero
    )
    radial_offsets = [0]
    point_offsets = [0]
    full_weights_by_site = []
    active_weights_by_site = []
    small_weights_by_site = []
    monopoles = samples.field.spherical
    for site in range(len(samples.site_centers)):
        radii = samples.field.radii[site]
        radial_weights = samples.radial_weights[site]
        angular_weights = samples.angular_weights
        full_potential = samples.full_potential[site]
        spherical = monopoles[site]
        quadrature_weights = (
            radial_weights[:, None] * angular_weights[None, :]
        ).reshape(-1)
        full_weights = quadrature_weights * (
            full_potential - interstitial_zero
        ).reshape(-1)
        active_weights = (
            radial_weights[:, None]
            * angular_weights[None, :]
            * (spherical[:, None] - interstitial_zero)
        ).reshape(-1)
        small_weights = quadrature_weights * (
            full_potential - spherical[:, None]
        ).reshape(-1)
        full_weights_by_site.append(full_weights)
        active_weights_by_site.append(active_weights)
        small_weights_by_site.append(small_weights)
        radial_offsets.append(radial_offsets[-1] + len(radii))
        point_offsets.append(point_offsets[-1] + len(full_weights))

    return _FullPotentialQuadrature(
        interstitial_points=samples.interstitial_points,
        interstitial_weights=interstitial_weights,
        volume_weight=samples.volume_weight,
        directions=samples.directions,
        angular_weights=samples.angular_weights,
        active_angular=samples.active_angular,
        active_gradients=samples.active_gradients,
        site_centers=samples.site_centers,
        radial_offsets=np.asarray(radial_offsets, dtype=np.int64),
        radii=np.concatenate(samples.field.radii),
        point_offsets=np.asarray(point_offsets, dtype=np.int64),
        full_weights=np.concatenate(full_weights_by_site),
        active_weights=np.concatenate(active_weights_by_site),
        small_weights=np.concatenate(small_weights_by_site),
    )


def _shell_quadrature(
    reference: OmtShellReference,
    directions: FloatArray,
    angular_weights: FloatArray,
    *,
    nodes_per_interval: int = 3,
) -> list[tuple[int, FloatArray, FloatArray]]:
    """Return per-site shell quadratures ``(site, points, r^2 v_R weights)``.

    Each potential shell is integrated once over its home image with a
    composite Gauss--Legendre rule on the native radial panels times
    the sphere angular rule.  Bloch periodicity makes every
    periodic image of a shell contribute the same matrix element, and the
    integrand of sphere ``R`` is supported on its own shell only, so
    overlapping shells and penetrated hard spheres need no partition.
    """

    nodes, node_weights = np.polynomial.legendre.leggauss(nodes_per_interval)
    result = []
    for site in range(len(reference.centers)):
        if not reference.has_shell(site):
            continue
        knots = reference.shell_knots[site]
        radii = []
        radial_weights = []
        for lower, upper in zip(knots[:-1], knots[1:], strict=True):
            half = 0.5 * (upper - lower)
            radii.append(0.5 * (upper + lower) + half * nodes)
            radial_weights.append(half * node_weights)
        shell_radii = np.concatenate(radii)
        tail_weights = (
            np.concatenate(radial_weights)
            * shell_radii**2
            * reference.shell_potential(site, shell_radii)
        )
        points = (
            reference.centers[site]
            + shell_radii[:, None, None] * directions[None, :, :]
        ).reshape(-1, 3)
        weights = (tail_weights[:, None] * angular_weights[None, :]).reshape(-1)
        result.append((site, points, weights))
    return result


def raw_full_potential_corrections(
    evaluator: PeriodicNmtoBasisEvaluator,
    samples: PotentialSamples | None,
    interstitial_zero: float,
    *,
    parallel: NmtoParallel | None = None,
    reference: OmtShellReference | None = None,
) -> ComplexArray:
    """Return the k-major nonorthogonal ``Delta H`` before Hermitian projection.

    Interstitial integration uses the same field-compatible half-shifted
    uniform grid as regional density synthesis, excluding all MT spheres.
    Sphere integration uses native ``dr`` weights multiplied by ``r**2`` and
    a rule with ``angular_order`` Gauss--Legendre nodes and twice as many
    azimuthal nodes.  Angular convergence is caller-controlled.  The
    exported radial weights cover the sampled
    interval, without an extrapolated contribution below the first radius.

    Inside each sphere the correction is
    ``(V-V0) large*large - (Vsph-V0) active*active
    + (V-Vsph) small*small``.  The last product sums the four-component KH
    metric.  No sampled-overlap adjustment or change of kinetic operator is
    made, and all band/occupation updates belong to the caller.

    With an overlapping-muffin-tin ``reference`` whose potential spheres
    extend beyond the hard spheres, every orbital piece is corrected by the
    difference between the full potential and that piece's own reference:
    ``V-V0`` for envelopes and free continuations, ``V-V0-v_R`` for the
    radial solutions of well ``R`` wherever they live, including shell tails
    penetrating other hard spheres.  The ``-v_R`` terms are integrated on a
    dedicated shell quadrature per site (composite Gauss--Legendre between
    the tail knots times the sphere angular rule) rather than on the coarse
    interstitial grid. The bra is the complete orbital. The caller supplies
    the sampled field on rank zero and projects the result before use.
    """

    basis_size = len(evaluator.site_fractional) * len(evaluator.channels)
    prepared = None
    preparation_stage = nullcontext() if parallel is None else parallel.local_stage()
    with preparation_stage:
        if parallel is None or parallel.rank == 0:
            prepared = _prepare_full_potential_quadrature(samples, interstitial_zero)
    if parallel is not None:
        arrays = {
            name: parallel.broadcast_array(
                None if prepared is None else getattr(prepared, name)
            )
            for name in (
                "interstitial_points",
                "interstitial_weights",
                "directions",
                "angular_weights",
                "active_angular",
                "active_gradients",
                "site_centers",
                "radial_offsets",
                "radii",
                "point_offsets",
                "full_weights",
                "active_weights",
                "small_weights",
            )
        }
        volume_weight = parallel.broadcast_array(
            None if prepared is None else np.asarray([prepared.volume_weight])
        )
        prepared = _FullPotentialQuadrature(volume_weight=float(volume_weight[0]), **arrays)

    shells = reference is not None and reference.has_any_shell
    block_size = min(_QUADRATURE_BLOCK_SIZE, evaluator.reference_block_size)
    tasks = [
        ("interstitial", -1, start, min(start + block_size, len(prepared.interstitial_points)))
        for start in range(0, len(prepared.interstitial_points), block_size)
    ]
    for site in range(len(prepared.site_centers)):
        point_count = int(prepared.point_offsets[site + 1] - prepared.point_offsets[site])
        tasks.extend(
            ("sphere", site, start, min(start + block_size, point_count))
            for start in range(0, point_count, block_size)
        )
    shell_quadratures = (
        _shell_quadrature(reference, prepared.directions, prepared.angular_weights)
        if shells
        else []
    )
    for shell_index, (_, points, _) in enumerate(shell_quadratures):
        tasks.extend(
            ("shell", shell_index, start, min(start + block_size, len(points)))
            for start in range(0, len(points), block_size)
        )

    k_cartesian = evaluator.k_cartesian
    geometry = evaluator.periodic_samples[0][0].geometry
    shape = (len(k_cartesian), basis_size, basis_size)
    if parallel is None:
        target = np.zeros(shape, dtype=np.complex128)
        task_indices = range(len(tasks))
    else:
        partials = parallel.shared_array((parallel.size, *shape), np.complex128)
        target = partials[parallel.rank]
        task_indices = parallel.indices(len(tasks))

    stage = nullcontext() if parallel is None else parallel.local_stage()
    with stage:
        if parallel is not None:
            target.fill(0.0)
        for task_index in task_indices:
            kind, site, start, stop = tasks[task_index]
            if kind == "shell":
                shell_site, shell_points, shell_weights = shell_quadratures[site]
                block = slice(start, stop)
                points = shell_points[block]
                layers = geometry.reference_values(points, k_cartesian=k_cartesian)
                for k_index in range(len(k_cartesian)):
                    large, small, pieces = evaluator.basis_values_and_shell_pieces(
                        points, k_index, reference_values=layers[k_index]
                    )
                    for piece_site, indices, _, piece_large, piece_small in pieces:
                        if piece_site != shell_site:
                            continue
                        weights = shell_weights[block][indices]
                        target[k_index] -= contract(
                            "pa,p,pb->ab", large[indices].conj(), weights, piece_large
                        ) + contract(
                            "pca,p,pcb->ab", small[indices].conj(), weights, piece_small
                        )
                continue
            if kind == "interstitial":
                block = slice(start, stop)
                points = prepared.interstitial_points[block]
                weights = prepared.interstitial_weights[block]
                layers = geometry.reference_values(points, k_cartesian=k_cartesian)
                for k_index in range(len(k_cartesian)):
                    if not shells:
                        large, _ = evaluator.basis_values(
                            points, k_index, reference_values=layers[k_index]
                        )
                        target[k_index] += contract(
                            "pa,p,pb->ab", large.conj(), weights, large
                        )
                        continue
                    large, small = evaluator.basis_values(
                        points, k_index, reference_values=layers[k_index]
                    )
                    target[k_index] += contract(
                        "pa,p,pb->ab", large.conj(), weights, large
                    ) + contract("pca,p,pcb->ab", small.conj(), weights, small)
                continue

            radial_start = int(prepared.radial_offsets[site])
            radial_stop = int(prepared.radial_offsets[site + 1])
            radii = prepared.radii[radial_start:radial_stop]
            point_start = int(prepared.point_offsets[site])
            point_stop = int(prepared.point_offsets[site + 1])
            full_weights = prepared.full_weights[point_start:point_stop]
            active_weights = prepared.active_weights[point_start:point_stop]
            small_weights = prepared.small_weights[point_start:point_stop]
            indices = np.arange(start, stop)
            radial_indices = indices // len(prepared.directions)
            angular_indices = indices % len(prepared.directions)
            sphere_points = (
                prepared.site_centers[site]
                + radii[radial_indices, None] * prepared.directions[angular_indices]
            )
            layers = geometry.reference_values(sphere_points, k_cartesian=k_cartesian)
            for k_index in range(len(k_cartesian)):
                active, own_small = _active_sphere_values(
                    evaluator,
                    site,
                    radial_indices,
                    prepared.active_angular[angular_indices],
                    prepared.active_gradients[angular_indices],
                    k_index,
                )
                if not shells:
                    large, _ = evaluator.basis_values(
                        sphere_points, k_index, reference_values=layers[k_index]
                    )
                    target[k_index] += (
                        contract(
                            "pa,p,pb->ab", large.conj(), full_weights[start:stop], large
                        )
                        - contract(
                            "pa,p,pb->ab",
                            active.conj(),
                            active_weights[start:stop],
                            active,
                        )
                        + contract(
                            "pca,p,pcb->ab",
                            own_small.conj(),
                            small_weights[start:stop],
                            own_small,
                        )
                    )
                    continue
                large, small = evaluator.basis_values(
                    sphere_points, k_index, reference_values=layers[k_index]
                )
                target[k_index] += (
                    contract("pa,p,pb->ab", large.conj(), full_weights[start:stop], large)
                    + contract("pca,p,pcb->ab", small.conj(), full_weights[start:stop], small)
                    - contract("pa,p,pb->ab", large.conj(), active_weights[start:stop], active)
                    - contract(
                        "pca,p,pcb->ab", small.conj(), active_weights[start:stop], own_small
                    )
                )

    if parallel is None:
        return target

    # The leading axis has one slot per global rank, which also sets the sum order.
    parallel.publish(partials)
    source = None
    with parallel.local_stage():
        if parallel.rank == 0:
            source = np.zeros(shape, dtype=np.complex128)
            for partial in partials:
                source += partial
    return parallel.broadcast_array(source)
