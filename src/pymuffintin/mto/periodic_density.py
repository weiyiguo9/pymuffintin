"""Bloch-periodic augmented NMTO orbitals and their scalar density.

The periodic free envelope is retained inside every sphere.  Only its active
regular partial waves are replaced by current-potential radial solutions;
inactive angular components are not discarded.  Koelling--Harmon orbitals
carry both radial and tangential small-component contributions.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Mapping

import numpy as np
from numpy.typing import NDArray

from ..symmetry import SymmetryDataset
from ..tensor import contract
from .density import ScalarRadialSamples
from .electrons import NmtoBands, NmtoOccupations, interpolate_nmto_basis, nmto_density_matrices
from .nmto import NmtoResult
from .periodic import PeriodicUswSample
from .shell import sphere_images
from .usw import RealHarmonic, free_radial_ratio, real_spherical_harmonics_with_gradients


FloatArray = NDArray[np.float64]
ComplexArray = NDArray[np.complex128]


def nearest_sites(
    points: FloatArray,
    direct_lattice: FloatArray,
    site_fractional: FloatArray,
    radii: FloatArray,
    *,
    nearest_center: bool = False,
) -> tuple[FloatArray, NDArray[np.int64]]:
    """Locate the unique containing hard sphere of each point, or ``-1``.

    Hard spheres must not overlap; the closest sphere whose radius contains
    the point wins. With ``nearest_center``, the regional sampler instead
    radius-tests only the closest center from the 27 adjacent images.
    Displacements are Cartesian ``r - R - T``.
    """

    inverse_lattice = np.linalg.inv(direct_lattice)
    fractional = np.mod(points @ inverse_lattice, 1.0)
    if nearest_center:
        bounds = (1, 1, 1)
        positions = site_fractional
    else:
        bounds = np.ceil(np.max(radii) * np.linalg.norm(inverse_lattice, axis=0)).astype(int)
        positions = np.mod(site_fractional, 1.0)
    translations = np.asarray(
        tuple(product(*(range(-bound, bound + 1) for bound in bounds))), dtype=float
    )
    best_distance = np.full(len(points), np.inf)
    best_displacement = np.zeros_like(points)
    best_site = np.full(len(points), -1, dtype=np.int64)
    rows = np.arange(len(points))
    for site, position in enumerate(positions):
        candidates = (
            fractional[:, None, :] - position[None, None, :]
            - translations[None, :, :]
        ) @ direct_lattice
        distances = np.linalg.norm(candidates, axis=2)
        images = np.argmin(distances, axis=1)
        site_distances = distances[rows, images]
        replace = site_distances < best_distance
        if not nearest_center:
            replace &= site_distances <= radii[site]
        best_distance[replace] = site_distances[replace]
        best_displacement[replace] = candidates[rows[replace], images[replace]]
        best_site[replace] = site
    if nearest_center:
        best_site[best_distance > radii[best_site]] = -1
    return best_displacement, best_site


@dataclass(frozen=True)
class PeriodicNmtoBasisEvaluator:
    """One common periodic orbital representation for bands and density.

    ``periodic_samples`` is k-major, then energy-major.  The small-component
    representation has four components: its scalar radial amplitude and
    three Cartesian tangential-gradient amplitudes.  Their squared norm is
    the spin-averaged Koelling--Harmon metric, including cross-channel terms.
    """

    direct_lattice: FloatArray
    site_fractional: FloatArray
    muffin_tin_radii: FloatArray
    channels: tuple[RealHarmonic, ...]
    energies: FloatArray
    interstitial_energies: FloatArray
    k_cartesian: FloatArray
    k_weights: FloatArray
    results: tuple[NmtoResult, ...]
    bands: NmtoBands
    occupations: NmtoOccupations
    periodic_samples: tuple[tuple[PeriodicUswSample, ...], ...]
    radial_samples: Mapping[tuple[int, int], ScalarRadialSamples]
    symmetry: SymmetryDataset | None
    symmetry_operation_indices: NDArray[np.int64] | None = None
    potential_sphere_radii: FloatArray | None = None

    def density(self, points: FloatArray) -> FloatArray:
        """Evaluate the symmetry-projected scalar valence density."""

        sample_points = np.asarray(points, dtype=np.float64)
        if self.symmetry is None:
            return self._raw_density(sample_points)
        fractional = np.mod(sample_points @ np.linalg.inv(self.direct_lattice), 1.0)
        result = np.zeros(len(sample_points), dtype=np.float64)
        operations = self._symmetry_operations()
        for operation in operations:
            rotation = self.symmetry.rotations[operation]
            translation = self.symmetry.translations[operation]
            transformed = (
                np.mod((fractional - translation) @ np.linalg.inv(rotation).T, 1.0)
                @ self.direct_lattice
            )
            result += self._raw_density(transformed)
        return result / len(operations)

    def _symmetry_operations(self) -> NDArray[np.int64]:
        if self.symmetry is None:
            return np.empty(0, dtype=np.int64)
        if self.symmetry_operation_indices is None:
            return np.arange(len(self.symmetry.rotations), dtype=np.int64)
        return np.unique(self.symmetry_operation_indices)

    def _raw_density(self, points: FloatArray) -> FloatArray:
        density_matrices = nmto_density_matrices(self.bands, self.occupations)
        density = np.zeros(len(points), dtype=np.float64)
        for k_index, weight in enumerate(self.k_weights):
            large, small = self._basis_values(points, k_index)
            values = contract(
                "pa,ab,pb->p", large, density_matrices[k_index], large.conj()
            ) + contract(
                "pca,ab,pcb->p", small, density_matrices[k_index], small.conj()
            )
            density += weight * values.real
        return density

    def _basis_values(self, points: FloatArray, k_index: int) -> tuple[ComplexArray, ComplexArray]:
        """Evaluate augmented energy-node orbitals before NMTO interpolation."""

        large, small, _ = self._basis_values_and_shell_pieces(points, k_index)
        return large, small

    def _basis_values_and_shell_pieces(
        self, points: FloatArray, k_index: int
    ) -> tuple[
        ComplexArray,
        ComplexArray,
        tuple[tuple[int, NDArray[np.int64], FloatArray, ComplexArray, ComplexArray], ...],
    ]:
        """Evaluate augmented orbitals and the shell well pieces they contain.

        Inside its hard sphere every orbital's own active partial wave
        replaces the regular free continuation of the envelope.  When
        potential spheres extend beyond the hard spheres, each shell image
        containing a point adds ``(u - u0)/u0(a)`` of that site's radial
        solutions; shells of different sites add independently and may
        penetrate other hard spheres.  The third result lists
        ``(site, indices, distances, piece_large, piece_small)`` per shell
        image: the interpolated ``u/u0(a)`` part of the orbitals there,
        whose reference potential is that site's spherical well.
        """

        sample_points = np.asarray(points, dtype=np.float64)
        samples = self.periodic_samples[k_index]
        reference_values = samples[0].geometry.reference_values(sample_points)
        large_nodes = np.stack(
            tuple(sample.evaluate(sample_points, reference_values=reference_values) for sample in samples)
        )
        small_nodes = np.zeros(
            (len(samples), len(sample_points), 4, large_nodes.shape[-1]),
            dtype=np.complex128,
        )
        displacements, sphere_sites = nearest_sites(
            sample_points, self.direct_lattice, self.site_fractional, self.muffin_tin_radii
        )
        site_cartesian = self.site_fractional @ self.direct_lattice
        for site in range(len(self.site_fractional)):
            selected = sphere_sites == site
            if not np.any(selected):
                continue
            local_displacements = displacements[selected]
            radii = np.linalg.norm(local_displacements, axis=1)
            angular, angular_gradients = real_spherical_harmonics_with_gradients(
                local_displacements, self.channels
            )
            image_translations = sample_points[selected] - local_displacements - site_cartesian[site]
            phase = np.exp(1j * (image_translations @ self.k_cartesian[k_index]))
            for local, channel in enumerate(self.channels):
                radial = self.radial_samples[(site, channel.l)]
                column = site * len(self.channels) + local
                interpolation_radii = np.clip(radii, radial.mesh_radii[0], radial.mesh_radii[-1])
                atomic_large_rows = radial.large_interpolant(interpolation_radii)
                atomic_small_rows = radial.small_interpolant(interpolation_radii)
                tangential_rows = radial.tangential_interpolant(interpolation_radii)
                for node, energy in enumerate(self.interstitial_energies):
                    boundary = radial.boundary_values[node]
                    atomic_large = atomic_large_rows[node] / boundary
                    atomic_small = atomic_small_rows[node] / boundary
                    tangential = tangential_rows[node] / boundary
                    if channel.l > 0:
                        atomic_large[radii == 0.0] = 0.0
                    if channel.l != 1:
                        atomic_small[radii == 0.0] = 0.0
                        tangential[radii == 0.0] = 0.0
                    regular = free_radial_ratio(
                        channel.l, float(energy), radii, float(self.muffin_tin_radii[site])
                    )
                    large_nodes[node, selected, column] += phase * angular[:, local] * (atomic_large - regular)
                    small_nodes[node, selected, 0, column] += phase * angular[:, local] * atomic_small
                    small_nodes[node, selected, 1:, column] += (
                        (phase * tangential)[:, None] * angular_gradients[:, :, local]
                    )
        shell_nodes = []
        if self.potential_sphere_radii is not None and np.any(
            np.asarray(self.potential_sphere_radii) > self.muffin_tin_radii
        ):
            for site, indices, shell_displacements in sphere_images(
                sample_points,
                self.direct_lattice,
                site_cartesian,
                self.muffin_tin_radii,
                self.potential_sphere_radii,
            ):
                if not self.radial_samples[(site, self.channels[0].l)].has_shell:
                    continue
                radii = np.linalg.norm(shell_displacements, axis=1)
                angular, angular_gradients = real_spherical_harmonics_with_gradients(
                    shell_displacements, self.channels
                )
                image_translations = (
                    sample_points[indices] - shell_displacements - site_cartesian[site]
                )
                phase = np.exp(1j * (image_translations @ self.k_cartesian[k_index]))
                piece_large = np.zeros(
                    (len(samples), len(indices), large_nodes.shape[-1]), dtype=np.complex128
                )
                piece_small = np.zeros(
                    (len(samples), len(indices), 4, large_nodes.shape[-1]), dtype=np.complex128
                )
                for local, channel in enumerate(self.channels):
                    radial = self.radial_samples[(site, channel.l)]
                    column = site * len(self.channels) + local
                    clipped = np.clip(radii, radial.mesh_radii[0], radial.mesh_radii[-1])
                    difference_rows = radial.shell_interpolant(clipped)
                    large_rows = radial.large_interpolant(clipped)
                    small_rows = radial.small_interpolant(clipped)
                    tangential_rows = radial.tangential_interpolant(clipped)
                    for node in range(len(samples)):
                        boundary = radial.boundary_values[node]
                        angular_phase = phase * angular[:, local]
                        np.add.at(
                            large_nodes,
                            (node, indices, column),
                            angular_phase * difference_rows[node] / boundary,
                        )
                        piece_large[node, :, column] = angular_phase * large_rows[node] / boundary
                        radial_small = angular_phase * small_rows[node] / boundary
                        tangential = (phase * tangential_rows[node] / boundary)[:, None] * (
                            angular_gradients[:, :, local]
                        )
                        np.add.at(small_nodes, (node, indices, 0, column), radial_small)
                        np.add.at(small_nodes, (node, indices, slice(1, None), column), tangential)
                        piece_small[node, :, 0, column] = radial_small
                        piece_small[node, :, 1:, column] = tangential
                shell_nodes.append((site, indices, radii, piece_large, piece_small))
        lagrange = self.results[k_index].lagrange_matrices
        large = interpolate_nmto_basis(large_nodes, lagrange)
        small = contract("epca,eab->pcb", small_nodes, lagrange)
        pieces = tuple(
            (
                site,
                indices,
                radii,
                interpolate_nmto_basis(piece_large, lagrange),
                contract("epca,eab->pcb", piece_small, lagrange),
            )
            for site, indices, radii, piece_large, piece_small in shell_nodes
        )
        return large, small, pieces
