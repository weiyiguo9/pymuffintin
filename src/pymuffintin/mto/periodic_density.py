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
from .electrons import NumericArray, interpolate_nmto_basis
from .nmto import NmtoResult
from .periodic import PeriodicUswSample, evaluate_energy_nodes
from .shell import sphere_images
from .usw import RealHarmonic, free_radial_ratio, real_spherical_harmonics_with_gradients


FloatArray = NDArray[np.float64]
ComplexArray = NDArray[np.complex128]
ShellPiece = tuple[int, NDArray[np.int64], FloatArray, ComplexArray, ComplexArray]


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
    """One occupation-free periodic orbital representation for bands and density.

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
    periodic_samples: tuple[tuple[PeriodicUswSample, ...], ...]
    radial_samples: Mapping[tuple[int, int], ScalarRadialSamples]
    symmetry: SymmetryDataset | None
    symmetry_operation_indices: NDArray[np.int64] | None = None
    potential_sphere_radii: FloatArray | None = None

    @property
    def reference_block_size(self) -> int:
        """Limit each all-k reference-envelope array to about 64 MiB."""

        basis_size = len(self.site_fractional) * len(self.channels)
        layers = 2 if self.periodic_samples[0][0].geometry.moment is not None else 1
        bytes_per_point = np.dtype(np.complex128).itemsize * len(self.k_cartesian) * basis_size * layers
        return max(1, (64 * 1024**2) // bytes_per_point)

    def density(self, points: FloatArray, density_matrices: NumericArray) -> FloatArray:
        """Evaluate the symmetry-projected density for the supplied NMTO matrices."""

        sample_points = np.asarray(points, dtype=np.float64)
        if self.symmetry is None:
            return self.raw_density(sample_points, density_matrices)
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
            result += self.raw_density(transformed, density_matrices)
        return result / len(operations)

    def _symmetry_operations(self) -> NDArray[np.int64]:
        if self.symmetry is None:
            return np.empty(0, dtype=np.int64)
        if self.symmetry_operation_indices is None:
            return np.arange(len(self.symmetry.rotations), dtype=np.int64)
        return np.unique(self.symmetry_operation_indices)

    def raw_density(self, points: FloatArray, density_matrices: NumericArray) -> FloatArray:
        """Evaluate unprojected density with matrices from ``nmto_density_matrices``."""

        sample_points = np.asarray(points, dtype=np.float64)
        density = np.zeros(len(sample_points), dtype=np.float64)
        geometry = self.periodic_samples[0][0].geometry
        block_size = self.reference_block_size
        for start in range(0, len(sample_points), block_size):
            block = slice(start, start + block_size)
            block_points = sample_points[block]
            layers = geometry.reference_values(block_points, k_cartesian=self.k_cartesian)
            for k_index, weight in enumerate(self.k_weights):
                large, small = self.basis_values(
                    block_points, k_index, reference_values=layers[k_index]
                )
                values = contract(
                    "pa,ab,pb->p", large, density_matrices[k_index], large.conj()
                ) + contract(
                    "pca,ab,pcb->p", small, density_matrices[k_index], small.conj()
                )
                density[block] += weight * values.real
        return density

    def basis_values(
        self,
        points: FloatArray,
        k_index: int,
        *,
        reference_values: ComplexArray | None = None,
    ) -> tuple[ComplexArray, ComplexArray]:
        """Return interpolated large ``(point, basis)`` and small ``(point, 4, basis)`` orbitals."""

        large, small, _ = self._evaluate_basis(
            points, k_index, include_shell_pieces=False, reference_values=reference_values
        )
        return large, small

    def basis_values_and_shell_pieces(
        self,
        points: FloatArray,
        k_index: int,
        *,
        reference_values: ComplexArray | None = None,
    ) -> tuple[ComplexArray, ComplexArray, tuple[ShellPiece, ...]]:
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

        return self._evaluate_basis(
            points, k_index, include_shell_pieces=True, reference_values=reference_values
        )

    def _evaluate_basis(
        self,
        points: FloatArray,
        k_index: int,
        *,
        include_shell_pieces: bool,
        reference_values: ComplexArray | None,
    ) -> tuple[ComplexArray, ComplexArray, tuple[ShellPiece, ...]]:
        sample_points = np.asarray(points, dtype=np.float64)
        samples = self.periodic_samples[k_index]
        large_nodes = evaluate_energy_nodes(samples, sample_points, reference_values=reference_values)
        basis_size = large_nodes.shape[-1]
        small_nodes = np.zeros(
            (len(samples), len(sample_points), 4, basis_size),
            dtype=np.complex128,
        )
        displacements, sphere_sites = nearest_sites(
            sample_points, self.direct_lattice, self.site_fractional, self.muffin_tin_radii
        )
        site_cartesian = self.site_fractional @ self.direct_lattice
        channel_groups = samples[0].geometry.channel_groups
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
            phase = np.exp(1j * (image_translations @ self.k_cartesian[k_index]))[None, :]
            origin = radii == 0.0
            hard_radius = float(self.muffin_tin_radii[site])
            for l, local_channels in channel_groups:
                radial = self.radial_samples[(site, l)]
                r0 = radial.mesh_radii[0]
                clipped = np.clip(radii, r0, radial.mesh_radii[-1])
                boundary = radial.boundary_values[:, None]
                atomic_large = radial.large_interpolant(clipped) / boundary
                atomic_small = radial.small_interpolant(clipped) / boundary
                tangential = radial.tangential_interpolant(clipped) / boundary
                if l > 0 and radial.inverse_speed_of_light == 0.0:
                    # Regular Schrödinger waves vanish as r**l below the first knot.
                    inner = radii < r0
                    atomic_large[:, inner] *= (radii[inner] / r0) ** l
                elif l > 0:
                    atomic_large[:, origin] = 0.0
                if l != 1:
                    atomic_small[:, origin] = 0.0
                    tangential[:, origin] = 0.0
                regular = np.stack([
                    free_radial_ratio(l, float(energy), radii, hard_radius)
                    for energy in self.interstitial_energies
                ])
                difference = atomic_large - regular
                tangential_phase = (phase * tangential)[:, :, None]
                for local in local_channels:
                    column = site * len(self.channels) + local
                    angular_phase = phase * angular[:, local]
                    large_nodes[:, selected, column] += angular_phase * difference
                    small_column = small_nodes[..., column]
                    small_column[:, selected, 0] += angular_phase * atomic_small
                    small_column[:, selected, 1:] += (
                        tangential_phase * angular_gradients[:, :, local]
                    )

        lagrange = self.results[k_index].lagrange_matrices
        pieces: list[ShellPiece] = []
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
                phase = np.exp(1j * (image_translations @ self.k_cartesian[k_index]))[None, :]
                if include_shell_pieces:
                    piece_large = np.zeros(
                        (len(samples), len(indices), basis_size), dtype=np.complex128
                    )
                    piece_small = np.zeros(
                        (len(samples), len(indices), 4, basis_size), dtype=np.complex128
                    )
                nodes = np.arange(len(samples))[:, None]
                for l, local_channels in channel_groups:
                    radial = self.radial_samples[(site, l)]
                    clipped = np.clip(radii, radial.mesh_radii[0], radial.mesh_radii[-1])
                    boundary = radial.boundary_values[:, None]
                    large_rows = radial.large_interpolant(clipped)
                    difference_rows = large_rows - radial.continuation.evaluate(clipped)
                    small_rows = radial.small_interpolant(clipped)
                    tangential_phase = (
                        phase * radial.tangential_interpolant(clipped) / boundary
                    )[:, :, None]
                    for local in local_channels:
                        column = site * len(self.channels) + local
                        angular_phase = phase * angular[:, local]
                        np.add.at(
                            large_nodes,
                            (nodes, indices, column),
                            angular_phase * difference_rows / boundary,
                        )
                        radial_small = angular_phase * small_rows / boundary
                        tangential = tangential_phase * angular_gradients[:, :, local]
                        small_column = small_nodes[..., column]
                        np.add.at(small_column, (nodes, indices, 0), radial_small)
                        np.add.at(small_column, (nodes, indices, slice(1, None)), tangential)
                        if include_shell_pieces:
                            piece_large[:, :, column] = angular_phase * large_rows / boundary
                            piece_small[:, :, 0, column] = radial_small
                            piece_small[:, :, 1:, column] = tangential
                if include_shell_pieces:
                    pieces.append((
                        site,
                        indices,
                        radii,
                        interpolate_nmto_basis(piece_large, lagrange),
                        contract("epca,eab->pcb", piece_small, lagrange),
                    ))
        large = interpolate_nmto_basis(large_nodes, lagrange)
        small = contract("epca,eab->pcb", small_nodes, lagrange)
        return large, small, tuple(pieces)
