"""Regional density synthesis from occupied scalar NMTO states."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass, field
from types import ModuleType
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray
from scipy.interpolate import CubicSpline

from ..tensor import contract
from .usw import RealHarmonic, complex_spherical_harmonics

if TYPE_CHECKING:
    from ..symmetry import SymmetryDataset
    from .electrons import NumericArray
    from .parallel import NmtoParallel
    from .periodic_density import PeriodicNmtoBasisEvaluator


FloatArray = NDArray[np.float64]
ComplexArray = NDArray[np.complex128]
IntArray = NDArray[np.int64]


@dataclass(frozen=True)
class ScalarRadialSamples:
    """Energy-major large and small physical radial functions for one site/l.

    ``boundary_values`` is the normalization applied to every sampled
    function: natively ``u(a)`` at the hard-sphere radius.  When the mesh
    extends into an overlapping potential shell, ``mesh_radii`` runs to the
    potential radius, ``shell_start`` indexes the hard radius, and
    ``shell_free_large`` holds the free continuation ``u0`` on
    ``mesh_radii[shell_start:]``; the normalization is then ``u0(a)`` and
    ``shell_interpolant`` interpolates ``u - u0`` on the shell.
    """

    mesh_radii: FloatArray
    large: FloatArray
    small: FloatArray
    boundary_values: FloatArray
    inverse_mass: FloatArray
    inverse_speed_of_light: float
    hard_radius: float | None = None
    shell_start: int | None = None
    shell_free_large: FloatArray | None = None
    large_interpolant: CubicSpline = field(init=False, repr=False, compare=False)
    small_interpolant: CubicSpline = field(init=False, repr=False, compare=False)
    tangential_interpolant: CubicSpline = field(init=False, repr=False, compare=False)
    shell_interpolant: CubicSpline | None = field(
        init=False, repr=False, compare=False, default=None
    )

    def __post_init__(self) -> None:
        for name, samples in (
            ("large_interpolant", self.large),
            ("small_interpolant", self.small),
            (
                "tangential_interpolant",
                self.inverse_speed_of_light * self.large * self.inverse_mass / self.mesh_radii,
            ),
        ):
            object.__setattr__(self, name, CubicSpline(self.mesh_radii, samples, axis=1))
        if self.shell_free_large is None or self.shell_start is None:
            return
        shell_radii = self.mesh_radii[self.shell_start :]
        free = np.asarray(self.shell_free_large, dtype=np.float64)
        if free.shape != (self.large.shape[0], len(shell_radii)):
            raise ValueError("shell_free_large must have shape (n_energy, n_shell)")
        if len(shell_radii) < 2:
            return
        object.__setattr__(
            self,
            "shell_interpolant",
            CubicSpline(shell_radii, self.large[:, self.shell_start :] - free, axis=1),
        )

    @property
    def has_shell(self) -> bool:
        return self.shell_interpolant is not None

    @property
    def regional_radii(self) -> FloatArray:
        """Return the native mesh radii up to the hard sphere, excluding any shell."""

        if self.shell_start is None:
            return self.mesh_radii
        return self.mesh_radii[: self.shell_start + 1]


@dataclass(frozen=True)
class DensitySymmetryTables:
    """Fixed Fourier and angular projection data for one SCF run.

    Each operation stores target-to-source indices, paired with either the
    Fourier phases or the spherical harmonics of the rotated directions.
    """

    g_vectors: IntArray
    opposite_indices: IntArray
    zero_index: int
    fourier_operations: tuple[tuple[IntArray, ComplexArray], ...]
    site_cartesian: FloatArray
    channels: tuple[RealHarmonic, ...]
    directions: FloatArray
    weights: FloatArray
    conjugate_harmonics: ComplexArray
    muffin_tin_operations: tuple[tuple[IntArray, ComplexArray], ...]


def build_density_symmetry_tables(
    g_vectors: IntArray,
    density_l_max: int,
    site_fractional: FloatArray,
    direct_lattice: FloatArray,
    symmetry: SymmetryDataset | None,
    symmetry_operation_indices: IntArray | None,
) -> DensitySymmetryTables:
    """Build the density projection tables for the active symmetry operations."""

    vectors = np.asarray(g_vectors, dtype=np.int64)
    by_vector = {tuple(vector): index for index, vector in enumerate(vectors)}
    channels = tuple(
        RealHarmonic(l, m)
        for l in range(density_l_max + 1)
        for m in range(-l, l + 1)
    )
    theta_nodes, theta_weights = np.polynomial.legendre.leggauss(density_l_max + 2)
    phi_count = 2 * density_l_max + 3
    phi = 2.0 * np.pi * np.arange(phi_count) / phi_count
    directions = np.asarray(
        [
            [np.sqrt(1.0 - z * z) * np.cos(angle), np.sqrt(1.0 - z * z) * np.sin(angle), z]
            for z in theta_nodes
            for angle in phi
        ]
    )
    weights = np.repeat(theta_weights, phi_count) * (2.0 * np.pi / phi_count)

    fourier_operations = []
    muffin_tin_operations = []
    if symmetry is not None:
        operations = (
            np.arange(len(symmetry.rotations), dtype=np.int64)
            if symmetry_operation_indices is None
            else np.unique(symmetry_operation_indices)
        )
        inverse_direct = np.linalg.inv(direct_lattice)
        for operation in operations:
            rotation = symmetry.rotations[operation]
            translation = symmetry.translations[operation]
            source_indices = np.asarray(
                [by_vector[tuple(rotation.T @ vector)] for vector in vectors], dtype=np.int64
            )
            phases = np.asarray(
                [np.exp(-2j * np.pi * (vector @ translation)) for vector in vectors]
            )
            fourier_operations.append((source_indices, phases))

            images = np.mod(site_fractional @ rotation.T + translation, 1.0)
            mapping = []
            for image in images:
                delta = site_fractional - image
                delta -= np.rint(delta)
                mapping.append(np.argmin(np.linalg.norm(delta @ direct_lattice, axis=1)))
            target_indices = np.asarray(mapping, dtype=np.int64)
            source_sites = np.asarray(
                [np.flatnonzero(target_indices == target)[0] for target in range(len(images))],
                dtype=np.int64,
            )
            cartesian_rotation = inverse_direct @ rotation.T @ direct_lattice
            source_directions = directions @ np.linalg.inv(cartesian_rotation)
            source_harmonics = complex_spherical_harmonics(source_directions, channels)
            muffin_tin_operations.append((source_sites, source_harmonics.T))

    return DensitySymmetryTables(
        g_vectors=vectors,
        opposite_indices=np.asarray(
            [by_vector[tuple(-vector)] for vector in vectors], dtype=np.int64
        ),
        zero_index=by_vector[(0, 0, 0)],
        fourier_operations=tuple(fourier_operations),
        site_cartesian=site_fractional @ direct_lattice,
        channels=channels,
        directions=directions,
        weights=weights,
        conjugate_harmonics=complex_spherical_harmonics(directions, channels).conj(),
        muffin_tin_operations=tuple(muffin_tin_operations),
    )


def uniform_grid(g_vectors: IntArray) -> tuple[IntArray, FloatArray]:
    """Return the half-shifted uniform grid for the given Fourier vectors."""

    counts = 2 * np.max(np.abs(g_vectors), axis=0) + 3
    axes = [(np.arange(count) + 0.5) / count for count in counts]
    fractional = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape((-1, 3))
    return counts, fractional


def assemble_nmto_regional_density(
    native: ModuleType,
    structure: object,
    field_layout: object,
    evaluator: PeriodicNmtoBasisEvaluator,
    density_matrices: NumericArray,
    parallel: NmtoParallel | None = None,
    *,
    symmetry_tables: DensitySymmetryTables,
) -> object:
    """Project occupied NMTO states into the native regional density layout."""

    interstitial = _fit_periodic_density(
        evaluator, density_matrices, symmetry_tables, parallel
    )
    labels, offsets, muffin_tins = _project_muffin_tin_density(
        evaluator, density_matrices, symmetry_tables, parallel
    )
    interstitial_components = np.zeros((4, len(interstitial)), dtype=np.complex128)
    interstitial_components[0] = interstitial
    mt_components = np.zeros((4, len(muffin_tins)), dtype=np.complex128)
    mt_components[0] = muffin_tins
    stage = nullcontext() if parallel is None else parallel.local_stage()
    with stage:
        density = native.RegionalDensity(
            structure,
            field_layout,
            "complex-condon-shortley",
            interstitial_components,
            labels,
            offsets,
            mt_components,
        )
    return density


def _fit_periodic_density(
    evaluator: PeriodicNmtoBasisEvaluator,
    density_matrices: NumericArray,
    tables: DensitySymmetryTables,
    parallel: NmtoParallel | None,
) -> ComplexArray:
    """Fit the smooth periodic extension used by native interstitial sampling."""

    vectors = tables.g_vectors
    counts, fractional = uniform_grid(vectors)
    points = fractional @ evaluator.direct_lattice
    density = _evaluate_density_samples(points, evaluator, density_matrices, parallel)

    def fit() -> ComplexArray:
        spectrum = np.fft.fftn(density.reshape(tuple(counts))) / len(density)
        coefficients = spectrum[tuple((vectors % counts).T)] * np.exp(
            -1j * np.pi * np.sum(vectors / counts, axis=1)
        )
        coefficients = _hermitian_fourier(coefficients, tables)
        if not tables.fourier_operations:
            return coefficients
        result = np.zeros_like(coefficients)
        for source, phases in tables.fourier_operations:
            result += phases * coefficients[source]
        result /= len(tables.fourier_operations)
        return _hermitian_fourier(result, tables)

    if parallel is None:
        return fit()
    coefficients = None
    with parallel.local_stage():
        if parallel.rank == 0:
            coefficients = fit()
    return parallel.comm.bcast(coefficients, root=0)


def _project_muffin_tin_density(
    evaluator: PeriodicNmtoBasisEvaluator,
    density_matrices: NumericArray,
    tables: DensitySymmetryTables,
    parallel: NmtoParallel | None,
) -> tuple[IntArray, IntArray, ComplexArray]:
    directions = tables.directions
    meshes = tuple(
        evaluator.radial_samples[(site, 0)].regional_radii
        for site in range(len(tables.site_cartesian))
    )
    site_points = []
    for mesh, center in zip(meshes, tables.site_cartesian, strict=True):
        points = (
            center[None, None, :] + mesh[:, None, None] * directions[None, :, :]
        ).reshape((-1, 3))
        site_points.append(points)
    all_points = np.concatenate(site_points)
    all_density = _evaluate_density_samples(
        all_points, evaluator, density_matrices, parallel
    )
    site_samples = []
    start = 0
    for mesh in meshes:
        stop = start + len(mesh) * len(directions)
        density = all_density[start:stop].reshape((len(mesh), len(directions)))
        coefficients = contract(
            "ra,a,aL->rL", density, tables.weights, tables.conjugate_harmonics
        )
        site_samples.append(coefficients)
        start = stop
    if tables.muffin_tin_operations:
        site_samples = _symmetrize_muffin_tins(site_samples, meshes, tables)
    labels = []
    offsets = [0]
    samples = []
    for site, coefficients in enumerate(site_samples):
        for channel, values in zip(tables.channels, coefficients.T, strict=True):
            labels.append((site, channel.l, channel.m))
            samples.extend(values)
            offsets.append(len(samples))
    return (
        np.asarray(labels, dtype=np.int64),
        np.asarray(offsets, dtype=np.int64),
        np.asarray(samples, dtype=np.complex128),
    )


def _evaluate_density_samples(
    points: FloatArray,
    evaluator: PeriodicNmtoBasisEvaluator,
    density_matrices: NumericArray,
    parallel: NmtoParallel | None,
) -> FloatArray:
    if parallel is None:
        return evaluator.raw_density(points, density_matrices)
    density = parallel.shared_array((len(points),), np.float64)
    owned = parallel.point_slice(len(points))
    with parallel.local_stage():
        if owned.start < owned.stop:
            density[owned] = evaluator.raw_density(points[owned], density_matrices)
    parallel.publish_rows(density)
    return density


def _hermitian_fourier(
    coefficients: ComplexArray,
    tables: DensitySymmetryTables,
) -> ComplexArray:
    result = 0.5 * (coefficients + coefficients[tables.opposite_indices].conj())
    result[tables.zero_index] = result[tables.zero_index].real
    return result


def _symmetrize_muffin_tins(
    coefficients: list[ComplexArray],
    meshes: tuple[FloatArray, ...],
    tables: DensitySymmetryTables,
) -> list[ComplexArray]:
    result = []
    for target, target_mesh in enumerate(meshes):
        averaged = np.zeros((len(target_mesh), len(tables.directions)), dtype=np.complex128)
        for source_sites, source_harmonics_t in tables.muffin_tin_operations:
            source = source_sites[target]
            source_mesh = meshes[source]
            source_coefficients = coefficients[source]
            if not np.array_equal(source_mesh, target_mesh):
                source_coefficients = np.stack(
                    tuple(
                        np.interp(target_mesh, source_mesh, values.real)
                        + 1j * np.interp(target_mesh, source_mesh, values.imag)
                        for values in source_coefficients.T
                    ),
                    axis=1,
                )
            averaged += source_coefficients @ source_harmonics_t
        averaged /= len(tables.muffin_tin_operations)
        result.append(
            contract(
                "ra,a,aL->rL", averaged, tables.weights, tables.conjugate_harmonics
            )
        )
    return result
