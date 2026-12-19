"""Unitary spherical waves (USWs) and their screened slope matrix.

This module follows Nohara--Andersen, Phys. Rev. B 94, 085148 (2016),
Secs. II B and IV A.  The wave equation is ``(-nabla^2 / 2 - energy) psi=0``
outside non-overlapping hard spheres.  For ``epsilon <= 0`` the bare
spherical waves are screened by real-space cluster inversion, and the
dimensionless slope matrix is formed from Eq. (31) of that paper.
Lengths are in Bohr and ``energy`` is in Hartree throughout, following
libmuffintin.  Hence the evanescent wave number is ``sqrt(-2 * energy)``.

The angular basis is the orthonormal real tesseral ("cubic harmonic") basis
obtained from Condon--Shortley complex spherical harmonics as

``m > 0: sqrt(2) (-1)^m Re Y_l^m`` and
``m < 0: -sqrt(2) Im Y_l^|m|``.

This is the same real-harmonic normalization used by the SPEX-facing
libmuffintin convention; the only ordering chosen here is explicit ``(l,m)``
rather than a packed ``L`` index.  Sites are the slow index and harmonics the
fast index in all matrices.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from functools import lru_cache
from itertools import product
from math import factorial, pi, sqrt
from typing import cast

import numpy as np
from numpy.typing import NDArray
from scipy.special import spherical_in, spherical_jn

from ..tensor import contract, solve


FloatArray = NDArray[np.float64]
ComplexArray = NDArray[np.complex128]


@dataclass(frozen=True, order=True)
class RealHarmonic:
    """A real tesseral harmonic identified by ``l`` and ``-l <= m <= l``."""

    l: int
    m: int


IDENTITY_HARMONICS_L4 = (
    RealHarmonic(0, 0),
    RealHarmonic(2, 0),
    RealHarmonic(3, -2),
    RealHarmonic(4, 0),
    RealHarmonic(4, 4),
)
"""Five symmetry-adapted density channels listed in Eq. (82) of the paper.

Using this reduction in a screening inversion additionally requires the
site-local symmetry projectors.  The unsymmetrized Table I finite-cluster
inversion therefore uses :data:`HARMONICS_L4` rather than treating this tuple
as an index subset.
"""

HARMONICS_L4 = tuple(
    RealHarmonic(l, m) for l in range(5) for m in range(-l, l + 1)
)
"""All 25 real harmonics through ``l_max=4`` in SPEX packed-L order."""


def _double_factorial(n: int) -> int:
    value = 1
    for factor in range(n, 0, -2):
        value *= factor
    return value


def _unit_directions(displacements: FloatArray) -> FloatArray:
    """Use +z for the regular radial limit at a sphere center."""
    radii = np.linalg.norm(displacements, axis=1, keepdims=True)
    unit = np.zeros_like(displacements, dtype=float)
    unit[:, 2] = 1.0
    return np.divide(displacements, radii, out=unit, where=radii != 0.0)


def _harmonic_components(
    unit: FloatArray,
    channels: Sequence[RealHarmonic],
    *,
    with_gradients: bool = False,
) -> Iterator[tuple[int, ComplexArray, ComplexArray | None]]:
    """Yield the normalized complex harmonic for each channel's absolute order.

    Evaluate regular solid harmonics on the unit sphere. Project their
    Cartesian gradients onto the tangent plane.
    """

    x_plus_iy = unit[:, 0] + 1j * unit[:, 1]
    z = unit[:, 2]
    z_gradient = np.array([0.0, 0.0, 1.0])
    xy_gradient = np.array([1.0, 1j, 0.0])
    columns: dict[int, dict[int, list[int]]] = {}
    for column, channel in enumerate(channels):
        if abs(channel.m) > channel.l:
            raise ValueError(f"invalid spherical harmonic {channel}")
        columns.setdefault(abs(channel.m), {}).setdefault(channel.l, []).append(column)

    diagonal = np.ones(len(unit), dtype=np.complex128)
    diagonal_gradient = np.zeros((len(unit), 3), dtype=np.complex128) if with_gradients else None
    for m in range(max(columns, default=-1) + 1):
        if m > 0:
            factor = -(2 * m - 1)
            if diagonal_gradient is not None:
                diagonal_gradient = factor * (
                    x_plus_iy[:, None] * diagonal_gradient + diagonal[:, None] * xy_gradient
                )
            diagonal = factor * x_plus_iy * diagonal
        if m not in columns:
            continue
        solid = diagonal
        solid_gradient = diagonal_gradient
        earlier = diagonal
        earlier_gradient = diagonal_gradient
        for l in range(m, max(columns[m]) + 1):
            if l > m:
                value = (2 * l - 1) * z * solid
                gradient = None
                if solid_gradient is not None:
                    gradient = (2 * l - 1) * (
                        z[:, None] * solid_gradient + solid[:, None] * z_gradient
                    )
                if l > m + 1:
                    value -= (l + m - 1) * earlier
                    if gradient is not None:
                        gradient -= (l + m - 1) * (
                            cast(ComplexArray, earlier_gradient) + 2.0 * unit * earlier[:, None]
                        )
                earlier, solid = solid, value / (l - m)
                earlier_gradient, solid_gradient = solid_gradient, (
                    gradient / (l - m) if gradient is not None else None
                )
            if l in columns[m]:
                norm = sqrt((2 * l + 1) * factorial(l - m) / (4.0 * pi * factorial(l + m)))
                angular = norm * solid
                tangential = (
                    norm * (solid_gradient - l * unit * solid[:, None])
                    if solid_gradient is not None else None
                )
                for column in columns[m][l]:
                    yield column, angular, tangential


def _real_harmonic_component(values: ComplexArray, m: int) -> FloatArray:
    if m > 0:
        return sqrt(2.0) * (-1) ** m * values.real
    if m < 0:
        return -sqrt(2.0) * values.imag
    return values.real


def real_spherical_harmonics(
    directions: FloatArray, channels: Sequence[RealHarmonic]
) -> FloatArray:
    """Return real tesseral harmonics with shape ``(point, channel)``."""

    values = np.empty((len(directions), len(channels)))
    xyz = np.asarray(directions, dtype=float)
    unit = xyz / np.linalg.norm(xyz, axis=1, keepdims=True)
    for column, angular, _ in _harmonic_components(unit, channels):
        values[:, column] = _real_harmonic_component(angular, channels[column].m)
    return values


def real_spherical_harmonics_with_gradients(
    directions: FloatArray, channels: Sequence[RealHarmonic]
) -> tuple[FloatArray, FloatArray]:
    """Return real tesseral harmonics and unit-sphere Cartesian gradients.

    The shapes are ``(point, channel)`` and ``(point, 3, channel)``.
    """

    values = np.empty((len(directions), len(channels)))
    gradients = np.empty((len(directions), 3, len(channels)))
    unit = _unit_directions(directions)
    for column, angular, gradient in _harmonic_components(unit, channels, with_gradients=True):
        m = channels[column].m
        values[:, column] = _real_harmonic_component(angular, m)
        gradients[:, :, column] = _real_harmonic_component(cast(ComplexArray, gradient), m)
    return values, gradients


def complex_spherical_harmonics(
    directions: FloatArray, channels: Sequence[RealHarmonic]
) -> ComplexArray:
    """Return Condon–Shortley harmonics with shape ``(point, channel)``."""

    values = np.empty((len(directions), len(channels)), dtype=np.complex128)
    for column, angular, _ in _harmonic_components(_unit_directions(directions), channels):
        m = channels[column].m
        values[:, column] = angular if m >= 0 else (-1) ** abs(m) * angular.conj()
    return values


def free_radial_ratio(l: int, energy: float, radii: FloatArray, boundary: float) -> FloatArray:
    """Regular free radial solution with unit value at the sphere boundary."""

    if energy > 0.0:
        wave_number = sqrt(2.0 * energy)
        return spherical_jn(l, wave_number * radii) / spherical_jn(l, wave_number * boundary)
    if energy < 0.0:
        wave_number = sqrt(-2.0 * energy)
        return spherical_in(l, wave_number * radii) / spherical_in(l, wave_number * boundary)
    return (radii / boundary) ** l


def _regular_bessel(
    l: int, energy: float, radius: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return the Hartree-energy-analytic ``j_l`` and radial derivative."""

    r = np.asarray(radius, dtype=float)
    term = r**l / _double_factorial(2 * l + 1)
    value = term.copy()
    derivative = term * l / r
    for k in range(1, 80):
        term = term * ((-2.0 * energy) * r * r) / (
            2 * k * (2 * l + 2 * k + 1)
        )
        value += term
        derivative += term * (l + 2 * k) / r
        if np.max(np.abs(term)) <= 2e-16 * max(1.0, float(np.max(np.abs(value)))):
            break
    return value, derivative


def spherical_bessel(l: int, arguments: FloatArray) -> FloatArray:
    """Standard spherical Bessel for periodic reciprocal form factors."""

    result = np.empty_like(arguments)
    zero = arguments == 0.0
    result[zero] = 1.0 if l == 0 else 0.0
    small = (arguments > 0.0) & (arguments < l + 1.0)
    if np.any(small):
        result[small], _ = _regular_bessel(l, 0.5, arguments[small])
    large = arguments >= l + 1.0
    x = arguments[large]
    lower = np.sin(x) / x
    if l == 0:
        result[large] = lower
        return result
    current = (lower - np.cos(x)) / x
    for degree in range(1, l):
        lower, current = current, (2 * degree + 1) * current / x - lower
    result[large] = current
    return result


def _regular_bessel_with_energy_derivative(
    l: int, energy: float, radius: NDArray[np.float64]
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
]:
    r = np.asarray(radius, dtype=float)
    term = r**l / _double_factorial(2 * l + 1)
    term_energy = np.zeros_like(r)
    value = term.copy()
    radial = term * l / r
    value_energy = np.zeros_like(r)
    radial_energy = np.zeros_like(r)
    for k in range(1, 80):
        scale = r * r / (k * (2 * l + 2 * k + 1))
        factor = -energy * scale
        previous = term
        term = previous * factor
        term_energy = term_energy * factor - previous * scale
        value += term
        value_energy += term_energy
        radial_factor = (l + 2 * k) / r
        radial += term * radial_factor
        radial_energy += term_energy * radial_factor
        if np.max(np.abs(term)) <= 2e-16 * max(1.0, float(np.max(np.abs(value)))):
            break
    return value, radial, value_energy, radial_energy


def _decaying_hankel(
    l: int, energy: float, radius: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return the paper's renormalized decaying ``h_l`` and derivative."""

    r = np.asarray(radius, dtype=float)
    q = sqrt(-2.0 * energy)
    h0 = -np.exp(-q * r) / r
    if l == 0:
        return h0, np.exp(-q * r) * (q / r + 1.0 / (r * r))
    h1 = h0 * (q + 1.0 / r)
    values = [h0, h1]
    for degree in range(1, l):
        values.append(q * q * values[-2] + (2 * degree + 1) * values[-1] / r)
    value = values[l]
    derivative = -(q * q) * values[l - 1] - (l + 1) * value / r
    return value, derivative


def _decaying_hankel_with_energy_derivative(
    l: int, energy: float, radius: NDArray[np.float64]
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
]:
    r = np.asarray(radius, dtype=float)
    q = sqrt(-2.0 * energy)
    q_energy = -1.0 / q
    exponential = np.exp(-q * r)
    h0 = -exponential / r
    h0_energy = -exponential / q
    if l == 0:
        radial = exponential * (q / r + 1.0 / (r * r))
        return h0, radial, h0_energy, exponential
    h1 = h0 * (q + 1.0 / r)
    h1_energy = h0_energy * (q + 1.0 / r) + h0 * q_energy
    values = [h0, h1]
    energy_values = [h0_energy, h1_energy]
    for degree in range(1, l):
        values.append(q * q * values[-2] + (2 * degree + 1) * values[-1] / r)
        energy_values.append(
            -2.0 * values[-3]
            + q * q * energy_values[-2]
            + (2 * degree + 1) * energy_values[-1] / r
        )
    value = values[l]
    value_energy = energy_values[l]
    radial = -(q * q) * values[l - 1] - (l + 1) * value / r
    radial_energy = (
        2.0 * values[l - 1]
        - q * q * energy_values[l - 1]
        - (l + 1) * value_energy / r
    )
    return value, radial, value_energy, radial_energy


def _standing_neumann_with_energy_derivative(
    l: int, energy: float, radius: NDArray[np.float64]
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
]:
    """Return the real positive-energy Neumann envelope and derivatives."""

    r = np.asarray(radius, dtype=float)
    wave_number = sqrt(2.0 * energy)
    n_minus_one, n_minus_one_radial = _regular_bessel(0, energy, r)
    values = [-np.cos(wave_number * r) / r]
    previous = n_minus_one
    for degree in range(l):
        following = (2 * degree + 1) * values[-1] / r - 2.0 * energy * previous
        previous = values[-1]
        values.append(following)
    value = values[l]
    lower = n_minus_one if l == 0 else values[l - 1]
    lower_radial = n_minus_one_radial
    if l > 0:
        lower_lower = n_minus_one if l == 1 else values[l - 2]
        lower_radial = 2.0 * energy * lower_lower - l * lower / r
    radial = 2.0 * energy * lower - (l + 1) * value / r
    value_energy = r * lower
    radial_energy = lower + r * lower_radial
    return value, radial, value_energy, radial_energy


def _radial_at_sphere(
    l: int, energy: float, radius: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    j, j_prime = _regular_bessel(l, energy, radius)
    if energy > 0.0:
        n, _, _, _ = _standing_neumann_with_energy_derivative(l, energy, radius)
        return j, j_prime, n
    h, _ = _decaying_hankel(l, energy, radius)
    q = sqrt(-2.0 * energy)
    power = ((-1) ** l) * q ** (2 * l + 1)
    return j, j_prime, h - power * j


def _radial_at_sphere_with_energy_derivative(
    l: int, energy: float, radius: NDArray[np.float64]
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
]:
    j, j_radial, j_energy, j_radial_energy = _regular_bessel_with_energy_derivative(
        l, energy, radius
    )
    if energy > 0.0:
        n, _, n_energy, _ = _standing_neumann_with_energy_derivative(
            l, energy, radius
        )
        return j, j_radial, n, j_energy, j_radial_energy, n_energy
    h, _, h_energy, _ = _decaying_hankel_with_energy_derivative(l, energy, radius)
    q = sqrt(-2.0 * energy)
    exponent = 2 * l + 1
    sign = (-1) ** l
    power = sign * q**exponent
    power_energy = -sign * exponent * q ** (exponent - 2)
    n = h - power * j
    n_energy = h_energy - power_energy * j - power * j_energy
    return j, j_radial, n, j_energy, j_radial_energy, n_energy


def _translation_channels(l_max: int) -> tuple[RealHarmonic, ...]:
    return tuple(RealHarmonic(l, m) for l in range(2 * l_max + 1) for m in range(-l, l + 1))


@lru_cache(maxsize=8)
def _real_gaunt(
    channels: tuple[RealHarmonic, ...], translations: tuple[RealHarmonic, ...]
) -> NDArray[np.float64]:
    l_max = max(channel.l for channel in translations)
    x, theta_weights = np.polynomial.legendre.leggauss(2 * l_max + 2)
    n_phi = 4 * l_max + 1
    phi = 2 * pi * np.arange(n_phi) / n_phi
    sin_theta = np.sqrt(1.0 - x * x)
    directions = np.stack(
        (
            np.repeat(sin_theta, n_phi) * np.tile(np.cos(phi), len(x)),
            np.repeat(sin_theta, n_phi) * np.tile(np.sin(phi), len(x)),
            np.repeat(x, n_phi),
        ),
        axis=1,
    )
    weights = np.repeat(theta_weights, n_phi) * (2 * pi / n_phi)
    angular = real_spherical_harmonics(directions, channels)
    translated = real_spherical_harmonics(directions, translations)
    table = contract("qa,qb,qc,q->abc", angular, angular, translated, weights)
    table.setflags(write=False)
    return table


def bare_structure_matrix(
    energy: float,
    centers: NDArray[np.float64],
    channels: Sequence[RealHarmonic],
    *,
    standing_wave: bool = False,
) -> NDArray[np.float64]:
    """Build the analytical bare structure matrix ``B(epsilon)``.

    Every site carries the same ordered real-harmonic channel set.  Positive
    energy selects the real Neumann branch.  ``standing_wave=True`` retains the analytic
    Neumann part used to evaluate ``dS/depsilon`` at zero; ordinary negative-
    energy USWs use the default decaying Hankel branch.
    """

    sites = np.asarray(centers, dtype=float)
    n_site = len(sites)
    n_channel = len(channels)
    size = n_site * n_channel
    result = np.zeros((size, size), dtype=float)
    standing = standing_wave or energy > 0.0
    if not standing:
        q = sqrt(-2.0 * energy)
        for site in range(n_site):
            offset = site * n_channel
            for local, channel in enumerate(channels):
                result[offset + local, offset + local] = ((-1) ** channel.l) * q ** (
                    2 * channel.l + 1
                )

    row_site, column_site = np.nonzero(~np.eye(n_site, dtype=bool))
    displacement = sites[row_site] - sites[column_site]
    distance = np.linalg.norm(displacement, axis=1)
    translation_channels = _translation_channels(max(channel.l for channel in channels))
    translated = real_spherical_harmonics(displacement, translation_channels)
    gaunt = _real_gaunt(tuple(channels), translation_channels)
    kernel = np.zeros_like(gaunt)
    for a, row_channel in enumerate(channels):
        for b, column_channel in enumerate(channels):
            for c, translation in enumerate(translation_channels):
                power = row_channel.l + column_channel.l - translation.l
                if power < 0 or power % 2:
                    continue
                phase = (-1) ** (row_channel.l - translation.l)
                kernel[a, b, c] = (
                    4
                    * pi
                    * phase
                    * (-2.0 * energy) ** (power // 2)
                    * gaunt[a, b, c]
                )
    for c, translation in enumerate(translation_channels):
        if energy > 0.0:
            radial, _, _, _ = _standing_neumann_with_energy_derivative(
                translation.l, energy, distance
            )
        else:
            radial, _ = _decaying_hankel(translation.l, energy, distance)
        if standing_wave and energy <= 0.0:
            q = sqrt(-2.0 * energy)
            regular, _ = _regular_bessel(translation.l, energy, distance)
            radial = radial - ((-1) ** translation.l) * q ** (
                2 * translation.l + 1
            ) * regular
        translated[:, c] *= radial
    blocks = contract("abc,pc->pab", kernel, translated)
    for pair, (row, column) in enumerate(zip(row_site, column_site, strict=True)):
        row_slice = slice(row * n_channel, (row + 1) * n_channel)
        column_slice = slice(column * n_channel, (column + 1) * n_channel)
        result[row_slice, column_slice] = blocks[pair]
    return result


def _bare_structure_matrix_with_energy_derivative(
    energy: float,
    centers: NDArray[np.float64],
    channels: Sequence[RealHarmonic],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    sites = np.asarray(centers, dtype=float)
    n_site = len(sites)
    n_channel = len(channels)
    size = n_site * n_channel
    result = np.zeros((size, size), dtype=float)
    derivative = np.zeros_like(result)
    if energy < 0.0:
        q = sqrt(-2.0 * energy)
        for site in range(n_site):
            offset = site * n_channel
            for local, channel in enumerate(channels):
                exponent = 2 * channel.l + 1
                sign = (-1) ** channel.l
                result[offset + local, offset + local] = sign * q**exponent
                derivative[offset + local, offset + local] = (
                    -sign * exponent * q ** (exponent - 2)
                )

    row_site, column_site = np.nonzero(~np.eye(n_site, dtype=bool))
    displacement = sites[row_site] - sites[column_site]
    distance = np.linalg.norm(displacement, axis=1)
    translation_channels = _translation_channels(max(channel.l for channel in channels))
    angular = real_spherical_harmonics(displacement, translation_channels)
    gaunt = _real_gaunt(tuple(channels), translation_channels)
    kernel = np.zeros_like(gaunt)
    kernel_energy = np.zeros_like(gaunt)
    for a, row_channel in enumerate(channels):
        for b, column_channel in enumerate(channels):
            for c, translation in enumerate(translation_channels):
                exponent = row_channel.l + column_channel.l - translation.l
                if exponent < 0 or exponent % 2:
                    continue
                phase = (-1) ** (row_channel.l - translation.l)
                prefactor = 4 * pi * phase * gaunt[a, b, c]
                kernel[a, b, c] = prefactor * (-2.0 * energy) ** (exponent // 2)
                if exponent:
                    kernel_energy[a, b, c] = (
                        -prefactor
                        * exponent
                        * (-2.0 * energy) ** (exponent // 2 - 1)
                    )
    radial_angular = angular.copy()
    radial_energy_angular = angular.copy()
    for c, translation in enumerate(translation_channels):
        if energy > 0.0:
            radial, _, radial_energy, _ = _standing_neumann_with_energy_derivative(
                translation.l, energy, distance
            )
        else:
            radial, _, radial_energy, _ = _decaying_hankel_with_energy_derivative(
                translation.l, energy, distance
            )
        radial_angular[:, c] *= radial
        radial_energy_angular[:, c] *= radial_energy
    blocks = contract("abc,pc->pab", kernel, radial_angular)
    derivative_blocks = contract(
        "abc,pc->pab", kernel_energy, radial_angular
    ) + contract("abc,pc->pab", kernel, radial_energy_angular)
    for pair, (row, column) in enumerate(zip(row_site, column_site, strict=True)):
        row_slice = slice(row * n_channel, (row + 1) * n_channel)
        column_slice = slice(column * n_channel, (column + 1) * n_channel)
        result[row_slice, column_slice] = blocks[pair]
        derivative[row_slice, column_slice] = derivative_blocks[pair]
    return result, derivative


def usw_matrices(
    energy: float,
    centers: NDArray[np.float64],
    radii: NDArray[np.float64],
    channels: Sequence[RealHarmonic],
    *,
    standing_wave: bool = False,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return Hankel coefficients ``M`` and dimensionless USW slopes ``S``."""

    sites = np.asarray(centers, dtype=float)
    sphere_radii = np.asarray(radii, dtype=float)
    repeated_radii = np.repeat(sphere_radii, len(channels))
    repeated_l = np.tile(np.array([channel.l for channel in channels]), len(sites))
    j = np.empty_like(repeated_radii)
    j_prime = np.empty_like(repeated_radii)
    n = np.empty_like(repeated_radii)
    for l in sorted(set(repeated_l)):
        selected = repeated_l == l
        j[selected], j_prime[selected], n[selected] = _radial_at_sphere(
            int(l), energy, repeated_radii[selected]
        )
    bare = bare_structure_matrix(energy, sites, channels, standing_wave=standing_wave)
    screened = bare + np.diag(n / j)
    inverse_times_j = solve(screened, np.diag(1.0 / j))
    hankel_coefficients = inverse_times_j
    slope = np.diag(repeated_radii * j_prime / j) + (
        1.0 / (repeated_radii * j)
    )[:, None] * inverse_times_j
    return hankel_coefficients, slope


def usw_matrices_with_energy_derivative(
    energy: float,
    centers: NDArray[np.float64],
    radii: NDArray[np.float64],
    channels: Sequence[RealHarmonic],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Return ``M(E)``, ``S(E)``, and the exact Hartree derivative ``dS/dE``.

    The derivative is obtained by differentiating the radial series, bare
    structure matrix, and screening solve analytically.  Positive energy uses
    the real Neumann continuation; the zero-energy analytic derivative retains
    its separate standing-wave limit.
    """

    sites = np.asarray(centers, dtype=float)
    sphere_radii = np.asarray(radii, dtype=float)
    repeated_radii = np.repeat(sphere_radii, len(channels))
    repeated_l = np.tile(np.array([channel.l for channel in channels]), len(sites))
    j = np.empty_like(repeated_radii)
    j_radial = np.empty_like(repeated_radii)
    n = np.empty_like(repeated_radii)
    j_energy = np.empty_like(repeated_radii)
    j_radial_energy = np.empty_like(repeated_radii)
    n_energy = np.empty_like(repeated_radii)
    for l in sorted(set(repeated_l)):
        selected = repeated_l == l
        (
            j[selected],
            j_radial[selected],
            n[selected],
            j_energy[selected],
            j_radial_energy[selected],
            n_energy[selected],
        ) = _radial_at_sphere_with_energy_derivative(
            int(l), energy, repeated_radii[selected]
        )
    bare, bare_energy = _bare_structure_matrix_with_energy_derivative(
        energy, sites, channels
    )
    screened = bare + np.diag(n / j)
    screened_energy = bare_energy + np.diag(
        (n_energy * j - n * j_energy) / (j * j)
    )
    inverse_j = np.diag(1.0 / j)
    hankel_coefficients = solve(screened, inverse_j)
    right_energy = np.diag(-j_energy / (j * j)) - contract(
        "ij,jk->ik", screened_energy, hankel_coefficients
    )
    hankel_energy = solve(screened, right_energy)
    row_scale = 1.0 / (repeated_radii * j)
    row_scale_energy = -j_energy / (repeated_radii * j * j)
    slope = np.diag(repeated_radii * j_radial / j) + row_scale[:, None] * (
        hankel_coefficients
    )
    slope_energy = np.diag(
        repeated_radii
        * (j_radial_energy * j - j_radial * j_energy)
        / (j * j)
    ) + row_scale_energy[:, None] * hankel_coefficients + row_scale[:, None] * (
        hankel_energy
    )
    return hankel_coefficients, slope, slope_energy


def evaluate_usw(
    energy: float,
    points: NDArray[np.float64],
    centers: NDArray[np.float64],
    radii: NDArray[np.float64],
    channels: Sequence[RealHarmonic],
) -> NDArray[np.float64]:
    """Evaluate every cluster USW at interstitial ``points``."""

    sites = np.asarray(centers, dtype=float)
    sample_points = np.asarray(points, dtype=float)
    coefficients, _ = usw_matrices(energy, sites, radii, channels)
    envelopes = np.empty((len(sample_points), len(sites) * len(channels)))
    for site, center in enumerate(sites):
        displacement = sample_points - center
        distance = np.linalg.norm(displacement, axis=1)
        angular = real_spherical_harmonics(displacement, channels)
        for local, channel in enumerate(channels):
            if energy > 0.0:
                radial, _, _, _ = _standing_neumann_with_energy_derivative(
                    channel.l, energy, distance
                )
            else:
                radial, _ = _decaying_hankel(channel.l, energy, distance)
            envelopes[:, site * len(channels) + local] = radial * angular[:, local]
    return contract("pi,ij->pj", envelopes, coefficients)


def bloch_fold_usw_coefficients(
    coefficients: NDArray[np.float64],
    translations: NDArray[np.float64],
    site_count: int,
    channel_count: int,
    k_cartesian: NDArray[np.float64],
) -> NDArray[np.complex128]:
    """Fold translated screened-USW columns into primitive-cell columns."""

    cells = np.asarray(translations, dtype=float)
    expected = len(cells) * site_count * channel_count
    if np.asarray(coefficients).shape != (expected, expected):
        raise ValueError("USW coefficient matrix does not match the translated basis")
    phase = np.exp(1j * (cells @ np.asarray(k_cartesian, dtype=float)))
    folding = np.zeros(
        (expected, site_count * channel_count),
        dtype=np.complex128,
    )
    identity = np.eye(channel_count)
    for cell in range(len(cells)):
        for site in range(site_count):
            source = (cell * site_count + site) * channel_count
            target = site * channel_count
            folding[
                source : source + channel_count,
                target : target + channel_count,
            ] = phase[cell] * identity
    return coefficients @ folding


def evaluate_folded_usw(
    energy: float,
    points: NDArray[np.float64],
    centers: NDArray[np.float64],
    channels: Sequence[RealHarmonic],
    folded_coefficients: NDArray[np.complex128],
) -> NDArray[np.complex128]:
    """Evaluate already-folded primitive-cell USWs at interstitial points."""

    sites = np.asarray(centers, dtype=float)
    sample_points = np.asarray(points, dtype=float)
    channel_count = len(channels)
    if folded_coefficients.shape[0] != len(sites) * channel_count:
        raise ValueError("folded coefficients do not match centers and channels")
    envelopes = np.empty((len(sample_points), len(sites) * channel_count))
    for site, center in enumerate(sites):
        displacement = sample_points - center
        distance = np.linalg.norm(displacement, axis=1)
        angular = real_spherical_harmonics(displacement, channels)
        for local, channel in enumerate(channels):
            if energy > 0.0:
                radial, _, _, _ = _standing_neumann_with_energy_derivative(
                    channel.l, energy, distance
                )
            else:
                radial, _ = _decaying_hankel(channel.l, energy, distance)
            envelopes[:, site * channel_count + local] = radial * angular[:, local]
    return contract("pi,ij->pj", envelopes, folded_coefficients)


def evaluate_bloch_usw(
    energy: float,
    points: NDArray[np.float64],
    centers: NDArray[np.float64],
    radii: NDArray[np.float64],
    channels: Sequence[RealHarmonic],
    translations: NDArray[np.float64],
    site_count: int,
    k_cartesian: NDArray[np.float64],
) -> NDArray[np.complex128]:
    """Evaluate primitive-cell Bloch sums of cluster USWs.

    ``centers`` must use translation-major, site-major ordering.  Folding the
    screened coefficient columns before evaluating the envelopes avoids
    materializing every translated USW at every point.
    """

    coefficients, _ = usw_matrices(energy, centers, radii, channels)
    folded = bloch_fold_usw_coefficients(
        coefficients,
        translations,
        site_count,
        len(channels),
        k_cartesian,
    )
    return evaluate_folded_usw(energy, points, centers, channels, folded)


def bloch_sum(
    translated_matrices: NDArray[np.float64],
    translations: NDArray[np.float64],
    k_point: NDArray[np.float64] | None = None,
) -> NDArray[np.complex128]:
    """Bloch-sum translated screened matrices; ``k_point=None`` means ``k=0``."""

    k = np.zeros(3) if k_point is None else np.asarray(k_point, dtype=float)
    phase = np.exp(1j * (np.asarray(translations, dtype=float) @ k))
    return contract("t,tij->ij", phase, np.asarray(translated_matrices))


def cluster_bloch_sum(
    cluster_matrix: NDArray[np.float64],
    centers: NDArray[np.float64],
    n_channels: int,
    k_cartesian: NDArray[np.float64] | None = None,
) -> NDArray[np.complex128]:
    """Fold the center-row blocks of a screened real-space cluster.

    The cluster uses site-major/channel-minor ordering.  This helper is the
    one-site primitive-cell form needed after real-space screening; general
    multi-site cells should provide translated blocks directly to
    :func:`bloch_sum`.
    """

    sites = np.asarray(centers, dtype=float)
    center = int(np.argmin(np.linalg.norm(sites, axis=1)))
    row = np.asarray(cluster_matrix)[
        center * n_channels : (center + 1) * n_channels
    ].reshape((n_channels, len(sites), n_channels))
    k = np.zeros(3) if k_cartesian is None else np.asarray(k_cartesian, dtype=float)
    phase = np.exp(1j * ((sites - sites[center]) @ k))
    return contract("t,itj->ij", phase, row)


def lattice_cluster(
    structure: str, n_sites: int, touching_radius: float = 1.0
) -> NDArray[np.float64]:
    """Return the cluster used by the Table I constant-density regression."""

    if structure == "bcc":
        lattice_constant = 4 * touching_radius / sqrt(3.0)
        primitive = lattice_constant / 2 * np.array(
            [[1.0, 1.0, -1.0], [-1.0, 1.0, 1.0], [1.0, -1.0, 1.0]]
        )
        basis = (np.zeros(3),)
    elif structure == "diamond":
        lattice_constant = 8 * touching_radius / sqrt(3.0)
        primitive = lattice_constant / 2 * np.array(
            [[0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]]
        )
        basis = (np.zeros(3), np.full(3, lattice_constant / 4))
    else:
        raise ValueError(f"unknown structure {structure!r}")
    extent = 2
    while True:
        candidates = []
        for index in product(range(-extent, extent + 1), repeat=3):
            origin = np.asarray(index) @ primitive
            candidates.extend(origin + offset for offset in basis)
        sites = np.unique(np.round(np.asarray(candidates), decimals=13), axis=0)
        order = np.argsort(np.linalg.norm(sites, axis=1), kind="stable")
        sites = sites[order]
        cutoff = np.linalg.norm(sites[n_sites - 1])
        complete = np.count_nonzero(np.isclose(np.linalg.norm(sites, axis=1), cutoff))
        selected = sites[np.linalg.norm(sites, axis=1) <= cutoff + 1e-11]
        if len(selected) == n_sites and complete and cutoff < extent * touching_radius:
            return selected
        extent += 1


def interstitial_volume(structure: str, hard_sphere_radius: float) -> float:
    """Exact primitive-cell interstitial volume for ``touching_radius=1``."""

    if structure == "bcc":
        cell_volume = 32.0 / (3.0 * sqrt(3.0))
        spheres = 1
    elif structure == "diamond":
        cell_volume = 128.0 / (3.0 * sqrt(3.0))
        spheres = 2
    else:
        raise ValueError(f"unknown structure {structure!r}")
    return cell_volume - spheres * 4 * pi * hard_sphere_radius**3 / 3


def constant_interstitial_volume(
    structure: str,
    n_sites: int,
    hard_sphere_radius: float,
    *,
    energy_step: float = 5e-6,
    channels: Sequence[RealHarmonic] = HARMONICS_L4,
) -> float:
    """Evaluate the paper's constant-density volume measure ``4 pi sum a Sdot``."""

    centers = lattice_cluster(structure, n_sites)
    radii = np.full(len(centers), hard_sphere_radius)
    _, slope_zero = usw_matrices(0.0, centers, radii, channels, standing_wave=True)
    _, slope_below = usw_matrices(
        -energy_step, centers, radii, channels, standing_wave=True
    )
    slope_derivative = (slope_zero - slope_below) / (2.0 * energy_step)
    center = int(np.argmin(np.linalg.norm(centers, axis=1)))
    s_local = channels.index(RealHarmonic(0, 0))
    center_s = center * len(channels) + s_local
    all_s = np.arange(len(centers)) * len(channels) + s_local
    sites_per_cell = 1 if structure == "bcc" else 2
    return float(
        sites_per_cell
        * 4
        * pi
        * hard_sphere_radius
        * np.sum(slope_derivative[center_s, all_s])
    )
