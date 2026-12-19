"""Analytic periodic electrostatics reference for the D2a test cells."""

from itertools import product

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.special import erfc


def _real_point_potential(
    width: float,
    gamma: float,
    positions: NDArray[np.float64],
    point_charges: NDArray[np.float64],
    points: NDArray[np.float64],
    *,
    omit_self: bool,
) -> NDArray[np.float64]:
    offsets = points[:, None, :] - positions[None, :, :]
    offsets -= width * np.rint(offsets / width)
    images = width * np.array(list(product(range(-2, 3), repeat=3)))
    distances = np.linalg.norm(offsets[:, :, None, :] + images, axis=-1)
    if omit_self:
        sites = np.arange(len(positions))
        distances[sites, sites, len(images) // 2] = np.inf
    return np.sum(erfc(gamma * distances) / distances, axis=-1) @ point_charges


def ewald_reference(
    width: float,
    positions: ArrayLike,
    charges: ArrayLike,
    gaussian_centers: ArrayLike,
    gaussian_charges: ArrayLike,
    exponents: ArrayLike,
    points: ArrayLike,
) -> tuple[NDArray[np.float64], float, float, float]:
    """Return potential, cell energy, coulomb, and madelung in atomic units.

    Point charges are ``-charges``. Each electron contribution is the
    periodic extension of ``q * (beta/pi)**1.5 * exp(-beta * r**2)``.
    The input cell is neutral, and the probes are off the nuclei. The
    potential has zero cell mean, and the energy excludes nuclear self.
    """
    nuclei = np.asarray(positions, dtype=np.float64)
    point_charges = -np.asarray(charges, dtype=np.float64)
    centers = np.asarray(gaussian_centers, dtype=np.float64)
    electrons = np.asarray(gaussian_charges, dtype=np.float64)
    beta = np.asarray(exponents, dtype=np.float64)
    probes = np.asarray(points, dtype=np.float64)

    volume = width**3
    gamma = 4.0 / width
    # With width 4 and beta <= 3, the first omitted reciprocal Gaussian
    # has an exponent <= -46. Omitted real images have gamma * r >= 10.
    modes = np.array(list(product(range(-14, 15), repeat=3)))
    vectors = (2.0 * np.pi / width) * modes[np.any(modes, axis=1)]
    g2 = np.sum(vectors**2, axis=1)
    kernel = 4.0 * np.pi / (volume * g2)
    screening = np.exp(-g2 / (4.0 * gamma**2))
    point_modes = np.exp(-1j * (vectors @ nuclei.T)) @ point_charges
    gaussian_modes = np.exp(-g2[:, None] / (4.0 * beta))
    electron_modes = (gaussian_modes * np.exp(-1j * (vectors @ centers.T))) @ electrons

    # The periodized erfc/r term has mean pi / (volume * gamma**2) per charge.
    point_shift = -np.pi * np.sum(point_charges) / (volume * gamma**2)
    reciprocal = np.exp(1j * (probes @ vectors.T)) @ (
        kernel * (screening * point_modes + electron_modes)
    )
    potential = (
        _real_point_potential(width, gamma, nuclei, point_charges, probes, omit_self=False)
        + reciprocal.real
        + point_shift
    )

    point_at_nuclei = _real_point_potential(
        width, gamma, nuclei, point_charges, nuclei, omit_self=True
    )
    # Removing the central real image also removes its regular term
    # -2 * gamma / sqrt(pi); retain that term after subtracting the 1/r self.
    point_at_nuclei += point_shift - (2.0 * gamma / np.sqrt(np.pi)) * point_charges
    point_pair = point_charges @ point_at_nuclei + np.sum(
        kernel * screening * np.abs(point_modes) ** 2
    )

    # The Gaussian form factor makes the unscreened mixed sum convergent.
    mixed_pair = np.vdot(electron_modes, kernel * point_modes).real
    electron_pair = np.sum(kernel * np.abs(electron_modes) ** 2)
    coulomb = float(electron_pair + mixed_pair)
    energy = float(0.5 * (point_pair + electron_pair) + mixed_pair)
    return potential, energy, coulomb, 2.0 * energy - coulomb
