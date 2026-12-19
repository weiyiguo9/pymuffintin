"""Analytic split unit tests only; these are not the frozen NMTO gate."""

import numpy as np
import pytest

from bdmk_ewald import ewald_reference
from pymuffintin.coulomb import AdaptiveTree, project_density
from pymuffintin.mto.mt_bdmk import Electrostatics, solve_electrostatics


WIDTH = 4.0
SOLVER_TOLERANCE = 1e-10
BOUND = 1e-8


def _valence(centers: np.ndarray, charges: np.ndarray, beta: np.ndarray):
    tree = AdaptiveTree.uniform(
        np.zeros(3), WIDTH * np.eye(3), level=2, periodic=(True,) * 3
    )

    def density(points: np.ndarray) -> np.ndarray:
        # Fixed Cartesian image sum for the analytic electron input, unrelated
        # to the compensation cutoff or Ewald screening parameter.
        total = np.zeros(len(points))
        for center, q, b in zip(centers, charges, beta, strict=True):
            value = np.full(len(points), q * (b / np.pi)**1.5)
            for axis in range(3):
                distances = points[:, axis, None] - center[axis] + WIDTH * np.arange(-3, 4)
                value *= np.exp(-b * distances**2).sum(axis=1)
            total += value
        return total

    return project_density(tree, density, order=14)


def _compare(
    label: str,
    result: Electrostatics,
    points: np.ndarray,
    charges: np.ndarray,
    reference: tuple[np.ndarray, float, float, float],
) -> None:
    potential, energy, coulomb, madelung = reference
    delta_v = np.max(np.abs(result.evaluate(points) - potential))
    errors = np.abs([
        result.energy - energy,
        result.coulomb - coulomb,
        result.madelung - madelung,
    ]) / len(charges)
    residual = abs(result.pre_removal_charge)
    print(
        f"{label}: potential={delta_v:.5e} Ha, energy={errors[0]:.5e} "
        f"coulomb={errors[1]:.5e} madelung={errors[2]:.5e} Ha/atom, "
        f"pre_removal_charge={residual:.5e} e/cell"
    )
    assert delta_v <= BOUND
    assert np.all(errors <= BOUND)
    assert residual <= BOUND
    np.testing.assert_allclose(
        result.madelung, -charges @ result.regular_nuclear_potential,
        rtol=0, atol=BOUND * len(charges),
    )
    np.testing.assert_allclose(
        0.5 * (result.madelung - result.coulomb), result.energy - result.coulomb,
        rtol=0, atol=BOUND * len(charges),
    )


def test_single_gaussian_and_nucleus_in_zero_cell_mean_gauge() -> None:
    positions = np.array([[2., 2., 2.]])
    charges = np.array([1.])
    beta = np.array([0.75])
    # g cancels the entire valence in this case. The periodic local
    # remainder alone must recover both the gauge and the finite self term.
    valence = _valence(positions, charges, beta)
    result = solve_electrostatics(
        valence, positions, charges, beta, (None,), tolerance=SOLVER_TOLERANCE,
        charge_tolerance=BOUND, angular_order=35,
    )
    points = np.array([[2.09, 2., 2.], [1.2, 2.35, 2.16], [0.1, 0.05, 3.98]])
    reference = ewald_reference(WIDTH, positions, charges, positions, charges, beta, points)
    _compare("one center vs Ewald", result, points, charges, reference)
    np.testing.assert_allclose(
        result.gauge_shifts, np.pi / (WIDTH**3 * beta), atol=BOUND, rtol=0
    )


@pytest.fixture(scope="module")
def overlapping_system():
    # The closest pair straddles a periodic seam. The compensation
    # Gaussians overlap one another, their own images, and both cores.
    positions = np.array([[0.32, 1.15, 0.70], [3.38, 1.51, 1.19]])
    charges = np.array([2., 1.])
    centers = np.array([[0.55, 0.92, 0.53], [3.51, 1.67, 1.51]])
    valence_charges = np.array([1.2, 0.8])
    valence_beta = np.array([0.70, 0.55])
    core_charges = np.array([0.75, 0.25])
    core_beta = np.array([3., 2.5])
    alpha = np.array([0.48, 0.62])
    radii = np.geomspace(1e-6, 4.5, 801)
    cores = tuple(
        (radii, q * (b / np.pi)**1.5 * np.exp(-b * radii**2))
        for q, b in zip(core_charges, core_beta, strict=True)
    )
    valence = _valence(centers, valence_charges, valence_beta)
    points = np.array([
        [0.41, 1.15, 0.70], [3.38, 1.45, 1.24],
        [0.04, 1.60, 1.30], [1.7, 1.9, 1.05], [2.3, 3.3, 3.95],
        [4.04, 1.60, 1.30],
    ])
    reference = ewald_reference(
        WIDTH, positions, charges, np.vstack((centers, positions)),
        np.r_[valence_charges, core_charges], np.r_[valence_beta, core_beta], points,
    )
    results = tuple(
        solve_electrostatics(
            valence, positions, charges, exponents, cores, tolerance=SOLVER_TOLERANCE,
            charge_tolerance=BOUND, angular_order=35,
        )
        for exponents in (alpha, 2 * alpha)
    )
    return charges, points, reference, results


def test_periodic_overlapping_gaussian_cores_against_ewald(overlapping_system) -> None:
    charges, points, reference, (baseline, _) = overlapping_system
    _compare("overlap vs Ewald", baseline, points, charges, reference)


def test_compensation_invariance_on_analytic_inputs(overlapping_system) -> None:
    charges, points, _, (baseline, doubled) = overlapping_system
    reference = baseline.evaluate(points), baseline.energy, baseline.coulomb, baseline.madelung
    _compare("overlap 2 alpha vs alpha", doubled, points, charges, reference)
