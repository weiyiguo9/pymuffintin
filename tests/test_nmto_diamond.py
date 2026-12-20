"""First corrected NMTO iteration on conventional and primitive diamond."""

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from nmto_cubic import cubic_diamond_input
from pymuffintin.mto import NmtoScfInput, potential, scf
from test_nmto_baseline import diamond_input


def _first_step(problem: NmtoScfInput) -> scf._NmtoIteration:
    settings = problem.settings
    geometries, k_weights, symmetry_tables = scf._prepare_periodic_basis(problem, None)
    field = potential.build_nmto_potential(
        problem.native, problem.initial_density, settings.xc,
        angular_order=settings.xc_angular_order,
    )
    core = potential.solve_nmto_core(problem.native, problem.core_station, field)
    return scf._solve_nmto_iteration(
        problem, field, core, geometries=geometries, k_weights=k_weights,
        symmetry_tables=symmetry_tables,
    )


def test_cubic_diamond_first_step_occupancy_and_band_window() -> None:
    pytest.importorskip("libmuffintin")
    with patch.object(
        scf, "raw_full_potential_corrections", wraps=scf.raw_full_potential_corrections
    ) as correction:
        step = _first_step(cubic_diamond_input())
    reference = correction.call_args.kwargs["reference"]
    for shell in reference.shell_splines:
        assert shell.k == 7 and len(np.unique(shell.t)) == 2

    occupied_electrons = 32.0
    assert step.occupations.electron_count == pytest.approx(occupied_electrons, abs=1e-10)
    assert step.represented_electrons is not None
    assert abs(step.represented_electrons - step.occupations.electron_count) < 1.0

    # Spin degeneracy two: the 16 valence bands, not the thermal tails.
    occupied_bands = step.bands.energies[:, :16]
    lower, upper = -0.35 - 0.5, 0.85 + 0.5
    assert ((occupied_bands >= lower) & (occupied_bands <= upper)).all()


@pytest.mark.parametrize("route", ["spherical-mt", "omt"])
def test_primitive_diamond_reference_ranks(route: str, tmp_path: Path) -> None:
    pytest.importorskip("libmuffintin")
    problem = diamond_input(route, tmp_path)
    with patch.object(
        scf, "raw_full_potential_corrections", wraps=scf.raw_full_potential_corrections
    ) as correction:
        _first_step(problem)
    evaluator = correction.call_args.args[0]
    for result in evaluator.results:
        assert np.linalg.matrix_rank(result.overlap) == 8
    if route == "omt":
        fit = correction.call_args.kwargs["reference"].diagnostics
        assert fit.smallest_scaled_eigenvalue > 1e-12 * fit.largest_scaled_eigenvalue
