"""Native scalar potential/core/radial parity through MPI array blocks."""

import math
from types import SimpleNamespace

import numpy as np
import pytest

from pymuffintin.mto.parallel import NmtoParallel
from pymuffintin.mto.potential import (
    build_nmto_potential,
    sample_nmto_radials,
    solve_nmto_core,
)
from pymuffintin.mto.usw import RealHarmonic


def test_serial_potential_passes_xc_angular_order_to_native() -> None:
    density = object()
    potential = object()
    calls = []

    def build_regional_potential(input_density, *, xc, angular_order):
        calls.append((input_density, xc, angular_order))
        return potential

    native = SimpleNamespace(build_regional_potential=build_regional_potential)
    actual = build_nmto_potential(native, density, "pbe", angular_order=17)

    assert actual is potential
    assert calls == [(density, "pbe", 17)]


def test_native_carbon_blocks_match_serial() -> None:
    mt = pytest.importorskip("libmuffintin")
    comm = pytest.importorskip("mpi4py.MPI").COMM_WORLD
    root = comm.rank == 0
    timings = {}
    timing = (lambda phase, seconds: timings.__setitem__(phase, seconds)) if root else None
    density = reference = reference_core = None
    station = mt.CoreStation([mt.CoreSite(0, "C-1", [mt.CoreState(1, -1, occupation=2.0)])])
    channels = tuple(RealHarmonic(l, m) for l in range(2) for m in range(-l, l + 1))
    energies = (-0.3, 0.1)
    equations = ("scalar-koelling-harmon",)
    lattice = 4.0 * np.eye(3)
    positions = np.array([[0.5, 0.5, 0.5]])
    with NmtoParallel(comm) as parallel:
        with parallel.local_stage():
            if root:
                structure = mt.Structure(
                    lattice=lattice.tolist(), site_ids=["C-1"],
                    atomic_numbers=[6], fractional_positions=positions.tolist(),
                    radial_meshes=[(1e-4, math.log(1.5 / 1e-4) / 60, 61)],
                    radial_equations=list(equations),
                    linearization_energies=[[(0, -0.3)]],
                )
                layout = mt.RegionalFieldLayout.from_g_cutoff(
                    structure, g_cutoff=4.0, muffin_tin_l_max=2
                )
                controls = mt.FreeAtomControls(
                    mesh_first=1e-6, mesh_log_increment=0.01, mesh_point_count=1683,
                    mixing=0.3, potential_tolerance=2e-5, tail_tolerance=1e-7,
                    max_iterations=120, angular_points=50,
                )
                start = mt.materialize_atomic_start(
                    structure, layout, xc="lda-pw92", free_atom_controls=controls
                )
                density = mt.CheckpointPhysics(start.checkpoint).restart_density()
                reference = mt.build_regional_potential(
                    density, "pbe", angular_order=17
                )
                reference_core = station.solve(reference)
                reference_radials = [
                    reference.sample_scalar_radials(0, equations[0], l, list(energies))
                    for l in range(2)
                ]

        potential = build_nmto_potential(
            mt, density, "pbe", angular_order=17, parallel=parallel, timing=timing
        )
        core = solve_nmto_core(mt, station, potential, parallel=parallel, timing=timing)
        _, radials, jets, zero, samples = sample_nmto_radials(
            mt, potential, equations, energies, channels, lattice, positions,
            np.array([1.5]), 4, parallel=parallel, timing=timing,
        )
        with parallel.local_stage():
            if not root:
                assert potential is None and core is None
            else:
                assert timings and all(np.isfinite(value) and value >= 0 for value in timings.values())
                for actual, expected in ((potential, reference),
                                         (core.density(), reference_core.density())):
                    actual_arrays = actual.export_interstitial()
                    expected_arrays = expected.export_interstitial()
                    for key in ("components", "mt_components"):
                        assert np.isfinite(actual_arrays[key]).all()
                        np.testing.assert_allclose(actual_arrays[key], expected_arrays[key],
                                                   rtol=1e-10, atol=1e-12)
                for name in ("madelung", "coulomb", "exchange_correlation",
                             "exchange_correlation_potential"):
                    np.testing.assert_allclose(getattr(potential, name), getattr(reference, name),
                                               rtol=1e-10, atol=1e-12)
                np.testing.assert_allclose(core.core_eigenvalue_sum,
                                           reference_core.core_eigenvalue_sum,
                                           rtol=1e-10, atol=1e-12)
                for l, expected in enumerate(reference_radials):
                    radial = radials[0, l]
                    for actual, source in (
                        (radial.large, expected["radial_samples"]),
                        (radial.small, expected["small_radial_samples"]),
                        (radial.boundary_values, expected["boundary_radial"][:, 0]),
                        (radial.inverse_mass, expected["inverse_mass"]),
                        (radial.inverse_speed_of_light, expected["inverse_speed_of_light"]),
                    ):
                        np.testing.assert_allclose(actual, source, rtol=1e-10, atol=1e-12)
                np.testing.assert_array_equal(jets.kink_radii, np.full(len(channels), 1.5))
                for col, channel in enumerate(channels):
                    expected = reference_radials[channel.l]
                    boundary = expected["boundary_radial"]
                    derivative = expected["energy_derivative_boundary_radial"]
                    for actual, source in (
                        (jets.values, boundary[:, 0]),
                        (jets.radial_derivatives, boundary[:, 1]),
                        (jets.energy_derivatives, derivative[:, 0]),
                        (jets.energy_radial_derivatives, derivative[:, 1]),
                        (jets.inverse_masses, expected["boundary_inverse_mass"]),
                        (jets.energy_inverse_masses, expected["boundary_energy_inverse_mass"]),
                    ):
                        np.testing.assert_allclose(actual[:, col], source, rtol=1e-10, atol=1e-12)
                exported = reference.export_interstitial()
                origin = np.flatnonzero(np.all(exported["g_vectors"] == 0, axis=1))[0]
                theta_zero = 1.0 - 4.0 * math.pi * 1.5**3 / (3.0 * 4.0**3)
                np.testing.assert_allclose(
                    zero, exported["components"][0, origin].real / theta_zero,
                    rtol=1e-10, atol=1e-12,
                )
                raw = exported["raw_components"]
                np.testing.assert_allclose(
                    potential.export_interstitial()["raw_components"], raw,
                    rtol=0.0, atol=1e-11,
                )
                fractional = samples.interstitial_points @ np.linalg.inv(lattice)
                phase = 2j * math.pi * (fractional @ exported["g_vectors"].T)
                np.testing.assert_allclose(
                    samples.interstitial_values, np.exp(phase) @ raw[0],
                    rtol=1e-10, atol=1e-12,
                )
