"""Frozen FP-NMTO inputs and sphere-crossing probe, in Bohr and Hartree."""

import gzip
from pathlib import Path
from shutil import copyfile

import numpy as np
import pytest

from pymuffintin.mto.density import ScalarRadialSamples
from pymuffintin.mto.electrons import (
    fermi_dirac_occupations,
    nmto_density_matrices,
    solve_nmto_bands,
)
from pymuffintin.mto.kink import build_kink_mesh
from pymuffintin.mto.nmto import build_nmto
from pymuffintin.mto.omt import overlap_fractions
from pymuffintin.mto.periodic import PeriodicUswGeometry
from pymuffintin.mto.periodic_density import PeriodicNmtoBasisEvaluator
from pymuffintin.mto.scf import NmtoScfInput
from pymuffintin.mto.shell import continuation_jets, exponential_mesh, free_continuation
from pymuffintin.mto.usw import RealHarmonic


DATA = Path(__file__).parent / "data" / "nmto"


def diamond_input(route: str, directory: Path) -> NmtoScfInput:
    """Load the same atomic start on each rank without rerunning the atom SCF."""
    checkpoint = gzip.decompress((DATA / "diamond.toml.gz").read_bytes())
    (directory / "diamond.toml").write_bytes(checkpoint)
    task = directory / f"{route}.toml"
    copyfile(DATA / task.name, task)
    return NmtoScfInput.from_toml(task)


@pytest.mark.parametrize("route", ["spherical-mt", "omt"])
def test_diamond_baseline_input(route: str, tmp_path: Path) -> None:
    pytest.importorskip("libmuffintin")
    problem = diamond_input(route, tmp_path)
    assert problem.settings.reference_potential == route
    assert problem.settings.max_iterations == 60
    np.testing.assert_array_equal(problem.k_mesh_reduction.multiplicities, [1, 4, 3])
    centers = problem.fractional_positions @ problem.lattice
    hard = problem.muffin_tin_radii
    outer = problem.potential_sphere_radii
    assert np.max(overlap_fractions(problem.lattice, centers, hard)) < 0
    if route == "omt":
        assert np.all(outer > hard)
        assert np.max(overlap_fractions(problem.lattice, centers, outer)) > 0
    else:
        np.testing.assert_array_equal(outer, hard)


def continuity_probe(equation: str) -> tuple[np.ndarray, np.ndarray]:
    """Return one-sided density samples and outer-minus-inner jumps at a and s."""
    import libmuffintin as mt

    from pymuffintin.mto._radial_spline import radial_ode_derivatives

    # The same physical well on both sides of a, with a C2 join to V0 = 0
    # at s. No least-squares fit or SCF noise enters this regularity probe.
    hard, outer = 1.0, 1.5
    shell_start = 26 * 32
    increment = np.log(outer / hard) / 32
    first = hard * np.exp(-shell_start * increment)
    mesh = exponential_mesh(first, increment, shell_start + 33)
    well = -(1.0 - (mesh / outer) ** 2) ** 3 / mesh
    energies = np.array([-0.3, -0.09, 0.18])
    large, small, mass = np.empty((3, len(energies), len(mesh)))
    jets = np.empty((len(energies), 7))
    for i, energy in enumerate(energies):
        mt.solve_scalar_radial_block(
            well, first, increment, 0, equation, 0, energy,
            large[i], small[i], mass[i], jets[i],
        )
    free = free_continuation(0, energies, hard, outer, mesh[shell_start:], jets[:, :6])
    radial = ScalarRadialSamples(
        mesh_radii=mesh, large=large, small=small, boundary_values=free.boundary_values,
        inverse_mass=mass, inverse_speed_of_light=jets[0, 6],
        outer_derivatives=radial_ode_derivatives(0, outer, energies, 0.0, 0.0, jets),
        continuation=free,
    )
    geometry = PeriodicUswGeometry(
        lattice=5.0 * np.eye(3), sites=np.array([[2.5, 2.5, 2.5]]),
        radii=np.array([hard]), channels=(RealHarmonic(0, 0),),
        k=np.array([0.15, 0.11, 0.07]), g_cutoff=12.0,
        reference_energy=-1.0, lattice_radius=15.0,
    )
    samples = tuple(geometry.sample(energy) for energy in energies)
    result = build_nmto(build_kink_mesh(
        energies, np.stack([sample.slope for sample in samples]),
        np.stack([sample.slope_derivative for sample in samples]),
        continuation_jets([free]), geometry.radii,
    ))
    bands = solve_nmto_bands((result,))
    weights = np.ones(1)
    occupations = fermi_dirac_occupations(bands.energies, weights, 1.0, 0.02)
    density_matrices = nmto_density_matrices(bands, occupations)
    evaluator = PeriodicNmtoBasisEvaluator(
        direct_lattice=geometry.lattice, site_fractional=np.full((1, 3), 0.5),
        muffin_tin_radii=geometry.radii, channels=geometry.channels,
        energies=energies, interstitial_energies=energies,
        k_cartesian=geometry.k[None], k_weights=weights, results=(result,),
        periodic_samples=(samples,), radial_samples={(0, 0): radial},
        symmetry=None, potential_sphere_radii=np.array([outer]),
    )

    # Exclude the boundary itself so a KH step is not assigned to both sides.
    # Axes: boundary, side (-/+), point. Differentiate the quartic interpolant
    # in units of h and restore the sign of the inner first derivative.
    h = 1.0e-3
    nodes = np.arange(1.0, 6.0)
    sides = np.array([-1.0, 1.0])
    radii = np.array([hard, outer])[:, None, None] + h * sides[:, None] * nodes
    points = geometry.sites[0] + radii.reshape(-1, 1) * np.array([0.6, 0.0, 0.8])
    density = evaluator.density(points, density_matrices).reshape(radii.shape)
    moments = np.eye(5)[:, :3] * [1.0, 1.0, 2.0]
    stencil = np.linalg.solve(np.vander(nodes, increasing=True).T, moments)
    limits = (density @ stencil) / (h * sides[:, None]) ** np.arange(3)
    return density, limits[:, 1] - limits[:, 0]
