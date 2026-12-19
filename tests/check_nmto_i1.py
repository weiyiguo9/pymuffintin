"""G-FPNMTO-I1v2: interstitial mean and frozen diamond bands, not a pytest run."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.constants import physical_constants

from pymuffintin.mto.full_potential import (
    PotentialSamples,
    raw_full_potential_corrections,
    sample_potential_fields,
)
from pymuffintin.mto.periodic import _vectors_within
from pymuffintin.mto.periodic_density import PeriodicNmtoBasisEvaluator
from pymuffintin.mto.potential import (
    build_nmto_potential,
    interstitial_reference_constant,
    sample_nmto_radials,
)
from pymuffintin.mto.scf import (
    NmtoScfInput,
    _periodic_nmto_results,
    _periodic_samples,
    _prepare_periodic_basis,
)
from test_nmto_baseline import diamond_input


FIELD_CUTOFFS = (7.0, 24.0, 40.0)  # inverse bohr, not the USW cutoff
MEV_PER_HARTREE = 1000.0 * physical_constants["Hartree energy in eV"][0]


def _constant_field_error() -> float:
    # The two hard spheres occupy 3 pi / 2 of a 120 bohr^3 cell.
    lattice = np.array([[6.0, 0.0, 0.0], [1.0, 5.0, 0.0], [0.0, 1.0, 4.0]])
    radii = np.array([1.0, 0.5])
    constant = -0.375
    masked = np.zeros((4, 1), dtype=complex)
    masked[0, 0] = constant * (1.0 - np.pi / 80.0)
    exported = {"g_vectors": np.zeros((1, 3), dtype=int), "components": masked}
    mean = interstitial_reference_constant(exported, lattice, radii)
    print(f"Q1: C={constant} Ha, V_0={mean!r} Ha, |delta|={abs(mean - constant):.12g} Ha")
    return abs(mean - constant)


def _frozen_potential(problem: NmtoScfInput) -> object:
    """Zero-pad the checkpoint density, not the potential, onto the finest layout."""
    native = problem.native
    reciprocal = 2 * np.pi * np.linalg.inv(problem.lattice).T
    vectors = _vectors_within(reciprocal, np.zeros(3), FIELD_CUTOFFS[-1])
    indices = np.rint(vectors @ problem.lattice.T / (2 * np.pi)).astype(np.int64)
    layout = native.RegionalFieldLayout(
        problem.structure, indices.tolist(), problem.density_l_max
    )
    source = problem.initial_density.export_interstitial()
    positions = {tuple(g): i for i, g in enumerate(indices)}
    occupied = [positions[tuple(g)] for g in source["g_vectors"]]
    coefficients = np.zeros((4, len(indices)), dtype=np.complex128)
    coefficients[:, occupied] = source["components"]
    density = native.RegionalDensity(
        problem.structure, layout, source["angular_basis"], coefficients,
        source["mt_channel_labels"], source["mt_sample_offsets"], source["mt_components"],
    )
    return build_nmto_potential(
        native, density, problem.settings.xc, angular_order=problem.settings.xc_angular_order
    )


def _bands(
    evaluator: PeriodicNmtoBasisEvaluator, samples: PotentialSamples, constant: float
) -> np.ndarray:
    correction = raw_full_potential_corrections(evaluator, samples, constant)
    correction = 0.5 * (correction + correction.conj().swapaxes(1, 2))
    energies = []
    for result, delta in zip(evaluator.results, correction, strict=True):
        x = result.lowdin.transformation
        energies.append(np.linalg.eigvalsh(result.lowdin.hamiltonian + x.conj().T @ delta @ x))
    return np.stack(energies)


def _diamond_bands(problem: NmtoScfInput) -> np.ndarray:
    potential = _frozen_potential(problem)
    settings = problem.settings
    geometries, weights, _ = _prepare_periodic_basis(problem, None)
    channels = geometries[0].channels
    _, radials, jets, constant, raw_reference = sample_nmto_radials(
        problem.native, potential, problem.radial_equations, settings.energy_mesh,
        channels, problem.lattice, problem.fractional_positions, problem.muffin_tin_radii,
        settings.matrix_angular_order,
    )
    energies = np.asarray(settings.energy_mesh)
    periodic = _periodic_samples(geometries, energies - constant, None)
    evaluator = PeriodicNmtoBasisEvaluator(
        direct_lattice=problem.lattice,
        site_fractional=problem.fractional_positions,
        muffin_tin_radii=problem.muffin_tin_radii,
        channels=channels,
        energies=energies,
        interstitial_energies=energies - constant,
        k_cartesian=np.stack([geometry.k for geometry in geometries]),
        k_weights=weights,
        results=_periodic_nmto_results(periodic, energies, jets, None),
        periodic_samples=periodic,
        radial_samples=radials,
        symmetry=None,  # No density update in a frozen-band replay.
    )
    exported = potential.export_interstitial()
    reciprocal = 2 * np.pi * np.linalg.inv(problem.lattice).T
    lengths = np.linalg.norm(exported["g_vectors"] @ reciprocal, axis=1)
    print(f"Q2: V_0={constant!r} Ha, USW cutoff={settings.reciprocal_cutoff} bohr^-1")
    print("Irreducible k points:", problem.k_mesh_reduction.irreducible_points)
    bands = np.empty((2, 3, 3, 8))  # projection, cutoff, k, four valence + four conduction
    for row, key in enumerate(("raw_components", "components")):
        for column, cutoff in enumerate(FIELD_CUTOFFS):
            # Keep the finest vectors (hence the same quadrature). Only this
            # comparison substitutes masked coefficients into the raw FFT slot.
            if key == "raw_components" and cutoff == FIELD_CUTOFFS[-1]:
                samples = raw_reference
            else:
                spectrum = exported[key].copy()
                spectrum[:, lengths > cutoff] = 0
                samples = sample_potential_fields(
                    problem.lattice, problem.fractional_positions, problem.muffin_tin_radii,
                    channels, {**exported, "raw_components": spectrum},
                    settings.matrix_angular_order,
                )
            levels = _bands(evaluator, samples, constant)
            if levels.shape != (3, 8) or not np.isfinite(levels).all():
                raise ValueError(f"invalid diamond band window for {key} at {cutoff}: {levels}")
            bands[row, column] = levels
            print(f"{key} G={cutoff:g}, {np.count_nonzero(lengths <= cutoff)} modes, Ha:")
            print(np.array2string(levels, precision=16))
    return bands


def _peak(label: str, difference: np.ndarray) -> float:
    absolute = np.abs(difference) * MEV_PER_HARTREE
    k, band = np.unravel_index(absolute.argmax(), absolute.shape)
    print(f"{label}: {absolute[k, band]:.12g} meV (k={k}, band={band + 1})")
    return float(absolute[k, band])


def main() -> None:
    print("G-FPNMTO-I1v2, class A. Q1: |V_0 - C| <= 1e-14 Ha.")
    print("Q2: diamond field cutoffs (G_1, G_2, G_ref) in bohr^-1:", FIELD_CUTOFFS)
    print("Max over all k and 4+4 bands, errors against each spectrum's own G_ref:")
    print("raw(G_1) error <= 0.5 * masked(G_1) error; raw(G_2) error <= 0.5 meV.")
    print("Raw vs masked at G_ref is record only: criterion 3 withdrawn by user")
    print("decision of 2026-12-20 (harness evt-0101). No energy alignment.")
    if not _constant_field_error() <= 1e-14:
        raise SystemExit("DIGIT / FAIL: Q1")
    with TemporaryDirectory() as directory:
        raw, masked = _diamond_bands(diamond_input("spherical-mt", Path(directory)))
    raw_1 = _peak("raw G_1 error", raw[0] - raw[2])
    masked_1 = _peak("masked G_1 error", masked[0] - masked[2])
    raw_2 = _peak("raw G_2 error", raw[1] - raw[2])
    _peak("masked G_2 error (record only)", masked[1] - masked[2])
    _peak("raw vs masked at G_ref (record only)", raw[2] - masked[2])
    if not (raw_1 <= 0.5 * masked_1 and raw_2 <= 0.5):
        raise SystemExit("DIGIT / FAIL: Q2")
    print("DIGIT / PASS: pymuffintin Q1 and Q2")


if __name__ == "__main__":
    main()
