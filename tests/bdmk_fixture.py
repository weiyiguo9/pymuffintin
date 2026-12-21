"""Freeze or load the first corrected regional-fft solve of cubic OMT diamond.

The octree projection is unaccepted. G-BDMK-1v2 failed on the earlier
fixture, which predates the continuous OMT fit: the next partition
required 8,352 leaves against a budget of 4,096. The gate has not been
rerun on the current fixture.
"""

from dataclasses import fields
from hashlib import sha256
from pathlib import Path

import numpy as np

from pymuffintin.mto import (
    FreeContinuation, LowdinResult, NmtoResult, PeriodicNmtoBasisEvaluator, RealHarmonic,
    exponential_mesh,
)
from pymuffintin.mto.density import ScalarRadialSamples
from pymuffintin.mto.periodic import PeriodicUswGeometry, UswSplit
from pymuffintin.symmetry import SymmetryDataset


ARCHIVE = Path(__file__).parent / "data" / "bdmk" / "diamond.npz"
UNTAGGED_CONTROL_SHA256 = "f6db3d7500b6e884275b2227bbbf02662ef8b5c28f559b08d900b00a0c306631"
EVALUATOR_ARRAYS = (
    "direct_lattice", "site_fractional", "muffin_tin_radii", "potential_sphere_radii",
    "energies", "interstitial_energies", "k_cartesian", "k_weights", "symmetry_operation_indices",
)


def load_diamond() -> tuple[PeriodicNmtoBasisEvaluator, np.ndarray]:
    """The original control predates split tags; only its known digest identifies it."""
    legacy = sha256(ARCHIVE.read_bytes()).hexdigest() == UNTAGGED_CONTROL_SHA256
    return _load_archive(ARCHIVE, "reference", legacy=legacy)


def load_first_moment(path: Path) -> tuple[PeriodicNmtoBasisEvaluator, np.ndarray]:
    """Require an explicitly tagged candidate, never the frozen control."""
    if path.resolve() == ARCHIVE.resolve():
        raise ValueError("the control archive is not a first-moment candidate")
    return _load_archive(path, "first-moment", legacy=False)


def _load_archive(
    archive: Path, split: UswSplit, *, legacy: bool
) -> tuple[PeriodicNmtoBasisEvaluator, np.ndarray]:
    """Rebuild only the matching free envelopes. No native potential or band solve."""
    with np.load(archive, allow_pickle=False) as data:
        if not legacy and ("usw_split" not in data or data["usw_split"].item() != split):
            raise ValueError(f"{archive}: expected usw_split={split!r}")

        def unpack(prefix, cls):
            result = {}
            for item in fields(cls):
                key = prefix + item.name
                if item.init and key in data:
                    value = data[key]
                    result[item.name] = value.item() if value.ndim == 0 else value
            return result

        arrays = {key: data[key] for key in EVALUATOR_ARRAYS}
        channels = tuple(RealHarmonic(l, m) for l, m in data["channels"].tolist())
        radials = {}
        for site, l in data["radial_keys"].tolist():
            prefix = f"radial.{site}.{l}."
            radials[site, l] = ScalarRadialSamples(
                **unpack(prefix, ScalarRadialSamples),
                outer_derivatives=data[prefix + "outer_derivatives"],
                continuation=FreeContinuation(**unpack(prefix + "continuation.", FreeContinuation)),
            )
        samples = []
        results = []
        for i, k in enumerate(arrays["k_cartesian"]):
            geometry = PeriodicUswGeometry(
                lattice=arrays["direct_lattice"],
                sites=arrays["site_fractional"] @ arrays["direct_lattice"],
                radii=arrays["muffin_tin_radii"], channels=channels, k=k,
                g_cutoff=data["g_cutoff"].item(), reference_energy=data["reference_energy"].item(),
                lattice_radius=data["lattice_radius"].item(), usw_split=split,
            )
            samples.append(tuple(geometry.sample(float(e)) for e in arrays["interstitial_energies"]))
            lowdin = LowdinResult(**unpack(f"lowdin.{i}.", LowdinResult))
            results.append(NmtoResult(**unpack(f"result.{i}.", NmtoResult), lowdin=lowdin))
        evaluator = PeriodicNmtoBasisEvaluator(
            **arrays, channels=channels, results=tuple(results), radial_samples=radials,
            periodic_samples=tuple(samples), symmetry=SymmetryDataset(**unpack("sym.", SymmetryDataset)),
        )
        return evaluator, data["density_matrices"]


def _solve_carbon_cores(problem, potential):
    """Keep the full 1s profiles from the same blocks used to assemble the SCF core."""
    plan = problem.native.prepare_core_radial_blocks(problem.core_station, potential)
    data = plan.export()
    # One occupied shell per site, all on the same extended carbon mesh.
    radii = np.stack([
        exponential_mesh(first, increment, count)
        for first, increment, count in zip(
            data["mesh_first"], data["mesh_increment"], data["mesh_count"], strict=True
        )
    ])
    p, q = np.empty_like(radii), np.empty_like(radii)
    scalars = np.empty((len(radii), 6))
    for site, _, n, kappa in data["tasks"]:
        start, stop = data["site_offsets"][site:site + 2]
        problem.native.solve_core_radial_block(
            data["potential_values"][start:stop], data["mesh_first"][site],
            data["mesh_increment"][site], n, kappa, data["nuclear_charges"][site],
            data["muffin_tin_radii"][site], p[site], q[site], scalars[site],
            data["speed_of_light"],
        )
    core = plan.assemble(
        scalars[:, 0], p.ravel(), q.ravel(), scalars[:, 1], scalars[:, 2],
        scalars[:, 3], scalars[:, 4:6],
    )
    occupations = np.asarray(core.requested_charges())[:, None]
    return core, radii, occupations * (p**2 + q**2) / (4 * np.pi * radii**2)


def freeze(
    archive: Path = ARCHIVE, *, usw_split: UswSplit = "reference", rehearsal: bool = False,
) -> None:
    from unittest.mock import patch

    from nmto_cubic import cubic_diamond_input
    from pymuffintin.mto import potential as radial_solver, scf
    from pymuffintin.mto.omt import SHELL_FREE_MODES

    if (usw_split != "reference" or rehearsal) and archive.resolve() == ARCHIVE.resolve():
        raise ValueError("a candidate or rehearsal requires a separate diamond archive")
    problem = cubic_diamond_input(usw_split=usw_split, rehearsal=rehearsal)
    geometries, weights, tables = scf._prepare_periodic_basis(problem, None)
    potential = scf.build_nmto_potential(
        problem.native, problem.initial_density, problem.settings.xc,
        angular_order=problem.settings.xc_angular_order,
    )
    core, core_radii, core_density = _solve_carbon_cores(problem, potential)

    # An InitVar is neither retained on the instance nor listed by fields().
    outer = {}

    def capture_radial(**kwargs):
        radial = ScalarRadialSamples(**kwargs)
        outer[id(radial)] = kwargs["outer_derivatives"]
        return radial

    # Retain the actual pre-normalization regional object as well as its
    # input matrices, so the normalized valence can be integrated without core.
    assemble = scf.assemble_nmto_regional_density
    valence = None

    def capture_density(*args, **kwargs):
        nonlocal valence
        valence = assemble(*args, **kwargs)
        return valence

    with (
        patch.object(radial_solver, "ScalarRadialSamples", capture_radial),
        patch.object(scf, "assemble_nmto_regional_density", side_effect=capture_density) as density,
    ):
        step = scf._solve_nmto_iteration(
            problem, potential, core, geometries=geometries, k_weights=weights,
            symmetry_tables=tables, timing=lambda phase, t: print(phase, t),
        )
    evaluator, matrices = density.call_args.args[3:5]
    normalized = valence.add_scaled(step.valence_normalization - 1.0, valence)
    arrays = {key: getattr(evaluator, key) for key in EVALUATOR_ARRAYS}
    arrays.update(
        channels=[(c.l, c.m) for c in evaluator.channels],
        g_cutoff=geometries[0].g_cutoff, reference_energy=geometries[0].reference_energy,
        usw_split=usw_split, geometry_split=geometries[0].usw_split,
        recipe_split=scf.recipe_annotations(problem)["nmto.recipe.usw_split"],
        rehearsal=rehearsal, g_vectors=problem.g_vectors, density_l_max=problem.density_l_max,
        k_mesh=problem.settings.k_mesh, k_shift=problem.settings.k_shift,
        reference_constant=step.reference_constant, reference_rms=step.reference_rms,
        chemical_potential=step.occupations.chemical_potential,
        occupied_count=step.occupations.electron_count, core_count=sum(core.requested_charges()),
        represented_count=step.represented_electrons, normalization=step.valence_normalization,
        normalized_count=normalized.electron_count(),
        correction_antihermitian_norms=step.correction_antihermitian_norms,
        lattice_radius=geometries[0].lattice_radius, density_matrices=matrices,
        radial_keys=list(evaluator.radial_samples), atomic_numbers=problem.atomic_numbers,
        eigenvalues=step.bands.energies, occupations=step.occupations.values,
        core_radii=core_radii, core_density=core_density,
    )

    def pack(prefix, instance):
        for item in fields(instance):
            if item.init and item.name not in ("lowdin", "continuation"):
                arrays[prefix + item.name] = getattr(instance, item.name)

    pack("sym.", evaluator.symmetry)
    for i, result in enumerate(evaluator.results):
        pack(f"result.{i}.", result)
        pack(f"lowdin.{i}.", result.lowdin)
    for (site, l), radial in evaluator.radial_samples.items():
        prefix = f"radial.{site}.{l}."
        pack(prefix, radial)
        arrays[prefix + "outer_derivatives"] = outer[id(radial)]
        pack(prefix + "continuation.", radial.continuation)

    points = np.array([[.21, .13, .11], [1.5, .1, .2], [3.1, .2, .3]])
    arrays["replay_points"] = points
    arrays["replay_raw_density"] = evaluator.raw_density(points, matrices)
    if rehearsal and usw_split == "reference":
        # Exercise the digest-pinned untagged reader on the development pair.
        del arrays["usw_split"]
    with archive.open("wb" if usw_split == "reference" else "xb") as stream:
        np.savez_compressed(stream, allow_pickle=False, **arrays)
    print("extended core mesh", core_radii.shape, "outer radius", core_radii[0, -1])
    print("N_occ", step.occupations.electron_count, "regional N_rep", step.represented_electrons)
    # The 16 spin-degenerate valence bands, excluding thermal tails.
    occupied = step.bands.energies[:, :2 * len(evaluator.site_fractional)]
    print("occupied band range (Ha)", occupied.min(), occupied.max())
    print("OMT free modes per active shell", SHELL_FREE_MODES)
    print("OMT constant (Ha)", step.reference_constant, "weighted RMS (Ha)", step.reference_rms)
    print("k weights", weights, "operations", len(evaluator.symmetry_operation_indices))
    print(archive, archive.stat().st_size, "bytes")


if __name__ == "__main__":
    freeze()
