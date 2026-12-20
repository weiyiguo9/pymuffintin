"""MPI-owned potential, core, and radial block scheduling for NMTO SCF."""

from __future__ import annotations

from contextlib import nullcontext
from time import perf_counter
from typing import Mapping, Sequence

import numpy as np

from ..contracts import FloatArray
from ._radial_spline import endpoint_derivatives, radial_ode_derivatives
from .density import ScalarRadialSamples
from .full_potential import PotentialSamples, sample_potential_fields
from .kink import BoundaryJets
from .omt import OmtShellReference, fit_omt_shells
from .parallel import NmtoParallel, PhaseTiming, record_duration, timed_phase
from .shell import continuation_jets, exponential_mesh, exponential_mesh_count, free_continuation
from .usw import RealHarmonic


_MT_RADIAL_BLOCK_SIZE = 32
_INTERSTITIAL_BLOCK_SIZE = 256


def _fixed_blocks(count: int, size: int) -> list[tuple[int, int]]:
    return [(start, min(start + size, count)) for start in range(0, count, size)]


def build_nmto_potential(
    native: object,
    density: object | None,
    xc: str,
    *,
    angular_order: int | None = None,
    parallel: NmtoParallel | None = None,
    timing: PhaseTiming | None = None,
) -> object | None:
    """Build one potential, distributing scalar XC blocks when MPI is active."""

    if parallel is None:
        started = perf_counter()
        potential = native.build_regional_potential(
            density, xc=xc, angular_order=angular_order
        )
        record_duration(timing, "potential", perf_counter() - started, parallel)
        return potential

    root = parallel.rank == 0
    prepared = None
    exported = None
    started = perf_counter()
    with parallel.local_stage():
        if root:
            prepared = native.prepare_scf_potential_blocks(
                density, xc, angular_order=angular_order
            )
            exported = prepared.export_xc_inputs()
    scalars = parallel.comm.bcast(
        None
        if not root
        else {
            "functional": exported["functional"],
            "angular_basis": exported["angular_basis"],
            "angular_order": exported["angular_order"],
            "output_l_max": exported["output_l_max"],
            "output_lm_count": exported["output_lm_count"],
            "is_point_weight": exported["is_point_weight"],
        },
        root=0,
    )
    arrays = {
        name: parallel.broadcast_array(exported[name] if root else None)
        for name in (
            "mt_components",
            "mt_input_l_max",
            "mt_site_sample_offsets",
            "mt_radial_offsets",
            "mt_mesh_radii",
            "is_density_derivatives",
            "is_theta",
        )
    }
    record_duration(timing, "potential.prepare", perf_counter() - started, parallel)
    native_timings = prepared.timings() if root else None
    for phase, key in (
        ("potential.hartree", "hartree"),
        ("potential.xc_prepare", "xc_prepare"),
        ("potential.fft_plan", "fft_plan"),
    ):
        record_duration(
            timing,
            phase,
            None if not root else native_timings[key],
            parallel,
        )

    total_radial = len(arrays["mt_mesh_radii"])
    nlm = int(scalars["output_lm_count"])
    mt_potential = parallel.shared_array(
        (total_radial, 4, nlm), np.complex128
    )
    mt_integrands = parallel.shared_array((total_radial, 2), np.float64)
    mt_tasks = []
    radial_offsets = arrays["mt_radial_offsets"]
    for site in range(len(radial_offsets) - 1):
        global_site_start = int(radial_offsets[site])
        radial_count = int(radial_offsets[site + 1]) - global_site_start
        mt_tasks.extend(
            (
                site,
                local_start,
                local_stop,
                global_site_start + local_start,
                global_site_start + local_stop,
            )
            for local_start, local_stop in _fixed_blocks(
                radial_count, _MT_RADIAL_BLOCK_SIZE
            )
        )
    started = perf_counter()
    with parallel.local_stage():
        for task_index in parallel.indices(len(mt_tasks)):
            site, local_start, _, global_start, global_stop = mt_tasks[task_index]
            input_l_max = int(arrays["mt_input_l_max"][site])
            sample_start = int(arrays["mt_site_sample_offsets"][site])
            sample_stop = int(arrays["mt_site_sample_offsets"][site + 1])
            site_radial_start = int(radial_offsets[site])
            site_radial_stop = int(radial_offsets[site + 1])
            radii = arrays["mt_mesh_radii"][site_radial_start:site_radial_stop]
            charge_channels = arrays["mt_components"][0, sample_start:sample_stop].reshape(
                (input_l_max + 1) ** 2, len(radii)
            )
            native.evaluate_muffin_tin_xc_block(
                scalars["functional"],
                scalars["angular_basis"],
                radii,
                charge_channels,
                input_l_max,
                scalars["output_l_max"],
                scalars["angular_order"],
                local_start,
                mt_potential[global_start:global_stop],
                mt_integrands[global_start:global_stop],
            )
    mt_spans = [(task[3], task[4]) for task in mt_tasks]
    parallel.publish_blocks(mt_potential, mt_spans)
    parallel.publish_blocks(mt_integrands, mt_spans)
    record_duration(timing, "potential.mt_xc", perf_counter() - started, parallel)

    point_count = len(arrays["is_theta"])
    is_potential = parallel.shared_array((point_count, 4), np.float64)
    is_integrands = parallel.shared_array((point_count, 2), np.float64)
    is_blocks = _fixed_blocks(point_count, _INTERSTITIAL_BLOCK_SIZE)
    started = perf_counter()
    with parallel.local_stage():
        for block_index in parallel.indices(len(is_blocks)):
            start, stop = is_blocks[block_index]
            native.evaluate_interstitial_xc_block(
                scalars["functional"],
                arrays["is_density_derivatives"],
                arrays["is_theta"],
                scalars["is_point_weight"],
                start,
                is_potential[start:stop],
                is_integrands[start:stop],
            )
    parallel.publish_blocks(is_potential, is_blocks)
    parallel.publish_blocks(is_integrands, is_blocks)
    record_duration(timing, "potential.interstitial_xc", perf_counter() - started, parallel)

    started = perf_counter()
    potential = None
    with parallel.local_stage():
        if root:
            potential = native.assemble_scf_potential_blocks(
                prepared,
                mt_potential,
                mt_integrands,
                is_potential,
                is_integrands,
            )
    record_duration(timing, "potential.assemble", perf_counter() - started, parallel)
    native_timings = prepared.timings() if root else None
    for phase, key in (
        ("potential.fft_transforms", "fft_transforms"),
        ("potential.xc_assemble", "xc_assemble"),
    ):
        record_duration(
            timing,
            phase,
            None if not root else native_timings[key],
            parallel,
        )
    return potential


def solve_nmto_core(
    native: object,
    core_station: object,
    potential: object | None,
    *,
    parallel: NmtoParallel | None = None,
    timing: PhaseTiming | None = None,
) -> object | None:
    """Solve requested core states, returning an assembled result on root."""

    if parallel is None:
        started = perf_counter()
        core = core_station.solve(potential)
        record_duration(timing, "core", perf_counter() - started, parallel)
        return core

    root = parallel.rank == 0
    plan = None
    exported = None
    started = perf_counter()
    with parallel.local_stage():
        if root:
            plan = native.prepare_core_radial_blocks(core_station, potential)
            exported = plan.export()
    speed_of_light = parallel.comm.bcast(
        exported["speed_of_light"] if root else None, root=0
    )
    tasks = parallel.comm.bcast(exported["tasks"] if root else None, root=0)
    arrays = {
        name: parallel.broadcast_array(exported[name] if root else None)
        for name in (
            "site_offsets",
            "mesh_first",
            "mesh_increment",
            "nuclear_charges",
            "muffin_tin_radii",
            "potential_values",
            "task_radial_offsets",
        )
    }
    record_duration(timing, "core.prepare", perf_counter() - started, parallel)

    task_count = len(tasks)
    if task_count == 0:
        started = perf_counter()
        record_duration(timing, "core.solve", perf_counter() - started, parallel)
        core = None
        started = perf_counter()
        with parallel.local_stage():
            if root:
                empty = np.empty(0, dtype=np.float64)
                core = plan.assemble(
                    empty,
                    empty,
                    empty,
                    empty,
                    empty,
                    empty,
                    np.empty((0, 2), dtype=np.float64),
                )
        record_duration(timing, "core.assemble", perf_counter() - started, parallel)
        return core
    radial_count = int(arrays["task_radial_offsets"][-1]) if task_count else 0
    large = parallel.shared_array((radial_count,), np.float64)
    small = parallel.shared_array((radial_count,), np.float64)
    scalars = parallel.shared_array((task_count, 6), np.float64)
    task_rows = [(task, task + 1) for task in range(task_count)]
    radial_spans = [
        (
            int(arrays["task_radial_offsets"][task]),
            int(arrays["task_radial_offsets"][task + 1]),
        )
        for task in range(task_count)
    ]
    started = perf_counter()
    with parallel.local_stage():
        for task in parallel.indices(task_count):
            site, _, n, kappa = map(int, tasks[task])
            site_start = int(arrays["site_offsets"][site])
            site_stop = int(arrays["site_offsets"][site + 1])
            radial_start, radial_stop = radial_spans[task]
            native.solve_core_radial_block(
                arrays["potential_values"][site_start:site_stop],
                arrays["mesh_first"][site],
                arrays["mesh_increment"][site],
                n,
                kappa,
                arrays["nuclear_charges"][site],
                arrays["muffin_tin_radii"][site],
                large[radial_start:radial_stop],
                small[radial_start:radial_stop],
                scalars[task],
                speed_of_light,
            )
    parallel.publish_blocks(scalars, task_rows)
    parallel.publish_blocks(large, radial_spans)
    parallel.publish_blocks(small, radial_spans)
    record_duration(timing, "core.solve", perf_counter() - started, parallel)

    started = perf_counter()
    core = None
    with parallel.local_stage():
        if root:
            core = plan.assemble(
                scalars[:, 0],
                large,
                small,
                scalars[:, 1],
                scalars[:, 2],
                scalars[:, 3],
                scalars[:, 4:6],
            )
    record_duration(timing, "core.assemble", perf_counter() - started, parallel)
    return core


def interstitial_reference_constant(
    exported: Mapping[str, object], lattice: FloatArray, hard_radii: FloatArray
) -> float:
    """Average V over the interstitial, excluding its continuation inside spheres."""
    vectors = np.asarray(exported["g_vectors"])
    zero = np.flatnonzero(np.all(vectors == 0, axis=1))
    if len(zero) != 1:
        raise ValueError("current potential must contain exactly one interstitial G=0")
    volume = abs(np.linalg.det(lattice))
    theta_zero = 1.0 - (4.0 * np.pi / 3.0) * np.sum(hard_radii**3) / volume
    masked_zero = np.asarray(exported["components"])[0, zero[0]].real
    return float(masked_zero / theta_zero)


def fit_omt_radial_wells(
    lattice: FloatArray,
    hard_radii: FloatArray,
    potential_radii: FloatArray,
    increments: FloatArray,
    samples: PotentialSamples,
) -> tuple[OmtShellReference, list[FloatArray], list[FloatArray]]:
    """Fit the tails to sampled fields and extend the pinned radial potentials."""
    meshes = []
    knots = []
    for site, radii in enumerate(samples.radii):
        first, increment = float(radii[0]), float(increments[site])
        count = len(radii)
        hard, outer = float(hard_radii[site]), float(potential_radii[site])
        extended = exponential_mesh_count(first, increment, outer) if outer > hard else count
        if extended < count:
            raise ValueError("potential sphere radius lies inside the native mesh")
        mesh = exponential_mesh(first, increment, extended)
        if abs(mesh[count - 1] - hard) > 1.0e-8 * max(1.0, hard):
            raise ValueError(
                f"site {site}: native mesh radius {mesh[count - 1]!r} differs from "
                f"the hard-sphere radius {hard!r}"
            )
        meshes.append(mesh)
        knots.append(mesh[count - 1 :])

    sites = range(len(meshes))
    reference = fit_omt_shells(
        lattice=lattice,
        centers=samples.site_centers,
        hard_radii=hard_radii,
        potential_radii=potential_radii,
        shell_knots=knots,
        hard_sphere_jets=np.array([
            [values[-1], *endpoint_derivatives(radii, values, right=True)]
            for radii, values in zip(samples.radii, samples.spherical, strict=True)
        ]),
        interstitial_points=samples.interstitial_points,
        interstitial_values=samples.interstitial_values,
        interstitial_weights=np.full(len(samples.interstitial_values), samples.volume_weight),
        sphere_points=np.concatenate([samples.sphere_points(site) for site in sites]),
        sphere_residuals=np.concatenate([
            (samples.full_potential[site] - samples.spherical[site][:, None]).reshape(-1)
            for site in sites
        ]),
        sphere_weights=np.concatenate([samples.sphere_weights(site) for site in sites]),
    )
    wells = [
        np.concatenate((
            interior,
            reference.constant + reference.shell_potential(site, knots[site][1:]),
        ))
        for site, interior in enumerate(samples.spherical)
    ]
    return reference, meshes, wells


def solve_nmto_radials(
    native: object,
    radial_equations: Sequence[str],
    energy_mesh: Sequence[float],
    channels: tuple[RealHarmonic, ...],
    hard_radii: FloatArray,
    meshes: Sequence[FloatArray],
    increments: FloatArray,
    wells: Sequence[FloatArray],
    *,
    reference: OmtShellReference | None = None,
    parallel: NmtoParallel | None = None,
    timing: PhaseTiming | None = None,
) -> tuple[dict[tuple[int, int], ScalarRadialSamples], BoundaryJets]:
    """Solve array-valued wells once per (site, l, energy), without regional objects.

    Each task writes one row of seven native boundary data and one contiguous
    radial span. Only the OMT reference continues the solution back to the
    hard sphere, including its nonrelativistic flux match on shell-less sites.
    """
    energies = np.asarray(energy_mesh, dtype=np.float64)
    angular_momenta = sorted({channel.l for channel in channels})
    pairs = [(site, l) for site in range(len(meshes)) for l in angular_momenta]
    counts = np.repeat([len(meshes[site]) for site, _ in pairs], len(energies))
    offsets = np.cumsum(np.r_[0, counts])
    task_count = len(counts)
    allocate = np.empty if parallel is None else parallel.shared_array
    large = allocate((offsets[-1],), np.float64)
    small = allocate((offsets[-1],), np.float64)
    inverse_mass = allocate((offsets[-1],), np.float64)
    boundary = allocate((task_count, 7), np.float64)

    with timed_phase("radial.solve", timing, parallel):
        owned = range(task_count) if parallel is None else parallel.indices(task_count)
        with nullcontext() if parallel is None else parallel.local_stage():
            for task in owned:
                pair, node = divmod(task, len(energies))
                site, l = pairs[pair]
                span = slice(offsets[task], offsets[task + 1])
                native.solve_scalar_radial_block(
                    wells[site], meshes[site][0], increments[site], site,
                    radial_equations[site], l, energies[node],
                    large[span], small[span], inverse_mass[span], boundary[task],
                )
        if parallel is not None:
            spans = list(zip(offsets[:-1], offsets[1:], strict=True))
            for array in (large, small, inverse_mass):
                parallel.publish_blocks(array, spans)
            parallel.publish(boundary)

    radials = {}
    by_site_l = {}
    continuations = {}
    if reference is not None:
        hard_indices = [
            exponential_mesh_count(mesh[0], increments[site], hard_radii[site]) - 1
            for site, mesh in enumerate(meshes)
        ]
    outer_slopes = [
        0.0 if reference is not None and reference.has_shell(site)
        else endpoint_derivatives(mesh, wells[site], right=True)[0]
        for site, mesh in enumerate(meshes)
    ]
    for pair, (site, l) in enumerate(pairs):
        start = pair * len(energies)
        stop = start + len(energies)
        span = slice(offsets[start], offsets[stop])
        data = boundary[start:stop]
        mesh = meshes[site]
        free = None
        if reference is not None:
            free = free_continuation(
                l, energies - reference.constant, float(hard_radii[site]),
                float(reference.potential_radii[site]), mesh[hard_indices[site] :], data[:, :6],
            )
            continuations[site, l] = free
        else:
            by_site_l[site, l] = data[:, :6]
        shape = (len(energies), len(mesh))
        radials[site, l] = ScalarRadialSamples(
            mesh_radii=mesh,
            large=large[span].reshape(shape),
            small=small[span].reshape(shape),
            boundary_values=data[:, 0] if free is None else free.boundary_values,
            inverse_mass=inverse_mass[span].reshape(shape),
            inverse_speed_of_light=float(data[0, 6]),
            outer_derivatives=radial_ode_derivatives(
                l, mesh[-1], energies, wells[site][-1], outer_slopes[site], data
            ),
            continuation=free,
        )

    columns = [(site, channel.l) for site in range(len(meshes)) for channel in channels]
    if reference is not None:
        jets = continuation_jets([continuations[key] for key in columns])
    else:
        rows = np.stack([by_site_l[key] for key in columns], axis=1)
        jets = BoundaryJets(
            kink_radii=np.repeat(hard_radii, len(channels)),
            values=rows[:, :, 0],
            radial_derivatives=rows[:, :, 1],
            energy_derivatives=rows[:, :, 2],
            energy_radial_derivatives=rows[:, :, 3],
            inverse_masses=rows[:, :, 4],
            energy_inverse_masses=rows[:, :, 5],
        )
    return radials, jets


def sample_nmto_radials(
    native: object,
    potential: object | None,
    radial_equations: Sequence[str],
    energy_mesh: Sequence[float],
    channels: tuple[RealHarmonic, ...],
    lattice: FloatArray,
    site_fractional: FloatArray,
    hard_radii: FloatArray,
    angular_order: int,
    *,
    omt_radii: FloatArray | None = None,
    parallel: NmtoParallel | None = None,
    timing: PhaseTiming | None = None,
) -> tuple[
    OmtShellReference | None,
    dict[tuple[int, int], ScalarRadialSamples],
    BoundaryJets,
    float,
    PotentialSamples | None,
]:
    """Sample the regional potential once on root and distribute only radial arrays.

    Passing OMT radii requests a fit even when all coincide with hard radii.
    The full quadrature stays on root until matrix assembly.
    """
    root = parallel is None or parallel.rank == 0
    samples = reference = None
    metadata = packed = None
    phase = "radial.prepare" if omt_radii is None else "radial.reference"
    with timed_phase(phase, timing, parallel):
        with nullcontext() if parallel is None else parallel.local_stage():
            if root:
                exported = potential.export_interstitial()
                samples = sample_potential_fields(
                    lattice, site_fractional, hard_radii, channels, exported, angular_order
                )
                increments = np.asarray(exported["mt_mesh_increment"], dtype=np.float64)
                if omt_radii is None:
                    constant = interstitial_reference_constant(exported, lattice, hard_radii)
                    meshes = samples.radii
                    wells = samples.spherical
                else:
                    reference, meshes, wells = fit_omt_radial_wells(
                        lattice, hard_radii, omt_radii, increments, samples
                    )
                    constant = reference.constant
                if parallel is not None:
                    splits = np.cumsum([len(mesh) for mesh in meshes])[:-1]
                    metadata = (reference, constant, increments, splits)
                    packed = np.stack((np.concatenate(meshes), np.concatenate(wells)))
        if parallel is not None:
            reference, constant, increments, splits = parallel.comm.bcast(metadata, root=0)
            radii, values = parallel.broadcast_array(packed)
            meshes = np.split(radii, splits)
            wells = np.split(values, splits)

    radials, jets = solve_nmto_radials(
        native, radial_equations, energy_mesh, channels, hard_radii, meshes, increments, wells,
        reference=reference, parallel=parallel, timing=timing,
    )
    return reference, radials, jets, constant, samples
