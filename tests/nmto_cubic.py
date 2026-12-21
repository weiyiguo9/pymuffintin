"""Reusable direct-Python input for cubic-diamond NMTO checks."""

import numpy as np

from pymuffintin.mto import NmtoScfInput, NmtoScfSettings
from pymuffintin.mto.periodic import UswSplit


def cubic_diamond_input(
    *, usw_split: UswSplit = "reference", rehearsal: bool = False,
) -> NmtoScfInput:
    """Build the eight-C input or a separate two-C cubic rehearsal pair."""
    import libmuffintin as mt

    lattice = np.eye(3) * 6.740879853675
    fcc = np.array([[0., 0., 0.], [0., .5, .5], [.5, 0., .5], [.5, .5, 0.]])
    if rehearsal:
        fcc = fcc[:1]
    positions = np.concatenate((fcc, fcc + .25))
    count = len(positions)
    ids = [f"C-{i + 1}" for i in range(count)]
    hard = np.full(count, 1.4)
    increment = np.log(1.25) / 16
    mesh = (1.4 * np.exp(-704 * increment), increment, 705)
    equations = ["schroedinger"] * count
    structure = mt.Structure(
        lattice=lattice.tolist(), site_ids=ids, atomic_numbers=[6] * count,
        fractional_positions=positions.tolist(), radial_equations=equations,
        radial_meshes=[mesh] * count, linearization_energies=[[(0, -.3), (1, .1)]] * count,
    )
    layout = mt.RegionalFieldLayout.from_g_cutoff(structure, g_cutoff=4., muffin_tin_l_max=2)
    controls = mt.FreeAtomControls(
        mesh_first=1e-6, mesh_log_increment=.01, mesh_point_count=1683,
        mixing=.3, potential_tolerance=2e-5, tail_tolerance=1e-7,
        max_iterations=120, angular_points=50,
    )
    start = mt.materialize_atomic_start(
        structure, layout, xc="lda-pw92", free_atom_controls=controls
    )
    density = mt.CheckpointPhysics(start.checkpoint).restart_density()
    core = mt.CoreStation([
        mt.CoreSite(i, name, [mt.CoreState(1, -1, 2.)]) for i, name in enumerate(ids)
    ])
    settings = NmtoScfSettings(
        electron_count=6. * count, energy_mesh=(-.35, .25, .85),
        k_mesh=(2, 1, 1) if rehearsal else (2, 2, 2),
        k_shift=(.5, 0., 0.) if rehearsal else (.5, .5, .5), l_max=1, temperature=.02,
        reciprocal_cutoff=9., lattice_sum_radius=12., reference_energy=-1., usw_split=usw_split,
        mixing_kind="linear", mixing_history=None, matrix_angular_order=4, xc_angular_order=17,
        full_potential="regional-fft", reference_potential="omt", potential_radius_scale=1.25,
    )
    return NmtoScfInput.from_python(
        native=mt, structure=structure, field_layout=layout, initial_density=density,
        core_station=core, lattice=lattice, site_ids=ids, atomic_numbers=[6] * count,
        fractional_positions=positions, muffin_tin_radii=hard, potential_sphere_radii=hard * 1.25,
        g_vectors=density.export_interstitial()["g_vectors"], density_l_max=2,
        radial_equations=equations, settings=settings,
    )
