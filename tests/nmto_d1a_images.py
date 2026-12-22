"""V3-D1a image diagnostics with the solved matrices held fixed."""

from dataclasses import replace
from itertools import combinations, product
from time import perf_counter

import numpy as np

from nmto_d1a_report import IMAGE_FLAG, IMAGE_RADIUS, Report, make_probes
from nmto_d1a_trace import real_layers
from pymuffintin.mto.electrons import interpolate_nmto_basis
from pymuffintin.mto.periodic import evaluate_energy_nodes
from pymuffintin.mto.periodic_density import PeriodicNmtoBasisEvaluator


def _boundary_probes(sites: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    pairs = []
    for site in sites:
        axes = np.flatnonzero(site == 0.0)
        for count in range(1, len(axes) + 1):
            for selected in combinations(axes, count):
                translated = site.copy()
                translated[list(selected)] = 1.0
                pairs.append((site, translated))
    # The origin comparisons are already included. Compare the remaining
    # equivalent corners as well, without adding any probe coordinates.
    corners = tuple(np.asarray(corner, dtype=float) for corner in product((0, 1), repeat=3))
    pairs.extend(combinations(corners[1:], 2))
    for axis in range(3):
        transverse = [a for a in range(3) if a != axis]
        for uv in product((0.125, 0.375, 0.625, 0.875), repeat=2):
            lower = np.zeros(3)
            lower[transverse] = uv
            upper = lower.copy()
            upper[axis] = 1.0
            pairs.append((lower, upper))
    endpoints, indices = np.unique(np.asarray(pairs).reshape(-1, 3), axis=0, return_inverse=True)
    return endpoints, indices.reshape(-1, 2)


def _symmetry_charts(
    ev: PeriodicNmtoBasisEvaluator, wrapped: np.ndarray, endpoints: np.ndarray,
) -> np.ndarray:
    """Transform wrapped probes and choose each operation's one-sided chart."""
    if ev.symmetry is None:
        return np.concatenate((wrapped, endpoints @ ev.direct_lattice))[None]
    fractional = np.mod(wrapped @ np.linalg.inv(ev.direct_lattice), 1.0)
    # Each approach stays inside the original cell. For the cubic group all
    # rotations are signed permutations, so no transformed approach is tangent.
    inward = np.where(endpoints == 1.0, -1.0, 1.0)
    charts = []
    for operation in ev._symmetry_operations():
        inverse_rotation = np.linalg.inv(ev.symmetry.rotations[operation]).T
        translation = ev.symmetry.translations[operation]
        image = (endpoints - translation) @ inverse_rotation
        limit = np.mod(image, 1.0)
        # Symmetry translations can move a dyadic face by a few ulps.
        # On either side of the integer, use the direction of approach.
        on_face = np.abs(image - np.rint(image)) <= 8 * np.finfo(image.dtype).eps
        limit[on_face] = (inward @ inverse_rotation < 0.0)[on_face]
        chart = np.concatenate((np.mod((fractional - translation) @ inverse_rotation, 1.0),
                                limit))
        charts.append(chart @ ev.direct_lattice)
    return np.asarray(charts)


def _change(report: Report, name: str, tail: np.ndarray, extended: np.ndarray) -> None:
    report.finite(name + "_extended", extended)
    report.finite(name + "_change", tail)
    maximum = np.max(np.abs(tail))
    report.record(name + "_max_abs", maximum)
    report.record(name + "_D", maximum / max(1.0, np.max(np.abs(extended))))
    report.record(name + "_worst_index", np.unravel_index(np.argmax(np.abs(tail)), tail.shape))


def _bloch_defect(
    report: Report, name: str, values: np.ndarray, points: np.ndarray,
    pairs: np.ndarray, phase: np.ndarray,
) -> None:
    reference = phase[:, None] * values[pairs[:, 0]]
    defect = values[pairs[:, 1]] - reference
    _change(report, name, defect, reference)
    pair, column = np.unravel_index(np.argmax(np.abs(defect)), defect.shape)
    report.record(name + "_worst_pair_bohr", points[pairs[pair]])
    report.record(name + "_worst_values", [reference[pair, column], values[pairs[pair, 1], column]])


def _density_change(
    report: Report, name: str, density: np.ndarray, tail: np.ndarray, points: np.ndarray,
) -> float:
    extended = density + tail
    report.finite(name + "_extended", extended)
    report.finite(name + "_change", tail)
    worst = np.argmax(np.abs(tail))
    rms = np.linalg.norm(tail) / np.linalg.norm(extended)
    report.record(name + "_max_abs", abs(tail[worst]))
    report.record(name + "_relative_rms", rms)
    report.record(name + "_worst_point_bohr", points[worst])
    return float(rms)


def _density_mismatch(
    report: Report, name: str, density: np.ndarray, points: np.ndarray,
    pairs: np.ndarray, scale: float,
) -> float:
    defect = density[pairs[:, 1]] - density[pairs[:, 0]]
    report.finite(name, defect)
    worst = np.argmax(np.abs(defect))
    maximum = abs(defect[worst])
    report.record(name + "_max_abs", maximum)
    report.record(name + "_density_scale", scale)
    report.record(name + "_relative", maximum / scale)
    report.record(name + "_worst_pair_bohr", points[pairs[worst]])
    report.record(name + "_worst_values", density[pairs[worst]])
    return float(maximum / scale)


def image_diagnostic(
    ev: PeriodicNmtoBasisEvaluator, matrices: np.ndarray, points: np.ndarray, report: Report,
) -> None:
    start = perf_counter()
    (samples,) = ev.periodic_samples
    (matrix,) = matrices
    (weight,) = ev.k_weights
    geometry = samples[0].geometry
    first_moment = geometry.moment is not None
    extended = replace(geometry, lattice_radius=IMAGE_RADIUS, usw_split="first-moment")
    # Only form analytic traces. Do not sample any new node boundary problem.
    trace_geometry = geometry if first_moment else replace(geometry, usw_split="first-moment")
    for name, short, long in (
        ("image_B_star", trace_geometry.reference_boundary, extended.reference_boundary),
        ("image_B_star_dot", trace_geometry.moment.boundary, extended.moment.boundary),
    ):
        _change(report, name, long - short, long)

    wrapped, home, shifted = make_probes(ev)
    endpoints, boundary = _boundary_probes(ev.site_fractional)
    charts = _symmetry_charts(ev, wrapped, endpoints)
    edge_points = endpoints @ ev.direct_lattice
    raw_points = np.concatenate((points, home, edge_points))
    edge = len(points) + len(home)
    raw_boundary = boundary + edge
    # The supplied check-3 array ends in the three translated site-zero sets.
    site_zero = np.column_stack((
        np.tile(np.arange(len(home)) + len(points), len(shifted)),
        np.arange(len(wrapped), len(points)),
    ))
    shift_vectors = np.broadcast_to(ev.direct_lattice[:, None, :], shifted.shape).reshape(-1, 3)
    wrap_phase = np.exp(1j * (shift_vectors @ geometry.k))
    boundary_phase = np.exp(1j * ((edge_points[boundary[:, 1]] - edge_points[boundary[:, 0]])
                                 @ geometry.k))

    # Preserve each chart exactly but evaluate identical coordinates only once.
    unique, gather = np.unique(np.concatenate((raw_points, charts.reshape(-1, 3))),
                               axis=0, return_inverse=True)
    gather = gather.reshape(-1)
    raw = gather[:len(raw_points)]
    sym = gather[len(raw_points):].reshape(charts.shape[:2])
    added_translations = extended.translations[
        np.linalg.norm(extended.translations, axis=1) > geometry.lattice_radius
    ]
    layers = real_layers(unique, geometry)
    # Evaluate the difference as the explicit added images, not the
    # subtraction of two nearly equal large layers.
    tail = real_layers(unique, geometry, added_translations)
    report.record("image_unique_points", len(unique))
    report.record("image_boundary_pairs", len(boundary))
    report.record("image_translation_counts", [len(geometry.translations), len(extended.translations)])

    base_nodes = evaluate_energy_nodes(
        samples, raw_points, reference_values=layers[:, raw] if first_moment else layers[0, raw],
    )
    node_tail = []

    def report_layer(name: str, base: np.ndarray, difference: np.ndarray) -> None:
        full = base + difference
        _change(report, "image_" + name, difference, full)
        for radius, values in ((12, base), (36, full)):
            prefix = f"image_{radius}_{name}"
            _bloch_defect(report, prefix + "_site_zero", values, raw_points, site_zero, wrap_phase)
            _bloch_defect(report, prefix + "_boundary", values, raw_points, raw_boundary,
                          boundary_phase)

    report_layer("W_star", layers[0, raw], tail[0, raw])
    report_layer("W_star_dot", layers[1, raw], tail[1, raw])
    for node, sample in enumerate(samples):
        delta = sample.energy - geometry.reference_energy
        real = layers[0] + delta * layers[1] if first_moment else layers[0]
        change = tail[0] + delta * tail[1] if first_moment else tail[0]
        _change(report, f"image_node_{node}_real", change[raw], (real + change)[raw])
        node_tail.append(change @ sample.boundary_inverse)
        report_layer(f"node_{node}_orbital", base_nodes[node], node_tail[-1][raw])

    large, small = ev.basis_values(unique, 0, reference_values=layers if first_moment else layers[0])
    delta_large = interpolate_nmto_basis(np.asarray(node_tail), ev.results[0].lagrange_matrices)
    # The radial augmentation and small components are unchanged. Expand the
    # quadratic density difference at fixed P to avoid subtracting large values.
    large_p = large @ matrix
    delta_p = delta_large @ matrix
    density = weight * (np.sum(large_p * large.conj(), axis=1) +
                        np.sum((small @ matrix) * small.conj(), axis=(1, 2))).real
    difference = weight * np.sum((2.0 * large_p + delta_p) * delta_large.conj(), axis=1).real
    sym_density = density[sym].mean(axis=0)
    sym_difference = difference[sym].mean(axis=0)
    nwrapped = len(wrapped)
    rms = _density_change(report, "image_wrapped_symmetry_density", sym_density[:nwrapped],
                          sym_difference[:nwrapped], wrapped)
    report.flag("image_wrapped_density_rms_concern", rms, IMAGE_FLAG)
    _density_change(report, "image_check3_raw_density", density[raw[:edge]], difference[raw[:edge]],
                    raw_points[:edge])
    raw_density = density[raw[edge:]]
    raw_difference = difference[raw[edge:]]
    sym_edge = sym_density[nwrapped:]
    sym_edge_difference = sym_difference[nwrapped:]
    relative = []
    for label, base, change, fixed_density, fixed_difference in (
        ("raw", raw_density, raw_difference, density[raw], difference[raw]),
        ("one_sided_symmetry", sym_edge, sym_edge_difference, sym_density, sym_difference),
    ):
        _density_change(report, f"image_boundary_{label}_density", base, change, edge_points)
        relative.append(_density_mismatch(
            report, f"image_12_boundary_{label}_mismatch", base, edge_points, boundary,
            np.max(np.abs(fixed_density)),
        ))
        _density_mismatch(report, f"image_36_boundary_{label}_mismatch", base + change,
                          edge_points, boundary, np.max(np.abs(fixed_density + fixed_difference)))
    report.flag("image_paired_density_mismatch_concern", max(relative), IMAGE_FLAG)
    report.record("image_seconds", perf_counter() - start)
