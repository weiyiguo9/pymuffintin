"""Independent s,p finite-layer projections and direct D1a node values."""

from typing import NamedTuple

import numpy as np

from nmto_d1a_report import INVERSE_TOL, NODE_TOL, STENCIL_STEP, STENCIL_TOL, TRACE_TOL, Report
from pymuffintin.mto.periodic import (
    ComplexArray, FloatArray, PeriodicUswGeometry, evaluate_energy_nodes,
)
from pymuffintin.mto.periodic_density import PeriodicNmtoBasisEvaluator
from pymuffintin.mto.usw import RealHarmonic


class TraceReference(NamedTuple):
    form: ComplexArray
    kinetic: FloatArray
    reference_boundary: ComplexArray
    reference_boundary_dot: ComplexArray
    inverse: tuple[ComplexArray, ...]


def _angular(unit: FloatArray, channels: tuple[RealHarmonic, ...]) -> FloatArray:
    """Real harmonics in the s, p_y, p_z, p_x convention."""
    angular = {
        (0, 0): np.full(len(unit), 1 / np.sqrt(4 * np.pi)),
        (1, -1): unit[:, 1] * np.sqrt(3 / (4 * np.pi)),
        (1, 0): unit[:, 2] * np.sqrt(3 / (4 * np.pi)),
        (1, 1): unit[:, 0] * np.sqrt(3 / (4 * np.pi)),
    }
    return np.column_stack([angular[c.l, c.m] for c in channels])


def _regular(energy: float, r: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Energy-analytic s,p regular waves and their energy derivatives."""
    if energy == 0.0:
        return np.stack((np.ones_like(r), r / 3)), np.stack((-r**2 / 3, -r**3 / 15))
    x = np.sqrt(abs(2 * energy)) * r
    sine, cosine = (np.sinh(x), np.cosh(x)) if energy < 0.0 else (np.sin(x), np.cos(x))
    j0 = np.divide(sine, x, out=np.ones_like(x), where=x != 0.0)
    small = x < 1e-3
    j1 = np.divide(cosine - j0, -2 * energy * r, out=np.zeros_like(r), where=~small)
    # j_l = kappa**(-l) f_l(kappa r), so 2 E j_l,E = r j_l,r - l j_l.
    j1_dot = (r * j0 - 3 * j1) / (2 * energy)
    # Use the origin expansion where cosh(x) - sinh(x)/x loses digits.
    rs = r[small]
    t = -2 * energy * rs**2
    j1[small] = rs * (1 / 3 + t / 30 + t**2 / 840)
    j1_dot[small] = -rs**3 * (1 / 15 + t / 210)
    return np.stack((j0, j1)), np.stack((-r * j1, j1_dot))


def _hankel(energy: float, r: FloatArray) -> tuple[FloatArray, FloatArray]:
    kappa = np.sqrt(-2 * energy)
    h0 = -np.exp(-kappa * r) / r
    h1 = h0 * (kappa + 1 / r)
    return np.stack((h0, h1)), np.stack((h0 * r / kappa, h0 * r))


def real_layers(
    points: FloatArray,
    geometry: PeriodicUswGeometry,
    translations: FloatArray | None = None,
    *,
    exclude_home_site: int | None = None,
) -> ComplexArray:
    """Finite unwrapped real sums (value and energy derivative), before C."""
    if translations is None:
        translations = geometry.translations
    energy = geometry.reference_energy
    degrees = [c.l for c in geometry.channels]
    count = len(degrees)
    regular_a, regular_a_dot = _regular(energy, geometry.radii)
    hankel_a, hankel_a_dot = _hankel(energy, geometry.radii)
    layers = np.zeros((2, len(points), len(geometry.sites) * count), dtype=complex)
    phases = np.exp(1j * (translations @ geometry.k))
    for site, (center, radius) in enumerate(zip(geometry.sites, geometry.radii, strict=True)):
        block = slice(site * count, (site + 1) * count)
        for translation, phase in zip(translations, phases, strict=True):
            if site == exclude_home_site and not np.any(translation):
                continue
            displacement = points - center - translation
            distance = np.linalg.norm(displacement, axis=1)
            unit = displacement / np.where(distance == 0.0, 1.0, distance)[:, None]
            angular = _angular(unit, geometry.channels)
            inside = distance < radius
            for selected, wave_at_a, wave_a_dot, wave in (
                (inside, hankel_a, hankel_a_dot, _regular),
                (~inside, regular_a, regular_a_dot, _hankel),
            ):
                if not np.any(selected):
                    continue
                radial, radial_dot = wave(energy, distance[selected])
                value = wave_at_a[:, site, None] * radial
                derivative = wave_a_dot[:, site, None] * radial + wave_at_a[:, site, None] * radial_dot
                layers[0, selected, block] += -2 * phase * angular[selected] * value[degrees].T
                layers[1, selected, block] += -2 * phase * angular[selected] * derivative[degrees].T
    return layers


def _project_reference(geometry: PeriodicUswGeometry) -> ComplexArray:
    cosine, weights = np.polynomial.legendre.leggauss(64)
    phi = 2 * np.pi * np.arange(129) / 129
    sine = np.sqrt(1 - cosine**2)
    directions = np.column_stack((
        (sine[:, None] * np.cos(phi)).ravel(),
        (sine[:, None] * np.sin(phi)).ravel(),
        np.repeat(cosine, 129),
    ))
    projection = _angular(directions, geometry.channels).T * np.repeat(weights * (2 * np.pi / 129), 129)
    blocks = []
    for site, (center, radius) in enumerate(zip(geometry.sites, geometry.radii, strict=True)):
        layers = real_layers(center + radius * directions, geometry, exclude_home_site=site)
        blocks.append(projection @ layers)
    boundary = np.concatenate(blocks, axis=1)

    # The home-source product is constant in r on the sphere and diagonal
    # in the orthonormal harmonics. Add its trace without a seam branch test.
    energy = geometry.reference_energy
    regular, regular_dot = _regular(energy, geometry.radii)
    hankel, hankel_dot = _hankel(energy, geometry.radii)
    degrees = [c.l for c in geometry.channels]
    diagonal = np.arange(boundary.shape[1])
    boundary[0, diagonal, diagonal] -= 2 * (regular * hankel)[degrees].T.ravel()
    boundary[1, diagonal, diagonal] -= 2 * (regular_dot * hankel + regular * hankel_dot)[degrees].T.ravel()
    return boundary


def _form_factors(geometry: PeriodicUswGeometry) -> tuple[ComplexArray, FloatArray]:
    vectors = geometry.wave_vectors
    kinetic = 0.5 * np.sum(vectors**2, axis=1)
    q = np.sqrt(2 * kinetic)
    q_radius = q[:, None] * geometry.radii
    j0 = np.sinc(q_radius / np.pi)
    j1 = np.divide(j0 - np.cos(q_radius), q_radius, out=np.zeros_like(q_radius), where=q_radius != 0)
    degrees = np.array([c.l for c in geometry.channels])
    phase = np.exp(-1j * (vectors @ geometry.sites.T))
    radial = np.stack((j0, j1), axis=-1)[:, :, degrees]
    unit = vectors / np.where(q == 0.0, 1.0, q)[:, None]
    angular = _angular(unit, geometry.channels)
    form = 4 * np.pi * phase[:, :, None] * radial * angular[:, None, :] * (-1j)**degrees
    return form.reshape(len(vectors), -1), kinetic


def _node_diagonal(geometry: PeriodicUswGeometry, energy: float) -> tuple[FloatArray, FloatArray]:
    r = geometry.radii
    j, j_dot = _regular(energy, r)
    jr = np.stack((-2 * energy * j[1], j[0] - 2 * j[1] / r))
    jr_dot = np.stack((-2 * (j[1] + energy * j_dot[1]), j_dot[0] - 2 * j_dot[1] / r))
    degrees = [c.l for c in geometry.channels]
    diagonal = r * jr / j
    diagonal_dot = r * (jr_dot * j - jr * j_dot) / j**2
    return diagonal[degrees].T.ravel(), diagonal_dot[degrees].T.ravel()


def _four_point(arrays: tuple[ComplexArray, ...]) -> ComplexArray:
    m2, m1, p1, p2 = arrays
    return ((m2 - p2) + 8 * (p1 - m1)) / (12 * STENCIL_STEP)


def check_trace(ev: PeriodicNmtoBasisEvaluator, report: Report) -> tuple[TraceReference, ...]:
    """Check projected B*, B*', and every free node's boundary and slope jets."""
    references = []
    for k_index, samples in enumerate(ev.periodic_samples):
        label = f"k={k_index}"
        geometry = samples[0].geometry
        if geometry.moment is None:
            raise ValueError(f"{label}: finite trace check needs first-moment geometry")
        star, star_dot = _project_reference(geometry)
        report.compare(f"{label} B*", geometry.reference_boundary, star, TRACE_TOL)
        report.compare(f"{label} B*'", geometry.moment.boundary, star_dot, TRACE_TOL)

        form, kinetic = _form_factors(geometry)
        form_h = form.conj().T
        volume = abs(np.linalg.det(geometry.lattice))
        r_star = 1 / (kinetic - geometry.reference_energy)
        row_radii = np.repeat(geometry.radii, len(geometry.channels))
        inverses = []
        for node, (sample, e_free) in enumerate(zip(samples, ev.interstitial_energies, strict=True)):
            energy = float(e_free)
            name = f"{label} node={node} E_free={energy:.16g}"
            if sample.energy != energy:
                raise ValueError(f"{name}: sample energy {sample.energy!r} is not the free energy")
            denominator = kinetic - energy
            closest = int(np.argmin(np.abs(denominator)))
            report.record(f"{name} min abs free denominator [Ha], wave={closest}", abs(denominator[closest]))
            ri = 1 / denominator
            delta = energy - geometry.reference_energy
            weight = ri - r_star - delta * r_star**2
            weight_dot = ri**2 - r_star**2
            boundary = star + delta * star_dot + form_h @ (weight[:, None] * form / volume)
            boundary_dot = star_dot + form_h @ (weight_dot[:, None] * form / volume)
            independent_c = np.linalg.inv(boundary)
            inverses.append(independent_c)
            independent_c_dot = -independent_c @ boundary_dot @ independent_c
            diagonal, diagonal_dot = _node_diagonal(geometry, energy)
            slope = np.diag(diagonal) - 2 * independent_c / row_radii[:, None]
            slope_dot = np.diag(diagonal_dot) - 2 * independent_c_dot / row_radii[:, None]

            actual_c = sample.boundary_inverse
            actual_b = np.linalg.inv(actual_c)
            actual_b_dot = actual_b @ (
                (row_radii[:, None] / 2) * (sample.slope_derivative - np.diag(diagonal_dot))
            ) @ actual_b
            actual_c_dot = -actual_c @ actual_b_dot @ actual_c
            report.record(f"{name} boundary condition number (2-norm)", np.linalg.cond(actual_b))
            report.compare(f"{name} B from C", actual_b, boundary, TRACE_TOL)
            report.compare(f"{name} B' from S'", actual_b_dot, boundary_dot, TRACE_TOL)
            report.compare(f"{name} C", actual_c, independent_c, INVERSE_TOL)
            report.compare(f"{name} C'", actual_c_dot, independent_c_dot, INVERSE_TOL)
            report.compare(f"{name} S", sample.slope, slope, INVERSE_TOL)
            report.compare(f"{name} S'", sample.slope_derivative, slope_dot, INVERSE_TOL)

            offset_samples = tuple(geometry.sample(energy + i * STENCIL_STEP) for i in (-2, -1, 1, 2))
            stencil_c_dot = _four_point(tuple(s.boundary_inverse for s in offset_samples))
            stencil_s_dot = _four_point(tuple(s.slope for s in offset_samples))
            report.compare(f"{name} C' vs four-point stencil", actual_c_dot, stencil_c_dot, STENCIL_TOL)
            report.compare(f"{name} S' vs four-point stencil", sample.slope_derivative, stencil_s_dot, STENCIL_TOL)
        references.append(TraceReference(form, kinetic, star, star_dot, tuple(inverses)))
    return tuple(references)


def check_values(
    ev: PeriodicNmtoBasisEvaluator,
    points: FloatArray,
    references: tuple[TraceReference, ...],
    report: Report,
) -> None:
    """Compare the production NUFFT node orbitals with the finite direct sum."""
    for k_index, (samples, reference) in enumerate(zip(ev.periodic_samples, references, strict=True)):
        geometry = samples[0].geometry
        real, real_dot = real_layers(points, geometry)
        plane = np.exp(1j * (points @ geometry.wave_vectors.T))
        volume = abs(np.linalg.det(geometry.lattice))
        r_star = 1 / (reference.kinetic - geometry.reference_energy)
        values = evaluate_energy_nodes(samples, points)
        for node, (sample, inverse) in enumerate(zip(samples, reference.inverse, strict=True)):
            delta = sample.energy - geometry.reference_energy
            ri = 1 / (reference.kinetic - sample.energy)
            weight = ri - r_star - delta * r_star**2
            expected = (real + delta * real_dot + plane @ (weight[:, None] * reference.form / volume)) @ inverse
            report.compare(f"k={k_index} node={node} direct values", values[node], expected, NODE_TOL)
