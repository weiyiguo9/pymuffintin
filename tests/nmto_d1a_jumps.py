"""One-sided hard-sphere derivatives for the cubic Schrödinger s,p fixtures."""

from math import comb, pi

import numpy as np

from nmto_d1a_report import JUMP_TOL, RAYS, Report
from pymuffintin.mto.periodic_density import PeriodicNmtoBasisEvaluator


def _over_r(derivatives, r):
    """Ordinary derivatives of f(r)/r, with derivative order first."""
    result = np.empty_like(derivatives)
    result[0] = derivatives[0] / r
    for m in range(1, len(result)):
        result[m] = (derivatives[m] - m * result[m - 1]) / r
    return result


def _exponential(r, q, order):
    powers = np.arange(order + 1).reshape((-1,) + (1,) * np.ndim(r))
    return q**powers * np.exp(q * r)


def _decaying(r, q, l, order):
    h0 = -_over_r(_exponential(r, -q, order), r)
    return h0 if l == 0 else q * h0 + _over_r(h0, r)


def _waves(r, energy, l, order):
    """Independent elementary regular and irregular s,p radial derivatives."""
    q = np.sqrt(complex(-2 * energy))
    plus, minus = _exponential(r, q, order), _exponential(r, -q, order)
    j0 = _over_r((plus - minus) / (2 * q), r)
    cosh = (plus + minus) / 2
    j = j0 if l == 0 else _over_r(cosh - j0, r) / q**2
    if energy.real < 0:
        h = _decaying(r, q, l, order)
    else:
        h0 = -_over_r(cosh, r)
        h = h0 if l == 0 else _over_r(h0, r) + q**2 * j0
    return j, h


def _layer_at_a(a, energy, l):
    j, h = _waves(a, energy, l, 5)
    # Unnormalized layer; do not differentiate the boundary inverse.
    return -2 * np.stack([h[0] * j, j[0] * h])


def _solid_harmonics(x, channels):
    """Real s,p solid harmonics, with p in the y,z,x convention."""
    return np.stack([
        np.full(x.shape[:-1], (4 * pi)**-0.5) if c.l == 0 else
        (3 / (4 * pi))**0.5 * x[..., (1, 2, 0)[c.m + 1]]
        for c in channels
    ], axis=-1)


def _along_low(f, r, dx, d, channels):
    """Orders 0–2 along a unit ray through a different sphere's field."""
    p = channels[0].l == 1
    if p:
        f = _over_r(f, r)
    r1 = np.sum(dx * d, axis=1) / r
    r2 = (1 - r1**2) / r
    jet = np.stack([f[0], f[1] * r1, f[2] * r1**2 + f[1] * r2])
    result = jet[..., None] * _solid_harmonics(dx, channels)
    if p:
        result[1:] += np.arange(1, 3)[:, None, None] * jet[:-1, :, None] * _solid_harmonics(d, channels)
    return result


def _own_traces(ev, splines, g, lag, source, delta, report):
    """Left and right jets of each source row, including both subtractions."""
    energies = ev.interstitial_energies
    first_moment = g.usw_split == "first-moment"
    nsites, nchannels = len(g.sites), len(ev.channels)
    shape = (2, nsites, 6, nchannels, lag.shape[-1])
    own = np.empty(shape, complex)
    radial = np.empty_like(own)
    layer_jump = np.empty((2, len(energies), nsites, nchannels))
    exact_jump = np.empty_like(layer_jump)
    for site, a in enumerate(g.radii):
        for l, columns in g.channel_groups:
            row = site * nchannels + columns
            sample = ev.radial_samples[site, l]
            spline_jets = splines[site, l]
            u = np.stack([
                np.stack([spline(r) for spline in spline_jets])
                for r in (np.nextafter(a, -np.inf), a)
            ])
            radial_jet = u / sample.boundary_values
            layer = _layer_at_a(a, g.reference_energy, l).real
            layers = np.broadcast_to(layer[:, :, None], radial_jet.shape)
            if first_moment:
                layer_dot = _layer_at_a(a, g.reference_energy + 1e-20j, l).imag / 1e-20
                layers = layers + layer_dot[:, :, None] * delta
            subtractions = np.empty_like(radial_jet)
            for node, energy in enumerate(energies):
                j, h = _waves(a, energy, l, 5)
                j, h = j.real, h.real
                A, B = sample.continuation.coefficients[node]
                subtractions[0, :, node] = j / j[0]
                subtractions[1, :, node] = (A * j + B * h) / sample.boundary_values[node]
                if first_moment:
                    # At every node both layers have the Wronskian slope jump -2/a².
                    exact = -2 * (j[0] * h - h[0] * j)
                    layer_jump[:, node, site, columns] = (
                        layers[1, 3:5, node] - layers[0, 3:5, node]
                    )[:, None]
                    exact_jump[:, node, site, columns] = exact[3:5, None]

            radial[:, site][:, :, columns] = np.einsum(
                "sme,ecb->smcb", radial_jet, lag[:, row]
            )
            own[:, site][:, :, columns] = radial[:, site][:, :, columns] + (
                np.einsum("sme,ecb->smcb", layers, source[:, row])
                - np.einsum("sme,ecb->smcb", subtractions, lag[:, row])
            )

    orbitals = own[1] - own[0]
    radial_jump = radial[1] - radial[0]
    for m in ((3, 4, 5) if first_moment else (5,)):
        report.record(f"jump.radial.{m}.max_abs", np.max(np.abs(radial_jump[:, m])))
        if m < 5:
            report.absolute(f"jump.layer.{m}", layer_jump[m - 3], exact_jump[m - 3], JUMP_TOL)
            rows = orbitals[:, m]
            report.absolute(f"jump.orbital.{m}", rows, np.zeros_like(rows), JUMP_TOL)
    return own[0, :, :3], orbitals[:, 3:6]


def _ray_images(ev):
    """Canonical site and outgoing direction for each site, ray and operation."""
    sites = ev.site_fractional
    operations = ev._symmetry_operations()
    if ev.symmetry is None:
        inverse = np.eye(3)[None]
        translations = np.zeros((1, 3))
    else:
        inverse = np.linalg.inv(ev.symmetry.rotations[operations]).transpose(0, 2, 1)
        inverse = np.concatenate([np.eye(3)[None], inverse])
        translations = np.vstack([np.zeros(3), ev.symmetry.translations[operations]])
    # Slot zero is the direct ray; the remaining slots are the density symmetries.
    centers = np.einsum("soc,ocj->soj", sites[:, None] - translations, inverse)
    diff = centers[:, :, None] - sites
    ids = np.argmin(np.sum((diff - np.rint(diff))**2, axis=-1), axis=-1)
    directions = np.einsum("rc,ocj->roj", RAYS, inverse)
    rays = np.empty((len(sites), len(RAYS), len(inverse), 4))
    rays[..., 0] = ids[:, None]
    rays[..., 1:] = directions[None]
    unique, index = np.unique(rays.reshape(-1, 4), axis=0, return_inverse=True)
    return unique[:, 0].astype(int), unique[:, 1:], index.reshape(rays.shape[:-1])


def _background(ev, splines, samples, lag, source, delta, points, d, ids, shift):
    """Analytic common jets: the finite plane waves and all other images."""
    g = samples[0].geometry
    first_moment = g.usw_split == "first-moment"
    star = g.reference_energy
    residual = delta[:, None] / (g.kinetic_energies - star)
    if first_moment:
        residual = residual**2
    fourier = sum(
        (scale[:, None] * sample.fourier_coefficients) @ L
        for scale, sample, L in zip(residual, samples, lag, strict=True)
    )
    phase = np.exp(1j * (points @ g.wave_vectors.T))
    frequency = 1j * (d @ g.wave_vectors.T)
    bg = np.empty((3, len(points), lag.shape[-1]), complex)
    for m in range(3):
        bg[m] = phase @ fourier
        if m < 2:
            phase *= frequency
    source_star = source.sum(axis=0)
    if first_moment:
        source_dot = np.einsum("e,ecb->cb", delta, source)
    q = np.sqrt(-2 * star)
    if first_moment:
        q_step = np.sqrt(-2 * (star + 1e-20j))
    bloch = np.exp(1j * (g.translations @ g.k))
    for site, (center, a) in enumerate(zip(g.sites, g.radii, strict=True)):
        other = (ids[:, None] != site) | np.any(shift[:, None] != g.translations, axis=-1)
        rows, images = np.nonzero(other)
        dx = points[rows] - center - g.translations[images]
        r = np.linalg.norm(dx, axis=1)
        # Disjoint hard spheres: every non-own real layer is on its exterior branch.
        shell = r <= ev.potential_sphere_radii[site]
        for l, columns in g.channel_groups:
            row = site * len(ev.channels) + columns
            channels = tuple(ev.channels[c] for c in columns)
            j_star = _waves(a, star, l, 0)[0][0].real
            h_star = _decaying(r, q, l, 2)
            trace = _along_low(-2 * j_star * h_star, r, dx, d[rows], channels)
            image_jet = trace @ source_star[row]
            if first_moment:
                j_step = _waves(a, star + 1e-20j, l, 0)[0][0]
                h_step = _decaying(r, q_step, l, 2)
                real_dot = (-2 * j_step * h_step).imag / 1e-20
                image_jet += _along_low(real_dot, r, dx, d[rows], channels) @ source_dot[row]
            image_jet *= bloch[images, None]
            np.add.at(bg, (slice(None), rows), image_jet)
            if np.any(shell):
                z = ev.radial_samples[site, l]
                rad = r[shell]
                u = np.stack([spline(rad) for spline in splines[site, l][:3]])
                for i, energy in enumerate(ev.interstitial_energies):
                    j, h = _waves(rad, energy, l, 2)
                    A, B = z.continuation.coefficients[i]
                    f = (u[:, i] - A * j.real - B * h.real) / z.boundary_values[i]
                    augmentation = _along_low(f, rad, dx[shell], d[rows[shell]], channels)
                    shell_jet = (augmentation @ lag[i, row]) * bloch[images[shell], None]
                    np.add.at(bg, (slice(None), rows[shell]), shell_jet)
    return bg


def check_jumps(ev: PeriodicNmtoBasisEvaluator, matrices: np.ndarray, report: Report) -> None:
    """Check the first-moment jumps before symmetry averaging; measure both fifth jumps."""
    samples = ev.periodic_samples[0]
    g = samples[0].geometry
    lag = ev.results[0].lagrange_matrices
    delta = ev.interstitial_energies - g.reference_energy
    source = np.stack([sample.boundary_inverse for sample in samples]) @ lag
    splines = {
        key: tuple(z.large_interpolant.derivative(m) for m in range(6))
        for key, z in ev.radial_samples.items()
    }
    left, row_jumps = _own_traces(ev, splines, g, lag, source, delta, report)
    ids, d, image_indices = _ray_images(ev)
    points = g.sites[ids] + g.radii[ids, None] * d
    shift = -np.floor(points @ np.linalg.inv(g.lattice)) @ g.lattice
    # Hold this wrapped chart fixed on both sides; use the canonical site's phase.
    angular = _solid_harmonics(d, ev.channels) * np.exp(1j * (shift @ g.k))[:, None]
    common = _background(ev, splines, samples, lag, source, delta, points + shift, d, ids, shift)
    common += np.einsum("pc,pmcb->mpb", angular, left[ids])
    jump = np.einsum("pc,pmcb->mpb", angular, row_jumps[ids])
    weighted = jump @ (ev.k_weights[0] * matrices[0])
    first_moment = g.usw_split == "first-moment"
    for m in ((3, 4, 5) if first_moment else (5,)):
        # Through order five each Leibniz pair has at least one common low jet.
        density_jump = 2 * sum(
            comb(m, j) * np.sum(weighted[m - 3 - j] * common[j].conj(), axis=-1).real
            for j in range(m - 2)
        )
        density_jump = density_jump[image_indices]
        if m < 5:
            report.absolute(f"jump.density.{m}", density_jump, np.zeros_like(density_jump), JUMP_TOL)
        else:
            report.record("jump.density.5.direct", density_jump[..., 0])
            images = density_jump[..., 1:] if ev.symmetry is not None else density_jump
            report.record("jump.density.5.symmetry_average", images.mean(axis=-1))
            report.record("jump.density.5.max_abs_unsymmetrized", np.max(np.abs(density_jump)))
