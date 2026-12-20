"""G-FPNMTO-F1: continuous OMT projection, symmetry and quadrature checks."""

from itertools import combinations, product
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from numpy.polynomial import Legendre, Polynomial
from numpy.polynomial.legendre import legder, leggauss, legval, legvander
from scipy.interpolate import PPoly
from scipy.linalg import lstsq, qr, solve_triangular
from scipy.special import spherical_jn

from nmto_cubic import cubic_diamond_input
from pymuffintin.mto import potential
from pymuffintin.mto.full_potential import RegionalPotentialField
from pymuffintin.mto.omt import OmtFitMoments, OmtShellReference, fit_omt_shells
from pymuffintin.mto.omt_projection import radial_moments
from pymuffintin.mto.scf import NmtoScfInput
from pymuffintin.mto.usw import HARMONICS_L4, complex_spherical_harmonics
from test_nmto_baseline import diamond_input


PROJECTION_TOL = 1.0e-10
SYMMETRY_TOL = 1.0e-10
CELL_TOL = 1.0e-9
QUADRATURE_TOL = 1.0e-7


def _tails(reference: OmtShellReference) -> tuple[PPoly, ...]:
    tails = []
    for shell in reference.shell_splines:
        if shell is None:
            raise ValueError("F1 requires an active shell at every site")
        tails.append(PPoly.from_spline(shell))
    return tuple(tails)


def _tail_error(first: PPoly, second: PPoly) -> float:
    """Maximum absolute difference from endpoints and stationary points, in Hartree."""
    if not np.array_equal(first.x[[0, -1]], second.x[[0, -1]]):
        raise ValueError("tail comparison requires identical radial domains")
    panels = np.union1d(first.x, second.x)
    errors = []
    for left, right in zip(panels[:-1], panels[1:], strict=True):
        i = np.searchsorted(first.x, left, side="right") - 1
        j = np.searchsorted(second.x, left, side="right") - 1
        half_width = (right - left) / 2
        p = Polynomial(first.c[::-1, i])(Polynomial([left - first.x[i] + half_width, half_width]))
        q = Polynomial(second.c[::-1, j])(Polynomial([left - second.x[j] + half_width, half_width]))
        delta = p - q
        # Each tail is degree seven, so the stationary-point polynomial has degree at most six.
        roots = delta.deriv().roots()
        interior = roots.real[(roots.imag == 0) & (roots.real > -1) & (roots.real < 1)]
        errors.append(np.max(np.abs(delta(np.r_[-1.0, interior, 1.0]))))
    return float(np.max(errors))


def _legendre_reference(
    endpoints: np.ndarray,
    jets: np.ndarray,
    nodes: np.ndarray,
    values: np.ndarray,
    weights: np.ndarray,
    exterior_constant: float,
    exterior_volume: float,
) -> tuple[float, PPoly]:
    """Apply six endpoint constraints to a degree-seven shell and its background."""
    width = endpoints[1] - endpoints[0]
    constraints = np.zeros((6, 9))
    constraints[0, 0] = 1.0
    targets = np.zeros(6)
    for order in range(3):
        basis = legder(np.eye(8), m=order, axis=0)
        constraints[order, 1:] = legval(-1.0, basis)
        constraints[order + 3, 1:] = legval(1.0, basis)
        targets[order] = jets[order] * (width / 2) ** order

    scale = np.linalg.norm(constraints, axis=1)
    rank = len(constraints)
    orthogonal, triangular = qr((constraints / scale[:, None]).T, mode="full")
    pinned = orthogonal[:, :rank] @ solve_triangular(
        triangular[:rank].T, targets / scale, lower=True
    )
    null = orthogonal[:, rank:]

    design = np.zeros((values.size + 1, 9))
    design[:, 0] = 1.0
    design[:-1, 1:] = legvander(nodes, 7)
    root_weight = np.sqrt(np.r_[weights, exterior_volume])
    target = np.r_[values, exterior_constant]
    free, _, _, _ = lstsq(
        (design @ null) * root_weight[:, None],
        (target - design @ pinned) * root_weight,
    )
    solution = pinned + null @ free
    local_power = Legendre(solution[1:], domain=[0.0, width]).convert(kind=Polynomial).coef
    return float(solution[0]), PPoly(local_power[::-1, None], endpoints)


def _q1() -> bool:
    a, s, exterior = 1.0, 1.5, 0.2
    endpoints = np.array([a, s])
    knots = np.geomspace(a, s, 17)
    x = Polynomial([0.0, 1.0])
    g = exterior - 0.4 * (1 - x) ** 3 * (1 + 2 * x + x**3)
    g += 8 * x**3 * (1 - x) ** 3 * (2 * x - 1) ** 2
    jets = np.array([g.deriv(i)(0.0) / (s - a) ** i for i in range(3)])

    # Products through degree eight are exact under 5 polar nodes and 12 azimuths.
    z, w = leggauss(5)
    phi = (2.0 * np.pi / 12) * np.arange(12)
    k4 = (1.0 - z[:, None] ** 2) ** 2 * (np.cos(phi) ** 4 + np.sin(phi) ** 4)
    k4 = (k4 + z[:, None] ** 4 - 3.0 / 5.0).ravel()
    angular_weights = np.repeat(w / 24, 12)

    def shell_field(radii: np.ndarray) -> np.ndarray:
        x = (radii - a) / (s - a)
        h = 16 * (x * (1.0 - x)) ** 3
        return g(x)[..., None] + h[..., None] * k4

    nodes, weights = leggauss(16)
    half_width = (s - a) / 2
    radii = a + half_width * (nodes + 1.0)
    weights = 4 * np.pi * half_width * weights * radii**2
    values = shell_field(radii)
    exterior_volume = 6.0**3 - (4 * np.pi / 3) * s**3
    moments = OmtFitMoments(
        interstitial_integral=float(np.sum(weights * (values @ angular_weights)))
        + exterior_volume * exterior,
        target_norm_squared=float(np.sum(weights * (values**2 @ angular_weights)))
        + exterior_volume * exterior**2,
        shell_moments=(radial_moments(endpoints, lambda r: shell_field(r) @ angular_weights),),
    )
    fit = fit_omt_shells(
        lattice=6.0 * np.eye(3), centers=np.zeros((1, 3)),
        hard_radii=np.array([a]), potential_radii=np.array([s]),
        shell_knots=(knots,), hard_sphere_jets=jets[None, :], moments=moments,
    )
    constant, tail = _legendre_reference(
        endpoints, jets, nodes, g((radii - a) / (s - a)), weights, exterior, exterior_volume
    )
    error = _tail_error(_tails(fit)[0], tail)
    print(f"Q1: tail max {error:.12g} Ha (limit {PROJECTION_TOL:g}); "
          f"V_0={fit.constant:.12g} Ha; independent V_0={constant:.12g} Ha")
    return bool(np.isfinite([fit.constant, constant]).all() and error <= PROJECTION_TOL)


def _q2() -> bool:
    side, a, s = 6.740879853675, 1.4, 1.75
    conventional = side * np.eye(3)
    primitive = (side / 2) * (np.ones((3, 3)) - np.eye(3))
    tau = np.full(3, side / 4)
    translations = np.vstack((np.zeros(3), primitive))
    centers = np.vstack((translations, translations + tau))

    indices = np.array(list(product(range(-4, 5), repeat=3)))
    squared = np.sum(indices**2, axis=1)
    star = np.isin(squared, [3, 8, 11, 16])
    indices = indices[star]
    wavevectors = (2 * np.pi / side) * indices
    structure_factor = np.exp(-1j * (centers @ wavevectors.T)).mean(axis=0)
    raw = 0.02 * np.exp(-squared[star] / 10) * structure_factor
    raw_constant = 0.2

    increment = np.log(1.25) / 16
    mesh = a * np.exp(increment * np.arange(-704, 1))
    harmonics = complex_spherical_harmonics(wavevectors, HARMONICS_L4).conj()
    arguments = np.linalg.norm(wavevectors, axis=1)[:, None] * mesh[None, :]
    kernels = [4 * np.pi * 1j**l * spherical_jn(l, arguments) for l in range(5)]

    def fit_cell(lattice: np.ndarray, sites: np.ndarray) -> OmtShellReference:
        radial_coefficients = []
        # Use the common physical spectrum and each site's own translation phase.
        for phased in np.exp(1j * (sites @ wavevectors.T)) * raw:
            coefficients = np.concatenate([
                (harmonics[:, l*l : (l+1)**2].T * phased) @ kernels[l]
                for l in range(5)
            ])
            coefficients[0] += np.sqrt(4 * np.pi) * raw_constant
            radial_coefficients.append(coefficients)
        vectors = np.rint(indices @ (lattice / side).T).astype(np.int64)
        field = RegionalPotentialField(
            g_vectors=np.vstack((np.zeros((1, 3), dtype=np.int64), vectors)),
            raw_coefficients=np.r_[raw_constant, raw],
            radii=(mesh,) * len(sites), channels=(HARMONICS_L4,) * len(sites),
            mt_coefficients=tuple(radial_coefficients), angular_basis="complex-condon-shortley",
        )
        reference, _, _ = potential.fit_omt_radial_wells(
            lattice, sites, np.full(len(sites), a), np.full(len(sites), s),
            np.full(len(sites), increment), field,
        )
        if any(len(knots) != 17 for knots in reference.shell_knots):
            raise ValueError("Q2 requires exactly 16 native shell panels per site")
        return reference

    primitive_fit = fit_cell(primitive, np.vstack((np.zeros(3), tau)))
    conventional_fit = fit_cell(conventional, centers)
    primitive_tails, conventional_tails = _tails(primitive_fit), _tails(conventional_fit)
    primitive_error = _tail_error(*primitive_tails)
    conventional_error = float(np.max([
        _tail_error(x, y) for x, y in combinations(conventional_tails, 2)
    ]))
    mapped_error = float(np.max([
        _tail_error(primitive_tails[site // 4], tail)
        for site, tail in enumerate(conventional_tails)
    ]))
    constant_error = abs(primitive_fit.constant - conventional_fit.constant)
    print(f"Q2: primitive site max {primitive_error:.12g} Ha; "
          f"conventional site max {conventional_error:.12g} Ha (limit {SYMMETRY_TOL:g})")
    print(f"Q2: mapped tail max {mapped_error:.12g} Ha; "
          f"|delta V_0|={constant_error:.12g} Ha (limit {CELL_TOL:g}); "
          f"V_0 primitive={primitive_fit.constant:.12g}, "
          f"conventional={conventional_fit.constant:.12g} Ha")
    return (primitive_error <= SYMMETRY_TOL and conventional_error <= SYMMETRY_TOL
            and mapped_error <= CELL_TOL and constant_error <= CELL_TOL)


def _quadrature_comparison(
    problem: NmtoScfInput, label: str, sites: int, modes: int, panels: int, equation: str
) -> bool:
    settings = problem.settings
    first_field = potential.build_nmto_potential(
        problem.native, problem.initial_density, settings.xc, angular_order=settings.xc_angular_order,
    )
    exported = first_field.export_interstitial()
    field = RegionalPotentialField.from_export(exported)
    if (len(field.radii) != sites or len(field.g_vectors) != modes
            or tuple(problem.radial_equations) != (equation,) * sites):
        raise ValueError(f"Q3 {label}: first-step fixture does not match the registered input")
    args = (
        problem.lattice, problem.fractional_positions @ problem.lattice,
        problem.muffin_tin_radii, problem.potential_sphere_radii,
        np.asarray(exported["mt_mesh_increment"], dtype=np.float64), field,
    )
    with patch.object(potential, "fit_omt_shells", wraps=fit_omt_shells) as capture:
        production, _, _ = potential.fit_omt_radial_wells(*args)
        raised, _, _ = potential.fit_omt_radial_wells(*args, quadrature_scale=2)
    base_call, raised_call = capture.call_args_list
    base_moments: OmtFitMoments = base_call.kwargs["moments"]
    raised_moments: OmtFitMoments = raised_call.kwargs["moments"]
    if any(len(knots) != panels + 1 for ref in (production, raised) for knots in ref.shell_knots):
        raise ValueError(f"Q3 {label}: shell panel counts differ from the registered input")

    tail_error = float(np.max([
        _tail_error(x, y) for x, y in zip(_tails(production), _tails(raised), strict=True)
    ]))
    constant_error = abs(production.constant - raised.constant)
    conditions = [
        ref.diagnostics.largest_scaled_eigenvalue / ref.diagnostics.smallest_scaled_eigenvalue
        for ref in (production, raised)
    ]
    interstitial_delta = abs(raised_moments.interstitial_integral - base_moments.interstitial_integral)
    norm_delta = abs(raised_moments.target_norm_squared - base_moments.target_norm_squared)
    shell_delta = float(np.max([
        np.max(np.abs(x - y)) for x, y in zip(
            base_moments.shell_moments, raised_moments.shell_moments, strict=True
        )
    ]))
    print(f"Q3 {label}: tail max {tail_error:.12g} Ha; "
          f"|delta V_0|={constant_error:.12g} Ha (limit {QUADRATURE_TOL:g}); "
          f"V_0 production={production.constant:.12g}, raised={raised.constant:.12g} Ha")
    print(f"Q3 {label}: scaled Gram condition production={conditions[0]:.12g}, "
          f"raised={conditions[1]:.12g}; |delta interstitial integral|={interstitial_delta:.12g}, "
          f"max |delta shell moment|={shell_delta:.12g} Ha bohr^3; "
          f"|delta target squared norm|={norm_delta:.12g} Ha^2 bohr^3")
    return (tail_error <= QUADRATURE_TOL and constant_error <= QUADRATURE_TOL
            and bool(np.isfinite([*conditions, interstitial_delta, shell_delta, norm_delta]).all()))


def main() -> None:
    print("G-FPNMTO-F1, class A; solver:", potential.__file__)
    q1 = _q1()
    q2 = _q2()
    with TemporaryDirectory() as directory:
        primitive = _quadrature_comparison(
            diamond_input("omt", Path(directory)), "primitive", 2, 459, 6, "scalar-koelling-harmon"
        )
    conventional = _quadrature_comparison(
        cubic_diamond_input(), "conventional", 8, 341, 16, "schroedinger"
    )
    print(f"Q1={q1}, Q2={q2}, Q3 primitive={primitive}, Q3 conventional={conventional}")
    if not (q1 and q2 and primitive and conventional):
        raise SystemExit("DIGIT / FAIL")
    print("DIGIT / PASS")


if __name__ == "__main__":
    main()
