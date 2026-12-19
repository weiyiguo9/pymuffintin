"""G-FPNMTO-S1v2: run once with P4 on the import path, then once with P5."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from pymuffintin.mto import potential, scf
from pymuffintin.mto.omt import fit_omt_shells
from test_nmto_baseline import continuity_probe, diamond_input


def _shell_fit() -> bool:
    """Fit the interior knot values and the exterior constant at the outer knot."""
    a, s = 1.0, 1.5
    knots = np.geomspace(a, s, 17)

    def exact(r: np.ndarray) -> np.ndarray:
        x = (r - a) / (s - a)
        return (1 - x)**3 * (1 + 3 * x + 6 * x**2) * np.exp(-r)

    # The factor multiplying exp(-r) has zero slope and curvature at a.
    left = np.exp(-a) * np.array([1.0, -1.0, 1.0])
    fit = fit_omt_shells(
        lattice=6.0 * np.eye(3), centers=np.zeros((1, 3)),
        hard_radii=np.array([a]), potential_radii=np.array([s]),
        shell_knots=(knots,), hard_sphere_jets=left[None],
        interstitial_points=knots[1:, None] * np.array([1.0, 0.0, 0.0]),
        interstitial_values=exact(knots[1:]), interstitial_weights=np.ones(16),
    )
    spline = fit.shell_splines[0]
    grid = np.linspace(a, s, 4097)[1:-1]
    error = np.max(np.abs(spline(grid) - exact(grid)))
    residuals = np.array([
        spline([a, s], nu=j) - [left[j], 0.0] for j in range(3)
    ])
    print(f"Q1: interior max {error:.12g} Ha, V_0={fit.constant:.12g} Ha")
    print("Q1: residuals (j=0,1,2) x (a,s):", residuals)
    return error <= 1e-8 and np.all(np.abs(residuals.T) <= [1e-13, 1e-12, 1e-10])


def _single_step() -> float:
    """Return the first native total energy in Ha/atom, without an SCF stop test."""
    with TemporaryDirectory() as directory:
        problem = diamond_input("omt", Path(directory))
    native = problem.native
    settings = problem.settings
    geometries, weights, tables = scf._prepare_periodic_basis(problem, None)
    field = potential.build_nmto_potential(
        native, problem.initial_density, settings.xc, angular_order=settings.xc_angular_order,
    )
    core = potential.solve_nmto_core(native, problem.core_station, field)
    step = scf._solve_nmto_iteration(
        problem, field, core, geometries=geometries, k_weights=weights, symmetry_tables=tables
    )
    energy = native.evaluate_total_energy(
        field, step.output_density, step.occupations.band_energy, core.core_eigenvalue_sum,
        step.occupations.minus_temperature_entropy, None,
    )
    return float(energy.total) / len(problem.site_ids)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write-p4-reference", type=Path, metavar="FILE")
    mode.add_argument("--compare", type=Path, metavar="FILE")
    args = parser.parse_args()
    print("G-FPNMTO-S1v2, class A; solver:", scf.__file__)
    print("Verdict: Q1 and Q2 only. Q3 is record only by user decision of 2026-12-20.")
    if args.write_p4_reference is not None:
        reference = _single_step()
        if not np.isfinite(reference):
            raise SystemExit("DIGIT / FAIL: nonfinite P4 energy")
        print(f"Q3 (record only): native-knot P4 {reference!r} Ha/atom")
        np.savetxt(args.write_p4_reference, [reference])
        return

    q1 = _shell_fit()
    _, jumps = continuity_probe("schroedinger")
    print("Q2: jumps at (a,s) x (n, dn/dr, d²n/dr²):", jumps)
    q2 = np.all(np.abs(jumps) <= [1e-13, 1e-10, 1e-8])
    reference = float(np.loadtxt(args.compare))
    current = _single_step()
    delta = abs(current - reference)
    print(
        f"Q3 (record only): P5 {current!r}, native-knot P4 {reference!r}, "
        f"|delta|={delta:.12g} Ha/atom"
    )
    print(f"Q1={q1}, Q2={q2}")
    if not (q1 and q2):
        raise SystemExit("DIGIT / FAIL")
    print("DIGIT / PASS")


if __name__ == "__main__":
    main()
