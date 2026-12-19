"""Standalone class-R replay of one MPI size. Not collected by pytest."""

from argparse import ArgumentParser
from collections import defaultdict
from dataclasses import fields
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from mpi4py import MPI
import numpy as np

from pymuffintin.mto import scf
from test_nmto_baseline import DATA, diamond_input


def replay(problem, comm, *, check_radials):
    """Copy ordinary solver outputs on root before the iteration windows close."""
    if comm.rank:
        scf.run_nmto_scf(problem, comm=comm)
        return

    history = defaultdict(list)
    first = {}
    sample = scf.sample_nmto_radials
    assemble = scf.raw_full_potential_corrections
    solve = scf._solve_nmto_iteration

    def sample_radials(*args, **kwargs):
        result = sample(*args, **kwargs)
        reference, radials, jets, constant, _ = result
        history["V_0"].append(constant)
        for field in fields(jets):
            key = "potential_radii" if field.name == "kink_radii" else field.name
            history["jets." + key].append(getattr(jets, field.name).copy())
        if check_radials and not first:
            for (site, l), radial in radials.items():
                for field in fields(radial):
                    value = getattr(radial, field.name)
                    if field.init and value is not None:
                        first[f"radial.{site}.{l}.{field.name}"] = np.copy(value)
            if reference is not None:
                for field in fields(reference):
                    if field.name != "diagnostics":
                        first["omt." + field.name] = np.copy(getattr(reference, field.name))
                for field in fields(reference.diagnostics):
                    first["omt." + field.name] = np.copy(getattr(reference.diagnostics, field.name))
        return result

    def assemble_corrections(evaluator, *args, **kwargs):
        history["H_ref"].append(np.stack([item.hamiltonian for item in evaluator.results]))
        history["S_ref"].append(np.stack([item.overlap for item in evaluator.results]))
        raw = assemble(evaluator, *args, **kwargs)
        adjoint = raw.conj().swapaxes(1, 2)
        history["antihermitian"].append(np.linalg.norm(raw - adjoint, axis=(1, 2)))
        history["delta_H"].append(0.5 * (raw + adjoint))
        return raw

    def solve_iteration(*args, **kwargs):
        step = solve(*args, **kwargs)
        history["eigenvalues"].append(step.bands.energies.copy())
        history["N_rep"].append(step.represented_electrons)
        history["N_occ"].append(step.occupations.electron_count)
        history["N_total"].append(step.output_density.electron_count())
        return step

    with (
        patch.object(scf, "sample_nmto_radials", sample_radials),
        patch.object(scf, "raw_full_potential_corrections", assemble_corrections),
        patch.object(scf, "_solve_nmto_iteration", solve_iteration),
    ):
        result = scf.run_nmto_scf(problem, comm=comm)
    arrays = {name: np.stack(rows) for name, rows in history.items()}
    arrays["E_tot"] = result.energy_history
    arrays["density_rms"] = result.convergence_history[:, 0]
    return arrays | first


def scaled_error(actual, expected):
    return np.linalg.norm(actual - expected) / max(1.0, np.linalg.norm(expected))


def compare(actual, expected, *, check_radials):
    # Score each jet field and each k matrix separately, not the entire history.
    steps = len(actual["E_tot"])
    print(f"SCF iterations: {steps}; expected 4")
    if steps != 4:
        return False
    for name, values in actual.items():
        if values.shape != expected[name].shape or not np.isfinite(values).all():
            print(f"{name}: invalid shape or non-finite data")
            return False
    errors = {}
    for name in ("H_ref", "S_ref", "delta_H", "eigenvalues"):
        reference = expected[name]
        errors[name] = max(
            scaled_error(values, target)
            for row, ref_row in zip(actual[name], reference, strict=True)
            for values, target in zip(row, ref_row, strict=True)
        )
    for name in ("V_0", *(key for key in expected if key.startswith("jets."))):
        errors[name] = max(
            scaled_error(values, target)
            for values, target in zip(actual[name], expected[name], strict=True)
        )
    if check_radials:
        for name in expected:
            if name.startswith(("radial.", "omt.")):
                errors[name] = scaled_error(actual[name], expected[name])
    for name, error in errors.items():
        print(f"{name} scaled: {error:.12g}")
    print("pre-projection anti-Hermitian norms:", actual["antihermitian"].tolist())
    print("density RMS:", actual["density_rms"].tolist())
    passed = max(errors.values()) <= 1e-10
    for name, bound in (("E_tot", 1e-9), ("N_rep", 1e-10)):
        delta = abs(actual[name] - expected[name])
        print(f"{name} max: {delta.max():.12g}; by iteration: {delta.tolist()}")
        passed &= delta.max() <= bound
    # The same electron-count invariants used when freezing the atomic start.
    for name, count in (("N_occ", 8), ("N_total", 12)):
        deviation = abs(actual[name] - count).max()
        print(f"max |{name} - {count}|: {deviation:.12g}")
        passed &= deviation <= 1e-10
    return passed


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--check-radials", action="store_true", help="include P2 well and radial data")
    options = parser.parse_args()
    comm = MPI.COMM_WORLD
    if comm.size not in (1, 2):
        parser.error("the reference archives are for 1 or 2 MPI ranks")
    passed = True
    with TemporaryDirectory() as directory:
        for route in ("spherical-mt", "omt"):
            problem = diamond_input(route, Path(directory))
            actual = replay(problem, comm, check_radials=options.check_radials)
            if comm.rank == 0:
                path = DATA / f"{route}-mpi{comm.size}.npz"
                print(f"G-FPNMTO-R1 {path.name} vs c6536149 / f79d2cee")
                with np.load(path) as expected:
                    passed &= compare(actual, expected, check_radials=options.check_radials)
    if comm.rank == 0:
        print("DIGIT / PASS" if passed else "DIGIT / FAIL")
        if not passed:
            raise SystemExit(1)
