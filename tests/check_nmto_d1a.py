"""One-shot V3-D1a checks. Rehearsal uses only a private two-site archive pair.

Run first-step, checks, shared (two MPI ranks), then images. Each phase
writes an exclusive report in the pre-created mode-specific directory.
There is no implicit mode, solver retry, control rebuild or box driver.
"""

import argparse
from contextlib import ExitStack
from dataclasses import replace
from hashlib import file_digest
from importlib.metadata import version
import json
from pathlib import Path
import resource
import subprocess
import sys
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

import libmuffintin._native as native
import numpy as np
from scipy.special import expit

import bdmk_fixture as fixture
from nmto_d1a_images import image_diagnostic
from nmto_d1a_jumps import check_jumps
from nmto_d1a_report import (
    CHARGE_TOL, CONTRACT_SHA256, NATIVE_SHA256, OCCUPATION_TOL, SHARED_TOL,
    Report, make_probes,
)
from nmto_d1a_trace import check_trace, check_values
from pymuffintin.mto import scf
from pymuffintin.mto.parallel import NmtoParallel
from pymuffintin.mto.periodic import PeriodicUswGeometry, evaluate_energy_nodes
from pymuffintin.mto.periodic_density import PeriodicNmtoBasisEvaluator
from pymuffintin.symmetry import reduce_regular_kmesh


def _digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _freeze(path, split, report):
    start = perf_counter()
    fixture.freeze(path, usw_split=split, rehearsal=report.mode == "rehearsal")
    report.emit("first corrected regional-fft step and archive", split=split,
                seconds=perf_counter() - start, path=str(path), bytes=path.stat().st_size)


def _load_control(path, digest, report):
    # Only the private rehearsal control gets a substitute identity. Formal
    # replay always uses the committed path and digest in bdmk_fixture.
    if report.mode == "rehearsal":
        with (patch.object(fixture, "ARCHIVE", path),
              patch.object(fixture, "UNTAGGED_CONTROL_SHA256", digest)):
            return fixture.load_diamond()
    return fixture.load_diamond()


def _replay(path, split, ev, matrices, report):
    with np.load(path, allow_pickle=False) as data:
        for key in data.files:
            report.finite(f"{split} {key}", data[key])
        report.emit(f"{split} finite archive", arrays=len(data.files))
        (samples,) = ev.periodic_samples
        geometry = samples[0].geometry
        tags = {"reader": geometry.usw_split}
        if split == "reference":
            report.require("untagged control", "usw_split" not in data)
        else:
            for key in ("usw_split", "geometry_split", "recipe_split"):
                tags[key] = data[key].item()
            rehearsal = report.mode == "rehearsal"
            report.require("case", data["rehearsal"].item() == rehearsal and
                           len(geometry.sites) == (2 if rehearsal else 8) and
                           (rehearsal or len(ev._symmetry_operations()) == 192),
                           sites=len(geometry.sites), operations=len(ev._symmetry_operations()),
                           k=geometry.k.tolist(), free_energies=ev.interstitial_energies.tolist())
        report.require(f"{split} provenance", set(tags.values()) == {split}, **tags)
        raw = ev.raw_density(data["replay_points"], matrices)
        report.replay(f"{split} live/archive raw density", raw, data["replay_raw_density"])
        report.record(f"{split} raw density", raw)
        occupied = float(np.sum(data["occupations"] * ev.k_weights[:, None]))
        if split == "reference" and report.mode == "formal":
            # Rounded historical record, not a new projection of the control.
            represented = 32.18803439
            report.emit("reference historical costs", available=False)
            report.emit("reference counts", occupied=occupied, represented=represented,
                        normalization=occupied / represented, source="tests/data/bdmk/README.md (rounded)")
        else:
            report.emit(f"{split} counts", occupied=occupied, represented=data["represented_count"].item(),
                        normalization=data["normalization"].item())
        return data["eigenvalues"]


def _invariants(path, ev, matrices, report):
    target = 8 if report.mode == "rehearsal" else 32
    with np.load(path, allow_pickle=False) as data:
        for key in ("chemical_potential", "core_count", "occupied_count", "reference_constant",
                    "reference_rms", "correction_antihermitian_norms"):
            report.record(key, data[key])
        represented = data["represented_count"].item()
        report.require("positive represented valence", represented > 0, electrons=represented)
        overlap = np.stack([r.overlap for r in ev.results])
        spectrum = np.linalg.eigvalsh(overlap)
        report.record("overlap spectrum", spectrum)
        report.require("positive overlap", spectrum.min() > 0,
                       index=list(map(int, np.unravel_index(np.argmin(spectrum), spectrum.shape))),
                       minimum=float(spectrum.min()),
                       maximum=float(spectrum.max()))
        report.record("overlap condition (2-norm)", np.linalg.cond(overlap))
        occupations = data["occupations"]
        invalid = np.argwhere((occupations < 0) | (occupations > 2))
        report.require("occupation range", not len(invalid), invalid=invalid.tolist(),
                       minimum=float(occupations.min()), maximum=float(occupations.max()))
        expected = 2 * expit((data["chemical_potential"] - data["eigenvalues"]) / .02)
        report.absolute("Fermi occupations", occupations, expected, OCCUPATION_TOL)
        count = np.sum(ev.k_weights[:, None] * occupations)
        trace = np.einsum("k,kab,kba->", ev.k_weights, matrices, overlap)
        report.absolute("weighted occupations", count, target, CHARGE_TOL)
        report.absolute("weighted trace(P S_overlap)", trace, target, CHARGE_TOL)
        report.absolute("normalized regional valence before core", data["normalized_count"],
                        target, CHARGE_TOL)


def _first_step(control, candidate, report):
    report.section = "1"
    if report.mode == "rehearsal":
        _freeze(control, "reference", report)
    control_sha = _digest(control)
    if report.mode == "formal":
        report.require("control SHA-256", control_sha == fixture.UNTAGGED_CONTROL_SHA256,
                       sha256=control_sha)
    else:
        report.emit("private rehearsal control SHA-256", sha256=control_sha)
    old, old_p = _load_control(control, control_sha, report)
    baseline = _replay(control, "reference", old, old_p, report)
    _freeze(candidate, "first-moment", report)
    candidate_sha = _digest(candidate)
    report.emit("first-moment SHA-256", sha256=candidate_sha)
    ev, matrices = fixture.load_first_moment(candidate)
    bands = _replay(candidate, "first-moment", ev, matrices, report)
    report.emit("check 1", verdict="PASS")
    report.section = "4"
    _invariants(candidate, ev, matrices, report)
    report.emit("check 4", verdict="PASS")
    report.section = "band observations"
    for name, values in (("reference", baseline), ("first-moment", bands),
                         ("first-moment minus reference", bands - baseline)):
        report.record(f"{name} bands [Ha]", values)
        for window, subset in (("valence", values[:, :2 * len(ev.site_fractional)]),
                               ("full", values)):
            report.emit(f"{name} {window} [Ha]", count=subset.shape[-1],
                        minimum=float(subset.min()), maximum=float(subset.max()),
                        max_abs=float(np.max(np.abs(subset))))
    return control_sha, candidate_sha


def _points(ev):
    wrapped, _, shifted = make_probes(ev)
    return np.vstack((wrapped, shifted.reshape(-1, 3)))


def _checks(control, control_sha, ev, matrices, report):
    report.section = "2"
    references = check_trace(ev, report)
    report.emit("check 2", verdict="PASS")
    report.section = "3 serial first-moment"
    check_values(ev, _points(ev), references, report)
    check_jumps(ev, matrices, report)
    report.emit("check 3 serial", verdict="PASS")
    report.section = "reference fifth jumps"
    check_jumps(*_load_control(control, control_sha, report), report)


def _compare_basis(ev, shared, matrices, report):
    points = _points(ev)
    (serial_nodes,) = ev.periodic_samples
    (shared_nodes,) = shared.periodic_samples
    serial_values = evaluate_energy_nodes(serial_nodes, points)
    shared_values = evaluate_energy_nodes(shared_nodes, points)
    for i, (dist, serial) in enumerate(zip(shared_nodes, serial_nodes, strict=True)):
        for key in ("boundary_inverse", "slope", "slope_derivative"):
            report.compare(f"node {i} {key}", getattr(dist, key), getattr(serial, key), SHARED_TOL)
        report.compare(f"node {i} values", shared_values[i], serial_values[i], SHARED_TOL)
    large, small, pieces = shared.basis_values_and_shell_pieces(points, 0)
    ref_large, ref_small, ref_pieces = ev.basis_values_and_shell_pieces(points, 0)
    report.compare("augmented large", large, ref_large, SHARED_TOL)
    report.compare("augmented small", small, ref_small, SHARED_TOL)
    report.require("shell piece count", len(pieces) == len(ref_pieces),
                   count=len(pieces), expected=len(ref_pieces))
    for i, (actual, expected) in enumerate(zip(pieces, ref_pieces, strict=True)):
        label = f"shell {i}"
        report.require(f"{label} indices", actual[0] == expected[0] and
                       np.array_equal(actual[1], expected[1]), site=int(actual[0]),
                       indices=actual[1].tolist(), expected_site=int(expected[0]),
                       expected_indices=expected[1].tolist())
        for key, x, y in zip(("distance", "large", "small"), actual[2:], expected[2:], strict=True):
            report.compare(f"{label} {key}", x, y, SHARED_TOL)
    report.compare("raw density", shared.raw_density(points, matrices),
                   ev.raw_density(points, matrices), SHARED_TOL)


def _shared(path, ev, matrices, comm, report):
    report.section = "3 shared"
    g = ev.periodic_samples[0][0].geometry
    with np.load(path, allow_pickle=False) as data:
        reduction = reduce_regular_kmesh(ev.symmetry, tuple(data["k_mesh"].tolist()),
                                         tuple(data["k_shift"].tolist()))
        # Rebuild just the shared geometry and node arrays, never the native
        # start, radial functions, Lagrange matrices or occupied band problem.
        problem = SimpleNamespace(
            settings=SimpleNamespace(l_max=1, reciprocal_cutoff=g.g_cutoff,
                                     reference_energy=g.reference_energy,
                                     lattice_sum_radius=g.lattice_radius, usw_split=g.usw_split),
            lattice=ev.direct_lattice, fractional_positions=ev.site_fractional,
            muffin_tin_radii=ev.muffin_tin_radii, g_vectors=data["g_vectors"],
            density_l_max=int(data["density_l_max"]), symmetry_dataset=ev.symmetry,
            k_mesh_reduction=reduction,
        )
    with NmtoParallel(comm) as parallel:
        report.require("two ranks on one host", parallel.size == parallel.node.Get_size() == 2)
        geometries, _, _ = scf._prepare_periodic_basis(problem, parallel)
        packed = scf._periodic_samples(geometries, ev.interstitial_energies, parallel)
        with parallel.local_stage():
            report.record("shared bytes", sum(a.nbytes for a, _ in parallel._windows.values()))
            _compare_basis(ev, replace(ev, periodic_samples=packed), matrices, report)
    report.emit("check 3", verdict="PASS")


def _images(control, control_sha, ev, matrices, report):
    for split, (basis, density) in (("reference", _load_control(control, control_sha, report)),
                                    ("first-moment", (ev, matrices))):
        report.section = f"images {split}"
        image_diagnostic(basis, density, _points(basis), report)
        report.emit("images", verdict="REPORTED (not a hard check)")


def _provenance(args, report):
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    status = subprocess.check_output(["git", "status", "--porcelain"], text=True)
    report.require("source revision", revision == args.revision and not status,
                   revision=revision, status=status, interpreter=sys.executable, python=sys.version,
                   command=sys.orig_argv, versions={p: version(p) for p in
                       ("libmuffintin", "numpy", "scipy", "spglib", "finufft", "mpi4py", "opt_einsum")})
    for label, path, expected in (
        ("proposal", args.packet / "acceptance.md", CONTRACT_SHA256),
        ("libmuffintin 03e4fc14b4e0554b38e07cb95c738e4fc1cfa27e", Path(native.__file__), NATIVE_SHA256),
    ):
        actual = _digest(path)
        report.require(label, actual == expected, path=str(path), sha256=actual)


def _previous(out, phase, report, revision):
    previous = {"checks": ("first-step",), "shared": ("checks",),
                "images": ("shared-0", "shared-1")}[phase]
    for name in previous:
        last = json.loads((out / f"{name}.jsonl").read_text().splitlines()[-1])
        report.require(f"completed {name}", last["name"] == "COMPLETE" and
                       last["revision"] == revision and last["mode"] == report.mode)
    return last


def _counter(stack, cls, name):
    original = getattr(cls, name)
    totals = {}

    def counted(self, points, *args, **kwargs):
        geometry = self if cls is PeriodicUswGeometry else self.periodic_samples[0][0].geometry
        stats = totals.setdefault(geometry.usw_split, dict(calls=0, points=0, seconds=0.))
        t = perf_counter()
        result = original(self, points, *args, **kwargs)
        stats["calls"] += 1
        stats["points"] += len(points)
        stats["seconds"] += perf_counter() - t
        return result

    stack.enter_context(patch.object(cls, name, counted))
    return totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("rehearsal", "formal"))
    parser.add_argument("phase", choices=("first-step", "checks", "shared", "images"))
    parser.add_argument("--packet", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    args = parser.parse_args()
    out = args.packet / ("rehearsal" if args.mode == "rehearsal" else "run")
    control = out / "control.npz" if args.mode == "rehearsal" else fixture.ARCHIVE
    candidate = out / "first-moment.npz"
    label = args.phase
    if args.phase == "shared":
        from mpi4py import MPI
        comm = MPI.COMM_WORLD
        label += f"-{comm.Get_rank()}"
    report = Report(out / f"{label}.jsonl", args.mode)
    start = perf_counter()
    with ExitStack() as stack:
        stack.callback(report.stream.close)
        report.section = label
        _provenance(args, report)
        counters = {
            name: _counter(stack, cls, name) for cls, name in (
                (PeriodicUswGeometry, "reference_values"),
                (PeriodicNmtoBasisEvaluator, "raw_density"),
                (PeriodicNmtoBasisEvaluator, "_evaluate_basis"),
            )
        }
        if args.phase == "first-step":
            control_sha, candidate_sha = _first_step(control, candidate, report)
        else:
            previous = _previous(out, args.phase, report, args.revision)
            control_sha, candidate_sha = _digest(control), _digest(candidate)
            report.require("unchanged archives", control_sha == previous["control_sha256"] and
                           candidate_sha == previous["candidate_sha256"],
                           control_sha256=control_sha, candidate_sha256=candidate_sha)
            ev, matrices = fixture.load_first_moment(candidate)
            if args.phase == "checks":
                _checks(control, control_sha, ev, matrices, report)
            elif args.phase == "shared":
                _shared(candidate, ev, matrices, comm, report)
            else:
                _images(control, control_sha, ev, matrices, report)
        report.section = label
        report.emit("COMPLETE", revision=args.revision, control_sha256=control_sha,
                    candidate_sha256=candidate_sha, seconds=perf_counter() - start,
                    peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                    sampling=counters)


if __name__ == "__main__":
    main()
