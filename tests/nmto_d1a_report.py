"""Fixed V3-D1a tolerances, coordinates and fail-first numerical reporting."""

import json
from pathlib import Path

import numpy as np

CONTRACT_SHA256 = "a599143631ea77c93fe1a6b175f02f1e45548e9f6d90f3e2b16e3cc02c624c28"
NATIVE_SHA256 = "b441dac0196833ca7cf46d8de650bef49785cc072b6ca83a32d9955b67db86f2"
REPLAY_ATOL = 1e-12
REPLAY_RTOL = 1e-11
TRACE_TOL = 2e-9
INVERSE_TOL = 2e-8
STENCIL_STEP = 1e-5
STENCIL_TOL = 2e-7
NODE_TOL = 2e-9
SHARED_TOL = 2e-11
JUMP_TOL = 1e-8
OCCUPATION_TOL = 1e-12
CHARGE_TOL = 1e-10
IMAGE_RADIUS = 36.0
IMAGE_FLAG = 1e-8
RAYS = np.array([[1., 1., 1.], [-1., -1., -1.], [1., 2., 3.]])
RAYS /= np.linalg.norm(RAYS, axis=1)[:, None]


def make_probes(ev):
    """All home probes, site zero unwrapped, and three translated copies."""
    a, s = ev.muffin_tin_radii[0], ev.potential_sphere_radii[0]
    offsets = np.array([a/2, a, (a+s)/2, 2.])[:, None, None] * RAYS
    offsets = np.vstack((np.zeros(3), offsets.reshape(-1, 3)))
    centers = ev.site_fractional @ ev.direct_lattice
    original = centers[:, None, :] + offsets
    wrapped = original.reshape(-1, 3) % ev.direct_lattice[0, 0]
    return wrapped, original[0], original[0] + ev.direct_lattice[:, None, :]


class Report:
    """Append each observation immediately. Preserve the first failing tensors."""

    def __init__(self, path: Path, mode: str):
        self.path = path
        self.mode = mode
        self.section = ""
        self.stream = path.open("x")

    def emit(self, name, **data):
        line = json.dumps(dict(mode=self.mode, section=self.section, name=name, **data),
                          allow_nan=False, ensure_ascii=False)
        print(line, file=self.stream, flush=True)
        print(line, flush=True)

    def require(self, name, ok, **data):
        self.emit(name, verdict="PASS" if ok else "FAIL", **data)
        if not ok:
            raise ValueError(f"{self.section}: {name}")

    def finite(self, name, value):
        arr = np.asarray(value)
        if arr.dtype.kind not in "fc":
            return
        invalid = ~np.isfinite(arr)
        if invalid.any():
            index = np.unravel_index(np.argmax(invalid), arr.shape)
            np.save(self.path.with_suffix(".failure.npy"), arr)
            self.require(name, False, index=list(map(int, index)), nonfinite=str(arr[index]))

    def record(self, name, value):
        self.finite(name, value)
        arr = np.asarray(value)
        if np.iscomplexobj(arr):
            self.emit(name, real=arr.real.tolist(), imag=arr.imag.tolist())
        else:
            self.emit(name, value=arr.tolist())

    def flag(self, name, value, bound):
        self.finite(name, value)
        self.emit(name, value=float(value), bound=bound, concern=bool(value > bound))

    def _compare(self, name, actual, expected, scale, bound, metric):
        x, y = np.broadcast_arrays(actual, expected)
        self.finite(name, x)
        self.finite(name, y)
        error = np.abs(x - y)
        scaled = error / scale
        self.finite(name, scaled)
        index = np.unravel_index(np.argmax(scaled), scaled.shape)
        maximum = float(scaled[index])
        if maximum > bound:
            np.savez(self.path.with_suffix(".failure.npz"), actual=x, expected=y, error=error)
        self.require(name, maximum <= bound, metric=metric, value=maximum, bound=bound,
                     max_abs=float(error.max()), index=list(map(int, index)),
                     actual=str(x[index]), expected=str(y[index]))

    def compare(self, name, actual, expected, bound):
        self._compare(name, actual, expected, max(1., float(np.max(np.abs(expected)))), bound, "D")

    def absolute(self, name, actual, expected, bound):
        self._compare(name, actual, expected, 1., bound, "absolute")

    def replay(self, name, actual, expected):
        self._compare(name, actual, expected, REPLAY_ATOL + REPLAY_RTOL * np.abs(expected),
                      1., "elementwise error / (atol + rtol |reference|)")
