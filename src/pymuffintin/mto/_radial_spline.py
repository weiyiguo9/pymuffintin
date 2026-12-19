"""Quintic radial interpolation and endpoint constraints on nonuniform meshes."""

from __future__ import annotations

import numpy as np
from scipy.interpolate import BSpline, make_interp_spline

from ..contracts import ComplexArray, FloatArray
from ..tensor import solve


def endpoint_derivatives(
    mesh: FloatArray, values: FloatArray | ComplexArray, *, right: bool
) -> FloatArray | ComplexArray:
    """First and second radial derivatives from five points on the interior side."""
    edge = slice(-1, -6, -1) if right else slice(0, 5)
    radii = mesh[edge]
    samples = values[..., edge]
    span = radii[-1] - radii[0]
    powers = np.vander((radii - radii[0]) / span, increasing=True)
    # Center the values before differencing on the very short origin intervals.
    weights = solve(powers.T, np.eye(5)[:, 1:3] * [1.0, 2.0])
    return ((samples - samples[..., :1]) @ weights) / [span, span**2]


def radial_ode_derivatives(
    l: int, radius: float, energies: FloatArray,
    potential: float, potential_slope: float, jets: FloatArray,
) -> FloatArray:
    """Return u' and u'' at the native outer boundary from the scalar radial ODE.

    With P = r u and Q = r u' / M, the solver uses
    Q' = -Q/r + (l(l+1)/(M r²) + V - E) P and M' = -V'/c².
    """
    value, slope, inverse_mass, inverse_c = jets[:, [0, 1, 4, 6]].T
    curvature = (
        (l * (l + 1) / radius**2 + (potential - energies) / inverse_mass) * value
        - (2.0 / radius + inverse_mass * inverse_c**2 * potential_slope) * slope
    )
    return np.column_stack((slope, curvature))


def clamped_radial_spline(
    mesh: FloatArray,
    values: FloatArray | ComplexArray,
    outer_derivatives: FloatArray | None = None,
) -> BSpline:
    """Interpolate on the last axis, with every interior mesh point a simple knot."""
    left = endpoint_derivatives(mesh, values, right=False)
    right = (
        endpoint_derivatives(mesh, values, right=True)
        if outer_derivatives is None else outer_derivatives
    )
    return make_interp_spline(
        mesh, values, k=5, axis=-1,
        bc_type=([(1, left[..., 0]), (2, left[..., 1])],
                 [(1, right[..., 0]), (2, right[..., 1])]),
    )


def shell_left_controls(knots: FloatArray, jet: FloatArray) -> FloatArray:
    """Eliminate the first three controls of an open quintic at V0 = 0.

    Subtracting V0 translates all three equally. The last three controls
    are zero; only the controls in between enter the least-squares solve.
    """
    value, slope, curvature = jet
    h1 = knots[1] - knots[0]
    h2 = knots[min(2, len(knots) - 1)] - knots[0]
    second = value + h1 * slope / 5.0
    third = second + h2 * (slope + h1 * curvature / 4.0) / 5.0
    return np.array([value, second, third])
