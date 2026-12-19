"""Sampling of exported muffin-tin regional scalar fields.

The sampler consumes the array dictionary exported by ``libmuffintin`` and
evaluates one Pauli component in Cartesian coordinates.  Interstitial Fourier
coefficients and muffin-tin radial harmonics retain their native conventions;
no new density representation is introduced here.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import pi
from typing import Mapping

import numpy as np
from numpy.typing import NDArray
from scipy.interpolate import BSpline

from .mto._radial_spline import clamped_radial_spline
from .mto.periodic_density import nearest_sites
from .mto.usw import RealHarmonic, complex_spherical_harmonics, real_spherical_harmonics


FloatArray = NDArray[np.float64]
ComplexArray = NDArray[np.complex128]


@dataclass(frozen=True)
class RegionalScalarSampler:
    """Evaluate one exported regional scalar-field component.

    ``direct_lattice`` uses row lattice vectors and ``site_fractional`` uses
    the same primitive-cell fractional convention.  Points may lie in any
    periodic image of the primitive cell.
    """

    direct_lattice: FloatArray
    site_fractional: FloatArray
    muffin_tin_radii: FloatArray
    angular_basis: str
    g_vectors: NDArray[np.int32]
    fourier_coefficients: ComplexArray
    mt_mesh_offsets: NDArray[np.int64]
    mt_mesh_radii: FloatArray
    mt_channel_labels: NDArray[np.int64]
    mt_sample_offsets: NDArray[np.int64]
    mt_coefficients: ComplexArray
    _radial_splines: tuple[BSpline, ...] = field(init=False, repr=False, compare=False)

    @classmethod
    def from_export(
        cls,
        exported: Mapping[str, object],
        direct_lattice: FloatArray,
        site_fractional: FloatArray,
        muffin_tin_radii: FloatArray,
        *,
        component: int = 0,
    ) -> RegionalScalarSampler:
        components = np.asarray(exported["components"], dtype=np.complex128)
        mt_components = np.asarray(exported["mt_components"], dtype=np.complex128)
        if type(component) is not int or not 0 <= component < 4:
            raise ValueError("component must be an integer in [0, 4)")
        return cls(
            direct_lattice=np.asarray(direct_lattice, dtype=np.float64),
            site_fractional=np.asarray(site_fractional, dtype=np.float64),
            muffin_tin_radii=np.asarray(muffin_tin_radii, dtype=np.float64),
            angular_basis=str(exported["angular_basis"]),
            g_vectors=np.asarray(exported["g_vectors"], dtype=np.int32),
            fourier_coefficients=components[component],
            mt_mesh_offsets=np.asarray(exported["mt_mesh_offsets"], dtype=np.int64),
            mt_mesh_radii=np.asarray(exported["mt_mesh_radii"], dtype=np.float64),
            mt_channel_labels=np.asarray(exported["mt_channel_labels"], dtype=np.int64),
            mt_sample_offsets=np.asarray(exported["mt_sample_offsets"], dtype=np.int64),
            mt_coefficients=mt_components[component],
        )

    def __post_init__(self) -> None:
        site_count = len(self.site_fractional)
        if self.direct_lattice.shape != (3, 3):
            raise ValueError("direct_lattice must have shape (3, 3)")
        if self.site_fractional.shape != (site_count, 3):
            raise ValueError("site_fractional must have shape (site, 3)")
        if self.muffin_tin_radii.shape != (site_count,):
            raise ValueError("muffin_tin_radii must contain one radius per site")
        if self.angular_basis not in (
            "complex-condon-shortley",
            "real-tesseral-condon-shortley",
        ):
            raise ValueError(f"unsupported angular basis {self.angular_basis!r}")
        if self.g_vectors.shape != (len(self.fourier_coefficients), 3):
            raise ValueError("g_vectors and fourier_coefficients do not match")
        if self.mt_mesh_offsets.shape != (site_count + 1,):
            raise ValueError("mt_mesh_offsets must contain one range per site")
        if self.mt_channel_labels.ndim != 2 or self.mt_channel_labels.shape[1] != 3:
            raise ValueError("mt_channel_labels must have shape (channel, 3)")
        if self.mt_sample_offsets.shape != (len(self.mt_channel_labels) + 1,):
            raise ValueError("mt_sample_offsets must contain one range per channel")
        if self.mt_sample_offsets[-1] != len(self.mt_coefficients):
            raise ValueError("mt sample offsets do not cover mt_coefficients")

        rows = np.split(self.mt_coefficients, self.mt_sample_offsets[1:-1])
        splines = []
        for site in range(site_count):
            start, stop = self.mt_mesh_offsets[site : site + 2]
            channels = np.flatnonzero(self.mt_channel_labels[:, 0] == site)
            values = np.stack([rows[index] for index in channels])
            splines.append(clamped_radial_spline(self.mt_mesh_radii[start:stop], values))
        object.__setattr__(self, "_radial_splines", tuple(splines))

    def __call__(self, points: FloatArray) -> ComplexArray:
        sample_points = np.asarray(points, dtype=np.float64)
        if sample_points.ndim != 2 or sample_points.shape[1] != 3:
            raise ValueError("points must have shape (point, 3)")
        displacements, sphere_sites = nearest_sites(
            sample_points,
            self.direct_lattice,
            self.site_fractional,
            self.muffin_tin_radii,
            nearest_center=True,
        )
        inside = sphere_sites >= 0
        values = np.empty(len(sample_points), dtype=np.complex128)
        if np.any(~inside):
            reciprocal = 2.0 * pi * np.linalg.inv(self.direct_lattice).T
            g_cartesian = self.g_vectors @ reciprocal
            phases = np.exp(1j * (sample_points[~inside] @ g_cartesian.T))
            values[~inside] = phases @ self.fourier_coefficients
        for site in range(len(self.site_fractional)):
            selected = sphere_sites == site
            if np.any(selected):
                values[selected] = self._sample_muffin_tin(
                    site, displacements[selected]
                )
        return values

    def _sample_muffin_tin(self, site: int, displacements: FloatArray) -> ComplexArray:
        radius = np.linalg.norm(displacements, axis=1)
        channel_indices = np.flatnonzero(self.mt_channel_labels[:, 0] == site)
        channels = tuple(
            RealHarmonic(int(self.mt_channel_labels[index, 1]), int(self.mt_channel_labels[index, 2]))
            for index in channel_indices
        )
        if self.angular_basis == "complex-condon-shortley":
            harmonics = complex_spherical_harmonics(displacements, channels)
        else:
            harmonics = np.asarray(
                real_spherical_harmonics(displacements, channels), dtype=np.complex128
            )
        mesh_start = int(self.mt_mesh_offsets[site])
        mesh_stop = int(self.mt_mesh_offsets[site + 1])
        mesh = self.mt_mesh_radii[mesh_start:mesh_stop]
        radial_values = self._radial_splines[site](np.clip(radius, mesh[0], mesh[-1])).T
        return np.sum(radial_values * harmonics, axis=1)
