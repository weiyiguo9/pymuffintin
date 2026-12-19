from types import SimpleNamespace

import numpy as np
from scipy.interpolate import BSpline

from pymuffintin.mto.omt import (
    fit_omt_shells,
    nearest_neighbor_distance,
    overlap_fractions,
)
from pymuffintin.mto.potential import fit_omt_radial_wells


def test_radial_extension_uses_the_interior_jet_and_the_fitted_tail() -> None:
    mesh = np.geomspace(0.25, 1.0, 17)
    increment = np.log(4.0) / 16
    interior = mesh**4 - 2.0 * mesh
    outer = np.exp(3 * increment)
    distances = np.linspace(1.01, 1.8, 32)
    samples = SimpleNamespace(
        site_centers=np.zeros((1, 3)), radii=(mesh,), spherical=(interior,),
        interstitial_points=distances[:, None] * [1.0, 0.0, 0.0],
        interstitial_values=np.zeros_like(distances), volume_weight=1.0,
        full_potential=(interior[:, None],),
        sphere_points=lambda site: mesh[:, None] * [1.0, 0.0, 0.0],
        sphere_weights=lambda site: np.ones_like(mesh),
    )
    fit, meshes, wells = fit_omt_radial_wells(
        5.0 * np.eye(3), np.array([1.0]), np.array([outer]), np.array([increment]), samples
    )
    spline = fit.shell_splines[0]
    np.testing.assert_allclose(
        [spline(1.0) + fit.constant, spline(1.0, 1), spline(1.0, 2)],
        [-1.0, 2.0, 12.0], rtol=0.0, atol=1e-10,
    )
    np.testing.assert_array_equal(wells[0][:len(mesh)], interior)
    np.testing.assert_array_equal(
        wells[0][len(mesh):], fit.constant + spline(meshes[0][len(mesh):])
    )


def test_fit_omt_shells_without_interior_knots_recovers_the_hermite_quintic() -> None:
    constant = -0.3
    samples = np.array([1.125, 1.5, 1.875, 2.5])
    x = samples - 1.0
    values = constant + np.where(x <= 1.0, (-0.5 - x + x**2) * (1.0 - x)**3, 0.0)
    fit = fit_omt_shells(
        lattice=6.0 * np.eye(3),
        centers=np.zeros((1, 3)),
        hard_radii=np.array([1.0]),
        potential_radii=np.array([2.0]),
        shell_knots=(np.array([1.0, 2.0]),),
        hard_sphere_jets=np.array([[constant - 0.5, 0.5, 5.0]]),
        interstitial_points=samples[:, None] * np.array([1.0, 0.0, 0.0]),
        interstitial_values=values,
        interstitial_weights=np.ones(len(samples)),
    )

    radii = np.linspace(1.0, 2.0, 21)
    x = radii - 1.0
    expected = (-0.5 - x + x**2) * (1.0 - x)**3
    np.testing.assert_allclose(fit.constant, constant, rtol=0.0, atol=1e-14)
    np.testing.assert_allclose(fit.shell_potential(0, radii), expected, rtol=0.0, atol=1e-13)
    np.testing.assert_array_equal(fit.shell_potential(0, np.array([0.9, 2.1])), 0.0)


def test_weighted_fit_recovers_periodic_overlapping_shells_and_endpoint_jets() -> None:
    lattice = 6.0 * np.eye(3)
    centers = np.array([[0.0, 0.0, 0.0], [3.7, 0.0, 0.0]])
    hard = np.array([1.0, 1.0])
    outer = np.array([1.6, 1.6])
    knots = (np.array([1.0, 1.2, 1.4, 1.6]), np.array([1.0, 1.25, 1.6]))
    constant = -0.3
    coefficients = (
        [-0.5, -0.45, -0.31, -0.35, -0.1, 0.0, 0.0, 0.0],
        [-0.3, -0.33, -0.29, -0.25, 0.0, 0.0, 0.0],
    )
    splines = tuple(
        BSpline(np.r_[np.repeat(nodes[0], 6), nodes[1:-1], np.repeat(nodes[-1], 6)], c, 5)
        for nodes, c in zip(knots, coefficients, strict=True)
    )
    pinned = np.array([[spline(1.0, nu=j) for j in range(3)] for spline in splines])
    pinned[:, 0] += constant

    # The first point is inside site 0 and inside site 1's shell. The second
    # point is in the interstitial overlap, across the periodic boundary.
    rng = np.random.default_rng(3)
    points = np.vstack(([[5.2, 0.0, 0.0], [4.85, 0.0, 0.0]], rng.uniform(0.0, 6.0, (1024, 3))))
    displacements = points[:, None, :] - centers[None, :, :]
    displacements -= np.rint(displacements / 6.0) * 6.0
    distances = np.linalg.norm(displacements, axis=2)
    interstitial = np.all(distances > hard, axis=1)
    inside = ~interstitial
    truth = np.full(len(points), constant)
    for site, spline in enumerate(splines):
        radii = distances[:, site]
        shell = (radii >= hard[site]) & (radii <= outer[site])
        truth[shell] += spline(radii[shell])

    weights = 1.0 + points[:, 0] / 6.0
    interstitial_values = truth[interstitial].copy()
    interstitial_weights = weights[interstitial].copy()
    interstitial_values[0] += 1.0
    interstitial_weights[0] = 0.0
    fit = fit_omt_shells(
        lattice=lattice,
        centers=centers,
        hard_radii=hard,
        potential_radii=outer,
        shell_knots=knots,
        hard_sphere_jets=pinned,
        interstitial_points=points[interstitial],
        interstitial_values=interstitial_values,
        interstitial_weights=interstitial_weights,
        sphere_points=points[inside],
        sphere_residuals=truth[inside] - constant,
        sphere_weights=weights[inside],
    )

    assert fit.has_any_shell
    np.testing.assert_allclose(fit.constant, constant, rtol=0.0, atol=1e-11)
    np.testing.assert_allclose(fit.diagnostics.weighted_rms, 0.0, atol=1e-11)
    np.testing.assert_allclose(fit.diagnostics.maximum_overlap_fraction, 3.2 / 2.3 - 1.0)
    np.testing.assert_allclose(fit.tail_field(points + lattice[0]), truth, rtol=0.0, atol=1e-11)
    for site, expected in enumerate(splines):
        radii = np.linspace(hard[site], outer[site], 21)
        np.testing.assert_allclose(
            fit.shell_potential(site, radii), expected(radii), rtol=0.0, atol=1e-11
        )
        fitted = fit.shell_splines[site]
        assert fitted is not None
        endpoints = radii[[0, -1]]
        for derivative, atol in enumerate((1e-13, 1e-12, 1e-10)):
            left = pinned[site, derivative] - (fit.constant if derivative == 0 else 0.0)
            np.testing.assert_allclose(
                fitted(endpoints, nu=derivative), [left, 0.0], rtol=0.0, atol=atol
            )


def test_fit_omt_shells_without_shells_returns_the_weighted_interstitial_mean() -> None:
    lattice = 5.0 * np.eye(3)
    centers = np.array([[2.5, 2.5, 2.5]])
    values = np.array([-0.1, -0.3, 0.2])
    weights = np.array([1.0, 2.0, 1.0])
    fit = fit_omt_shells(
        lattice=lattice,
        centers=centers,
        hard_radii=np.array([1.0]),
        potential_radii=np.array([1.0]),
        shell_knots=(np.array([1.0]),),
        hard_sphere_jets=np.array([[-0.9, 0.1, 0.3]]),
        interstitial_points=np.array([[0.1, 0.1, 0.1], [4.0, 0.2, 0.3], [0.5, 4.0, 4.0]]),
        interstitial_values=values,
        interstitial_weights=weights,
    )
    assert not fit.has_any_shell
    assert fit.shell_splines == (None,)
    np.testing.assert_allclose(fit.constant, np.sum(values * weights) / np.sum(weights))
    np.testing.assert_array_equal(fit.shell_potential(0, np.array([0.5, 1.0, 1.5])), 0.0)


def test_overlap_fraction_uses_the_exact_nearest_periodic_image_formula() -> None:
    lattice = np.diag([4.0, 5.0, 6.0])
    centers = np.array([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]])
    radii = np.array([0.8, 0.7])
    fractions = overlap_fractions(lattice, centers, radii)

    np.testing.assert_allclose(fractions[0, 1], (0.8 + 0.7) / 1.0 - 1.0)
    np.testing.assert_allclose(fractions[0, 0], 2.0 * 0.8 / 4.0 - 1.0)
    np.testing.assert_allclose(fractions[1, 1], 2.0 * 0.7 / 4.0 - 1.0)


def test_nearest_neighbor_distance_uses_exact_periodic_images() -> None:
    a = 6.742
    lattice = a * np.array([[0.0, 0.5, 0.5], [0.5, 0.0, 0.5], [0.5, 0.5, 0.0]])
    centers = np.array([[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]]) @ lattice
    np.testing.assert_allclose(nearest_neighbor_distance(lattice, centers), a * np.sqrt(3.0) / 4.0)
    np.testing.assert_allclose(nearest_neighbor_distance(4.0 * np.eye(3), np.zeros((1, 3))), 4.0)
