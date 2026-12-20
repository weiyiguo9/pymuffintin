import numpy as np
from numpy.polynomial import Polynomial
from scipy.integrate import quad_vec

from pymuffintin.mto.full_potential import RegionalPotentialField
from pymuffintin.mto.omt import (
    OmtFitMoments,
    fit_omt_shells,
    nearest_neighbor_distance,
    overlap_fractions,
    radial_basis,
)
from pymuffintin.mto.omt_projection import project_omt_field, radial_moments
from pymuffintin.mto.potential import fit_omt_radial_wells
from pymuffintin.mto.usw import RealHarmonic


def _one_site_fit(knots, jet, constant, tail):
    # The target is constant + tail on the shell and constant beyond it.
    nodes, weights = np.polynomial.legendre.leggauss(20)
    half = np.diff(knots)[:, None] / 2
    r = knots[:-1, None] + half * (1 + nodes)
    measure = 4 * np.pi * r**2 * half * weights
    exterior = 6**3 - (4 * np.pi / 3) * knots[-1]**3
    values = constant + tail(r)
    moments = OmtFitMoments(
        exterior * constant + np.sum(measure * values),
        exterior * constant**2 + np.sum(measure * values**2),
        (radial_moments(knots, lambda radii: constant + tail(radii)),),
    )
    return fit_omt_shells(
        lattice=6.0 * np.eye(3), centers=np.zeros((1, 3)), hard_radii=knots[:1],
        potential_radii=knots[-1:], shell_knots=(knots,), hard_sphere_jets=jet[None],
        moments=moments,
    )


def test_septic_fit_is_independent_of_the_native_sampling_mesh() -> None:
    width = 0.5
    constant = -0.25
    x = Polynomial([0.0, 1.0])
    tail = (1 - x)**3 * (-0.7 + 0.25*x - 0.1*x**2 + 0.8*x**3 - 0.55*x**4)
    jet = np.array([tail.deriv(j)(0.0) / width**j for j in range(3)])
    jet[0] += constant
    grid = np.linspace(1.0, 1.5, 257)
    for count in (2, 7, 17):
        fit = _one_site_fit(
            np.geomspace(1.0, 1.5, count), jet, constant, lambda r: tail((r - 1) / width)
        )
        spline = fit.shell_splines[0]
        assert spline.k == 7
        np.testing.assert_array_equal(np.unique(spline.t), [1.0, 1.5])
        np.testing.assert_allclose(fit.constant, constant, rtol=0, atol=1e-13)
        np.testing.assert_allclose(spline(grid), tail((grid - 1) / width), rtol=0, atol=1e-12)
        for j, atol in enumerate((1e-13, 1e-12, 1e-10)):
            np.testing.assert_allclose(
                spline([1.0, 1.5], nu=j), [jet[j] - (fit.constant if j == 0 else 0), 0],
                rtol=0, atol=atol,
            )


def test_radial_extension_uses_the_interior_jet_and_the_fitted_tail() -> None:
    mesh = np.geomspace(0.25, 1.0, 17)
    increment = np.log(4.0) / 16
    interior = mesh**4 - 2.0 * mesh
    outer = np.exp(3 * increment)
    field = RegionalPotentialField(
        g_vectors=np.zeros((1, 3), dtype=int), raw_coefficients=np.zeros(1, complex),
        radii=(mesh,), channels=((RealHarmonic(0, 0),),),
        mt_coefficients=(np.sqrt(4 * np.pi) * interior[None],),
        angular_basis="real-tesseral-condon-shortley",
    )
    fit, meshes, wells = fit_omt_radial_wells(
        5.0 * np.eye(3), np.zeros((1, 3)), np.array([1.0]), np.array([outer]),
        np.array([increment]), field,
    )
    spline = fit.shell_splines[0]
    np.testing.assert_allclose(
        [spline(1.0) + fit.constant, spline(1.0, 1), spline(1.0, 2)],
        [-1.0, 2.0, 12.0], rtol=0.0, atol=1e-10,
    )
    np.testing.assert_array_equal(wells[0][:len(mesh)], field.spherical[0])
    np.testing.assert_array_equal(
        wells[0][len(mesh):], fit.constant + spline(meshes[0][len(mesh):])
    )


def test_single_sampling_panel_recovers_a_hermite_quintic() -> None:
    def tail(r):
        x = r - 1.0
        return (-0.5 - x + x**2) * (1.0 - x)**3

    constant = -0.3
    fit = _one_site_fit(
        np.array([1.0, 2.0]), np.array([constant - 0.5, 0.5, 5.0]), constant, tail
    )
    radii = np.linspace(1.0, 2.0, 21)
    np.testing.assert_allclose(fit.constant, constant, rtol=0.0, atol=1e-14)
    np.testing.assert_allclose(fit.shell_potential(0, radii), tail(radii), rtol=0.0, atol=1e-13)
    np.testing.assert_array_equal(fit.shell_potential(0, np.array([0.9, 2.1])), 0.0)


def test_off_axis_lens_integrates_the_cubic_solid_harmonic_and_removes_raw_field() -> None:
    # One [111] neighbour. In its hard sphere the nonspherical target is
    # t^4 K4 = x^4+y^4+z^4 - 3 t^4/5, in the laboratory frame.
    axis = np.ones(3) / np.sqrt(3)
    d = 2.3
    centers = np.array([np.zeros(3), d * axis])
    mesh = np.geomspace(0.1, 1.0, 17)
    knots = np.array([1.0, 1.2, 1.4, 1.6])
    monopole = RealHarmonic(0, 0)
    field = RegionalPotentialField(
        g_vectors=np.array([[0, 0, 0], [1, 1, 1], [-1, -1, -1]]),
        raw_coefficients=np.array([0.3, 0.14, 0.14], complex),
        radii=(mesh, mesh),
        channels=((monopole,), (monopole, RealHarmonic(4, 0), RealHarmonic(4, 4))),
        mt_coefficients=(
            np.zeros((1, len(mesh)), complex),
            np.array([0, 4 * np.sqrt(np.pi) / 15, 4 * np.sqrt(np.pi / 35) / 3])[:, None]
            * mesh**4,
        ),
        angular_basis="real-tesseral-condon-shortley",
    )
    moments = project_omt_field(
        field, 6 * np.eye(3), centers, np.ones(2), (knots, np.ones(1))
    )
    # Independent cylindrical integral: raw below the cap and the actual
    # Cartesian polynomial above it. No Y_lm rotation or Bessel reduction.
    nodes, weights = np.polynomial.legendre.leggauss(14)
    phi = 2 * np.pi * np.arange(12) / 12
    first = np.array([1.0, -1.0, 0.0]) / np.sqrt(2)
    ring = np.cos(phi[:, None]) * first + np.sin(phi[:, None]) * np.cross(axis, first)
    basis = radial_basis(knots)

    def integrand(r):
        cut = min(r, (r**2 + d**2 - 1) / (2 * d))
        z = -r + (cut + r) * (1 + nodes) / 2
        raw = 0.3 + 0.28 * np.cos(2 * np.pi * np.sqrt(3) / 6 * z)
        z = cut + (r - cut) * (1 + nodes[:, None]) / 2
        xyz = (z - d)[..., None] * axis + np.sqrt(r**2 - z**2)[..., None] * ring
        solid = (xyz**4).sum(axis=2) - 0.6 * (xyz**2).sum(axis=2)**2
        axial = (cut + r) * raw + (r - cut) * solid.mean(axis=1)
        return np.pi * r * basis(r) * (weights @ axial)

    exact, _ = quad_vec(integrand, 1.0, 1.6, points=[1.2, d - 1, 1.4], epsabs=1e-13)
    np.testing.assert_allclose(moments.shell_moments[0], exact, rtol=0, atol=1e-11)
    assert not moments.shell_moments[1].size


def test_continuous_fit_recovers_periodic_overlapping_shells_and_endpoint_jets() -> None:
    lattice = 6.0 * np.eye(3)
    centers = np.array([[0.0, 0.0, 0.0], [3.7, 0.0, 0.0]])
    hard = np.array([1.0, 1.0])
    outer = np.array([1.6, 1.6])
    knots = (np.array([1.0, 1.2, 1.4, 1.6]), np.array([1.0, 1.25, 1.6]))
    constant = -0.3
    # Independent septic targets in the normalized radial coordinate.
    x = Polynomial([0.0, 1.0])
    splines = (
        (1 - x)**3 * (-0.5 - 0.6*x - 0.3*x**2 + 0.2*x**3 - 0.1*x**4),
        (1 - x)**3 * (-0.3 - 0.7*x + 0.4*x**2 - 0.3*x**3 + 0.2*x**4),
    )
    width = outer[0] - hard[0]
    pinned = np.array([
        [spline.deriv(j)(0.0) / width**j for j in range(3)] for spline in splines
    ])
    pinned[:, 0] += constant

    # Construct the continuous moments independently. The only overlap
    # is across the periodic face. On a shell the other well contributes
    # its spherical mean, and V0 is absent in the neighbouring hard ball.
    d = 2.3
    shell_moments = []
    first = constant * (6**3 - 2 * 4 * np.pi / 3)
    tail_inner_product = 0.0
    for site, nodes in enumerate(knots):
        # Antiderivative in x of t v_other(t) dt with t = 1 + width*x.
        primitive = ((1 + width*x) * splines[1 - site] * width).integ()
        basis = radial_basis(nodes)

        def integrand(r):
            low = max(1.0, d - r)
            integral = primitive(1.0) - primitive((low - 1) / width)
            fraction = 1 - max(0, 1 - (d - r)**2) / (4 * d * r)
            own = splines[site]((r - 1) / width)
            mean = own + constant * fraction + integral / (2 * d * r)
            return 4 * np.pi * r**2 * np.r_[own * fraction, own * mean, basis(r) * mean]

        cuts = np.r_[nodes, d - knots[1 - site]]
        values, _ = quad_vec(integrand, 1, 1.6, points=cuts, epsabs=1e-13)
        first += values[0]
        tail_inner_product += values[1]
        shell_moments.append(values[2:])
    squared = constant * first + tail_inner_product
    fit = fit_omt_shells(
        lattice=lattice, centers=centers, hard_radii=hard, potential_radii=outer,
        shell_knots=knots, hard_sphere_jets=pinned,
        moments=OmtFitMoments(first, squared, tuple(shell_moments)),
    )

    assert fit.has_any_shell
    np.testing.assert_allclose(fit.constant, constant, rtol=0.0, atol=1e-11)
    np.testing.assert_allclose(fit.diagnostics.maximum_overlap_fraction, 3.2 / 2.3 - 1.0)
    points = np.array([[5.2, 0.0, 0.0], [4.85, 0.0, 0.0]])
    expected = constant + splines[1](np.array([0.5, 0.15]) / width)
    expected[1] += splines[0](0.15 / width)
    np.testing.assert_allclose(fit.tail_field(points + lattice[0]), expected, rtol=0, atol=1e-11)
    for site, expected in enumerate(splines):
        radii = np.linspace(hard[site], outer[site], 21)
        np.testing.assert_allclose(
            fit.shell_potential(site, radii), expected((radii - 1) / width), rtol=0, atol=1e-11
        )
        fitted = fit.shell_splines[site]
        assert fitted is not None
        endpoints = radii[[0, -1]]
        for derivative, atol in enumerate((1e-13, 1e-12, 1e-10)):
            left = pinned[site, derivative] - (fit.constant if derivative == 0 else 0.0)
            np.testing.assert_allclose(
                fitted(endpoints, nu=derivative), [left, 0.0], rtol=0.0, atol=atol
            )


def test_shell_less_omt_uses_the_same_raw_series_for_mean_and_rms() -> None:
    lattice = 5.0 * np.eye(3)
    centers = np.zeros((1, 3))
    knots = (np.ones(1),)
    field = RegionalPotentialField(
        g_vectors=np.array([[0, 0, 0], [1, 0, 0], [-1, 0, 0]]),
        raw_coefficients=np.array([0.3, 0.2, 0.2], complex), radii=(np.linspace(0.1, 1, 5),),
        channels=((RealHarmonic(0, 0),),), mt_coefficients=(np.zeros((1, 5), complex),),
        angular_basis="complex-condon-shortley",
    )
    fit = fit_omt_shells(
        lattice=lattice, centers=centers, hard_radii=np.ones(1), potential_radii=np.ones(1),
        shell_knots=knots, hard_sphere_jets=np.zeros((1, 3)),
        moments=project_omt_field(field, lattice, centers, np.ones(1), knots),
    )
    assert not fit.has_any_shell
    assert fit.shell_splines == (None,)
    # Subtract the excluded ball by slicing it perpendicular to the wave.
    z, w = np.polynomial.legendre.leggauss(20)
    weights = w * np.pi * (1 - z**2)
    values = 0.3 + 0.4 * np.cos(2 * np.pi * z / 5)
    volume = 125 - 4 * np.pi / 3
    mean = (125 * 0.3 - weights @ values) / volume
    squared = 125 * (0.3**2 + 0.4**2 / 2) - weights @ values**2
    np.testing.assert_allclose(fit.constant, mean, rtol=0.0, atol=1e-13)
    np.testing.assert_allclose(
        fit.diagnostics.weighted_rms, np.sqrt((squared - volume * mean**2) / 125),
        rtol=0.0, atol=1e-13,
    )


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
