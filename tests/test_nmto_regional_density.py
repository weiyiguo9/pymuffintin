from types import SimpleNamespace

import numpy as np

from pymuffintin import RegionalScalarSampler
from pymuffintin.mto.density import (
    assemble_nmto_regional_density,
    build_density_symmetry_tables,
)
from pymuffintin.mto.usw import (
    RealHarmonic,
    evaluate_bloch_usw,
    evaluate_usw,
)


def test_regional_sampler_clamps_and_interpolates_complex_radial_channels() -> None:
    mesh = np.geomspace(0.125, 1.0, 9)

    def polynomial(r):
        return 0.2 + r**4 + 0.5j * r**3

    sampler = RegionalScalarSampler(
        direct_lattice=4.0 * np.eye(3), site_fractional=np.zeros((1, 3)),
        muffin_tin_radii=np.array([1.0]), angular_basis="complex-condon-shortley",
        g_vectors=np.zeros((1, 3), dtype=np.int32), fourier_coefficients=np.array([2.0j]),
        mt_mesh_offsets=np.array([0, len(mesh)]), mt_mesh_radii=mesh,
        mt_channel_labels=np.array([[0, 0, 0]]), mt_sample_offsets=np.array([0, len(mesh)]),
        mt_coefficients=np.sqrt(4.0 * np.pi) * polynomial(mesh),
    )
    radii = np.array([0.0, 0.05, 0.21, 0.75, 1.0, 1.1])
    expected = polynomial(np.maximum(radii, mesh[0]))
    expected[-1] = 2.0j
    np.testing.assert_allclose(
        sampler(radii[:, None] * [1.0, 0.0, 0.0]), expected, rtol=0.0, atol=1e-13
    )


def test_single_cell_bloch_usw_matches_cluster_evaluation_at_gamma() -> None:
    points = np.array([[1.4, 0.2, 0.1], [1.8, -0.3, 0.4]])
    centers = np.zeros((1, 3))
    radii = np.ones(1)
    channels = (RealHarmonic(0, 0),)

    expected = evaluate_usw(-0.1, points, centers, radii, channels)
    actual = evaluate_bloch_usw(
        -0.1,
        points,
        centers,
        radii,
        channels,
        translations=np.zeros((1, 3)),
        site_count=1,
        k_cartesian=np.zeros(3),
    )

    np.testing.assert_allclose(actual, expected)


def test_constant_density_projects_to_periodic_g0_and_muffin_tin_monopole() -> None:
    density_value = 0.25
    radial = SimpleNamespace(regional_radii=np.array([0.2, 0.8]))

    class Evaluator:
        direct_lattice = 4.0 * np.eye(3)
        radial_samples = {(0, 0): radial}

        @staticmethod
        def raw_density(points, density_matrices):
            return np.full(len(points), density_matrices[0, 0, 0])

    captured = {}

    def regional_density(*args):
        captured["args"] = args
        return SimpleNamespace()

    native = SimpleNamespace(RegionalDensity=regional_density)
    g_vectors = np.array(
        [[-1, 0, 0], [0, 0, 0], [1, 0, 0]], dtype=np.int64
    )
    evaluator = Evaluator()
    symmetry_tables = build_density_symmetry_tables(
        g_vectors,
        density_l_max=0,
        site_fractional=np.array([[0.5, 0.5, 0.5]]),
        direct_lattice=evaluator.direct_lattice,
        symmetry=None,
        symmetry_operation_indices=None,
    )

    assemble_nmto_regional_density(
        native,
        structure=object(),
        field_layout=object(),
        evaluator=evaluator,
        density_matrices=np.full((1, 1, 1), density_value),
        symmetry_tables=symmetry_tables,
    )

    interstitial = captured["args"][3][0]
    np.testing.assert_allclose(interstitial, [0.0, density_value, 0.0], atol=1.0e-14)
    labels = captured["args"][4]
    offsets = captured["args"][5]
    muffin_tin = captured["args"][6][0]
    np.testing.assert_array_equal(labels, [[0, 0, 0]])
    np.testing.assert_array_equal(offsets, [0, 2])
    np.testing.assert_allclose(
        muffin_tin,
        np.full(2, density_value * np.sqrt(4.0 * np.pi)),
        atol=1.0e-14,
    )
