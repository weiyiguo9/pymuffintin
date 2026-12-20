from types import SimpleNamespace

import numpy as np
import pytest

from pymuffintin.mto.full_potential import (
    PotentialSamples,
    RegionalPotentialField,
    quadrature_overlap,
    sample_potential_fields,
)
from pymuffintin.mto.usw import RealHarmonic


def test_sampling_rejects_a_masked_only_native_export() -> None:
    with pytest.raises(ValueError, match="raw_components_version = 1"):
        sample_potential_fields(
            4.0 * np.eye(3), np.zeros((1, 3)), np.ones(1), (RealHarmonic(0, 0),),
            {"g_vectors": np.zeros((1, 3)), "components": np.zeros((4, 1))}, 2,
        )


def test_quadrature_overlap_uses_bare_weights_and_all_kh_components() -> None:
    def basis_values(points, k_index):
        x = points[:, 0]
        large = np.column_stack((np.ones(len(points)), 1j * (x + k_index)))
        small = np.zeros((len(points), 4, 2), dtype=np.complex128)
        small[np.abs(x) == 3.0, :, 1] = [1.0, 2.0, 3.0, 4.0]
        return large, small

    evaluator = SimpleNamespace(
        site_fractional=np.array([[0.0, 0.5, 0.0]]),
        channels=(RealHarmonic(0, 0), RealHarmonic(1, 0)),
        k_cartesian=np.array([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0]]),
        basis_values=basis_values,
    )
    samples = PotentialSamples(
        interstitial_points=np.array([[1.0, 0.0, 0.0], [2.0, 0.0, 0.0]]),
        interstitial_values=np.array([-2.0, 4.0]),
        volume_weight=0.5,
        directions=np.array([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]]),
        angular_weights=np.array([1.0, 3.0]),
        active_angular=np.zeros((2, 2)),
        active_gradients=np.zeros((2, 3, 2)),
        site_centers=np.array([[0.0, 4.0, 0.0]]),
        field=RegionalPotentialField(
            g_vectors=np.zeros((1, 3), dtype=int), raw_coefficients=np.zeros(1, complex),
            radii=(np.array([3.0]),), channels=((RealHarmonic(0, 0),),),
            mt_coefficients=(np.array([[np.sqrt(np.pi)]], complex),),
            angular_basis="complex-condon-shortley",
        ),
        radial_weights=(np.array([2.0]),),
        full_potential=(np.array([[3.0, 10.0]]),),
    )

    # Point weights are (0.5, 0.5, 2, 6); the KH norm adds 8 * 30 at each k.
    expected = np.array(
        [
            [[9.0, -10.5j], [10.5j, 314.5]],
            [[9.0, -1.5j], [1.5j, 302.5]],
        ]
    )
    np.testing.assert_allclose(
        quadrature_overlap(evaluator, samples), expected, rtol=0.0, atol=1.0e-12
    )
