"""D3x analytic XC checks, independent of any NMTO or SCF state."""

import numpy as np
import pytest
from scipy.integrate import lebedev_rule
from scipy.special import roots_legendre

from pymuffintin.coulomb import AdaptiveTree, LeafField, leaf_nodes, project_density
from pymuffintin.mto.mt_bdmk_xc import evaluate_xc


native = pytest.importorskip("libmuffintin")
pytestmark = pytest.mark.skipif(
    not hasattr(native, "evaluate_xc_points"), reason="requires the native batch XC binding"
)

WIDTH = 4.0
CENTER = np.array([3.93, 1.625, 0.30])
SUPPORT = 1.8
TOLERANCE = 1e-8
REFERENCE_TOLERANCE = 1e-10


def _background(points: np.ndarray) -> np.ndarray:
    x, y, z = (2 * np.pi / WIDTH) * points.T
    return 0.08 + 0.02 * np.cos(x) + 0.01 * np.cos(y + z) + 0.005 * np.sin(x - z)


def _core(r: np.ndarray) -> np.ndarray:
    return 110 * np.exp(-12 * r) * np.maximum(1 - (r / SUPPORT)**2, 0)**8


def _total(points: np.ndarray) -> np.ndarray:
    delta = points - CENTER
    delta -= WIDTH * np.rint(delta / WIDTH)
    return _background(points) + _core(np.linalg.norm(delta, axis=1))


def _reference_terms(n: np.ndarray) -> np.ndarray:
    energy, potential = native.evaluate_xc_points("lda-pw92", n)
    return np.stack((energy, n * potential))


def _uniform(count: int) -> np.ndarray:
    x = WIDTH * (np.arange(count) + 0.5) / count
    points = np.stack(np.meshgrid(x, x, x, indexing="ij"), axis=-1).reshape(-1, 3)
    return WIDTH**3 * _reference_terms(_background(points)).mean(axis=1)


def _radial(radial_order: int, angular_order: int) -> np.ndarray:
    # No partition function in the reference: integrate the entire compact
    # perturbation in one sphere, including its part across the cell seam.
    x, weights = roots_legendre(radial_order)
    r = (1 + x) * SUPPORT / 2
    directions, angular = lebedev_rule(angular_order)
    points = (CENTER + r[:, None, None] * directions.T).reshape(-1, 3)
    background = _background(points)
    total = background + np.repeat(_core(r), len(angular))
    difference = _reference_terms(total) - _reference_terms(background)
    volumes = (weights * r**2 * SUPPORT / 2)[:, None] * angular
    return difference @ volumes.ravel()


@pytest.fixture(scope="module")
def smooth_field():
    tree = AdaptiveTree.uniform(np.zeros(3), WIDTH * np.eye(3), 3, periodic=(True,) * 3)
    field = project_density(tree, _background, order=12)
    coarse, reference = _uniform(32), _uniform(48)
    gap = np.max(np.abs(reference - coarse))
    print(f"uniform 32^3 vs 48^3: max change={gap:.5e} Ha")
    assert gap <= REFERENCE_TOLERANCE
    return field, reference


def test_smooth_tree_xc_against_uniform_quadrature(smooth_field) -> None:
    field, reference = smooth_field
    result = evaluate_xc(field, np.empty((0, 3)), (), np.empty(0), angular_order=23)
    error = np.abs(np.array([result.energy, result.density_potential_integral]) - reference)
    points = np.array([[0.12, 0.34, 0.56], [3.44, 2.17, 1.09]])
    _, potential = native.evaluate_xc_points("lda-pw92", _background(points))
    delta_v = np.max(np.abs(result.evaluate(points) - potential))
    print(f"smooth: E_xc={error[0]:.5e} nV_xc={error[1]:.5e} V_xc={delta_v:.5e} Ha")
    assert np.all(error <= TOLERANCE) and delta_v <= TOLERANCE


def test_cusped_core_and_partition_radius_independence(smooth_field) -> None:
    field, baseline = smooth_field
    coarse, correction = _radial(64, 29), _radial(96, 41)
    gap = np.max(np.abs(correction - coarse))
    print(f"radial x Lebedev (64,29) vs (96,41): max change={gap:.5e} Ha")
    assert gap <= REFERENCE_TOLERANCE
    reference = baseline + correction

    # Direct nodal integration of the cusp on this tree is underresolved.
    naive = _reference_terms(_total(leaf_nodes(field.tree, field.order)))
    plain = np.array([
        LeafField.from_values(field.tree, row.reshape(field.coefficients.shape)).integral()
        for row in naive
    ])
    print(f"without overlay: |errors|={np.abs(plain - reference)} Ha")
    assert np.max(np.abs(plain - reference)) > TOLERANCE

    r = np.geomspace(1e-6, SUPPORT, 641)
    probes = CENTER + np.array([
        [0., 0., 0.], [0.09, -0.02, 0.], [0.8, 0., 0.], [1.34, 0., 0.], [-1.9, 0., 0.],
    ])
    _, potential = native.evaluate_xc_points("lda-pw92", _total(probes))
    integrals = []
    for radius in (1.2, 1.55):
        result = evaluate_xc(
            field, CENTER[None], ((r, _core(r)),), np.array([radius]), angular_order=23
        )
        integrals.append(np.array([result.energy, result.density_potential_integral]))
        error = np.abs(integrals[-1] - reference)
        delta_v = np.max(np.abs(result.evaluate(probes) - potential))
        print(f"R={radius}: E_xc={error[0]:.5e} nV_xc={error[1]:.5e} V_xc={delta_v:.5e} Ha")
        assert np.all(error <= TOLERANCE) and delta_v <= TOLERANCE
    change = np.abs(integrals[1] - integrals[0])
    print(f"radius change: E_xc={change[0]:.5e} nV_xc={change[1]:.5e} Ha")
    assert np.all(change <= TOLERANCE)
