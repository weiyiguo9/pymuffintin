"""First-kind Chebyshev fields on one Morton-ordered octree."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import TypeVar

import numpy as np
from numpy.typing import NDArray
from scipy.fft import dct, dctn, idctn

from pymuffintin.contracts import require_array
from pymuffintin.tensor import contract

from .tree import AdaptiveTree, FloatArray, IntArray


DensityArray = NDArray[np.float64] | NDArray[np.complex128]
_Field = TypeVar("_Field", bound="LeafField")


@lru_cache(maxsize=16)
def _quadrature_rule(order: int) -> tuple[FloatArray, FloatArray]:
    """Gauss quadrature for smooth integrals, not the leaf representation."""
    return np.polynomial.legendre.leggauss(order)


@lru_cache(maxsize=16)
def _nodes(order: int) -> FloatArray:
    return -np.cos((np.arange(order) + 0.5) * np.pi / order)


def leaf_nodes(tree: AdaptiveTree, order: int, ids: IntArray | None = None) -> FloatArray:
    """Cartesian samples, flattened in (leaf, x, y, z) order with z fastest."""
    if type(order) is not int or order < 1:
        raise ValueError("order must be a positive integer")
    xi = _nodes(order)
    xyz = np.stack(np.meshgrid(xi, xi, xi, indexing="ij"), axis=-1).reshape(-1, 3)
    centers, widths = tree.local_centers, tree.widths
    if ids is not None:
        centers, widths = centers[ids], widths[ids]
    local = centers[:, None, :] + widths[:, None, None] * (0.5 * xyz)
    return tree.cartesian(local.reshape(-1, 3))


def _dct_scale(order: int) -> FloatArray:
    # Forward-normalized DCT-II gives the average against cos(k theta).
    # The ascending nodes are -cos(theta); nonconstant modes need a factor 2.
    scale = np.where(np.arange(order) % 2, -2.0, 2.0)
    scale[0] = 1.0
    return scale


@lru_cache(maxsize=16)
def _tensor_scale(order: int) -> FloatArray:
    scale = _dct_scale(order)
    return scale[:, None, None] * scale[None, :, None] * scale


@lru_cache(maxsize=16)
def _moments(order: int) -> FloatArray:
    k = np.arange(order)
    weights = np.zeros(order)
    weights[::2] = 2 / (1 - k[::2] ** 2)
    return weights


@lru_cache(maxsize=16)
def _gram(rows: int, columns: int) -> FloatArray:
    a, b = np.arange(rows)[:, None], np.arange(columns)
    weights = _moments(rows + columns - 1)
    return 0.5 * (weights[a + b] + weights[np.abs(a - b)])


@lru_cache(maxsize=16)
def _refinement(order: int) -> FloatArray:
    """R[side, child mode, parent mode] for the two dyadic subintervals."""
    points = 0.5 * (_nodes(order) + np.array([[-1.0], [1.0]]))
    samples = np.polynomial.chebyshev.chebvander(points, order - 1)
    return dct(samples, type=2, axis=1, norm="forward") * _dct_scale(order)[None, :, None]


def _evaluate(coefficients: DensityArray, xi: FloatArray) -> DensityArray:
    """Evaluate one shared polynomial or one polynomial per point."""
    basis = np.polynomial.chebyshev.chebvander(xi, coefficients.shape[-1] - 1)
    expr = "abc,na,nb,nc->n" if coefficients.ndim == 3 else "nabc,na,nb,nc->n"
    return contract(expr, coefficients, basis[:, 0], basis[:, 1], basis[:, 2])


@dataclass(frozen=True, eq=False)
class LeafField:
    """Scalar field with coefficients of T_a(x) T_b(y) T_c(z) per leaf."""

    tree: AdaptiveTree
    coefficients: DensityArray

    def __post_init__(self) -> None:
        c = self.coefficients
        if not isinstance(c, np.ndarray) or c.dtype not in (np.float64, np.complex128):
            raise TypeError("coefficients must be a float64 or complex128 array")
        if (
            c.ndim != 4 or c.shape[0] != self.tree.levels.size
            or not c.shape[1] or c.shape[2:] != (c.shape[1], c.shape[1])
        ):
            raise ValueError("coefficients must have shape (n_leaves, p, p, p) with p > 0")

    @property
    def order(self) -> int:
        return self.coefficients.shape[1]

    @classmethod
    def from_values(cls: type[_Field], tree: AdaptiveTree, values: DensityArray) -> _Field:
        """Transform an (n_leaves, p, p, p) array of ascending nodal values."""
        require_array("values", values, values.dtype, (tree.levels.size, None, None, None))
        p = values.shape[1]
        if p < 1 or values.shape[2:] != (p, p):
            raise ValueError("values must have equal positive orders on the three axes")
        coefficients = dctn(values, type=2, axes=(1, 2, 3), norm="forward")
        coefficients *= _tensor_scale(p)
        return cls(tree, coefficients)

    def values(self) -> DensityArray:
        """Return nodal values in the same order as leaf_nodes."""
        return idctn(
            self.coefficients / _tensor_scale(self.order), type=2, axes=(1, 2, 3), norm="forward"
        )

    def evaluate(self, points: FloatArray) -> DensityArray:
        """Sample only the polynomial containing each target, without re-solving."""
        local = self.tree.local_coordinates(points)
        ids = self.tree._local_ids(local)
        xi = 2 * (local - self.tree.local_centers[ids]) / self.tree.widths[ids, None]
        values = np.empty(ids.size, dtype=self.coefficients.dtype)
        # Bound the gathered coefficient tensor even for all p^3 targets per leaf.
        batch = max(1, (1 << 20) // self.order**3)
        for start in range(0, ids.size, batch):
            block = slice(start, start + batch)
            values[block] = _evaluate(self.coefficients[ids[block]], xi[block])
        return values

    def leaf_integrals(self) -> DensityArray:
        w = _moments(self.order)
        return (0.5 * self.tree.widths) ** 3 * contract(
            "nabc,a,b,c->n", self.coefficients, w, w, w
        )

    def integral(self) -> float | complex:
        return self.leaf_integrals().sum().item()

    def refined(self: _Field, tree: AdaptiveTree) -> _Field:
        """Represent this polynomial exactly on any dyadic refinement."""
        if tree is self.tree:
            return self
        self.tree.require_same_cell(tree)
        owners = np.searchsorted(self.tree.morton, tree.morton, side="right") - 1
        source_levels = self.tree.levels[owners]
        if np.any(source_levels > tree.levels):
            raise ValueError("target tree must refine the source tree")
        result = self.coefficients[owners]
        transfer = _refinement(self.order)
        for level in range(1, tree.max_level + 1):
            rows = np.flatnonzero((source_levels < level) & (tree.levels >= level))
            if rows.size:
                bits = (tree.indices[rows] >> (tree.levels[rows, None] - level)) & 1
                x, y, z = bits.T
                result[rows] = contract(
                    "nia,njb,nkc,nabc->nijk",
                    transfer[x], transfer[y], transfer[z], result[rows],
                )
        return type(self)(tree, result)

    def inner(self, other: LeafField) -> float | complex:
        """Exact unweighted L2 inner product on the common partition."""
        tree = self.tree if self.tree is other.tree else self.tree.union(other.tree)
        left, right = self.refined(tree), other.refined(tree)
        gram = _gram(self.order, other.order)
        weighted = contract("ia,jb,kc,nabc->nijk", gram, gram, gram, right.coefficients)
        products = contract("nijk,nijk->n", left.coefficients.conj(), weighted)
        return ((0.5 * tree.widths) ** 3 @ products).item()


class LeafDensity(LeafField):
    """A source field whose integral is the total charge."""

    def neutralized(self, charge_tolerance: float) -> tuple[LeafDensity, float | complex]:
        """Bound the unmodified cell charge, then remove a uniform density."""
        if not 0.0 <= charge_tolerance < np.inf:
            raise ValueError("charge_tolerance must be finite and nonnegative")
        charge = self.integral()
        if not abs(charge) <= charge_tolerance:
            raise ValueError(f"cell charge {charge} exceeds tolerance {charge_tolerance}")
        coefficients = self.coefficients.copy()
        coefficients[:, 0, 0, 0] -= charge / self.tree.width**3
        return LeafDensity(self.tree, coefficients), charge

    def fourier_tensor(self, wave_numbers: FloatArray, order: int) -> NDArray[np.complex128]:
        """Integrate against exp(-i k.r) in the orthonormal cell frame."""
        nodes, weights = _quadrature_rule(order)
        basis = np.polynomial.chebyshev.chebvander(nodes, self.order - 1)
        result = np.zeros((wave_numbers.size,) * 3, dtype=np.complex128)
        for layer in self.tree.layers:
            ids = layer.leaf_ids[layer.leaf_ids >= 0]
            if not ids.size:
                continue
            half = 0.5 * self.tree.widths[ids[0]]
            phase = np.exp(-1j * half * wave_numbers[:, None] * nodes)
            matrix = half * (phase @ (weights[:, None] * basis))
            moments = contract(
                "ia,jb,kc,nabc->nijk", matrix, matrix, matrix, self.coefficients[ids]
            )
            shifts = np.exp(-1j * self.tree.local_centers[ids, :, None] * wave_numbers)
            result += contract(
                "ni,nj,nk,nijk->ijk", shifts[:, 0], shifts[:, 1], shifts[:, 2], moments
            )
        return result
