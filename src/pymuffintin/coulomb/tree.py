from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from pymuffintin.contracts import require_array


FloatArray = NDArray[np.float64]


# Two 10-bit lookups per coordinate leave room for the root's exclusive
# endpoint in a signed 64-bit Morton interval. Child order is 4*x + 2*y + z.
_MAX_LEVEL = 20
_BITS = np.arange(10)
_SPREAD = (((np.arange(1024)[:, None] >> _BITS) & 1) << (3 * _BITS)).sum(axis=1)
_OCTANTS = np.indices((2, 2, 2)).reshape(3, 8).T
IntArray = NDArray[np.int64]
BoolArray = NDArray[np.bool_]
PeriodicAxes = tuple[bool, bool, bool]
OPEN: PeriodicAxes = (False, False, False)
PERIODIC: PeriodicAxes = (True, True, True)


def _morton(indices: IntArray) -> IntArray:
    xyz = _SPREAD[indices & 1023] | (_SPREAD[indices >> 10] << 30)
    return (xyz[..., 0] << 2) | (xyz[..., 1] << 1) | xyz[..., 2]


class TreeLevel:
    """Morton-ordered cells, with a sparse hash from grid indices to rows.

    A leaf row gives its global coefficient index; an internal row has -1.
    The eight children of each internal row form one contiguous block in
    the next level, in the same order as the internal rows here.
    """

    def __init__(self, indices: IntArray, leaf_ids: IntArray) -> None:
        self.indices = indices
        self.leaf_ids = leaf_ids
        indices.setflags(write=False)
        leaf_ids.setflags(write=False)
        self._codes = _morton(indices)
        # Pack collisions into contiguous buckets, not a dense 8**level grid.
        self._size = 2 * len(indices) + 1
        bucket = self._codes % self._size
        self._rows = np.argsort(bucket)
        counts = np.bincount(bucket, minlength=self._size)
        self._offsets = np.concatenate(([0], np.cumsum(counts)))

    def lookup(self, indices: IntArray) -> IntArray:
        """Look up in-domain grid coordinates; -1 means a coarser leaf."""
        codes = _morton(indices)
        keys = codes.ravel()
        bucket = keys % self._size
        cursor = self._offsets[bucket]
        end = self._offsets[bucket + 1]
        result = np.full_like(keys, -1)
        pending = np.flatnonzero(cursor < end)
        while pending.size:
            rows = self._rows[cursor[pending]]
            match = self._codes[rows] == keys[pending]
            result[pending[match]] = rows[match]
            pending = pending[~match]
            cursor[pending] += 1
            pending = pending[cursor[pending] < end[pending]]
        return result.reshape(codes.shape)


@dataclass(frozen=True, eq=False)
class AdaptiveTree:
    """Complete cubic octree with face, edge and corner 2:1 balance.

    The origin is the lower corner; lattice vectors are rows. Input rows
    are (level, integer xyz at that level). All leaf arrays are
    stored in Morton order, including the physical centers and widths.
    Periodic trees also enforce balance across the root's opposite sides.
    """

    origin: FloatArray
    lattice: FloatArray
    levels: IntArray
    indices: IntArray
    periodic: PeriodicAxes = OPEN
    width: float = field(init=False)
    _axes: FloatArray = field(init=False, repr=False)
    morton: IntArray = field(init=False)
    widths: FloatArray = field(init=False)
    local_centers: FloatArray = field(init=False)
    centers: FloatArray = field(init=False)
    layers: tuple[TreeLevel, ...] = field(init=False)
    siblings: IntArray = field(init=False)
    _fine: IntArray = field(init=False, repr=False)
    _coarse: IntArray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        origin = require_array("origin", self.origin, np.float64, (3,)).copy()
        lattice = require_array("lattice", self.lattice, np.float64, (3, 3)).copy()
        if not np.all(np.isfinite(origin)):
            raise ValueError("origin must contain finite values")
        width = float(np.linalg.norm(lattice[0]))
        if not 0 < width < np.inf or not np.allclose(
            lattice @ lattice.T / width**2, np.eye(3), atol=1e-13, rtol=0
        ):
            raise ValueError("the Coulomb tree requires a cubic lattice")
        origin.setflags(write=False)
        lattice.setflags(write=False)
        object.__setattr__(self, "origin", origin)
        object.__setattr__(self, "lattice", lattice)
        object.__setattr__(self, "width", width)
        object.__setattr__(self, "_axes", lattice / width)
        if not (
            isinstance(self.periodic, tuple)
            and len(self.periodic) == 3
            and all(type(axis) is bool for axis in self.periodic)
        ):
            raise TypeError("periodic must be a tuple of three booleans")
        levels = require_array("levels", self.levels, np.int64, (None,))
        indices = require_array("indices", self.indices, np.int64, (levels.size, 3))
        if not levels.size or np.any((levels < 0) | (levels > _MAX_LEVEL)):
            raise ValueError(f"expected nonempty leaf levels in [0, {_MAX_LEVEL}]")
        if np.any((indices < 0) | (indices >= (1 << levels[:, None]))):
            raise ValueError("leaf index lies outside root")

        # Consecutive endpoints of the finest-grid Morton intervals check
        # coverage and overlap in one pass.
        spans = 1 << (3 * (_MAX_LEVEL - levels))
        starts = _morton(indices) * spans
        order = np.argsort(starts)
        starts = starts[order]
        stops = starts + spans[order]
        if np.any(stops[:-1] > starts[1:]):
            raise ValueError("leaves overlap in volume")
        if (
            starts[0] != 0
            or stops[-1] != 1 << (3 * _MAX_LEVEL)
            or np.any(stops[:-1] != starts[1:])
        ):
            raise ValueError("leaves must form a complete partition of root")

        levels, indices = levels[order], indices[order]
        widths = width / (1 << levels)
        local_centers = (indices + 0.5) * widths[:, None]
        for name, array in (
            ("levels", levels),
            ("indices", indices),
            ("morton", starts),
            ("widths", widths),
            ("local_centers", local_centers),
            ("centers", self.cartesian(local_centers)),
        ):
            array.setflags(write=False)
            object.__setattr__(self, name, array)

        layers = []
        siblings = []
        for level in range(int(levels.max()) + 1):
            # Only the first descendant starts at the cell's lower corner.
            span = 1 << (3 * (_MAX_LEVEL - level))
            first = np.flatnonzero((levels >= level) & (starts % span == 0))
            cells = indices[first] >> (levels[first, None] - level)
            leaf_ids = np.where(levels[first] == level, first, -1)
            layers.append(TreeLevel(cells, leaf_ids))
            if level:
                blocks = leaf_ids.reshape(-1, 8)
                siblings.append(blocks[np.all(blocks >= 0, axis=1)])
        object.__setattr__(self, "layers", tuple(layers))
        groups = np.concatenate(siblings) if siblings else np.empty((0, 8), dtype=np.int64)
        groups.setflags(write=False)
        object.__setattr__(self, "siblings", groups)
        fine, coarse = self._balance_edges()
        object.__setattr__(self, "_fine", fine)
        object.__setattr__(self, "_coarse", coarse)

    @classmethod
    def uniform(
        cls, origin: FloatArray, lattice: FloatArray, level: int, *, periodic: PeriodicAxes = OPEN
    ) -> AdaptiveTree:
        if type(level) is not int or not 0 <= level <= _MAX_LEVEL:
            raise ValueError(f"level must be an integer in [0, {_MAX_LEVEL}]")
        indices = np.indices((1 << level,) * 3).reshape(3, -1).T
        return cls(origin, lattice, np.full(len(indices), level), indices, periodic)

    @property
    def max_level(self) -> int:
        return len(self.layers) - 1

    def _balance_edges(self) -> tuple[IntArray, IntArray]:
        # A fine leaf can touch only seven other parent-sized boxes: one
        # outward choice per axis, in all nonempty combinations. A missing
        # in-domain parent row means a level gap of at least two.
        fine = [np.empty(0, dtype=np.int64)]
        coarse = [np.empty(0, dtype=np.int64)]
        for level in range(2, self.max_level + 1):
            ids = self.layers[level].leaf_ids
            ids = ids[ids >= 0]
            cells = self.indices[ids, None, :]
            peers = (cells >> 1) + (2 * (cells & 1) - 1) * _OCTANTS[1:]
            owners = np.broadcast_to(ids[:, None], peers.shape[:2])
            side = 1 << (level - 1)
            np.remainder(peers, side, out=peers, where=self.periodic)
            inside = np.all((peers >= 0) & (peers < side), axis=-1)
            peers, owners = peers[inside], owners[inside]
            parent = self.layers[level - 1]
            rows = parent.lookup(peers)
            if np.any(rows < 0):
                raise ValueError("touching leaves violate 2:1 balance")
            neighbors = parent.leaf_ids[rows]
            touches = neighbors >= 0
            fine.append(owners[touches])
            coarse.append(neighbors[touches])
        return np.concatenate(fine), np.concatenate(coarse)

    def require_boundary(self, expected: PeriodicAxes) -> None:
        if self.periodic != expected:
            raise ValueError(f"this Coulomb solver requires periodic={expected}")

    def cartesian(self, local: FloatArray) -> FloatArray:
        """Convert physical coordinates along lattice axes to Cartesian points."""
        return self.origin + local @ self._axes

    def local_coordinates(self, points: FloatArray) -> FloatArray:
        """Change frame and wrap periodic axes, retaining exterior open targets."""
        points = require_array("points", points, np.float64, (None, 3))
        local = (points - self.origin) @ self._axes.T
        np.remainder(local, self.width, out=local, where=self.periodic)
        return local

    def locate(self, points: FloatArray) -> IntArray:
        """Return leaf ids; split planes belong to the upper cell."""
        return self.local_ids(self.local_coordinates(points))

    def local_ids(self, local: FloatArray) -> IntArray:
        """Locate points already wrapped and expressed in the cell frame."""
        if np.any((local < 0.0) | (local > self.width)):
            raise ValueError("point lies outside root")
        side = 1 << self.max_level
        cells = np.minimum((local * (side / self.width)).astype(np.int64), side - 1)
        starts = _morton(cells) << (3 * (_MAX_LEVEL - self.max_level))
        return np.searchsorted(self.morton, starts, side="right") - 1

    def refine(self, marked: BoolArray, *, max_level: int) -> AdaptiveTree:
        """Split marked leaves once, completing the minimal balance closure."""
        if type(max_level) is not int or not self.max_level <= max_level <= _MAX_LEVEL:
            raise ValueError(f"max_level must be in [{self.max_level}, {_MAX_LEVEL}]")
        require_array("marked", marked, np.bool_, self.levels.shape)
        split = marked & (self.levels < max_level)
        if not np.any(split):
            return self
        # Only a coarser neighbor of a splitting leaf can become too coarse.
        while True:
            needed = self._coarse[split[self._fine] & ~split[self._coarse]]
            if not needed.size:
                break
            split[needed] = True
        children = 2 * self.indices[split, None, :] + _OCTANTS
        return AdaptiveTree(
            self.origin,
            self.lattice,
            np.concatenate((self.levels[~split], np.repeat(self.levels[split] + 1, 8))),
            np.concatenate((self.indices[~split], children.reshape(-1, 3))),
            self.periodic,
        )

    def coarsen(self, marked: BoolArray) -> AdaptiveTree:
        """Merge complete marked sibling groups where 2:1 balance permits."""
        require_array("marked", marked, np.bool_, self.levels.shape)
        groups = self.siblings[np.all(marked[self.siblings], axis=1)]
        merge = np.zeros_like(marked)
        merge[groups] = True
        # A rejected fine merge can in turn block a coarser one.
        while True:
            blocked = self._coarse[~merge[self._fine] & merge[self._coarse]]
            if not blocked.size:
                break
            merge[blocked] = False
            merge[groups] = np.all(merge[groups], axis=1)[:, None]
        parents = groups[merge[groups[:, 0]], 0]
        if not parents.size:
            return self
        return AdaptiveTree(
            self.origin,
            self.lattice,
            np.concatenate((self.levels[~merge], self.levels[parents] - 1)),
            np.concatenate((self.indices[~merge], self.indices[parents] >> 1)),
            self.periodic,
        )

    def require_same_cell(self, other: AdaptiveTree) -> None:
        if (
            self.periodic != other.periodic
            or not np.array_equal(self.origin, other.origin)
            or not np.array_equal(self.lattice, other.lattice)
        ):
            raise ValueError("trees must have the same cell and boundary conditions")

    def union(self, other: AdaptiveTree) -> AdaptiveTree:
        """Return the common refinement, without any extra balance splits."""
        self.require_same_cell(other)
        starts = np.union1d(self.morton, other.morton)
        left = np.searchsorted(self.morton, starts, side="right") - 1
        right = np.searchsorted(other.morton, starts, side="right") - 1
        use_left = self.levels[left] >= other.levels[right]
        return AdaptiveTree(
            self.origin,
            self.lattice,
            np.maximum(self.levels[left], other.levels[right]),
            np.where(use_left[:, None], self.indices[left], other.indices[right]),
            self.periodic,
        )
