"""Hierarchical zero-mean cubic-periodic Coulomb solver."""

from __future__ import annotations

from dataclasses import dataclass, field
from types import ModuleType

import numpy as np
from numpy.typing import NDArray

from .density import LeafField, leaf_nodes
from .fast_dmk import _real_space
from .kernels import CoulombKernelSplit
from .periodic_dmk import _PeriodicEwald
from .tree import FloatArray


@dataclass(frozen=True)
class FastPeriodicDmkWork:
    """Deterministic logical work for one periodic application."""

    real_leaf_source_transforms: int
    real_upward_translations: int
    real_same_level_translations: int
    real_downward_interpolations: int
    real_target_interpolations: int
    real_local_pairs: int
    reciprocal_source_transforms: int
    reciprocal_modes: int
    nufft_targets: int

    @property
    def total(self) -> int:
        return (
            self.real_leaf_source_transforms
            + self.real_upward_translations
            + self.real_same_level_translations
            + self.real_downward_interpolations
            + self.real_target_interpolations
            + self.real_local_pairs
            + self.reciprocal_source_transforms
            + self.reciprocal_modes
            + self.nufft_targets
        )


@dataclass(frozen=True)
class FastPeriodicDmk(_PeriodicEwald):
    """Use level sweeps for the real-space Ewald part and FINUFFT for the rest."""

    gaussian_order: int = 16
    kernel_split: CoulombKernelSplit = field(init=False)

    def __post_init__(self) -> None:
        tree = self.density.tree
        split = CoulombKernelSplit(tree.width, tree.max_level, self.tolerance, self.gaussian_order)
        object.__setattr__(self, "kernel_split", split)
        self._prepare_ewald(split.coarse_band)

    def solve(self) -> LeafField:
        """Solve once on the source nodes and fix the interpolant's cell mean."""
        tree = self.density.tree
        values, _ = _real_space(self.density, None, self.kernel_split)
        nodes = leaf_nodes(tree, self.density.order)
        reciprocal = self._reciprocal_space(tree.local_coordinates(nodes)).reshape(values.shape)
        values += reciprocal if np.iscomplexobj(values) else reciprocal.real
        field = LeafField.from_values(tree, values)
        field.coefficients[:, 0, 0, 0] -= field.integral() / tree.width**3
        return field

    def apply(self, targets: FloatArray) -> NDArray[np.complex128]:
        """Return the periodic potential at Cartesian targets."""
        potential, _ = self.apply_with_work(targets)
        return potential

    def apply_with_work(
        self, targets: FloatArray
    ) -> tuple[NDArray[np.complex128], FastPeriodicDmkWork]:
        wrapped = self.density.tree.local_coordinates(targets)
        real, work = _real_space(self.density, wrapped, self.kernel_split)
        potential = real + self._reciprocal_space(wrapped)
        return potential, FastPeriodicDmkWork(
            real_leaf_source_transforms=work.leaf_source_transforms,
            real_upward_translations=work.upward_translations,
            real_same_level_translations=work.same_level_translations,
            real_downward_interpolations=work.downward_interpolations,
            real_target_interpolations=work.target_interpolations,
            real_local_pairs=work.local_remainder_evaluations,
            reciprocal_source_transforms=work.leaf_source_transforms,
            reciprocal_modes=self.reciprocal_coefficients.size - 1,
            nufft_targets=targets.shape[0],
        )

    def _reciprocal_space(self, wrapped: FloatArray) -> NDArray[np.complex128]:
        finufft = _load_finufft()
        if not len(wrapped):
            return np.empty(0, dtype=np.complex128)
        theta = (2 * np.pi / self.density.tree.width) * wrapped
        return finufft.nufft3d2(
            np.ascontiguousarray(theta[:, 0]),
            np.ascontiguousarray(theta[:, 1]),
            np.ascontiguousarray(theta[:, 2]),
            np.ascontiguousarray(self.reciprocal_coefficients),
            eps=self.tolerance,
            isign=+1,
            nthreads=1,
        )


def _load_finufft() -> ModuleType:
    try:
        import finufft
    except ModuleNotFoundError as error:
        if error.name != "finufft":
            raise
        raise ModuleNotFoundError(
            "FastPeriodicDmk requires optional dependency 'finufft'; "
            "install pymuffintin[nufft]."
        ) from error
    return finufft
