#!/usr/bin/env python3
"""Apply dense and fast periodic DMK in a native-library-isolated process."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from pymuffintin.coulomb import AdaptiveTree, FastPeriodicDmk, LeafDensity, PeriodicDmk


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    with np.load(args.input) as source:
        coefficient_basis = str(source["coefficient_basis"])
        if coefficient_basis != "first_kind_chebyshev":
            raise ValueError("periodic DMK input must use first-kind Chebyshev coefficients")
        tree = AdaptiveTree.uniform(
            origin=np.asarray(source["tree_origin"], dtype=np.float64),
            lattice=np.asarray(source["tree_lattice"], dtype=np.float64),
            level=int(source["tree_level"]),
            periodic=(True, True, True),
        )
        density = LeafDensity(tree, np.asarray(source["density_chebyshev_coefficients"]))
        pre_removed_mean = np.asarray(source["pre_removed_mean"]).copy()
        targets = np.asarray(source["targets"], dtype=np.float64)
        settings = dict(
            density=density,
            tolerance=float(source["tolerance"]),
            source_quadrature_order=int(source["source_quadrature_order"]),
        )
        fast, work = FastPeriodicDmk(
            **settings,
            gaussian_order=int(source["gaussian_order"]),
        ).apply_with_work(targets)
        dense = PeriodicDmk(
            **settings, local_quadrature_order=int(source["local_quadrature_order"])
        ).apply(targets)
    np.savez(
        args.output,
        coefficient_basis=np.asarray(coefficient_basis),
        pre_removed_mean=pre_removed_mean,
        fast_potential=fast,
        dense_potential=dense,
        fast_work_total=np.asarray(work.total),
    )


if __name__ == "__main__":
    main()
