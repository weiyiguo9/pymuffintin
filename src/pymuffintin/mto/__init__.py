from typing import TYPE_CHECKING

from .usw import (
    HARMONICS_L4,
    IDENTITY_HARMONICS_L4,
    RealHarmonic,
    bare_structure_matrix,
    bloch_fold_usw_coefficients,
    bloch_sum,
    cluster_bloch_sum,
    constant_interstitial_volume,
    evaluate_usw,
    evaluate_bloch_usw,
    evaluate_folded_usw,
    interstitial_volume,
    lattice_cluster,
    real_spherical_harmonics,
    usw_matrices,
    usw_matrices_with_energy_derivative,
)
from .vd import (
    VdCoefficients,
    build_vd_coefficients,
    combine_usw,
    constrained_vd_weights,
    divided_differences,
)
from .omt import (
    OmtFitDiagnostics,
    OmtShellReference,
    fit_omt_shells,
    nearest_neighbor_distance,
    overlap_fractions,
    periodic_distances,
)
from .shell import (
    FreeContinuation,
    continuation_jets,
    exponential_mesh,
    exponential_mesh_count,
    free_continuation,
    snap_to_exponential_mesh,
    sphere_images,
)
from .kink import (
    BoundaryJets,
    DownfoldedKink,
    KinkMesh,
    build_kink_mesh,
    downfold_kink,
    downfold_kink_mesh,
)
from .nmto import (
    GreenMesh,
    LowdinResult,
    NmtoResult,
    build_nmto,
    confluent_divided_difference,
    green_mesh,
    lagrange_matrices,
    lowdin_orthogonalize,
    nmto_hamiltonian_overlap,
    ordinary_divided_differences,
)
from .electrons import (
    NmtoBands,
    NmtoOccupations,
    fermi_dirac_occupations,
    interpolate_nmto_basis,
    nmto_density_matrices,
    sample_nmto_density,
    solve_nmto_bands,
)
from .periodic_density import PeriodicNmtoBasisEvaluator
if TYPE_CHECKING:
    from .scf import BdmkSettings, NmtoScfInput, NmtoScfResult, NmtoScfSettings

__all__ = [
    "HARMONICS_L4",
    "IDENTITY_HARMONICS_L4",
    "BdmkSettings",
    "BoundaryJets",
    "DownfoldedKink",
    "GreenMesh",
    "KinkMesh",
    "LowdinResult",
    "NmtoResult",
    "NmtoScfInput",
    "NmtoScfResult",
    "NmtoScfSettings",
    "recipe_annotations",
    "NmtoBands",
    "NmtoOccupations",
    "FreeContinuation",
    "OmtFitDiagnostics",
    "OmtShellReference",
    "PeriodicNmtoBasisEvaluator",
    "RealHarmonic",
    "VdCoefficients",
    "bare_structure_matrix",
    "bloch_fold_usw_coefficients",
    "bloch_sum",
    "cluster_bloch_sum",
    "build_vd_coefficients",
    "build_kink_mesh",
    "build_nmto",
    "combine_usw",
    "constant_interstitial_volume",
    "constrained_vd_weights",
    "confluent_divided_difference",
    "divided_differences",
    "evaluate_usw",
    "evaluate_bloch_usw",
    "evaluate_folded_usw",
    "continuation_jets",
    "exponential_mesh",
    "exponential_mesh_count",
    "fit_omt_shells",
    "free_continuation",
    "nearest_neighbor_distance",
    "snap_to_exponential_mesh",
    "sphere_images",
    "fermi_dirac_occupations",
    "green_mesh",
    "interstitial_volume",
    "interpolate_nmto_basis",
    "lattice_cluster",
    "lagrange_matrices",
    "lowdin_orthogonalize",
    "nmto_hamiltonian_overlap",
    "nmto_density_matrices",
    "ordinary_divided_differences",
    "overlap_fractions",
    "periodic_distances",
    "real_spherical_harmonics",
    "usw_matrices",
    "usw_matrices_with_energy_derivative",
    "sample_nmto_density",
    "solve_nmto_bands",
    "run_nmto_scf",
    "downfold_kink",
    "downfold_kink_mesh",
]


def __getattr__(name: str):
    if name in {
        "BdmkSettings",
        "NmtoScfInput",
        "NmtoScfResult",
        "NmtoScfSettings",
        "recipe_annotations",
        "run_nmto_scf",
    }:
        from . import scf

        return getattr(scf, name)
    raise AttributeError(name)
