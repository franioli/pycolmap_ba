"""Helpers: perturbation, printed reports, export and cloud registration.

The steps around a bundle adjustment that need more than pycolmap or are not
estimation: `prealign` (the guarded cloud bundle and its ICP registration) and
`compatibility` (is the block within reach of the cloud) among them. Filtering is
part of `core`; its names are re-exported here.
"""

from ..core.filtering import (
    FilterOptions,
    filter_points_by_covariance,
    filter_reconstruction,
    surviving_blocks,
)

# Geometry and georeferencing live in `pycolmap_ba.geometry` / `.georef`; these
# names are re-exported only so existing `utils.<name>` code keeps working.
from ..geometry import camera_center_rmse, rotation_error_deg, umeyama
from ..georef import align_to_positions
from .compatibility import (
    CompatibilityOptions,
    CompatibilityReport,
    check_cloud_compatibility,
    sparse_xyz,
    surface_separation,
)
from .io import export_reconstruction, save_point_cloud_as_ply, save_points_as_ply
from .perturb import Perturbation, PerturbationReport, perturb_reconstruction
from .prealign import (
    CloudAlignmentError,
    PrealignResult,
    prealign_to_reference,
    residual_rms,
    run_cloud_constrained_bundle_adjustment,
)
from .report import (
    GroundTruth,
    accuracy_report,
    banner,
    block_report,
    compare_to_reconstruction,
    nmad,
    stats,
)

__all__ = [
    "CloudAlignmentError",
    "CompatibilityOptions",
    "CompatibilityReport",
    "FilterOptions",
    "GroundTruth",
    "Perturbation",
    "PerturbationReport",
    "PrealignResult",
    "accuracy_report",
    "align_to_positions",
    "banner",
    "block_report",
    "camera_center_rmse",
    "check_cloud_compatibility",
    "compare_to_reconstruction",
    "export_reconstruction",
    "filter_points_by_covariance",
    "filter_reconstruction",
    "nmad",
    "perturb_reconstruction",
    "prealign_to_reference",
    "residual_rms",
    "rotation_error_deg",
    "run_cloud_constrained_bundle_adjustment",
    "save_point_cloud_as_ply",
    "save_points_as_ply",
    "sparse_xyz",
    "stats",
    "surface_separation",
    "surviving_blocks",
    "umeyama",
]
