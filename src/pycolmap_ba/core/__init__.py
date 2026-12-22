"""Core: the bundle-adjustment machinery pycolmap does not provide.

Each module has one job, so a change to how a constraint is weighted, how the
block is registered, or how the result is filtered lands in exactly one place.

Constraints - extra residual blocks on COLMAP's own Ceres problem:

* `gcp`          - marker image observations and surveyed world coordinates
* `camera_pose`  - GNSS / INS pose priors
* `intrinsics`   - pseudo-observations on K (fx, fy, cx, cy, fx = fy) and distortion
* `ref_cloud`    - LiDAR / TLS reference-surface constraints on the tie points

Solving:

* `bundle`       - assemble and solve, again while outliers or cloud matches change
* `filtering`    - post-solve removal of unsupportable points
* `resection`    - the pose of a single image from control points (scipy)

`covariance` covers both ends of the weighting convention every constraint
above shares: `cov_in_tie_units`/`covs_in_tie_units` whiten a constraint going
in, `variance_factor` and the `*_covariances` functions correctly scale what
comes out (`pycolmap.BACovariance` posterior). It lives here too, rather than
in `utils`, because every function in it takes or is a method of
`BundleResult`. Registration onto a reference cloud (`utils.prealign`) is a layer on
top, since it needs open3d.
"""

from .bundle import (
    BundleResult,
    SolverOptions,
    build_config,
    run_bundle_adjustment,
)
from .camera_pose import CameraPoseConstraints, add_camera_pose_constraints
from .covariance import (
    VarianceFactor,
    camera_center_covariances,
    camera_pose_covariances,
    cov_in_tie_units,
    covs_in_tie_units,
    estimate_covariance,
    marker_covariances,
    point_covariances,
    std_norm,
    variance_factor,
)
from .filtering import (
    FilterOptions,
    filter_points_by_covariance,
    filter_reconstruction,
)
from .gcp import MarkerConstraints, add_marker_constraints
from .intrinsics import (
    IntrinsicsPriors,
    add_intrinsics_priors,
    intrinsics_covariances,
    intrinsics_prior_table,
)
from .ref_cloud import (
    CorrespondenceStats,
    DatumInformation,
    ReferenceCloud,
    ReferenceCloudConstraints,
    ReferenceResidual,
    add_reference_cloud_constraints,
    datum_information,
)
from .resection import ResectionResult, space_resection

__all__ = [
    "BundleResult",
    "CameraPoseConstraints",
    "CorrespondenceStats",
    "DatumInformation",
    "FilterOptions",
    "IntrinsicsPriors",
    "MarkerConstraints",
    "ReferenceCloud",
    "ReferenceCloudConstraints",
    "ReferenceResidual",
    "ResectionResult",
    "SolverOptions",
    "VarianceFactor",
    "add_camera_pose_constraints",
    "add_intrinsics_priors",
    "add_marker_constraints",
    "add_reference_cloud_constraints",
    "build_config",
    "camera_center_covariances",
    "camera_pose_covariances",
    "cov_in_tie_units",
    "covs_in_tie_units",
    "datum_information",
    "estimate_covariance",
    "filter_points_by_covariance",
    "filter_reconstruction",
    "intrinsics_covariances",
    "intrinsics_prior_table",
    "marker_covariances",
    "point_covariances",
    "run_bundle_adjustment",
    "space_resection",
    "std_norm",
    "variance_factor",
]
