"""Custom bundle adjustment on top of pycolmap.

Layers, kept apart on purpose:

* `pycolmap_ba.core` - what pycolmap does not provide: extra residual blocks
  (marker/GCP observations and world priors, camera pose priors, LiDAR / TLS
  reference-surface constraints) added to COLMAP's own Ceres problem, plus the
  registration, assembly, solve, filtering and covariance around them.
* `pycolmap_ba.frontend` - thin wrappers over native pycolmap calls, only where
  the option plumbing is tedious. Anything not here should be called on
  `pycolmap` directly.
* `pycolmap_ba.geometry` - triangulation, similarity estimation, pose metrics.
* `pycolmap_ba.georef` - bring a free reconstruction into the world frame
  (alignment from 3D point pairs, and its assessment).
* `pycolmap_ba.plotting` - keypoints, matches, tie points and markers on the
  images; needs the `plot` extra and is not imported here.
* `pycolmap_ba.utils` - perturbation, printed reports, export.

The names below are re-exported for convenience; the submodules remain the
canonical import path.
"""

from . import core, frontend, geometry, georef, utils
from .core import (
    BundleResult,
    CameraPoseConstraints,
    CloudAlignmentError,
    MarkerConstraints,
    ReferenceCloud,
    ReferenceCloudConstraints,
    SolverOptions,
    run_bundle_adjustment,
    run_cloud_constrained_bundle_adjustment,
)
from .utils import (
    FilterOptions,
    GroundTruth,
    accuracy_report,
    banner,
    block_report,
    check_cloud_compatibility,
)

__all__ = [
    "BundleResult",
    "CameraPoseConstraints",
    "CloudAlignmentError",
    "FilterOptions",
    "GroundTruth",
    "MarkerConstraints",
    "ReferenceCloud",
    "ReferenceCloudConstraints",
    "SolverOptions",
    "accuracy_report",
    "banner",
    "block_report",
    "check_cloud_compatibility",
    "core",
    "frontend",
    "geometry",
    "georef",
    "run_bundle_adjustment",
    "run_cloud_constrained_bundle_adjustment",
    "utils",
]
