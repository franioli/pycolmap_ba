"""Custom bundle adjustment on top of pycolmap.

Layers, kept apart on purpose:

* `pycolmap_ba.core` - what pycolmap does not provide: extra residual blocks
  (marker/GCP observations and world priors, camera pose priors, LiDAR / TLS
  reference-surface constraints) added to COLMAP's own Ceres problem, plus the
  registration, assembly, solve, filtering and covariance around them.
* `pycolmap_ba.geometry` - triangulation, similarity estimation, pose metrics.
* `pycolmap_ba.georef` - bring a free reconstruction into the world frame
  (alignment from 3D point pairs, and its assessment).
* `pycolmap_ba.crs` - `ReferenceSystem`: solve in a local metric ENU frame,
  convert to and from any CRS (ellipsoidal heights).
* `pycolmap_ba.project` - `Project`, the data of one survey epoch, and one plain
  function per processing step (constraints, alignment, export) that converts
  between the project CRS and the bundle frame. `pycolmap_ba.collimation` reads
  markers from a gcp-collimator project. `crs`, `project` and `collimation` need
  the `geo` extra and are not imported here.
* `pycolmap_ba.plotting` - keypoints, matches, tie points and markers on the
  images; needs the `plot` extra and is not imported here.
* `pycolmap_ba.utils` - perturbation, printed reports, export.

Dependencies point one way: `core` (with `geometry`) is built on pycolmap and works
on plain data - dicts, arrays, DataFrames - and imports none of the layers above.
`crs`, `project`, `collimation`, plotting and the rest are optional layers on top of
it; a feature that needs a CRS, project metadata or paths belongs in a layer, not in
the core.
`tests/test_core_independence.py` enforces it.

The names below are re-exported for convenience; the submodules remain the
canonical import path.
"""

from . import core, geometry, georef, utils
from .core import (
    BundleResult,
    CameraPoseConstraints,
    CloudAlignmentError,
    IntrinsicsPriors,
    MarkerConstraints,
    ReferenceCloud,
    ReferenceCloudConstraints,
    ResectionResult,
    SolverOptions,
    run_bundle_adjustment,
    run_cloud_constrained_bundle_adjustment,
    space_resection,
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
    "IntrinsicsPriors",
    "MarkerConstraints",
    "ReferenceCloud",
    "ReferenceCloudConstraints",
    "ResectionResult",
    "SolverOptions",
    "accuracy_report",
    "banner",
    "block_report",
    "check_cloud_compatibility",
    "core",
    "geometry",
    "georef",
    "run_bundle_adjustment",
    "run_cloud_constrained_bundle_adjustment",
    "space_resection",
    "utils",
]
