"""Backend: extra residual blocks that pycolmap does not provide.

COLMAP's own bundle adjuster handles tie points. This module adds constraints
to *that same* Ceres problem - marker (GCP / check-point) observations, marker
world coordinates, camera pose priors - as plain residual blocks over the
parameter blocks COLMAP already owns. Nothing here touches `Point3D` or `Track`
structures.

Dataset-agnostic on purpose: inputs are plain dicts, DataFrames and arrays.

Weighting
---------
All sigmas are given in **native units** (pixels, metres, degrees). COLMAP adds
its tie-point reprojection residuals *unweighted*, i.e. with an implicit sigma
of 1 px, so every other sigma is internally divided by `tie_points_sigma_px` to
put the whole problem in one consistent whitened least-squares system. Callers
never do that arithmetic themselves. See `docs/gcp_bundle_adjustment.md` §4.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import pyceres
import pycolmap
from pycolmap import cost_functions

from .covariance import cov_in_tie_units
from .formatting import fmt_sigma, overrides

__all__ = [
    "MarkerConstraints",
    "add_marker_constraints",
]


@dataclass(repr=False)
class MarkerConstraints:
    """Marker (GCP / check point) observations and world coordinates.

    A marker contributes two independent kinds of information: its image
    measurements (always used, for every marker) and its surveyed world
    coordinate (used only for markers listed in `control_names`). Markers left
    out of `control_names` become **check points**: they are triangulated by the
    bundle but never constrained, so their error is an unbiased accuracy
    estimate.

    Attributes:
        observations: Columns `image_name`, `marker_name`, `u`, `v`. Image
            coordinates in pixels, in the same convention as the keypoints
            (COLMAP stores them at full resolution).
        xyz: Surveyed / initial world coordinates per marker name, metres. Used
            to initialise every marker and to constrain the control ones.
        control_names: Markers to constrain with their world coordinate. None
            means *all* markers are control (no check points).
        sigma_px: 1-sigma accuracy of the image measurements, pixels. Marking a
            target by hand is typically far less precise than an automatic tie
            point, so this is usually larger than `tie_points_sigma_px`.
        sigma_m: 1-sigma accuracy of the surveyed coordinates, metres. Scalar
            or (x, y, z) in the world axes; height is commonly looser than
            planimetry. Set it to what the survey actually achieved - tighter is
            not safer, it just forces the block onto survey noise. The default
            for every marker not in `marker_sigma_m`.
        marker_sigma_m: Per-marker override of `sigma_m`, by marker name, scalar
            or (x, y, z). For markers of mixed quality: a surveyed target next to
            a point picked in a point cloud, say `{"17": (0.5, 0.5, 1.0)}`. Only
            control markers have a world prior, so it does nothing for a check
            point. A name that is not in `xyz` raises (a typo would otherwise
            silently keep the default).
        robust_loss_scale: Cauchy scale for the marker *image* residuals, to
            absorb mis-identified targets. None disables robustification. The
            world priors are always plain quadratic.
        marker_sigma_px: Per-marker override of `sigma_px`, by marker name. For
            marks of mixed quality, say a marker that is hard to pinpoint. A
            name that is not in `xyz` raises.
    """

    observations: pd.DataFrame
    xyz: dict[str, np.ndarray]
    control_names: Sequence[str] | None = None
    sigma_px: float = 1.0
    sigma_m: float | Sequence[float] | np.ndarray = (0.02, 0.02, 0.03)
    marker_sigma_m: Mapping[str, float | Sequence[float] | np.ndarray] | None = None
    robust_loss_scale: float | None = 2.8
    marker_sigma_px: Mapping[str, float] | None = None

    def __repr__(self) -> str:
        marks = len(self.observations)
        control = (
            len(self.xyz) if self.control_names is None else len(self.control_names)
        )
        return (
            f"MarkerConstraints({len(self.xyz)} markers, {control} control, "
            f"{marks} marks)"
        )

    def __str__(self) -> str:
        """A readable summary: counts, the default sigmas and the overrides."""
        control = (
            list(self.xyz) if self.control_names is None else list(self.control_names)
        )
        check = [n for n in self.xyz if n not in control]
        loss = (
            "none"
            if self.robust_loss_scale is None
            else f"Cauchy {self.robust_loss_scale:g}"
        )
        return "\n".join(
            [
                f"MarkerConstraints: {len(self.xyz)} markers, "
                f"{len(self.observations)} marks",
                f"  control ({len(control)}): {', '.join(map(str, control)) or '-'}",
                f"  check   ({len(check)}): {', '.join(map(str, check)) or '-'}",
                f"  default sigma: world {fmt_sigma(self.sigma_m)} m, "
                f"image {self.sigma_px:g} px; image loss {loss}",
                "  per-marker sigma: "
                + overrides(world=self.marker_sigma_m, image=self.marker_sigma_px),
            ]
        )

    def image_sigma(self, name: str) -> float:
        """The 1-sigma of a marker's image measurements, pixels."""
        return float((self.marker_sigma_px or {}).get(name, self.sigma_px))

    def world_sigma(self, name: str) -> np.ndarray:
        """The (x, y, z) 1-sigma of a marker's world prior, metres."""
        overrides = self.marker_sigma_m or {}
        sigma = overrides.get(name, self.sigma_m)
        return np.broadcast_to(np.asarray(sigma, dtype=float), (3,)).copy()

    def __post_init__(self) -> None:
        unknown = sorted(set(self.marker_sigma_m or {}) - set(self.xyz))
        if unknown:
            raise ValueError(f"marker_sigma_m names markers not in xyz: {unknown}")
        unknown = sorted(set(self.marker_sigma_px or {}) - set(self.xyz))
        if unknown:
            raise ValueError(f"marker_sigma_px names markers not in xyz: {unknown}")
        for sigma in [self.sigma_px, *(self.marker_sigma_px or {}).values()]:
            if not (np.isfinite(sigma) and sigma > 0):
                raise ValueError(f"image sigma must be positive, got {sigma!r}")
        for name in [None, *(self.marker_sigma_m or {})]:
            sigma = self.sigma_m if name is None else self.marker_sigma_m[name]
            try:
                values = np.broadcast_to(np.asarray(sigma, dtype=float), (3,))
            except ValueError:
                raise ValueError(
                    f"sigma of {name or 'sigma_m'!r} must be a scalar or (x, y, z), "
                    f"got {sigma!r}"
                ) from None
            if not np.all(np.isfinite(values) & (values > 0)):
                raise ValueError(
                    f"sigma of {name or 'sigma_m'!r} must be positive, got {sigma!r}"
                )


def add_marker_constraints(
    problem: pyceres.Problem,
    reconstruction: pycolmap.Reconstruction,
    markers: MarkerConstraints,
    tie_points_sigma_px: float,
    retained: list[Any],
) -> tuple[dict[str, np.ndarray], list[Any], list[Any]]:
    """Add marker image residuals and world priors to an existing problem.

    Each marker becomes a 3-vector parameter block owned by this module, so the
    reconstruction's Point3D / Track structures are never touched. Image
    residuals tie that block to the poses and intrinsics; world priors tie it to
    the surveyed coordinate.

    Args:
        problem: The Ceres problem from the *single* bundle adjuster.
        reconstruction: Provides images, cameras and pose parameter blocks.
        markers: Observations, coordinates, control list and sigmas.
        tie_points_sigma_px: Reference sigma for the weighting (see module doc).
        retained: List that keeps cost functions alive - pyceres does not take
            ownership, and a garbage-collected cost function leaves the solver
            reading freed memory.

    Returns:
        `(marker_xyz, image_blocks, world_blocks)` where `marker_xyz` maps
        marker name to the parameter block the solver will optimise, and the
        two lists are the residual-block ids added, kept so the residuals of
        each group can be evaluated after the solve.
    """
    image_covs: dict[str, np.ndarray] = {}

    # Own, mutable copies: these are the parameter blocks Ceres writes into.
    marker_xyz = {name: np.array(xyz, dtype=float) for name, xyz in markers.xyz.items()}
    by_name = {im.name: im for im in reconstruction.images.values()}
    robust = (
        pyceres.CauchyLoss(markers.robust_loss_scale)
        if markers.robust_loss_scale is not None
        else None
    )

    image_blocks: list[Any] = []
    for obs in markers.observations.itertuples():
        image = by_name.get(obs.image_name)
        if image is None or obs.marker_name not in marker_xyz:
            continue  # marker not visible in this reconstruction
        if not image.is_ref_in_frame():
            raise NotImplementedError(
                "marker image residuals assume one camera per frame; image "
                f"{image.name!r} is not the frame reference sensor"
            )
        camera = reconstruction.cameras[image.camera_id]
        if obs.marker_name not in image_covs:
            image_covs[obs.marker_name] = cov_in_tie_units(
                markers.image_sigma(obs.marker_name), tie_points_sigma_px, 2
            )
        cost = cost_functions.ReprojErrorCost(
            camera.model, image_covs[obs.marker_name], np.array([obs.u, obs.v])
        )
        retained.append(cost)
        # Block order is positional: [point3D(3), cam_from_world(7), camera(N)].
        # For a single-camera rig cam_from_world == rig_from_world, and these are
        # live views into COLMAP's memory, so they are the same parameter blocks
        # COLMAP optimises - with the quaternion manifold already set.
        image_blocks.append(
            problem.add_residual_block(
                cost,
                robust,
                [
                    marker_xyz[obs.marker_name],
                    reconstruction.frames[image.frame_id].rig_from_world.params,
                    camera.params,
                ],
            )
        )

    # Only control markers get a world constraint; the rest stay free and act as
    # check points.
    control = (
        list(markers.control_names)
        if markers.control_names is not None
        else list(marker_xyz)
    )
    world_blocks: list[Any] = []
    for name in control:
        if name not in marker_xyz:
            continue
        # NormalPrior(mean, covariance) whitens internally: the residual is
        # chol(cov^-1)^T (x - mean), i.e. the Mahalanobis distance. Use the C++
        # factor, never a Python one: a Python cost function holds the GIL and
        # serialises Ceres's multithreaded pass over the tie-point residuals.
        world_cov = cov_in_tie_units(markers.world_sigma(name), tie_points_sigma_px, 3)
        cost = pyceres.factors.NormalPrior(markers.xyz[name], world_cov)
        retained.append(cost)
        world_blocks.append(problem.add_residual_block(cost, None, [marker_xyz[name]]))

    return marker_xyz, image_blocks, world_blocks
