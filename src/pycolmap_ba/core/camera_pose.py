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
import pyceres
import pycolmap
from pycolmap import cost_functions

from .common import cauchy_loss, check_sigma, pose_block
from .covariance import cov_in_tie_units
from .formatting import fmt_sigma, overrides

__all__ = [
    "CameraPoseConstraints",
    "add_camera_pose_constraints",
]


@dataclass(repr=False)
class CameraPoseConstraints:
    """Prior poses for the cameras, typically GNSS or GNSS/INS.

    Positions alone reproduce what COLMAP's native pose priors do; adding
    `sigma_rot_deg` also constrains the rotations, which the native priors
    cannot. Be aware that once the cameras are constrained, the resulting
    camera-pose residual is a *fit* to data the bundle was given, not an
    independent accuracy figure.

    Attributes:
        positions: Prior camera **centres** (not translation vectors) per image
            name, in world coordinates, metres.
        sigma_m: 1-sigma position accuracy, metres. Scalar or (x, y, z).
        cam_from_world: Prior full poses per image name. Required when
            `sigma_rot_deg` is set, ignored otherwise.
        sigma_rot_deg: 1-sigma attitude accuracy, degrees. None keeps the
            constraint position-only, except for the images in
            `image_sigma_rot_deg`.
        robust_loss_scale: Cauchy scale for the priors. None = plain quadratic.
        image_sigma_m: Per-image override of `sigma_m`, by image name, scalar or
            (x, y, z). For images of mixed quality. A name that is not in
            `positions` raises (a typo would otherwise silently keep the default).
        image_sigma_rot_deg: Per-image attitude sigma, degrees, by image name.
            Overrides `sigma_rot_deg`, and constrains the rotation of that image
            even if `sigma_rot_deg` is None. The image needs a prior in
            `cam_from_world`. Images with a position but no attitude sigma keep
            their position prior only.
    """

    positions: dict[str, np.ndarray]
    sigma_m: float | Sequence[float] | np.ndarray = 0.10
    cam_from_world: dict[str, pycolmap.Rigid3d] | None = None
    sigma_rot_deg: float | None = None
    robust_loss_scale: float | None = None
    image_sigma_m: Mapping[str, float | Sequence[float] | np.ndarray] | None = None
    image_sigma_rot_deg: Mapping[str, float] | None = None

    def __repr__(self) -> str:
        n_pose = len(self.cam_from_world or {})
        return (
            f"CameraPoseConstraints({len(self.positions)} positions, "
            f"{n_pose} attitudes)"
        )

    def __str__(self) -> str:
        """A readable summary: counts, the default sigmas and the overrides."""
        attitude = (
            "none" if self.sigma_rot_deg is None else f"{self.sigma_rot_deg:g} deg"
        )
        loss = (
            "none"
            if self.robust_loss_scale is None
            else f"Cauchy {self.robust_loss_scale:g}"
        )
        n_pose = len(self.cam_from_world or {})
        lines = [
            f"CameraPoseConstraints: {len(self.positions)} positions, "
            f"{n_pose} attitude priors",
            f"  default sigma: position {fmt_sigma(self.sigma_m)} m, "
            f"attitude {attitude}; loss {loss}",
            "  per-image sigma: "
            + overrides(position=self.image_sigma_m, attitude=self.image_sigma_rot_deg),
        ]
        return "\n".join(lines)

    def position_sigma(self, name: str) -> np.ndarray:
        """The (x, y, z) 1-sigma of an image's position prior, metres."""
        sigma = (self.image_sigma_m or {}).get(name, self.sigma_m)
        return np.broadcast_to(np.asarray(sigma, dtype=float), (3,)).copy()

    def rotation_sigma_deg(self, name: str) -> float | None:
        """The attitude 1-sigma of an image, degrees; None if not constrained."""
        override = (self.image_sigma_rot_deg or {}).get(name)
        return self.sigma_rot_deg if override is None else float(override)

    def __post_init__(self) -> None:
        if self.sigma_rot_deg is not None and self.cam_from_world is None:
            raise ValueError("sigma_rot_deg requires cam_from_world prior poses")
        unknown = sorted(set(self.image_sigma_m or {}) - set(self.positions))
        if unknown:
            raise ValueError(f"image_sigma_m names images not in positions: {unknown}")
        unknown = sorted(
            set(self.image_sigma_rot_deg or {}) - set(self.cam_from_world or {})
        )
        if unknown:
            raise ValueError(
                f"image_sigma_rot_deg names images without a cam_from_world: {unknown}"
            )
        for sigma in [self.sigma_m, *(self.image_sigma_m or {}).values()]:
            check_sigma(sigma, "position sigma", 3)
        for sigma in [self.sigma_rot_deg, *(self.image_sigma_rot_deg or {}).values()]:
            if sigma is not None:
                check_sigma(sigma, "attitude sigma")

    def constrains(self, name: str) -> bool:
        """Whether the image gets a prior: a position, or an attitude with a sigma."""
        return name in self.positions or self._is_6dof(name)

    def _is_6dof(self, name: str) -> bool:
        return (
            name in (self.cam_from_world or {})
            and self.rotation_sigma_deg(name) is not None
        )


def add_camera_pose_constraints(
    problem: pyceres.Problem,
    reconstruction: pycolmap.Reconstruction,
    priors: CameraPoseConstraints,
    tie_points_sigma_px: float,
    retained: list[Any],
) -> tuple[list[Any], list[Any]]:
    """Constrain camera poses to prior positions, optionally with rotations.

    COLMAP ships a native position-prior bundle adjuster
    (`create_pose_prior_ceres_bundle_adjuster` with
    `PosePriorBundleAdjustmentOptions`). This is the flexible alternative: the
    priors live in the same problem as any other constraint added here, and the
    rotations can be constrained too. Priors of images that are not being adjusted
    are ignored.

    Args:
        problem: The Ceres problem from the single bundle adjuster.
        reconstruction: Provides the pose parameter blocks.
        priors: Prior poses and their sigmas.
        tie_points_sigma_px: Reference sigma for the weighting.
        retained: Keep-alive list for the cost functions.

    Returns:
        `(position_blocks, pose_blocks)`: the residual-block ids of the position
        priors (3 rows each) and of the 6-DoF priors (6 rows each).
    """
    robust = cauchy_loss(priors.robust_loss_scale)
    position_blocks: list[Any] = []
    pose_blocks: list[Any] = []
    for image in reconstruction.images.values():
        if not priors.constrains(image.name):
            continue
        params = pose_block(problem, reconstruction, image)
        if params is None:
            continue
        if not image.is_ref_in_frame():
            raise NotImplementedError(
                "pose priors assume one camera per frame; image "
                f"{image.name!r} is not the frame reference sensor"
            )
        pos_cov = cov_in_tie_units(
            priors.position_sigma(image.name), tie_points_sigma_px, 3
        )
        if priors._is_6dof(image.name):
            prior_pose = priors.cam_from_world[image.name]
            rot_sigma = priors.rotation_sigma_deg(image.name)
            # AbsolutePosePriorCost's residual is [rotation(3, rad), position(3, m)],
            # so the rotation sigma enters in radians. Its position component is
            # R @ (C_prior - C), in the camera axes, so a sigma given in world axes
            # must be rotated into them: Cov = R @ Cov(C) @ R^T, with this image's
            # own prior rotation R.
            rot_cov = cov_in_tie_units(np.deg2rad(rot_sigma), tie_points_sigma_px, 3)
            R = prior_pose.rotation.matrix()
            pose_cov = np.block(
                [
                    [rot_cov, np.zeros((3, 3))],
                    [np.zeros((3, 3)), R @ pos_cov @ R.T],
                ]
            )
            cost = cost_functions.AbsolutePosePriorCost(pose_cov, prior_pose)
            blocks = pose_blocks
        else:
            # AbsolutePosePositionPriorCost, NOT NormalPrior. COLMAP's pose
            # parameter block is rig_from_world = (quaternion, t), and the camera
            # centre is C = -R^T t. This cost's residual evaluates to
            # C_prior - C_est directly in world axes, so the sigma really is
            # metres on the CENTRE, in world axes. A NormalPrior on the same
            # block would constrain t instead, which is a different quantity
            # and silently wrong.
            cost = cost_functions.AbsolutePosePositionPriorCost(
                pos_cov, np.asarray(priors.positions[image.name], dtype=float)
            )
            blocks = position_blocks
        retained.append(cost)
        blocks.append(problem.add_residual_block(cost, robust, [params]))
    return position_blocks, pose_blocks
