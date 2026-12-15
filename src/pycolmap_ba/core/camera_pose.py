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

    def __post_init__(self):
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
        sigmas = [self.sigma_m, *(self.image_sigma_m or {}).values()]
        for sigma in sigmas:
            try:
                values = np.broadcast_to(np.asarray(sigma, dtype=float), (3,))
            except ValueError:
                raise ValueError(
                    f"position sigma must be a scalar or (x, y, z), got {sigma!r}"
                ) from None
            if not np.all(np.isfinite(values) & (values > 0)):
                raise ValueError(f"position sigma must be positive, got {sigma!r}")
        rot = [self.sigma_rot_deg, *(self.image_sigma_rot_deg or {}).values()]
        if any(r is not None and not (np.isfinite(r) and r > 0) for r in rot):
            raise ValueError("attitude sigmas must be positive")


def add_camera_pose_constraints(
    problem: pyceres.Problem,
    reconstruction: pycolmap.Reconstruction,
    priors: CameraPoseConstraints,
    tie_points_sigma_px: float,
    retained: list[Any],
) -> list[Any]:
    """Constrain camera poses to prior positions, optionally with rotations.

    COLMAP ships a native position-prior bundle adjuster
    (`create_pose_prior_ceres_bundle_adjuster` with
    `PosePriorBundleAdjustmentOptions`). This is the flexible alternative: the
    priors live in the same problem as any other constraint added here, and the
    rotations can be constrained too.

    Args:
        problem: The Ceres problem from the single bundle adjuster.
        reconstruction: Provides the pose parameter blocks.
        priors: Prior poses and their sigmas.
        tie_points_sigma_px: Reference sigma for the weighting.
        retained: Keep-alive list for the cost functions.

    Returns:
        The residual-block ids added, one per registered image with a prior,
        kept so this group's residuals can be evaluated after the solve.
    """
    prior_poses = priors.cam_from_world or {}
    robust = (
        pyceres.CauchyLoss(priors.robust_loss_scale)
        if priors.robust_loss_scale is not None
        else None
    )

    residual_blocks: list[Any] = []
    for image in reconstruction.images.values():
        pos_cov = cov_in_tie_units(
            priors.position_sigma(image.name), tie_points_sigma_px, 3
        )
        rot_sigma = priors.rotation_sigma_deg(image.name)
        prior_pose = prior_poses.get(image.name)
        if rot_sigma is not None and prior_pose is not None:
            if not image.is_ref_in_frame():
                raise NotImplementedError(
                    "6-DoF pose priors assume one camera per frame; image "
                    f"{image.name!r} is not the frame reference sensor"
                )
            # AbsolutePosePriorCost's residual is [rotation(3, rad), position(3, m)],
            # so the rotation sigma enters in radians. Its position component is on
            # the raw translation t = -R @ C, not on the centre C, so an anisotropic
            # sigma in world axes must be rotated into that frame first:
            # dt = -R @ dC  =>  Cov(t) = R @ Cov(C) @ R^T, with this image's own
            # prior rotation R.
            rot_cov = cov_in_tie_units(np.deg2rad(rot_sigma), tie_points_sigma_px, 3)
            R = prior_pose.rotation.matrix()
            pose_cov = np.block(
                [
                    [rot_cov, np.zeros((3, 3))],
                    [np.zeros((3, 3)), R @ pos_cov @ R.T],
                ]
            )
            cost = cost_functions.AbsolutePosePriorCost(pose_cov, prior_pose)
        elif image.name in priors.positions:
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
        else:
            continue
        retained.append(cost)
        residual_blocks.append(
            problem.add_residual_block(
                cost,
                robust,
                [reconstruction.frames[image.frame_id].rig_from_world.params],
            )
        )
    return residual_blocks
