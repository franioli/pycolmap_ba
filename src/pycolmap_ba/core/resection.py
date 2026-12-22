"""Space resection: the pose of one image from its control points.

Same inputs and camera models as the bundle, but only the six pose unknowns, solved
with scipy: COLMAP's adjuster only sets up images that have tie points. The survey
accuracy of the points goes into the weight of their marks.

    pose = space_resection("a.jpg", camera, markers, camera_poses)
    pose.cam_from_world, pose.sigma_center_m, pose.sigma_rot_deg, pose.residuals

Theory: `docs/space_resection.md`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import pycolmap
from scipy.optimize import OptimizeResult, least_squares
from scipy.spatial.transform import Rotation

from .camera_pose import CameraPoseConstraints
from .gcp import MarkerConstraints

__all__ = ["ResectionResult", "space_resection"]

# Scaled normal matrix above this condition number: the pose is not determined.
_MAX_CONDITION = 1e12
# The weights depend on the pose: solve, update them, solve again.
_WEIGHT_UPDATES = 3


@dataclass
class ResectionResult:
    """The pose of one image and its quality.

    Attributes:
        cam_from_world: The estimated pose.
        covariance: 6x6 a-priori covariance (from the input sigmas, not scaled by
            `sigma0`): rotation about the camera axes, radians, then the camera
            centre in world axes, metres.
        residuals: One row per mark of the image, indexed by marker: `kind`
            (control / check), `du`, `dv`, `px`, mark minus projection of the
            *surveyed* coordinate. Check points took no part in the estimate.
        redundancy: Observations minus unknowns. At 0 nothing checks the pose, at
            1 or 2 a blunder is hard to locate.
        sigma0: A-posteriori sigma of unit weight, about 1 if the input sigmas are
            right (NaN without redundancy).
        converged: The solver met its tolerance.
    """

    cam_from_world: pycolmap.Rigid3d
    covariance: np.ndarray
    residuals: pd.DataFrame
    redundancy: int
    sigma0: float
    converged: bool

    @property
    def center(self) -> np.ndarray:
        """Camera centre, world coordinates."""
        return self.cam_from_world.inverse().translation

    @property
    def sigma_rot_deg(self) -> np.ndarray:
        """1-sigma rotation about the camera x, y, z axes, degrees."""
        return np.degrees(np.sqrt(np.diag(self.covariance)[:3]))

    @property
    def sigma_center_m(self) -> np.ndarray:
        """1-sigma camera centre along the world axes, metres."""
        return np.sqrt(np.diag(self.covariance)[3:])


def _robust(residuals: np.ndarray, scale: float | None) -> np.ndarray:
    """Shrink each row so that its square is Ceres's Cauchy loss of it."""
    if scale is None:
        return residuals
    s = np.maximum((residuals**2).sum(axis=1, keepdims=True), 1e-30)
    return residuals * np.sqrt(scale**2 * np.log1p(s / scale**2) / s)


def _project(camera: pycolmap.Camera, in_camera: np.ndarray) -> np.ndarray:
    """Pixels of points in the camera frame; far away if behind the camera."""
    return np.nan_to_num(camera.img_from_cam(in_camera), nan=1e6)


def _whitening(
    camera: pycolmap.Camera,
    rotation: Rotation,
    offsets: np.ndarray,
    sigma_px: np.ndarray,
    sigma_xyz: np.ndarray,
) -> np.ndarray:
    """Per point, the 2x2 whitening of the mark and survey errors together, pixels."""
    survey = np.zeros((len(offsets), 2, 3))  # shift of the projection per sigma
    for k in range(3):
        step = np.zeros_like(offsets)
        step[:, k] = sigma_xyz[:, k]
        ahead = _project(camera, rotation.apply(offsets + step))
        behind = _project(camera, rotation.apply(offsets - step))
        survey[:, :, k] = (ahead - behind) / 2
    covariance = survey @ survey.transpose(0, 2, 1)
    covariance += sigma_px[:, None, None] ** 2 * np.eye(2)
    return np.linalg.inv(np.linalg.cholesky(covariance))


def _starting_poses(
    camera: pycolmap.Camera,
    uv: np.ndarray,
    xyz: np.ndarray,
    center: np.ndarray | None,
) -> list[tuple[Rotation, np.ndarray]]:
    """Approximate `(rotation, centre)` pairs from the data alone."""
    starts = []
    if center is not None and len(uv) >= 2:
        # Known centre: only the rotation that aligns the two bundles of rays is left.
        rays = np.array([camera.cam_ray_from_img(p) for p in uv])
        directions = xyz - center
        directions /= np.linalg.norm(directions, axis=1, keepdims=True)
        starts.append((Rotation.align_vectors(rays, directions)[0], center))
    if len(uv) >= 4:  # RANSAC, so a blunder in one mark does not spoil the start
        found = pycolmap.estimate_and_refine_absolute_pose(uv, xyz, camera)
        if found is not None:
            pose = found["cam_from_world"]
            starts.append(
                (Rotation.from_quat(pose.rotation.quat), pose.inverse().translation)
            )
    return starts


def space_resection(
    image_name: str,
    camera: pycolmap.Camera,
    markers: MarkerConstraints,
    camera_poses: CameraPoseConstraints | None = None,
    start: pycolmap.Rigid3d | None = None,
) -> ResectionResult:
    """Estimate the pose of one image from control points and an optional prior.

    The intrinsics are held fixed. The survey accuracy of the control points is added
    to that of their marks, which is the bundle's solution to first order.

    Args:
        image_name: The image, as named in `markers` and `camera_poses`.
        camera: Its calibration, any COLMAP model.
        markers: Marks, surveyed coordinates, control list and sigmas. Marks in
            other images are ignored.
        camera_poses: Prior position, and attitude if it has a sigma, of the image.
        start: Approximate pose. None derives it from the data: that takes four
            control points, or two and a prior position, or a prior attitude.

    Returns:
        A `ResectionResult`.

    Raises:
        ValueError: Not enough observations, no starting pose, or a geometry that
            does not determine the pose (say, points in line with the camera).
    """
    marks = markers.observations
    marks = marks[
        (marks.image_name == image_name) & marks.marker_name.isin(markers.xyz)
    ]
    names = markers.xyz if markers.control_names is None else markers.control_names
    is_control = marks.marker_name.isin(list(names)).to_numpy()
    control = marks[is_control]
    n = len(control)

    prior_center = prior_rotation = sigma_rot = None
    if camera_poses is not None and image_name in camera_poses.positions:
        prior_center = np.asarray(camera_poses.positions[image_name], dtype=float)
        sigma_center = camera_poses.position_sigma(image_name)
        sigma_rot = camera_poses.rotation_sigma_deg(image_name)
    if sigma_rot is not None:
        pose = camera_poses.cam_from_world[image_name]
        prior_rotation = Rotation.from_quat(pose.rotation.quat)

    redundancy = (
        2 * n + 3 * (prior_center is not None) + 3 * (sigma_rot is not None) - 6
    )
    if n == 0 or redundancy < 0:
        raise ValueError(
            f"{image_name}: {n} control points and "
            f"{'a' if prior_center is not None else 'no'} prior position do not "
            "determine the pose"
        )

    # Coordinates relative to the points, so large world coordinates cost no digits.
    surveyed = np.array([markers.xyz[m] for m in control.marker_name], dtype=float)
    origin = surveyed.mean(axis=0)
    xyz = surveyed - origin
    if prior_center is not None:
        prior_center = prior_center - origin
    uv = control[["u", "v"]].to_numpy(float)
    sigma_px = np.array([markers.image_sigma(m) for m in control.marker_name])
    sigma_xyz = np.array([markers.world_sigma(m) for m in control.marker_name])

    if start is not None:
        starts = [
            (
                Rotation.from_quat(start.rotation.quat),
                start.inverse().translation - origin,
            )
        ]
    else:
        starts = _starting_poses(camera, uv, xyz, prior_center)
        if prior_rotation is not None:
            starts.append((prior_rotation, prior_center))
    if not starts:
        raise ValueError(
            f"{image_name}: no starting pose from {n} points, give `start`"
        )

    def solve(
        rotation0: Rotation, center0: np.ndarray
    ) -> tuple[OptimizeResult, Rotation, np.ndarray]:
        def residuals(x: np.ndarray) -> np.ndarray:
            """Unknowns: rotation vector and centre shift, from the last pose."""
            rotation, center = Rotation.from_rotvec(x[:3]) * rotation0, center0 + x[3:]
            image = uv - _project(camera, rotation.apply(xyz - center))
            image = (whitening @ image[:, :, None])[:, :, 0]
            blocks = [_robust(image, markers.robust_loss_scale).ravel()]
            if prior_center is not None:
                prior = (center - prior_center) / sigma_center
                if prior_rotation is not None:
                    turn = (rotation * prior_rotation.inv()).as_rotvec(degrees=True)
                    prior = np.concatenate([prior, turn / sigma_rot])
                blocks.append(_robust(prior[None], camera_poses.robust_loss_scale)[0])
            return np.concatenate(blocks)

        for _ in range(_WEIGHT_UPDATES):
            whitening = _whitening(
                camera, rotation0, xyz - center0, sigma_px, sigma_xyz
            )
            solution = least_squares(
                residuals,
                np.zeros(6),
                jac="3-point",
                x_scale="jac",
                xtol=1e-12,
                ftol=1e-12,
                gtol=1e-12,
            )
            rotation0 = Rotation.from_rotvec(solution.x[:3]) * rotation0
            center0 = center0 + solution.x[3:]
        return solution, rotation0, center0

    best, rotation, center = min(
        (solve(*pose) for pose in starts), key=lambda s: s[0].cost
    )

    # Unit diagonal first: radians, metres and sigmas have very different scales.
    normal = best.jac.T @ best.jac
    scale = np.sqrt(np.diag(normal))
    if (
        not scale.all()
        or np.linalg.cond(normal / np.outer(scale, scale)) > _MAX_CONDITION
    ):
        raise ValueError(f"{image_name}: the control points do not determine the pose")
    covariance = np.linalg.inv(normal / np.outer(scale, scale)) / np.outer(scale, scale)

    center = center + origin
    cam_from_world = pycolmap.Rigid3d(
        pycolmap.Rotation3d(rotation.as_quat()), -rotation.apply(center)
    )
    every = np.array([markers.xyz[m] for m in marks.marker_name], dtype=float)
    difference = marks[["u", "v"]].to_numpy(float) - _project(
        camera, rotation.apply(every - center)
    )
    return ResectionResult(
        cam_from_world=cam_from_world,
        covariance=covariance,
        residuals=pd.DataFrame(
            {
                "kind": np.where(is_control, "control", "check"),
                "du": difference[:, 0],
                "dv": difference[:, 1],
                "px": np.linalg.norm(difference, axis=1),
            },
            index=pd.Index(marks.marker_name, name="marker"),
        ),
        redundancy=redundancy,
        sigma0=float(np.sqrt(2 * best.cost / redundancy)) if redundancy else np.nan,
        converged=bool(best.success),
    )
