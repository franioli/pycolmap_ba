"""Geometry primitives: triangulation, similarity estimation, pose error metrics.

Pure functions on points and reconstructions, with no dependency on the rest of
the package. The georeferencing workflow built on them is in `pycolmap_ba.georef`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pycolmap

__all__ = [
    "camera_center_rmse",
    "estimate_similarity",
    "rotation_error_deg",
    "transform_points",
    "triangulate_points",
    "umeyama",
]

# Cauchy tuning constant for 95% efficiency under Gaussian noise
# (Holland & Welsch, 1977).
_CAUCHY_C = 2.3849
# Second singular value of the cross-covariance, relative to the first, below
# which the points are treated as collinear.
_COLLINEAR_TOL = 1e-9


def transform_points(sim3d: pycolmap.Sim3d, points: np.ndarray) -> np.ndarray:
    """Apply a `pycolmap.Sim3d` to `(N, 3)` points (it has no such method)."""
    matrix = sim3d.matrix()
    return points @ matrix[:, :3].T + matrix[:, 3]


def _check_pairs(
    source: np.ndarray, target: np.ndarray, weights: np.ndarray | None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Validate point pairs and weights; returns float arrays."""
    source, target = np.asarray(source, float), np.asarray(target, float)
    if source.shape != target.shape or source.ndim != 2 or source.shape[1] != 3:
        raise ValueError(
            f"source and target must both be (N, 3), got {source.shape} "
            f"and {target.shape}"
        )
    if len(source) < 3:
        raise ValueError(f"need at least 3 point pairs, got {len(source)}")
    if not (np.isfinite(source).all() and np.isfinite(target).all()):
        raise ValueError("source and target must be finite")
    w = np.ones(len(source)) if weights is None else np.asarray(weights, float)
    if w.shape != (len(source),) or (w < 0).any() or not w.sum() > 0:
        raise ValueError("weights must be N non-negative values, not all zero")
    return source, target, w


def umeyama(
    source: np.ndarray, target: np.ndarray, weights: np.ndarray | None = None
) -> pycolmap.Sim3d:
    """Fit a (weighted) least-squares similarity mapping `source` -> `target`.

    Umeyama (1991, IEEE TPAMI 13(4), eqs. 40-42) with weighted means and
    covariance; without weights it is the plain fit. Prefer this over
    `pycolmap.align_reconstruction_to_locations` on near-coplanar camera
    centres: that one RANSACs over 3-point samples, which is badly conditioned
    there. A least-squares fit over every correspondence is deterministic.

    Args:
        source: (N, 3) points to transform.
        target: (N, 3) corresponding points.
        weights: (N,) non-negative weights, e.g. 1 / sigma^2. None = equal.

    Returns:
        The fitted `pycolmap.Sim3d`.

    Raises:
        ValueError: Fewer than 3 pairs, non-finite input, or collinear points
            (the rotation about the line is then undetermined).
    """
    source, target, w = _check_pairs(source, target, weights)
    w = w / w.sum()
    mean_s, mean_t = w @ source, w @ target
    xs, xt = source - mean_s, target - mean_t
    u, s, vt = np.linalg.svd((xt * w[:, None]).T @ xs)
    if s[0] <= 0 or s[1] <= _COLLINEAR_TOL * s[0]:
        raise ValueError(
            "points are collinear (or too few have weight): the transformation "
            "is not determined, add a point off the line"
        )
    d = np.ones(3)
    d[2] = np.sign(np.linalg.det(u) * np.linalg.det(vt))  # no reflection
    rotation = u @ np.diag(d) @ vt
    scale = (s * d).sum() / (w @ (xs**2).sum(axis=1))
    translation = mean_t - scale * rotation @ mean_s
    return pycolmap.Sim3d(scale, pycolmap.Rotation3d(rotation), translation)


def estimate_similarity(
    source: np.ndarray,
    target: np.ndarray,
    weights: np.ndarray | None = None,
    loss_scale: float | None = None,
    max_iterations: int = 50,
    tol: float = 1e-10,
) -> pycolmap.Sim3d:
    """Robustly estimate a similarity `target ~ s R source + t` from point pairs.

    Only estimates: apply it with `reconstruction.transform(sim3d)`.

    Iteratively reweighted least squares with a Cauchy loss: each step is a
    weighted `umeyama` with weights `prior_i / (1 + (r_i / c)^2)`, `r_i` being
    the 3D residual of pair i. Unlike RANSAC it works for any N >= 3 - with
    only 3 pairs (2 camera centres + 1 marker: 9 equations, 7 unknowns) there is
    little redundancy, so outliers are damped, not detected.

    Args:
        source: (N, 3) points to transform.
        target: (N, 3) corresponding points.
        weights: (N,) prior weights, e.g. 1 / sigma^2. None = equal.
        loss_scale: Cauchy scale `c` in the units of `target`. None takes
            2.3849 * 1.4826 * median(r) of the current residuals.
        max_iterations: IRLS iteration cap.
        tol: Stop when the transformation matrix changes less than this.

    Returns:
        The `pycolmap.Sim3d`. Check the residuals of the pairs afterwards (see
        `georef.assess_alignment`): a pair treated as an outlier shows up there.

    Raises:
        ValueError: As `umeyama`, for the initial fit.
    """
    source, target, prior = _check_pairs(source, target, weights)
    sim = umeyama(source, target, prior)
    for _ in range(max_iterations):
        residuals = np.linalg.norm(transform_points(sim, source) - target, axis=1)
        c = (
            loss_scale
            if loss_scale is not None
            else (_CAUCHY_C * 1.4826 * np.median(residuals))
        )
        if c <= 0:
            break  # exact fit
        robust = 1.0 / (1.0 + (residuals / c) ** 2)
        try:
            new = umeyama(source, target, prior * robust)
        except ValueError:
            break  # the down-weighting left too little: keep the last fit
        change = np.abs(new.matrix() - sim.matrix()).max()
        sim = new
        if change < tol:
            break
    return sim


def triangulate_points(
    reconstruction: pycolmap.Reconstruction,
    observations: pd.DataFrame,
    min_views: int = 2,
) -> pd.DataFrame:
    """Triangulate labelled image points with the estimated poses.

    Any manually or automatically measured points will do - markers, GCPs,
    check points, tie-point candidates - as long as they carry a name.

    Linear multi-view triangulation from bearing vectors (Hartley & Zisserman,
    *Multiple View Geometry*, 2nd ed., §12.2), so lens distortion is removed
    through each camera model before the rays are intersected.

    Args:
        reconstruction: Provides cameras and `cam_from_world` poses.
        observations: Columns `image_name`, `marker_name`, `u`, `v` (pixels,
            COLMAP convention), as in `MarkerConstraints.observations`;
            `marker_name` is the name of the point, whatever it represents.
        min_views: Points seen in fewer registered images are skipped, and so are
            points that end up behind a camera (a blunder in a mark).

    Returns:
        DataFrame indexed by point name with columns `X`, `Y`, `Z` (in the
        reconstruction's frame), `n_views`, `reproj_rms_px` and
        `max_angle_deg` (largest angle between two rays, a proxy for depth
        precision).
    """
    by_name = {im.name: im for im in reconstruction.images.values() if im.has_pose}
    rows = {}
    for name, group in observations.groupby("marker_name", sort=False):
        group = group[group.image_name.isin(by_name)]
        if len(group) < min_views:
            continue
        images = [by_name[n] for n in group.image_name]
        cameras = [reconstruction.cameras[im.camera_id] for im in images]
        uv = group[["u", "v"]].to_numpy(float)
        rays = np.array(
            [cam.cam_ray_from_img(p) for cam, p in zip(cameras, uv, strict=True)]
        )
        xyz = pycolmap.triangulate_multi_view_point(
            [im.cam_from_world().matrix() for im in images], rays
        )
        if xyz is None:
            continue
        xyz = np.asarray(xyz).ravel()
        projected = [
            cam.img_from_cam(im.cam_from_world() * xyz)
            for im, cam in zip(images, cameras, strict=True)
        ]
        if any(p is None for p in projected):
            continue  # behind a camera: the marks contradict each other
        errors = np.linalg.norm(np.array(projected) - uv, axis=1)
        directions = np.array([xyz - im.projection_center() for im in images])
        directions /= np.linalg.norm(directions, axis=1, keepdims=True)
        cos = np.clip(directions @ directions.T, -1.0, 1.0)
        rows[name] = {
            "X": xyz[0],
            "Y": xyz[1],
            "Z": xyz[2],
            "n_views": len(images),
            "reproj_rms_px": float(np.sqrt(np.mean(np.square(errors)))),
            "max_angle_deg": float(np.degrees(np.arccos(cos.min()))),
        }
    return pd.DataFrame.from_dict(
        rows,
        orient="index",
        columns=["X", "Y", "Z", "n_views", "reproj_rms_px", "max_angle_deg"],
    )


def camera_center_rmse(
    reconstruction: pycolmap.Reconstruction, xyz: dict[str, np.ndarray]
) -> float:
    """Compute the 3D RMSE of the camera centres against `xyz`, in metres.

    Args:
        reconstruction: Source of the estimated centres.
        xyz: Reference centres per image name.

    Returns:
        The RMSE over the images present in both.
    """
    errors = [
        np.linalg.norm(im.projection_center() - xyz[im.name])
        for im in reconstruction.images.values()
        if im.name in xyz
    ]
    return float(np.sqrt(np.mean(np.square(errors))))


def rotation_error_deg(estimated: np.ndarray, reference: np.ndarray) -> float:
    """Compute the angle of the rotation taking `reference` onto `estimated`.

    The single number that summarises an attitude difference: a residual tilt of
    the whole block is invisible in the camera-centre residuals alone.

    Args:
        estimated: (3, 3) estimated rotation matrix.
        reference: (3, 3) reference rotation matrix, same convention.

    Returns:
        The angle in degrees, in [0, 180].
    """
    delta = np.asarray(estimated, float) @ np.asarray(reference, float).T
    # atan2(sin, cos) and not arccos of the trace: that one is flat at zero, so a
    # matrix rounded to 1e-6 already hides angles of a tenth of a degree.
    skew = delta - delta.T
    sine = np.linalg.norm([skew[2, 1], skew[0, 2], skew[1, 0]]) / 2
    return float(np.degrees(np.arctan2(sine, (np.trace(delta) - 1) / 2)))
