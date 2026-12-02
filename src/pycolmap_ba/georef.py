"""Helpers: bring a free reconstruction into the world frame.

A bundle adjustment is a local optimiser, so a free network must be close to
the world frame before any world constraint can act on it - that is what the
alignment here is for. It needs only **pairs of 3D points**, the same points in
the reconstruction's frame and in the world frame: camera centres with their
GNSS positions, markers triangulated from their image observations with their
surveyed coordinates, or any mix. Building the two arrays is the caller's job;
`geometry.triangulate_points` provides the local coordinates of markers.

    local = triangulate_points(rec, observations)         # markers, local frame
    source = np.vstack([centres_local, local.loc[names, ["X", "Y", "Z"]]])
    target = np.vstack([centres_world, [marker_xyz[n] for n in names]])
    align_to_points(rec, source, target)                   # raises if impossible
    # or in two steps: sim3d = estimate_similarity(source, target)
    #                  rec.transform(sim3d)
    assess_alignment(rec, camera_xyz, observations, marker_xyz, control=names)

Two camera centres fix translation, scale and two rotations; the rotation about
the line through them needs at least one more point off that line. In general
the points must not be collinear, otherwise the transformation is not
determined and a `ValueError` is raised.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd
import pycolmap

from .geometry import (
    estimate_similarity,
    transform_points,
    triangulate_points,
    umeyama,
)

__all__ = [
    "align_to_points",
    "align_to_positions",
    "assess_alignment",
]


def _print_fit(sim3d: pycolmap.Sim3d, source: np.ndarray, target: np.ndarray) -> None:
    """Print the scale and the residuals of a fitted similarity."""
    errors = np.linalg.norm(transform_points(sim3d, source) - target, axis=1)
    print(
        f"  Sim3 over {len(errors)} points, scale = {sim3d.scale:.6f}, "
        f"residual RMS = {np.sqrt(np.mean(errors**2)):.4f}, max = {errors.max():.4f}"
    )


def align_to_points(
    reconstruction: pycolmap.Reconstruction,
    source: np.ndarray,
    target: np.ndarray,
    weights: np.ndarray | None = None,
    loss_scale: float | None = None,
    verbose: bool = True,
) -> pycolmap.Sim3d:
    """Transform a reconstruction so that `source` points land on `target`.

    Thin wrapper: `geometry.estimate_similarity` (robust) followed by
    `reconstruction.transform`. Use those directly to keep the two steps apart.
    A similarity absorbs uniform scale but *not* anisotropic deformation, so a
    large residual afterwards means the free network is distorted (usually a
    runaway self-calibration) and no control will rescue it; check with
    `assess_alignment`.

    Args:
        reconstruction: Transformed in place.
        source: (N, 3) points in the reconstruction's current frame.
        target: (N, 3) the same points in the world frame.
        weights: (N,) prior weights. None = equal.
        loss_scale: Cauchy scale, see `estimate_similarity`.
        verbose: Print the scale and the residuals of the fit.

    Returns:
        The applied `pycolmap.Sim3d`.

    Raises:
        ValueError: The transformation cannot be estimated.
    """
    sim3d = estimate_similarity(source, target, weights, loss_scale)
    reconstruction.transform(sim3d)
    if verbose:
        _print_fit(sim3d, np.asarray(source, float), np.asarray(target, float))
    return sim3d


def align_to_positions(
    reconstruction: pycolmap.Reconstruction,
    xyz: dict[str, np.ndarray],
    verbose: bool = True,
) -> pycolmap.Sim3d:
    """Transform a reconstruction onto known camera centres.

    Thin wrapper: plain least-squares similarity (`geometry.umeyama`) from the
    camera centres to `xyz`, applied to the reconstruction. For markers, or a mix
    with camera centres, use `align_to_points`.

    Args:
        reconstruction: Transformed in place.
        xyz: Reference camera centres per image name, metres.
        verbose: Print the fit summary.

    Returns:
        The applied `pycolmap.Sim3d`.

    Raises:
        ValueError: Fewer than 3 centres, or collinear ones.
    """
    images = [im for im in reconstruction.images.values() if im.name in xyz]
    source = np.array([im.projection_center() for im in images]).reshape(-1, 3)
    target = np.array([xyz[im.name] for im in images]).reshape(-1, 3)
    sim3d = umeyama(source, target)
    reconstruction.transform(sim3d)
    if verbose:
        _print_fit(sim3d, source, target)
    return sim3d


def assess_alignment(
    reconstruction: pycolmap.Reconstruction,
    camera_xyz: Mapping[str, np.ndarray],
    observations: pd.DataFrame,
    marker_xyz: Mapping[str, np.ndarray],
    control: Sequence[str] = (),
) -> pd.DataFrame:
    """Compare an aligned reconstruction with the known world coordinates.

    The markers are triangulated again with the (transformed) poses, so the
    check does not depend on how the alignment was computed. Markers not in
    `control` are independent check points: their error is an honest accuracy
    estimate, while control errors always flatter.

    Args:
        reconstruction: Reconstruction already in the world frame.
        camera_xyz: World camera centre per image name.
        observations: See `triangulate_points`.
        marker_xyz: World coordinates per marker name.
        control: Marker names used to estimate the transformation.

    Returns:
        One row per camera centre and marker, indexed by name, with `kind`
        (centre / control / check), `dX`, `dY`, `dZ`, `d3D` (world - estimate,
        metres) and, for markers, `reproj_rms_px` and `max_angle_deg` of the
        triangulation (NaN for centres).
    """
    by_name = {im.name: im for im in reconstruction.images.values()}
    centres = pd.DataFrame(
        {
            n: np.asarray(xyz, float) - by_name[n].projection_center()
            for n, xyz in camera_xyz.items()
        },
        index=["dX", "dY", "dZ"],
    ).T
    centres.insert(0, "kind", "centre")

    local = triangulate_points(reconstruction, observations)
    local = local[local.index.isin(list(marker_xyz))]
    world = np.array([marker_xyz[n] for n in local.index], float).reshape(-1, 3)
    markers = pd.DataFrame(
        world - local[["X", "Y", "Z"]].to_numpy(),
        index=local.index,
        columns=["dX", "dY", "dZ"],
    )
    markers.insert(
        0, "kind", ["control" if n in control else "check" for n in markers.index]
    )
    markers[["reproj_rms_px", "max_angle_deg"]] = local[
        ["reproj_rms_px", "max_angle_deg"]
    ]

    report = pd.concat([centres, markers])
    report["d3D"] = np.linalg.norm(report[["dX", "dY", "dZ"]].to_numpy(float), axis=1)
    return report[["kind", "dX", "dY", "dZ", "d3D", "reproj_rms_px", "max_angle_deg"]]
