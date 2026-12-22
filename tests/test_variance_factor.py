"""Redundancy and sigma0: the count must match the problem Ceres solved."""

from __future__ import annotations

import numpy as np
import pycolmap
import pytest
from synthetic import (
    camera_centres,
    marker_positions,
    project_markers,
    reference_cloud,
)

from pycolmap_ba import (
    CameraPoseConstraints,
    FilterOptions,
    MarkerConstraints,
    SolverOptions,
    run_bundle_adjustment,
)
from pycolmap_ba.core import filter_points_by_covariance
from pycolmap_ba.core.bundle import BundleResult


def _noisy(truth: pycolmap.Reconstruction, sigma: float) -> pycolmap.Reconstruction:
    rec = pycolmap.Reconstruction(truth)
    rng = np.random.default_rng(0)
    for image in rec.images.values():
        for point in image.points2D:
            point.xy = point.xy + rng.normal(0.0, sigma, 2)
    return rec


def _assert_counts_match(result: BundleResult) -> None:
    """Equations and unknowns against what Ceres reports for the same solve."""
    factor = result.variance_factor()
    summary = result.summary.ceres_summary
    assert factor.n_observations == result.n_blocks["tie_points"]
    assert factor.n_equations == summary.num_residuals_reduced
    free = 7 if result.gauge is None and factor.n_datum == 7 else 0
    assert (
        factor.n_unknowns - factor.n_datum
        == summary.num_effective_parameters_reduced - free
    )


@pytest.mark.parametrize("subset", [False, True])
def test_free_network(truth: pycolmap.Reconstruction, subset: bool) -> None:
    """Also with `image_ids`, where points seen from outside are held constant."""
    ids = sorted(truth.reg_image_ids())[:4] if subset else None
    result = run_bundle_adjustment(_noisy(truth, 0.5), image_ids=ids, verbose=False)
    _assert_counts_match(result)
    assert result.variance_factor().n_datum == (0 if subset else 7)


def test_constrained_network(
    truth: pycolmap.Reconstruction, solver: SolverOptions
) -> None:
    """Markers and mixed position / 6-DoF priors, each with its own rows."""
    xyz = marker_positions()
    poses = {im.name: im.cam_from_world() for im in truth.images.values()}
    with_attitude = sorted(poses)[:3]
    result = run_bundle_adjustment(
        _noisy(truth, 0.5),
        solver=solver,
        markers=MarkerConstraints(
            project_markers(truth, xyz), xyz, control_names=["M0", "M1"]
        ),
        camera_poses=CameraPoseConstraints(
            camera_centres(truth),
            cam_from_world={n: poses[n] for n in with_attitude},
            image_sigma_rot_deg=dict.fromkeys(with_attitude, 0.1),
        ),
        verbose=False,
    )
    assert result.residuals("camera_pose").shape == (5, 3)
    assert result.residuals("camera_pose_6dof").shape == (3, 6)
    assert result.variance_factor().n_datum == 0
    _assert_counts_match(result)


def test_right_sigma_gives_ratio_one(
    truth: pycolmap.Reconstruction, solver: SolverOptions
) -> None:
    """The ratio refers to the sigma the bundle was given, without repeating it."""
    result = run_bundle_adjustment(
        _noisy(truth, 1.0), solver=solver, tie_points_sigma_px=1.0, verbose=False
    )
    # 1-sigma of the ratio is 1 / sqrt(2 r), about 0.011 here.
    assert result.variance_factor().ratio == pytest.approx(1.0, abs=0.05)


def test_deleted_cloud_points_stop_counting(
    truth: pycolmap.Reconstruction, solver: SolverOptions
) -> None:
    """Filtering twice keeps ids and blocks in step."""
    result = run_bundle_adjustment(
        _noisy(truth, 1.0),
        solver=solver,
        reference_cloud=reference_cloud(truth),
        filters=FilterOptions(max_reproj_error=2.0, min_track_length=7),
        max_passes=1,
        covariance=True,
        verbose=False,
    )
    left = len(result.residual_blocks["reference_cloud"])
    assert 0 < left < result.n_blocks["reference_cloud"]
    factor = result.variance_factor()
    assert factor.n_equations == 2 * factor.n_observations + 3 * left

    assert filter_points_by_covariance(result, max_std_norm=1e-9, verbose=False) > 0
    assert result.residual_blocks["reference_cloud"] == []


def test_point_errors_are_updated(
    truth: pycolmap.Reconstruction, solver: SolverOptions
) -> None:
    """`Point3D.error` describes the adjusted block, not the one before."""
    block = pycolmap.Reconstruction(truth)
    rng = np.random.default_rng(0)
    for point in block.points3D.values():
        point.xyz = point.xyz + rng.normal(0.0, 0.05, 3)
    block.update_point_3d_errors()
    assert np.mean([p.error for p in block.points3D.values()]) > 1.0
    run_bundle_adjustment(block, solver=solver, verbose=False)
    assert np.mean([p.error for p in block.points3D.values()]) < 1e-2
