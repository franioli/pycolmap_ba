"""Georeferencing: similarity from point pairs, marker triangulation, assessment."""

from __future__ import annotations

import numpy as np
import pycolmap
import pytest
from synthetic import TOLERANCE, camera_centres, marker_positions, project_markers

from pycolmap_ba.geometry import (
    camera_center_rmse,
    estimate_similarity,
    rotation_error_deg,
    transform_points,
    triangulate_points,
    umeyama,
)
from pycolmap_ba.georef import align_to_points, align_to_positions, assess_alignment


def _random_sim3d(seed: int = 0) -> pycolmap.Sim3d:
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    q *= np.sign(np.linalg.det(q))
    return pycolmap.Sim3d(2.5, pycolmap.Rotation3d(q), rng.normal(size=3) * 100)


def test_umeyama_recovers_similarity_and_weights_are_neutral() -> None:
    """Exact recovery; equal weights of any magnitude change nothing."""
    sim = _random_sim3d()
    source = np.random.default_rng(1).normal(size=(8, 3)) * 10
    target = transform_points(sim, source)
    np.testing.assert_allclose(
        umeyama(source, target).matrix(), sim.matrix(), atol=1e-8
    )
    weights = np.full(8, 3.0)  # equal weights, any magnitude
    np.testing.assert_allclose(
        umeyama(source, target, weights).matrix(), sim.matrix(), atol=1e-8
    )


def test_robust_fit_downweights_an_outlier() -> None:
    """A gross outlier is ignored and the true similarity is recovered."""
    sim = _random_sim3d()
    source = np.random.default_rng(1).normal(size=(10, 3)) * 10
    target = transform_points(sim, source)
    target[0] += 50.0
    estimate = estimate_similarity(source, target)
    np.testing.assert_allclose(estimate.matrix(), sim.matrix(), atol=1e-6)


def test_undetermined_transformations_raise() -> None:
    """Too few, collinear, mismatched or non-finite points fail loudly."""
    points = np.random.default_rng(0).normal(size=(5, 3))
    with pytest.raises(ValueError, match="at least 3"):
        umeyama(points[:2], points[:2])
    line = np.outer(np.arange(5.0), [1.0, 2.0, 3.0])  # collinear
    with pytest.raises(ValueError, match="collinear"):
        umeyama(line, line + 1.0)
    with pytest.raises(ValueError, match="collinear"):
        estimate_similarity(line, line + 1.0)
    with pytest.raises(ValueError, match="must both be"):
        umeyama(points, points[:4])
    with pytest.raises(ValueError, match="finite"):
        umeyama(points, points * np.nan)


def test_triangulate_points_matches_truth(truth: pycolmap.Reconstruction) -> None:
    """Exact observations triangulate onto the true marker positions."""
    xyz = marker_positions()
    found = triangulate_points(truth, project_markers(truth, xyz))
    assert set(found.index) == set(xyz)
    for name, point in xyz.items():
        np.testing.assert_allclose(found.loc[name, ["X", "Y", "Z"]], point, atol=1e-6)
    assert (found.reproj_rms_px < 1e-6).all()
    assert (found.n_views >= 2).all()


def test_two_centres_and_one_marker_recover_the_datum(
    block: pycolmap.Reconstruction, truth: pycolmap.Reconstruction
) -> None:
    """Minimal georeferencing: 2 camera centres + 1 marker, 3 non-collinear points."""
    xyz = marker_positions()
    observations = project_markers(truth, xyz)  # image marks are frame independent
    names = sorted(camera_centres(truth))[:2]
    true_centres, block_centres = camera_centres(truth), camera_centres(block)
    local = triangulate_points(block, observations)

    source = np.vstack(
        [[block_centres[n] for n in names], local.loc[["M0"], ["X", "Y", "Z"]]]
    )
    target = np.vstack([[true_centres[n] for n in names], xyz["M0"]])
    assert camera_center_rmse(block, true_centres) > 0.1

    align_to_points(block, source, target, verbose=False)

    assert camera_center_rmse(block, true_centres) < TOLERANCE
    report = assess_alignment(
        block,
        {n: true_centres[n] for n in names},
        observations,
        xyz,
        control=["M0"],
    )
    assert report.d3D.max() < TOLERANCE
    assert set(report.kind) == {"centre", "control", "check"}
    assert report.loc["M0", "kind"] == "control"

    with pytest.raises(ValueError, match="at least 3"):  # two centres alone
        align_to_points(block, source[:2], target[:2], verbose=False)
    # the two steps apart give the same transformation
    sim3d = estimate_similarity(source, target)
    assert np.allclose(transform_points(sim3d, source), target, atol=TOLERANCE)


def test_align_to_positions_uses_all_camera_centres(
    block: pycolmap.Reconstruction, truth: pycolmap.Reconstruction
) -> None:
    """The camera-centre shortcut recovers the datum of the perturbed block."""
    align_to_positions(block, camera_centres(truth), verbose=False)
    assert camera_center_rmse(block, camera_centres(truth)) < TOLERANCE


def test_assess_alignment_flags_a_wrong_coordinate(
    truth: pycolmap.Reconstruction,
) -> None:
    """A mistyped world coordinate shows up in exactly that marker's error."""
    xyz = marker_positions()
    wrong = {**xyz, "M1": xyz["M1"] + [0.0, 0.0, 0.25]}
    report = assess_alignment(
        truth, camera_centres(truth), project_markers(truth, xyz), wrong
    )
    assert abs(report.loc["M1", "dZ"] - 0.25) < 1e-6  # world - estimate
    assert report.drop(index="M1").d3D.max() < TOLERANCE


@pytest.mark.parametrize("angle", [1e-4, 0.01, 90.0, 179.9])
def test_rotation_error_of_rounded_matrices(angle: float) -> None:
    """Rounding the matrices must not hide a small rotation."""
    axis = np.array([1.0, 2.0, -1.0]) / np.sqrt(6)
    turn = pycolmap.Rotation3d(axis * np.deg2rad(angle)).matrix()
    reference = pycolmap.Rotation3d(np.array([0.3, -0.5, 0.2])).matrix()
    # Slightly larger than a rotation, as from a quaternion rounded to 1e-7.
    estimated = turn @ reference * (1 + 2e-7)
    assert rotation_error_deg(estimated, reference) == pytest.approx(angle, rel=1e-5)
