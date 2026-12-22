"""Space resection: one image, no tie points."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pycolmap
import pytest
from synthetic import synthesize

from pycolmap_ba import (
    CameraPoseConstraints,
    MarkerConstraints,
    run_bundle_adjustment,
    space_resection,
)

TRUTH = synthesize()
IMAGE = TRUTH.images[1]
CAMERA = TRUTH.cameras[IMAGE.camera_id]
POINTS = np.array([p.xyz for p in TRUTH.points3D.values()])


def _markers(n: int, seed: int = 0, **kwargs) -> MarkerConstraints:
    """`n` random control points with their exact marks in the image "a"."""
    chosen = np.random.default_rng(seed).choice(len(POINTS), n, replace=False)
    xyz = {f"G{i}": POINTS[k] for i, k in enumerate(chosen)}
    marks = [("a", name, *IMAGE.project_point(x)) for name, x in xyz.items()]
    table = pd.DataFrame(marks, columns=["image_name", "marker_name", "u", "v"])
    options = {"sigma_px": 0.5, "sigma_m": 1e-3} | kwargs
    return MarkerConstraints(observations=table, xyz=xyz, **options)


def _errors(pose: pycolmap.Rigid3d) -> tuple[float, float]:
    """Centre error and rotation error, degrees."""
    true = IMAGE.cam_from_world()
    turn = pose.rotation * true.rotation.inverse()
    centre = np.linalg.norm(pose.inverse().translation - IMAGE.projection_center())
    return centre, np.degrees(turn.angle())


@pytest.mark.parametrize(("n", "position"), [(6, False), (4, False), (2, True)])
def test_recovers_the_pose(n: int, position: bool) -> None:
    """Exact data gives the exact pose, with no starting pose."""
    prior = CameraPoseConstraints({"a": IMAGE.projection_center()}, sigma_m=1e-3)
    result = space_resection("a", CAMERA, _markers(n), prior if position else None)
    assert max(_errors(result.cam_from_world)) < 1e-6
    assert result.converged and result.redundancy == 2 * n - 6 + 3 * position
    assert result.residuals.px.max() < 1e-6


def test_large_world_coordinates() -> None:
    """A frame far from its origin costs no accuracy."""
    offset = np.array([4e5, 5e6, 2e3])
    markers = _markers(6)
    markers.xyz = {name: xyz + offset for name, xyz in markers.xyz.items()}
    result = space_resection("a", CAMERA, markers)
    assert np.allclose(result.center - offset, IMAGE.projection_center(), atol=1e-6)


def test_covariance_matches_the_scatter() -> None:
    """The predicted sigmas are the spread of the centre over noisy repeats."""
    exact = _markers(8, sigma_m=1e-6, robust_loss_scale=None)
    rng = np.random.default_rng(1)
    centres = []
    for _ in range(150):
        table = exact.observations.copy()
        table[["u", "v"]] += rng.normal(0, 0.5, (8, 2))
        noisy = _markers(8, sigma_m=1e-6, robust_loss_scale=None)
        noisy.observations = table
        result = space_resection("a", CAMERA, noisy, start=IMAGE.cam_from_world())
        centres.append(result.center)
    ratio = np.std(centres, axis=0) / result.sigma_center_m
    assert np.all((ratio > 0.8) & (ratio < 1.25))


def test_survey_errors_are_in_the_covariance() -> None:
    """Coordinates wrong by their sigma scatter the pose as predicted."""
    exact = _markers(8, sigma_px=1e-2, sigma_m=5e-3, robust_loss_scale=None)
    rng = np.random.default_rng(2)
    centres = []
    for _ in range(150):
        noisy = _markers(8, sigma_px=1e-2, sigma_m=5e-3, robust_loss_scale=None)
        noisy.xyz = {k: x + rng.normal(0, 5e-3, 3) for k, x in exact.xyz.items()}
        result = space_resection("a", CAMERA, noisy, start=IMAGE.cam_from_world())
        centres.append(result.center)
    ratio = np.std(centres, axis=0) / result.sigma_center_m
    assert np.all((ratio > 0.8) & (ratio < 1.25))


def test_blunder_and_check_point() -> None:
    """A wrong mark is outvoted; a check point is reported but not used."""
    markers = _markers(8, control_names=[f"G{i}" for i in range(7)])
    markers.observations.loc[[0, 7], "u"] += 200.0
    result = space_resection("a", CAMERA, markers)
    assert _errors(result.cam_from_world)[0] < 1e-2
    assert result.residuals.px["G0"] > 150
    assert result.residuals.kind["G7"] == "check"
    assert result.residuals.du["G7"] == pytest.approx(200, abs=2)


@pytest.mark.filterwarnings("ignore:Optimal rotation")
def test_undetermined_pose_raises() -> None:
    """Too few points, no start, or points in line with the camera."""
    prior = CameraPoseConstraints({"a": IMAGE.projection_center()}, sigma_m=1e-3)
    with pytest.raises(ValueError, match="do not determine"):
        space_resection("a", CAMERA, _markers(1), prior)
    with pytest.raises(ValueError, match="give `start`"):
        space_resection("a", CAMERA, _markers(3))
    markers = _markers(2)
    markers.xyz["G1"] = (markers.xyz["G0"] + IMAGE.projection_center()) / 2
    u, v = markers.observations.loc[0, ["u", "v"]]
    markers.observations.loc[1, ["u", "v"]] = [u, v]
    with pytest.raises(ValueError, match="do not determine"):
        space_resection("a", CAMERA, markers, prior)


def test_bundle_refuses_an_image_without_tie_points() -> None:
    """COLMAP would leave its rotation and intrinsics without constraints."""
    block = pycolmap.Reconstruction()
    block.add_camera_with_trivial_rig(CAMERA)
    alone = pycolmap.Image(name="a", camera_id=CAMERA.camera_id, image_id=1)
    block.add_image_with_trivial_frame(alone, IMAGE.cam_from_world())
    with pytest.raises(ValueError, match="space_resection"):
        run_bundle_adjustment(block, markers=_markers(6), verbose=False)
