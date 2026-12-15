"""Marker (GCP) constraints: control fixes the datum, check points stay free."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pycolmap
import pytest
from synthetic import (
    TOLERANCE,
    camera_centres,
    marker_positions,
    point_errors,
    project_markers,
    rmse,
    synthesize,
)

from pycolmap_ba import MarkerConstraints, SolverOptions, run_bundle_adjustment
from pycolmap_ba.utils import camera_center_rmse


def test_control_markers_recover_datum(
    block: pycolmap.Reconstruction,
    truth: pycolmap.Reconstruction,
    solver: SolverOptions,
) -> None:
    """Six control markers pull a moved, rotated, scaled block back onto truth."""
    xyz = marker_positions()
    markers = MarkerConstraints(
        observations=project_markers(truth, xyz), xyz=xyz, sigma_m=0.001
    )
    assert camera_center_rmse(block, camera_centres(truth)) > 0.1

    result = run_bundle_adjustment(block, solver=solver, markers=markers, verbose=False)

    assert result.converged
    assert result.n_blocks["marker_world"] == len(xyz)
    assert result.n_blocks["marker_image"] == len(markers.observations)
    assert camera_center_rmse(block, camera_centres(truth)) < TOLERANCE
    assert rmse(point_errors(block, truth)) < TOLERANCE


def test_check_points_ignore_their_survey(
    block: pycolmap.Reconstruction,
    truth: pycolmap.Reconstruction,
    solver: SolverOptions,
) -> None:
    """A check point is triangulated, never pulled to its (here wrong) survey."""
    true_xyz = marker_positions()
    control = ["M0", "M1", "M2", "M3"]
    check = ["M4", "M5"]
    # The surveyed value only initialises a check point; 0.3 m off must not matter.
    surveyed = {
        name: xyz + (0.3 if name in check else 0.0) for name, xyz in true_xyz.items()
    }
    markers = MarkerConstraints(
        observations=project_markers(truth, true_xyz),
        xyz=surveyed,
        control_names=control,
        sigma_m=0.001,
    )

    result = run_bundle_adjustment(block, solver=solver, markers=markers, verbose=False)

    assert result.n_blocks["marker_world"] == len(control)
    for name in check:
        assert np.linalg.norm(result.marker_xyz[name] - true_xyz[name]) < TOLERANCE


def test_marker_world_residuals_are_whitened_in_tie_units(
    block: pycolmap.Reconstruction,
    truth: pycolmap.Reconstruction,
    solver: SolverOptions,
) -> None:
    """World residual = tie_sigma * (adjusted - surveyed) / sigma, per axis."""
    true_xyz = marker_positions()
    sigma = np.array([0.01, 0.02, 0.04])
    rng = np.random.default_rng(0)
    surveyed = {name: xyz + rng.normal(0.0, sigma) for name, xyz in true_xyz.items()}
    markers = MarkerConstraints(
        observations=project_markers(truth, true_xyz), xyz=surveyed, sigma_m=sigma
    )
    tie_sigma = 0.5

    result = run_bundle_adjustment(
        block,
        solver=solver,
        markers=markers,
        tie_points_sigma_px=tie_sigma,
        verbose=False,
    )

    # World blocks are added in marker order, so rows line up with `surveyed`.
    expected = np.array(
        [
            tie_sigma * (result.marker_xyz[name] - surveyed[name]) / sigma
            for name in surveyed
        ]
    )
    residuals = result.residuals("marker_world")
    assert np.abs(residuals).max() > 0.01  # the noisy survey left a real misfit
    np.testing.assert_allclose(residuals, expected, rtol=1e-6, atol=1e-9)


def test_markers_reject_non_reference_rig_cameras(solver: SolverOptions) -> None:
    """Marker residuals assume one camera per frame and must say so on a rig."""
    pycolmap.set_random_seed(0)
    rig = pycolmap.synthesize_dataset(
        pycolmap.SyntheticDatasetOptions(
            num_rigs=1, num_cameras_per_rig=2, num_frames_per_rig=4, num_points3D=50
        )
    )
    xyz = marker_positions()
    markers = MarkerConstraints(observations=project_markers(rig, xyz), xyz=xyz)

    with pytest.raises(NotImplementedError, match="one camera per frame"):
        run_bundle_adjustment(rig, solver=solver, markers=markers, verbose=False)


def test_per_marker_sigma_lets_a_bad_survey_go(
    block: pycolmap.Reconstruction,
    truth: pycolmap.Reconstruction,
    solver: SolverOptions,
) -> None:
    """A marker surveyed 0.3 m off pulls the block unless its own sigma is loose."""
    true_xyz = marker_positions()
    surveyed = {**true_xyz, "M0": true_xyz["M0"] + 0.3}
    observations = project_markers(truth, true_xyz)

    def centre_rmse(marker_sigma_m: dict | None) -> float:
        rec = pycolmap.Reconstruction(block)
        markers = MarkerConstraints(
            observations=observations,
            xyz=surveyed,
            sigma_m=0.001,
            marker_sigma_m=marker_sigma_m,
        )
        run_bundle_adjustment(rec, solver=solver, markers=markers, verbose=False)
        return camera_center_rmse(rec, camera_centres(truth))

    assert centre_rmse(None) > 0.01  # the bad survey drags the block
    assert centre_rmse({"M0": 10.0}) < 1e-3  # loose: the good markers decide


def test_per_marker_sigma_is_per_axis(
    block: pycolmap.Reconstruction,
    truth: pycolmap.Reconstruction,
    solver: SolverOptions,
) -> None:
    """Each world residual is whitened with its own marker's (x, y, z) sigma."""
    true_xyz = marker_positions()
    rng = np.random.default_rng(1)
    surveyed = {name: xyz + rng.normal(0.0, 0.01, 3) for name, xyz in true_xyz.items()}
    special = np.array([0.05, 0.1, 0.5])
    markers = MarkerConstraints(
        observations=project_markers(truth, true_xyz),
        xyz=surveyed,
        sigma_m=0.01,
        marker_sigma_m={"M2": special},
    )

    result = run_bundle_adjustment(
        block, solver=solver, markers=markers, tie_points_sigma_px=1.0, verbose=False
    )

    sigmas = {name: markers.world_sigma(name) for name in surveyed}
    np.testing.assert_allclose(sigmas["M2"], special)
    np.testing.assert_allclose(sigmas["M0"], [0.01, 0.01, 0.01])
    expected = np.array(
        [(result.marker_xyz[name] - surveyed[name]) / sigmas[name] for name in surveyed]
    )
    np.testing.assert_allclose(
        result.residuals("marker_world"), expected, rtol=1e-6, atol=1e-9
    )


@pytest.mark.parametrize(
    ("marker_sigma_m", "match"),
    [
        ({"typo": 0.5}, "not in xyz"),
        ({"M0": 0.0}, "positive"),
        ({"M0": (0.1, 0.2)}, "scalar or"),
    ],
)
def test_per_marker_sigma_rejects_nonsense(marker_sigma_m: dict, match: str) -> None:
    """Unknown names and non-positive or malformed sigmas raise at construction."""
    xyz = marker_positions()
    with pytest.raises(ValueError, match=match):
        MarkerConstraints(
            observations=project_markers(synthesize(), xyz),
            xyz=xyz,
            marker_sigma_m=marker_sigma_m,
        )


def test_per_marker_image_sigma_overrides_the_default() -> None:
    """The image sigma can be given per marker; nonsense raises."""
    kwargs = {
        "observations": pd.DataFrame(columns=["image_name", "marker_name", "u", "v"]),
        "xyz": {"a": np.zeros(3), "b": np.ones(3)},
        "sigma_px": 1.0,
    }
    markers = MarkerConstraints(**kwargs, marker_sigma_px={"a": 0.25})
    assert markers.image_sigma("a") == 0.25 and markers.image_sigma("b") == 1.0
    with pytest.raises(ValueError, match="not in xyz"):
        MarkerConstraints(**kwargs, marker_sigma_px={"zz": 1.0})
    with pytest.raises(ValueError, match="positive"):
        MarkerConstraints(**kwargs, marker_sigma_px={"a": 0.0})
