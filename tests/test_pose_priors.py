"""Camera pose priors: positions fix the datum, rotations add what they cannot."""

from __future__ import annotations

import numpy as np
import pycolmap
import pytest
from synthetic import TOLERANCE, camera_centres, point_errors, rmse

from pycolmap_ba import CameraPoseConstraints, SolverOptions, run_bundle_adjustment
from pycolmap_ba.utils import camera_center_rmse, rotation_error_deg


def test_position_priors_recover_datum(
    block: pycolmap.Reconstruction,
    truth: pycolmap.Reconstruction,
    solver: SolverOptions,
) -> None:
    """Camera-centre priors alone pull a moved, rotated, scaled block back."""
    priors = CameraPoseConstraints(positions=camera_centres(truth), sigma_m=0.001)
    assert camera_center_rmse(block, camera_centres(truth)) > 0.1

    result = run_bundle_adjustment(
        block, solver=solver, camera_poses=priors, verbose=False
    )

    assert result.converged
    assert result.n_blocks["camera_pose"] == truth.num_images()
    assert camera_center_rmse(block, camera_centres(truth)) < TOLERANCE
    assert rmse(point_errors(block, truth)) < TOLERANCE


def test_position_priors_constrain_the_camera_centre(
    block: pycolmap.Reconstruction,
    truth: pycolmap.Reconstruction,
    solver: SolverOptions,
) -> None:
    """Priors shifted by d move the whole block by d, in world axes.

    The prior is on the centre C = -R^T t, not on the translation t. A prior on t
    would turn the same world offset into a different, rotation-dependent
    displacement per camera, which no rigid block motion can satisfy.
    """
    offset = np.array([0.3, -0.2, 0.1])
    priors = CameraPoseConstraints(
        positions={name: c + offset for name, c in camera_centres(truth).items()},
        sigma_m=0.001,
    )

    run_bundle_adjustment(block, solver=solver, camera_poses=priors, verbose=False)

    centres, true_centres = camera_centres(block), camera_centres(truth)
    for name, centre in centres.items():
        np.testing.assert_allclose(centre - true_centres[name], offset, atol=TOLERANCE)
    np.testing.assert_allclose(
        point_errors(block, truth).mean(axis=0), offset, atol=TOLERANCE
    )


def test_rotation_priors_fix_a_two_camera_datum(
    block: pycolmap.Reconstruction,
    truth: pycolmap.Reconstruction,
    solver: SolverOptions,
) -> None:
    """Two positions leave a roll about their baseline free; rotations fix it."""
    names = sorted(camera_centres(truth))[:2]
    images = {image.name: image for image in truth.images.values()}
    priors = CameraPoseConstraints(
        positions={name: images[name].projection_center() for name in names},
        cam_from_world={name: images[name].cam_from_world() for name in names},
        sigma_m=0.001,
        sigma_rot_deg=0.001,
    )

    result = run_bundle_adjustment(
        block, solver=solver, camera_poses=priors, verbose=False
    )

    # One 6-vector per prior: rotation (3) and position (3).
    assert result.residuals("camera_pose_6dof").shape == (2, 6)
    assert camera_center_rmse(block, camera_centres(truth)) < TOLERANCE
    for image in block.images.values():
        reference = images[image.name].cam_from_world().rotation.matrix()
        estimated = image.cam_from_world().rotation.matrix()
        assert rotation_error_deg(estimated, reference) < 1e-3


def test_rotation_sigma_requires_prior_poses() -> None:
    """A rotation sigma without prior rotations is a configuration error."""
    with pytest.raises(ValueError, match="cam_from_world"):
        CameraPoseConstraints(positions={}, sigma_rot_deg=1.0)


def test_per_image_sigmas_override_the_defaults() -> None:
    """Position and attitude sigmas can be given per image."""
    priors = CameraPoseConstraints(
        positions={"a": np.zeros(3), "b": np.ones(3)},
        sigma_m=0.1,
        image_sigma_m={"a": (0.01, 0.01, 0.02)},
        cam_from_world={"a": pycolmap.Rigid3d()},
        image_sigma_rot_deg={"a": 0.5},
    )
    np.testing.assert_allclose(priors.position_sigma("a"), [0.01, 0.01, 0.02])
    np.testing.assert_allclose(priors.position_sigma("b"), [0.1, 0.1, 0.1])
    assert priors.rotation_sigma_deg("a") == 0.5
    assert priors.rotation_sigma_deg("b") is None  # no global sigma_rot_deg


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"image_sigma_m": {"zz": 0.1}}, "not in positions"),
        ({"image_sigma_m": {"a": -1.0}}, "positive"),
        ({"image_sigma_rot_deg": {"a": 1.0}}, "without a cam_from_world"),
    ],
)
def test_per_image_sigmas_reject_nonsense(kwargs: dict, match: str) -> None:
    """A typo or a non-positive sigma raises instead of keeping the default."""
    with pytest.raises(ValueError, match=match):
        CameraPoseConstraints(positions={"a": np.zeros(3)}, **kwargs)


def test_mixed_position_and_rotation_priors(
    block: pycolmap.Reconstruction,
    truth: pycolmap.Reconstruction,
    solver: SolverOptions,
) -> None:
    """Every image has a position prior; only two also constrain the rotation."""
    images = {image.name: image for image in truth.images.values()}
    rotated = sorted(images)[:2]
    priors = CameraPoseConstraints(
        positions=camera_centres(truth),
        sigma_m=0.001,
        cam_from_world={n: images[n].cam_from_world() for n in rotated},
        image_sigma_rot_deg={n: 0.001 for n in rotated},
    )

    result = run_bundle_adjustment(
        block, solver=solver, camera_poses=priors, verbose=False
    )

    assert result.converged
    assert result.n_blocks["camera_pose"] == truth.num_images() - 2
    assert result.n_blocks["camera_pose_6dof"] == 2
    assert camera_center_rmse(block, camera_centres(truth)) < TOLERANCE
