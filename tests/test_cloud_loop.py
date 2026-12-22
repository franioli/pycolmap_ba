"""The cloud bundle iterates, and pre-alignment does not lose a good start."""

from __future__ import annotations

import warnings

import numpy as np
import pycolmap
import pytest
from synthetic import point_errors, rmse

from pycolmap_ba import (
    ReferenceCloud,
    ReferenceCloudConstraints,
    SolverOptions,
    run_bundle_adjustment,
)
from pycolmap_ba.utils import prealign_to_reference
from pycolmap_ba.utils.perturb import Perturbation, perturb_reconstruction


def _surface(xy: np.ndarray) -> np.ndarray:
    x, y = xy.T
    return 0.25 * np.sin(3 * x) + 0.2 * np.cos(4 * y) + 0.15 * x * y


def test_iterating_beats_the_starting_correspondences(
    truth: pycolmap.Reconstruction, solver: SolverOptions
) -> None:
    """On a curved surface one pass uses the wrong patches; the loop corrects them."""
    truth = pycolmap.Reconstruction(truth)
    for point in truth.points3D.values():
        x, y, _ = point.xyz
        point.xyz = np.array([x, y, _surface(np.array([[x, y]]))[0]])
    for image in truth.images.values():
        for point in image.points2D:
            if point.has_point3D():
                point.xy = image.project_point(truth.points3D[point.point3D_id].xyz)
    xy = np.random.default_rng(0).uniform(-1.3, 1.3, (60_000, 2))
    cloud = ReferenceCloud.from_points(
        np.column_stack([xy, _surface(xy)]), sigma_ref=0.002
    )

    def error(max_passes: int | None) -> tuple[float, int]:
        block = pycolmap.Reconstruction(truth)
        perturb_reconstruction(block, Perturbation(shift_m=0.1, rot_deg=2.0, seed=1))
        result = run_bundle_adjustment(
            block,
            solver=solver,
            reference_cloud=cloud,
            reference_options=ReferenceCloudConstraints(max_dist=(0.5, 0.2)),
            max_passes=max_passes,
            verbose=False,
        )
        return rmse(point_errors(block, truth)), len(result.passes)

    single, _ = error(1)
    settled, passes = error(None)
    assert passes > 1
    assert settled < 5e-4 < single / 10


def test_unmatched_cloud_warns(
    truth: pycolmap.Reconstruction, solver: SolverOptions
) -> None:
    """A cloud out of reach leaves the datum free, which must not pass unnoticed."""
    points = np.random.default_rng(0).uniform(-1, 1, (1000, 3)) + 100.0
    with pytest.warns(UserWarning, match="datum free"):
        result = run_bundle_adjustment(
            pycolmap.Reconstruction(truth),
            solver=solver,
            reference_cloud=ReferenceCloud.from_points(points),
            max_passes=1,
            verbose=False,
        )
    assert result.n_datum == 7


@pytest.mark.parametrize("offset", [0.0, 60.0])
def test_prealign_with_a_cloud_larger_than_the_block(
    truth: pycolmap.Reconstruction, offset: float
) -> None:
    """The cloud centroid is not the block's; both starts are tried."""

    def height(xy: np.ndarray) -> np.ndarray:
        x, y = xy.T
        return 8 * np.sin(x / 23) + 6 * np.cos(y / 17) + 4 * np.sin((x + y) / 9)

    rng = np.random.default_rng(0)
    # Half-covered cloud for the near start; the block's own extent for the far one.
    extent = [400.0, 200.0] if offset == 0 else [200.0, 200.0]
    xy = rng.uniform([0, 0], extent, (60_000, 2))
    cloud = ReferenceCloud.from_points(np.column_stack([xy, height(xy)]))
    block = pycolmap.Reconstruction(truth)
    xy = rng.uniform([0, 0], [100.0, 200.0] if offset == 0 else extent, (300, 2))
    expected = np.column_stack([xy, height(xy)])
    for point, xyz in zip(block.points3D.values(), expected, strict=True):
        point.xyz = xyz + [offset, 0.0, 0.0]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = prealign_to_reference(block, cloud, trigger_rms=0.0, verbose=False)

    assert result.start == ("current" if offset == 0 else "centroid")
    found = np.array([p.xyz for p in block.points3D.values()])
    assert np.median(np.linalg.norm(found - expected, axis=1)) < 0.5
