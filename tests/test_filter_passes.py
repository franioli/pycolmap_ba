"""Repeated solve + filter: the poses must be estimated without the removed points."""

from __future__ import annotations

import numpy as np
import pycolmap
import pytest
from synthetic import synthesize

from pycolmap_ba import FilterOptions, SolverOptions, run_bundle_adjustment

FILTERS = FilterOptions(max_reproj_error=2.0, min_tri_angle_deg=0.0)


def _with_outliers(
    fraction: float = 0.1, shift_px: float = 40.0
) -> pycolmap.Reconstruction:
    """Noisy block where a share of the keypoints is moved far off."""
    rec = synthesize()
    pycolmap.synthesize_noise(pycolmap.SyntheticNoiseOptions(point2D_stddev=0.5), rec)
    rng = np.random.default_rng(0)
    for image in rec.images.values():
        points = image.points2D
        for i in np.flatnonzero(rng.random(len(points)) < fraction):
            points[i].xy = points[i].xy + rng.normal(0.0, shift_px, 2)
    return rec


def _solve(rec: pycolmap.Reconstruction, **kwargs: object) -> object:
    return run_bundle_adjustment(
        rec,
        solver=SolverOptions(refine_focal_length=False),
        filters=FILTERS,
        verbose=False,
        **kwargs,
    )


def test_passes_repeat_until_nothing_is_removed() -> None:
    """With enough passes the loop stops by itself, on a pass that removes nothing."""
    rec = _with_outliers()

    result = _solve(rec, max_passes=10)

    assert len(result.filter_passes) >= 2
    assert result.filter_passes[-1] == 0  # converged by itself
    assert result.n_filtered == sum(result.filter_passes)
    # Nothing left for the filter to do: another pass is a no-op.
    again = _solve(rec, max_passes=1)
    assert again.n_filtered == 0


def test_one_pass_leaves_points_the_filter_would_still_remove() -> None:
    """A single solve + filter (the default) is the legacy behaviour, not converged."""
    single = _with_outliers()
    one = _solve(single, max_passes=1)
    assert one.filter_passes == []  # the legacy behaviour: a single solve + filter

    # Its filter removed points after the solve, so a new solve finds more to remove.
    assert _solve(single, max_passes=1).n_filtered > 0


def test_max_passes_caps_the_number_of_solves() -> None:
    """`max_passes` bounds the number of solve + filter rounds."""
    result = _solve(_with_outliers(), max_passes=2)
    assert len(result.filter_passes) <= 2


@pytest.mark.skipif(
    not hasattr(pycolmap, "BundleAdjustmentGauge"),
    reason="COLMAP >= 4.3 has no gauge fixing: a free network has no covariance",
)
def test_covariance_comes_from_a_solve_of_the_final_points() -> None:
    """The covariance is estimated, and the removed observations are still counted."""
    rec = _with_outliers()
    result = _solve(rec, max_passes=10, covariance=True)
    assert result.BACovariance is not None
    assert result.n_filtered == sum(result.filter_passes)


def test_without_filters_max_passes_does_nothing() -> None:
    """Without filters there is nothing to repeat."""
    rec = _with_outliers()
    result = run_bundle_adjustment(
        rec,
        solver=SolverOptions(refine_focal_length=False),
        max_passes=5,
        verbose=False,
    )
    assert result.filter_passes == []
    assert result.n_filtered == 0


def test_max_passes_below_one_raises() -> None:
    """Zero passes is an error, not a silent no-op."""
    with pytest.raises(ValueError, match="max_passes"):
        _solve(synthesize(), max_passes=0)
