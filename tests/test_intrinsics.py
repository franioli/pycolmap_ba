"""Pseudo-observations on the intrinsics: a prior, a tied fx = fy, and the guards."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pyceres
import pycolmap
import pytest

from pycolmap_ba import (
    IntrinsicsPriors,
    SolverOptions,
    block_report,
    run_bundle_adjustment,
)
from pycolmap_ba.core import intrinsics_prior_table, variance_factor
from pycolmap_ba.core.intrinsics import _normal_prior, _rows

F = 1280.0


def _block(fx: float = F, fy: float = F) -> pycolmap.Reconstruction:
    """Noise-free block with an OPENCV camera, which has separate fx and fy."""
    pycolmap.set_random_seed(0)
    return pycolmap.synthesize_dataset(
        pycolmap.SyntheticDatasetOptions(
            num_rigs=1,
            num_cameras_per_rig=1,
            num_frames_per_rig=8,
            num_points3D=300,
            camera_model_id=pycolmap.CameraModelId.OPENCV,
            camera_params=[fx, fy, 512.0, 384.0, 0.0, 0.0, 0.0, 0.0],
        )
    )


def _scaled(
    rec: pycolmap.Reconstruction, fx: float = 1.0, fy: float = 1.0
) -> pycolmap.Reconstruction:
    """Copy with the focal lengths scaled: a wrong calibration to start from."""
    rec = pycolmap.Reconstruction(rec)
    camera = next(iter(rec.cameras.values()))
    params = np.array(camera.params)
    params[0] *= fx
    params[1] *= fy
    camera.params = params
    return rec


def _focals(rec: pycolmap.Reconstruction) -> np.ndarray:
    return np.array(next(iter(rec.cameras.values())).params[:2])


def _solve(
    rec: pycolmap.Reconstruction, priors: IntrinsicsPriors | None, **flags: bool
) -> object:
    flags = {"refine_focal_length": True} | flags
    return run_bundle_adjustment(
        rec,
        solver=SolverOptions(**flags),
        intrinsics=priors,
        tie_points_sigma_px=1.0,
        verbose=False,
    )


def test_tight_prior_holds_the_focal_against_the_data() -> None:
    """A very small sigma keeps the focal at the calibration, even if it is wrong."""
    rec = _scaled(_block(), 1.01, 1.01)
    start = _focals(rec)
    priors = IntrinsicsPriors.from_reconstruction(rec, sigmas={"fx": 1e-3, "fy": 1e-3})

    result = _solve(rec, priors)

    assert result.n_equations("intrinsics_prior") == 2
    np.testing.assert_allclose(_focals(rec), start, atol=0.1)


def test_loose_prior_lets_the_data_decide() -> None:
    """A huge sigma is no prior: the exact data recover the true focal."""
    rec = _scaled(_block(), 1.01, 1.01)
    priors = IntrinsicsPriors.from_reconstruction(rec, sigmas={"fx": 1e4, "fy": 1e4})

    _solve(rec, priors)

    np.testing.assert_allclose(_focals(rec), [F, F], atol=0.05)


def test_tied_focals_become_equal_even_against_the_data() -> None:
    """The data say fy = 1300 and fx = 1280; the fx - fy observation wins."""
    rec = _block(fx=F, fy=1300.0)
    free = pycolmap.Reconstruction(rec)
    _solve(free, None)
    assert abs(np.subtract(*_focals(free))) > 15  # the data alone keep them apart

    priors = IntrinsicsPriors.from_reconstruction(rec, sigma_equal_focal_px=1e-3)
    _solve(rec, priors)

    assert abs(np.subtract(*_focals(rec))) < 0.2


def test_bookkeeping_counts_every_row() -> None:
    """One block per camera, but each row is one equation."""
    rec = _scaled(_block(), 1.002, 1.002)
    priors = IntrinsicsPriors.from_reconstruction(
        rec,
        sigmas={"fx": 5.0, "fy": 5.0, "cx": 2.0, "cy": 2.0},
        sigma_equal_focal_px=1e-3,
    )

    result = _solve(rec, priors, refine_principal_point=True)

    assert result.n_blocks["intrinsics_prior"] == 1
    assert result.n_equations("intrinsics_prior") == 5
    labels = [row["parameter"] for row in intrinsics_prior_table(rec, priors)]
    assert labels == ["fx", "fy", "cx", "cy", "fx - fy"]


def test_prior_block_equals_its_rows() -> None:
    """The Gaussian over all parameters costs the same as the separate rows."""
    rec = _block()
    camera = next(iter(rec.cameras.values()))
    priors = IntrinsicsPriors(
        {camera.camera_id: np.array(camera.params) + [3.0, 0, 0, 0, 0, 0, 0, 0]},
        sigmas={"cx": 2.0},
        sigma_equal_focal_px=1e-3,
    )
    rows = _rows(
        camera.camera_id, camera, priors, SolverOptions(refine_principal_point=True)
    )
    mean, covariance = _normal_prior(np.array(camera.params, dtype=float), rows)
    rng = np.random.default_rng(0)
    for step in rng.normal(0, [5, 5, 5, 5, 0.1, 0.1, 0.1, 0.1], (20, 8)):
        x = np.array(camera.params) + step
        x[1] = x[0] + 1e-3 * rng.normal()  # keep the tie within a few sigmas
        cost = pyceres.factors.NormalPrior(mean, covariance)
        residual = np.asarray(cost.evaluate(x)[0]).ravel()
        exact = ((x[2] - 512.0) / 2.0) ** 2 + ((x[0] - x[1]) / 1e-3) ** 2
        assert residual @ residual == pytest.approx(exact, rel=0.02, abs=1e-3)


def test_priors_do_not_hang_a_multithreaded_solve() -> None:
    """COLMAP goes parallel from 50,000 residuals; a Python cost then deadlocks."""
    code = """
import pycolmap
from pycolmap_ba import IntrinsicsPriors, SolverOptions, run_bundle_adjustment
rec = pycolmap.synthesize_dataset(pycolmap.SyntheticDatasetOptions(
    num_rigs=1, num_cameras_per_rig=1, num_frames_per_rig=12, num_points3D=2500))
name = next(iter(rec.cameras.values())).params_info.split(",")[0]
priors = IntrinsicsPriors.from_reconstruction(rec, sigmas={name: 1.0})
result = run_bundle_adjustment(
    rec, solver=SolverOptions(), intrinsics=priors, verbose=False)
assert result.summary.ceres_summary.num_residuals > 50_000
"""
    subprocess.run([sys.executable, "-c", code], timeout=60, check=True)


def test_variance_factor_and_report_include_the_rows(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The rows are equations in the redundancy, and the report lists them."""
    rec = _scaled(_block(), 1.002, 1.002)
    priors = IntrinsicsPriors.from_reconstruction(
        rec, sigmas={"fx": 5.0, "cx": 2.0}, sigma_equal_focal_px=1e-3
    )

    result = _solve(rec, priors, refine_principal_point=True)

    vf = variance_factor(rec, result, tie_points_sigma_px=1.0)
    assert vf.n_equations == 2 * vf.n_observations + 3

    block_report(
        rec,
        result,
        solver=SolverOptions(refine_focal_length=True, refine_principal_point=True),
        tie_points_sigma_px=1.0,
    )
    out = capsys.readouterr().out
    assert "intrinsics priors" in out
    assert "fx - fy" in out


def test_prior_values_are_a_snapshot() -> None:
    """Changing the camera afterwards must not move the prior."""
    rec = _block()
    priors = IntrinsicsPriors.from_reconstruction(rec, sigmas={"fx": 1.0})
    camera = next(iter(rec.cameras.values()))
    params = np.array(camera.params)
    params[0] = 999.0
    camera.params = params

    assert next(iter(priors.values.values()))[0] == F


@pytest.mark.parametrize(
    ("priors_kwargs", "flags", "match"),
    [
        ({"sigmas": {"cx": 1.0}}, {}, "refine_principal_point"),
        ({"sigmas": {"k1": 1.0}}, {}, "refine_extra_params"),
        (
            {"sigmas": {"fx": 1.0}},
            {"refine_focal_length": False},
            "refine_focal_length",
        ),
        (
            {"sigma_equal_focal_px": 1e-3},
            {"refine_focal_length": False},
            "refine_focal_length",
        ),
        ({"sigmas": {"fx": 0.0}}, {}, "positive"),
        ({"sigmas": {"focal": 1.0}}, {}, "no camera has"),
    ],
)
def test_priors_that_would_do_nothing_or_nonsense_raise(
    priors_kwargs: dict, flags: dict, match: str
) -> None:
    """A prior on a frozen parameter is an error, not a silent no-op."""
    rec = _block()
    priors = IntrinsicsPriors.from_reconstruction(rec, **priors_kwargs)

    with pytest.raises(ValueError, match=match):
        _solve(rec, priors, **flags)


def test_per_camera_sigmas_override_the_defaults() -> None:
    """Two cameras get different focal sigmas; the table shows the one each used."""
    pycolmap.set_random_seed(0)
    rec = pycolmap.synthesize_dataset(
        pycolmap.SyntheticDatasetOptions(
            num_rigs=2,
            num_cameras_per_rig=1,
            num_frames_per_rig=4,
            num_points3D=100,
            camera_model_id=pycolmap.CameraModelId.OPENCV,
            camera_params=[F, F, 512.0, 384.0, 0.0, 0.0, 0.0, 0.0],
        )
    )
    first, second = sorted(rec.cameras)
    priors = IntrinsicsPriors.from_reconstruction(
        rec,
        sigmas={"fx": 40.0, "fy": 40.0},
        sigma_equal_focal_px=1e-3,
        camera_sigmas={second: {"fx": 10.0}},
        camera_sigma_equal_focal_px={second: 0.5},
    )
    assert priors.sigmas_of(first) == {"fx": 40.0, "fy": 40.0}
    assert priors.sigmas_of(second) == {"fx": 10.0, "fy": 40.0}
    assert priors.equal_focal_sigma_of(first) == 1e-3
    assert priors.equal_focal_sigma_of(second) == 0.5

    sigma = {
        (row["camera_id"], row["parameter"]): row["sigma"]
        for row in intrinsics_prior_table(rec, priors)
    }
    assert sigma[(first, "fx")] == 40.0 and sigma[(second, "fx")] == 10.0
    assert sigma[(second, "fy")] == 40.0 and sigma[(second, "fx - fy")] == 0.5

    with pytest.raises(ValueError, match="without values"):
        IntrinsicsPriors(values={first: np.zeros(8)}, camera_sigmas={99: {"fx": 1.0}})
