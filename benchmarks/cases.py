"""The benchmark cases: one adjustment per feature, from the same free network."""

from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import cached_property
from typing import Any

import numpy as np
import pycolmap
from scenes import Scene, Survey, Truth, simulate_survey, work_dir

from pycolmap_ba import (
    CameraPoseConstraints,
    FilterOptions,
    IntrinsicsPriors,
    MarkerConstraints,
    ReferenceCloud,
    ReferenceCloudConstraints,
    SolverOptions,
    georef,
    run_bundle_adjustment,
    run_cloud_constrained_bundle_adjustment,
    space_resection,
)
from pycolmap_ba.core.bundle import BundleResult
from pycolmap_ba.geometry import rotation_error_deg, triangulate_points
from pycolmap_ba.utils import CompatibilityOptions
from pycolmap_ba.utils.perturb import Perturbation, perturb_reconstruction

TIE_SIGMA_PX = 0.5
MARK_SIGMA_PX = 1.0
FILTERS = FilterOptions(max_reproj_error=2.0, min_tri_angle_deg=1.5, min_track_length=3)
FOCAL_ERROR = 1.01  # factor on the focal lengths where a case has to recover them


@dataclass
class Block:
    """What a case starts from. Every call to `free` gives a new copy."""

    scene: Scene
    truth: Truth
    survey: Survey
    model: pycolmap.Reconstruction
    cloud_xyz: np.ndarray | None

    @cached_property
    def cloud(self) -> ReferenceCloud:
        """The reference cloud with its noise; built once."""
        rng = np.random.default_rng(0)
        noise = rng.normal(0, self.scene.cloud_noise_m, self.cloud_xyz.shape)
        return ReferenceCloud.from_points(
            self.cloud_xyz + noise,
            sigma_ref=self.scene.cloud_sigma_m,
            sigma_slack=500 * self.scene.cloud_sigma_m,
        )

    def free(self, focal_factor: float = 1.0) -> pycolmap.Reconstruction:
        """The free network, moved onto the noisy camera positions."""
        rec = pycolmap.Reconstruction(self.model)
        georef.align_to_positions(rec, self.survey.centers, verbose=False)
        for camera in rec.cameras.values():
            camera.params = np.array(camera.params) * [focal_factor, 1.0, 1.0]
        return rec

    def markers(self, control: list[str], **kwargs: Any) -> MarkerConstraints | None:
        """Marker constraints; the markers not in `control` are check points.

        None on a scene without markers.
        """
        if not self.truth.markers:
            return None
        settings = {
            "observations": self.survey.marks,
            "xyz": self.survey.markers,
            "sigma_px": MARK_SIGMA_PX,
            "sigma_m": self.scene.marker_sigma_m,
        } | kwargs
        return MarkerConstraints(control_names=control, **settings)

    def positions(self, attitude: bool = False) -> CameraPoseConstraints:
        """GNSS positions, with INS attitudes if asked."""
        return CameraPoseConstraints(
            self.survey.centers,
            sigma_m=self.scene.camera_sigma_m,
            cam_from_world=self.survey.poses if attitude else None,
            sigma_rot_deg=self.scene.attitude_sigma_deg if attitude else None,
        )

    def cloud_options(self, **kwargs: Any) -> ReferenceCloudConstraints:
        """Coarse-to-fine gates of the scene."""
        settings = {
            "max_dist": self.scene.cloud_gates_m,
            "min_track_length": 3,
            "max_roughness": 5 * self.scene.cloud_sigma_m,
        }
        return ReferenceCloudConstraints(**(settings | kwargs))


@dataclass
class Outcome:
    """What a case returns, to be scored.

    A case that adjusts no block sets `scored` and puts its own scores in `extra`.
    """

    reconstruction: pycolmap.Reconstruction
    result: BundleResult | None = None
    check: list[str] = field(default_factory=list)
    extra: dict[str, float] = field(default_factory=dict)
    scored: bool = False


def _adjust(block: Block, rec: pycolmap.Reconstruction, **kwargs: Any) -> BundleResult:
    settings = {
        "solver": SolverOptions(refine_focal_length=False, min_track_length=3),
        "filters": FILTERS,
        "max_passes": 10,
        "tie_points_sigma_px": TIE_SIGMA_PX,
        "covariance": True,
        "verbose": False,
    } | kwargs
    if "reference_cloud" in settings:
        return run_cloud_constrained_bundle_adjustment(rec, **settings)
    return run_bundle_adjustment(rec, **settings)


SELF_CALIBRATION = {"solver": SolverOptions(min_track_length=3)}


def free_network(block: Block) -> Outcome:
    """No adjustment: the free network on the GNSS positions. The starting point."""
    return Outcome(block.free(), check=list(block.truth.markers))


def gcp(block: Block) -> Outcome:
    """Control points only, known focal lengths."""
    rec = block.free()
    result = _adjust(block, rec, markers=block.markers(block.truth.control))
    return Outcome(rec, result, block.truth.check)


def gcp_self_calibration(block: Block) -> Outcome:
    """Control points recover focal lengths that start 1 % wrong."""
    rec = block.free(FOCAL_ERROR)
    markers = block.markers(block.truth.control)
    result = _adjust(block, rec, markers=markers, **SELF_CALIBRATION)
    return Outcome(rec, result, block.truth.check)


def gcp_minimal(block: Block) -> Outcome:
    """Three well-spread control points; all the others check the block."""
    names = block.truth.control
    xyz = np.array([block.truth.markers[n] for n in names])
    distance = np.linalg.norm(xyz[:, None] - xyz[None], axis=2)
    a, b = np.unravel_index(distance.argmax(), distance.shape)
    c = np.minimum(distance[a], distance[b]).argmax()
    control = [names[a], names[b], names[c]]
    rec = block.free()
    result = _adjust(block, rec, markers=block.markers(control))
    return Outcome(rec, result, [n for n in block.truth.markers if n not in control])


def gcp_blunder(block: Block) -> Outcome:
    """5 % of the marks are 50 px off: the robust loss has to absorb them."""
    marks = block.survey.marks.copy()
    rng = np.random.default_rng(1)
    # Only marks of control points: a blunder in a check point spoils the check.
    candidates = np.flatnonzero(marks.marker_name.isin(block.truth.control))
    wrong = rng.choice(candidates, max(1, len(candidates) // 20), replace=False)
    angle = rng.uniform(0, 2 * np.pi, len(wrong))
    marks.iloc[wrong, marks.columns.get_indexer(["u", "v"])] += 50 * np.column_stack(
        [np.cos(angle), np.sin(angle)]
    )
    rec = block.free()
    markers = block.markers(block.truth.control, observations=marks)
    return Outcome(rec, _adjust(block, rec, markers=markers), block.truth.check)


def gnss(block: Block) -> Outcome:
    """Camera positions only: every marker is a check point."""
    rec = block.free()
    result = _adjust(
        block, rec, markers=block.markers([]), camera_poses=block.positions()
    )
    return Outcome(rec, result, list(block.truth.markers))


def gnss_ins(block: Block) -> Outcome:
    """Camera positions and attitudes."""
    rec = block.free()
    poses = block.positions(attitude=True)
    result = _adjust(block, rec, markers=block.markers([]), camera_poses=poses)
    return Outcome(rec, result, list(block.truth.markers))


def intrinsics_prior(block: Block) -> Outcome:
    """GNSS and focal lengths 1 % wrong, held by a calibration good to 0.02 %."""
    rec = block.free(FOCAL_ERROR)
    rng = np.random.default_rng(2)
    values, sigmas = {}, {}
    for camera_id, focal in _true_focals(rec, block.truth).items():
        sigma = 2e-4 * focal
        params = np.array(rec.cameras[camera_id].params)
        params[0] = focal + rng.normal(0, sigma)
        values[camera_id], sigmas[camera_id] = params, {"f": sigma}
    result = _adjust(
        block,
        rec,
        markers=block.markers([]),
        camera_poses=block.positions(),
        intrinsics=IntrinsicsPriors(values, camera_sigmas=sigmas),
        **SELF_CALIBRATION,
    )
    return Outcome(rec, result, list(block.truth.markers))


def _cloud(block: Block, rec: pycolmap.Reconstruction, **kwargs: Any) -> Outcome:
    settings = {
        "reference_cloud": block.cloud,
        "reference_options": block.cloud_options(),
        "compatibility": CompatibilityOptions(
            max_dist=block.scene.cloud_gates_m[0],
            cell_m=block.scene.cell_m,
            # The sheets of the scenes are closer than the scale-free default sees.
            ambiguity_scale=float("inf"),
        ),
        "on_mismatch": "ignore",
        "markers": block.markers([]),
    } | kwargs
    result = _adjust(block, rec, **settings)
    last = result.passes[-1]
    check = list(block.truth.markers)
    if settings["markers"] is not None and settings["markers"].control_names:
        check = block.truth.check
    return Outcome(
        rec,
        result,
        check,
        {
            "cloud_passes": len(result.passes),
            "cloud_changed": last["changed_fraction"],
            "cloud_matched": last["n_used"] / _n_tracks(rec),
        },
    )


def cloud(block: Block) -> Outcome:
    """The reference cloud as the only datum, no control point."""
    return _cloud(block, block.free())


def cloud_point_to_plane(block: Block) -> Outcome:
    """The same, constraining only the distance along the normal."""
    options = block.cloud_options(residual="point_to_plane")
    return _cloud(block, block.free(), reference_options=options)


def cloud_self_calibration(block: Block) -> Outcome:
    """The cloud recovers focal lengths that start 0.2 % wrong."""
    return _cloud(block, block.free(1.002), **SELF_CALIBRATION)


def cloud_prealign(block: Block) -> Outcome:
    """The block starts out of reach: the check must notice and ICP bring it back."""
    rec = block.free()
    perturb_reconstruction(
        rec, Perturbation(shift_m=block.scene.start_shift_m, rot_deg=2.0, seed=3)
    )
    out = _cloud(
        block,
        rec,
        on_mismatch="prealign",
        prealign_options={"voxel_sizes": block.scene.voxels_m},
    )
    out.extra["prealigned"] = float(out.result.prealign is not None)
    return out


def everything(block: Block) -> Outcome:
    """Control points, GNSS and cloud together, focal lengths free."""
    return _cloud(
        block,
        block.free(),
        markers=block.markers(block.truth.control),
        camera_poses=block.positions(),
        **SELF_CALIBRATION,
    )


def resection(block: Block) -> Outcome:
    """The pose of each image alone, from its control points and GNSS position."""
    markers = block.markers(list(block.truth.markers))
    counts = block.survey.marks.groupby("image_name").size()
    cameras = {im.name: im.camera_id for im in block.model.images.values()}
    centre, rotation, normalised = [], [], []
    for name in counts.index[counts >= 3]:
        camera = block.model.cameras[cameras[name]]  # calibration held at the truth
        pose = space_resection(name, camera, markers, block.positions())
        true = block.truth.poses[name]
        error = pose.center - block.truth.centers[name]
        centre.append(error)
        rotation.append(
            rotation_error_deg(
                pose.cam_from_world.rotation.matrix(), true.rotation.matrix()
            )
        )
        cov = pose.covariance[3:, 3:]
        normalised.append(error @ np.linalg.solve(cov, error) / 3)
    return Outcome(
        block.model,
        extra={
            "centre_rmse": _rms(centre),
            "rotation_deg": float(np.mean(rotation)),
            "centre_chi2": float(np.mean(normalised)),
            "n_images": len(centre),
        },
        scored=True,
    )


CASES: dict[str, Callable[[Block], Outcome]] = {
    case.__name__: case
    for case in (
        free_network,
        gcp,
        gcp_self_calibration,
        gcp_minimal,
        gcp_blunder,
        gnss,
        gnss_ins,
        intrinsics_prior,
        cloud,
        cloud_point_to_plane,
        cloud_self_calibration,
        cloud_prealign,
        everything,
        resection,
    )
}


def load_block(scene: Scene, truth: Truth, data_dir: Any, seed: int) -> Block:
    """The prepared scene with one realisation of the survey noise."""
    folder = work_dir(scene, data_dir)
    if not (folder / "free" / "images.bin").exists():
        raise FileNotFoundError(f"{folder}: run prepare.py first")
    path = folder / "cloud.npy"
    return Block(
        scene,
        truth,
        simulate_survey(scene, truth, seed, MARK_SIGMA_PX),
        pycolmap.Reconstruction(folder / "free"),
        np.load(path) if path.exists() else None,
    )


def _rms(errors: list[np.ndarray] | np.ndarray) -> float:
    """3D RMSE of a list of error vectors."""
    return float(np.sqrt(np.mean(np.sum(np.square(errors), axis=1))))


def _n_tracks(rec: pycolmap.Reconstruction) -> int:
    """Tie points that could be matched to the cloud."""
    return sum(p.track.length() >= 3 for p in rec.points3D.values())


def _true_focals(rec: pycolmap.Reconstruction, truth: Truth) -> dict[int, float]:
    return {im.camera_id: truth.focal_px[im.name] for im in rec.images.values()}


def _chi2(errors: dict[Any, np.ndarray], covariances: dict[Any, Any]) -> float:
    """Mean squared error over its predicted variance: 1 if the covariance is right."""
    values = [
        e @ np.linalg.solve(covariances[k], e) / len(e)
        for k, e in errors.items()
        if covariances.get(k) is not None
    ]
    return float(np.mean(values)) if values else float("nan")


def score(block: Block, outcome: Outcome) -> dict[str, float]:
    """Errors against the truth, metres, degrees and pixels, and the statistics."""
    truth, rec, result = block.truth, outcome.reconstruction, outcome.result
    if outcome.scored:
        return outcome.extra
    images = [im for im in rec.images.values() if im.has_pose]
    centres = {
        im.image_id: im.projection_center() - truth.centers[im.name] for im in images
    }
    focals = _true_focals(rec, truth)
    scores = {
        "centre_rmse": _rms(list(centres.values())),
        "rotation_deg": float(
            np.mean(
                [
                    rotation_error_deg(
                        im.cam_from_world().rotation.matrix(),
                        truth.poses[im.name].rotation.matrix(),
                    )
                    for im in images
                ]
            )
        ),
        "focal_ppm": max(
            abs(rec.cameras[i].params[0] / f - 1) * 1e6 for i, f in focals.items()
        ),
        "n_images": len(images),
    }
    if result is not None:
        factor = result.variance_factor()
        scores |= {
            "sigma0_ratio": factor.ratio,
            "converged": float(result.converged),
            "passes": max(len(result.filter_passes), 1),
            "centre_chi2": _chi2(centres, result.camera_center_covariances()),
        }
    if outcome.check:
        scores |= _score_markers(block, outcome)
    return scores | outcome.extra


def _score_markers(block: Block, outcome: Outcome) -> dict[str, float]:
    """Errors of the check points."""
    truth, result = block.truth, outcome.result
    if result is None:
        found = triangulate_points(outcome.reconstruction, block.survey.marks)
        xyz = {n: r.to_numpy(float) for n, r in found[["X", "Y", "Z"]].iterrows()}
    else:
        xyz = result.marker_xyz
    check = {n: xyz[n] - truth.markers[n] for n in outcome.check if n in xyz}
    errors = np.array(list(check.values()))
    scores = {
        "check_xy": _rms(errors[:, :2]),
        "check_z": _rms(errors[:, 2:]),
        "check_3d": _rms(errors),
        "n_check": len(check),
    }
    if result is not None:
        scores["check_chi2"] = _chi2(check, result.marker_covariances())
    return scores


def run_case(block: Block, name: str) -> dict[str, float]:
    """Run and score one case; the warnings it raises are counted, not printed."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        scores = score(block, CASES[name](block))
    return scores | {"warnings": len(caught)}
