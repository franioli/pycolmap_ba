"""Helpers: bring a block within reach of the reference cloud before constraining.

`run_cloud_constrained_bundle_adjustment` is a *local* refiner. Its
correspondence search takes the nearest reference patch, so once the block is
further out than the spacing between distinct surfaces, "nearest" means the
wrong surface and no amount of iterating recovers it - widening the gate only
buys more confidently wrong matches. There is no schedule that fixes a block
sitting tens of metres away.

That is a **global registration** problem, and it belongs here rather than in
the bundle. The stages mirror what one does by hand in CloudCompare:

1. **Coarse** - put the two clouds on top of each other by centroid, the
   robust cousin of CloudCompare's bounding-box matching (a sparse SfM cloud
   always has stray points far outside the block, which move a bounding box a
   long way but barely touch a centroid). The centroids only match if the two
   clouds cover the same ground, so the current position is tried as a start
   too, and the better result kept. Scale starts at 1 here - if the
   block's scale is genuinely unknown, take it from camera priors
   (`utils.align_to_positions`) before calling this, not from cloud extents:
   the reference survey rarely covers exactly the same ground as the block,
   so an extent ratio is a footprint difference, not a scale error.
2. **Fine** - ICP, coarse to fine over decreasing voxel sizes. Point-to-point
   with scaling first, because that is the only open3d estimator that recovers a
   similarity and the block's scale is usually wrong; then point-to-plane, which
   ignores scale but converges far more precisely on planar scenes.

The result is a `Sim3d` applied to the reconstruction, after which the bundle
takes over. Prealignment moves points *and* cameras rigidly, so it changes no
reprojection residual and costs the block nothing - it only chooses which datum
the bundle starts from.

`run_cloud_constrained_bundle_adjustment` puts the pieces together: check, align if
needed, then the bundle.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Literal

import numpy as np
import pycolmap

from ..core.bundle import BundleResult, run_bundle_adjustment
from ..core.ref_cloud import ReferenceCloud, ReferenceCloudConstraints
from .compatibility import (
    CompatibilityOptions,
    CompatibilityReport,
    check_cloud_compatibility,
    sparse_xyz,
)

__all__ = [
    "CloudAlignmentError",
    "PrealignResult",
    "prealign_to_reference",
    "residual_rms",
    "run_cloud_constrained_bundle_adjustment",
]

# How much more of the block the centroid start must match, as a fraction, to be
# preferred: on a flat scene every start matches, and the current one is safer.
_FITNESS_MARGIN = 0.05


@dataclass
class PrealignResult:
    """What `prealign_to_reference` did, and how well it worked.

    Attributes:
        sim3d: The applied similarity, or None if the block was already close
            enough and nothing was done.
        rms_before: Robust RMS distance from the sparse points to the reference
            cloud before, metres.
        rms_after: The same after. If this is not much smaller than
            `rms_before`, the registration failed and the block is probably in a
            different place entirely - do not proceed to the bundle.
        fitness: Fraction of sparse points with a correspondence at the final
            ICP threshold. Below ~0.3 the result is not trustworthy.
        inlier_rmse: RMS over those correspondences, metres.
        start: The start that was kept, `current` or `centroid`.
        stages: One record per ICP stage of that start - `name`, `voxel`,
            `fitness`, `inlier_rmse`, `scale`.
    """

    sim3d: pycolmap.Sim3d | None = None
    rms_before: float = 0.0
    rms_after: float = 0.0
    fitness: float = 0.0
    inlier_rmse: float = 0.0
    start: str = "current"
    stages: list[dict[str, Any]] = field(default_factory=list)

    def summary(self) -> str:
        """Multi-line recap, one line per stage."""
        if self.sim3d is None:
            return (
                f"prealign: skipped, RMS to reference already {self.rms_before:.3f} m"
            )
        lines = [
            f"prealign: RMS to reference {self.rms_before:.3f} -> "
            f"{self.rms_after:.3f} m, from the {self.start} position | "
            f"fitness {self.fitness:.2f}, inlier RMSE {self.inlier_rmse:.3f} m"
        ]
        for stage in self.stages:
            lines.append(
                f"  {stage['name']:<22} voxel {stage['voxel']:>6.2f} m  "
                f"fitness {stage['fitness']:.2f}  rmse {stage['inlier_rmse']:.3f} m  "
                f"scale {stage['scale']:.6f}"
            )
        return "\n".join(lines)


def _to_sim3d(matrix: np.ndarray) -> pycolmap.Sim3d:
    """Convert a 4x4 similarity matrix to a `pycolmap.Sim3d`.

    open3d returns `s R` fused in the upper-left block when the estimator was
    built `with_scaling=True`, so the scale has to be pulled back out. The
    rotation is re-orthonormalised via SVD: `Rotation3d` wants a proper rotation
    and the division leaves it only orthonormal to numerical precision.
    """
    linear = np.asarray(matrix, dtype=float)[:3, :3]
    scale = float(np.cbrt(max(np.linalg.det(linear), np.finfo(float).tiny)))
    u, _, vt = np.linalg.svd(linear / scale)
    rotation = u @ vt
    if np.linalg.det(rotation) < 0:  # reflection, not a rotation
        u[:, -1] *= -1
        rotation = u @ vt
    return pycolmap.Sim3d(
        scale, pycolmap.Rotation3d(rotation), np.asarray(matrix, float)[:3, 3]
    )


def residual_rms(
    reconstruction: pycolmap.Reconstruction,
    cloud: ReferenceCloud,
    *,
    min_track_length: int = 3,
    percentile: float = 90.0,
) -> float:
    """Robust RMS distance from the sparse points to the reference cloud, metres.

    The trigger for prealignment, and the before/after measure of whether it
    worked. Trimmed at `percentile` because a sparse cloud always contains
    points with no counterpart at all - sky, vegetation, reconstruction blunders
    - and those would otherwise dominate the statistic and hide a good fit.

    Args:
        reconstruction: Source of the tie points.
        cloud: The reference cloud.
        min_track_length: Ignore points seen by fewer images.
        percentile: Trim above this percentile of the distances.

    Returns:
        The trimmed RMS, or `inf` if there are no points to measure.
    """
    xyz = sparse_xyz(reconstruction, min_track_length)
    if len(xyz) == 0:
        return float("inf")
    _, distances = cloud.nearest(xyz)
    kept = distances[distances <= np.percentile(distances, percentile)]
    return float(np.sqrt(np.mean(kept**2)))


def prealign_to_reference(
    reconstruction: pycolmap.Reconstruction,
    cloud: ReferenceCloud,
    *,
    trigger_rms: float = 0.5,
    voxel_sizes: tuple[float, ...] = (4.0, 2.0, 1.0, 0.5),
    with_scale: bool = True,
    min_track_length: int = 3,
    verbose: bool = True,
) -> PrealignResult:
    """Register the block onto the reference cloud before the bundle sees it.

    Applies the resulting similarity to `reconstruction` in place. Does nothing
    if the block is already within `trigger_rms`, so this is safe to call
    unconditionally.

    Args:
        reconstruction: Modified in place - points and cameras together.
        cloud: The reference cloud to register onto.
        trigger_rms: Skip entirely when `residual_rms` is already below this,
            metres. Prealigning a block that is already close can only make it
            worse: ICP optimises geometric distance, which is a cruder objective
            than the bundle's.
        voxel_sizes: Coarse-to-fine ICP resolutions, metres, descending. The
            first should be comparable to the expected misalignment; the last to
            the accuracy wanted before handing over to the bundle.
        with_scale: Let ICP recover scale as well as pose. Needed whenever the
            block came from an uncontrolled SfM run, where scale is arbitrary.
        min_track_length: Ignore tie points seen by fewer images.
        verbose: Print the stage table.

    Returns:
        A `PrealignResult`. Check `rms_after` and `fitness` before trusting it.

    Raises:
        ValueError: If `voxel_sizes` is empty or the reconstruction has no
            usable points.
    """
    import open3d as o3d

    if not voxel_sizes:
        raise ValueError("voxel_sizes must not be empty")

    result = PrealignResult(
        rms_before=residual_rms(
            reconstruction, cloud, min_track_length=min_track_length
        )
    )
    if result.rms_before <= trigger_rms:
        result.rms_after = result.rms_before
        if verbose:
            print(result.summary())
        return result

    xyz = sparse_xyz(reconstruction, min_track_length)
    if len(xyz) == 0:
        raise ValueError("no tie points with the requested track length")

    source = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(xyz))
    target = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(cloud.points))
    centroid = np.eye(4)
    centroid[:3, 3] = cloud.points.mean(axis=0) - xyz.mean(axis=0)
    threshold = 2.0 * voxel_sizes[-1]
    fits = {}
    for start, initial in (("current", np.eye(4)), ("centroid", centroid)):
        transform, stages = _coarse_to_fine(
            source, target, initial, voxel_sizes, with_scale
        )
        fits[start] = (
            o3d.pipelines.registration.evaluate_registration(
                source, target, threshold, transform
            ),
            stages,
        )
    if fits["centroid"][0].fitness > fits["current"][0].fitness + _FITNESS_MARGIN:
        result.start = "centroid"
    best, result.stages = fits[result.start]
    result.fitness, result.inlier_rmse = best.fitness, best.inlier_rmse

    result.sim3d = _to_sim3d(best.transformation)
    reconstruction.transform(result.sim3d)
    result.rms_after = residual_rms(
        reconstruction, cloud, min_track_length=min_track_length
    )
    if verbose:
        print(result.summary())
    return result


def _coarse_to_fine(
    source: Any,
    target: Any,
    initial: np.ndarray,
    voxel_sizes: tuple[float, ...],
    with_scale: bool,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """ICP over decreasing voxel sizes, from one starting transformation.

    Point-to-point recovers scale, point-to-plane then polishes - it cannot change
    scale, but by that point scale is right and its normal-direction objective
    converges much closer on planar scenes.
    """
    import open3d as o3d

    registration = o3d.pipelines.registration
    current, stages = initial, []
    for voxel in voxel_sizes:
        source_down = source.voxel_down_sample(voxel)
        target_down = target.voxel_down_sample(voxel)
        target_down.estimate_normals(
            o3d.geometry.KDTreeSearchParamHybrid(radius=voxel * 3, max_nn=30)
        )
        for name, estimator in (
            (
                "ICP point-to-point",
                registration.TransformationEstimationPointToPoint(with_scale),
            ),
            ("ICP point-to-plane", registration.TransformationEstimationPointToPlane()),
        ):
            icp = registration.registration_icp(
                source_down,
                target_down,
                voxel * 2.0,
                current,
                estimator,
                registration.ICPConvergenceCriteria(max_iteration=60),
            )
            # A stage that found almost nothing is noise; keep the old estimate.
            if icp.fitness > 0.0:
                current = icp.transformation
            stages.append(
                {
                    "name": name,
                    "voxel": voxel,
                    "fitness": icp.fitness,
                    "inlier_rmse": icp.inlier_rmse,
                    "scale": float(np.cbrt(np.linalg.det(current[:3, :3]))),
                }
            )
    return current, stages


class CloudAlignmentError(RuntimeError):
    """The block cannot be constrained to the reference cloud where it sits.

    Raised before anything is solved, and after any pre-alignment has been
    rolled back, so the reconstruction is back where it was (to round-off).

    Attributes:
        check_before: The compatibility check that failed.
        prealign: What pre-alignment was attempted, None if it was not tried.
        check_after: The check that still failed afterwards.
    """

    def __init__(
        self,
        check_before: CompatibilityReport,
        prealign: PrealignResult | None = None,
        check_after: CompatibilityReport | None = None,
    ) -> None:
        self.check_before = check_before
        self.prealign = prealign
        self.check_after = check_after
        parts = [
            "block cannot be constrained to the reference cloud",
            check_before.summary(),
        ]
        if prealign is not None:
            parts.append(prealign.summary())
        if check_after is not None:
            parts.append(check_after.summary())
        parts.append(
            "ICP could not recover it, so this is a global registration problem, "
            "not an alignment one: try feature-based global registration "
            "(open3d FPFH features + RANSAC) to find a coarse pose first, then "
            "constrain."
        )
        super().__init__("\n".join(parts))


def run_cloud_constrained_bundle_adjustment(
    reconstruction: pycolmap.Reconstruction,
    reference_cloud: ReferenceCloud,
    *,
    reference_options: ReferenceCloudConstraints | None = None,
    max_dist_schedule: Sequence[float] | None = None,
    on_mismatch: Literal["prealign", "raise", "warn", "ignore"] = "prealign",
    compatibility: CompatibilityOptions | None = None,
    prealign_options: dict[str, Any] | None = None,
    verbose: bool = True,
    **kwargs: Any,
) -> BundleResult:
    """Check that the block is within reach of the cloud, align it if not, then adjust.

    The bundle itself is `run_bundle_adjustment(reference_cloud=...)`, which
    iterates correspondences and solves. It is a local refiner, so it needs the
    block to start near the right surface: that is what this function makes sure of.

    Args:
        reconstruction: Adjusted in place.
        reference_cloud: The precomputed reference cloud.
        reference_options: Gates for the correspondence search. None uses the
            defaults.
        max_dist_schedule: One gate per pass, metres, coarse to fine: overrides
            `reference_options.max_dist`.
        on_mismatch: What to do when the compatibility check fails. `"prealign"`
            (default) runs global ICP registration and re-checks; `"raise"` fails
            immediately; `"warn"` only warns; `"ignore"` skips the check.
        compatibility: Thresholds for the check. None takes the first gate as
            `max_dist`: the final, tightest one would fail every legitimate
            coarse-to-fine run.
        prealign_options: Extra keyword arguments for `prealign_to_reference`.
        verbose: Print progress.
        **kwargs: Forwarded to `run_bundle_adjustment` (`solver`, `markers`,
            `camera_poses`, `filters`, `max_passes`, `covariance`, ...).

    Returns:
        The `BundleResult`, with `compatibility` and `prealign` filled in.

    Raises:
        CloudAlignmentError: The block is out of reach, and stayed so after any
            pre-alignment, which is then rolled back.
        ValueError: `max_dist_schedule` is empty or not positive.
    """
    options = reference_options or ReferenceCloudConstraints()
    if max_dist_schedule is not None:
        options = replace(options, max_dist=tuple(max_dist_schedule))
    check: CompatibilityReport | None = None
    prealign: PrealignResult | None = None

    if on_mismatch != "ignore":
        thresholds = compatibility or CompatibilityOptions(max_dist=options.gates[0])
        check = check_cloud_compatibility(reconstruction, reference_cloud, thresholds)
        if not check.passed:
            warnings.warn(
                f"block incompatible with reference cloud: {check.summary()}",
                stacklevel=2,
            )
            if on_mismatch == "raise":
                raise CloudAlignmentError(check)
            if on_mismatch == "prealign":
                before = check
                # trigger_rms=0: the check already failed, so the internal
                # skip-if-already-close logic must not veto this call.
                prealign = prealign_to_reference(
                    reconstruction,
                    reference_cloud,
                    **{"trigger_rms": 0.0, "verbose": verbose}
                    | (prealign_options or {}),
                )
                check = check_cloud_compatibility(
                    reconstruction, reference_cloud, thresholds
                )
                if not check.passed:
                    if prealign.sim3d is not None:
                        reconstruction.transform(prealign.sim3d.inverse())
                    raise CloudAlignmentError(before, prealign, check)

    result = run_bundle_adjustment(
        reconstruction,
        reference_cloud=reference_cloud,
        reference_options=options,
        verbose=verbose,
        **kwargs,
    )
    result.compatibility = check
    result.prealign = prealign
    return result
