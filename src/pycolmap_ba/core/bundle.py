"""Backend: assemble and solve one customised bundle adjustment.

One entry point, `run_bundle_adjustment`, covers a plain bundle, marker (GCP)
controlled georeferencing, GNSS-constrained adjustment, reference-cloud
(LiDAR / TLS) constrained adjustment, or any combination, by adding the blocks
from `gcp`, `camera_pose`, `intrinsics` and `ref_cloud` to COLMAP's own Ceres
problem before solving it. It repeats the solve when something has to be decided
again with the new estimate: which observations are outliers (`filtering`), and
which reference patch each tie point belongs to (`ref_cloud`).

Elsewhere: `covariance` (posterior covariances of the result) and
`utils.prealign` (getting the block within reach of a reference cloud first).

Examples:
    Markers as control, plus camera position priors::

        result = run_bundle_adjustment(
            rec,
            solver=SolverOptions(min_track_length=3),
            markers=MarkerConstraints(
                observations=marker_df,          # image_name, marker_name, u, v
                xyz=surveyed_xyz,
                control_names=control_names,     # the rest become check points
                sigma_px=1.0,
                sigma_m=(0.02, 0.02, 0.03),
            ),
            camera_poses=CameraPoseConstraints(positions=centres, sigma_m=0.01),
            filters=FilterOptions(),
            tie_points_sigma_px=0.5,
        )
        adjusted = result.marker_xyz

    Markers only, no camera constraints - the honest georeferencing setup::

        result = run_bundle_adjustment(rec, markers=MarkerConstraints(...))

    A plain bundle, nothing added - equivalent to COLMAP's global BA::

        result = run_bundle_adjustment(rec)

    A LiDAR / TLS cloud as the whole datum, no GCPs, with the intrinsics free::

        cloud = ReferenceCloud.from_points(lidar_xyz, sigma_ref=0.02)
        result = run_bundle_adjustment(
            rec, reference_cloud=cloud, solver=SolverOptions(refine_extra_params=True)
        )
        print(datum_information(...).summary())   # did it really fix all 7 DoF?

For full control over Ceres itself, build the adjuster as done here and then
call `options.ceres.create_solver_options(config, adjuster.problem)` followed by
`pyceres.solve(...)`, as in COLMAP's `python/examples/custom_bundle_adjustment.py`.
"""

from __future__ import annotations

import time
import warnings
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
import pyceres
import pycolmap

from .camera_pose import (
    CameraPoseConstraints,
    add_camera_pose_constraints,
)
from .common import pose_block
from .covariance import (
    VarianceFactor,
    camera_center_covariances,
    camera_pose_covariances,
    estimate_covariance,
    marker_covariances,
    point_covariances,
    variance_factor,
)
from .filtering import FilterOptions, drop_deleted_points, filter_reconstruction
from .gcp import MarkerConstraints, add_marker_constraints
from .intrinsics import (
    IntrinsicsPriors,
    add_intrinsics_priors,
    intrinsics_covariances,
)
from .ref_cloud import (
    CorrespondenceStats,
    ReferenceCloud,
    ReferenceCloudConstraints,
    add_reference_cloud_constraints,
)

__all__ = [
    "BundleResult",
    "SolverOptions",
    "build_config",
    "run_bundle_adjustment",
]


class SolverOptions(pycolmap.BundleAdjustmentOptions):
    """`pycolmap.BundleAdjustmentOptions`, pre-tuned for aerial-nadir BA.

    A subclass rather than a wrapper: this *is* the object
    `create_default_ceres_bundle_adjuster` takes, so there is no translation
    step and no risk of it drifting out of sync with what actually got solved.
    `.summary()` and `.todict()` both work as on any pycolmap options object,
    and also show `gauge` / `max_solve_restarts` below, since pybind11 lets a
    Python subclass carry its own attributes alongside the native ones.

    The constructor arguments are the knobs this package actually tunes
    (either their default differs from pycolmap's, or this package's code
    reads them), plus two package-only concepts (`gauge`, `max_solve_restarts`)
    that have no pycolmap equivalent. Anything else - refine_points3D, the
    Ceres tolerance pair, GPU/CASPAR backend settings, and so on - goes in
    `extra`; run `pycolmap.BundleAdjustmentOptions().summary()` to see the full
    tree of what is available there.

    Note: `copy.deepcopy`/pickling an instance falls back to plain
    `pycolmap.BundleAdjustmentOptions` and drops `gauge`/`max_solve_restarts` -
    pybind11's C++-level `__deepcopy__` does not know about the Python
    subclass. Not used anywhere in this package today; worth remembering if
    that changes.

    Args:
        refine_focal_length: Optimise the focal length. On a flat nadir block
            this is degenerate without control - focal trades against scene
            depth - so keep it False unless markers or priors constrain it.
        refine_principal_point: Optimise cx, cy. Usually False; the principal
            point is weakly determined and readily absorbs other errors.
        refine_extra_params: Optimise distortion coefficients.
        min_track_length: Exclude points with fewer observations from the
            problem. 0 disables the test. NOTE: such points are *ignored*, not
            deleted - they keep their pre-bundle coordinates and still reach any
            export. Pair this with `FilterOptions.min_track_length`.
        gauge: How to fix the 7-DoF datum of a free network. None (the default)
            decides automatically: no gauge fixing when a world-anchoring
            constraint is present - marker world priors or camera pose priors
            already define the datum - and `TWO_CAMS_FROM_WORLD` otherwise,
            matching what COLMAP's own mapper does.
        loss_function_type: Robustifier for the tie-point residuals. COLMAP
            itself uses SOFT_L1 at scale 1.0 for local BA and TRIVIAL for global
            BA, so TRIVIAL reproduces its global default.
        loss_function_scale: Scale of the above, in pixels.
        max_num_iterations: Ceres iteration cap.
        function_tolerance: Relative cost-decrease stopping test. COLMAP ships
            0.0, which *disables* it, leaving only the absolute
            gradient_tolerance; large blocks then run to the iteration cap and
            report NO_CONVERGENCE even though the cost stopped improving. 1e-8
            restores the usual behaviour.
        max_solve_restarts: Call the solver at most this many times in total, at
            least 1, until it converges; each call resumes from the current state.
        print_summary: Let COLMAP print its own bundle-adjustment report.
        extra: Any further nested overrides for
            `pycolmap.BundleAdjustmentOptions`, applied last via `.mergedict()`,
            e.g. `{"ceres": {"solver_options": {"gradient_tolerance": 1e-6}}}`.
    """

    def __init__(
        self,
        *,
        refine_focal_length: bool = True,
        refine_principal_point: bool = False,
        refine_extra_params: bool = False,
        min_track_length: int = 0,
        gauge: Any = None,  # None -> decided from the constraints
        loss_function_type: Any = None,  # None -> pycolmap.LossFunctionType.TRIVIAL
        loss_function_scale: float = 1.0,
        max_num_iterations: int = 200,
        function_tolerance: float = 1e-8,
        max_solve_restarts: int = 3,
        print_summary: bool = False,
        extra: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(
            {
                "refine_focal_length": refine_focal_length,
                "refine_principal_point": refine_principal_point,
                "refine_extra_params": refine_extra_params,
                "min_track_length": min_track_length,
                "print_summary": print_summary,
                "ceres": {
                    "loss_function_type": (
                        loss_function_type or pycolmap.LossFunctionType.TRIVIAL
                    ),
                    "loss_function_scale": loss_function_scale,
                    "solver_options": {
                        "max_num_iterations": max_num_iterations,
                        "function_tolerance": function_tolerance,
                    },
                },
            }
        )
        if max_solve_restarts < 1:
            raise ValueError("max_solve_restarts must be at least 1")
        if extra:
            self.mergedict(extra)
        self.gauge = gauge
        self.max_solve_restarts = max_solve_restarts


@dataclass
class BundleResult:
    """Outcome of `run_bundle_adjustment`.

    Carries the solved Ceres problem itself, not just numbers taken off it, so
    the residuals can be evaluated on demand - see `residuals`. That makes this
    object own two lifetimes:

    * `retained` holds the cost functions, because pyceres does not take
      ownership of them and Ceres reads freed memory once they are collected.
      They must outlive `problem`, which is why they sit on the same object.
    * `problem` points at COLMAP's own parameter blocks, which the
      *reconstruction* owns. Deleting a Point3D therefore leaves dangling
      pointers behind, so post-solve filtering prunes `residual_blocks` to the
      blocks that survived it. Evaluate through `residuals`, never by asking the
      problem for all of its blocks: COLMAP's tie-point blocks for deleted
      points stay in there and cannot be identified from here.

    Attributes:
        reconstruction: The adjusted reconstruction (mutated in place).
        marker_xyz: Adjusted marker coordinates, empty if no markers were used.
            Check points with fewer than two marks are left out, see
            `add_marker_constraints`.
            These are parameter blocks owned by the backend, *not* Point3D
            entries in the reconstruction.
        summary: The final `BundleAdjustmentSummary`, None if nothing was solved.
        converged: Whether the solver reported CONVERGENCE.
        usable: Whether Ceres considers the solution usable. A solve can stop on
            the iteration cap - not converged - and still be perfectly usable.
        n_blocks: Residual-block counts by kind - `tie_points`, `marker_image`,
            `marker_world`, `camera_pose` (position priors), `camera_pose_6dof`,
            `intrinsics_prior` (one block per camera),
            `reference_cloud` - as they were *solved*, before any filtering.
        n_filtered: Observations removed by post-solve filtering, over all passes.
        filter_passes: Observations removed in each solve + filter pass, empty
            for a single pass or without filters. The last entry is 0 when the
            filters converged.
        BACovariance: The raw `pycolmap.BACovariance` when `covariance=True` was
            requested and the estimation succeeded, else None. Capitalised to
            match the pycolmap type it holds and stay visually distinct from
            the `*_covariances` methods below, which return the correctly
            *scaled* per-parameter covariance dicts - this is the unscaled
            cofactor object they are all built from (see `core.covariance`).
        correspondences: Reference-cloud correspondence stats of this solve,
            None if no reference cloud was used.
        passes: One record per pass with a reference cloud: `pass`, `max_dist`,
            `n_used`, `changed_fraction`, `median_surface_distance`,
            `converged`, `seconds`.
        problem: The solved `pyceres.Problem`.
        residual_blocks: Residual-block ids by the same kinds as `n_blocks`,
            minus any pruned by filtering. Tie points are absent: COLMAP adds
            them itself and never hands back their ids.
        retained: Keep-alive list for the cost functions.
        gauge: The `pycolmap.BundleAdjustmentGauge` used, None for a network
            whose datum came from the constraints instead.
        compatibility: Pre-flight check against the reference cloud, when
            `run_cloud_constrained_bundle_adjustment` ran one.
        prealign: What the pre-alignment did, if the guard had to invoke it.
        options: The `SolverOptions` (itself a `pycolmap.BundleAdjustmentOptions`)
            that was solved with.
        intrinsics_priors: The `IntrinsicsPriors` that were solved with, if any.
        reference_options: The `ReferenceCloudConstraints` of the last pass.
        cloud_point_ids: The point of each `reference_cloud` block still alive.
        tie_points_sigma_px: The tie-point sigma the problem was assembled with.
        image_ids: The images that were adjusted.
        n_datum: Datum parameters not determined by the observations: those fixed by
            the gauge, or 7 for a free network without one, else 0.
        n_prior_rows: Observation rows in the `intrinsics_prior` blocks.
    """

    reconstruction: pycolmap.Reconstruction
    marker_xyz: dict[str, np.ndarray] = field(default_factory=dict)
    summary: Any = None
    converged: bool = False
    usable: bool = False
    n_blocks: dict[str, int] = field(default_factory=dict)
    n_filtered: int = 0
    filter_passes: list[int] = field(default_factory=list)
    BACovariance: Any = None
    correspondences: CorrespondenceStats | None = None
    passes: list[dict[str, Any]] = field(default_factory=list)
    problem: pyceres.Problem | None = None
    residual_blocks: dict[str, list[Any]] = field(default_factory=dict)
    retained: list[Any] = field(default_factory=list, repr=False)
    gauge: Any = None
    compatibility: Any = None
    prealign: Any = None
    options: Any = None
    intrinsics_priors: IntrinsicsPriors | None = None
    reference_options: ReferenceCloudConstraints | None = None
    cloud_point_ids: list[int] = field(default_factory=list, repr=False)
    tie_points_sigma_px: float = 0.5
    image_ids: list[int] | None = field(default=None, repr=False)
    n_datum: int = 0
    n_prior_rows: int = 0
    _variance_factor_cache: VarianceFactor | None = field(
        default=None, repr=False, compare=False
    )

    def variance_factor(
        self, *, tie_points_sigma_px: float | None = None
    ) -> VarianceFactor:
        """The a-posteriori variance factor sigma-hat-0 of this solve.

        See `covariance.variance_factor`. Cached, since it reprojects every tie-point
        observation and `block_report` and the `*_covariances` methods all need it.

        Args:
            tie_points_sigma_px: Reference sigma for `VarianceFactor.ratio`. None
                uses the one the bundle was assembled with.

        Returns:
            The `VarianceFactor`.
        """
        sigma = tie_points_sigma_px or self.tie_points_sigma_px
        cached = self._variance_factor_cache
        if cached is None or cached.tie_points_sigma_px != sigma:
            self._variance_factor_cache = cached = variance_factor(
                self.reconstruction, self, tie_points_sigma_px=sigma
            )
        return cached

    def reset_variance_factor(self) -> None:
        """Forget the cached variance factor, after changing the reconstruction."""
        self._variance_factor_cache = None

    def _sigma0(self, scale: bool, sigma0: float | None) -> float:
        """The sigma0 to scale by; only computed if something will be scaled."""
        if sigma0 is not None:
            return sigma0
        if not scale or self.BACovariance is None:
            return 1.0
        return self.variance_factor().sigma0

    # The methods below wrap the functions of the same name. `scale_by_sigma0`
    # multiplies the cofactor by sigma0^2 (False gives the raw cofactor); `sigma0`
    # overrides the one of `variance_factor`.

    def point_covariances(
        self,
        *,
        scale_by_sigma0: bool = True,
        sigma0: float | None = None,
        point3D_ids: Any = None,
    ) -> dict[int, np.ndarray | None]:
        """See `covariance.point_covariances`; None for the ids takes every point."""
        return point_covariances(
            self.reconstruction,
            self.BACovariance,
            self._sigma0(scale_by_sigma0, sigma0),
            scale_by_sigma0=scale_by_sigma0,
            point3D_ids=point3D_ids,
        )

    def camera_pose_covariances(
        self, *, scale_by_sigma0: bool = True, sigma0: float | None = None
    ) -> dict[int, np.ndarray | None]:
        """See `covariance.camera_pose_covariances`."""
        return camera_pose_covariances(
            self.reconstruction,
            self.BACovariance,
            self._sigma0(scale_by_sigma0, sigma0),
            scale_by_sigma0=scale_by_sigma0,
        )

    def camera_center_covariances(
        self, *, scale_by_sigma0: bool = True, sigma0: float | None = None
    ) -> dict[int, np.ndarray | None]:
        """See `covariance.camera_center_covariances`."""
        return camera_center_covariances(
            self.reconstruction,
            self.BACovariance,
            self._sigma0(scale_by_sigma0, sigma0),
            scale_by_sigma0=scale_by_sigma0,
        )

    def marker_covariances(
        self, *, scale_by_sigma0: bool = True, sigma0: float | None = None
    ) -> dict[str, np.ndarray | None]:
        """See `covariance.marker_covariances`."""
        return marker_covariances(
            self.marker_xyz,
            self.BACovariance,
            self._sigma0(scale_by_sigma0, sigma0),
            scale_by_sigma0=scale_by_sigma0,
        )

    def intrinsics_covariances(
        self, *, scale_by_sigma0: bool = True, sigma0: float | None = None
    ) -> dict[int, Any]:
        """See `intrinsics.intrinsics_covariances`."""
        return intrinsics_covariances(
            self.reconstruction,
            self.BACovariance,
            self.options,
            self._sigma0(scale_by_sigma0, sigma0),
            scale_by_sigma0=scale_by_sigma0,
        )

    def residuals(self, group: str, *, apply_loss: bool = False) -> np.ndarray:
        """Whitened residuals of one constraint group, one row per block.

        These are Ceres's own residuals, so they are whitened in the units the
        problem was assembled in: `tie_points_sigma_px` times the properly
        whitened residual, since every sigma was divided by that (see
        `covariance.cov_in_tie_units`). Divide by it to read them as sigmas.

        Args:
            group: A key of `residual_blocks`.
            apply_loss: Apply the robust loss. Ceres's correction makes
                `||r_loss||^2 = rho'(s) s` for a loss with `rho'' <= 0` (Cauchy
                among them), *not* `rho(s)`: the ratio to the uncorrected
                residual is the IRLS weight, which is what `loss_weights`
                returns. See `ceres::Corrector` and Triggs et al., *Bundle
                Adjustment - A Modern Synthesis*, 1999, section 4.3.

        Returns:
            `(n_blocks, residual_dim)`, empty when the group has no blocks or
            the problem is gone. Intrinsics blocks have one row per camera
            parameter, zero-padded if the camera models differ; only the sum of
            squares of such a block has a meaning.
        """
        blocks = self.residual_blocks.get(group) or []
        if self.problem is None or not blocks:
            return np.empty((0, 0))

        def evaluate(selected: list[Any]) -> np.ndarray:
            options = pyceres.EvaluateOptions()
            options.apply_loss_function = apply_loss
            options.set_residual_blocks(selected)
            return np.asarray(self.problem.evaluate_residuals(options), dtype=float)

        if group != "intrinsics_prior":
            return evaluate(blocks).reshape(len(blocks), -1)
        rows = [evaluate([block]) for block in blocks]
        out = np.zeros((len(rows), max(map(len, rows))))
        for line, values in zip(out, rows, strict=True):
            line[: len(values)] = values
        return out

    def n_equations(self, group: str) -> int:
        """Observation equations of a constraint group, after any filtering."""
        if group == "intrinsics_prior":
            return self.n_prior_rows
        return self.residuals(group).size

    def loss_weights(self, group: str) -> np.ndarray:
        """Per-block robust weight the loss applied, `1.0` where it did nothing.

        `kappa_j = ||r_j^loss||^2 / ||r_j||^2 = rho'(s_j)`, so 1 means the block
        was taken at full weight and 0.1 means the solver kept a tenth of it.
        The distribution is the honest reading of how much of the data the
        robustifier is actually discarding.

        Args:
            group: A key of `residual_blocks`.

        Returns:
            `(n_blocks,)`, empty when the group has no blocks.
        """
        plain = self.residuals(group)
        if plain.size == 0:
            return np.empty(0)
        squared = (plain**2).sum(axis=1)
        robust = (self.residuals(group, apply_loss=True) ** 2).sum(axis=1)
        return np.where(
            squared > 0, robust / np.maximum(squared, np.finfo(float).tiny), 1.0
        )


# COLMAP main (4.3) removed gauge fixing (colmap#5021, #5136): a free network is left
# to the damping of the solver. Older versions have `BundleAdjustmentGauge`.
HAS_GAUGE_API = hasattr(pycolmap, "BundleAdjustmentGauge")


def build_config(
    reconstruction: pycolmap.Reconstruction,
    constant_intrinsics: bool = False,
    image_ids: Sequence[int] | None = None,
    gauge: Any = None,
) -> pycolmap.BundleAdjustmentConfig:
    """Build the config selecting which images, intrinsics and gauge take part.

    Args:
        reconstruction: Source of the registered images.
        constant_intrinsics: Hold every camera's intrinsics fixed.
        image_ids: Restrict to these image ids. None uses all registered ones.
        gauge: A `pycolmap.BundleAdjustmentGauge` to fix the datum, or None to
            leave the network free. A free network is determined only up to a
            7-DoF similarity, so without either a gauge or world constraints the
            normal equations are rank-deficient by 7.

    Returns:
        The populated config.
    """
    config = pycolmap.BundleAdjustmentConfig()
    if image_ids is None:
        image_ids = reconstruction.reg_image_ids()
    for image_id in image_ids:
        config.add_image(image_id)
    if constant_intrinsics:
        for camera_id in reconstruction.cameras:
            config.set_constant_cam_intrinsics(camera_id)
    if gauge is not None:
        if not HAS_GAUGE_API:
            raise RuntimeError(
                "this pycolmap has no gauge fixing (removed in COLMAP 4.3); pin poses "
                "or points with `set_constant_rig_from_world_pose` or "
                "`add_constant_point`"
            )
        config.fix_gauge(gauge)
    return config


def _solve_to_convergence(
    bundle_adjuster: Any, max_restarts: int = 3, verbose: bool = True
) -> tuple[Any, bool]:
    """Solve, re-invoking while the solver reports non-convergence.

    Each call resumes from the current parameter values, so a second attempt
    continues rather than restarting. With `function_tolerance` re-enabled this
    normally converges on the first attempt.

    Args:
        bundle_adjuster: The adjuster whose problem carries all the blocks.
        max_restarts: Maximum number of `solve()` calls, at least 1.
        verbose: Print the termination type of each attempt.

    Returns:
        `(summary, converged)` for the final attempt.
    """
    summary = None
    for attempt in range(1, max_restarts + 1):
        summary = bundle_adjuster.solve()
        converged = (
            summary.termination_type
            == pycolmap.BundleAdjustmentTerminationType.CONVERGENCE
        )
        if verbose:
            print(f"  solve {attempt}: {summary.termination_type}")
        if converged:
            return summary, True
    return summary, False


def _has_marked_control(markers: MarkerConstraints, names: set[str]) -> bool:
    """Whether any control marker is marked in one of the named images."""
    marks = markers.marks_per_marker(names)
    control = markers.xyz if markers.control_names is None else markers.control_names
    return any(marks.get(name, 0) for name in control)


def _has_fixed_points(
    reconstruction: pycolmap.Reconstruction, image_ids: set[int], min_track_length: int
) -> bool:
    """Whether the images outside the adjustment hold the datum of those inside.

    COLMAP keeps a point constant if any image outside the problem sees it. Three of
    them, seen from inside too, already fix the similarity; a gauge on top would
    freeze a camera for no reason.
    """
    n = 0
    for point in reconstruction.points3D.values():
        if point.track.length() < min_track_length:
            continue
        inside = [e.image_id in image_ids for e in point.track.elements]
        n += any(inside) and not all(inside)
        if n == 3:
            return True
    return False


def _gauge_size(gauge: Any) -> int:
    """How many parameters a gauge holds constant."""
    if gauge is None or not HAS_GAUGE_API:
        return 0
    return {
        pycolmap.BundleAdjustmentGauge.TWO_CAMS_FROM_WORLD: 7,
        pycolmap.BundleAdjustmentGauge.THREE_POINTS: 9,
    }.get(gauge, 0)


def _run_bundle_adjustment_once(
    reconstruction: pycolmap.Reconstruction,
    *,
    solver: SolverOptions | None = None,
    markers: MarkerConstraints | None = None,
    camera_poses: CameraPoseConstraints | None = None,
    intrinsics: IntrinsicsPriors | None = None,
    reference_cloud: ReferenceCloud | None = None,
    reference_options: ReferenceCloudConstraints | None = None,
    filters: FilterOptions | None = None,
    tie_points_sigma_px: float = 0.5,
    image_ids: Sequence[int] | None = None,
    covariance: bool = False,
    verbose: bool = True,
) -> BundleResult:
    """One solve, then the filters. See `run_bundle_adjustment`."""
    # `SolverOptions` is itself a `pycolmap.BundleAdjustmentOptions`, so this is
    # what gets solved - no separate translation step.
    options = solver = solver or SolverOptions()

    # Anything that ties the block to world coordinates also fixes the datum.
    # Only then is gauge fixing wrong: it would over-constrain the network. A
    # reference cloud counts, but only conditionally - on a plane-only scene it
    # leaves the horizontal datum free, so check `datum_information` rather than
    # assuming. Markers and priors count only if they act on an adjusted image:
    # check points alone tie the block to nothing. `solver.gauge` stays available
    # to force the issue either way.
    adjusted = list(reconstruction.reg_image_ids() if image_ids is None else image_ids)
    names = {reconstruction.images[i].name for i in adjusted}
    has_control = markers is not None and _has_marked_control(markers, names)
    has_priors = camera_poses is not None and any(map(camera_poses.constrains, names))
    has_fixed_points = image_ids is not None and _has_fixed_points(
        reconstruction, set(adjusted), options.min_track_length
    )
    anchored = (
        has_control or has_priors or has_fixed_points or reference_cloud is not None
    )
    gauge = solver.gauge
    if gauge is None and not anchored and HAS_GAUGE_API:
        gauge = pycolmap.BundleAdjustmentGauge.TWO_CAMS_FROM_WORLD

    config = build_config(
        reconstruction,
        constant_intrinsics=not (
            options.refine_focal_length
            or options.refine_principal_point
            or options.refine_extra_params
        ),
        image_ids=adjusted,
        gauge=gauge,
    )

    if verbose:
        print(f"tie points      : sigma {tie_points_sigma_px} px  (reference unit)")
        if markers is not None:
            print(
                f"marker image obs: sigma {markers.sigma_px} px (default) -> "
                f"{markers.sigma_px / tie_points_sigma_px:.2f} in tie units"
            )
            for name in markers.marker_sigma_px or {}:
                print(f"  marker {name:<8}: image sigma {markers.image_sigma(name)} px")
            print(
                f"marker world    : sigma {np.asarray(markers.sigma_m)} m (default) -> "
                f"{np.asarray(markers.sigma_m) / tie_points_sigma_px} in tie units"
            )
            for name in markers.marker_sigma_m or {}:
                print(f"  marker {name:<8}: sigma {markers.world_sigma(name)} m")
        if camera_poses is not None:
            print(
                f"camera positions: sigma {camera_poses.sigma_m} m (default) -> "
                f"{np.asarray(camera_poses.sigma_m) / tie_points_sigma_px} "
                "in tie units"
            )
            for name in camera_poses.image_sigma_m or {}:
                sigma = camera_poses.position_sigma(name)
                print(f"  image {name[:24]:<24}: sigma {sigma} m")
            if camera_poses.sigma_rot_deg is not None:
                sigma = camera_poses.sigma_rot_deg
                print(f"camera rotations: sigma {sigma} deg (default)")
            for name, sigma in (camera_poses.image_sigma_rot_deg or {}).items():
                print(f"  image {name[:24]:<24}: rotation sigma {sigma} deg")
        if intrinsics is not None:
            print(f"intrinsics      : sigma {intrinsics.sigmas} (default)")
            if intrinsics.sigma_equal_focal_px is not None:
                print(f"fx = fy         : sigma {intrinsics.sigma_equal_focal_px} px")
            for camera_id, own in (intrinsics.camera_sigmas or {}).items():
                print(f"  camera {camera_id:<6}: sigma {own}")
            for camera_id, own in (
                intrinsics.camera_sigma_equal_focal_px or {}
            ).items():
                print(f"  camera {camera_id:<6}: fx = fy sigma {own} px")
        print(f"gauge           : {gauge}")

    # Negative-depth points make the problem degenerate; COLMAP's own mapper
    # drops them before every global bundle.
    observation_manager = pycolmap.ObservationManager(reconstruction)
    observation_manager.filter_observations_with_negative_depth()

    # Create the adjuster ONCE and add every block to *its* problem. Building a
    # second adjuster over the same config/reconstruction yields a different
    # ceres::Problem; the blocks added below would then be orphaned and the
    # solve would silently run on tie points alone.
    bundle_adjuster = pycolmap.create_default_ceres_bundle_adjuster(
        options, config, reconstruction
    )
    problem = bundle_adjuster.problem
    n_tie_points = problem.num_residual_blocks()
    residual_blocks: dict[str, list[Any]] = {
        "marker_image": [],
        "marker_world": [],
        "camera_pose": [],
        "camera_pose_6dof": [],
        "intrinsics_prior": [],
        "reference_cloud": [],
    }
    correspondences: CorrespondenceStats | None = None

    # pyceres does not take ownership of cost functions: without this list they
    # are garbage collected while Ceres still holds the pointers. It outlives
    # this function on the returned BundleResult, which keeps `problem`
    # evaluable afterwards.
    retained: list[Any] = []
    marker_xyz: dict[str, np.ndarray] = {}
    n_prior_rows = 0

    if markers is not None:
        # COLMAP sets up (quaternion manifold, constant intrinsics) only the images
        # with tie points. A marker in any other one gives a wrong pose silently.
        marked = set(markers.observations.image_name)
        alone = [
            image.name
            for image in (reconstruction.images[i] for i in adjusted)
            if image.name in marked
            and image.has_pose
            and pose_block(problem, reconstruction, image) is None
        ]
        if alone:
            raise ValueError(
                f"images with markers but no tie points in the bundle: {alone}. "
                "Remove their marks, or use `space_resection` for their pose"
            )
        (
            marker_xyz,
            residual_blocks["marker_image"],
            residual_blocks["marker_world"],
        ) = add_marker_constraints(
            problem, reconstruction, markers, tie_points_sigma_px, retained
        )

    if camera_poses is not None:
        residual_blocks["camera_pose"], residual_blocks["camera_pose_6dof"] = (
            add_camera_pose_constraints(
                problem, reconstruction, camera_poses, tie_points_sigma_px, retained
            )
        )

    if intrinsics is not None:
        residual_blocks["intrinsics_prior"], n_prior_rows = add_intrinsics_priors(
            problem,
            reconstruction,
            intrinsics,
            options,
            tie_points_sigma_px,
            retained,
            camera_ids={reconstruction.images[i].camera_id for i in adjusted},
        )

    if reference_cloud is not None:
        residual_blocks["reference_cloud"], correspondences = (
            add_reference_cloud_constraints(
                problem,
                reconstruction,
                reference_cloud,
                reference_options or ReferenceCloudConstraints(),
                tie_points_sigma_px,
                retained,
            )
        )
        if verbose:
            print(f"  {correspondences.summary()}")

    # What really holds the block, now that the correspondences are known.
    n_datum = _gauge_size(gauge)
    held = (
        has_control
        or has_priors
        or has_fixed_points
        or bool(residual_blocks["reference_cloud"])
    )
    if n_datum == 0 and not held:
        n_datum = 7
        if reference_cloud is not None:
            warnings.warn(
                "no tie point matches the reference cloud and nothing else ties the "
                "block to the world: this solve leaves the datum free",
                stacklevel=3,
            )

    n_blocks = {"tie_points": n_tie_points} | {
        kind: len(blocks) for kind, blocks in residual_blocks.items()
    }
    expected = sum(n_blocks.values())
    assert problem.num_residual_blocks() == expected, (
        f"{problem.num_residual_blocks()} residual blocks, expected {expected} - "
        "the added constraints are not in the problem being solved"
    )
    if verbose:
        print(
            f"  problem: {expected:,} blocks = "
            + " + ".join(
                f"{n:,} {kind.replace('_', ' ')}" for kind, n in n_blocks.items() if n
            )
        )

    summary, converged = _solve_to_convergence(
        bundle_adjuster, solver.max_solve_restarts, verbose
    )
    usable = bool(summary is not None and summary.is_solution_usable())
    if verbose and not converged:
        print(f"  solution usable: {usable}")
        print(summary.brief_report() if summary is not None else "  no summary")

    ba_covariance = None
    if covariance:
        ba_covariance = estimate_covariance(reconstruction, bundle_adjuster)
        if verbose and ba_covariance is None:
            print("  covariance estimation failed (problem structure)")

    result = BundleResult(
        reconstruction=reconstruction,
        marker_xyz=marker_xyz,
        summary=summary,
        converged=converged,
        usable=usable,
        n_blocks=n_blocks,
        BACovariance=ba_covariance,
        correspondences=correspondences,
        problem=problem,
        residual_blocks=residual_blocks,
        retained=retained,
        gauge=gauge,
        options=options,
        intrinsics_priors=intrinsics,
        reference_options=reference_options,
        cloud_point_ids=(
            [] if correspondences is None else correspondences.point3D_ids.tolist()
        ),
        tie_points_sigma_px=tie_points_sigma_px,
        image_ids=adjusted,
        n_datum=n_datum,
        n_prior_rows=n_prior_rows,
    )
    if filters is not None:
        result.n_filtered = filter_reconstruction(
            reconstruction=reconstruction, filters=filters, verbose=verbose
        )
        # Filtering deletes Point3D entries, and the reference-cloud blocks hold
        # raw pointers into them. Drop the ones whose point is gone or the
        # problem would evaluate freed memory - silently, with plausible
        # numbers, which is the worst kind of wrong.
        drop_deleted_points(result)
    # The solver moves the points but leaves `Point3D.error` as it was before.
    reconstruction.update_point_3d_errors()
    return result


def run_bundle_adjustment(
    reconstruction: pycolmap.Reconstruction,
    *,
    solver: SolverOptions | None = None,
    markers: MarkerConstraints | None = None,
    camera_poses: CameraPoseConstraints | None = None,
    intrinsics: IntrinsicsPriors | None = None,
    reference_cloud: ReferenceCloud | None = None,
    reference_options: ReferenceCloudConstraints | None = None,
    filters: FilterOptions | None = None,
    max_passes: int | None = None,
    tie_points_sigma_px: float = 0.5,
    image_ids: Sequence[int] | None = None,
    covariance: bool = False,
    verbose: bool = True,
) -> BundleResult:
    """Assemble and solve a bundle adjustment with optional extra constraints.

    Every constraint is optional, so the same call covers a plain bundle, marker
    controlled georeferencing, GNSS-constrained adjustment, reference-cloud
    (LiDAR / TLS) constrained adjustment, prior information on the intrinsics, or
    any combination.

    Args:
        reconstruction: Adjusted in place.
        solver: Solver and refinement settings. None uses `SolverOptions()`.
        markers: Marker observations and world coordinates. None adds neither.
        camera_poses: Prior camera poses. None leaves the cameras free.
        intrinsics: Pseudo-observations on the camera parameters (K, distortion,
            a tied fx = fy). They only act on parameters that `solver` lets the
            bundle refine; a prior on a frozen one raises. They do not anchor the
            datum.
        reference_cloud: Georeferenced LiDAR / TLS cloud to pull the tie points
            onto. Always solved iteratively, like ICP: find the correspondences,
            solve, search again with the new coordinates. The block has to start
            within reach; `run_cloud_constrained_bundle_adjustment` checks that
            first and pre-aligns if needed.
        reference_options: Gates for the above, one or one per pass, and when to
            stop. None uses the defaults, which only matters when
            `reference_cloud` is given.
        filters: Post-solve filtering. None skips it.
        max_passes: Solve again, at most this many times, while the filters still
            remove observations or the cloud correspondences still change. None
            is 5 with a reference cloud and 1 without. A single solve + filter
            returns poses estimated *with* the points it then removed, and a
            single cloud pass uses the correspondences of the starting position.
            The loop stops by itself, usually after three or four passes.
            `covariance=True` then costs one more solve on the final points.
        tie_points_sigma_px: Assumed 1-sigma of the tie-point observations,
            pixels. All other sigmas are expressed relative to this.
        image_ids: Restrict the adjustment to these images. The points that other
            images also see stay fixed, and so hold the datum.
        covariance: Also estimate posterior covariances (see
            `estimate_covariance`; may return None).
        verbose: Print the weighting summary, block counts and progress.

    Returns:
        A `BundleResult` with the adjusted marker coordinates and diagnostics.

    Raises:
        ValueError: `max_passes` is below 1, or an image has markers but no tie
            points.
        AssertionError: If the assembled problem does not contain exactly the
            expected number of residual blocks. This catches the classic failure
            of building a second adjuster, which silently orphans every block
            added here and leaves the solve running on tie points alone.
    """
    if max_passes is None:
        max_passes = 1 if reference_cloud is None else 5
    if max_passes < 1:
        raise ValueError(f"max_passes must be at least 1, got {max_passes}")
    if filters is None and reference_cloud is None:
        max_passes = 1  # nothing to decide again
    arguments = {
        "solver": solver,
        "markers": markers,
        "camera_poses": camera_poses,
        "intrinsics": intrinsics,
        "reference_cloud": reference_cloud,
        "tie_points_sigma_px": tie_points_sigma_px,
        "image_ids": image_ids,
    }
    cloud_options = reference_options or ReferenceCloudConstraints()
    gates = cloud_options.gates

    # Correspondences are refreshed between solves, never inside one: Ceres's trust
    # region assumes a fixed cost function, so changing the residuals between
    # evaluations makes the step quality meaningless and the solver oscillates.
    removed: list[int] = []
    records: list[dict[str, Any]] = []
    history: list[dict[int, int]] = []
    cloud_settled = reference_cloud is None
    for k in range(max_passes):
        started = time.perf_counter()
        gate = gates[min(k, len(gates) - 1)]
        result = _run_bundle_adjustment_once(
            reconstruction,
            filters=filters,
            covariance=covariance and max_passes == 1,
            verbose=verbose and k == 0,
            reference_options=replace(cloud_options, max_dist=gate),
            **arguments,
        )
        removed.append(result.n_filtered)
        if result.correspondences is not None:
            stats = result.correspondences
            targets = dict(
                zip(
                    stats.point3D_ids.tolist(),
                    stats.reference_ids.tolist(),
                    strict=True,
                )
            )
            changed = [_changed(targets, previous) for previous in history[-2:]]
            history.append(targets)
            record = _pass_record(k, gate, result, changed[-1] if changed else 1.0)
            record["seconds"] = time.perf_counter() - started
            records.append(record)
            # Never stop while the gate is still being tightened: correspondences
            # settling at a coarse gate say nothing about the fine one. Matching the
            # pass before last counts too: points at the edge of the gate can enter
            # and leave it forever, in a cycle of two.
            cloud_settled = k >= len(gates) - 1 and any(
                fraction < cloud_options.min_changed_fraction for fraction in changed
            )
        if verbose and max_passes > 1:
            print(_pass_line(k, result, records, filters is not None))
        if cloud_settled and result.n_filtered == 0:
            break

    if max_passes > 1 and not cloud_settled:
        warnings.warn(
            f"the cloud correspondences were still changing after {max_passes} passes "
            f"({records[-1]['changed_fraction']:.1%} in the last): raise max_passes",
            stacklevel=2,
        )
    if covariance and max_passes > 1:
        # The covariance belongs to the problem that was solved, so it is taken
        # on a last solve of the final points; they are already converged.
        result = _run_bundle_adjustment_once(
            reconstruction,
            filters=None,
            covariance=True,
            verbose=False,
            reference_options=replace(cloud_options, max_dist=gates[-1]),
            **arguments,
        )
    if max_passes > 1 and filters is not None:
        result.n_filtered = sum(removed)
        result.filter_passes = removed
    result.passes = records
    return result


def _changed(targets: dict[int, int], previous: dict[int, int]) -> float:
    """Fraction of the points whose cloud patch differs between two passes.

    Comparing the assignment is a sharper convergence test than the cost, which
    keeps drifting long after it has settled. A point that entered or left the set
    counts too.
    """
    involved = targets.keys() | previous.keys()
    changed = sum(targets.get(pid) != previous.get(pid) for pid in involved)
    return changed / max(len(involved), 1)


def _pass_record(
    k: int, gate: float, result: BundleResult, changed: float
) -> dict[str, Any]:
    """What a pass with a reference cloud did, see `BundleResult.passes`."""
    # To the local plane, not to the nearest sample: the sample distance has a floor
    # of half the point spacing, so it would hide whether the block is converging.
    distances = result.correspondences.surface_distances
    return {
        "pass": k,
        "max_dist": gate,
        "n_used": result.correspondences.n_used,
        "changed_fraction": changed,
        "median_surface_distance": (
            float(np.median(distances)) if len(distances) else float("nan")
        ),
        "converged": result.converged,
    }


def _pass_line(
    k: int, result: BundleResult, records: list[dict[str, Any]], filtered: bool
) -> str:
    """One line of progress for `verbose`."""
    parts = []
    if filtered:
        parts.append(f"filters removed {result.n_filtered:,} observations")
    if records:
        last = records[-1]
        parts.append(
            f"{last['n_used']:,} points on the cloud at a {last['max_dist']:g} m gate, "
            f"{last['changed_fraction']:.1%} correspondences changed"
        )
    return f"  pass {k + 1}: " + "; ".join(parts)
