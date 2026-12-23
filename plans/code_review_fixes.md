# pycolmap_ba review: fixes on COLMAP 4.2, simplification, later upgrade to 4.3

## Context

Full review of `/home/francesco/dev/pycolmap_ba` (all of `src/`, at commit 11856ee) for
bugs, redundancy and compatibility with newer pycolmap / pyceres. The solve itself is
sound: weighting, pose-prior frames, similarity and covariance propagation check out.
The bugs are in what is **reported** about a solve, in partial or unusual inputs, and in
pre-alignment. Items marked **[R]** were reproduced on synthetic data; **[C]** come from
reading the code only.

Status: **implemented**, on COLMAP 4.2; see the additions and the to-do at the end.
Commits are left to you; phases are independent and each leaves the tests green.

## Compatibility findings (pycolmap / pyceres)

| Combination | Result |
|---|---|
| pycolmap 4.2.0 + pyceres 2.6 (current `.venv`) | 81 pass, 1 skipped. The skip hides bug 1 |
| 4.2.0.dev0 (the version in `uv.lock`) and 4.2.1 (Docker), + 2.6 | 1 failure: `test_one_pass_leaves_points_...` expects the filter to remove something, and the synthetic block gives 0 |
| 4.3.0.dev0 wheel (Sept 1) + 2.6 | 82 pass |
| 4.3 native `pycolmap.pyceres`, no `pyceres` installed | **Cannot work** |
| COLMAP main (checkout of 21 Dec) | Read, not run: there is no build of it here |

- **The native module does not replace pyceres.** Both in the wheel and on main it only
  has `SolverOptions`, `SolverSummary`, `IterationSummary` and enums. There is no
  `Problem`, `CostFunction`, `CauchyLoss`, `EvaluateOptions` or `factors.NormalPrior`,
  which this package needs. Without pyceres, `adjuster.problem` and
  `pycolmap.cost_functions` raise `TypeError`. COLMAP's own example says "The minimal
  bindings in pycolmap aren't sufficient". So pyceres stays a dependency.
- Main builds with pybind11 3.1, so it needs pyceres built from its main, as
  `PYCERES_REF` in the Dockerfile already does.
- New on main: `create_default_ceres_bundle_adjuster` takes optional `priors` (our call
  still fits). With `pose_prior.use_position=True` the problem is in a normalised frame,
  and our metric blocks would be silently wrong. It is off by default, but reachable
  through `SolverOptions(extra=...)`.

## Phase 1: wrong results (do first)

1. **[R] `variance_factor()` always raises on pycolmap < 4.3.** It calls
   `img_from_cam(points, True)`, a 4.3-only signature. This breaks `block_report`, every
   `*_covariances` method, `filter_points_by_covariance` and `project.export(result=...)`.
   Fix in `core/covariance.py`: call `img_from_cam(points)` and set points with `z <= 0`
   to NaN, which works on all versions. Remove the skip in `tests/test_intrinsics.py`.
2. **[R] A check point with no usable marks is reported with error 0.00 cm, "TRUE
   ACCURACY"**: it keeps its survey coordinate. (`core/gcp.py`.) Fix: `marker_xyz` only
   holds markers that are determined: any control point, or a check point with marks in
   two or more adjusted images. Warn with the names left out. This also corrects the
   count of unknowns (966 instead of 963 in the test).
3. **[R] Redundancy and sigma0 are miscounted** (`core/covariance.py`):
   - 6-DoF pose priors count as 3 equations (24 counted, 48 real);
   - after filtering, deleted cloud blocks still count (300 instead of 253);
   - with `image_ids`, every image, point and camera counts (2400 observations, 1200 real);
   - a free network without gauge fixing (always the case on main) misses the 7 datum
     equations.

   Fix: count equations from the size of the evaluated residuals, not from fixed
   dimensions. Store `image_ids` and the datum state on `BundleResult`.
4. **[R] `residuals("camera_pose")` raises when position and 6-DoF priors are mixed**, a
   documented use; for some mixes the reshape could succeed with wrong rows. Fix: a
   separate `camera_pose_6dof` group.
5. **[R] Pose priors move images outside the adjustment.** With `image_ids`, the 4
   excluded images moved 1.73 m, each onto its prior. Fix: skip images that are not in the
   problem, using the `has_parameter_block` test that markers already have; share one
   helper. Also reject position priors on non-reference rig cameras **[C]**.
6. **[R] No gauge and no datum**, silently, when all markers are check points or no tie
   point matches the cloud. Fix: `anchored` requires a real control point or prior; warn
   if the cloud contributes no block and nothing else anchors the network.
7. **[R] Pre-alignment throws away a good start.** It always moves the block centroid onto
   the cloud centroid. With a block covering 1/4 of the cloud, an already aligned block
   ended 165 m off; starting ICP from the current pose gave 0.07 m. The guard then rolls
   back and raises, so a recoverable block is refused. Fix in `utils/prealign.py`: run ICP
   from both starts and keep the one with the higher fitness at a common threshold.
8. **[R] Blank or textual `check` cells in the marker csv become `True`** ("no" too), so
   control points silently become check points. Fix in `project.py`: parse true/false,
   yes/no and 1/0; blank is control; anything else raises. Read names as text, since `01`
   currently becomes `1`.
9. **[R] `export` rounds geographic coordinates to 4 decimals of a degree**: 6 m error in
   the test. Fix: 9 decimals for lon/lat, 4 for metres.
10. **[R] `Point3D.error` is stale after a solve without filters** (16.4 px reported, 1.1
    real), and it feeds `block_report` and the PLY. Fix: call
    `reconstruction.update_point_3d_errors()` after the solve.
11. **[C] The datum section ignores `residual="point_to_plane"`** and always uses GICP
    covariances, so it can overstate observability. Fix: keep `reference_options` on the
    result.
12. **[R] Smaller failures:**
    - `filter_points_by_covariance` raises after a filtered cloud bundle (blocks pruned
      twice against the original ids): prune ids and blocks together;
    - `filter_reconstruction(observation_manager)` raises while printing;
    - `triangulate_points` raises when a blunder puts a point behind a camera: skip it;
    - `save_points_as_ply` writes float32 (4 cm error in UTM): use float64;
    - `VarianceFactor.ratio` assumes 0.5 px unless told otherwise (1.99 instead of 1.0
      for a 1 px bundle): store `tie_points_sigma_px` on the result and default to it.

## Phase 2: pin to COLMAP 4.2

4.3 is unreleased and still moving: the Sept wheel has the gauge API, main has removed it.
Its matching pyceres (2.7) is not on PyPI either. So support 4.2 only, for now.

- `pyproject.toml`: `pycolmap>=4.2.0,<4.3` and `pyceres>=2.6,<2.7`; refresh `uv.lock`.
  Today's `>=4.2.0.dev0` names a pre-release, which lets uv pick `4.3.0.dev0`. The new
  range excludes it, and the 4.2 dev builds too.
- The pin does not act in Docker, where pycolmap is built from the base image and the
  package is installed with `--no-deps`. The default image is 4.2.1, so it is fine. Mark
  `COLMAP_REF` / `PYCERES_REF` builds of main as experimental in `docs/docker.md` and
  `.env.example`.
- Keep the existing `HAS_GAUGE_API` check: it is small, works, and the upgrade needs it.
  Add no other 4.3 code.
- Make the fragile filter test deterministic by adding explicit outliers: it fails on
  4.2.1, which the pin allows.

## Phase 3: architecture and duplication

- **The core imports `utils`, which `CLAUDE.md` forbids** (`core/bundle.py:68`,
  `core/ref_cloud_iter_bundle.py:22`). The test does not check for it.
  - Move `utils/filtering.py` to `core/filtering.py`; it needs only pycolmap and the core.
  - Remove `core/ref_cloud_iter_bundle.py`; see "Cloud bundle" below.
  - Top-level imports do not change; `utils` keeps re-exporting the filter names.
  - Extend `tests/test_core_independence.py` to check the import statements of `core/`.
- Merge duplicates:
  - `_sparse_xyz` (prealign) with `sparse_xyz` (compatibility); `residual_rms` should use
    `cloud.nearest` instead of building a new index each time;
  - sigma validation in `gcp.py`, `camera_pose.py` and `intrinsics.py`: one helper;
  - the Cauchy-loss construction, repeated three times: one helper;
  - the five covariance wrappers on `BundleResult`: one shared sigma0 lookup, skipped when
    there is no covariance or no scaling.
- Remove dead or redundant code:
  - the block dilation in `_footprint_overlap` (**[R]** same mask without it). Size the
    grid on the cloud only, so stray points cannot make it huge;
  - the unused reference normals in `prealign`;
  - `marker_uv_to_table` (alias of `marks_table`) and `_IMAGE_COORD_COLUMNS`;
  - `_solve_to_convergence` from the public `__all__`, and the unused `n_points` argument.
- `ReferenceCloud.covariances(idx)` computes sigmas for the whole cloud, then selects:
  select first.
- `max_solve_restarts` counts total solves, and 0 solves nothing: validate and document.

### Cloud bundle: always iterative, one module fewer

A single pass is one ICP step: it uses the correspondences of the *starting* position.
Measured on a curved surface with exact data (point RMSE, 1e-3 units; passes run):

| Start offset | 1 pass | 2 | 3 | until settled (4) |
|---|---|---|---|---|
| 0.02, 0.5 deg | 0.28 | 0.28 | 0.28 | 0.28 |
| 0.05, 1 deg | 2.73 | 0.27 | 0.28 | 0.28 |
| 0.10, 2 deg | 9.92 | 0.22 | 0.28 | 0.28 |

One pass is enough only if the block is already aligned, and then iterating costs one
extra solve to confirm it. Yet `run_bundle_adjustment(reference_cloud=...)` does a single
pass today, without saying so in the result.

`ref_cloud.py` and `ref_cloud_iter_bundle.py` should not be merged as they are: `bundle`
imports the first and the second imports `bundle`, so one file would import in a circle.
The second file holds two unrelated things; split them and it disappears:

1. **The loop goes into `run_bundle_adjustment`** (`core/bundle.py`), so a cloud is always
   iterated. It joins the solve + filter loop already there: solve, filter, search again,
   and stop when the correspondences have settled at the final gate *and* the filters
   remove nothing. This also ends the clash between the two `max_passes`. Default:
   5 passes with a cloud, 1 without, as now. `max_passes=1` stays available for tests and
   diagnosis. Warn if the cap is reached before the correspondences settle.
2. **The gate schedule goes into `ReferenceCloudConstraints`**: `max_dist` takes one value
   or a sequence, next to `min_changed_fraction`. All cloud settings are then in one place.
3. **The guard (check, pre-align, roll back) and `CloudAlignmentError` go to
   `utils/prealign.py`**. `run_cloud_constrained_bundle_adjustment` keeps its name and
   top-level import, as a thin function: guard, then `run_bundle_adjustment`. It accepts
   `max_dist_schedule` as before.
4. The covariance is estimated once, on the final points, not on every pass.

Result: `core/ref_cloud.py` (data, residuals, observability), the loop in
`core/bundle.py`, and the open3d registration in `utils/prealign.py`.
Only `core.run_cloud_constrained_bundle_adjustment` goes away; `sandbox/run_cloud_ba.py`
uses it and needs a one-line change.

## Phase 4: documentation

Fix stale text: the `geo` / `plot` extras (now regular dependencies), `constraints.py`,
`cloud` / `cloud_bundle` module names, `sandbox/examples/check_covariance.py` (gone),
"bit-identical" rollback (it is numerical), the "blob goes fully slack" claim, "three
questions" (two) in `report.py`, and the finished plan still marked in progress.

## Later: upgrade to COLMAP 4.3 (separate plan)

Write as `plans/colmap_4_3_upgrade.md`, status "waiting for the release". Start when
COLMAP 4.3 **and** a pyceres built with the same pybind11 are both on PyPI. Contents:

- the compatibility findings above, checked again on the release;
- pyceres: native module or separate package, depending on what the release binds
  (`Problem`, `CostFunction`, losses, `EvaluateOptions`, `NormalPrior`);
- no gauge fixing: solver and covariance of a free network, and the datum count;
- refuse or support `normalized_from_metric`, and assess COLMAP's native position priors
  against `CameraPoseConstraints`;
- drop 4.2 and `HAS_GAUGE_API`, move the pins, rebuild the Docker image.

## Not included

- `plans/core_inputs.md` (plain objects as inputs): a larger, breaking change. Phase 3
  only shares the validator, which that plan also needs.
- Replacing open3d with scipy for nearest neighbours: possible, but needs timing first.

## Files

Mainly `core/{bundle,covariance,gcp,camera_pose,ref_cloud}.py` (and
`core/ref_cloud_iter_bundle.py`, removed), `utils/{prealign,
compatibility,filtering,io,report}.py`, `project.py`, `geometry.py`, `pyproject.toml`.

## Verification

- One short regression test per Phase 1 item, using `tests/synthetic.py`. Strongest check:
  without filters, observations counted equal `n_blocks["tie_points"]`, with and without
  `image_ids`; and with correct sigmas on noisy data, `ratio` is about 1.
- Cloud loop: a new test with a curved surface, where `run_bundle_adjustment` with a cloud
  must reach the settled error and `max_passes=1` must not. Existing cloud tests
  (`test_reference_cloud.py`, `test_combined.py`) must give the same results.
- Full suite on pycolmap 4.2.0 and 4.2.1 with no skips; `ruff check` on the
  files changed (it reports one long line today, in `filtering.py`).
- `uv lock` resolves to pycolmap 4.2.x and pyceres 2.6; default Docker image builds and passes.
- Rerun the stereosfm georeferencing notebook. Coordinates should not move; sigma0,
  redundancy and posterior sigmas may, where items 1, 3 or 12 apply.

## Decisions taken, change them if you disagree

1. Check points with fewer than two marks are dropped with a warning, not an error.
2. The cloud loop is part of `run_bundle_adjustment`; pre-alignment stays outside the core,
   because it needs open3d.
3. Only COLMAP 4.2 is supported until 4.3 is released; the upgrade is a plan of its own.

## Added while implementing

Found by running the features on real blocks ([benchmark](enrich_benchmark.md)):

- **`IntrinsicsPriors` hung forever on blocks above 50,000 residuals.** Its cost function
  was in Python: `solve()` holds the GIL and COLMAP's threads wait for it. Now one C++
  `NormalPrior` per camera.
- **`rotation_error_deg` hid small angles**: the arccos of the trace turned 0.018 deg into 0
  with matrices rounded to 1e-6. Now atan2.
- The cloud loop could cycle between two states without settling: detected.
- `THREE_POINTS` fixes 9 parameters, not 7; points cut by `image_ids` are constant.
- `image_ids` no longer fixes the gauge when the points shared with the excluded images,
  which COLMAP holds constant, already hold the datum.
- Unknown `control_names` and incomplete `sigma_x, sigma_y, sigma_z` in a csv raise.

## To do

- [x] Build the default Docker image (COLMAP 4.2.1): built on the GPU workstation; 111 tests
  and `docker/smoke_test.py` pass on CPU and GPU.
- [x] Rerun the stereosfm georeferencing notebook on pycolmap 4.2: same results as the code
  before the review, to 1e-9 m.
- [x] Full [ENRICH benchmark](enrich_benchmark.md), run on the GPU workstation.
