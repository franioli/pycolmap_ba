# Implementation notes

How the theory maps onto COLMAP, pyceres and this package. The theory is in
[GCP bundle adjustment](../gcp_bundle_adjustment.md),
[intrinsics priors](../intrinsics_priors.md),
[reference cloud](../reference_cloud_bundle_adjustment.md) and
[posterior covariance](../posterior_covariance.md).

## One Ceres problem, weighted in tie units

- COLMAP's default bundle adjuster adds the tie points **unweighted** (an implicit
  1 px sigma); rebuilding them in Python would be too slow. Every other block is
  whitened in tie units ([theory §4](../gcp_bundle_adjustment.md#4-weighting-against-a-unit-weight-block)):
  `core.cov_in_tie_units(sigma, tie_points_sigma_px, n)`, and `covs_in_tie_units` for
  full covariances.
- The extra blocks go into COLMAP's own problem. `camera.params`,
  `frames[id].rig_from_world.params` and `Point3D.xyz` are live views of COLMAP's
  memory, so they are its parameter blocks, with its manifolds. For a single-camera
  rig `cam_from_world == rig_from_world`.
- **Markers** ([`core/gcp.py`](../../src/pycolmap_ba/core/gcp.py)): each marker is a
  3-vector block owned by the package, with a `ReprojErrorCost(model, Σ_mark, uv)` per
  mark over `[marker, rig_from_world, camera]` (Cauchy loss) and, for control markers,
  a `NormalPrior(surveyed, Σ_gcp)` (quadratic).
- **Assembly, gauge, solve, filtering:** `run_bundle_adjustment`
  ([`core/bundle.py`](../../src/pycolmap_ba/core/bundle.py)). Use one adjuster: a
  second one over the same config orphans the added blocks, and the solve silently
  runs on tie points alone. An assertion on the residual-block count guards it.

## Versions

COLMAP 4.2 with pyceres 2.6 is supported; `pyproject.toml` pins both. COLMAP 4.3 is not
released yet: [upgrade plan](../../plans/colmap_4_3_upgrade.md).

## Redundancy

`variance_factor` counts what Ceres solved: the adjusted images only, the rows of each
constraint group, and no unknown for the points COLMAP holds constant because an image
outside `image_ids` also sees them. `BundleResult.n_datum` is what the gauge fixes (7, or
9 with `THREE_POINTS`), or 7 for a free network without a gauge. The tests compare the
count with Ceres's own.

## Pitfalls

| Pitfall | Detail |
|---|---|
| pyceres does not own cost functions | keep every cost object in a list (`retained`), or the solver reads freed memory |
| Python cost functions deadlock | `solve()` holds the GIL while Ceres's threads wait for it. COLMAP uses threads from 50,000 residuals, so small tests pass and real blocks hang. Use C++ factors (`pyceres.factors.NormalPrior`) |
| spurious `NO_CONVERGENCE` | COLMAP sets `function_tolerance` and `parameter_tolerance` to 0, leaving only `gradient_tolerance`; every solve hits the iteration cap. Set `function_tolerance=1e-8` (measured: 4.8 s `NO_CONVERGENCE` → 0.4 s `CONVERGENCE`) |
| axis conventions | Blender cameras look down −Z with +Y up, COLMAP down +Z with +Y down: $R_{cw}=\operatorname{diag}(1,-1,-1)R_{wc}^\top$ |
| keypoint frame | COLMAP stores keypoints at full resolution after downsampling, so full-resolution marks are compatible |

## Intrinsics priors ([`core/intrinsics.py`](../../src/pycolmap_ba/core/intrinsics.py))

- One C++ `NormalPrior` per camera, over its whole parameter vector: its information
  matrix sums the rows. Directions no row observes get a filler sigma of 1e4, not
  counted in the redundancy (`BundleResult.n_equations`). With the 1e-3 px `fx - fy`
  tie the block costs the same as the exact rows to better than 2 %.
- The block is `camera.params`, so COLMAP's manifold that freezes non-refined
  parameters applies. Cameras without a block in the problem get no rows.

## Reference cloud ([`core/ref_cloud.py`](../../src/pycolmap_ba/core/ref_cloud.py))

- The GICP residual is `pyceres.factors.NormalPrior(mean, cov)`, in C++: it evaluates
  $\operatorname{chol}(\Sigma^{-1})^\top(x-\mu)$. Check: a point 0.10 m off a plane
  with $\sigma_n=0.02$, $\sigma_t=10$ and an in-plane offset gives $0.5|r|^2=12.5037$
  against 12.5 point-to-plane.
- `ReferenceCloudConstraints(residual="point_to_plane")` is the same `NormalPrior`
  with $\Sigma=V\operatorname{diag}(\sigma_{\min}^2,\sigma_{\text{slack}}^2,
  \sigma_{\text{slack}}^2)V^\top$. A true 1-D residual has no C++ factor in pyceres
  (`NormalPrior` needs a square, invertible covariance), and a Python cost function
  would serialise the solve; the rank-3 form leaks $(\sigma_{\min}/\sigma_{\text{slack}})^2$
  tangentially. `ReferenceCloud.covariances(idx, residual)` gives the matching
  covariances for `datum_information`.
- The blocks are bound to `Point3D.xyz`; nothing is added to the reconstruction.
- `run_bundle_adjustment(reference_cloud=...)` always iterates, with a fresh adjuster
  per pass; the same loop repeats the filters. `run_cloud_constrained_bundle_adjustment`
  ([`utils/prealign.py`](../../src/pycolmap_ba/utils/prealign.py)) first checks that the
  block is within reach, and pre-aligns it if not. `CorrespondenceStats` carries both distances; `summary()` leads with the
  plane distance. `datum_information` measures the datum observability.
- Gates: `ReferenceCloudConstraints` (`max_dist`, `max_roughness`, `min_track_length`,
  `min_neighbors`, `robust_loss_scale`, `residual`). `ReferenceCloud.planarity()` is for
  inspection only.
- Tests: [`tests/test_reference_cloud.py`](../../tests/test_reference_cloud.py) (datum
  recovery for both residuals, elongated patch, flat cloud leaving the horizontal datum
  free, roughness gate).

## Posterior covariance ([`core/covariance.py`](../../src/pycolmap_ba/core/covariance.py))

- `estimate_covariance` wraps `pycolmap.estimate_ba_covariance_from_problem`.
  `pycolmap.BACovariance` is the cofactor $Q$ for a 1 px tie sigma: it holds no
  residual, sigma or redundancy. `variance_factor()` gives $\hat\sigma_0$, and every
  `*_covariances()` multiplies by $\hat\sigma_0^2$ unless `scale_by_sigma0=False`.
- $\hat\sigma_0$: COLMAP never returns the tie-point block ids, and `Point3D.error` is a
  mean (and stale unless a filter ran). `_tie_point_residual_sum_sq` reprojects every
  observation instead. Measured ratio to the mean-based sum: 1.267 (predicted
  $4/\pi=1.273$).
- Camera centres: `camera_pose_covariances` is the tangent covariance of
  `rig_from_world` in `ProductManifold(EigenQuaternionManifold, Euclidean)`, order
  `[rotation, translation]`. The half-angle convention (factor 2) was checked against
  the Jacobian Ceres reports, and the propagation by Monte Carlo (30k samples, 1.5 %
  agreement). Images whose pose block is not a free 6×6 (gauge-fixed) get `None`.
- `point_covariances` reads `get_point_cov` (conditional), `marker_covariances` reads
  `get_other_params_cov` (marginal); the report labels them.

| Pitfall | Detail |
|---|---|
| raw `BACovariance` read as metres | always scale by $\hat\sigma_0^2$ (the default) |
| `get_other_params_cov` is a pointer lookup | pass the live float64 C-contiguous block (`result.marker_xyz[name]`); a copy returns `None`. `marker_covariances` checks this |
| deleting points after the estimate | blocks that referenced them point to freed memory; filtering prunes through `core.filtering.drop_deleted_points` |
| `SolverOptions.min_track_length` | excluded points keep their coordinates and get `None` covariance, treated as kept |

Validation: the derivations were checked with a script no longer in the repository
($\sigma_{\text{tie}}$ invariance, textbook scalar, Monte Carlo propagation, Jensen
bias, prior tightening). They are not automated. The tests cover the tie-unit
weighting (`tests/test_markers.py`), the prior rows in the redundancy
(`tests/test_intrinsics.py`) and the estimate after filtering
(`tests/test_filter_passes.py`).

COLMAP sources: `src/colmap/estimators/covariance.{h,cc}`,
`src/colmap/estimators/bundle_adjustment_ceres.cc` (manifolds, gauge, tolerances).
