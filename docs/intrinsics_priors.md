# Pseudo-observations on the intrinsics

`run_bundle_adjustment(..., intrinsics=IntrinsicsPriors(...))` adds prior
information on the camera parameters to the same Ceres problem as the tie
points, markers and pose priors. It replaces fixing the intrinsics completely
(`refine_focal_length=False`) and outer loops that search for a focal scale.

## Model

Each prior is an extra observation equation, weighted like every other block
(`gcp_bundle_adjustment.md` §4): the residual is `(a . x - b) * s / sigma`, with
`s = tie_points_sigma_px`.

| Observation | Equation | Use |
|---|---|---|
| a parameter | `p = p0`, sigma | focal, principal point, distortion close to a calibration |
| square pixels | `fx - fy = 0`, `sigma_equal_focal_px` | fx and fy cannot diverge |

The prior values `p0` are a **snapshot** of the calibration
(`IntrinsicsPriors.from_reconstruction` copies them). If they followed the live
camera, the prior would chase the estimate in multi-pass runs.

`fx = fy` is a soft constraint. About `1e-3` px is plenty: a leftover `fx - fy` of
that size moves a projection by `1e-3 / f * |u - cx|`, a few `1e-4` px. Much
smaller sigmas make the penalty swamp what the tie points say about the focal
length and lose it to round-off.

## Use

```python
from pycolmap_ba import IntrinsicsPriors, SolverOptions, run_bundle_adjustment

priors = IntrinsicsPriors.from_reconstruction(
    rec,  # the calibration, before the first bundle
    sigmas={"fx": 40.0, "fy": 40.0},  # px, by camera.params_info name
    sigma_equal_focal_px=1e-3,  # fx = fy
)
result = run_bundle_adjustment(
    rec, solver=SolverOptions(refine_focal_length=True), intrinsics=priors
)
```

- Sigma names are the camera model's own (`fx fy cx cy k1 ...`, or `f` for
  single-focal models). A name no camera has raises.
- A prior only acts on a parameter the solver may refine. A prior on a frozen
  parameter raises, rather than being a silent no-op: `fx`, `fy` and the tie need
  `refine_focal_length=True`, `cx`, `cy` need `refine_principal_point=True`,
  distortion needs `refine_extra_params=True`.
- The tie is skipped for models with one focal length.
- The priors do not anchor the datum.

## Reading the result

- `result.n_blocks["intrinsics_prior"]`: one block per observation row, each with
  one residual, so each block is one equation in the redundancy.
- `block_report(rec, result)` prints, per row, the prior, the estimate, the
  difference in sigmas and the posterior sigma next to the prior sigma. A
  posterior near the prior sigma means the prior decided the parameter; well below
  it, the data did. That separates "learned the focal length" from "kept the
  calibration".
- `result.intrinsics_covariances()`: posterior covariance of each camera over its
  *free* parameters (a DataFrame named by `params_info`; COLMAP returns it in the
  tangent space of the subset it refines). Marginal, like the marker covariances.

## Implementation notes

- pyceres exposes Ceres's `NormalPrior` only over a whole parameter block with an
  invertible covariance, so parameters without a prior would need filler rows,
  and these would make the information matrix ill-conditioned next to the tiny
  `fx - fy` sigma. A one-row linear `pyceres.CostFunction` is exact instead. It
  runs in Python, but there are a handful of rows per camera.
- The residual block is over `camera.params`, COLMAP's own parameter block, so the
  manifold COLMAP sets to freeze the non-refined intrinsics applies to it too.
  Cameras without an observation in the problem (no parameter block yet) get no
  rows.

## Limits

- One `sigmas` dictionary for all cameras. For lenses with very different focal
  lengths a relative sigma would be more natural; per-camera sigmas can be added
  if needed.
- `variance_factor`, and so `block_report`'s sigma0, uses
  `Camera.img_from_cam(points, check_cheirality)`, which needs pycolmap >= 4.3.
