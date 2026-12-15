# Intrinsics priors: usage

Theory: [priors on the intrinsics](../intrinsics_priors.md).

```python
from pycolmap_ba import IntrinsicsPriors, SolverOptions, run_bundle_adjustment

priors = IntrinsicsPriors.from_reconstruction(
    rec,                              # the calibration, before the first bundle
    sigmas={"fx": 40.0, "fy": 40.0},  # px, by camera.params_info name
    sigma_equal_focal_px=1e-3,        # fx = fy
)
result = run_bundle_adjustment(
    rec, solver=SolverOptions(refine_focal_length=True), intrinsics=priors
)
```

- Names are the camera model's own (`fx fy cx cy k1 ...`, or `f`). A name no camera
  has raises.
- `camera_sigmas={camera_id: {...}}` and `camera_sigma_equal_focal_px={camera_id: ...}`
  override the defaults for one camera. With a `Project`, each `Sensor` carries them
  ([project](../project.md)).
- A prior on a parameter the solver does not refine raises: `fx`, `fy` and the tie need
  `refine_focal_length=True`, `cx`, `cy` need `refine_principal_point=True`,
  distortion needs `refine_extra_params=True`. The tie is skipped for single-focal
  models.

Reading the result:

- `result.n_blocks["intrinsics_prior"]`: one block, one residual, per row.
- `block_report(rec, result)`: prior, estimate, difference in sigmas, and posterior
  next to prior sigma, per row.
- `result.intrinsics_covariances()`: posterior covariance of each camera over its free
  parameters (a DataFrame by `params_info` name), marginal.

`variance_factor`, and so the report's sigma0, needs pycolmap >= 4.3.
