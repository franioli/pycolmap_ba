# Plan: plain objects instead of tables and parallel dicts in the core

Status: **plan, not implemented.** Written to be picked up later; nothing here is in the code yet.

## Goal

Make the inputs of the core library homogeneous and clear: one small data-only object
per marker, image and camera, instead of tables and several dicts that describe the same
record and must be kept in sync by name. The core stays independent of every layer on
top of it (see `CLAUDE.md`): it works on plain data and is based on pycolmap.

## Today

| Input | Shape now |
|---|---|
| `MarkerConstraints` | A marks DataFrame, an `xyz` dict, a control-name list, and two per-marker sigma dicts, all keyed by marker name |
| `CameraPoseConstraints` | `positions`, `cam_from_world`, `image_sigma_m`, `image_sigma_rot_deg`: four dicts keyed by image name |
| `IntrinsicsPriors` | `values`, `camera_sigmas`, `camera_sigma_equal_focal_px`, keyed by camera id |
| `triangulate_points`, `assess_alignment`, the plots, `block_report` | The same marks DataFrame (`marks_table` converts markers to it) |
| `GroundTruth` | `camera_xyz`, `marker_xyz`, `control_names`, `check_names`: parallel again |

The project layer (`project.py`) already has the one-object-per-record form
(`Marker`, `Image`, `Sensor`), and `build_*` translates it into the table and dicts above.

## Target

Three data-only dataclasses in the core, validated on construction, used everywhere:

```python
Marker(name, xyz, uv, check, sigma_xyz, sigma_uv)
Image(name, xyz, sigma_xyz, rotation, sigma_rot_deg, sensor)
Sensor(name, sigmas, sigma_equal_focal_px, camera_id=None, values=None)

MarkerConstraints(markers, sigma_m=..., sigma_px=..., robust_loss_scale=...)   # defaults only
CameraPoseConstraints(images, sigma_m=..., sigma_rot_deg=..., robust_loss_scale=...)
IntrinsicsPriors(sensors, sigmas=..., sigma_equal_focal_px=...)
triangulate_points(reconstruction, markers)
assess_alignment(reconstruction, images, markers)
plot_markers(markers, ...)      block_report(marker_observations=markers)
GroundTruth(images=..., markers=...)
```

The constraint objects keep only solver-level settings: the defaults, the robust loss and
the weighting convention. Accuracies are 1-sigma standard deviations in native units.

## Dataclasses to merge or remove

| Today | Fate | Why |
|---|---|---|
| `Marker` (project) and the marker data in `MarkerConstraints` | **Merge** into one `Marker` in the core; `MarkerConstraints` keeps the list and the defaults | Same record |
| `Image` (project) and the data in `CameraPoseConstraints` | **Merge** into one `Image` in the core | Same record |
| `Sensor` (project) and a would-be core `CameraPrior` | **Merge** into one `Sensor`. `build_intrinsics_priors` returns copies with `camera_id` and `values` filled in from the reconstruction | The only difference was a name and a camera id |
| `GroundTruth` fields `camera_xyz`, `marker_xyz`, `control_names`, `check_names` | **Reuse** `Image` and `Marker`; control and check come from `Marker.check`. Keep the genuinely different extras (`focal_px`, reference reconstruction, cloud) | Same data again |
| `Image.rotation` and `CameraPoseConstraints.cam_from_world` (`Rigid3d`) | **One form**: the quaternion on `Image`; the core derives the `Rigid3d` (translation from the position) | The project builds a `Rigid3d` only for the core to unpack it |
| Sigma validation in `gcp.py`, `camera_pose.py`, `intrinsics.py` and the project's `_sigma` | **One** `Sigma` type and one validator in `core/types.py` | Same rule, repeated |
| `BundleResult.marker_xyz` (dict) | *Optional, later:* `result.markers`, a list of `Marker` with the adjusted coordinates | Output in the same form as the input |

Kept separate on purpose: `ReferenceCloud` and `ReferenceCloudConstraints` (data with
precomputed statistics vs gating settings), the option classes (`SolverOptions`,
`FilterOptions`, ...), and the thin constraint wrappers, which `run_bundle_adjustment`
needs one of per constraint kind. `Sensor` as a name-and-link concept lives with the
project, but the class is shared.

Net effect: the classes that describe a marker, an image or a camera drop from about ten
to three, and the parallel dicts, the DataFrame boundary, the `marks_table` helper and
the "named in one dict but not the other" checks disappear. `build_marker_constraints`
and `build_camera_pose_constraints` shrink to converting the frame and merging defaults.

## Frame

The project holds coordinates in the project CRS; the solver needs the bundle frame. One
`Marker` class carries either: the field documents the frame, and the `build_*` functions
return converted copies (`dataclasses.replace`). Mixing them up is the risk of this
design, so every function that takes these objects states which frame it expects.

## Decisions

1. One `Marker` class for both frames, with converted copies from the `build_*` functions
   (recommended), or separate core and project classes (brings back the mapping code).
2. Break cleanly, with explicit adapters `MarkerConstraints.from_table(observations, xyz,
   ...)` and `CameraPoseConstraints.from_dicts(...)` (recommended), or keep the old
   constructors next to the new ones with a deprecation cycle.
3. Keep the name `Image` (it can be confused with `pycolmap.Image`, which the core only
   reaches through the reconstruction).
4. `result.markers` now or later (later).

## Phases (each shippable, tests green)

0. `core/types.py`: `Marker`, `Image`, `Sensor`, `Sigma` and the validator, plain data.
   The project layer imports them from there. No behaviour change.
1. `MarkerConstraints` on `markers` (`gcp.py`, bundle assembly, covariance, marker
   reports), plus the `from_table` adapter.
2. `CameraPoseConstraints` on `images`, quaternion only, plus `from_dicts`.
3. `IntrinsicsPriors` on `sensors`.
4. `triangulate_points`, `assess_alignment`, the plots, `block_report` and `GroundTruth`
   take the objects. Remove `marks_table`.
5. Port the callers and docs: `tests/synthetic.py` and the tests, the `examples/`
   notebooks, `sandbox/`, `georef_bundle_adjustment.ipynb`, `docs/`. Inventory these
   first: they are the main cost. Optionally add `result.markers`.
6. Slim the `build_*` functions and `Project`.

## Verification

- Per phase, the same bundle through the old and the new inputs gives identical
  residuals. The synthetic tests have exact truth.
- End to end, the stereo notebook numbers must not move (control 1.56 cm, check
  671.22 cm).
- `tests/test_core_independence.py` keeps guarding the import rule.

## Risks

- The amount of code to port (examples, sandbox, notebooks).
- Python loops over marks instead of `itertuples` on a table: negligible at these sizes,
  worth a quick timing on a large marker set.
- Frame confusion with a shared `Marker` class (see above).
