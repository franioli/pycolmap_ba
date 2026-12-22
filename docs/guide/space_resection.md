# Space resection: usage

`space_resection` takes the constraint objects of the bundle, for one image. Theory:
[space resection](../space_resection.md).

```python
from pycolmap_ba import CameraPoseConstraints, MarkerConstraints, space_resection

markers = MarkerConstraints(
    observations=marks,              # columns image_name, marker_name, u, v
    xyz=xyz,                         # {name: (x, y, z)}
    control_names=["P1", "P2", "P3"],
    sigma_px=1.0,
    sigma_m=(0.05, 0.05, 0.10),
)
gnss = CameraPoseConstraints(positions={"a.jpg": centre}, sigma_m=0.10)  # optional

pose = space_resection("a.jpg", camera, markers, gnss)
pose.cam_from_world                  # pycolmap.Rigid3d
pose.sigma_center_m, pose.sigma_rot_deg
pose.residuals                       # per mark: kind, du, dv, px
```

- With a `Project`, `build_marker_constraints` and `build_camera_pose_constraints` give
  the two objects in the bundle frame. The world frame must be Cartesian, not a map
  projection.
- `camera` is a calibrated `pycolmap.Camera`, any model. It is not refined.
- Without a prior position or attitude it needs four control points, or `start`.
- Points not in `control_names` are check points: reported in `residuals`, not used.
- Look at `redundancy` before trusting `residuals`: near 0 the pose fits any mark.

`run_bundle_adjustment` refuses images that have markers but no tie points: COLMAP does
not set up their rotation and intrinsics, and the result was wrong without a warning.
