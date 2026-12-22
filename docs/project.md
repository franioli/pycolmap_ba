# Building a `Project`

`pycolmap_ba.project.Project` stores the data of one survey epoch: where the files
are, what was surveyed with its accuracy, and in which reference system. It does not
run anything. The processing steps are plain functions that take it
(`align_free_network`, `build_marker_constraints`, `build_camera_pose_constraints`,
`build_intrinsics_priors`, `build_ground_truth`, `export`). It is an optional layer:
the core (`run_bundle_adjustment`, `MarkerConstraints`, ...) works on plain data and
never needs a `Project`.

## The pieces

| | |
|---|---|
| `Project(reference_system, image_dir, database, output)` | The container. `name` (default: the name of `output`) and `epoch` (timezone-aware) are optional metadata; nothing uses them yet, `epoch` is for multi-temporal processing |
| `Image(name, xyz, sigma_xyz, rotation, sigma_rot_deg, sensor)` | An image with its surveyed (GNSS) position and, optionally, attitude, each with its accuracy, and the sensor that took it |
| `Marker(name, xyz, uv, check, sigma_xyz, sigma_uv)` | A marker with its surveyed coordinates, its image coordinates and their accuracies |
| `Sensor(name, sigmas, sigma_equal_focal_px)` | A camera and the accuracy of its calibration; images link to it with `Image.sensor` |

```python
Image(
    name="cam01_150000.jpg",                 # file name, as in the database
    xyz=(416832.5, 5091550.5, 1934.3),       # position of the projection centre
    sigma_xyz=0.10,                          # 1-sigma, metres: one number or (x, y, z)
    rotation=None,                           # attitude prior, see below
    sigma_rot_deg=None,                      # 1-sigma of the attitude, degrees
    sensor="cam01",                          # the camera that took it, see below
)

Marker(
    name="D63",
    xyz=(416460.1, 5090872.7, 1975.7),       # surveyed x, y, z
    uv={"cam01_150000.jpg": (779.6, 1576.3), # {image name: (u, v)}, pixels
        "p2_145940.jpg": (843.6, 1220.1)},
    check=False,                             # True: held out as a check point
    sigma_xyz=(0.05, 0.05, 0.10),            # accuracy of the survey, metres
    sigma_uv=1.0,                            # accuracy of the marks, pixels
)
```

- Coordinates are in the project CRS, as surveyed, with **ellipsoidal heights** (no
  geoid). `u, v` are pixels in the full resolution image, the convention of the
  COLMAP keypoints.
- Accuracies are 1-sigma standard deviations in native units (metres, degrees,
  pixels), as everywhere in the library. Leave one out (`None`) to use the default
  you give when building the constraints. `sigma_xyz` of a marker is unused for a
  check point.
- A check point is triangulated but its survey coordinate is not used, so its error
  is an unbiased accuracy estimate; the other markers are control points, constrained
  to their coordinate. `project.check_names` and `project.control_names` list them.
- A check point needs marks in at least two images, otherwise there is nothing to
  triangulate. A control point may have a single mark: it then constrains the pose of
  that image. `markers_from_collimation` skips such points unless they are listed in
  `single_image`.
- **An attitude prior** is `rotation`, a quaternion `(x, y, z, w)` of `cam_from_world`
  (COLMAP's convention: it rotates world coordinates into the camera frame), with
  `sigma_rot_deg`. It needs `xyz`. Attitudes are only supported in a local reference
  system, because in a CRS they would need the grid convergence applied.
- A name is unique within its list. **Everything is optional and partial**: a project
  may have only images, only markers, both or neither, and does not have to list
  every image of the reconstruction or every point seen in it. A marker's `uv`
  refers to image names of the database; those do not have to be in `images`.

## Sensors: the accuracy of the calibration

The calibration values, and which camera each image uses, are in the COLMAP database;
the project does not copy them. A `Sensor` adds what the database cannot know: the name
the camera is known by (across epochs the database camera ids change) and how well its
calibration is known.

```python
project.add_sensors([
    Sensor("cam01", sigmas={"fx": 40.0, "fy": 40.0}, sigma_equal_focal_px=1e-3),
    Sensor("p2", sigmas={"fx": 20.0, "fy": 20.0}, sigma_equal_focal_px=1e-3),
])
Image("cam01_150000.jpg", xyz, sensor="cam01")     # or a `sensor` column in image_xyz.csv
```

`sigmas` use the parameter names of the camera model (`fx`, `fy`, `cx`, `cy`, `k1`, ... or
`f`) in pixels, dimensionless for distortion; a parameter that is not listed gets no
prior. Different lenses have different focal lengths, so give each its own sigma.
`build_intrinsics_priors(project, reconstruction)` finds the camera of each sensor
through its images and takes the prior values from the reconstruction's cameras (the
database calibration). The prior only acts on parameters the bundle refines
(`SolverOptions.refine_focal_length`, ...).

## Build a project

Start from the reference system and the paths, then add what you have:

```python
from pycolmap_ba.project import Image, Marker, Project

project = Project(
    reference_system="EPSG:7791",          # RDN2008 / UTM 32N
    image_dir="proc/epoch/images",
    database="proc/epoch/database.db",
    output="proc/epoch/sparse_ba",
)
project.add_images([Image("cam01_150000.jpg", (416832.5, 5091550.5, 1934.3), 0.10)])
project.add_markers([Marker("D63", (416460.1, 5090872.7, 1975.7), {...})])
```

Everything can also be passed to the constructor (`images=[...]`, `markers=[...]`).
`add_images` and `add_markers` check for duplicate names and add nothing if one is
found.

### From csv files

```python
project.add_images_from_csv("image_xyz.csv")
project.add_markers_from_csv("marker_xyz.csv", "marker_uv.csv")
```

| File | Layout |
|---|---|
| `image_xyz.csv` | First column = image name; `x, y, z`. Optional: `sigma_x, sigma_y, sigma_z` or `sigma` (metres), `sensor` (camera name) |
| `marker_xyz.csv` | First column = marker name; `x, y, z`. Optional: `check` (true / yes / 1 for a check point, blank for control), `sigma_x, sigma_y, sigma_z` or `sigma` (metres), `sigma_uv` (pixels) |
| `marker_uv.csv` | One row per mark: `image_name, marker_name, u, v` |

The first two are the layout `export` writes, so a result can be fed back in. A
DataFrame works in place of a path. Attitude priors are not read from tables: build
`Image`s and use `add_images`.

### From a gcp-collimator project

```python
import gcp_collimator as gc
from pycolmap_ba.collimation import markers_from_collimation

collimation = gc.open_project("collimation.json")
project.add_markers(markers_from_collimation(
    collimation,
    images=image_names,              # keep the marks in these images (optional)
    check_names=["16", "17"],        # held out, on top of those flagged in the app
    sigma_xyz=(0.05, 0.05, 0.10),    # accuracy of the survey, for every marker
    sigma_uv=1.0,                    # accuracy of the marks, for every marker
    marker_sigma_xyz={"D66": (0.5, 0.5, 1.0)},   # per-marker override
))
```

It reads the project by attribute (`points` with `world`, `observations`, `check`), so
gcp-collimator is not a dependency of pycolmap_ba. Points without a coordinate, or
marked in fewer than two images, are skipped and named.

## The reference system

A CRS string (`"EPSG:7791"`) or `"local"` is turned into a `ReferenceSystem` as soon
as the project has at least one image position or marker: the bundle frame (a local
topocentric ENU frame, an exact rigid motion of ECEF) is centred on the mean of them
and then stays fixed, also when more data is added. Until then, steps that need it
raise "not set up yet". To pin the frame, for instance to share it between epochs,
build it yourself:

```python
from pycolmap_ba.crs import ReferenceSystem

rs = ReferenceSystem.from_crs(
    "EPSG:7791",
    origin=(7.9177, 45.9533, 2121.0),          # lon, lat, ellipsoidal h
    false_origin=(10000.0, 10000.0, 1000.0),   # offset added to the ENU values
)
project = Project(rs, image_dir=..., database=..., output=...)
```

`ReferenceSystem` warns about missing transformation grids, ballpark datum
transformations, coordinates outside the CRS area of use, datum ensembles (WGS 84) and
E/N sigmas that differ while the grid is rotated. A compound CRS with a vertical
component is refused.

## Use it

```python
free = pycolmap.Reconstruction(...)                       # free network
report = align_free_network(project, free)                # into the bundle frame
# needs at least 3 correspondences: image positions and/or control markers
# present in the reconstruction; the others are skipped
markers = build_marker_constraints(project)               # accuracies from the data
camera_poses = build_camera_pose_constraints(project)
intrinsics = build_intrinsics_priors(project, free)       # needs the reconstruction
truth = build_ground_truth(project)                       # the survey in the bundle frame, for accuracy_report
# each is None when there is nothing to constrain (no markers, no image positions,
# no sensors), which run_bundle_adjustment accepts
result = run_bundle_adjustment(
    free, markers=markers, camera_poses=camera_poses, intrinsics=intrinsics, ...
)
export(project, free, result)
```

The accuracies come from the `Image`s and `Marker`s; the keyword arguments of the
`build_*` functions (`sigma_m`, `sigma_px`, `sigma_rot_deg`, `robust_loss_scale`) set
the default for those that have none. The data itself (`xyz`, `observations`,
`positions`, per-item sigmas) cannot be given there. An image with an attitude prior
and a rotation sigma gets a full 6-DoF prior, the others a position prior.

`plot_markers` and `block_report(marker_observations=...)` take `project.markers`
directly. `export` writes the COLMAP model in the bundle frame, `project.json` (the data, the
accuracies, the reference system and the metadata; `Project.load` reads it back), and
the point cloud, image positions (`image_xyz.csv`) and markers (`marker_xyz.csv`, with
a `check` column) in the project CRS.

The COLMAP model itself cannot be written in a projected or geographic CRS: its poses
would stop reproducing the images. `export(..., ecef=True)` also writes it rigidly in
ECEF.
