"""Project: the data of one survey epoch, and the steps that use it.

`Project` only stores data: the priors as surveyed (image positions and attitudes,
marker coordinates and image marks, each with its accuracy, in the project CRS;
any of them may be absent or partial), the reference system and the paths. Each
processing step is a plain function that takes a project, so the order of the
steps stays visible in the calling code:

    project = Project(
        reference_system="EPSG:7791",
        image_dir="images", database="database.db", output="out",
    )
    project.add_images_from_csv("image_xyz.csv")             # or add_images([...])
    project.add_markers_from_csv("marker_xyz.csv", "marker_uv.csv")
    align_free_network(project, reconstruction)       # Sim3 into the bundle frame
    markers = build_marker_constraints(project)       # accuracies come from the data
    camera_poses = build_camera_pose_constraints(project)
    result = run_bundle_adjustment(reconstruction, markers=markers, ...)
    export(project, reconstruction, result)            # products in the project CRS

The reconstruction always lives in the internal frame of the reference system;
the functions here convert the inputs into it and the products out of it. How to
build a project: `docs/project.md`.

Accuracies are 1-sigma standard deviations in native units (metres, degrees,
pixels), as everywhere in the library.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pycolmap

from .core import (
    BundleResult,
    CameraPoseConstraints,
    IntrinsicsPriors,
    MarkerConstraints,
)
from .core.formatting import fmt_sigma, fmt_xyz
from .crs import ReferenceSystem
from .geometry import triangulate_points
from .georef import align_to_points, assess_alignment
from .utils.io import export_reconstruction, save_point_cloud_as_ply
from .utils.marks import MARK_COLUMNS, marks_table
from .utils.report import GroundTruth

__all__ = [
    "Image",
    "Marker",
    "Project",
    "Sensor",
    "align_free_network",
    "build_camera_pose_constraints",
    "build_ground_truth",
    "build_intrinsics_priors",
    "build_marker_constraints",
    "export",
]

_XYZ = ["x", "y", "z"]
_SIGMA_XYZ = ["sigma_x", "sigma_y", "sigma_z"]

# One number, or one per axis (x, y, z) of the project CRS.
Sigma = float | tuple[float, float, float]


def _xyz(value: Any, label: str) -> tuple[float, float, float]:
    """`(x, y, z)` as floats; raises if not three finite numbers."""
    xyz = np.asarray(value, dtype=float)
    if xyz.shape != (3,) or not np.isfinite(xyz).all():
        raise ValueError(f"{label}: xyz must be finite (x, y, z), got {value!r}")
    return float(xyz[0]), float(xyz[1]), float(xyz[2])


def _sigma(value: Any, label: str) -> Sigma | None:
    """A positive sigma as a float or an `(x, y, z)` tuple; None stays None."""
    if value is None:
        return None
    sigma = np.asarray(value, dtype=float)
    if sigma.shape not in ((), (3,)) or not (
        np.isfinite(sigma).all() and (sigma > 0).all()
    ):
        raise ValueError(
            f"{label}: sigma must be positive, scalar or (x, y, z), got {value!r}"
        )
    return float(sigma) if sigma.shape == () else tuple(float(v) for v in sigma)


def _positive(value: Any, label: str) -> float | None:
    if value is None:
        return None
    value = float(value)
    if not (np.isfinite(value) and value > 0):
        raise ValueError(f"{label}: must be positive, got {value!r}")
    return value


@dataclass(repr=False)
class Image:
    """An image of the project: where it was taken and how well that is known.

    Attributes:
        name: File name, as in the COLMAP database.
        xyz: Surveyed (GNSS) `(x, y, z)` of the projection centre, in the project
            CRS, ellipsoidal height. None if the position is not known.
        sigma_xyz: 1-sigma accuracy of `xyz`, metres: one number or `(x, y, z)`.
            None: the default of the constraint (see `build_camera_pose_constraints`).
        rotation: Attitude prior, a quaternion `(x, y, z, w)` of `cam_from_world`
            (COLMAP's convention: it rotates world coordinates into the camera
            frame). Needs `xyz`. Only supported in a local reference system.
        sigma_rot_deg: 1-sigma accuracy of `rotation`, degrees. None: the default
            given to `build_camera_pose_constraints`.
        sensor: Name of the `Sensor` (camera) that took the image, if the project
            has one for it.
    """

    name: str
    xyz: tuple[float, float, float] | None = None
    sigma_xyz: Sigma | None = None
    rotation: tuple[float, float, float, float] | None = None
    sigma_rot_deg: float | None = None
    sensor: str | None = None

    def __post_init__(self) -> None:
        self.name = str(self.name)
        self.sensor = None if self.sensor is None else str(self.sensor)
        label = f"image {self.name!r}"
        if self.xyz is None and (
            self.sigma_xyz is not None or self.rotation is not None
        ):
            raise ValueError(f"{label}: sigma_xyz and rotation need xyz")
        if self.rotation is None and self.sigma_rot_deg is not None:
            raise ValueError(f"{label}: sigma_rot_deg needs rotation")
        if self.xyz is not None:
            self.xyz = _xyz(self.xyz, label)
        self.sigma_xyz = _sigma(self.sigma_xyz, label)
        self.sigma_rot_deg = _positive(self.sigma_rot_deg, f"{label} sigma_rot_deg")
        if self.rotation is not None:
            quat = np.asarray(self.rotation, dtype=float)
            if quat.shape != (4,) or not np.isfinite(quat).all() or not quat.any():
                raise ValueError(f"{label}: rotation must be a quaternion (x, y, z, w)")
            self.rotation = tuple(float(v) for v in quat / np.linalg.norm(quat))

    def _row(self) -> str:
        position = "no position" if self.xyz is None else fmt_xyz(self.xyz)
        sigma = (
            "" if self.sigma_xyz is None else f"  sigma {fmt_sigma(self.sigma_xyz)} m"
        )
        if self.rotation is not None:
            sigma += "  attitude"
            if self.sigma_rot_deg is not None:
                sigma += f" sigma {self.sigma_rot_deg:g} deg"
        sensor = "" if self.sensor is None else f"  sensor {self.sensor}"
        return f"{position}{sigma}{sensor}"

    def __str__(self) -> str:
        return f"{self.name}  {self._row()}"

    def __repr__(self) -> str:
        return f"<Image {self}>"


@dataclass(repr=False)
class Marker:
    """A marker: surveyed coordinates, image coordinates and their accuracies.

    Attributes:
        name: Marker label.
        xyz: Surveyed `(x, y, z)` in the project CRS, ellipsoidal height.
        uv: `{image_name: (u, v)}`, the image coordinates in pixels (full
            resolution, the convention of the COLMAP keypoints). A check point
            needs marks in two images to be triangulated; a control point may
            have one, and then constrains that image like a space resection.
        check: Hold the marker out as a check point: it is triangulated but its
            survey coordinate is not used, so its error is an unbiased accuracy
            estimate. False: a control point, constrained to its coordinate.
        sigma_xyz: 1-sigma accuracy of `xyz`, metres: one number or `(x, y, z)`.
            None: the default given to `build_marker_constraints`. Unused for a
            check point.
        sigma_uv: 1-sigma accuracy of the marks, pixels. None: the default given
            to `build_marker_constraints`.
    """

    name: str
    xyz: tuple[float, float, float]
    uv: dict[str, tuple[float, float]]
    check: bool = False
    sigma_xyz: Sigma | None = None
    sigma_uv: float | None = None

    def __post_init__(self) -> None:
        self.name = str(self.name)
        label = f"marker {self.name!r}"
        self.check = bool(self.check)
        self.xyz = _xyz(self.xyz, label)
        self.sigma_xyz = _sigma(self.sigma_xyz, label)
        self.sigma_uv = _positive(self.sigma_uv, f"{label} sigma_uv")
        try:
            uv = {str(i): (float(p[0]), float(p[1])) for i, p in self.uv.items()}
        except (AttributeError, TypeError, IndexError, ValueError):
            raise ValueError(
                f"{label}: uv must be {{image_name: (u, v)}}, got {self.uv!r}"
            ) from None
        needed = 2 if self.check else 1
        if len(uv) < needed:
            kind = "check" if self.check else "control"
            raise ValueError(
                f"{label}: marked in {len(uv)} image(s), a {kind} point needs {needed}"
            )
        self.uv = uv

    def _row(self) -> str:
        kind = "check  " if self.check else "control"
        sigma = (
            "" if self.sigma_xyz is None else f"  sigma {fmt_sigma(self.sigma_xyz)} m"
        )
        marks = f"{len(self.uv)} marks"
        if self.sigma_uv is not None:
            marks += f" (sigma {self.sigma_uv:g} px)"
        return f"{kind}  {fmt_xyz(self.xyz)}{sigma}  {marks}"

    def __str__(self) -> str:
        return f"{self.name}  {self._row()}"

    def __repr__(self) -> str:
        return f"<Marker {self}>"


@dataclass(repr=False)
class Sensor:
    """A camera (a physical sensor with its lens) and the accuracy of its calibration.

    The calibration itself, and which of its images use which camera, are in the
    COLMAP database; the sensor adds the name it is known by across epochs and how
    well the calibration is known. `Image.sensor` links an image to it.

    Attributes:
        name: Sensor name, e.g. `"cam01"`.
        sigmas: 1-sigma of the calibrated parameters, by the names of the camera
            model (`fx`, `fy`, `cx`, `cy`, `k1`, ... or `f`): pixels, and
            dimensionless for the distortion. Parameters not listed get no prior.
        sigma_equal_focal_px: 1-sigma of the tie `fx - fy = 0`, pixels. None: no tie.
    """

    name: str
    sigmas: dict[str, float] = field(default_factory=dict)
    sigma_equal_focal_px: float | None = None

    def __post_init__(self) -> None:
        self.name = str(self.name)
        self.sigmas = {
            str(k): _positive(v, f"sensor {self.name!r} sigma {k!r}")
            for k, v in self.sigmas.items()
        }
        self.sigma_equal_focal_px = _positive(
            self.sigma_equal_focal_px, f"sensor {self.name!r} sigma_equal_focal_px"
        )

    def _row(self) -> str:
        sigmas = ", ".join(f"{k} {v:g}" for k, v in self.sigmas.items()) or "no sigmas"
        tie = ""
        if self.sigma_equal_focal_px is not None:
            tie = f"; fx = fy sigma {self.sigma_equal_focal_px:g}"
        return f"sigma {sigmas}{tie} px"

    def __str__(self) -> str:
        return f"{self.name}  {self._row()}"

    def __repr__(self) -> str:
        return f"<Sensor {self}>"


@dataclass(repr=False)
class Project:
    """The data of one survey epoch.

    Start from the reference system and the paths, then add what you have, from
    code (`add_images`, `add_markers`) or csv files (`add_images_from_csv`,
    `add_markers_from_csv`). Coordinates are as surveyed, in the project CRS,
    ellipsoidal heights; they are converted to the bundle frame on demand and
    never stored twice.

    Attributes:
        reference_system: A `ReferenceSystem`, or a CRS string such as
            `"EPSG:7791"`, or `"local"` for a local Cartesian frame. A string is
            resolved as soon as there is at least one image position or marker:
            the bundle frame is centred on them and stays fixed afterwards. Give
            a `ReferenceSystem` with an origin to set the frame yourself.
        image_dir: Image folder.
        database: COLMAP database (features, matches, sensors).
        output: Folder the products are written to.
        images: Images with a surveyed position and/or attitude, as many as there
            are; not every image of the reconstruction has to be listed.
        markers: Markers with surveyed coordinates and image coordinates, as many
            as there are; not every point of the reconstruction has to be a
            marker. Their marks refer to image names of the database; they do not
            have to be in `images`.
        sensors: The cameras and the accuracy of their calibrations; images link
            to them with `Image.sensor`.
        name: Identifier of the project. Default: the name of `output`.
        epoch: Acquisition time, timezone-aware. Optional metadata for
            multi-temporal processing; nothing uses it yet.
    """

    reference_system: ReferenceSystem | str
    image_dir: Path
    database: Path
    output: Path
    images: Sequence[Image] = ()
    markers: Sequence[Marker] = ()
    sensors: Sequence[Sensor] = ()
    name: str | None = None
    epoch: datetime | None = None

    def __post_init__(self) -> None:
        self.image_dir, self.database, self.output = map(
            Path, (self.image_dir, self.database, self.output)
        )
        images, markers = list(self.images), list(self.markers)
        sensors = list(self.sensors)
        _check_unique([i.name for i in images], "images")
        _check_unique([m.name for m in markers], "markers")
        _check_unique([s.name for s in sensors], "sensors")
        self.images, self.markers, self.sensors = images, markers, sensors
        if self.epoch is not None and self.epoch.tzinfo is None:
            raise ValueError("epoch must be timezone-aware, e.g. tzinfo=UTC")
        if self.name is None:
            self.name = self.output.name
        self._resolve_reference_system()

    # ---- adding data --------------------------------------------------------

    def add_images(self, images: Iterable[Image]) -> None:
        """Add images; a name already in the project raises and adds nothing."""
        new = list(images)
        _check_unique([i.name for i in [*self.images, *new]], "images")
        self.images.extend(new)
        self._resolve_reference_system()

    def add_markers(self, markers: Iterable[Marker]) -> None:
        """Add markers; a name already in the project raises and adds nothing."""
        new = list(markers)
        _check_unique([m.name for m in [*self.markers, *new]], "markers")
        self.markers.extend(new)
        self._resolve_reference_system()

    def add_sensors(self, sensors: Iterable[Sensor]) -> None:
        """Add sensors; a name already in the project raises and adds nothing."""
        new = list(sensors)
        _check_unique([s.name for s in [*self.sensors, *new]], "sensors")
        self.sensors.extend(new)

    def add_images_from_csv(self, table: Path | str | pd.DataFrame) -> None:
        """Add the images of a csv file (or DataFrame).

        The first column is the image name; `x, y, z` hold the surveyed position.
        Optional: `sigma_x, sigma_y, sigma_z`, or `sigma` for one value, the
        accuracy in metres, and `sensor`, the name of the camera. The layout
        `export` writes as `image_xyz.csv`.
        Attitude priors are not read from tables: build `Image`s and `add_images`.
        """
        table = _read_named(table)
        xyz = _columns(table, _XYZ, "image table")
        sigma = _sigma_column(table)
        sensor = table["sensor"] if "sensor" in table else None
        self.add_images(
            Image(
                str(n),
                tuple(xyz[i]),
                sigma.get(n),
                sensor=None
                if sensor is None or pd.isna(sensor.iloc[i])
                else str(sensor.iloc[i]),
            )
            for i, n in enumerate(table.index)
        )

    def add_markers_from_csv(
        self, xyz: Path | str | pd.DataFrame, uv: Path | str | pd.DataFrame
    ) -> None:
        """Add the markers of two csv files (or DataFrames).

        - `xyz`: the first column is the marker name; `x, y, z` hold the surveyed
          coordinates. Optional: `check` (true / yes / 1 for a check point, blank
          for control), `sigma_x, sigma_y, sigma_z` or `sigma` (metres), `sigma_uv`
          (pixels). The layout `export` writes as `marker_xyz.csv`.
        - `uv`: one row per mark, columns `image_name, marker_name, u, v`.

        A check point needs marks in two images, a control point in one.
        """
        table = _read_named(xyz)
        coordinates = _columns(table, _XYZ, "marker table")
        marks = _table_to_uv(_read_marks(uv))
        unknown = sorted(set(marks) - {str(n) for n in table.index})
        if unknown:
            raise ValueError(f"uv table names markers without coordinates: {unknown}")
        sigma = _sigma_column(table)
        check = table["check"] if "check" in table else None
        sigma_uv = table["sigma_uv"] if "sigma_uv" in table else None
        self.add_markers(
            Marker(
                str(n),
                tuple(coordinates[i]),
                marks.get(str(n), {}),
                check=False if check is None else _flag(check.iloc[i], f"marker {n!r}"),
                sigma_xyz=sigma.get(n),
                sigma_uv=None
                if sigma_uv is None or pd.isna(sigma_uv.iloc[i])
                else float(sigma_uv.iloc[i]),
            )
            for i, n in enumerate(table.index)
        )

    # ---- derived data -------------------------------------------------------

    @property
    def image_xyz(self) -> dict[str, np.ndarray]:
        """Surveyed positions of the images that have one, by image name."""
        return {i.name: np.array(i.xyz) for i in self.images if i.xyz is not None}

    @property
    def marker_xyz(self) -> dict[str, np.ndarray]:
        """Surveyed marker coordinates, by marker name."""
        return {m.name: np.array(m.xyz) for m in self.markers}

    @property
    def check_names(self) -> list[str]:
        """Markers held out as check points."""
        return [m.name for m in self.markers if m.check]

    @property
    def control_names(self) -> list[str]:
        """Markers constrained to their survey: all but the check points."""
        return [m.name for m in self.markers if not m.check]

    def frame(self) -> ReferenceSystem:
        """The reference system, resolved.

        Raises:
            ValueError: The reference system is a CRS string and the project has
                no image position or marker yet to centre the bundle frame on.
        """
        if isinstance(self.reference_system, str):
            raise ValueError(
                f"reference system {self.reference_system!r} is not set up yet: add "
                "images with a position or markers, or pass a ReferenceSystem"
            )
        return self.reference_system

    def image_xyz_internal(self) -> dict[str, np.ndarray]:
        """Image positions in the internal bundle frame."""
        return _to_internal(self.frame(), self.image_xyz)

    def marker_xyz_internal(self) -> dict[str, np.ndarray]:
        """Marker coordinates in the internal bundle frame."""
        return _to_internal(self.frame(), self.marker_xyz)

    def _resolve_reference_system(self) -> None:
        """Turn a CRS string into a `ReferenceSystem` once there are points."""
        if not isinstance(self.reference_system, str):
            return
        points = [*self.image_xyz.values(), *self.marker_xyz.values()]
        if not points:
            return
        if self.reference_system == "local":
            self.reference_system = ReferenceSystem.local(points)
        else:
            self.reference_system = ReferenceSystem.from_crs(
                self.reference_system, xyz=points, verbose=False
            )

    # ---- display ------------------------------------------------------------

    def __repr__(self) -> str:
        n_check = len(self.check_names)
        return (
            f"Project({self.name!r}: {len(self.images)} images, "
            f"{len(self.markers)} markers ({n_check} check), "
            f"{len(self.sensors)} sensors)"
        )

    def __str__(self) -> str:
        """A readable summary: the reference system, the paths and every item."""
        rs = self.reference_system
        epoch = "" if self.epoch is None else f"  ({self.epoch:%Y-%m-%d %H:%M %z})"
        lines = [f"Project {self.name}{epoch}"]
        if isinstance(rs, str):
            lines.append(
                f"  reference system  {rs} (set up when the first data is added)"
            )
        else:
            first, *rest = rs.summary().splitlines()
            lines.append(f"  reference system  {first}")
            lines += [f"  {line}" for line in rest]
        lines += [
            f"  image_dir         {self.image_dir}",
            f"  database          {self.database}",
            f"  output            {self.output}",
        ]
        for title, items in (
            (f"images ({len(self.images)})", self.images),
            (
                f"markers ({len(self.markers)}: {len(self.control_names)} control, "
                f"{len(self.check_names)} check)",
                self.markers,
            ),
            (f"sensors ({len(self.sensors)})", self.sensors),
        ):
            if items:
                width = max(len(item.name) for item in items)
                lines.append(f"  {title}")
                lines += [f"    {item.name:<{width}}  {item._row()}" for item in items]
        return "\n".join(lines)

    # ---- persistence --------------------------------------------------------

    def to_json(self) -> dict[str, Any]:
        """Serialisable description of the project."""
        rs = self.reference_system
        return {
            "name": self.name,
            "epoch": None if self.epoch is None else self.epoch.isoformat(),
            "reference_system": rs if isinstance(rs, str) else rs.to_json(),
            "image_dir": str(self.image_dir),
            "database": str(self.database),
            "output": str(self.output),
            "images": [
                {
                    "name": i.name,
                    "xyz": _listed(i.xyz),
                    "sigma_xyz": _listed(i.sigma_xyz),
                    "rotation": _listed(i.rotation),
                    "sigma_rot_deg": i.sigma_rot_deg,
                    "sensor": i.sensor,
                }
                for i in self.images
            ],
            "sensors": [
                {
                    "name": s.name,
                    "sigmas": s.sigmas,
                    "sigma_equal_focal_px": s.sigma_equal_focal_px,
                }
                for s in self.sensors
            ],
            "markers": [
                {
                    "name": m.name,
                    "xyz": _listed(m.xyz),
                    "uv": {i: list(p) for i, p in m.uv.items()},
                    "check": m.check,
                    "sigma_xyz": _listed(m.sigma_xyz),
                    "sigma_uv": m.sigma_uv,
                }
                for m in self.markers
            ],
        }

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> Project:
        """Inverse of `to_json`."""
        rs = data["reference_system"]
        return cls(
            name=data["name"],
            epoch=None
            if data["epoch"] is None
            else datetime.fromisoformat(data["epoch"]),
            reference_system=rs
            if isinstance(rs, str)
            else ReferenceSystem.from_json(rs),
            image_dir=Path(data["image_dir"]),
            database=Path(data["database"]),
            output=Path(data["output"]),
            images=[Image(**i) for i in data["images"]],
            markers=[Marker(**m) for m in data["markers"]],
            sensors=[Sensor(**s) for s in data.get("sensors", [])],
        )

    def save(self) -> Path:
        """Write `output/project.json` and return its path."""
        self.output.mkdir(parents=True, exist_ok=True)
        path = self.output / "project.json"
        path.write_text(json.dumps(self.to_json(), indent=2))
        return path

    @classmethod
    def load(cls, path: Path) -> Project:
        """Read a `project.json` written by `save`."""
        return cls.from_json(json.loads(Path(path).read_text()))


def _listed(value: Any) -> Any:
    """Tuples as lists for JSON; scalars and None unchanged."""
    return list(value) if isinstance(value, tuple) else value


def _check_unique(names: list[str], label: str) -> None:
    duplicates = sorted({n for n in names if names.count(n) > 1})
    if duplicates:
        raise ValueError(f"duplicate names in {label}: {duplicates}")


def _read_named(table: pd.DataFrame | Path | str) -> pd.DataFrame:
    """A table with the names of its first column as text index.

    Names are read as text, so `01` does not become `1`.
    """
    if not isinstance(table, pd.DataFrame):
        table = pd.read_csv(table, dtype={0: str})
        table = table.set_index(table.columns[0])
    return table.set_axis(table.index.map(str))


def _read_marks(table: pd.DataFrame | Path | str) -> pd.DataFrame:
    """The marks table as is, or read from csv with the names as text."""
    if isinstance(table, pd.DataFrame):
        return table
    return pd.read_csv(table, dtype={"image_name": str, "marker_name": str})


def _flag(value: Any, label: str) -> bool:
    """A yes/no cell of a table: true/false, yes/no or 1/0; blank is false."""
    if pd.isna(value):
        return False
    text = str(value).strip().lower()
    if text in ("true", "yes", "1", "1.0"):
        return True
    if text in ("false", "no", "0", "0.0", ""):
        return False
    raise ValueError(f"{label}: check must be true/false, yes/no or 1/0, got {value!r}")


def _columns(table: pd.DataFrame, columns: list[str], label: str) -> np.ndarray:
    """The given columns as floats; raises naming the missing ones."""
    missing = [c for c in columns if c not in table]
    if missing:
        raise ValueError(f"{label} lacks the columns {missing}")
    return table[columns].to_numpy(float)


def _sigma_column(table: pd.DataFrame) -> dict[Any, Sigma]:
    """Optional `sigma_x, sigma_y, sigma_z` or `sigma` columns, by row name.

    Rows without any value are left out (their sigma stays at the default).

    Raises:
        ValueError: Some of the three columns, or some values of a row, are missing.
    """
    present = [c for c in _SIGMA_XYZ if c in table]
    if present:
        if len(present) < 3:
            missing = [c for c in _SIGMA_XYZ if c not in table]
            raise ValueError(f"the table has {present} but lacks {missing}")
        values = table[_SIGMA_XYZ].astype(float)
        given = values.notna()
        partial = values.index[given.any(axis=1) & ~given.all(axis=1)]
        if len(partial):
            raise ValueError(
                f"sigma_x, sigma_y, sigma_z incomplete for {list(partial)}"
            )
        return {
            n: tuple(float(v) for v in row)
            for n, row in zip(values.index, values.to_numpy(), strict=True)
            if not np.isnan(row).any()
        }
    if "sigma" in table:
        return {n: float(v) for n, v in table["sigma"].items() if pd.notna(v)}
    return {}


def _table_to_uv(table: pd.DataFrame) -> dict[str, dict[str, tuple[float, float]]]:
    """Group a long `uv` table by marker."""
    missing = [c for c in MARK_COLUMNS if c not in table]
    if missing:
        raise ValueError(f"uv table lacks the columns {missing}")
    uv: dict[str, dict[str, tuple[float, float]]] = {}
    for row in table.itertuples():
        uv.setdefault(str(row.marker_name), {})[str(row.image_name)] = (row.u, row.v)
    return uv


def _to_internal(
    rs: ReferenceSystem, xyz: dict[str, np.ndarray]
) -> dict[str, np.ndarray]:
    if not xyz:
        return {}
    converted = rs.to_internal(np.array(list(xyz.values()), float).reshape(-1, 3))
    return dict(zip(xyz, converted, strict=True))


def build_marker_constraints(
    project: Project, **kwargs: Any
) -> MarkerConstraints | None:
    """`MarkerConstraints` from the project's markers, in the bundle frame.

    The accuracy of each marker comes from the `Marker` (`sigma_xyz`, `sigma_uv`);
    `kwargs` set the default for the markers that have none.

    Args:
        project: Supplies the markers: coordinates, marks, check flags, sigmas.
        **kwargs: The other `MarkerConstraints` fields: `sigma_m` and `sigma_px`
            (the defaults), `robust_loss_scale`. The marker data and the
            per-marker sigmas cannot be given here.

    Returns:
        None if the project has no markers; pass it straight to
        `run_bundle_adjustment(markers=...)`.
    """
    _reject(
        kwargs,
        ["observations", "xyz", "control_names", "marker_sigma_m", "marker_sigma_px"],
    )
    if not project.markers:
        return None
    sigma_m = {m.name: m.sigma_xyz for m in project.markers if m.sigma_xyz is not None}
    sigma_px = {m.name: m.sigma_uv for m in project.markers if m.sigma_uv is not None}
    markers = MarkerConstraints(
        observations=marks_table(project.markers),
        xyz=project.marker_xyz_internal(),
        control_names=project.control_names,
        marker_sigma_m=sigma_m or None,
        marker_sigma_px=sigma_px or None,
        **kwargs,
    )
    if project.control_names:
        project.frame().check_sigmas(
            [markers.world_sigma(m) for m in project.control_names]
        )
    return markers


def build_camera_pose_constraints(
    project: Project, **kwargs: Any
) -> CameraPoseConstraints | None:
    """`CameraPoseConstraints` from the images with a position and/or attitude.

    The accuracy of each image comes from the `Image` (`sigma_xyz`,
    `sigma_rot_deg`); `kwargs` set the default for the images that have none. An
    image with an attitude prior and a rotation sigma gets a full 6-DoF prior, the
    others a position prior.

    Args:
        project: Supplies the images.
        **kwargs: The other `CameraPoseConstraints` fields: `sigma_m` and
            `sigma_rot_deg` (the defaults), `robust_loss_scale`. The prior data and
            the per-image sigmas cannot be given here.

    Returns:
        None if no image has a position; pass it straight to
        `run_bundle_adjustment(camera_poses=...)`.

    Raises:
        ValueError: An attitude prior in a reference system with a CRS (it would
            need the convergence and the tangent-plane rotation applied), or an
            attitude prior without any rotation sigma.
    """
    _reject(
        kwargs, ["positions", "cam_from_world", "image_sigma_m", "image_sigma_rot_deg"]
    )
    images = [i for i in project.images if i.xyz is not None]
    if not images:
        return None
    rs = project.frame()
    positions = project.image_xyz_internal()
    rotated = [i for i in images if i.rotation is not None]
    default_rot = kwargs.pop("sigma_rot_deg", None)
    cam_from_world: dict[str, pycolmap.Rigid3d] = {}
    if rotated:
        if rs.crs is not None:
            raise ValueError(
                "attitude priors are not converted between reference systems yet; "
                "use position priors only, or a local reference system"
            )
        missing = [i.name for i in rotated if i.sigma_rot_deg is None]
        if missing and default_rot is None:
            raise ValueError(
                f"attitude prior without an accuracy for {missing}: set "
                "Image.sigma_rot_deg or pass sigma_rot_deg"
            )
        for i in rotated:
            rotation = pycolmap.Rotation3d(np.array(i.rotation))
            translation = -(rotation.matrix() @ positions[i.name])
            cam_from_world[i.name] = pycolmap.Rigid3d(rotation, translation)
    poses = CameraPoseConstraints(
        positions=positions,
        cam_from_world=cam_from_world or None,
        sigma_rot_deg=default_rot if rotated else None,
        image_sigma_m={i.name: i.sigma_xyz for i in images if i.sigma_xyz is not None}
        or None,
        image_sigma_rot_deg={
            i.name: i.sigma_rot_deg for i in rotated if i.sigma_rot_deg is not None
        }
        or None,
        **kwargs,
    )
    rs.check_sigmas([poses.position_sigma(n) for n in positions])
    return poses


def build_intrinsics_priors(
    project: Project, reconstruction: pycolmap.Reconstruction, **kwargs: Any
) -> IntrinsicsPriors | None:
    """`IntrinsicsPriors` for the cameras of the project's sensors.

    Which COLMAP camera is which sensor comes from the images: every image of the
    reconstruction with a `Image.sensor` is looked up by name, and its camera is
    that sensor's. The prior values are the cameras' current parameters (the
    calibration in the database), a snapshot. The accuracies come from the
    `Sensor`s; `kwargs` set the default for the parameters a sensor does not list.

    Args:
        project: Supplies the sensors and the images that name them.
        reconstruction: Supplies the cameras and the prior values.
        **kwargs: `sigmas` and `sigma_equal_focal_px`, the defaults. The per-camera
            sigmas cannot be given here.

    Returns:
        None if no image of the reconstruction has a sensor; pass it straight to
        `run_bundle_adjustment(intrinsics=...)`.

    Raises:
        ValueError: An image names a sensor the project does not have, or a sensor
            and a camera do not correspond one to one.
    """
    _reject(
        kwargs, ["values", "camera_ids", "camera_sigmas", "camera_sigma_equal_focal_px"]
    )
    sensors = {s.name: s for s in project.sensors}
    sensor_of = {i.name: i.sensor for i in project.images if i.sensor is not None}
    unknown = sorted(set(sensor_of.values()) - set(sensors))
    if unknown:
        raise ValueError(f"images name sensors not in the project: {unknown}")
    camera_of: dict[str, int] = {}
    for image in reconstruction.images.values():
        name = sensor_of.get(image.name)
        if name is not None and camera_of.setdefault(name, image.camera_id) != (
            image.camera_id
        ):
            raise ValueError(f"sensor {name!r} has images with different cameras")
    if len({*camera_of.values()}) < len(camera_of):
        raise ValueError("two sensors share one camera: give each its own")
    if not camera_of:
        return None
    return IntrinsicsPriors.from_reconstruction(
        reconstruction,
        camera_ids=list(camera_of.values()),
        camera_sigmas={
            camera: sensors[name].sigmas
            for name, camera in camera_of.items()
            if sensors[name].sigmas
        }
        or None,
        camera_sigma_equal_focal_px={
            camera: sensors[name].sigma_equal_focal_px
            for name, camera in camera_of.items()
            if sensors[name].sigma_equal_focal_px is not None
        }
        or None,
        **kwargs,
    )


def build_ground_truth(project: Project) -> GroundTruth:
    """The survey as a `GroundTruth`, in the bundle frame, to score a result against.

    Image positions and marker coordinates are converted to the frame the
    adjustment ran in, and the control and check markers are listed, so
    `accuracy_report(truth=...)` and any comparison with the adjusted values use
    the same frame.

    Args:
        project: Supplies the surveyed positions and markers.
    """
    return GroundTruth(
        camera_xyz=project.image_xyz_internal(),
        marker_xyz=project.marker_xyz_internal(),
        control_names=project.control_names,
        check_names=project.check_names,
    )


def _reject(kwargs: dict[str, Any], names: list[str]) -> None:
    given = [n for n in names if n in kwargs]
    if given:
        raise ValueError(f"{given} come from the project's data, not from the call")


def align_free_network(
    project: Project, reconstruction: pycolmap.Reconstruction, verbose: bool = True
) -> pd.DataFrame:
    """Bring a free network into the bundle frame, in place.

    Robust similarity from the image positions plus the control markers,
    triangulated with the free poses (two images alone leave the rotation about
    their baseline free). Check markers stay out of the fit. Images and markers
    missing from the reconstruction are skipped.

    Args:
        project: Supplies the image positions, the markers and their marks.
        reconstruction: Free network; transformed in place.
        verbose: Print the fit.

    Returns:
        `assess_alignment` report: one row per image position and marker, with the
        markers triangulated again with the transformed poses.

    Raises:
        ValueError: Fewer than 3 correspondences.
    """
    image_xyz = project.image_xyz_internal()
    marker_xyz = project.marker_xyz_internal()
    by_name = {im.name: im for im in reconstruction.images.values() if im.has_pose}
    names = [n for n in image_xyz if n in by_name]
    local = triangulate_points(reconstruction, marks_table(project.markers))
    control = [m for m in project.control_names if m in local.index]

    source = np.vstack(
        [
            np.array([by_name[n].projection_center() for n in names]).reshape(-1, 3),
            local.loc[control, ["X", "Y", "Z"]].to_numpy().reshape(-1, 3),
        ]
    )
    target = np.vstack(
        [
            np.array([image_xyz[n] for n in names]).reshape(-1, 3),
            np.array([marker_xyz[m] for m in control]).reshape(-1, 3),
        ]
    )
    if len(source) < 3:
        raise ValueError(
            f"alignment needs at least 3 correspondences, found {len(source)}: "
            "images with a position and control markers marked in the reconstruction"
        )
    align_to_points(reconstruction, source, target, verbose=verbose)
    return assess_alignment(
        reconstruction,
        camera_xyz={n: image_xyz[n] for n in names},
        observations=marks_table(project.markers),
        marker_xyz=marker_xyz,
        control=control,
    )


def export(
    project: Project,
    reconstruction: pycolmap.Reconstruction,
    result: BundleResult | None = None,
    ecef: bool = False,
    verbose: bool = True,
) -> Path:
    """Write the model (bundle frame) and the products in the project CRS.

    Into `project.output`: the COLMAP model (bin, txt, ply), `project.json` (the
    inputs and the reference system, needed to read the model back),
    `<output name>_world.ply` (float64 points in the project CRS, with track
    length, reprojection error and, given `result`, posterior std in the internal
    ENU axes), `image_xyz.csv` and, given `result`, `marker_xyz.csv` with a
    `check` column.

    A COLMAP model cannot be written in a projected or geographic CRS: its poses
    would stop reproducing the images. `ecef=True` also writes it rigidly in ECEF,
    to `output / "ecef"`.

    Args:
        project: Supplies the reference system and the output folder.
        reconstruction: Adjusted model, in the bundle frame.
        result: The bundle result, for marker coordinates and point covariances.
        ecef: Also write the model in ECEF.
        verbose: Print what was written.

    Returns:
        The output folder.
    """
    rs, out = project.frame(), project.output
    export_reconstruction(reconstruction, out, verbose=verbose)
    project.save()

    points = np.array([p.xyz for p in reconstruction.points3D.values()], float).reshape(
        -1, 3
    )
    save_point_cloud_as_ply(
        reconstruction,
        out / f"{out.name}_world.ply",
        point_covariances=(result.point_covariances() or None) if result else None,
        positions=rs.from_internal(points),
    )

    positions = {
        im.name: im.projection_center()
        for im in reconstruction.images.values()
        if im.has_pose
    }
    _write_table(rs, positions, "image_name", out / "image_xyz.csv")
    if result is not None and result.marker_xyz:
        table = _write_table(rs, result.marker_xyz, "marker_name", None)
        table["check"] = table.index.isin(project.check_names)
        table.to_csv(out / "marker_xyz.csv")

    if ecef:
        copy = pycolmap.Reconstruction(reconstruction)
        copy.transform(rs.ecef_from_internal())
        export_reconstruction(copy, out / "ecef", ply=False, verbose=verbose)
    return out


def _write_table(
    rs: ReferenceSystem,
    internal: dict[str, np.ndarray],
    index: str,
    path: Path | None,
) -> pd.DataFrame:
    """Points of the bundle frame as an x, y, z table in the project CRS."""
    world = rs.from_internal(np.array(list(internal.values()), float).reshape(-1, 3))
    # 0.1 mm: 9 decimals of a degree, 4 of a metre.
    in_degrees = rs.crs is not None and rs.crs.is_geographic
    xy = world[:, :2].round(9 if in_degrees else 4)
    world = np.column_stack([xy, world[:, 2].round(4)])
    table = pd.DataFrame(world, index=list(internal), columns=["x", "y", "z"])
    table.index.name = index
    if path is not None:
        table.to_csv(path)
    return table
