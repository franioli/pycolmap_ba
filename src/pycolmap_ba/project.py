"""Project: the data of one survey epoch, and the steps that use it.

`Project` only stores data: the inputs as surveyed (camera positions, marker
coordinates and image marks, in the project CRS), the reference system, the
acquisition epoch and the paths. Each processing step is a plain function that
takes a project, so the order of the steps stays visible in the calling code:

    project = Project(name=..., epoch=..., reference_system=rs, ...)
    align_free_network(project, reconstruction)       # Sim3 into the bundle frame
    markers = build_marker_constraints(project, sigma_m=0.05)
    camera_poses = build_camera_pose_constraints(project, sigma_m=0.10)
    result = run_bundle_adjustment(reconstruction, markers=markers, ...)
    export(project, reconstruction, result)            # products in the project CRS

The reconstruction always lives in the internal frame of the reference system;
the functions here convert the inputs into it and the products out of it.

`epoch` is metadata for multi-temporal processing; nothing uses it yet.

Needs the `geo` extra (pyproj).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pycolmap

from .core import BundleResult, CameraPoseConstraints, MarkerConstraints
from .crs import ReferenceSystem
from .geometry import triangulate_points
from .georef import align_to_points, assess_alignment
from .utils.io import export_reconstruction, save_point_cloud_as_ply

__all__ = [
    "Project",
    "align_free_network",
    "build_camera_pose_constraints",
    "export",
    "build_marker_constraints",
]


@dataclass
class Project:
    """The data of one survey epoch.

    Attributes:
        name: Short identifier, e.g. the epoch folder name.
        epoch: Acquisition time, timezone-aware. Metadata for now.
        reference_system: The project CRS and the internal bundle frame.
        images: Image folder.
        database: COLMAP database (features, matches, cameras).
        output: Folder the products are written to.
        camera_xyz: Surveyed camera centres per image name, in the project CRS.
        marker_xyz: Surveyed marker coordinates per name, in the project CRS.
        observations: Marker marks: columns `image_name`, `marker_name`, `u`, `v`.
        check_names: Markers held out as check points; the others are control.
    """

    name: str
    epoch: datetime
    reference_system: ReferenceSystem
    images: Path
    database: Path
    output: Path
    camera_xyz: dict[str, np.ndarray]
    marker_xyz: dict[str, np.ndarray]
    observations: pd.DataFrame
    check_names: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.epoch.tzinfo is None:
            raise ValueError("epoch must be timezone-aware, e.g. tzinfo=timezone.utc")
        unknown = sorted(set(self.check_names) - set(self.marker_xyz))
        if unknown:
            raise ValueError(f"check_names not in marker_xyz: {unknown}")
        self.images, self.database, self.output = map(
            Path, (self.images, self.database, self.output)
        )

    @property
    def control_names(self) -> list[str]:
        """Markers constrained to their survey: all but the check points."""
        return [m for m in self.marker_xyz if m not in self.check_names]

    def camera_xyz_internal(self) -> dict[str, np.ndarray]:
        """Camera centres in the internal bundle frame."""
        return _to_internal(self.reference_system, self.camera_xyz)

    def marker_xyz_internal(self) -> dict[str, np.ndarray]:
        """Marker coordinates in the internal bundle frame."""
        return _to_internal(self.reference_system, self.marker_xyz)

    def to_json(self) -> dict[str, Any]:
        """Serialisable description of the project."""
        return {
            "name": self.name,
            "epoch": self.epoch.isoformat(),
            "reference_system": self.reference_system.to_json(),
            "images": str(self.images),
            "database": str(self.database),
            "output": str(self.output),
            "camera_xyz": {k: list(map(float, v)) for k, v in self.camera_xyz.items()},
            "marker_xyz": {k: list(map(float, v)) for k, v in self.marker_xyz.items()},
            "observations": self.observations.to_dict(orient="records"),
            "check_names": list(self.check_names),
        }

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> Project:
        """Inverse of `to_json`."""
        return cls(
            name=data["name"],
            epoch=datetime.fromisoformat(data["epoch"]),
            reference_system=ReferenceSystem.from_json(data["reference_system"]),
            images=Path(data["images"]),
            database=Path(data["database"]),
            output=Path(data["output"]),
            camera_xyz={k: np.asarray(v) for k, v in data["camera_xyz"].items()},
            marker_xyz={k: np.asarray(v) for k, v in data["marker_xyz"].items()},
            observations=pd.DataFrame(
                data["observations"], columns=["image_name", "marker_name", "u", "v"]
            ),
            check_names=list(data["check_names"]),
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


def _to_internal(
    rs: ReferenceSystem, xyz: dict[str, np.ndarray]
) -> dict[str, np.ndarray]:
    if not xyz:
        return {}
    converted = rs.to_internal(np.array(list(xyz.values()), float).reshape(-1, 3))
    return dict(zip(xyz, converted, strict=True))


def build_marker_constraints(project: Project, **kwargs: Any) -> MarkerConstraints:
    """`MarkerConstraints` from the project, coordinates in the bundle frame.

    Args:
        project: Supplies the marks, the coordinates and the control markers.
        **kwargs: The other `MarkerConstraints` fields (`sigma_m`, `sigma_px`, ...).
    """
    markers = MarkerConstraints(
        observations=project.observations,
        xyz=project.marker_xyz_internal(),
        control_names=project.control_names,
        **kwargs,
    )
    project.reference_system.check_sigmas(
        [markers.world_sigma(m) for m in project.control_names]
    )
    return markers


def build_camera_pose_constraints(
    project: Project, **kwargs: Any
) -> CameraPoseConstraints:
    """`CameraPoseConstraints` from the project's camera centres (positions only).

    Attitude priors are refused in a CRS frame: they would need the convergence
    and the tangent-plane rotation applied to each rotation.

    Args:
        project: Supplies the camera centres.
        **kwargs: The other `CameraPoseConstraints` fields (`sigma_m`, ...).
    """
    if project.reference_system.crs is not None and (
        kwargs.get("sigma_rot_deg") is not None or kwargs.get("cam_from_world")
    ):
        raise ValueError(
            "attitude priors are not converted between reference systems yet; "
            "use position priors only, or a local reference system"
        )
    poses = CameraPoseConstraints(positions=project.camera_xyz_internal(), **kwargs)
    project.reference_system.check_sigmas([np.broadcast_to(poses.sigma_m, (3,))])
    return poses


def align_free_network(
    project: Project, reconstruction: pycolmap.Reconstruction, verbose: bool = True
) -> pd.DataFrame:
    """Bring a free network into the bundle frame, in place.

    Robust similarity from the camera centres plus the control markers,
    triangulated with the free poses (two cameras alone leave the rotation about
    their baseline free). Check markers stay out of the fit.

    Args:
        project: Supplies the camera centres, the markers and their marks.
        reconstruction: Free network; transformed in place.
        verbose: Print the fit.

    Returns:
        `assess_alignment` report: one row per camera centre and marker, with the
        markers triangulated again with the transformed poses.
    """
    camera_xyz = project.camera_xyz_internal()
    marker_xyz = project.marker_xyz_internal()
    by_name = {im.name: im for im in reconstruction.images.values()}
    cameras = [n for n in camera_xyz if n in by_name]
    local = triangulate_points(reconstruction, project.observations)
    control = [m for m in project.control_names if m in local.index]

    source = np.vstack(
        [
            np.array([by_name[n].projection_center() for n in cameras]).reshape(-1, 3),
            local.loc[control, ["X", "Y", "Z"]].to_numpy().reshape(-1, 3),
        ]
    )
    target = np.vstack(
        [
            np.array([camera_xyz[n] for n in cameras]).reshape(-1, 3),
            np.array([marker_xyz[m] for m in control]).reshape(-1, 3),
        ]
    )
    align_to_points(reconstruction, source, target, verbose=verbose)
    return assess_alignment(
        reconstruction,
        camera_xyz={n: camera_xyz[n] for n in cameras},
        observations=project.observations,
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
    ENU axes), `camera_centres.csv` and, given `result`, `markers.csv` with a
    `control` column.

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
    rs, out = project.reference_system, project.output
    export_reconstruction(reconstruction, out, verbose=verbose)
    project.save()

    points = np.array([p.xyz for p in reconstruction.points3D.values()], float).reshape(
        -1, 3
    )
    save_point_cloud_as_ply(
        reconstruction,
        out / f"{out.name}_world.ply",
        point_covariances=None if result is None else result.point_covariances(),
        positions=rs.from_internal(points),
    )

    centres = {im.name: im.projection_center() for im in reconstruction.images.values()}
    _write_table(rs, centres, "image_name", out / "camera_centres.csv")
    if result is not None and result.marker_xyz:
        table = _write_table(rs, result.marker_xyz, "marker_name", None)
        table["control"] = table.index.isin(project.control_names)
        table.to_csv(out / "markers.csv", float_format="%.4f")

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
    table = pd.DataFrame(world, index=list(internal), columns=["x", "y", "z"])
    table.index.name = index
    if path is not None:
        table.to_csv(path, float_format="%.4f")
    return table
