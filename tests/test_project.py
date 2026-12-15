"""Project: data storage, conversions to the bundle frame, alignment and export."""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np
import pandas as pd
import pycolmap
import pytest
from synthetic import (
    TOLERANCE,
    camera_centres,
    marker_positions,
    project_markers,
    synthesize,
)

pytest.importorskip("pyproj")
from pycolmap_ba.crs import ReferenceSystem  # noqa: E402
from pycolmap_ba.project import (  # noqa: E402
    Project,
    align_free_network,
    build_camera_pose_constraints,
    build_marker_constraints,
    export,
)

UTM = np.array([[416832.5, 5091550.5, 1934.3], [416336.6, 5091226.9, 1958.3]])
ORIGIN = (7.917710693874493, 45.95325462809565, 2121.172)
EPOCH = datetime(2026, 10, 16, 15, 0, tzinfo=UTC)


def _project(truth: pycolmap.Reconstruction, tmp_path, rs: ReferenceSystem) -> Project:
    """A project whose survey is the synthetic truth, expressed in `rs`'s CRS."""
    markers = marker_positions()
    return Project(
        name="synthetic",
        epoch=EPOCH,
        reference_system=rs,
        images=tmp_path / "images",
        database=tmp_path / "database.db",
        output=tmp_path / "out",
        camera_xyz={n: rs.from_internal(c) for n, c in camera_centres(truth).items()},
        marker_xyz={n: rs.from_internal(x) for n, x in markers.items()},
        observations=project_markers(truth, markers),
        check_names=["M0"],
    )


def test_constraints_are_in_the_bundle_frame(tmp_path) -> None:
    """Coordinates stored in UTM come out in the internal frame; M0 is a check."""
    rs = ReferenceSystem.from_crs(
        "EPSG:7791", origin=ORIGIN, false_origin=(1e4, 1e4, 1e3), verbose=False
    )
    truth = synthesize()
    project = _project(truth, tmp_path, rs)
    markers = build_marker_constraints(project, sigma_m=0.05)
    assert markers.control_names == [f"M{i}" for i in range(1, 6)]
    for name, xyz in marker_positions().items():
        np.testing.assert_allclose(markers.xyz[name], xyz, atol=1e-6)
    poses = build_camera_pose_constraints(project, sigma_m=0.1)
    for name, xyz in camera_centres(truth).items():
        np.testing.assert_allclose(poses.positions[name], xyz, atol=1e-6)
    with pytest.raises(ValueError, match="attitude"):
        build_camera_pose_constraints(project, sigma_rot_deg=1.0, cam_from_world={})
    with pytest.raises(ValueError, match="timezone"):
        Project(**{**vars(project), "epoch": datetime(2026, 10, 16)})


def test_align_free_network_recovers_similarity(tmp_path) -> None:
    """A block moved by a similarity comes back onto the survey."""
    truth = synthesize()
    project = _project(truth, tmp_path, ReferenceSystem.local())
    free = pycolmap.Reconstruction(truth)
    free.transform(pycolmap.Sim3d(0.3, pycolmap.Rotation3d([0.1, 0.2, 0.3]), [5, 1, 2]))
    report = align_free_network(project, free, verbose=False)
    errors = [
        np.linalg.norm(c - truth.images[i].projection_center())
        for i, c in ((i, im.projection_center()) for i, im in free.images.items())
    ]
    assert max(errors) < TOLERANCE
    assert report.loc["M0", "kind"] == "check"


def test_export_and_reload(tmp_path) -> None:
    """Export writes the products in the CRS and a project.json that reloads."""
    pytest.importorskip("open3d")
    rs = ReferenceSystem.from_crs("EPSG:7791", origin=ORIGIN, verbose=False)
    truth = synthesize()
    project = _project(truth, tmp_path, rs)
    out = export(project, truth, ecef=True)
    assert (out / "out_world.ply").exists() and (out / "ecef").is_dir()
    centres = pd.read_csv(out / "camera_centres.csv", index_col=0)
    np.testing.assert_allclose(
        centres.loc[list(project.camera_xyz)].to_numpy(),
        np.array(list(project.camera_xyz.values())),
        atol=1e-3,  # csv keeps 4 decimals
    )
    loaded = Project.load(out / "project.json")
    assert loaded.epoch == EPOCH and loaded.check_names == ["M0"]
    pd.testing.assert_frame_equal(loaded.observations, project.observations)
    np.testing.assert_allclose(
        loaded.reference_system.to_internal(UTM), rs.to_internal(UTM)
    )
