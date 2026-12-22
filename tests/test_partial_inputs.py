"""Inputs that only cover part of the block must not change the rest silently."""

from __future__ import annotations

import io

import numpy as np
import pandas as pd
import pycolmap
import pytest
from synthetic import camera_centres, marker_positions, project_markers

from pycolmap_ba import (
    CameraPoseConstraints,
    MarkerConstraints,
    SolverOptions,
    run_bundle_adjustment,
)
from pycolmap_ba.core import filter_reconstruction
from pycolmap_ba.crs import ReferenceSystem
from pycolmap_ba.geometry import triangulate_points
from pycolmap_ba.project import Project, _write_table, export
from pycolmap_ba.utils import save_points_as_ply


def test_check_point_without_marks_is_not_reported(
    truth: pycolmap.Reconstruction, solver: SolverOptions
) -> None:
    """It would come back with its survey coordinate: a perfect, meaningless score."""
    xyz = marker_positions()
    marks = project_markers(truth, xyz)
    marks = marks[marks.marker_name != "M5"]
    with pytest.warns(UserWarning, match="M5"):
        result = run_bundle_adjustment(
            pycolmap.Reconstruction(truth),
            solver=solver,
            markers=MarkerConstraints(marks, xyz, control_names=["M0", "M1", "M2"]),
            verbose=False,
        )
    assert set(result.marker_xyz) == {"M0", "M1", "M2", "M3", "M4"}


def test_check_points_alone_do_not_replace_the_gauge(
    truth: pycolmap.Reconstruction, solver: SolverOptions
) -> None:
    """Without control the network is free, so the gauge is fixed."""
    xyz = marker_positions()
    result = run_bundle_adjustment(
        pycolmap.Reconstruction(truth),
        solver=solver,
        markers=MarkerConstraints(project_markers(truth, xyz), xyz, control_names=[]),
        verbose=False,
    )
    assert result.gauge is not None and result.n_datum == 7


def test_priors_leave_excluded_images_alone(
    truth: pycolmap.Reconstruction, solver: SolverOptions
) -> None:
    """With `image_ids`, a prior of another image has no effect."""
    centres = camera_centres(truth)
    block = pycolmap.Reconstruction(truth)
    ids = sorted(block.reg_image_ids())[:4]
    result = run_bundle_adjustment(
        block,
        solver=solver,
        image_ids=ids,
        camera_poses=CameraPoseConstraints({n: c + 1.0 for n, c in centres.items()}),
        verbose=False,
    )
    assert result.n_blocks["camera_pose"] == 4
    for image in block.images.values():
        if image.image_id not in ids:
            np.testing.assert_array_equal(
                image.projection_center(), centres[image.name]
            )


def test_excluded_images_hold_the_datum(
    truth: pycolmap.Reconstruction, solver: SolverOptions
) -> None:
    """The points they share are fixed, so no camera of the subset is frozen too."""
    block = pycolmap.Reconstruction(truth)
    ids = sorted(block.reg_image_ids())[:4]
    for i in ids:
        frame = block.frames[block.images[i].frame_id]
        pose = frame.rig_from_world
        frame.rig_from_world = pycolmap.Rigid3d(pose.rotation, pose.translation + 0.02)
    result = run_bundle_adjustment(block, solver=solver, image_ids=ids, verbose=False)
    assert result.gauge is None and result.n_datum == 0
    for i in ids:
        error = (
            block.images[i].projection_center() - truth.images[i].projection_center()
        )
        assert np.linalg.norm(error) < 1e-4


def test_unknown_control_name_raises() -> None:
    """A typo would silently turn a control point into a check point."""
    marks = pd.DataFrame(columns=["image_name", "marker_name", "u", "v"])
    with pytest.raises(ValueError, match="typo"):
        MarkerConstraints(marks, marker_positions(), control_names=["M0", "typo"])


def test_incomplete_sigma_columns_raise() -> None:
    """All three or none, for the table and for each row."""
    table = pd.DataFrame(
        {"x": 0.0, "y": 0.0, "z": 0.0, "sigma_x": 0.1, "sigma_y": 0.1},
        index=["a", "b"],
    )

    def read(sigma_z: list[float] | None) -> list[object]:
        project = Project("local", "i", "d", "o")
        project.add_images_from_csv(
            table if sigma_z is None else table.assign(sigma_z=sigma_z)
        )
        return [image.sigma_xyz for image in project.images]

    with pytest.raises(ValueError, match="sigma_z"):
        read(None)
    with pytest.raises(ValueError, match="incomplete for \\['b'\\]"):
        read([0.2, np.nan])
    table.loc["b", ["sigma_x", "sigma_y"]] = np.nan
    assert read([0.2, np.nan]) == [(0.1, 0.1, 0.2), None]


def test_blundered_marks_are_not_triangulated(truth: pycolmap.Reconstruction) -> None:
    """A point behind a camera is skipped instead of raising."""
    names = sorted(camera_centres(truth))[:2]
    rng = np.random.default_rng(0)
    marks = pd.DataFrame(
        [
            (name, f"P{k}", *rng.uniform(0, 700, 2))
            for k in range(200)
            for name in names
        ],
        columns=["image_name", "marker_name", "u", "v"],
    )
    assert 0 < len(triangulate_points(truth, marks)) < 200


def test_filter_through_an_observation_manager(truth: pycolmap.Reconstruction) -> None:
    """The reconstruction is only needed to print how many points remain."""
    manager = pycolmap.ObservationManager(pycolmap.Reconstruction(truth))
    assert filter_reconstruction(manager) == 0


def test_check_column_and_text_names(tmp_path) -> None:
    """Blank means control, words are understood, `01` stays `01`."""
    xyz = "name,x,y,z,check\n01,0,0,0,yes\n02,1,0,0,\n03,0,1,0,no\n"
    (tmp_path / "xyz.csv").write_text(xyz)
    marks = [f"{i},{m},1,1" for i in "ab" for m in ("01", "02", "03")]
    (tmp_path / "uv.csv").write_text(
        "\n".join(["image_name,marker_name,u,v", *marks]) + "\n"
    )
    project = Project("local", "i", "d", "o")
    project.add_markers_from_csv(tmp_path / "xyz.csv", tmp_path / "uv.csv")
    assert {m.name: m.check for m in project.markers} == {
        "01": True,
        "02": False,
        "03": False,
    }
    (tmp_path / "xyz.csv").write_text(xyz.replace("yes", "maybe"))
    with pytest.raises(ValueError, match="check must be"):
        Project("local", "i", "d", "o").add_markers_from_csv(
            tmp_path / "xyz.csv", tmp_path / "uv.csv"
        )


def test_geographic_export_keeps_millimetres() -> None:
    """Four decimals of a degree would be about ten metres."""
    rs = ReferenceSystem.from_crs(
        "EPSG:6706", xyz=np.array([[7.9, 45.9, 2000.0]]), verbose=False
    )
    internal = np.array([[123.456, -65.432, 10.0]])
    text = _write_table(rs, {"a": internal[0]}, "name", None).to_csv()
    back = pd.read_csv(io.StringIO(text), index_col=0).to_numpy()
    np.testing.assert_allclose(rs.to_internal(back), internal, atol=1e-3)


def test_export_with_a_result(
    truth: pycolmap.Reconstruction, solver: SolverOptions, tmp_path
) -> None:
    """Point sigmas are written if the covariance was estimated, else left out."""
    o3d = pytest.importorskip("open3d")
    xyz = marker_positions()
    project = Project(ReferenceSystem.local(), "i", "d", tmp_path / "out")
    for covariance in (False, True):
        block = pycolmap.Reconstruction(truth)
        result = run_bundle_adjustment(
            block,
            solver=solver,
            markers=MarkerConstraints(project_markers(truth, xyz), xyz),
            covariance=covariance,
            verbose=False,
        )
        out = export(project, block, result, verbose=False)
        cloud = o3d.t.io.read_point_cloud(str(out / "out_world.ply"))
        assert ("std_norm" in cloud.point) == covariance


def test_plain_cloud_keeps_utm_precision(tmp_path) -> None:
    """Points are written in float64."""
    o3d = pytest.importorskip("open3d")
    points = np.array([[416000.123, 5090000.456, 2000.001]])
    save_points_as_ply(points, tmp_path / "p.ply")
    cloud = o3d.t.io.read_point_cloud(str(tmp_path / "p.ply"))
    np.testing.assert_allclose(cloud.point.positions.numpy(), points, atol=1e-6)
