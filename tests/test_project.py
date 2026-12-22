"""Project: data storage, adding data, constraints with per-item accuracies, export."""

from __future__ import annotations

from datetime import UTC, datetime
from types import SimpleNamespace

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

from pycolmap_ba.collimation import markers_from_collimation  # noqa: E402
from pycolmap_ba.crs import ReferenceSystem  # noqa: E402
from pycolmap_ba.project import (  # noqa: E402
    Image,
    Marker,
    Project,
    Sensor,
    align_free_network,
    build_camera_pose_constraints,
    build_ground_truth,
    build_intrinsics_priors,
    build_marker_constraints,
    export,
)
from pycolmap_ba.utils.marks import marks_table  # noqa: E402

UTM = np.array([[416832.5, 5091550.5, 1934.3], [416336.6, 5091226.9, 1958.3]])
ORIGIN = (7.917710693874493, 45.95325462809565, 2121.172)
EPOCH = datetime(2026, 10, 16, 15, 0, tzinfo=UTC)


def _lists(truth: pycolmap.Reconstruction, rs: ReferenceSystem):
    """Images and markers of the synthetic truth, in `rs`'s CRS, with accuracies."""
    xyz = marker_positions()
    uv: dict[str, dict[str, tuple[float, float]]] = {n: {} for n in xyz}
    for r in project_markers(truth, xyz).itertuples():
        uv[r.marker_name][r.image_name] = (r.u, r.v)
    images = [
        Image(n, rs.from_internal(c), sigma_xyz=0.05)
        for n, c in camera_centres(truth).items()
    ]
    markers = [
        Marker(
            n,
            rs.from_internal(x),
            uv[n],
            check=n == "M0",
            sigma_xyz=(0.02, 0.02, 0.05) if n == "M1" else None,
            sigma_uv=0.5 if n == "M2" else None,
        )
        for n, x in xyz.items()
    ]
    return images, markers


def _project(truth: pycolmap.Reconstruction, tmp_path, rs: ReferenceSystem) -> Project:
    """A project whose survey is the synthetic truth, expressed in `rs`'s CRS."""
    images, markers = _lists(truth, rs)
    return Project(
        name="synthetic",
        epoch=EPOCH,
        reference_system=rs,
        image_dir=tmp_path / "images",
        database=tmp_path / "database.db",
        output=tmp_path / "out",
        images=images,
        markers=markers,
    )


def _moved(truth: pycolmap.Reconstruction) -> pycolmap.Reconstruction:
    free = pycolmap.Reconstruction(truth)
    free.transform(pycolmap.Sim3d(0.3, pycolmap.Rotation3d([0.1, 0.2, 0.3]), [5, 1, 2]))
    return free


def test_constraints_come_from_the_project(tmp_path) -> None:
    """Coordinates and per-item accuracies of the data reach the constraints."""
    rs = ReferenceSystem.from_crs(
        "EPSG:7791", origin=ORIGIN, false_origin=(1e4, 1e4, 1e3), verbose=False
    )
    truth = synthesize()
    project = _project(truth, tmp_path, rs)

    markers = build_marker_constraints(project, sigma_m=0.1, sigma_px=1.0)
    assert markers.control_names == [f"M{i}" for i in range(1, 6)]
    for name, xyz in marker_positions().items():
        np.testing.assert_allclose(markers.xyz[name], xyz, atol=1e-6)
    np.testing.assert_allclose(markers.world_sigma("M1"), [0.02, 0.02, 0.05])
    np.testing.assert_allclose(markers.world_sigma("M3"), [0.1, 0.1, 0.1])  # default
    assert markers.image_sigma("M2") == 0.5 and markers.image_sigma("M3") == 1.0

    poses = build_camera_pose_constraints(project, sigma_m=0.2)
    for name, xyz in camera_centres(truth).items():
        np.testing.assert_allclose(poses.positions[name], xyz, atol=1e-6)
        np.testing.assert_allclose(poses.position_sigma(name), 0.05)

    with pytest.raises(ValueError, match="come from the project"):
        build_marker_constraints(project, marker_sigma_px={"M1": 1.0})


def test_input_validation(tmp_path) -> None:
    """Bad data raises when the objects are built, naming what is wrong."""
    with pytest.raises(ValueError, match="marker 'M1'.*a control point needs 1"):
        Marker("M1", (1, 2, 3), {})
    with pytest.raises(ValueError, match="sigma"):
        Marker("M1", (1, 2, 3), {"a.jpg": (1, 2), "b.jpg": (3, 4)}, sigma_xyz=-1.0)
    with pytest.raises(ValueError, match="need xyz"):
        Image("a.jpg", sigma_xyz=0.1)
    with pytest.raises(ValueError, match="needs rotation"):
        Image("a.jpg", (1, 2, 3), sigma_rot_deg=1.0)
    paths = {"image_dir": tmp_path, "database": tmp_path, "output": tmp_path}
    with pytest.raises(ValueError, match="timezone"):
        Project("local", **paths, epoch=datetime(2026, 10, 16))
    with pytest.raises(ValueError, match="duplicate names in images"):
        Project("local", **paths, images=[Image("a"), Image("a")])

    project = _project(synthesize(), tmp_path, ReferenceSystem.local())
    with pytest.raises(ValueError, match="duplicate names in markers"):
        project.add_markers([project.markers[0]])
    assert len(project.markers) == 6  # nothing was added


def test_attitude_priors_in_a_local_frame(tmp_path) -> None:
    """An image with a rotation and its sigma gets a 6-DoF prior; a CRS refuses it."""
    truth = synthesize()
    rs = ReferenceSystem.local()
    images, markers = _lists(truth, rs)
    posed = {i.name: i for i in truth.images.values()}
    for k in range(2):
        pose = posed[images[k].name].cam_from_world()
        images[k] = Image(
            images[k].name,
            images[k].xyz,
            rotation=tuple(pose.rotation.quat),
            sigma_rot_deg=0.2,
        )
    project = Project(rs, tmp_path, tmp_path, tmp_path, images, markers)

    poses = build_camera_pose_constraints(project)
    assert set(poses.cam_from_world) == {images[0].name, images[1].name}
    assert poses.rotation_sigma_deg(images[0].name) == 0.2
    assert poses.rotation_sigma_deg(images[5].name) is None  # position only
    expected = posed[images[0].name].cam_from_world().translation
    np.testing.assert_allclose(
        poses.cam_from_world[images[0].name].translation, expected, atol=1e-9
    )

    project.images[0] = Image(
        images[0].name, images[0].xyz, rotation=images[0].rotation
    )
    with pytest.raises(ValueError, match="without an accuracy"):
        build_camera_pose_constraints(project)
    assert build_camera_pose_constraints(project, sigma_rot_deg=1.0) is not None

    utm = ReferenceSystem.from_crs("EPSG:7791", origin=ORIGIN, verbose=False)
    crs_images = [
        Image("a.jpg", UTM[0], rotation=(0, 0, 0, 1), sigma_rot_deg=1.0),
        Image("b.jpg", UTM[1]),
    ]
    crs_project = Project(utm, tmp_path, tmp_path, tmp_path, crs_images)
    with pytest.raises(ValueError, match="attitude priors"):
        build_camera_pose_constraints(crs_project)


def test_align_free_network_recovers_similarity(tmp_path) -> None:
    """A block moved by a similarity comes back onto the survey."""
    truth = synthesize()
    project = _project(truth, tmp_path, ReferenceSystem.local())
    free = _moved(truth)
    report = align_free_network(project, free, verbose=False)
    errors = [
        np.linalg.norm(im.projection_center() - truth.images[i].projection_center())
        for i, im in free.images.items()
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
    positions = pd.read_csv(out / "image_xyz.csv", index_col=0)
    np.testing.assert_allclose(
        positions.loc[list(project.image_xyz)].to_numpy(),
        np.array(list(project.image_xyz.values())),
        atol=1e-3,  # csv keeps 4 decimals
    )
    loaded = Project.load(out / "project.json")
    assert loaded.epoch == EPOCH and loaded.check_names == ["M0"]
    assert loaded.markers == project.markers and loaded.images == project.images
    np.testing.assert_allclose(
        loaded.reference_system.to_internal(UTM), rs.to_internal(UTM)
    )


def test_start_empty_then_add(tmp_path) -> None:
    """A project can start with nothing and be filled from csv files."""
    paths = {"image_dir": tmp_path, "database": tmp_path, "output": tmp_path / "e1"}
    project = Project("EPSG:7791", **paths)
    assert project.images == [] and project.markers == []
    assert build_marker_constraints(project) is None
    assert build_camera_pose_constraints(project) is None
    with pytest.raises(ValueError, match="not set up yet"):
        project.image_xyz_internal()
    with pytest.raises(ValueError, match="not set up yet"):
        align_free_network(
            project, pycolmap.Reconstruction(synthesize()), verbose=False
        )

    positions = pd.DataFrame(UTM, index=["a.jpg", "b.jpg"], columns=["x", "y", "z"])
    positions["sigma"] = [0.05, 0.1]
    positions.to_csv(tmp_path / "image_xyz.csv")
    project.add_images_from_csv(tmp_path / "image_xyz.csv")
    assert isinstance(project.reference_system, ReferenceSystem)  # resolved now
    assert project.images[1].sigma_xyz == 0.1
    assert np.abs(project.image_xyz_internal()["a.jpg"]).max() < 1e4

    markers = pd.DataFrame(UTM + 5, index=["G1", "G2"], columns=["x", "y", "z"])
    markers["check"] = [False, True]
    markers[["sigma_x", "sigma_y", "sigma_z"]] = [[0.05, 0.05, 0.1], [0.5, 0.5, 1.0]]
    markers["sigma_uv"] = [1.0, np.nan]
    rows = [(i, m) for m in ("G1", "G2") for i in ("a.jpg", "b.jpg")]
    marks = pd.DataFrame(
        [(i, m, 1.0 + k, 2.0 + k) for k, (i, m) in enumerate(rows)],
        columns=["image_name", "marker_name", "u", "v"],
    )
    markers.to_csv(tmp_path / "marker_xyz.csv")
    marks.to_csv(tmp_path / "marker_uv.csv", index=False)
    project.add_markers_from_csv(
        tmp_path / "marker_xyz.csv", tmp_path / "marker_uv.csv"
    )

    assert project.control_names == ["G1"] and project.check_names == ["G2"]
    assert project.markers[0].sigma_xyz == (0.05, 0.05, 0.1)
    assert project.markers[0].sigma_uv == 1.0 and project.markers[1].sigma_uv is None
    pd.testing.assert_frame_equal(marks_table(project.markers), marks)

    with pytest.raises(ValueError, match="duplicate names in images"):
        project.add_images_from_csv(tmp_path / "image_xyz.csv")
    with pytest.raises(ValueError, match="lacks the columns"):
        project.add_images_from_csv(positions[["x", "y"]].rename(index=str.upper))
    with pytest.raises(ValueError, match="without coordinates"):
        project.add_markers_from_csv(markers.iloc[:1].rename(index={"G1": "G9"}), marks)


def test_images_only_markers_only_and_partial(tmp_path) -> None:
    """Either list may be empty, and neither has to cover the whole block."""
    truth = synthesize()
    rs = ReferenceSystem.local()
    images, markers = _lists(truth, rs)
    paths = {"image_dir": tmp_path, "database": tmp_path, "output": tmp_path}

    images_only = Project(rs, **paths, images=images)
    assert build_marker_constraints(images_only) is None
    assert build_camera_pose_constraints(images_only, sigma_m=0.1) is not None
    report = align_free_network(images_only, _moved(truth), verbose=False)
    assert set(report.kind) == {"centre"}

    markers_only = Project(rs, **paths, markers=markers)
    assert build_camera_pose_constraints(markers_only, sigma_m=0.1) is None
    assert build_marker_constraints(markers_only, sigma_m=0.05) is not None
    align_free_network(markers_only, _moved(truth), verbose=False)

    partial = Project(rs, **paths, images=images[:4], markers=markers[:4])
    assert len(partial.image_xyz) == 4 and len(partial.marker_xyz) == 4


def test_markers_from_collimation() -> None:
    """Points become markers; those without a coordinate or marks are skipped."""

    def point(world, observations, check=False):
        return SimpleNamespace(world=world, observations=observations, check=check)

    marks = {"a.jpg": [1.0, 2.0], "b.jpg": [3.0, 4.0], "c.jpg": [5.0, 6.0]}
    collimation = SimpleNamespace(
        points={
            "P1": point([1.0, 2.0, 3.0], marks),
            "P2": point([4.0, 5.0, 6.0], marks, check=True),
            "P3": point(None, marks),
            "P4": point([7.0, 8.0, 9.0], {"a.jpg": [1.0, 2.0]}),
            "P5": point([1.0, 1.0, 1.0], marks),
        }
    )
    found = markers_from_collimation(
        collimation,
        images={"a.jpg", "b.jpg"},
        check_names=["P5"],
        sigma_xyz=0.05,
        sigma_uv=0.7,
        marker_sigma_xyz={"P1": (0.5, 0.5, 1.0)},
        verbose=False,
    )
    assert [m.name for m in found] == ["P1", "P2", "P5"]
    assert [m.check for m in found] == [False, True, True]
    assert set(found[0].uv) == {"a.jpg", "b.jpg"}  # c.jpg is not in `images`
    assert found[0].sigma_xyz == (0.5, 0.5, 1.0) and found[1].sigma_xyz == 0.05
    assert found[0].sigma_uv == 0.7
    with pytest.raises(ValueError, match="not in the project"):
        markers_from_collimation(collimation, marker_sigma_xyz={"nope": 1.0})

    # P4 has one mark: usable on request, as a control point only
    kwargs = {"single_image": ["P4"], "verbose": False}
    assert "P4" in [m.name for m in markers_from_collimation(collimation, **kwargs)]
    held_out = markers_from_collimation(collimation, check_names=["P4"], **kwargs)
    assert "P4" not in [m.name for m in held_out]
    with pytest.raises(ValueError, match="check point needs 2"):
        Marker("P4", (7.0, 8.0, 9.0), {"a.jpg": (1.0, 2.0)}, check=True)


def test_sensors_link_images_to_cameras(tmp_path) -> None:
    """Each sensor's accuracy lands on the camera its images use."""
    pycolmap.set_random_seed(0)
    rec = pycolmap.synthesize_dataset(
        pycolmap.SyntheticDatasetOptions(
            num_rigs=2, num_cameras_per_rig=1, num_frames_per_rig=3, num_points3D=50
        )
    )
    first, second = sorted(rec.cameras)
    sensor_of = {first: "wide", second: "tele"}
    images = [
        Image(im.name, sensor=sensor_of[im.camera_id]) for im in rec.images.values()
    ]
    paths = {"image_dir": tmp_path, "database": tmp_path, "output": tmp_path / "s"}
    project = Project(
        ReferenceSystem.local(),
        **paths,
        images=images,
        sensors=[
            Sensor("wide", {"f": 40.0}),
            Sensor("tele", {"f": 10.0}, sigma_equal_focal_px=0.5),
        ],
    )

    priors = build_intrinsics_priors(project, rec, sigmas={"cx": 5.0})
    assert priors.camera_sigmas == {first: {"f": 40.0}, second: {"f": 10.0}}
    assert priors.camera_sigma_equal_focal_px == {second: 0.5}
    assert priors.sigmas_of(second) == {"cx": 5.0, "f": 10.0}  # default + own
    assert set(priors.values) == {first, second}

    # a sensor that no image of the reconstruction names gives no prior
    assert (
        build_intrinsics_priors(Project(ReferenceSystem.local(), **paths), rec) is None
    )

    wrong = {**vars(project), "images": [Image(images[0].name, sensor="nope")]}
    with pytest.raises(ValueError, match="not in the project"):
        build_intrinsics_priors(Project(**wrong), rec)
    one = {im.camera_id: im.name for im in rec.images.values()}
    mixed = [Image(n, sensor="wide") for n in one.values()]  # both cameras, one sensor
    with pytest.raises(ValueError, match="different cameras"):
        build_intrinsics_priors(Project(**{**vars(project), "images": mixed}), rec)
    shared = [
        Image(im.name, sensor="wide" if i % 2 else "tele")
        for i, im in enumerate(rec.images.values())
    ]
    with pytest.raises(ValueError):  # two sensors on the same camera, or one on two
        build_intrinsics_priors(Project(**{**vars(project), "images": shared}), rec)
    with pytest.raises(ValueError, match="duplicate names in sensors"):
        project.add_sensors([Sensor("wide")])
    with pytest.raises(ValueError, match="come from the project"):
        build_intrinsics_priors(project, rec, camera_sigmas={})

    saved = Project.load(project.save())
    assert saved.sensors == project.sensors and saved.images == project.images


def test_project_prints_a_readable_summary(tmp_path) -> None:
    """`str` lists the data; `repr` is one line."""
    project = _project(synthesize(), tmp_path, ReferenceSystem.local())
    project.add_sensors([Sensor("cam", {"fx": 40.0}, sigma_equal_focal_px=1e-3)])
    text = str(project)
    for part in (
        "Project synthetic",
        "images (8)",
        "markers (6: 5 control, 1 check)",
        "M0  check",
        "sigma (0.02, 0.02, 0.05) m",
        "sensors (1)",
        "fx 40",
    ):
        assert part in text, part
    assert "\n" not in repr(project) and "8 images, 6 markers (1 check)" in repr(
        project
    )
    assert "set up when the first data" in str(
        Project("EPSG:7791", tmp_path, tmp_path, tmp_path)
    )


def test_input_objects_print_readably(tmp_path) -> None:
    """Items, constraints and the reference system have a short repr and a summary."""
    rs = ReferenceSystem.from_crs("EPSG:7791", origin=ORIGIN, verbose=False)
    assert "RDN2008 / UTM zone 32N" in repr(rs) and "\n" not in repr(rs)
    assert "grid scale" in str(rs)

    project = _project(synthesize(), tmp_path, ReferenceSystem.local())
    marker, image = project.markers[1], project.images[0]  # M1 has its own sigma
    assert str(marker).startswith("M1  control  xyz ")
    assert "sigma (0.02, 0.02, 0.05) m" in str(marker)
    assert repr(marker).startswith("<Marker M1 ") and repr(image).startswith("<Image ")
    assert "sigma 0.05 m" in str(image)
    assert str(Sensor("cam", {"fx": 40.0}, 1e-3)) == (
        "cam  sigma fx 40; fx = fy sigma 0.001 px"
    )

    markers = build_marker_constraints(project, sigma_m=0.1, sigma_px=1.0)
    text = str(markers)
    assert "6 markers" in text and "check   (1): M0" in text
    assert "per-marker sigma: 1 world, 1 image" in text
    assert repr(markers).startswith("MarkerConstraints(6 markers, 5 control, ")
    poses = build_camera_pose_constraints(project, sigma_m=0.2)
    assert repr(poses) == "CameraPoseConstraints(8 positions, 0 attitudes)"
    assert "per-image sigma: 8 position" in str(poses)


def test_ground_truth_is_the_survey_in_the_bundle_frame(tmp_path) -> None:
    """Positions and coordinates come out in the internal frame, with the roles."""
    rs = ReferenceSystem.from_crs(
        "EPSG:7791", origin=ORIGIN, false_origin=(1e4, 1e4, 1e3), verbose=False
    )
    truth_block = synthesize()
    project = _project(truth_block, tmp_path, rs)
    truth = build_ground_truth(project)
    for name, xyz in marker_positions().items():
        np.testing.assert_allclose(truth.marker_xyz[name], xyz, atol=1e-6)
    for name, xyz in camera_centres(truth_block).items():
        np.testing.assert_allclose(truth.camera_xyz[name], xyz, atol=1e-6)
    assert truth.check_names == ["M0"] and truth.control_names == [
        f"M{i}" for i in range(1, 6)
    ]
