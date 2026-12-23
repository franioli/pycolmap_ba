"""ENRICH: synthetic photos, so poses, focal lengths, markers and surface are exact.

https://doi.org/10.17632/md7f7c5pzn (Marelli et al.)
"""

from __future__ import annotations

import sys
from functools import partial
from pathlib import Path

import numpy as np
import pycolmap
from scenes import REPO, Scene, Truth

from pycolmap_ba.geometry import transform_points, umeyama

sys.path.insert(0, str(REPO / "examples" / "enrich"))
import enrich_data  # noqa: E402


def load_truth(scene: Scene, raw: Path) -> Truth:
    """Read the dataset; every third marker is held out as a check point."""
    data = enrich_data.load(
        enrich_data.EnrichConfig(
            dataset=raw.name,
            data_dir=raw.parent,
            cameras=None if scene.cameras is None else list(scene.cameras),
        )
    )
    rms = enrich_data.reprojection_rms(data)
    if rms > 0.05:
        raise RuntimeError(f"{scene.name}: the truth reprojects with {rms:.3f} px")
    images, gcps = data.images, data.gcps
    return Truth(
        image_dir=data.root / "images",
        cameras=dict(zip(images.image_name, images.camera, strict=True)),
        centers={r.image_name: np.array([r.x, r.y, r.z]) for r in images.itertuples()},
        poses=enrich_data.cam_from_world(images),
        focal_px=dict(zip(images.image_name, images.focal_px, strict=True)),
        markers={r.gcp_name: np.array([r.x, r.y, r.z]) for r in gcps.itertuples()},
        marks=data.marks.rename(columns={"gcp_name": "marker_name"})[
            ["image_name", "marker_name", "u", "v"]
        ],
        control=gcps.gcp_name[gcps.role == "control"].tolist(),
        check=gcps.gcp_name[gcps.role == "check"].tolist(),
    )


def sample_mesh(truth: Truth, raw: Path, n_points: int) -> np.ndarray:
    """Points on the true mesh around the markers, in the dataset's world frame."""
    import open3d as o3d

    path = raw / "3D" / "geometry" / f"{raw.name}.obj"
    mesh = o3d.io.read_triangle_mesh(str(path))
    vertices = transform_points(
        _world_from_mesh(path, truth), np.asarray(mesh.vertices)
    )
    markers = np.array(list(truth.markers.values()))
    margin = 0.25 * (markers.max(axis=0) - markers.min(axis=0))[:2].max()
    low, high = markers.min(axis=0)[:2] - margin, markers.max(axis=0)[:2] + margin
    keep = ((vertices[:, :2] >= low) & (vertices[:, :2] <= high)).all(axis=1)
    triangles = np.asarray(mesh.triangles)
    mesh = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(vertices),
        o3d.utility.Vector3iVector(triangles[keep[triangles].all(axis=1)]),
    )
    o3d.utility.random.seed(0)
    return np.asarray(mesh.sample_points_uniformly(n_points).points)


def _world_from_mesh(path: Path, truth: Truth) -> pycolmap.Sim3d:
    """The mesh frame, fitted on the marker targets that the mesh contains.

    The axes differ from the world's (Y up) and, for the statue, the scale too.
    """
    targets: dict[str, list[list[float]]] = {}
    target = None
    with path.open(encoding="utf-8") as file:
        for line in file:
            if line.startswith("o "):
                name = line[2:].strip()[: len("gcp.000")]
                target = targets.setdefault(name, []) if name in truth.markers else None
            elif target is not None and line.startswith("v "):
                target.append([float(v) for v in line.split()[1:4]])
    if len(targets) < 3:
        raise RuntimeError(f"{path.name}: found the targets {sorted(targets)} only")
    source = np.array([np.mean(targets[n], axis=0) for n in targets])
    world = np.array([truth.markers[n] for n in targets])
    fit = umeyama(source, world)
    error = np.linalg.norm(transform_points(fit, source) - world, axis=1)
    print(
        f"  mesh frame from {len(targets)} targets: scale {fit.scale:.5f}, "
        f"residual max {1000 * error.max():.2f} mm"
    )
    return fit


def _aerial(name: str, cameras: tuple[str, ...] | None = None) -> Scene:
    return Scene(
        name=name,
        folder="ENRICH-Aerial",
        load_truth=load_truth,
        make_cloud=partial(sample_mesh, n_points=4_000_000),
        cameras=cameras,
        marker_sigma_m=(0.02, 0.02, 0.03),
        camera_sigma_m=0.10,
        attitude_sigma_deg=0.02,
        neighbors=100,
        neighbor_distance_m=150.0,
        cloud_sigma_m=0.02,
        cloud_noise_m=0.02,
        cloud_gates_m=(1.0, 0.5, 0.25),
        cell_m=10.0,
        start_shift_m=10.0,
        voxels_m=(4.0, 2.0, 1.0, 0.5),
    )


def _statue(name: str, cameras: tuple[str, ...] | None = None) -> Scene:
    return Scene(
        name=name,
        folder="ENRICH-Statue",
        load_truth=load_truth,
        make_cloud=partial(sample_mesh, n_points=2_000_000),
        cameras=cameras,
        marker_sigma_m=(0.002, 0.002, 0.002),
        camera_sigma_m=0.01,
        attitude_sigma_deg=0.05,
        neighbors=80,
        neighbor_distance_m=8.0,
        cloud_sigma_m=0.001,
        cloud_noise_m=0.001,
        cloud_gates_m=(0.03, 0.01, 0.005),
        cell_m=0.1,
        start_shift_m=0.10,
        voxels_m=(0.08, 0.04, 0.02, 0.01),
    )


SCENES = (
    _aerial("aerial"),
    _statue("statue"),
    # Quick versions, for development.
    _aerial("aerial-nadir", ("nadir-2",)),
    _statue("statue-half", ("Camera1", "Camera2")),
)
