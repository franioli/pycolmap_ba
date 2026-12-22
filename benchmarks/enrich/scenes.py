"""The benchmark scenes: the ENRICH datasets, their truth and a simulated survey.

ENRICH is synthetic, so poses, focal lengths, markers and surface are known exactly.
The cases only see noisy copies of them (`Survey`) and are scored on the truth.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pycolmap

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "examples" / "enrich"))
import enrich_data  # noqa: E402

DATA_DIR = REPO / "benchmarks" / "data"


@dataclass(frozen=True)
class Scene:
    """One dataset, or part of its cameras, and the survey simulated on it.

    Attributes:
        name: Name on the command line, and of the work folder.
        dataset: ENRICH dataset folder.
        cameras: Camera names to keep; None takes all.
        marker_sigma_m: 1-sigma of the surveyed markers, x, y, z.
        camera_sigma_m: 1-sigma of the camera positions (GNSS).
        attitude_sigma_deg: 1-sigma of the camera attitudes (INS).
        neighbors: Image pairs to match, per image.
        neighbor_distance_m: Farthest image to match.
        cloud_points: Samples of the true surface used as reference cloud.
        cloud_sigma_m: 1-sigma noise added to them.
        cloud_gates_m: Correspondence gates, coarse to fine.
        cell_m: Grid cell of the footprint check.
        start_shift_m: Offset of the block in the pre-alignment case.
        voxels_m: ICP resolutions in that case.
    """

    name: str
    dataset: str
    cameras: tuple[str, ...] | None
    marker_sigma_m: tuple[float, float, float]
    camera_sigma_m: float
    attitude_sigma_deg: float
    neighbors: int
    neighbor_distance_m: float
    cloud_points: int
    cloud_sigma_m: float
    cloud_gates_m: tuple[float, ...]
    cell_m: float
    start_shift_m: float
    voxels_m: tuple[float, ...]


def _aerial(name: str, cameras: tuple[str, ...] | None) -> Scene:
    return Scene(
        name=name,
        dataset="ENRICH-Aerial",
        cameras=cameras,
        marker_sigma_m=(0.02, 0.02, 0.03),
        camera_sigma_m=0.10,
        attitude_sigma_deg=0.02,
        neighbors=100,
        neighbor_distance_m=150.0,
        cloud_points=4_000_000,
        cloud_sigma_m=0.02,
        cloud_gates_m=(1.0, 0.5, 0.25),
        cell_m=10.0,
        start_shift_m=10.0,
        voxels_m=(4.0, 2.0, 1.0, 0.5),
    )


def _statue(name: str, cameras: tuple[str, ...] | None) -> Scene:
    return Scene(
        name=name,
        dataset="ENRICH-Statue",
        cameras=cameras,
        marker_sigma_m=(0.002, 0.002, 0.002),
        camera_sigma_m=0.01,
        attitude_sigma_deg=0.05,
        neighbors=80,
        neighbor_distance_m=8.0,
        cloud_points=2_000_000,
        cloud_sigma_m=0.001,
        cloud_gates_m=(0.03, 0.01, 0.005),
        cell_m=0.1,
        start_shift_m=0.10,
        voxels_m=(0.08, 0.04, 0.02, 0.01),
    )


SCENES = {
    scene.name: scene
    for scene in (
        _aerial("aerial", None),
        _statue("statue", None),
        # Quick versions, for development.
        _aerial("aerial-nadir", ("nadir-2",)),
        _statue("statue-half", ("Camera1", "Camera2")),
    )
}


@dataclass
class Truth:
    """The exact values, for scoring only."""

    images: pd.DataFrame
    centers: dict[str, np.ndarray]
    poses: dict[str, pycolmap.Rigid3d]
    focal_px: dict[str, float]
    markers: dict[str, np.ndarray]
    marks: pd.DataFrame
    control: list[str]
    check: list[str]
    root: Path


@dataclass
class Survey:
    """The noisy measurements a case may use."""

    centers: dict[str, np.ndarray]
    poses: dict[str, pycolmap.Rigid3d]
    markers: dict[str, np.ndarray]
    marks: pd.DataFrame


def load_truth(scene: Scene, data_dir: Path = DATA_DIR) -> Truth:
    """Read the dataset; every third marker is held out as a check point."""
    data = enrich_data.load(
        enrich_data.EnrichConfig(
            dataset=scene.dataset,
            data_dir=data_dir,
            cameras=None if scene.cameras is None else list(scene.cameras),
        )
    )
    rms = enrich_data.reprojection_rms(data)
    if rms > 0.05:
        raise RuntimeError(f"{scene.name}: the truth reprojects with {rms:.3f} px")
    images, gcps = data.images, data.gcps
    return Truth(
        images=images,
        centers={r.image_name: np.array([r.x, r.y, r.z]) for r in images.itertuples()},
        poses=enrich_data.cam_from_world(images),
        focal_px=dict(zip(images.image_name, images.focal_px, strict=True)),
        markers={r.gcp_name: np.array([r.x, r.y, r.z]) for r in gcps.itertuples()},
        marks=data.marks.rename(columns={"gcp_name": "marker_name"})[
            ["image_name", "marker_name", "u", "v"]
        ],
        control=gcps.gcp_name[gcps.role == "control"].tolist(),
        check=gcps.gcp_name[gcps.role == "check"].tolist(),
        root=data.root,
    )


def simulate_survey(
    scene: Scene, truth: Truth, seed: int = 0, mark_sigma_px: float = 1.0
) -> Survey:
    """Add Gaussian noise of the scene's accuracies to the truth."""
    rng = np.random.default_rng(seed)
    centers = {
        n: c + rng.normal(0, scene.camera_sigma_m, 3) for n, c in truth.centers.items()
    }
    poses = {}
    for name, pose in truth.poses.items():
        turn = np.deg2rad(rng.normal(0, scene.attitude_sigma_deg, 3))
        rotation = pycolmap.Rotation3d(turn) * pose.rotation
        poses[name] = pycolmap.Rigid3d(rotation, -(rotation * centers[name]))
    marks = truth.marks.copy()
    marks[["u", "v"]] += rng.normal(0, mark_sigma_px, (len(marks), 2))
    return Survey(
        centers=centers,
        poses=poses,
        markers={
            n: x + rng.normal(0, scene.marker_sigma_m) for n, x in truth.markers.items()
        },
        marks=marks,
    )


def work_dir(scene: Scene, data_dir: Path = DATA_DIR) -> Path:
    """Folder of everything derived from the dataset: database, model, cloud."""
    return data_dir / "work" / scene.name
