"""What every benchmark scene has in common: settings, truth, simulated survey, paths.

The cases only see noisy copies of the truth (`Survey`) and are scored on the truth.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import pycolmap

REPO = Path(__file__).resolve().parents[1]
DATA_DIR = REPO / "benchmarks" / "data"


@dataclass(frozen=True, kw_only=True)
class Scene:
    """One dataset, or part of its cameras, and how to adjust it.

    Attributes:
        name: Name on the command line, and of the work folder.
        folder: Dataset folder inside `raw/`.
        load_truth: Reads the truth from the dataset folder.
        make_cloud: Builds the reference cloud, `(N, 3)`, from the dataset folder.
        cameras: Camera names to keep; None takes all.
        cases: Cases that make sense on this scene; None runs all.
        marker_sigma_m: 1-sigma of the surveyed markers, x, y, z.
        camera_sigma_m: 1-sigma of the camera positions (GNSS).
        attitude_sigma_deg: 1-sigma of the camera attitudes (INS).
        neighbors: Image pairs to match, per image.
        neighbor_distance_m: Farthest image to match.
        cloud_sigma_m: 1-sigma accuracy given to the cloud in the bundle.
        cloud_noise_m: 1-sigma noise added to the cloud; 0 for a real scan.
        cloud_gates_m: Correspondence gates, coarse to fine.
        cell_m: Grid cell of the footprint check.
        start_shift_m: Offset of the block in the pre-alignment case.
        voxels_m: ICP resolutions in that case.
    """

    name: str
    folder: str
    load_truth: Callable[[Scene, Path], Truth]
    make_cloud: Callable[[Truth, Path], np.ndarray]
    cameras: tuple[str, ...] | None = None
    cases: tuple[str, ...] | None = None
    marker_sigma_m: tuple[float, float, float] | None = None
    camera_sigma_m: float
    attitude_sigma_deg: float
    neighbors: int
    neighbor_distance_m: float
    cloud_sigma_m: float
    cloud_noise_m: float
    cloud_gates_m: tuple[float, ...]
    cell_m: float
    start_shift_m: float
    voxels_m: tuple[float, ...]


@dataclass
class Truth:
    """The reference values, for scoring only. Images are identified by name.

    Attributes:
        image_dir: Folder the image names are relative to.
        cameras: Camera of each image.
        centers: Projection centres, metres.
        poses: `cam_from_world` of each image.
        focal_px: Focal length of each image.
        markers: Marker coordinates; empty if the scene has none.
        marks: Image marks: `image_name`, `marker_name`, `u`, `v`.
        control: Markers used as control points.
        check: Markers held out as check points.
    """

    image_dir: Path
    cameras: dict[str, str]
    centers: dict[str, np.ndarray]
    poses: dict[str, pycolmap.Rigid3d]
    focal_px: dict[str, float]
    markers: dict[str, np.ndarray] = field(default_factory=dict)
    marks: pd.DataFrame = field(
        default_factory=lambda: pd.DataFrame(
            columns=["image_name", "marker_name", "u", "v"]
        )
    )
    control: list[str] = field(default_factory=list)
    check: list[str] = field(default_factory=list)


@dataclass
class Survey:
    """The noisy measurements a case may use."""

    centers: dict[str, np.ndarray]
    poses: dict[str, pycolmap.Rigid3d]
    markers: dict[str, np.ndarray]
    marks: pd.DataFrame


def raw_dir(scene: Scene, data_dir: Path = DATA_DIR) -> Path:
    """Folder of the downloaded dataset."""
    path = data_dir / "raw" / scene.folder
    if not path.is_dir():
        raise FileNotFoundError(f"{path} not found: see benchmarks/README.md")
    return path


def work_dir(scene: Scene, data_dir: Path = DATA_DIR) -> Path:
    """Folder of everything derived from the dataset: database, model, cloud."""
    return data_dir / "work" / scene.name


def load_truth(scene: Scene, data_dir: Path = DATA_DIR) -> Truth:
    """Read the reference values of a scene."""
    return scene.load_truth(scene, raw_dir(scene, data_dir))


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
