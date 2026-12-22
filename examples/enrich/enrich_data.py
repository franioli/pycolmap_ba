"""Quick loader for the ENRICH synthetic datasets (Aerial, Square, Statue).

ENRICH: https://doi.org/10.17632/md7f7c5pzn (Marelli et al.).

The data is large (Aerial 3.8 GB, Square 8.9 GB, Statue 11.7 GB) and is not
downloaded automatically. Get `ENRICH-<name>.zip` from the project page above
(or https://board.unimib.it/datasets/md7f7c5pzn/1) and unzip it into `data_dir`
(default: `examples/enrich/data/`) so that this exists:

    examples/enrich/data/ENRICH-Statue/cameras.csv   (+ images/, gcp_list.csv, ...)

A symlink to an existing copy works too. Then:

    cfg = EnrichConfig(dataset="ENRICH-Statue", cameras=["Camera1", "Camera2"])
    data = load(cfg)  # three plain dataframes: images, gcps, marks
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

PROJECT_PAGE = "https://doi.org/10.17632/md7f7c5pzn"

# Blender cameras look down -Z with +Y up; COLMAP uses +Z forward, +Y down.
BLENDER_TO_OPENCV = np.diag([1.0, -1.0, -1.0])


@dataclass
class EnrichConfig:
    """Which ENRICH dataset to load, and how.

    Attributes:
        dataset: "ENRICH-Aerial", "ENRICH-Square" or "ENRICH-Statue".
        data_dir: folder holding (or receiving) the dataset folders.
        cameras: camera names to keep, e.g. ["nadir-2"]; None keeps all.
        check_every: every Nth GCP becomes a check point; 0 = all control.
        pixel_size_mm: 35.9 mm sensor / 6016 px. Reprojecting the true GCPs with
            it gives ~0.01 px RMS; the README's 5.95 um gives ~5 px.
    """

    dataset: str = "ENRICH-Aerial"
    data_dir: Path = Path(__file__).resolve().parent / "data"
    cameras: list[str] | None = None
    check_every: int = 3
    pixel_size_mm: float = 35.9 / 6016


@dataclass
class EnrichData:
    """Plain dataframes, in the dataset's world frame (metres).

    Attributes:
        root: dataset folder.
        images: image_name, camera, path, x, y, z (camera centre), qw..qz
            (world-from-camera, Blender axes), width, height, focal_px.
        gcps: gcp_name, x, y, z, type, role ('control' | 'check').
        marks: image_name, gcp_name, u, v (pixels).
    """

    root: Path
    images: pd.DataFrame
    gcps: pd.DataFrame
    marks: pd.DataFrame


def dataset_root(cfg: EnrichConfig) -> Path:
    """Folder of `cfg.dataset`, or an error telling the user how to get it."""
    root = cfg.data_dir / cfg.dataset
    if not (root / "cameras.csv").exists():
        raise FileNotFoundError(
            f"{root}/cameras.csv not found. Download {cfg.dataset}.zip from "
            f"{PROJECT_PAGE} and unzip it into {cfg.data_dir}/ so that the folder "
            f"{cfg.dataset}/ sits there (or symlink an existing copy)."
        )
    return root


def load(cfg: EnrichConfig) -> EnrichData:
    """Read cameras, GCPs and GCP image marks of the (sub-)dataset in `cfg`."""
    root = dataset_root(cfg)

    cams = pd.read_csv(root / "cameras.csv")
    images = pd.DataFrame(
        {
            "image_name": cams.label,
            "camera": cams.label.str.replace(r"^\d+_|\.jpg$", "", regex=True),
            "path": [root / "images" / n for n in cams.label],
            "x": cams.position_x,
            "y": cams.position_y,
            "z": cams.position_z,
            "qw": cams.rotation_w,
            "qx": cams.rotation_x,
            "qy": cams.rotation_y,
            "qz": cams.rotation_z,
        }
    )
    if cfg.cameras is not None:
        images = images[images.camera.isin(cfg.cameras)]
    images = images.sort_values("image_name").reset_index(drop=True)

    # Size and focal come from the JPEG header/EXIF, so no per-camera constants.
    sizes, focals = [], []
    for p in images.path:
        with Image.open(p) as im:
            sizes.append(im.size)
            focal_mm = float(im.getexif().get_ifd(0x8769)[0x920A])  # Exif FocalLength
        focals.append(focal_mm / cfg.pixel_size_mm)
    images["width"] = [s[0] for s in sizes]
    images["height"] = [s[1] for s in sizes]
    images["focal_px"] = focals

    marks = pd.read_csv(root / "gcp_images_list.csv").rename(
        columns={"image_u": "u", "image_v": "v"}
    )
    marks = marks[marks.image_name.isin(images.image_name)]
    marks = marks.sort_values(["image_name", "gcp_name"]).reset_index(drop=True)

    gcps = pd.read_csv(root / "gcp_list.csv").rename(
        columns={"x_east": "x", "y_north": "y", "z_altitude": "z"}
    )
    gcps = gcps[gcps.gcp_name.isin(marks.gcp_name)].reset_index(drop=True)

    # A check point seen by a single image cannot be triangulated: keep it control.
    gcps["role"] = "control"
    if cfg.check_every > 0:
        views = marks.groupby("gcp_name").size()
        check = gcps.gcp_name.iloc[:: cfg.check_every]
        gcps.loc[
            gcps.gcp_name.isin(check) & (gcps.gcp_name.map(views) >= 2), "role"
        ] = "check"

    return EnrichData(root, images, gcps, marks)


def cam_from_world(images: pd.DataFrame) -> dict:
    """Ground-truth poses as `pycolmap.Rigid3d`, keyed by image name.

    cameras.csv holds a world-from-camera quaternion (w, x, y, z) in Blender
    axes; the flip to COLMAP axes is `BLENDER_TO_OPENCV`.
    """
    import pycolmap

    poses = {}
    for r in images.itertuples():
        quat = np.array([r.qx, r.qy, r.qz, r.qw], dtype=float)
        rot = pycolmap.Rotation3d(quat / np.linalg.norm(quat))  # rounded in the file
        R = BLENDER_TO_OPENCV @ rot.matrix().T
        center = np.array([r.x, r.y, r.z], dtype=float)
        poses[r.image_name] = pycolmap.Rigid3d(pycolmap.Rotation3d(R), -R @ center)
    return poses


def reprojection_rms(data: EnrichData) -> float:
    """RMS (px) of true GCPs projected through true poses vs the true marks.

    Should be < 0.02 px; a larger value means a wrong dataset, path or pixel size.
    """
    poses = cam_from_world(data.images)
    imgs = data.images.set_index("image_name")
    xyz = data.gcps.set_index("gcp_name")[["x", "y", "z"]]
    res = []
    for name, grp in data.marks.groupby("image_name"):
        pose, im = poses[name], imgs.loc[name]
        pc = np.array([pose * xyz.loc[g].to_numpy(float) for g in grp.gcp_name])
        uv = im.focal_px * pc[:, :2] / pc[:, 2:] + [im.width / 2, im.height / 2]
        res.append(uv - grp[["u", "v"]].to_numpy())
    return float(np.sqrt((np.vstack(res) ** 2).sum(1).mean()))


if __name__ == "__main__":
    import sys

    d = load(
        EnrichConfig(dataset=sys.argv[1] if len(sys.argv) > 1 else "ENRICH-Aerial")
    )
    print(f"{len(d.images)} images, {len(d.gcps)} GCPs, {len(d.marks)} marks")
    print(
        d.gcps.role.value_counts().to_dict(), f"reproj RMS {reprojection_rms(d):.4f} px"
    )
