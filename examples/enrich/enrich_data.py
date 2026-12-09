"""Quick loader for the ENRICH synthetic datasets (Aerial, Square, Statue).

ENRICH: https://doi.org/10.17632/md7f7c5pzn (Marelli et al.). The data is not
part of this repository: `download()` fetches it from the official Mendeley
record. `load()` returns three plain dataframes - images, GCPs, image marks -
to unpack in a notebook:

    cfg = EnrichConfig(dataset="ENRICH-Statue", cameras=["Camera1", "Camera2"])
    data = load(cfg)  # downloads first if needed
"""

import hashlib
import json
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

MENDELEY_API = "https://data.mendeley.com/public-api/datasets/md7f7c5pzn"
PROJECT_PAGE = "https://doi.org/10.17632/md7f7c5pzn"

HEADERS = {"User-Agent": "pycolmap-ba-enrich-loader"}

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


def download(cfg: EnrichConfig) -> Path:
    """Download and unpack `cfg.dataset` into `cfg.data_dir` unless already there.

    The depth maps and the 3D mesh are skipped (not needed for bundle adjustment).
    """
    root = cfg.data_dir / cfg.dataset
    if (root / "cameras.csv").exists():
        return root

    manual = (
        f"Download {cfg.dataset}.zip from {PROJECT_PAGE} and unpack it so that "
        f"{root}/cameras.csv exists (a symlink to an existing copy also works)."
    )
    try:
        req = urllib.request.Request(
            f"{MENDELEY_API}/files?folder_id=root&version=1", headers=HEADERS
        )
        with urllib.request.urlopen(req) as r:
            files = {f["filename"]: f for f in json.load(r)}
        info = files[f"{cfg.dataset}.zip"]
    except Exception as e:
        raise RuntimeError(f"Could not query the ENRICH record ({e}). {manual}") from e

    cfg.data_dir.mkdir(parents=True, exist_ok=True)
    zip_path = cfg.data_dir / f"{cfg.dataset}.zip"
    sha, size = hashlib.sha256(), info["size"]
    print(f"Downloading {cfg.dataset}.zip ({size / 1e9:.1f} GB) ...")
    try:
        req = urllib.request.Request(
            info["content_details"]["download_url"], headers=HEADERS
        )
        with urllib.request.urlopen(req) as r, open(zip_path, "wb") as out:
            while chunk := r.read(1 << 22):
                out.write(chunk)
                sha.update(chunk)
    except Exception as e:
        zip_path.unlink(missing_ok=True)
        raise RuntimeError(f"Download failed ({e}). {manual}") from e
    if sha.hexdigest() != info["content_details"]["sha256_hash"]:
        zip_path.unlink()
        raise RuntimeError(f"Checksum mismatch for {zip_path.name}. {manual}")

    with zipfile.ZipFile(zip_path) as z:
        names = [n for n in z.namelist() if not n.endswith("/")]
        # The archive may or may not have a top-level folder.
        prefix = next(n for n in names if n.endswith("cameras.csv"))[
            : -len("cameras.csv")
        ]
        for n in names:
            rel = n[len(prefix) :]
            if not n.startswith(prefix) or rel.split("/")[0] in ("depth", "3D"):
                continue
            target = root / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(n) as src, open(target, "wb") as dst:
                dst.write(src.read())
    zip_path.unlink()
    return root


def load(cfg: EnrichConfig) -> EnrichData:
    """Read cameras, GCPs and GCP image marks of the (sub-)dataset in `cfg`."""
    root = download(cfg)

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
        rot = pycolmap.Rotation3d(np.array([r.qx, r.qy, r.qz, r.qw], dtype=float))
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
