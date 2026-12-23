"""ETH3D: real photos and real laser scans (Schöps et al., CVPR 2017), CC BY-NC-SA 4.0.

The images and reference poses are COLMAP's undistorted version, with one centred
pinhole camera per scene. The poses were aligned to the scans by ETH3D, so they are
not independent of the cloud: errors of a few millimetres mean nothing here.
"""

from __future__ import annotations

import re
from functools import partial
from pathlib import Path

import numpy as np
import pycolmap
from scenes import Scene, Truth

CASES = (
    "free_network",
    "gnss",
    "cloud",
    "cloud_point_to_plane",
    "cloud_self_calibration",
    "cloud_prealign",
)


def load_truth(scene: Scene, raw: Path) -> Truth:
    """Read the reference reconstruction; there are no markers."""
    rec = pycolmap.Reconstruction(raw / "dslr_calibration_undistorted")
    images = sorted(rec.images.values(), key=lambda image: image.name)
    camera = next(iter(rec.cameras.values()))
    fx, fy, cx, cy = camera.params
    if len(rec.cameras) != 1 or (fx, 2 * cx, 2 * cy) != (
        fy,
        camera.width,
        camera.height,
    ):
        raise RuntimeError(f"{scene.name}: expected one centred camera, see the README")
    return Truth(
        image_dir=raw / "images",
        cameras={image.name: "dslr" for image in images},
        centers={image.name: image.projection_center() for image in images},
        poses={image.name: image.cam_from_world() for image in images},
        focal_px={image.name: fx for image in images},
    )


def join_scans(truth: Truth, raw: Path, voxel_m: float) -> np.ndarray:
    """All scans in the frame of the poses, thinned to one point per voxel."""
    import open3d as o3d

    folder = raw / "scan_clean"
    project = (folder / "scan_alignment.mlp").read_text(encoding="utf-8")
    found = re.findall(
        r'filename="([^"]+)".*?<MLMatrix44>(.*?)</MLMatrix44>', project, re.DOTALL
    )
    if not found:
        raise RuntimeError(f"{folder}/scan_alignment.mlp lists no scan")
    joined = o3d.geometry.PointCloud()
    for name, matrix in found:
        world_from_scan = np.array(matrix.split(), dtype=float).reshape(4, 4)
        scan = o3d.io.read_point_cloud(str(folder / name))
        scan.colors = o3d.utility.Vector3dVector()
        joined += scan.transform(world_from_scan)
    points = np.asarray(joined.voxel_down_sample(voxel_m).points)
    print(f"  {len(found)} scans, {len(points):,} points at {voxel_m:g} m")
    return points


SCENES = (
    Scene(
        name="courtyard",
        folder="ETH3D/courtyard",
        load_truth=load_truth,
        make_cloud=partial(join_scans, voxel_m=0.02),
        cases=CASES,
        camera_sigma_m=0.02,
        attitude_sigma_deg=0.05,
        neighbors=100,  # all pairs
        neighbor_distance_m=100.0,
        cloud_sigma_m=0.003,
        cloud_noise_m=0.0,
        cloud_gates_m=(0.20, 0.10, 0.05),
        cell_m=0.5,
        start_shift_m=1.0,
        voxels_m=(0.4, 0.2, 0.1, 0.05),
    ),
)
