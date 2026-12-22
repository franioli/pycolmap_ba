"""Prepare a benchmark scene: features and matches, free network, reference cloud.

Each step is done once and its output reused. Matching is the slow one; it needs only
pycolmap, so it can run on a machine with a GPU and `database.db` be copied back:

    python benchmarks/enrich/prepare.py match aerial statue    # GPU used if present
    python benchmarks/enrich/prepare.py map cloud aerial statue
    python benchmarks/enrich/prepare.py all aerial             # everything

Outputs, in `<data>/work/<scene>/`: `database.db`, `free/` (the free network, in its
own arbitrary frame) and `cloud.npy` (samples of the true surface, without noise).
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pycolmap
from scenes import DATA_DIR, SCENES, Scene, Truth, load_truth, simulate_survey, work_dir

from pycolmap_ba.geometry import transform_points, umeyama

STEPS = ("match", "map", "cloud")


def match(scene: Scene, truth: Truth, out: Path, device: pycolmap.Device) -> None:
    """SIFT features and matches between neighbouring images."""
    path = out / "database.db"
    partial = path.with_suffix(".partial.db")
    partial.unlink(missing_ok=True)
    # One COLMAP camera per ENRICH camera, SIMPLE_PINHOLE: the renders have no
    # distortion, square pixels and a centred principal point.
    for _, group in truth.images.groupby("camera"):
        pycolmap.extract_features(
            partial,
            truth.root / "images",
            image_names=group.image_name.tolist(),
            camera_mode=pycolmap.CameraMode.SINGLE,
            reader_options=pycolmap.ImageReaderOptions(camera_model="SIMPLE_PINHOLE"),
            extraction_options=pycolmap.FeatureExtractionOptions(
                type=pycolmap.FeatureExtractorType.SIFT,
                max_image_size=-1,
                sift=pycolmap.SiftExtractionOptions(max_num_features=8192),
            ),
            device=device,
        )
    _set_calibration_and_positions(partial, scene, truth)
    pycolmap.match_spatial(
        partial,
        matching_options=pycolmap.FeatureMatchingOptions(
            type=pycolmap.FeatureMatcherType.SIFT_BRUTEFORCE
        ),
        pairing_options=pycolmap.SpatialPairingOptions(
            ignore_z=False,
            max_num_neighbors=scene.neighbors,
            min_num_neighbors=0,
            max_distance=scene.neighbor_distance_m,
        ),
        verification_options=pycolmap.TwoViewGeometryOptions(
            min_num_inliers=15,
            ransac=pycolmap.RANSACOptions(max_error=2.0, confidence=0.9999),
        ),
        device=device,
    )
    partial.rename(path)


def _set_calibration_and_positions(path: Path, scene: Scene, truth: Truth) -> None:
    """The known focal lengths, and noisy positions to choose the pairs from."""
    centers = simulate_survey(scene, truth).centers
    with pycolmap.Database.open(path) as db:
        cameras = {c.camera_id: c for c in db.read_all_cameras()}
        for image in db.read_all_images():
            camera = cameras[image.camera_id]
            params = np.array(camera.params)
            params[0] = truth.focal_px[image.name]
            camera.params = params
            camera.has_prior_focal_length = True
            prior = pycolmap.PosePrior()
            prior.corr_data_id = image.data_id
            prior.position = centers[image.name]
            prior.position_covariance = np.eye(3) * scene.camera_sigma_m**2
            prior.coordinate_system = pycolmap.PosePriorCoordinateSystem.CARTESIAN
            db.write_pose_prior(prior)
        for camera in cameras.values():
            db.update_camera(camera)


def reconstruct(truth: Truth, out: Path) -> None:
    """Incremental mapping with the known intrinsics; keeps the largest model."""
    pycolmap.set_random_seed(0)
    options = pycolmap.IncrementalPipelineOptions()
    options.ba_refine_focal_length = False
    options.ba_refine_principal_point = False
    options.ba_refine_extra_params = False
    options.mapper.filter_max_reproj_error = 2.0
    (out / "mapping").mkdir(exist_ok=True)
    models = pycolmap.incremental_mapping(
        out / "database.db", truth.root / "images", out / "mapping", options=options
    )
    if not models:
        raise RuntimeError("incremental mapping produced no model: check the matches")
    model = max(models.values(), key=lambda m: m.num_reg_images())
    print(f"  {model.num_reg_images()} / {len(truth.images)} images registered")
    (out / "free").mkdir(exist_ok=True)
    model.write(out / "free")


def sample_cloud(scene: Scene, truth: Truth, out: Path) -> None:
    """Points on the true mesh around the markers, in the dataset's world frame."""
    import open3d as o3d

    path = truth.root / "3D" / "geometry" / f"{scene.dataset}.obj"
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
    points = np.asarray(mesh.sample_points_uniformly(scene.cloud_points).points)
    np.save(out / "cloud.npy", points)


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


def main() -> None:
    """Run the requested steps, skipping those already done."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("what", nargs="+", metavar="STEP|SCENE")
    parser.add_argument("--data", type=Path, default=DATA_DIR)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--force", action="store_true", help="redo finished steps")
    args = parser.parse_args()
    unknown = set(args.what) - {*STEPS, "all", *SCENES}
    if unknown:
        parser.error(f"{sorted(unknown)}: steps {STEPS} or all, scenes {list(SCENES)}")
    steps = [s for s in STEPS if s in args.what or "all" in args.what]
    scenes = [SCENES[s] for s in SCENES if s in args.what]
    if not steps or not scenes:
        parser.error("give at least one step (or all) and one scene")

    for scene in scenes:
        truth = load_truth(scene, args.data)
        out = work_dir(scene, args.data)
        out.mkdir(parents=True, exist_ok=True)
        outputs = {
            "match": "database.db",
            "map": "free/images.bin",
            "cloud": "cloud.npy",
        }
        for step in steps:
            if (out / outputs[step]).exists() and not args.force:
                print(f"{scene.name}: {step} already done")
                continue
            print(f"{scene.name}: {step} ...")
            started = time.perf_counter()
            if step == "match":
                match(scene, truth, out, getattr(pycolmap.Device, args.device))
            elif step == "map":
                reconstruct(truth, out)
            else:
                sample_cloud(scene, truth, out)
            print(f"{scene.name}: {step} done in {time.perf_counter() - started:.0f} s")


if __name__ == "__main__":
    main()
