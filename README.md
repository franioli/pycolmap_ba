# pycolmap_ba

Custom bundle adjustment on top of pycolmap: ground control points (GCPs), image pose priors, intrinsics priors, reference-cloud constraints and posterior covariance estimation, plus an optional layer for reference systems (CRS) and survey projects.

- Code: [src/pycolmap_ba/](src/pycolmap_ba/)

## Structure

The core works on plain data (dicts, arrays, DataFrames, pycolmap objects) and imports nothing from the layers on top of it ([CLAUDE.md](CLAUDE.md) states the rule, a test enforces it).

| Module | What it is | Extra |
|---|---|---|
| `core`, `geometry` | constraints on COLMAP's own Ceres problem (markers, pose priors, intrinsics priors, reference cloud), solve, filtering, covariance; triangulation and similarity | |
| `georef` | bring a free network into the world frame | |
| `utils` | reports, export, perturbation, pre-alignment | `cloud` for export and pre-alignment |
| `plotting` | keypoints, matches, tie points, markers on the images | |
| `crs`, `project`, `collimation` | reference systems, the `Project` data container and its steps, markers from gcp-collimator | |

## Setup

```bash
uv sync                    # core: pycolmap, pyceres, pyproj, numpy, pandas, matplotlib, OpenCV
uv sync --extra cloud      # + open3d (~1 GB), for reference-cloud constraints and export
uv sync --extra examples   # cloud and what the examples/ notebooks need
```

pycolmap comes from PyPI. Feature extraction with ALIKED/LightGlue needs an ONNX-enabled build instead, linked as a local wheel: see [docs/building_pycolmap_onnx.md](docs/building_pycolmap_onnx.md).

Or skip the local build and use Docker, with CUDA and the COLMAP GUI: see [docs/docker.md](docs/docker.md).

## Tests and examples

```bash
uv run pytest
```

The tests ([tests/](tests/)) run on a synthetic pycolmap block with known truth: each one moves the block by a 7-DoF similarity the tie points cannot see, and checks that markers, camera pose priors or a reference cloud bring it back. Three notebooks walk through the same setup step by step (they need the `examples` extra):

- [synthetic_custom_bundle_adjustment.ipynb](examples/synthetic_custom_bundle_adjustment.ipynb): markers (with a sigma per marker and per axis) and camera poses;
- [synthetic_reference_cloud_bundle_adjustment.ipynb](examples/synthetic_reference_cloud_bundle_adjustment.ipynb): a LiDAR / TLS reference cloud;
- [synthetic_intrinsics_priors.ipynb](examples/synthetic_intrinsics_priors.ipynb): priors on the focal length, the principal point and `fx = fy` ([docs/intrinsics_priors.md](docs/intrinsics_priors.md)).

## Real-data examples (ENRICH)

[examples/enrich/](examples/enrich/) runs the GCP bundle adjustment on the synthetic [ENRICH](https://doi.org/10.17632/md7f7c5pzn) datasets:

- [enrich_aerial_gcp_ba.ipynb](examples/enrich/enrich_aerial_gcp_ba.ipynb): aerial nadir block, metres.
- [enrich_statue_gcp_ba.ipynb](examples/enrich/enrich_statue_gcp_ba.ipynb): close-range statue, millimetres.

[enrich_data.py](examples/enrich/enrich_data.py) is a small loader returning plain dataframes. The data is not in the repo and is not downloaded automatically (Aerial 3.8 GB, Statue 11.7 GB, Square 8.9 GB): download `ENRICH-Aerial.zip` / `ENRICH-Statue.zip` from the [project page](https://board.unimib.it/datasets/md7f7c5pzn/1) and unzip them into `examples/enrich/data/`, so that `examples/enrich/data/ENRICH-Statue/cameras.csv` exists (or symlink an existing copy there).

## Benchmarks

[benchmarks/](benchmarks/README.md) runs every feature on the full aerial (339 images) and statue (200 images) datasets and scores it against the exact truth: control points, GNSS / INS, intrinsics priors, reference cloud, pre-alignment, space resection and the posterior covariances. A smaller case, ETH3D `courtyard`, uses real photos and a real laser scan.

## Docs

Guide:
- [Building a Project](docs/project.md)
- [Intrinsics priors: usage](docs/guide/intrinsics_priors.md)
- [Space resection: usage](docs/guide/space_resection.md)
- [Implementation notes](docs/guide/implementation_notes.md): how the theory maps onto COLMAP and pyceres
- [Building pycolmap with ONNX](docs/building_pycolmap_onnx.md)
- [Docker image](docs/docker.md)

Background (theory):
- [Bundle adjustment with ground control points](docs/gcp_bundle_adjustment.md)
- [Space resection of a single image](docs/space_resection.md)
- [Priors on the intrinsics](docs/intrinsics_priors.md)
- [Reference-cloud constraints](docs/reference_cloud_bundle_adjustment.md)
- [Posterior covariance](docs/posterior_covariance.md)

Results:
- [ENRICH-Aerial and synthetic checks](docs/results/enrich.md)
- [ETH3D courtyard, a real laser scan](docs/results/eth3d.md)

## Plans

Design plans, kept apart from the docs; each says whether it is implemented.

- [Code review: fixes and simplification](plans/code_review_fixes.md)
- [ENRICH benchmark](plans/enrich_benchmark.md)
- [Upgrade to COLMAP 4.3](plans/colmap_4_3_upgrade.md)
- [Pre-alignment and reporting](plans/prealign_compatibility_and_report.md)
- [Plain objects as core inputs](plans/core_inputs.md)
- [A better package name](plans/package_name.md)
