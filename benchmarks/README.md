# Benchmarks

Runs the features of `pycolmap_ba` on large datasets and scores them against a reference.
Images are matched once; the benchmark itself takes minutes.

| Dataset | Scenes | Reference |
|---|---|---|
| [ENRICH](https://doi.org/10.17632/md7f7c5pzn), synthetic | `aerial` (339 images, 6 cameras), `statue` (200, 4 cameras); quick subsets `aerial-nadir` (39), `statue-half` (100) | exact poses, markers and surface |
| [ETH3D](https://www.eth3d.net), real | `courtyard` (38 images) | laser scans, and poses aligned to them: consistent to millimetres, but not independent of the cloud |

## 1. Data

Everything is in `benchmarks/data/` (ignored by git), or in the folder given with `--data`:

```text
data/raw/ENRICH-Aerial/{images/, 3D/geometry/, cameras.csv, gcp_*.csv}
data/raw/ENRICH-Statue/...
data/raw/ETH3D/courtyard/{images/, dslr_calibration_undistorted/, scan_clean/}
data/work/<scene>/         # database, free network, cloud: written by prepare.py
data/results/<scene>.csv   # last results: written by run.py
```

- **ENRICH**: `ENRICH-Aerial.zip` and `ENRICH-Statue.zip` from the
  [project page](https://board.unimib.it/datasets/md7f7c5pzn/1), unzipped in `raw/`.
- **ETH3D** (CC BY-NC-SA 4.0): in `raw/ETH3D/`, unpack
  [`eth3d-undistorted-v1-courtyard.7z`](https://github.com/colmap/colmap/releases/tag/datasets-eth3d-undistorted-v1)
  and [`courtyard_scan_clean.7z`](https://www.eth3d.net/data/courtyard_scan_clean.7z).
  The undistorted images of the ETH3D site do not work: they have several cameras, not
  centred.

## 2. Preparation, once

```bash
uv sync --extra examples
uv run python benchmarks/prepare.py match aerial statue courtyard       # slow: use a GPU
uv run python benchmarks/prepare.py map cloud aerial statue courtyard
```

`match` uses the GPU if pycolmap was built with CUDA. The one on PyPI is not; replace it,
and then call `.venv/bin/python` instead of `uv run`, which would put it back:

```bash
uv pip uninstall pycolmap && uv pip install --reinstall pycolmap-cuda12==4.2.1
```

It can run on another machine: only `work/` has to be copied. Finished steps are skipped;
`--force` redoes them.

## 3. Run

```bash
uv run python benchmarks/run.py                              # the full scenes
uv run python benchmarks/run.py aerial-nadir --cases gcp cloud
uv run python benchmarks/run.py --seeds 5                    # average the survey noise
uv run python benchmarks/run.py --update                     # accept as reference
```

It exits with an error if a case raises, or if its check-point, camera-centre or rotation
error exceeds `reference/<scene>.csv` by more than 25 %.

## Adding a dataset

One module in `datasets/` with its `SCENES`, a function that reads the truth and one that
returns the cloud. Markers are optional. Images must be free of distortion, with a centred
principal point.

## Cases

All start from the same free network, moved onto noisy GNSS positions. `courtyard` has no
markers, so it runs only `free_network`, `gnss` and the `cloud` cases.

| Case | What it tests |
|---|---|
| `free_network` | the starting point, no adjustment |
| `gcp` | control points, known focal lengths |
| `gcp_self_calibration` | control points recover focal lengths 1 % wrong |
| `gcp_minimal` | three control points, all the others check |
| `gcp_blunder` | 5 % of the control marks 50 px off: robust loss |
| `gnss`, `gnss_ins` | camera positions; positions and attitudes |
| `intrinsics_prior` | focal lengths 1 % wrong, held by a calibration good to 0.02 % |
| `cloud`, `cloud_point_to_plane` | the reference cloud as only datum, both residuals |
| `cloud_self_calibration` | the cloud recovers focal lengths 0.2 % wrong |
| `cloud_prealign` | the block starts out of reach: check, ICP, bundle |
| `everything` | control points, GNSS, cloud and self-calibration together |
| `resection` | each image alone, from its markers and GNSS position |

## Reading the table

- `check xy / z / 3D`: RMSE of the markers not used as control, mm. Their marks carry 1 px
  of noise, so with few images per marker this is mostly triangulation noise.
- `centre`, `rot deg`, `focal ppm`: camera errors against the truth (largest focal error).
- `matched`: fraction of the tie points matched to the cloud in the last pass.
- `s0 ratio`: a-posteriori sigma0 over the assumed 0.5 px; 1 if that was right.
- `chi2 chk`, `chi2 cam`: squared error over the variance the bundle predicts; 1 if the
  posterior covariance is right, above 1 if it is optimistic. It is optimistic with a
  cloud, whose matches are not independent. A single run scatters: use `--seeds`.
  On `courtyard` it only shows the error of the reference poses
  ([results](../docs/results/eth3d.md)).
