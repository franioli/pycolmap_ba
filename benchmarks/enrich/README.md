# ENRICH benchmark

Runs every feature of `pycolmap_ba` on the synthetic
[ENRICH](https://doi.org/10.17632/md7f7c5pzn) datasets and scores it against their exact
truth. The images are matched once; the benchmark itself takes minutes.

## 1. Data

Download `ENRICH-Aerial.zip` and `ENRICH-Statue.zip` from the
[project page](https://board.unimib.it/datasets/md7f7c5pzn/1) and unzip them into
`benchmarks/data/` (ignored by git), or pass another folder with `--data`:

```text
benchmarks/data/ENRICH-Aerial/{images/, 3D/geometry/, cameras.csv, gcp_*.csv}
benchmarks/data/ENRICH-Statue/...
benchmarks/data/work/<scene>/       # written by prepare.py
```

## 2. Preparation, once

```bash
uv sync --extra examples
uv run python benchmarks/enrich/prepare.py match aerial statue       # slow: use a GPU
uv run python benchmarks/enrich/prepare.py map cloud aerial statue
```

`match` uses the GPU if pycolmap was built with CUDA (the [Docker image](../../docs/docker.md)
is). It can run on another machine: copy `work/<scene>/database.db` back. Finished steps
are skipped; `--force` redoes them.

## 3. Run

```bash
uv run python benchmarks/enrich/run.py                              # aerial and statue
uv run python benchmarks/enrich/run.py aerial-nadir --cases gcp cloud
uv run python benchmarks/enrich/run.py --seeds 5                    # average the survey noise
uv run python benchmarks/enrich/run.py --update                     # accept as reference
```

It exits with an error if a case raises, or if its check-point, camera-centre or rotation
error exceeds `reference/<scene>.csv` by more than 25 %.

Scenes: `aerial` (339 images, 6 cameras), `statue` (200 images, 4 cameras), and the quick
subsets `aerial-nadir` (39) and `statue-half` (100).

## Cases

All start from the same free network, moved onto noisy GNSS positions.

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
- `s0 ratio`: a-posteriori sigma0 over the assumed 0.5 px; 1 if that was right.
- `chi2 chk`, `chi2 cam`: squared error over the variance the bundle predicts; 1 if the
  posterior covariance is right, above 1 if it is optimistic. It is optimistic with a
  cloud, whose matches are not independent. A single run scatters: use `--seeds`.
