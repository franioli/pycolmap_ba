# Benchmarks: common layout, and the ETH3D courtyard

Status: **implemented**, courtyard included ([results](../docs/results/eth3d.md)); only the
references of the full ENRICH scenes are still to be recorded. Extends `plans/enrich_benchmark.md`.

## Goal

1. Reorganise `benchmarks/` so that a new dataset is one new file, and raw data, prepared
   data and results are kept apart.
2. Add ETH3D `courtyard`: real photos against a real laser scan. ENRICH cannot show what
   scan holes, occlusions, vegetation and real image noise do to the cloud bundle.

## Part 1: layout

### Problems today

- `scenes.py`, `cases.py`, `prepare.py` and `run.py` sit in `benchmarks/enrich/`, but only
  the loading and the mesh sampling are specific to ENRICH.
- A scene must have markers: `load_truth`, `score` and all cases assume them.
- The cloud always gets artificial noise (`cloud_sigma_m` is both noise and weight).
- `data/` mixes the downloads with `work/`, the only part to copy between machines.
- `run.py` only prints: a table is lost unless it is saved as the reference.

### Code

```text
benchmarks/
  README.md             one page for all datasets
  prepare.py            match, map, cloud
  run.py                run, print, compare with the reference
  scenes.py             Scene, Truth, Survey, simulate_survey, paths
  cases.py              cases and scores
  datasets/
    __init__.py         SCENES: the scenes of every dataset
    enrich.py           ENRICH scenes, truth, samples of the mesh
    eth3d.py            ETH3D scenes, truth, thinned scan
  reference/<scene>.csv
```

A dataset file provides its scenes and two functions, nothing else (no base class):

```python
def load_truth(scene: Scene, raw: Path) -> Truth: ...
def make_cloud(scene: Scene, truth: Truth, raw: Path) -> np.ndarray: ...
```

Changes to the common code:

- `Scene` gets `load_truth`, `make_cloud`, `cloud_noise_m` (0 for a real scan) and `cases`
  (`None` runs all). Scene names do not change, so the commands stay almost the same.
- `Truth` replaces the ENRICH table `images` with `cameras: dict[str, str]` (image to camera
  name), and gets `image_dir`. `match` groups by it.
- Markers may be empty. `score` then leaves out the check-point columns, and an `Outcome`
  says explicitly that it scored itself (`resection`), instead of through an empty `check`.
- `enrich_data.py` stays in `examples/enrich/`, where the notebooks use it; only
  `datasets/enrich.py` imports it.

### Data (ignored by git)

```text
benchmarks/data/
  raw/                  downloads, never written to
    ENRICH-Aerial/  ENRICH-Statue/
    ETH3D/courtyard/{images/, dslr_calibration_undistorted/, scan_clean/}
  work/<scene>/         database.db, free/, cloud.npy: made once by prepare.py
  results/<scene>.csv   last run, written by run.py
```

- `results/` also records the pycolmap version and the commit, next to the scores. Only
  the last run is kept.
- `--data` keeps its meaning: the folder that contains `raw/`, `work/` and `results/`.
- Between machines, only `work/` has to be copied:
  `rsync -av user@workstation:<data>/work/ benchmarks/data/work/`.

Moving the existing data, on both machines and only when no run is active:

```bash
cd benchmarks/data && mkdir -p raw && mv ENRICH-* README.pdf ENRICH_data_loading_demo.py raw/
```

The databases do not store image paths, so the matching does **not** have to be redone.

## Part 2: ETH3D courtyard

### Data

| Download | Size | Contents |
|---|---|---|
| [`eth3d-undistorted-v1-courtyard.7z`](https://github.com/colmap/colmap/releases/tag/datasets-eth3d-undistorted-v1) | 306 MB | images, camera, reference poses |
| [`courtyard_scan_clean.7z`](https://www.eth3d.net/data/courtyard_scan_clean.7z) | 304 MB | two scans and their alignment |

```bash
cd benchmarks/data/raw && mkdir -p ETH3D && cd ETH3D
7z x eth3d-undistorted-v1-courtyard.7z       # ETH3D/courtyard/{images, dslr_calibration_undistorted}
7z x courtyard_scan_clean.7z                 # ETH3D/courtyard/scan_clean
```

Use COLMAP's images, not `courtyard_dslr_undistorted.7z` from the ETH3D site: that one has
several cameras with off-centre principal points and images of different sizes. Licence:
CC BY-NC-SA 4.0. Nothing of the data goes in the repository; cite Schöps et al., CVPR 2017.

### What the data looks like

Measured on the images above and on `courtyard_dslr_scan_eval.7z`, a version of the scans
with 10 % fewer points and the same alignment. With `scan_clean`, thinned to 2 cm (4.5 M
points), 87 % of the reference tie points are within 5 cm.

| | |
|---|---|
| Images | 38, one camera, 6120 x 4080, f = 3410 px, centred, no distortion |
| Block | camera centres within 12 x 9 x 0.2 m; the scene is about 32 x 23 x 18 m |
| Scans | 17.5 and 17.0 M points, already thinned by ETH3D; median spacing 4 to 5 mm |
| Scan to scan | plane distance 0.6 mm median, 3.4 mm at 95 % (dense parts only) |
| Reference tie points to scan | 13 mm median, 32 mm at 75 %, 116 mm at 90 % |
| Reference reprojection error | 0.84 px |

- `scan_alignment.mlp` moves each scan into the frame of the reference poses.
- About 18 % of the reference tie points are more than 5 cm from the scan. This is what
  ENRICH lacks: many points without a correct match.

### What it can and cannot prove

- **It can show** that the cloud bundle finds the right pose and focal length on real data,
  from a displaced start, and how optimistic its covariances are.
- **It cannot prove absolute accuracy.** The ETH3D poses were themselves aligned to these
  scans, so they are not independent of the cloud. Errors of a few millimetres are at the
  level of the reference itself.
- There are no markers. Simulating them from the reference poses would add no information,
  so the marker cases are not run.

### Implementation (`datasets/eth3d.py`)

- **Truth**: read `dslr_calibration_undistorted` with pycolmap; poses, centres and focal
  length come from it. Image names must match those in the database. Check on loading that
  there are 38 images and one centred camera with `fx = fy`.
- **Matching**: as now, with `SIMPLE_PINHOLE` (same model as the reference, and the cases
  assume that the focal length is the first parameter). All pairs: 38 images are few.
- **Cloud**: apply the transforms of the `.mlp`, join the scans, one point per 2 cm voxel:
  at least 2.7 M points, like the clouds of the ENRICH scenes.
- **Start**: as in ENRICH, the free network moved onto noisy camera positions.

Settings, unchanged after the first run:

| Setting | Value | Why |
|---|---|---|
| `camera_sigma_m` | 0.02 | a small, realistic offset at the start |
| `attitude_sigma_deg` | 0.05 | as for the statue |
| `cloud_sigma_m` (weight) | 0.003 | scan-to-scan distance at 95 % |
| `cloud_noise_m` | 0 | the scan has its own noise |
| `cloud_gates_m` | 0.20, 0.10, 0.05 | the last one keeps about 82 % of the reference points |
| `cell_m` | 0.5 | footprint check |
| `start_shift_m` | 1.0 | outside the first gate, so ICP is needed |
| `voxels_m` | 0.4, 0.2, 0.1, 0.05 | |

### Cases

| Case | Question on real data |
|---|---|
| `free_network` | the starting error |
| `gnss` | the block without the cloud: does the cloud improve on it? |
| `cloud` | right pose with a cloud as only datum |
| `cloud_point_to_plane` | same, other residual |
| `cloud_self_calibration` | focal length recovered from 0.2 % wrong |
| `cloud_prealign` | mismatch noticed, ICP and bundle recover it |

Scores: camera centres, rotations, focal length, sigma0 ratio and `centre_chi2`. New for all
cloud cases: the fraction of tie points matched to the cloud, to notice a bundle that looks
fine because it dropped most of its matches.

## Order of work

0. **Finish the ENRICH run on the workstation first**, and record its reference with the
   present code. It is the baseline for step 1.
1. Layout only, no change in behaviour. Move the data.
2. Optional markers, separate noise and weight, `results/`.
3. ETH3D: loader, matching, first run. Settle the values above, then record the reference.
4. Docs: one `benchmarks/README.md`; the new paths in `.gitignore`, `docs/results/enrich.md`
   and `plans/enrich_benchmark.md`. Results of courtyard in `docs/results/eth3d.md`.

Steps 1 and 2 are one commit, steps 3 and 4 another.

## Verification

- After step 2, `aerial-nadir` and `statue-half` give the same scores as before, to within
  the solver's last digits, on the same databases. `aerial` and `statue` too.
- `match` on courtyard registers 38 of 38 images.
- Loader check: the reference poses and points reproject with 0.84 px, and the median
  distance from its tie points to the joined cloud is about 13 mm. A wrong transform or
  image order fails this at once.
- `cloud_prealign` ends at the same poses as `cloud`.
- `ruff check benchmarks`, and `run.py` exits with 0 against the new references.

## Not included

- Other ETH3D scenes. `facade` (nearly flat, a hard case for the cloud) is the next
  candidate, if courtyard proves useful: with this layout it is one more `Scene`.
- The other datasets on the COLMAP release page: video, panoramas, or a "truth" made by
  COLMAP itself.
- Automatic downloads: two archives, fetched once.
- A Belvedere block with surveyed targets and a scan. It would be the best real test,
  because its check points do not depend on the cloud.
