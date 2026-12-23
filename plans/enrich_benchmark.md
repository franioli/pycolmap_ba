# ENRICH benchmark

Status: **implemented** in `benchmarks/` (layout: `plans/benchmarks_layout_and_eth3d.md`); the reference results of the full scenes
are still to be recorded (they need the matching, on a machine with a GPU).

## Goal

Run every feature on real images with exact truth, to catch what the synthetic tests
cannot: large problems, real matches, outliers. Code in the repository, data downloaded.

## Design

- **Scenes.** `aerial` (339 images, 6 cameras, nadir and oblique, 26 markers) and `statue`
  (200 images, 4 cameras, close range, 12 markers), with every camera.
  `aerial-nadir` and `statue-half` are quick subsets for development.
- **Preparation, once** (`prepare.py`): features and matches (GPU, `database.db`), free
  network, and samples of the true mesh as reference cloud. Matching quality is not under
  test, so the database is reused.
- **Survey** (`scenes.py`): the truth plus Gaussian noise. The cases never see the truth.
- **Cases** (`cases.py`): one per feature, all from the same free network.
- **Scores**: check points, camera centres, rotations and focal lengths against the truth.
  Also the normalised squared error (chi2) of check points and centres: about 1 if the
  posterior covariance predicts the real errors.
- **Regression**: `reference/<scene>.csv` is in the repository; a run fails if an error
  exceeds its reference by 25 %, or a case raises.
