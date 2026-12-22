# Results on ENRICH-Aerial and synthetic checks

Numbers measured with this package. The theory they illustrate is in the background
docs.

## GCP bundle adjustment (nadir-2 subblock)

**GSD check** ([theory §5](../gcp_bundle_adjustment.md#5-choosing-the-sigmas)):
$H=172.5$ m, $f=5865$ px, GSD 2.94 cm/px.

| sigma | ground or image equivalent |
|---|---|
| tie 0.5 px | 1.47 cm |
| mark 1.0 px | 2.94 cm |
| survey 2 cm | 0.68 px |

**Flat-block self-calibration:** free-network self-calibration ran to
$f_x=3227.6$, $f_y=3818.1$ px at 0.820 px reprojection, the same as the correct model.

**Dataset caveat.** Fitting $f,c_x,c_y$ to `cameras.csv`, `gcp_list.csv` and
`gcp_images_list.csv` gives $f=5865.177$, $c=(3008.0, 2008.0)$ at 0.0011 px RMS. The
nominal render focal 5882 leaves 5.47 px even with the principal point free: the marks
were generated with a focal about 0.29 % shorter. Fixing the camera at 5882 leaves a
systematic ~5.5 px (≈16 cm) in the marker residuals.

## Reference-cloud bundle adjustment (nadir-2)

Free network aligned to noisy camera priors, then adjusted with no ground control;
the cloud is the ground-truth mesh sampled to 5 M points with 2 cm noise. All 26
markers are check points.

| | check-point 3D RMSE | camera-centre RMSE |
|---|---|---|
| GCP bundle (18 control, 8 check) | 1.29 cm (n=8) | 1.82 cm |
| reference cloud, no control | **1.02 cm** (n=26) | 1.78 cm |

**Self-calibration:** focal scaled by +2 % (5865.181 → 5982.485 px) before adjusting.

| | recovered focal | check points | camera centres |
|---|---|---|---|
| refinement off | 5982.485 (+117.304) | 32.08 cm | 318.61 cm |
| refinement on | 5864.874 (**−0.307**) | **1.10 cm** | 1.75 cm |

With the focal frozen wrong, the cameras absorb the error by moving 3.18 m up. The
camera-centre residual is not independent (the block was aligned to the prior
centres); the check points are.

**Correspondence:** fraction of reassigned tie points per pass 100 % → 9.4 % → 1.5 % →
1.1 %. Point-to-sample distance stayed at 0.213 m every pass; point-to-plane went
0.025 → 0.011 m.

**Time per pass:** 8–14 s for 221 660 tie-point and ~17 500 cloud blocks; the
correspondence search is negligible (5 M-point index 0.3 s, 43 k queries 0.02 s).

Caveat: the cloud is synthetic (perfectly registered, no occlusion or vegetation, from
the same model as the images). It tests the estimator, not robustness on real data.

## Synthetic checks

- **Eigenvalues as variances:** on a plane, a 0.5 m tangential displacement costs 10.1
  with the raw-$\lambda$ form and 0.05 with the GICP form (200×).
- **Datum observability** (1/√λ of the information matrix):

| Scene | weak modes | strong modes |
|---|---|---|
| plane only | tx, ty, rz, scale ≈ 30 mm | tz, rx, ry ≈ 0.4 mm |
| plane + 2 façades | none | all ≤ 18 mm, most < 1 mm |

## Benchmark, quick subsets

One survey realisation (seed 0), December 2026; code and cases in
[benchmarks/enrich](../../benchmarks/enrich/README.md), all values in its `reference/`
folder. RMSE in mm, check points and camera centres against the exact truth.

| Case | aerial-nadir: check 3D | centres | statue-half: check 3D | centres |
|---|---|---|---|---|
| GCP | 106.6 | 58.8 | 1.4 | 7.9 |
| GCP, 5 % of the marks 50 px off | 105.1 | 57.9 | 1.4 | 7.9 |
| GNSS | 131.7 | 47.2 | 1.2 | 3.8 |
| reference cloud only | 131.1 | 13.6 | 0.2 | 0.9 |
| GCP, GNSS, cloud, focal free | 91.1 | 12.6 | 0.3 | 0.8 |

- The aerial check points are seen in few images with 1 px marks: their error is mostly
  that of their own triangulation, as the camera centres show.
- **Posterior covariance.** The squared error of the check points over its predicted
  variance is 1.04 (aerial, GCP), and 0.98 for the centres from space resection: the
  covariances predict the real errors. With a reference cloud they are optimistic (2.6
  for the aerial centres, 28 for the statue's), because the matches are not independent.
