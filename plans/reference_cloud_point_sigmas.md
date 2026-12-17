# Plan: per-point a-priori accuracy of the reference cloud

Status: **open, nothing implemented.** Builds on the `residual` option
(`"gicp"` / `"point_to_plane"`) already in `core/ref_cloud.py`.

## Why

`ReferenceCloud.sigma_ref` is one scalar for the whole cloud. A TLS survey is not
uniform: range noise and angular noise grow with range and incidence angle, so a far,
grazing return should pull the block less than a near, frontal one. Airborne LiDAR
differs in the same way between strip centre and edge.

## Where sigma_ref acts

Only in the stiffness across the surface:

$$
\sigma_{\min,j}=\sqrt{\sigma_{\text{ref},j}^2+\lambda_{1,j}},
$$

for both residuals. The tangential sigmas follow from it (GICP blend) or are
$\sigma_{\text{slack}}$ (point-to-plane). The Cauchy scale is in whitened units, so it
rescales with $\sigma_{\min,j}$ by itself. `datum_information` reads the same
covariances, so the observability report weights far points less with no change.

## Design

1. **`sigma_ref: float | np.ndarray`** on `ReferenceCloud` and `from_points`: a scalar,
   or `(N,)` per reference point, metres, positive and finite. Validated once; the
   scalar path stays as it is. `__repr__` prints the median and range for an array.
2. **Which sigma a patch gets:** that of its own sample, the one the tie point matched.
   Within a patch radius (centimetres to decimetres) the range barely changes, so an
   average over the k neighbours is not worth it.
3. **`sigmas()`** broadcasts `sigma_ref` as `(N, 1)`; nothing else changes.
4. **Optional helper, TLS only** (decision below): build the array from scanner
   positions,

   $$
   \sigma_{\text{ref},j}^2=\sigma_{\text{sys}}^2+\sigma_r^2\cos^2\theta_j
   +(r_j\,\sigma_\alpha)^2\sin^2\theta_j,
   $$

   with $r_j$ the range, $\theta_j$ the angle between beam and patch normal,
   $\sigma_r$ the range noise, $\sigma_\alpha$ the angular noise (rad), and
   $\sigma_{\text{sys}}$ the registration/georeferencing error. Range noise lies along
   the beam and contributes $\sigma_r\cos\theta$ along the normal. Angular noise lies
   across the beam and contributes $r\sigma_\alpha\sin\theta$. It needs the normals, so
   it takes a built cloud and returns a new one (`dataclasses.replace`), keeping the
   cloud immutable. Input: `(N, 3)` scanner position per point, which a merged
   multi-station cloud has only if it was exported with a scan index (E57 keeps one).
5. **Tests:** a per-point array gives $n^\top\Sigma n=\sigma_{\text{ref},j}^2+\lambda_1$
   for both residuals; wrong shape or non-positive values raise. Short, in
   `tests/test_reference_cloud.py`.
6. **Docs:** theory page §5 (sigma_ref per point, what it should contain); guide notes
   (array form, helper if added).

## Open decisions

1. **What sigma_ref should contain: double counting.** $\lambda_1$ is the measured
   scatter about the local plane, so the random range noise is already in it, and
   already grows with range. Adding the same noise again in $\sigma_{\text{ref}}$
   counts it twice. Recommendation: document $\sigma_{\text{ref},j}$ as the part the
   scatter cannot see: systematic and spatially correlated error (registration,
   georeferencing, beam footprint, range bias at grazing incidence). An a-priori noise
   model goes in only if the patch is too small or too smoothed for $\lambda_1$ to show
   it. The alternative is $\sigma_{\min}^2=\max(\sigma_{\text{ref}}^2,\lambda_1)$:
   simpler to explain, but a change to the current behaviour.
2. **The TLS helper (step 4): now, later, or never.** The array alone already allows
   any model computed outside the package. Recommendation: array now, helper only once
   it is needed on real data.
3. **Where the helper lives** if it is added: `core/ref_cloud.py` (plain numpy, keeps
   core independent) rather than a new module.

## Out of scope

- Per-point full 3×3 a-priori covariances. The residual only uses the normal
  direction, so a scalar along it is enough.
- Uncertainty of the tie point itself. The bundle already carries it through the
  reprojection residuals.

## References (to check before citing in the docs)

- D. D. Lichti, *Error modelling, calibration and analysis of an AM–CW terrestrial
  laser scanner system*, ISPRS J. 61(5), 2007.
- S. Soudarissanane, R. Lindenbergh, M. Menenti, P. Teunissen, *Scanning geometry:
  influencing factor on the quality of terrestrial laser scanning points*, ISPRS J.
  66(4), 2011.
