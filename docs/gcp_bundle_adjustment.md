# Bundle adjustment with ground control points

## 1. What a GCP is

A ground control point is a tie point with two independent kinds of information:

| | Information | Residual | Units |
|---|---|---|---|
| 1 | image measurements $(u,v)$ | reprojection | px |
| 2 | surveyed coordinate $\tilde X$ with covariance | position prior | m |

Only (2) is new to structure from motion, and it is a 3-residual Gaussian prior. A
point with only (1) is a tie point; with both, a control point.

## 2. Objective

With $\theta=\{T_i,K,X_j\}$ the poses, intrinsics and points:

$$
J(\theta)=\sum_{ij}\rho\big(\lVert \pi(K,T_i,X_j)-x_{ij}\rVert^2_{\Sigma_{\text{tie}}}\big)
+\sum_{g,i}\rho\big(\lVert \pi(K,T_i,X_g)-x_{gi}\rVert^2_{\Sigma_{\text{mark}}}\big)
+\sum_{g\in\mathcal C}\lVert X_g-\tilde X_g\rVert^2_{\Sigma_{\text{gcp}}}
$$

$\mathcal C$ is the control set; check points add their marks but not the prior
(§6). $\lVert r\rVert^2_\Sigma=r^\top\Sigma^{-1}r$.

## 3. Weighting

The terms are in px² and m²: summed raw they are meaningless. Whitening with
$A=\operatorname{chol}(\Sigma^{-1})^\top$, $r\mapsto Ar$, makes each term a count
of standard deviations: 2 cm against $\sigma=2$ cm and 1 px against $\sigma=1$ px
both give 1. Any square root of $\Sigma^{-1}$ gives the same cost and estimate.

For a Gaussian prior, $\tfrac12\lVert X-\tilde X\rVert^2_\Sigma$ is the negative
log-likelihood: the adjustment is a maximum-likelihood estimate, and $J$ at the
optimum is $\chi^2$-distributed.

## 4. Weighting against a unit-weight block

If one group, the tie points, enters with unit weight (an implicit
$\sigma_{\text{tie}}=1$ px), scale $J$ by $\sigma_{\text{tie}}^2$; the minimum does
not move:

$$
\sigma_{\text{tie}}^2J=\sum r_{\text{tie}}^2
+\sum\Big(\frac{r_{\text{mark}}}{\sigma_{\text{mark}}/\sigma_{\text{tie}}}\Big)^2
+\sum\Big(\frac{r_{\text{world}}}{\sigma_{\text{gcp}}/\sigma_{\text{tie}}}\Big)^2
$$

Every other sigma is expressed in units of $\sigma_{\text{tie}}$. Leaving out the
division over-weights the other groups by $1/\sigma_{\text{tie}}^2$. The odd units
of $\sigma_{\text{gcp}}/\sigma_{\text{tie}}$ (m/px) are harmless.

## 5. Choosing the sigmas

Only ratios matter.

| Term | Source |
|---|---|
| $\sigma_{\text{tie}}$ | feature localisation, 0.3–1 px |
| $\sigma_{\text{mark}}$ | how precisely the target is identified |
| $\sigma_{\text{gcp}}$ | what the survey achieved (RTK GNSS ≈ 1–3 cm) |

- **Use the real survey accuracy.** Over-tight control forces the block onto survey
  noise and degrades the check points.
- **Anisotropic where justified:** GNSS height is 1.5–2× worse than planimetry, so
  $\Sigma=\operatorname{diag}(\sigma_{xy}^2,\sigma_{xy}^2,\sigma_z^2)$.
- **Mixed quality:** each marker gets its own sigma. An over-trusted marker pulls the
  block towards its error.
- **Sanity check** with the ground sample distance $\text{GSD}=H/f$ (distance over
  focal length in px): $\sigma_{\text{gcp}}/\text{GSD}$ should be comparable to
  $\sigma_{\text{mark}}$. Much smaller, the control overrides the imagery; much larger,
  it is decoration.
- **Heights** are determined to about $\text{GSD}\cdot H/B$ ($B$: base), several times
  worse than planimetry: do not judge $\sigma_z$ by the GSD.

## 6. Datum, self-calibration and check points

- A free network is defined up to a 7-DoF similarity. Reprojection errors are blind
  to it: $J^\top J$ is rank-deficient by 7.
- Three or more non-collinear control points fix the datum. Along the gauge
  directions only the control has curvature, so any non-zero weight pins them;
  weights matter only where control competes with the imagery.
- The adjustment is a local optimiser: bring the free network close first, with a
  similarity fitted to point pairs (camera centres and their surveyed positions,
  triangulated markers and their coordinates). Two centres fix translation, scale and
  two rotations; one more point off their line fixes the rotation about the baseline.
- On a flat block the focal length trades against depth: the tie points cannot
  determine it, and a wrong focal fits them as well as the right one. Control, or a
  reference surface, breaks the trade.
- **Check points** enter with their marks but without their prior. Their error is the
  only unbiased accuracy estimate; control residuals always flatter. Hold out about a
  third. A marker seen in one image cannot be triangulated, so it cannot be a check
  point.
- **A control point seen in one image** adds 2 image and 3 prior equations for 3
  unknowns: 2 net constraints on the pose of that image, as in a space resection. Its
  position along the ray comes from the survey alone, and no other image checks the
  mark: judge it by its pixel residual, best before using it as control.

## 7. References

- Triggs, McLauchlan, Hartley, Fitzgibbon, *Bundle Adjustment — A Modern Synthesis*,
  Vision Algorithms 1999/2000. Gauge freedom and weighting.
- Förstner & Wrobel, *Photogrammetric Computer Vision*, Springer 2016. Statistical
  formulation, variance components, datum.
- Luhmann, Robson, Kyle, Boehm, *Close-Range Photogrammetry and 3D Imaging*. Control
  and check points, base-to-height ratio.
- Schönberger & Frahm, *Structure-from-Motion Revisited*, CVPR 2016.
