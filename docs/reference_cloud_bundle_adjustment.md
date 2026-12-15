# Bundle adjustment constrained by a reference cloud

## 1. Purpose

A georeferenced, scaled LiDAR or TLS survey is a third kind of anchor, next to
markers and pose priors: every tie point should lie on the surface the scanner
measured. That gives:

| Effect | Mechanism |
|---|---|
| **Datum** without a GCP survey | the cloud is already in the target frame and scale |
| **Self-calibration** | a wrong focal or distortion bends the sparse cloud; the reference surface is undeformed, so the residuals are the correction signal |

On a flat block the focal length trades against depth. A reference surface breaks the
trade: a focal error does not only rescale the block, it curves it.

## 2. The residual

**Not point-to-point.** A cloud samples a surface; the correspondent of a tie point
lies on the surface, almost never on a sample. Snapping to the nearest sample biases
each point by about half the point spacing and pulls it tangentially: a systematic
lateral distortion, the very error self-calibration should remove.

**GICP form** (Segal 2009, Magnusson 2009). Each reference point carries the
distribution of its neighbourhood, and the residual is the Mahalanobis distance to it.
The eigenvalues $\lambda_1\le\lambda_2\le\lambda_3$ of the neighbourhood covariance
decide which directions are free; they are not used as variances:

$$
\Sigma_j=V\operatorname{diag}(\sigma_1^2,\sigma_2^2,\sigma_3^2)V^\top,\qquad
\sigma_i=\sigma_{\min}\Big(\frac{\sigma_{\text{slack}}}{\sigma_{\min}}\Big)^{t_i},
$$
$$
t_i=\sqrt{\frac{\lambda_i-\lambda_1}{\lambda_3-\lambda_1}},\qquad
\sigma_{\min}=\sqrt{\sigma_{\text{ref}}^2+\lambda_1}
$$

| Patch | $\lambda$ | $\sigma$ | Behaviour |
|---|---|---|---|
| plane | $(\epsilon,\ell,\ell)$ | $(\sigma_{\min},\sigma_{\text{slack}},\sigma_{\text{slack}})$ | point-to-plane, free to slide |
| breakline | $(\epsilon,\epsilon,\ell)$ | $(\sigma_{\min},\sigma_{\min},\sigma_{\text{slack}})$ | stiff in 2 directions |
| blob (vegetation) | $(\ell,\ell,\ell)$ | all slack | no information |

Using $\lambda_i$ as variances measures the patch radius, not the freedom to slide,
and brings the tangential pull back. Because a planar patch is soft tangentially, a
correspondence only has to find the right patch, not the right point.

## 3. Correspondence

Find correspondences once per pass, never inside a solve: a trust-region solver
assumes a fixed cost, and changing it between evaluations makes steps incomparable.
Alternate as in ICP: freeze correspondences, solve to convergence, search again.

- **Converged** when the assignment stops changing (the fraction of tie points whose
  patch changed), not when the cost does.
- **Report the distance to the local plane,** not to the matched sample: the latter
  has a floor of about half the point spacing and hides both convergence and
  divergence.

## 4. Datum observability

A flat scene fixes height, roll and pitch and leaves easting, northing and yaw free,
however dense the cloud. Normal diversity (façades, slopes, kerbs) breaks this, not
density. Measure it: with whitener $A_j=\operatorname{chol}(\Sigma_j^{-1})$ and the
Jacobian with respect to a 7-DoF similarity about the centroid $c$,

$$
J_j=A_j\big[\,I\;\;-[X_j-c]_\times\;\;(X_j-c)\,\big]/L,\qquad H=\sum_jJ_j^\top J_j,
$$

with $L$ the RMS distance from the centroid, $1/\sqrt{\lambda(H)}$ is how far the block
can still move, at its edge, in each mode. Keep other datum information (pose priors,
markers) for weak modes.

## 5. Gating and weighting

Tie points sit on texture, which may be vegetation, moving objects or edges rather
than the scanned surface. Reject:

- correspondences farther than the **initial** misalignment (a tighter gate leaves the
  block unable to pull itself in);
- rough patches (vegetation is decimetres rough, a façade millimetres);
- short tracks, poorly triangulated;
- patches with too few neighbours, whose covariance is meaningless.

Use a robust loss: a single gross correspondence otherwise drags the datum. A
planarity gate is the wrong tool: breaklines are worth keeping, and planarity does not
protect the horizontal datum.

$\sigma_{\text{ref}}$ is the real accuracy of the cloud; tighter forces the block onto
survey noise and, through $\sigma_{\min}$, increases the tangential leak.
$\sigma_{\text{slack}}/\sigma_{\text{ref}}$ is the dynamic range: 500–1000 is
comfortable, $10^6$ ill-conditioned.

## 6. Pitfalls

1. Eigenvalues as variances: tangential pull, while the block still looks converged.
2. Point-to-sample distance as fit quality.
3. Correspondences refreshed inside the solve.
4. A fixed datum assumed from many constraints: density is not diversity.
5. Constraining before aligning: from an arbitrary datum every correspondence is noise.

## 7. Alternatives

| Approach | Appeal | Cost |
|---|---|---|
| signed distance field: residual is the interpolated distance | smooth, no correspondence | a 3D grid and its interpolation |
| point-to-mesh | exact surface distance | needs a meshable reference |
| image-space depth | couples to the intrinsics directly | correspondence must follow the poses |

## 8. References

- A. Segal, D. Haehnel, S. Thrun, *Generalized-ICP*, RSS 2009.
- M. Magnusson, *The Three-Dimensional Normal-Distributions Transform*, PhD thesis,
  Örebro, 2009.
- M. Weinmann et al., *Semantic point cloud interpretation based on optimal
  neighborhoods*, ISPRS J. 2015.
