# Space resection of a single image

The pose of one image from points with known world coordinates, with the intrinsics
fixed.

## 1. Model

Unknowns: the rotation $R$ (3) and the camera centre $C$ (3). Minimised:

$$
\sum_i \rho\!\left(\lVert u_i - \pi(R\,(\hat X_i - C)) \rVert^2_{S_i}\right)
+ \lVert C - \hat C \rVert^2_{\Sigma_C},
\qquad
S_i = \sigma_{px}^2 I + J_i\, \Sigma_i\, J_i^\top
$$

$u_i$ is the mark, $\hat X_i$ the surveyed coordinate with covariance $\Sigma_i$,
$\hat C$ an optional prior position (GNSS), $\pi$ the camera model with distortion,
$J_i$ the derivative of the projection with respect to the point, and $\rho$ the Cauchy
loss. An attitude prior adds a term on the rotation from $\hat R$ to $R$. The rotation
is updated as $R = \exp([\omega]_\times) R_0$: always a rotation, with three unknowns.

The [bundle](gcp_bundle_adjustment.md) estimates the points $X_i$ too, with a prior of
covariance $\Sigma_i$. Eliminating them gives $S_i$ to first order, so without the
robust loss the pose is the same as long as $\Sigma_i$ is small against the distance to
the camera. The loss differs: here it acts on the mark and survey errors together, in
the bundle on the mark alone. $S_i$ depends on the pose, so it is updated between
solutions.

## 2. Redundancy

Each control point adds 2 equations, so
$r = 2n + 3\,[\text{position}] + 3\,[\text{attitude}] - 6$.

| Control points | Prior position | $r$ | |
|---|---|---|---|
| 3 | no | 0 | up to four solutions (Fischler and Bolles 1981): needs a start |
| 4 | no | 2 | |
| 2 | yes | 1 | a blunder can be detected at best, not located |
| 3 | yes | 3 | |

Points close together, or in line with the camera, determine the pose badly whatever $r$
is. The covariance shows it.

## 3. Starting pose

- Prior position and two or more points: with $C$ known, only the rotation that aligns
  the image rays with the directions $\hat X_i - \hat C$ is missing. It has a closed form
  (Wahba 1965; Kabsch 1976).
- Four or more points: a minimal solver in RANSAC, which survives a blunder.

If both apply, both are refined and the lower cost is kept.

## 4. Covariance

$\Sigma = (J^\top J)^{-1}$ of the whitened problem at the solution. The survey accuracy
is propagated into the pose through $S_i$. It follows from the input sigmas and is
not scaled by $\hat\sigma_0$, which is unreliable with so little redundancy.

## References

- Fischler, M. and Bolles, R. (1981). Random sample consensus. Comm. ACM 24(6).
- Kabsch, W. (1976). A solution for the best rotation to relate two sets of vectors.
  Acta Cryst. A32.
- Kraus, K. *Photogrammetry*, vol. 1 (spatial resection).
- Wahba, G. (1965). A least squares estimate of satellite attitude. SIAM Review 7(3).
