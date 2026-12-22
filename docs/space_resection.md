# Space resection of a single image

The pose of one image from points with known world coordinates, with the intrinsics
fixed. Each constraint has the weight it has in the
[bundle](gcp_bundle_adjustment.md).

## 1. Model

Unknowns: the rotation $R$ (3), the camera centre $C$ (3) and the control points $X_i$
(3 each). Minimised:

$$
\sum_i \rho\!\left(\frac{\lVert u_i - \pi(R\,(X_i - C)) \rVert^2}{\sigma_{px}^2}\right)
+ \sum_i \lVert X_i - \hat X_i \rVert^2_{\Sigma_i}
+ \lVert C - \hat C \rVert^2_{\Sigma_C}
$$

$u_i$ is the mark, $\hat X_i$ the surveyed coordinate, $\hat C$ an optional prior
position (GNSS), $\pi$ the camera model with distortion and $\rho$ the Cauchy loss. An
attitude prior adds a term on the rotation from $\hat R$ to $R$. The rotation is updated
as $R = \exp([\omega]_\times) R_0$: always a rotation, with three unknowns.

## 2. Redundancy

Each control point adds 2 image and 3 survey equations for 3 unknowns, so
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

$\Sigma = (J^\top J)^{-1}$ of the whitened problem at the solution, points included, so
the survey accuracy is propagated into the pose. It follows from the input sigmas and is
not scaled by $\hat\sigma_0$, which is unreliable with so little redundancy.

## References

- Fischler, M. and Bolles, R. (1981). Random sample consensus. Comm. ACM 24(6).
- Kabsch, W. (1976). A solution for the best rotation to relate two sets of vectors.
  Acta Cryst. A32.
- Kraus, K. *Photogrammetry*, vol. 1 (spatial resection).
- Wahba, G. (1965). A least squares estimate of satellite attitude. SIAM Review 7(3).
