# Posterior covariance

Assumes the weighting of [GCP bundle adjustment](gcp_bundle_adjustment.md) §3–4.

## 1. Cofactor, not covariance

Inverting the normal matrix gives the **cofactor matrix**

$$
Q_{xx}=(A^\top PA)^{-1},
$$

the covariance only if $P$ used the true observation variances. The assumed sigmas
are a guess; the posterior covariance is

$$
\hat\Sigma_{xx}=\hat\sigma_0^2\,Q_{xx},\qquad
\hat\sigma_0^2=\frac{v^\top Pv}{r},\quad r=n_{\text{eq}}-n_{\text{unk}}+n_{\text{datum}}
$$

(variance-component estimation; Förstner & Wrobel §2.4, §4.2; Koch ch. 3). Reading
$Q$ as a covariance in metres understates the uncertainty by $1/\hat\sigma_0$.

## 2. Independent of the unit weight

With the tie points at unit weight, every residual and Jacobian is scaled by
$\sigma_{\text{tie}}$, so

$$
Q=\frac{Q_{\text{true}}}{\sigma_{\text{tie}}^2},\qquad
\hat\sigma_0^2=\sigma_{\text{tie}}^2\,\hat\sigma_{0,\text{true}}^2
\quad\Rightarrow\quad
\hat\sigma_0^2\,Q=\hat\Sigma_{xx}.
$$

The factors cancel: no further unit conversion is needed, whatever
$\sigma_{\text{tie}}$ is. Scalar check, $n$ observations of one unknown with sample
variance $s^2$:

| | canonical ($P=1/\sigma_a^2$) | unit weight ($\sigma_a=\sigma_{\text{tie}}$) |
|---|---|---|
| $Q$ | $\sigma_a^2/n$ | $1/n$ |
| $\hat\sigma_0^2$ | $s^2/\sigma_a^2$ | $s^2$ |
| product | $s^2/n$ | $s^2/n$ |

## 3. $\hat\sigma_0$ from exact residuals

Sum the squared residuals themselves, not a per-point mean error. For isotropic 2D
Gaussian noise $|r|$ is Rayleigh-distributed and
$(\mathbb E|r|)^2/\mathbb E|r|^2=\pi/4$: a mean-based sum understates $\hat\sigma_0$
by about 11 % and the covariance by about 21 %.

## 4. Camera centre

The centre is $C=-R^\top t$. With a quaternion whose tangent increment is a half
angle, $R'=\exp([2\,\delta\omega]_\times)R$ and $t'=t+\delta t$, so

$$
J=-R^\top\big[\,2[t]_\times\;\big|\;I\,\big],\qquad
\Sigma_C=R^\top\Big(4[t]_\times\Sigma_{\omega\omega}[t]_\times^\top
+2[t]_\times\Sigma_{\omega t}+2\Sigma_{\omega t}^\top[t]_\times^\top
+\Sigma_{tt}\Big)R.
$$

Keep the full 6×6. With $|t|$ of hundreds of metres, the rotation and cross terms are
the same order as the translation term, and dropping them is not conservative. The
factor 2 depends on the parameterisation; check it against the solver's tangent
convention.

## 5. Points and markers are different statistics

- A **point** covariance is conditional on all poses and intrinsics held fixed
  ($H_{pp}^{-1}$): optimistic, but the right quantity for "how well do these rays
  intersect", e.g. to filter points.
- A **marker** covariance is marginal over everything else (from the Schur complement)
  and reads as an accuracy.

Do not compare the two on the same scale.

## 6. References

- Förstner & Wrobel, *Photogrammetric Computer Vision*, Springer 2016, §2.4, §4.2.
- Koch, *Parameter Estimation and Hypothesis Testing in Linear Models*, 2nd ed.,
  Springer 1999, ch. 3.
- Triggs, McLauchlan, Hartley, Fitzgibbon, *Bundle Adjustment — A Modern Synthesis*,
  Vision Algorithms 1999/2000.
