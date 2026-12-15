# Priors on the intrinsics

Instead of fixing the intrinsics, or searching a focal scale in an outer loop, add
prior information on them as observation equations in the same adjustment, weighted
like every other group ([weighting](gcp_bundle_adjustment.md#3-weighting)).

| Observation | Equation | Use |
|---|---|---|
| a parameter | $p=p_0$, $\sigma_p$ | focal, principal point, distortion near a calibration |
| square pixels | $f_x-f_y=0$, $\sigma_{\text{eq}}$ | $f_x$ and $f_y$ cannot diverge |

Each row is one linear residual $(a^\top x-b)/\sigma$ and one equation in the
redundancy.

- **$p_0$ is a snapshot** of the calibration. If it followed the estimate, the prior
  would chase it over repeated solves.
- **Free $f_x$, $f_y$ diverge** and trade against the camera position along the
  viewing axis, which hides input errors. The tie prevents it.
- **$\sigma_{\text{eq}}\approx10^{-3}$ px is enough:** a leftover $f_x-f_y$ of that
  size moves a projection by $10^{-3}\,|u-c_x|/f$, a few $10^{-4}$ px. Much smaller
  sigmas make the penalty swamp the focal information and lose it to round-off.
- **Sigmas are absolute** (pixels): lenses with different focal lengths need their
  own.
- A prior acts only on an estimated parameter, and does not fix the datum.
- **Reading the result:** a posterior sigma close to the prior sigma means the prior
  decided the parameter; well below it, the data did.
