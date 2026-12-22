# Upgrade to COLMAP 4.3

Status: **waiting for the release.** Start when COLMAP 4.3 and a pyceres built with the
same pybind11 (3.1; pyceres 2.7) are both on PyPI. Until then `pyproject.toml` pins
COLMAP 4.2 and pyceres 2.6.

## What was found (December 2026)

| Combination | Result |
|---|---|
| 4.3.0.dev0 wheel (Sept 1) + pyceres 2.6 | the tests passed |
| 4.3 native `pycolmap.pyceres` instead of pyceres | cannot work: only solver options, summaries and enums; no `Problem`, `CostFunction`, losses, `EvaluateOptions` or `NormalPrior`. Same on main (21 Dec) |
| COLMAP main | not run. Built with pybind11 3.1: needs pyceres from its main (`PYCERES_REF` in Docker) |

## Steps

1. Check the table again on the release, above all what the native module binds.
2. Gauge fixing is gone on main: a free network is held by the solver's damping alone.
   Check its convergence and covariance; `BundleResult.n_datum` already counts 7.
3. The adjuster can work in a normalised frame (`normalized_from_metric`, with
   `pose_prior.use_position`). Our blocks are metric: refuse it, or map them.
4. Compare COLMAP's native position priors with `CameraPoseConstraints`.
5. Check whether `solve()` releases the GIL.
6. Drop 4.2 and `HAS_GAUGE_API`, move the pins, rebuild the Docker image, run the tests
   and the [benchmark](../benchmarks/enrich/README.md).
