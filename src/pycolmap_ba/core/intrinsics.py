"""Backend: pseudo-observations on the camera intrinsics.

Prior information on the elements of K (and any other camera parameter) enters
the *same* Ceres problem as the tie points, as extra observation equations
`x_i = x0_i` with a sigma, weighted like every other block (see `gcp.py` for the
weighting convention). A tied `fx = fy` is the observation `fx - fy = 0` with its
own, very small sigma.

One C++ block per camera
------------------------
The rows of a camera go together into one `pyceres.factors.NormalPrior`, whose
information matrix is `sum_i a_i a_i^T / sigma_i^2` over the rows `a_i . x = b_i`.
It covers the whole parameter vector and must be invertible, so the directions no
row observes get a filler sigma of 1e4 (px, or dimensionless): no information in
practice, and not counted in the redundancy (`BundleResult.n_equations`).

It must not be a cost function written in Python. `BundleAdjuster.solve` holds the
GIL while it runs, and COLMAP uses several threads from 50,000 residuals on: the
worker that evaluates a Python cost then waits for the GIL forever. Small problems
run on one thread and hide it.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
import pyceres
import pycolmap

from .common import check_sigma
from .covariance import covs_in_tie_units

__all__ = [
    "IntrinsicsPriors",
    "add_intrinsics_priors",
    "intrinsics_covariances",
    "intrinsics_prior_table",
]


# Sigma of the parameters without a prior: far above what any block leaves open.
_FILLER_SIGMA = 1e4


@dataclass(repr=False)
class IntrinsicsPriors:
    """Pseudo-observations on camera parameters, in native units.

    Each entry of `sigmas` is the 1-sigma of an observation `parameter = value`,
    where the value comes from `values`. Pixels for K, dimensionless for the
    distortion coefficients. The prior only acts on a parameter that the bundle
    is allowed to refine (`refine_focal_length` for fx, fy; `refine_principal_point`
    for cx, cy; `refine_extra_params` for distortion); a prior on a frozen
    parameter raises rather than silently doing nothing.

    Attributes:
        values: Prior parameter vector (a camera's `params`) per camera id, the
            calibration. Must be a **snapshot**: if it followed the live
            camera, the prior would chase the estimate in multi-pass runs.
        sigmas: 1-sigma per parameter name, as named by the camera model
            (`camera.params_info`): `fx`, `fy`, `cx`, `cy`, `k1`, ... or `f` for
            single-focal models. Parameters not listed get no prior. A name that
            no camera has raises.
        sigma_equal_focal_px: 1-sigma of the observation `fx - fy = 0`, pixels.
            None adds no tie. A soft constraint: as the sigma shrinks it tends to
            a hard `fx = fy`. About 1e-3 px is plenty; far smaller values make
            the penalty swamp what the tie points say about the focal length and
            lose it to round-off. Ignored for single-focal models.
        camera_sigmas: Per-camera override of `sigmas`, by camera id: for cameras
            of different quality or focal length. Its entries replace those of the
            same parameter name in `sigmas`; the camera needs values.
        camera_sigma_equal_focal_px: Per-camera override of
            `sigma_equal_focal_px`, by camera id.
    """

    values: dict[int, np.ndarray]
    sigmas: dict[str, float] = field(default_factory=dict)
    sigma_equal_focal_px: float | None = None
    camera_sigmas: Mapping[int, Mapping[str, float]] | None = None
    camera_sigma_equal_focal_px: Mapping[int, float] | None = None

    def __repr__(self) -> str:
        return f"IntrinsicsPriors({len(self.values)} cameras)"

    def __str__(self) -> str:
        """A readable summary: the cameras, then the sigmas that apply to each."""
        tie = (
            "none"
            if self.sigma_equal_focal_px is None
            else f"{self.sigma_equal_focal_px:g} px"
        )
        lines = [
            f"IntrinsicsPriors: {len(self.values)} cameras",
            f"  default sigma: {self.sigmas or 'none'}; fx = fy tie {tie}",
        ]
        for camera_id in self.values:
            equal = self.equal_focal_sigma_of(camera_id)
            lines.append(
                f"  camera {camera_id}: sigma {self.sigmas_of(camera_id) or 'none'}"
                + ("" if equal is None else f"; fx = fy {equal:g} px")
            )
        return "\n".join(lines)

    def __post_init__(self) -> None:
        ids = set(self.camera_sigmas or {}) | set(
            self.camera_sigma_equal_focal_px or {}
        )
        unknown = sorted(ids - set(self.values))
        if unknown:
            raise ValueError(f"per-camera sigmas for cameras without values: {unknown}")

    def sigmas_of(self, camera_id: int) -> dict[str, float]:
        """The parameter sigmas of a camera: the defaults, then its own."""
        return {**self.sigmas, **(self.camera_sigmas or {}).get(camera_id, {})}

    def equal_focal_sigma_of(self, camera_id: int) -> float | None:
        """The `fx = fy` sigma of a camera, pixels; None adds no tie."""
        own = (self.camera_sigma_equal_focal_px or {}).get(camera_id)
        return self.sigma_equal_focal_px if own is None else own

    @classmethod
    def from_reconstruction(
        cls,
        reconstruction: pycolmap.Reconstruction,
        sigmas: Mapping[str, float] | None = None,
        sigma_equal_focal_px: float | None = None,
        camera_ids: Iterable[int] | None = None,
        camera_sigmas: Mapping[int, Mapping[str, float]] | None = None,
        camera_sigma_equal_focal_px: Mapping[int, float] | None = None,
    ) -> IntrinsicsPriors:
        """Take the current camera parameters as the prior values (a copy).

        Args:
            reconstruction: Source of the cameras; read once, not kept.
            sigmas: See the class.
            sigma_equal_focal_px: See the class.
            camera_ids: Cameras to take; None means all.
            camera_sigmas: See the class.
            camera_sigma_equal_focal_px: See the class.
        """
        ids = list(reconstruction.cameras if camera_ids is None else camera_ids)
        return cls(
            values={
                i: np.array(reconstruction.cameras[i].params, dtype=float) for i in ids
            },
            sigmas=dict(sigmas or {}),
            sigma_equal_focal_px=sigma_equal_focal_px,
            camera_sigmas=camera_sigmas,
            camera_sigma_equal_focal_px=camera_sigma_equal_focal_px,
        )


@dataclass
class _Row:
    """One observation `sum_k coeffs[k] * params[indices[k]] = target`."""

    label: str
    indices: tuple[int, ...]
    coeffs: tuple[float, ...]
    target: float
    sigma: float


def _param_names(camera: pycolmap.Camera) -> list[str]:
    return [name.strip() for name in camera.params_info.split(",")]


def _group(camera: pycolmap.Camera, index: int) -> str:
    """Which `refine_*` flag governs this parameter."""
    if index in camera.focal_length_idxs():
        return "refine_focal_length"
    if index in camera.principal_point_idxs():
        return "refine_principal_point"
    return "refine_extra_params"


def _rows(
    camera_id: int,
    camera: pycolmap.Camera,
    priors: IntrinsicsPriors,
    options: pycolmap.BundleAdjustmentOptions,
) -> list[_Row]:
    """The observation rows of one camera, validated against the refine flags."""
    values = np.asarray(priors.values[camera_id], dtype=float)
    names = _param_names(camera)
    if len(values) != len(names):
        raise ValueError(
            f"camera {camera_id} ({camera.model.name}) has {len(names)} parameters, "
            f"the prior values have {len(values)}"
        )
    rows: list[_Row] = []
    for name, sigma in priors.sigmas_of(camera_id).items():
        if name not in names:
            continue  # another camera model may have it; unknown names raise later
        index = names.index(name)
        flag = _group(camera, index)
        if not getattr(options, flag):
            raise ValueError(
                f"prior on {name!r} of camera {camera_id}, but {flag} is False: the "
                "parameter is held fixed and the prior would do nothing"
            )
        check_sigma(sigma, f"sigma of {name!r}")
        rows.append(_Row(name, (index,), (1.0,), values[index], float(sigma)))

    equal_focal = priors.equal_focal_sigma_of(camera_id)
    if equal_focal is not None:
        focal = list(camera.focal_length_idxs())
        if len(focal) == 2:
            if not options.refine_focal_length:
                raise ValueError(
                    f"fx = fy tie on camera {camera_id}, but refine_focal_length is "
                    "False: the focal lengths are held fixed"
                )
            check_sigma(equal_focal, "sigma of 'fx - fy'")
            rows.append(
                _Row("fx - fy", tuple(focal), (1.0, -1.0), 0.0, float(equal_focal))
            )
    return rows


def add_intrinsics_priors(
    problem: pyceres.Problem,
    reconstruction: pycolmap.Reconstruction,
    priors: IntrinsicsPriors,
    options: pycolmap.BundleAdjustmentOptions,
    tie_points_sigma_px: float,
    retained: list[Any],
    camera_ids: Sequence[int] | None = None,
) -> tuple[list[Any], int]:
    """Add the intrinsics observation rows to an existing problem.

    The rows of a camera form one residual block over its `params`, which is COLMAP's
    own parameter block (a live view), so COLMAP's manifold that freezes the
    non-refined intrinsics applies to it too.

    Args:
        problem: The Ceres problem from the *single* bundle adjuster.
        reconstruction: Provides the cameras.
        priors: Values, sigmas and the optional `fx = fy` tie.
        options: The solver options, to check that each parameter is refined.
        tie_points_sigma_px: Reference sigma for the weighting (see `gcp.py`).
        retained: Keep-alive list for the cost functions.
        camera_ids: Cameras taking part in the adjustment; None means all with
            prior values. A camera whose parameter block COLMAP did not add
            (no observation in the problem) gets no rows.

    Returns:
        `(blocks, n_rows)`: the residual-block ids, one per camera with a prior, and
        the number of observation rows in them, fillers excluded.

    Raises:
        ValueError: A prior targets a parameter that is not refined, a sigma is
            not positive, a sigma name belongs to no camera, or the prior values
            do not match a camera.
    """
    ids = [i for i in priors.values if camera_ids is None or i in set(camera_ids)]
    known = set()
    for camera_id in priors.values:
        known.update(_param_names(reconstruction.cameras[camera_id]))
    named = set(priors.sigmas)
    for own in (priors.camera_sigmas or {}).values():
        named.update(own)
    unknown = sorted(named - known)
    if unknown:
        raise ValueError(
            f"no camera has the parameter(s) {unknown}; the names in use are "
            f"{sorted(known)}"
        )

    blocks: list[Any] = []
    n_rows = 0
    for camera_id in ids:
        camera = reconstruction.cameras[camera_id]
        rows = _rows(camera_id, camera, priors, options)
        if not rows or not problem.has_parameter_block(camera.params):
            continue
        mean, covariance = _normal_prior(np.array(camera.params, dtype=float), rows)
        cost = pyceres.factors.NormalPrior(
            mean, covs_in_tie_units(covariance, tie_points_sigma_px)
        )
        retained.append(cost)
        blocks.append(problem.add_residual_block(cost, None, [camera.params]))
        n_rows += len(rows)
    return blocks, n_rows


def _normal_prior(
    params: np.ndarray, rows: list[_Row]
) -> tuple[np.ndarray, np.ndarray]:
    """Mean and covariance of a Gaussian equivalent to the observation rows.

    Args:
        params: Current parameters, the mean of those no row observes (frozen ones
            then have no residual).
        rows: The observations.
    """
    n = len(params)
    a = np.zeros((len(rows), n))
    for k, row in enumerate(rows):
        a[k, list(row.indices)] = row.coeffs
    b = np.array([row.target for row in rows])
    weight = np.array([row.sigma for row in rows]) ** -2.0
    information = (a.T * weight) @ a
    # Fillers only where the rows say nothing, so a real sigma is never altered: the
    # null space of `a`, by eigenvectors of the unweighted a^T a.
    values, vectors = np.linalg.eigh(a.T @ a)
    null = vectors[:, values < 1e-9]
    information += null @ null.T / _FILLER_SIGMA**2
    covariance = np.linalg.inv(information)
    mean = params + covariance @ (a.T @ (weight * (b - a @ params)))
    return mean, (covariance + covariance.T) / 2


def intrinsics_prior_table(
    reconstruction: pycolmap.Reconstruction, priors: IntrinsicsPriors
) -> list[dict[str, Any]]:
    """Prior, estimate and difference of every observed parameter, per camera.

    Args:
        reconstruction: The adjusted block.
        priors: The priors the bundle was solved with.

    Returns:
        One dict per row with `camera_id`, `parameter`, `prior`, `estimate`,
        `delta` (estimate - prior) and `sigma`, all in native units. The `fx - fy`
        row has prior 0, the difference as estimate, and no `delta` beyond it.
    """
    table: list[dict[str, Any]] = []
    for camera_id in priors.values:
        camera = reconstruction.cameras[camera_id]
        # The options are not needed to *describe* the rows, only to validate them.
        all_free = pycolmap.BundleAdjustmentOptions()
        all_free.refine_focal_length = True
        all_free.refine_principal_point = True
        all_free.refine_extra_params = True
        for row in _rows(camera_id, camera, priors, all_free):
            estimate = float(
                sum(
                    c * camera.params[i]
                    for i, c in zip(row.indices, row.coeffs, strict=True)
                )
            )
            table.append(
                {
                    "camera_id": camera_id,
                    "parameter": row.label,
                    "prior": row.target,
                    "estimate": estimate,
                    "delta": estimate - row.target,
                    "sigma": row.sigma,
                }
            )
    return table


def intrinsics_covariances(
    reconstruction: pycolmap.Reconstruction,
    covariance: pycolmap.BACovariance | None,
    options: pycolmap.BundleAdjustmentOptions,
    sigma0: float,
    *,
    scale_by_sigma0: bool = True,
) -> dict[int, pd.DataFrame]:
    """Posterior covariance of the refined intrinsics of each camera.

    COLMAP returns it over the *free* parameters only, in ascending index order,
    so the rows and columns are named by `camera.params_info`. Like the marker
    covariances it is **marginal** (the camera block is an "other" parameter in
    COLMAP's reduced system).

    Args:
        reconstruction: The adjusted block.
        covariance: A `pycolmap.BACovariance`, or None.
        options: The solver options, to know which parameters were free.
        sigma0: The a-posteriori sigma to scale by - see `variance_factor`.
        scale_by_sigma0: Multiply by `sigma0^2`. True unless you want the raw
            cofactor.

    Returns:
        A DataFrame per camera id with a refined parameter; `{}` if `covariance`
        is None. Cameras whose covariance could not be read are left out.
    """
    if covariance is None:
        return {}
    scale = sigma0**2 if scale_by_sigma0 else 1.0
    out: dict[int, pd.DataFrame] = {}
    for camera_id, camera in reconstruction.cameras.items():
        names = _param_names(camera)
        free = [i for i in range(len(names)) if getattr(options, _group(camera, i))]
        if not free:
            continue
        cov = covariance.get_other_params_cov(camera.params)
        if cov is None or np.shape(cov)[0] != len(free):
            continue
        labels = [names[i] for i in free]
        out[camera_id] = pd.DataFrame(np.asarray(cov) * scale, labels, labels)
    return out
