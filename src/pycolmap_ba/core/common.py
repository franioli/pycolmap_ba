"""Small helpers shared by the constraint modules."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pyceres
import pycolmap

__all__ = ["cauchy_loss", "check_sigma", "pose_block"]


def check_sigma(
    sigma: float | Sequence[float] | np.ndarray, label: str, size: int = 1
) -> np.ndarray:
    """A sigma as `(size,)` floats; raises if malformed or not positive."""
    try:
        values = np.broadcast_to(np.asarray(sigma, dtype=float), (size,))
    except ValueError:
        shape = "a scalar" if size == 1 else "a scalar or (x, y, z)"
        raise ValueError(f"{label} must be {shape}, got {sigma!r}") from None
    if not np.all(np.isfinite(values) & (values > 0)):
        raise ValueError(f"{label} must be positive and finite, got {sigma!r}")
    return values


def cauchy_loss(scale: float | None) -> pyceres.LossFunction | None:
    """Cauchy loss of the given scale; None is plain least squares."""
    return None if scale is None else pyceres.CauchyLoss(scale)


def pose_block(
    problem: pyceres.Problem,
    reconstruction: pycolmap.Reconstruction,
    image: pycolmap.Image,
) -> np.ndarray | None:
    """The live pose parameters of an image, None if it is not being adjusted.

    COLMAP adds a pose, with its quaternion manifold, only for images with tie points
    in the problem. A residual on any other pose would move it unconstrained.
    """
    if not image.has_pose:
        return None
    params = reconstruction.frames[image.frame_id].rig_from_world.params
    return params if problem.has_parameter_block(params) else None
