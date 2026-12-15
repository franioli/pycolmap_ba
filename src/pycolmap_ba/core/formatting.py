"""Small helpers to print the input objects readably."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

__all__ = ["fmt_sigma", "fmt_xyz", "overrides"]


def fmt_xyz(xyz: Sequence[float] | np.ndarray) -> str:
    """`xyz 1.000 2.000 3.000`."""
    return "xyz " + " ".join(f"{float(v):.3f}" for v in xyz)


def fmt_sigma(sigma: float | Sequence[float] | np.ndarray) -> str:
    """A sigma, one number or `(x, y, z)`, without trailing zeros."""
    values = np.atleast_1d(np.asarray(sigma, dtype=float))
    if values.size == 1:
        return f"{values[0]:g}"
    return "(" + ", ".join(f"{v:g}" for v in values) + ")"


def overrides(**counts: Mapping[object, object] | None) -> str:
    """`1 world, 2 image`: how many per-item overrides of each kind; `none` if none."""
    parts = [f"{len(m)} {label}" for label, m in counts.items() if m]
    return ", ".join(parts) or "none"
