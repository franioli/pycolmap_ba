"""Marker marks as the long table the reports and plots read.

Reports and plots take the marks of the markers as a table with the columns
`image_name`, `marker_name`, `u`, `v`, one row per mark. `marks_table` also
accepts the markers themselves - any objects with a `name` and a `uv`
(`{image_name: (u, v)}`), such as `pycolmap_ba.project.Marker` - and builds that
table, so callers holding markers need not convert. It reads them by attribute
only, so it does not depend on the project layer.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import pandas as pd

__all__ = ["MARK_COLUMNS", "marks_table"]

MARK_COLUMNS = ["image_name", "marker_name", "u", "v"]


def marks_table(marks: pd.DataFrame | Iterable[Any]) -> pd.DataFrame:
    """The marks as a table with the columns `image_name, marker_name, u, v`.

    Args:
        marks: A table in that layout (returned as is), or markers: objects with
            `name` and `uv` (`{image_name: (u, v)}`).

    Returns:
        One row per mark.
    """
    if isinstance(marks, pd.DataFrame):
        return marks
    rows = [
        (image_name, marker.name, u, v)
        for marker in marks
        for image_name, (u, v) in marker.uv.items()
    ]
    return pd.DataFrame(rows, columns=MARK_COLUMNS)
