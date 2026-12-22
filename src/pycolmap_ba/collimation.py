"""Markers from a gcp-collimator project.

The gcp-collimator app stores, for each point, its surveyed world coordinate, its
image marks and a check flag. `markers_from_collimation` turns that into the
`Marker` list of a `Project`. It reads the project by attribute only (`points`
with `world`, `observations`, `check`), so gcp-collimator is not a dependency of
this package.

    import gcp_collimator as gc
    collimation = gc.open_project("collimation.json")
    project.add_markers(markers_from_collimation(collimation, images=image_names))
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from typing import Any

from .project import Marker, Sigma

__all__ = ["markers_from_collimation"]


def markers_from_collimation(
    collimation: Any,
    images: Collection[str] | None = None,
    check_names: Collection[str] = (),
    sigma_xyz: Sigma | None = None,
    sigma_uv: float | None = None,
    marker_sigma_xyz: Mapping[str, Sigma] | None = None,
    single_image: Collection[str] = (),
    verbose: bool = True,
) -> list[Marker]:
    """One `Marker` per usable point of a gcp-collimator project.

    A point is usable with a world coordinate and marks in at least two images
    (one is enough for the control points of `single_image`).
    The others are skipped, and named when `verbose`.

    Args:
        collimation: The project: an object with `points`, a mapping of label to
            points with `world` (x, y, z or None), `observations`
            (`{image_name: (u, v)}`) and `check`.
        images: Keep only the marks in these image names (typically those of the
            reconstruction). None keeps all.
        check_names: Labels to hold out as check points, on top of the points
            flagged `check` in the project.
        sigma_xyz: Accuracy of the surveyed coordinates, metres, for every
            marker: one number or `(x, y, z)`. None leaves it to the default of
            `build_marker_constraints`.
        sigma_uv: Accuracy of the marks, pixels, for every marker. None as above.
        marker_sigma_xyz: Per-marker override of `sigma_xyz`, by label, for
            markers of mixed quality (a point picked in a cloud, say).
        single_image: Labels of control points to use also when marked in one
            image only. Opt-in, because nothing else in the block checks such a
            mark: a blunder goes into the pose of its image.
        verbose: Print the skipped points.

    Returns:
        The markers, in the order of the project.

    Raises:
        ValueError: `marker_sigma_xyz` names a label that is not in the project.
    """
    points = collimation.points
    unknown = sorted(set(marker_sigma_xyz or {}) - set(points))
    if unknown:
        raise ValueError(f"marker_sigma_xyz names points not in the project: {unknown}")
    markers = []
    for label, point in points.items():
        if point.world is None:
            _say(verbose, f"skip {label}: no survey coordinate")
            continue
        marks = {
            name: tuple(uv)
            for name, uv in point.observations.items()
            if images is None or name in images
        }
        check = bool(point.check) or label in check_names
        needed = 1 if label in single_image and not check else 2
        if len(marks) < needed:
            _say(
                verbose,
                f"skip {label}: marked in {len(marks)} image(s), need {needed}",
            )
            continue
        markers.append(
            Marker(
                name=label,
                xyz=tuple(point.world),
                uv=marks,
                check=check,
                sigma_xyz=(marker_sigma_xyz or {}).get(label, sigma_xyz),
                sigma_uv=sigma_uv,
            )
        )
    return markers


def _say(verbose: bool, message: str) -> None:
    if verbose:
        print(message)
