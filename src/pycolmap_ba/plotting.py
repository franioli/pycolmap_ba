"""Plot keypoints, matches, tie points and markers (GCPs) on images.

Needs the `plot` extra: `pip install 'pycolmap-ba[plot]'` (matplotlib and
OpenCV). Not imported by `pycolmap_ba` itself, so the core install stays light.

All image coordinates are taken in the COLMAP convention (origin at the
top-left *corner* of the top-left pixel, pixel centres at +0.5) and shifted by
-0.5 to matplotlib's `imshow` convention (pixel centres at integers). Marker
observations are DataFrames with the columns of `MarkerConstraints.observations`:
`image_name`, `marker_name`, `u`, `v`.

Each matplotlib function draws on an optional `ax` and returns it, so they can
be layered, e.g. `ax = plot_keypoints(...); plot_markers(..., ax=ax)`.

The OpenCV functions (`draw_markers_full_res`, `marker_chip_mosaic`) render at
native or magnified resolution with sub-pixel marker placement, for checking the
collimation of manually measured points.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pycolmap

try:
    import cv2
    import matplotlib.pyplot as plt
    from matplotlib.axes import Axes
    from matplotlib.collections import LineCollection
except ImportError as err:  # pragma: no cover - depends on the environment
    raise ImportError(
        "pycolmap_ba.plotting needs matplotlib and OpenCV: "
        "pip install 'pycolmap-ba[plot]'"
    ) from err

__all__ = [
    "draw_markers_full_res",
    "load_image",
    "marker_chip_mosaic",
    "plot_keypoints",
    "plot_markers",
    "plot_matches",
    "plot_points",
    "plot_tie_points",
]

_COLMAP_TO_MPL = -0.5


def load_image(path: Path | str) -> np.ndarray:
    """Read an image as RGB uint8."""
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def _show(image: np.ndarray | Path | str | None, ax: Axes | None) -> Axes:
    """Create the axes if needed and draw the image on it."""
    if ax is None:
        _, ax = plt.subplots(figsize=(12, 8))
    if image is not None:
        if not isinstance(image, np.ndarray):
            image = load_image(image)
        ax.imshow(image)
        ax.set_axis_off()
    return ax


def plot_points(
    xy: np.ndarray,
    image: np.ndarray | Path | str | None = None,
    ax: Axes | None = None,
    labels: list[str] | None = None,
    label_kw: dict | None = None,
    **scatter_kw: object,
) -> Axes:
    """Scatter 2D points, optionally over an image, optionally labelled.

    Args:
        xy: (N, 2) pixel coordinates, COLMAP convention.
        image: Array, path, or None to draw on an existing `ax`.
        ax: Axes to draw on; a new figure is made if None.
        labels: One text label per point.
        label_kw: Passed to `ax.annotate`.
        **scatter_kw: Passed to `ax.scatter` (e.g. `c`, `s`, `marker`, `cmap`).

    Returns:
        The axes.
    """
    ax = _show(image, ax)
    xy = np.asarray(xy, float).reshape(-1, 2) + _COLMAP_TO_MPL
    scatter_kw = {"s": 4, "c": "yellow", "linewidths": 0} | scatter_kw
    ax.scatter(xy[:, 0], xy[:, 1], **scatter_kw)
    if labels is not None:
        label_kw = {
            "color": "white",
            "fontsize": 9,
            "xytext": (5, 5),
            "textcoords": "offset points",
            "bbox": {"fc": "black", "alpha": 0.5, "lw": 0, "pad": 1},
        } | (label_kw or {})
        for (x, y), text in zip(xy, labels, strict=True):
            ax.annotate(str(text), (x, y), **label_kw)
    return ax


def plot_markers(
    observations: pd.DataFrame,
    image_name: str,
    image: np.ndarray | Path | str | None = None,
    ax: Axes | None = None,
    **scatter_kw: object,
) -> Axes:
    """Plot measured markers (GCPs, check points) on one image.

    Args:
        observations: Columns `image_name`, `marker_name`, `u`, `v`, as in
            `MarkerConstraints.observations`.
        image_name: Which image's observations to draw.
        image: Image to draw on, see `plot_points`.
        ax: Axes to draw on.
        **scatter_kw: Passed to `ax.scatter`.
    """
    obs = observations[observations.image_name == image_name]
    scatter_kw = {"s": 80, "marker": "+", "c": "red", "linewidths": 1.5} | scatter_kw
    ax = plot_points(
        obs[["u", "v"]].to_numpy(),
        image,
        ax,
        labels=obs.marker_name.tolist(),
        **scatter_kw,
    )
    ax.set_title(f"{image_name}: {len(obs)} markers")
    return ax


def plot_keypoints(
    database_path: Path | str,
    image_dir: Path | str,
    image_name: str,
    ax: Axes | None = None,
    **scatter_kw: object,
) -> Axes:
    """Plot all keypoints extracted for one image in a COLMAP database.

    Args:
        database_path: COLMAP database.
        image_dir: Folder the database's image names are relative to.
        image_name: Image name as stored in the database.
        ax: Axes to draw on.
        **scatter_kw: Passed to `ax.scatter`.
    """
    with pycolmap.Database.open(str(database_path)) as db:
        keypoints = db.read_keypoints(db.read_image_with_name(image_name).image_id)
    ax = plot_points(keypoints[:, :2], Path(image_dir) / image_name, ax, **scatter_kw)
    ax.set_title(f"{image_name}: {len(keypoints)} keypoints")
    return ax


def plot_matches(
    database_path: Path | str,
    image_dir: Path | str,
    image_name1: str,
    image_name2: str,
    inliers_only: bool = True,
    max_lines: int | None = 500,
    ax: Axes | None = None,
    seed: int = 0,
) -> Axes:
    """Draw matches between two images side by side.

    Args:
        database_path: COLMAP database.
        image_dir: Folder the database's image names are relative to.
        image_name1: Left image.
        image_name2: Right image.
        inliers_only: Geometrically verified inlier matches (two-view
            geometry) if True, raw matches otherwise.
        max_lines: Random subset of matches drawn as lines (all keypoint
            ends are still scattered); None draws every line.
        ax: Axes to draw on.
        seed: Seed of the random subset.
    """
    with pycolmap.Database.open(str(database_path)) as db:
        id1 = db.read_image_with_name(image_name1).image_id
        id2 = db.read_image_with_name(image_name2).image_id
        kp1, kp2 = db.read_keypoints(id1)[:, :2], db.read_keypoints(id2)[:, :2]
        if inliers_only:
            matches = db.read_two_view_geometry(id1, id2).inlier_matches
        else:
            matches = db.read_matches(id1, id2)
    if id1 > id2:  # COLMAP stores pairs with the smaller id first
        matches = matches[:, ::-1]

    img1 = load_image(Path(image_dir) / image_name1)
    img2 = load_image(Path(image_dir) / image_name2)
    height = max(img1.shape[0], img2.shape[0])
    canvas = np.zeros((height, img1.shape[1] + img2.shape[1], 3), np.uint8)
    canvas[: img1.shape[0], : img1.shape[1]] = img1
    canvas[: img2.shape[0], img1.shape[1] :] = img2

    p1 = kp1[matches[:, 0]] + _COLMAP_TO_MPL
    p2 = kp2[matches[:, 1]] + _COLMAP_TO_MPL + [img1.shape[1], 0]
    ax = _show(canvas, ax if ax is not None else plt.subplots(figsize=(18, 6))[1])
    ax.scatter(*np.vstack([p1, p2]).T, s=3, c="lime", linewidths=0)
    idx = np.arange(len(matches))
    if max_lines is not None and len(idx) > max_lines:
        idx = np.random.default_rng(seed).choice(idx, max_lines, replace=False)
    segments = np.stack([p1[idx], p2[idx]], axis=1)
    ax.add_collection(
        LineCollection(segments, colors="lime", linewidths=0.4, alpha=0.6)
    )
    kind = "inlier" if inliers_only else "raw"
    ax.set_title(f"{image_name1} - {image_name2}: {len(matches)} {kind} matches")
    return ax


def plot_tie_points(
    reconstruction: pycolmap.Reconstruction,
    image_dir: Path | str,
    image_name: str,
    ax: Axes | None = None,
    color_by_error: bool = True,
    vmax: float | None = None,
    **scatter_kw: object,
) -> Axes:
    """Plot the triangulated tie points of one image of a reconstruction.

    Args:
        reconstruction: Sparse model.
        image_dir: Folder with the images.
        image_name: Image name in the reconstruction.
        ax: Axes to draw on.
        color_by_error: Colour by reprojection error (px) with a colour bar.
        vmax: Upper limit of the colour scale; 95th percentile if None.
        **scatter_kw: Passed to `ax.scatter`.
    """
    image = next(im for im in reconstruction.images.values() if im.name == image_name)
    camera = reconstruction.cameras[image.camera_id]
    cam_from_world = image.cam_from_world()
    obs = [p for p in image.points2D if p.has_point3D()]
    xy = np.array([p.xy for p in obs]).reshape(-1, 2)

    if color_by_error:
        xyz = np.array([reconstruction.points3D[p.point3D_id].xyz for p in obs])
        proj = np.array([camera.img_from_cam(cam_from_world * x) for x in xyz])
        errors = np.linalg.norm(proj - xy, axis=1)
        vmax = vmax if vmax is not None else float(np.percentile(errors, 95))
        scatter_kw = {
            "c": errors,
            "cmap": "turbo",
            "vmin": 0,
            "vmax": vmax,
        } | scatter_kw
    scatter_kw = {"s": 8} | scatter_kw
    ax = plot_points(xy, Path(image_dir) / image_name, ax, **scatter_kw)
    if color_by_error:
        plt.colorbar(
            ax.collections[-1], ax=ax, label="reprojection error [px]", shrink=0.7
        )
    ax.set_title(f"{image_name}: {len(obs)} tie points")
    return ax


# --- OpenCV rendering for collimation checks ---------------------------------

_SHIFT = 4  # cv2 fixed-point bits: coordinates drawn at 1/16 px precision
_FONT = cv2.FONT_HERSHEY_SIMPLEX


def _fixed(x: float, y: float) -> tuple[int, int]:
    """Float (cv2 pixel-centre convention) to cv2 fixed-point coordinates."""
    return round(x * (1 << _SHIFT)), round(y * (1 << _SHIFT))


def _draw_cross(
    image: np.ndarray,
    x: float,
    y: float,
    arm: float,
    gap: float,
    color: tuple[int, int, int],
    thickness: int = 1,
) -> None:
    """Draw a crosshair with an open centre, so the target stays visible."""
    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        cv2.line(
            image,
            _fixed(x + dx * gap, y + dy * gap),
            _fixed(x + dx * arm, y + dy * arm),
            color,
            thickness,
            cv2.LINE_AA,
            _SHIFT,
        )


def draw_markers_full_res(
    image_path: Path | str,
    observations: pd.DataFrame,
    image_name: str,
    color: tuple[int, int, int] = (0, 0, 255),
) -> np.ndarray:
    """Draw thin sub-pixel crosshairs and labels on the native-resolution image.

    Args:
        image_path: Image file.
        observations: Columns `image_name`, `marker_name`, `u`, `v` (COLMAP
            convention).
        image_name: Which image's observations to draw.
        color: BGR marker colour.

    Returns:
        BGR image, same size as the input; save with `cv2.imwrite`.
    """
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(image_path)
    for obs in observations[observations.image_name == image_name].itertuples():
        x, y = obs.u - 0.5, obs.v - 0.5  # COLMAP -> cv2 pixel-centre convention
        _draw_cross(image, x, y, arm=25, gap=4, color=color)
        cv2.putText(
            image,
            str(obs.marker_name),
            (int(x) + 8, int(y) - 8),
            _FONT,
            0.9,
            color,
            2,
            cv2.LINE_AA,
        )
    return image


def _chip(
    image: np.ndarray, x: float, y: float, half_size: int, zoom: int
) -> np.ndarray:
    """Crop around (x, y), magnify with nearest neighbour, mark the point.

    Nearest-neighbour keeps every original pixel as a `zoom x zoom` block, so
    the crosshair shows the measured sub-pixel position against true pixels.
    """
    pad = half_size + 1
    padded = cv2.copyMakeBorder(image, pad, pad, pad, pad, cv2.BORDER_CONSTANT)
    x0, y0 = int(np.floor(x)) - half_size, int(np.floor(y)) - half_size
    size = 2 * half_size + 1
    crop = padded[y0 + pad : y0 + pad + size, x0 + pad : x0 + pad + size]
    chip = cv2.resize(crop, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_NEAREST)
    # Original pixel i spans [i*zoom, (i+1)*zoom) in the chip (corner
    # convention); cv2 draws in centre convention, hence the -0.5.
    cx, cy = (x - x0) * zoom - 0.5, (y - y0) * zoom - 0.5
    _draw_cross(
        chip, cx, cy, arm=6 * zoom, gap=1.5 * zoom, color=(0, 0, 255), thickness=2
    )
    cv2.circle(chip, _fixed(cx, cy), 2, (0, 255, 255), -1, cv2.LINE_AA, _SHIFT)
    return chip


def _caption(tile: np.ndarray, text: str) -> None:
    """Write a caption on a dark band at the top of a tile."""
    cv2.rectangle(tile, (0, 0), (tile.shape[1], 28), (0, 0, 0), -1)
    cv2.putText(tile, text, (6, 20), _FONT, 0.55, (255, 255, 255), 1, cv2.LINE_AA)


def marker_chip_mosaic(
    image_paths: dict[str, Path | str],
    observations: pd.DataFrame,
    marker_names: list[str] | None = None,
    half_size: int = 30,
    zoom: int = 8,
) -> np.ndarray:
    """Grid of magnified chips: one row per marker, one column per image.

    Putting the measurements of the same point side by side shows both the
    pointing precision in each image and whether the same feature was
    measured in all of them.

    Args:
        image_paths: Image file per image name (column order).
        observations: Columns `image_name`, `marker_name`, `u`, `v` (COLMAP
            convention).
        marker_names: Rows to draw; all markers in `observations` if None.
        half_size: Chip half-width in original pixels.
        zoom: Integer magnification.

    Returns:
        BGR mosaic; save with `cv2.imwrite` (PNG keeps the pixels exact).
    """
    images = {}
    for name, path in image_paths.items():
        images[name] = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if images[name] is None:
            raise FileNotFoundError(path)
    if marker_names is None:
        marker_names = list(dict.fromkeys(observations.marker_name))
    side = (2 * half_size + 1) * zoom
    rows = []
    for marker in marker_names:
        tiles = []
        for name, image in images.items():
            obs = observations[
                (observations.marker_name == marker) & (observations.image_name == name)
            ]
            if obs.empty:
                tile = np.full((side, side, 3), 64, np.uint8)
                caption = f"{marker} | {name.split('_')[0]} | not measured"
            else:
                u, v = obs[["u", "v"]].to_numpy(float)[0]
                tile = _chip(image, u, v, half_size, zoom)
                caption = f"{marker} | {name.split('_')[0]} | u={u:.2f} v={v:.2f}"
            _caption(tile, caption)
            tiles.append(
                cv2.copyMakeBorder(
                    tile, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=(255, 255, 255)
                )
            )
        rows.append(np.hstack(tiles))
    return np.vstack(rows)
