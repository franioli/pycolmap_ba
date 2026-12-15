"""Plotting smoke tests: the functions run headless and return what they claim."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pycolmap  # noqa: E402

from pycolmap_ba.plotting import (  # noqa: E402
    draw_markers_full_res,
    marker_chip_mosaic,
    plot_markers,
    plot_tie_points,
)
from pycolmap_ba.utils.marks import marks_table

OBSERVATIONS = pd.DataFrame(
    {
        "image_name": ["a.png", "a.png", "b.png"],
        "marker_name": ["D63", "D66", "D63"],
        "u": [50.5, 20.25, 40.0],
        "v": [30.5, 60.75, 35.0],
    }
)


def _blank_images(folder: Path, names: list[str], size: tuple[int, int]) -> None:
    for name in names:
        cv2.imwrite(str(folder / name), np.full((size[1], size[0], 3), 90, np.uint8))


def test_draw_markers_full_res_keeps_size_and_marks_the_image(tmp_path: Path) -> None:
    """The output has the input's size and differs from it only near markers."""
    _blank_images(tmp_path, ["a.png"], (200, 100))
    image = draw_markers_full_res(tmp_path / "a.png", OBSERVATIONS, "a.png")
    assert image.shape == (100, 200, 3)
    assert (image != 90).any()
    assert (image[:, 150:] == 90).all()  # nothing drawn away from the markers


def test_marker_chip_mosaic_has_one_tile_per_marker_and_image(tmp_path: Path) -> None:
    """Rows are markers, columns images; unmeasured pairs are still a tile."""
    _blank_images(tmp_path, ["a.png", "b.png"], (200, 100))
    mosaic = marker_chip_mosaic(
        {n: tmp_path / n for n in ("a.png", "b.png")},
        OBSERVATIONS,
        half_size=10,
        zoom=4,
    )
    tile = (2 * 10 + 1) * 4 + 4  # chip plus its 2 px border on each side
    assert mosaic.shape == (2 * tile, 2 * tile, 3)  # D63 and D66 x a and b


def test_plot_markers_and_tie_points(
    truth: pycolmap.Reconstruction, tmp_path: Path
) -> None:
    """Both matplotlib plots return axes titled with the image and a count."""
    image = next(iter(truth.images.values()))
    camera = truth.cameras[image.camera_id]
    _blank_images(tmp_path, [image.name], (camera.width, camera.height))

    ax = plot_markers(OBSERVATIONS, "a.png", np.zeros((100, 200, 3), np.uint8))
    assert "2 markers" in ax.get_title()
    ax = plot_tie_points(truth, tmp_path, image.name)
    assert image.name in ax.get_title()


def test_markers_can_stand_in_for_the_marks_table() -> None:
    """Objects with `name` and `uv` give the same table as the long format."""
    from types import SimpleNamespace

    markers = [
        SimpleNamespace(name="D63", uv={"a.png": (50.5, 30.5), "b.png": (40.0, 35.0)}),
        SimpleNamespace(name="D66", uv={"a.png": (20.25, 60.75)}),
    ]
    table = marks_table(markers)
    pd.testing.assert_frame_equal(
        table.sort_values(["image_name", "marker_name"]).reset_index(drop=True),
        OBSERVATIONS.sort_values(["image_name", "marker_name"]).reset_index(drop=True),
    )
    assert marks_table(OBSERVATIONS) is OBSERVATIONS  # a table passes through

    ax = plot_markers(markers, "a.png", np.zeros((100, 200, 3), np.uint8))
    assert "2 markers" in ax.get_title()
