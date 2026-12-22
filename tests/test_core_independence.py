"""The core must not depend on the optional layers built on top of it."""

from __future__ import annotations

import ast
from pathlib import Path

import pycolmap_ba

PACKAGE = Path(pycolmap_ba.__file__).parent
LAYERS = {"collimation", "crs", "georef", "plotting", "project", "utils"}


def test_core_imports_no_layer() -> None:
    """No core module imports a layer or pyproj; open3d only when a cloud is used."""
    bad = []
    for path in [*(PACKAGE / "core").glob("*.py"), PACKAGE / "geometry.py"]:
        tree = ast.parse(path.read_text())
        top_level = set(tree.body)
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                # `from ..utils import x`, `from .. import utils`
                modules = (node.module or "").split(".") + [a.name for a in node.names]
                if node.level == 0:
                    modules = modules[:1]
            elif isinstance(node, ast.Import):
                modules = [alias.name.split(".")[0] for alias in node.names]
            else:
                continue
            forbidden = {"pyproj"} | ({"open3d"} if node in top_level else set())
            if isinstance(node, ast.ImportFrom) and node.level == 2:
                forbidden |= LAYERS
            bad += [f"{path.name}:{node.lineno} {m}" for m in forbidden & set(modules)]
    assert not bad
