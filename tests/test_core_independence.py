"""The core must not depend on the optional layers built on top of it."""

from __future__ import annotations

import subprocess
import sys

# Anything beyond pycolmap and the plain-data stack belongs to a layer.
FORBIDDEN = ["pyproj", "open3d", "pycolmap_ba.crs", "pycolmap_ba.project"]


def test_core_imports_no_optional_layer() -> None:
    """Importing the core pulls in neither pyproj, open3d, `crs` nor `project`."""
    code = (
        "import sys, pycolmap_ba.core, pycolmap_ba.geometry;"
        f"bad = [m for m in {FORBIDDEN} if m in sys.modules];"
        "print(','.join(bad))"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert out.stdout.strip() == "", f"core imported: {out.stdout.strip()}"
