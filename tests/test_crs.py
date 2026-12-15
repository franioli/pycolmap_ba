"""Reference systems: conversion to the internal ENU frame and the warnings."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("pyproj")
from pyproj import Transformer  # noqa: E402

from pycolmap_ba.crs import ReferenceSystem  # noqa: E402

# Belvedere (Macugnaga): RDN2008 / UTM 32N, E, N, ellipsoidal h.
UTM = np.array([[416832.5, 5091550.5, 1934.3], [416336.6, 5091226.9, 1958.3]])
ORIGIN = (7.917710693874493, 45.95325462809565, 2121.172)


def _frame() -> ReferenceSystem:
    return ReferenceSystem.from_crs("EPSG:7791", origin=ORIGIN, verbose=False)


def test_internal_frame_is_rigid_motion_of_ecef() -> None:
    """Independent check: same ECEF distances, origin lands on the false origin."""
    frame = ReferenceSystem.from_crs(
        "EPSG:7791", origin=ORIGIN, false_origin=(1e4, 1e4, 1e3), verbose=False
    )
    lon, lat, h = Transformer.from_crs(
        "EPSG:7791", "EPSG:6706", always_xy=True
    ).transform(*UTM.T)
    cart = Transformer.from_pipeline("+proj=pipeline +step +proj=cart +ellps=GRS80")
    ecef = np.stack(cart.transform(lon, lat, h), axis=-1)
    enu = frame.to_internal(UTM)
    assert np.linalg.norm(enu[0] - enu[1]) == pytest.approx(
        np.linalg.norm(ecef[0] - ecef[1]), abs=1e-6
    )
    np.testing.assert_allclose(
        frame.to_internal(np.array(frame.from_internal(np.array([1e4, 1e4, 1e3])))),
        [1e4, 1e4, 1e3],
        atol=1e-6,
    )
    sim = frame.ecef_from_internal()
    np.testing.assert_allclose(sim.scale, 1.0, atol=1e-12)
    np.testing.assert_allclose([sim * p for p in enu], ecef, atol=1e-6)


@pytest.mark.parametrize("crs", ["EPSG:7791", "EPSG:6706", "EPSG:4978"])
def test_roundtrip_and_local_frame(crs: str) -> None:
    """Any input CRS (geocentric included) goes in and out of the internal frame."""
    frame = _frame()
    xyz = frame.from_internal(frame.to_internal(UTM), crs=crs)  # UTM in `crs`
    np.testing.assert_allclose(
        frame.from_internal(frame.to_internal(xyz, crs=crs), crs=crs), xyz, atol=1e-6
    )
    # WGS 84 <-> RDN2008 is a 1 m-accuracy operation that is not exactly invertible
    np.testing.assert_allclose(
        frame.to_internal(xyz, crs=crs), frame.to_internal(UTM), atol=1e-3
    )


def test_local_frame_shifts_large_values() -> None:
    """A UTM-sized block gets a shift and warns that it looks projected."""
    local = ReferenceSystem.local(UTM)
    with pytest.warns(UserWarning, match="projected"):
        internal = local.to_internal(UTM)
    np.testing.assert_allclose(local.from_internal(internal), UTM)
    assert np.abs(internal).max() < 1e4


def test_warnings() -> None:
    """Ballpark, vertical, geocentric, area, projected-looking, ensemble, sigmas."""
    frame = _frame()
    with pytest.raises(ValueError, match="ballpark"):
        frame.to_internal([11.0, 45.0, 100.0], crs="EPSG:4267")  # NAD27
    with pytest.raises(ValueError, match="geocentric"):
        ReferenceSystem.from_crs("EPSG:4978", origin=ORIGIN)
    with pytest.raises(ValueError, match="vertical"):
        ReferenceSystem.from_crs("EPSG:7791+EPSG:3855", origin=ORIGIN)
    with pytest.warns(UserWarning, match="area of use"):
        frame.to_internal(UTM[:, [1, 0, 2]])  # E/N swapped
    with pytest.warns(UserWarning, match="projected"):
        ReferenceSystem.local().to_internal(UTM)
    with pytest.warns(UserWarning, match="ensemble"):
        ReferenceSystem.from_crs("EPSG:32632", origin=ORIGIN, verbose=False)
    with pytest.warns(UserWarning, match="not rotated"):
        frame.check_sigmas([np.array([0.02, 0.05, 0.10])])
