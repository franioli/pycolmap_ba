"""Reference systems: solve in a local metric frame, speak the project's CRS.

A bundle adjustment needs a Euclidean metric frame. Coordinates in a projected
system (UTM, ...) are not one: the grid scale differs from the ground scale, the
axes are rotated by the meridian convergence, and the height is not metric in the
same way. Raw ECEF is Euclidean but ill-conditioned (values around 6.4e6 m,
float32 spacing 0.5 m). The solver therefore runs in a **topocentric ENU frame**:
an exact rigid motion of ECEF, centred near the block, in which every distance
and angle is true. `ReferenceSystem` converts into it and back, point by point.

    rs = ReferenceSystem.from_crs("EPSG:7791", xyz=camera_xyz.values())
    internal = rs.to_internal(xyz_utm)            # (..., 3), metres
    xyz_utm = rs.from_internal(internal)

`pycolmap_ba.project` stores a `ReferenceSystem` with the rest of the project
data and does the conversions of the processing steps, so callers rarely use
this module directly.

Scope: **all heights are ellipsoidal**. No geoid or vertical datum is handled; a
compound CRS is rejected.

Needs the `geo` extra (pyproj).
"""

from __future__ import annotations

import json
import warnings
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from functools import cache, cached_property
from typing import Any

import numpy as np
import pycolmap
from pyproj import CRS, Proj, Transformer
from pyproj.transformer import TransformerGroup

from .geometry import umeyama

__all__ = ["ReferenceSystem"]

_ROUNDTRIP_TOL_M = 1e-6
_CONVERGENCE_WARN_DEG = 0.1


@cache
def _transformer(src_wkt: str, dst_wkt: str, allow_ballpark: bool) -> tuple[Any, float]:
    """Best transformer between two 3D CRS, with the accuracy warnings (W1, W2).

    Cached, so each pair warns once. The accuracy is in metres, -1 if PROJ does
    not know it (pure conversions without a datum change are exact regardless).
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # pyproj's own warning; ours names the grid
        group = TransformerGroup(src_wkt, dst_wkt, always_xy=True)
    if not group.transformers:
        raise ValueError("no transformation between the two reference systems")
    best = group.transformers[0]
    if "ballpark" in best.description.lower() and not allow_ballpark:
        raise ValueError(
            "the only available transformation is a ballpark one (no real datum "
            f"transformation): {best.description!r}. Install the grid or give the "
            "inputs in the project datum; allow_ballpark=True accepts it knowingly."
        )
    if not group.best_available:
        grids = sorted(
            {g.short_name for op in group.unavailable_operations for g in op.grids}
        )
        warnings.warn(
            f"the best transformation is not available (missing grid {grids}); "
            f"using {best.description!r}, accuracy {best.accuracy} m. "
            "Try `projsync` or pyproj.network.set_network_enabled().",
            stacklevel=3,
        )
    return best, float(best.accuracy)


def _check_crs(crs: CRS, project: bool = False) -> CRS:
    if project and crs.is_geocentric:
        raise ValueError(
            "a geocentric CRS cannot be the project CRS (give its geographic or a "
            "projected CRS); it is accepted as the `crs` of an input"
        )
    if crs.is_compound or crs.is_vertical:
        raise ValueError(
            f"{crs.name!r} has a vertical component: only ellipsoidal heights are "
            "supported, give the horizontal or 3D geodetic CRS instead"
        )
    datum = crs.geodetic_crs.datum
    if datum is not None and datum.type_name in (
        "Datum Ensemble",
        "Dynamic Geodetic Reference Frame",
    ):
        warnings.warn(
            f"{crs.name!r} is a {datum.type_name.lower()}: coordinates are only "
            "defined to about a metre (ensemble) or depend on an epoch that is "
            "not handled here (dynamic).",
            stacklevel=3,
        )
    return crs


def _warn_outside_area(crs: CRS, lon: np.ndarray, lat: np.ndarray) -> None:
    area = crs.area_of_use
    if area is None:
        return
    outside = (
        (lon < area.west) | (lon > area.east) | (lat < area.south) | (lat > area.north)
    )
    if outside.any():
        warnings.warn(
            f"{int(outside.sum())} of {outside.size} points are outside the area of "
            f"use of {crs.name!r} ({area.name}): wrong zone, swapped E/N, or a "
            "wrong CRS?",
            stacklevel=3,
        )


def _looks_projected(xyz: np.ndarray) -> bool:
    """True if values look like UTM/national grid metres rather than local ones."""
    e, n = xyz[..., 0], xyz[..., 1]
    return bool(np.all((e > 1.5e5) & (e < 9e5) & (n > 1e5) & (n < 1e7)))


@dataclass(frozen=True, repr=False)
class ReferenceSystem:
    """A CRS and the internal metric frame the bundle runs in.

    Prefer `from_crs` / `local` over the constructor.

    Attributes:
        crs: The project CRS (projected or geographic; ellipsoidal heights). None
            for a local Cartesian frame, which is only a shift.
        origin: `(lon, lat, h)` of the topocentric origin, degrees and metres; for
            a local frame, the `(x, y, z)` shift subtracted from the inputs.
        false_origin: Added to the topocentric ENU coordinates so they stay
            positive and recognisable (not a datum choice). Ignored when local.
        allow_ballpark: Accept ballpark datum transformations instead of raising.
    """

    crs: CRS | None
    origin: tuple[float, float, float]
    false_origin: tuple[float, float, float] = (0.0, 0.0, 0.0)
    allow_ballpark: bool = False

    # ---- construction -------------------------------------------------------

    @classmethod
    def from_crs(
        cls,
        crs: str | CRS,
        xyz: Iterable[np.ndarray] | np.ndarray | None = None,
        origin: tuple[float, float, float] | None = None,
        false_origin: tuple[float, float, float] = (0.0, 0.0, 0.0),
        allow_ballpark: bool = False,
        verbose: bool = True,
    ) -> ReferenceSystem:
        """Frame for a CRS; the ENU origin is `origin` or the centroid of `xyz`.

        Args:
            crs: Anything pyproj accepts, e.g. `"EPSG:7791"`.
            xyz: Coordinates in `crs` that define the block (camera positions,
                markers). Needed only when `origin` is None; the origin is their
                centroid, rounded (1e-4 deg, 10 m) so it is reproducible.
            origin: `(lon, lat, h)` of the ENU origin, to match an existing frame.
            false_origin: Offset added to the ENU coordinates.
            allow_ballpark: See the class.
            verbose: Print `summary()`.
        """
        crs = _check_crs(CRS.from_user_input(crs), project=True)
        if origin is None:
            if xyz is None:
                raise ValueError("give either origin or xyz to place the ENU origin")
            pts = np.asarray(
                list(xyz) if not isinstance(xyz, np.ndarray) else xyz, float
            ).reshape(-1, 3)
            lon, lat, h = _geodetic(crs, crs, pts, allow_ballpark)
            origin = (
                round(float(np.mean(lon)), 4),
                round(float(np.mean(lat)), 4),
                round(float(np.mean(h)), -1),
            )
        frame = cls(
            crs,
            tuple(map(float, origin)),
            tuple(map(float, false_origin)),
            allow_ballpark,
        )
        if verbose:
            print(frame.summary())
        return frame

    @classmethod
    def local(
        cls,
        xyz: Iterable[np.ndarray] | np.ndarray | None = None,
        shift: tuple[float, float, float] | None = None,
    ) -> ReferenceSystem:
        """Local Cartesian frame: no geodesy, only a shift to keep numbers small.

        Args:
            xyz: Coordinates of the block. If their centroid exceeds 1e5 in any
                axis, the shift is that centroid rounded to 100 m; else zero.
            shift: Explicit shift, overrides `xyz`.
        """
        if shift is None:
            shift = (0.0, 0.0, 0.0)
            if xyz is not None:
                pts = np.asarray(
                    list(xyz) if not isinstance(xyz, np.ndarray) else xyz, float
                ).reshape(-1, 3)
                centre = pts.mean(axis=0)
                if np.any(np.abs(centre) > 1e5):
                    shift = tuple(float(v) for v in np.round(centre / 100) * 100)
        return cls(None, tuple(map(float, shift)))

    # ---- conversions --------------------------------------------------------

    @cached_property
    def _geodetic3d(self) -> CRS:
        return self.crs.geodetic_crs.to_3d()

    @cached_property
    def _topo_steps(self) -> str:
        a, b = self.crs.ellipsoid.semi_major_metre, self.crs.ellipsoid.semi_minor_metre
        lon, lat, h = self.origin
        x, y, z = self.false_origin
        return (
            f"+step +proj=topocentric +a={a!r} +b={b!r} "
            f"+lat_0={lat!r} +lon_0={lon!r} +h_0={h!r} "
            f"+step +proj=affine +xoff={x!r} +yoff={y!r} +zoff={z!r}"
        )

    @cached_property
    def _enu(self) -> Transformer:
        """Geodetic (lon, lat, h in degrees/metres) -> internal ENU."""
        a, b = self.crs.ellipsoid.semi_major_metre, self.crs.ellipsoid.semi_minor_metre
        pipeline = (
            f"+proj=pipeline +step +proj=cart +a={a!r} +b={b!r} {self._topo_steps}"
        )
        return Transformer.from_pipeline(pipeline)

    def to_internal(self, xyz: np.ndarray, crs: str | CRS | None = None) -> np.ndarray:
        """Coordinates in a CRS -> internal metric frame. Shape `(..., 3)`.

        Args:
            xyz: East/north/height, lon/lat/height or X/Y/Z, as the CRS defines.
            crs: The CRS of these inputs if it is not the project's; a datum
                transformation is then applied, with its accuracy warnings.

        Raises:
            ValueError: A ballpark datum transformation, or a failed round trip.
        """
        xyz = np.asarray(xyz, dtype=float)
        if self.crs is None:
            if crs is not None:
                raise ValueError("a local frame has no CRS to transform from")
            if _looks_projected(xyz):
                warnings.warn(
                    "inputs look like projected coordinates (UTM / national grid) "
                    "but the frame is local: use ReferenceSystem.from_crs(<EPSG>) so "
                    "the projection scale and convergence are handled.",
                    stacklevel=2,
                )
            return xyz - np.asarray(self.origin)

        src = self.crs if crs is None else _check_crs(CRS.from_user_input(crs))
        internal = self._to_enu(src, xyz)
        if crs is None:
            sample = internal.reshape(-1, 3)[:100]
            back = self._to_enu(self.crs, self.from_internal(sample))
            error = np.abs(back - sample).max() if sample.size else 0.0
            if error > _ROUNDTRIP_TOL_M:
                raise ValueError(f"CRS round trip fails by {error:.2e} m")
        return internal

    def _to_enu(self, src: CRS, xyz: np.ndarray) -> np.ndarray:
        lon, lat, h = _geodetic(src, self.crs, xyz, self.allow_ballpark)
        return np.stack(self._enu.transform(lon, lat, h), axis=-1)

    def from_internal(
        self, xyz: np.ndarray, crs: str | CRS | None = None
    ) -> np.ndarray:
        """Internal metric frame -> the project CRS (or `crs`). Shape `(..., 3)`."""
        xyz = np.asarray(xyz, dtype=float)
        if self.crs is None:
            if crs is not None:
                raise ValueError("a local frame has no CRS to transform to")
            return xyz + np.asarray(self.origin)
        dst = self.crs if crs is None else _check_crs(CRS.from_user_input(crs))
        lon, lat, h = self._enu.transform(
            xyz[..., 0], xyz[..., 1], xyz[..., 2], direction="INVERSE"
        )
        transformer, _ = _transformer(
            self._geodetic3d.to_wkt(), dst.to_3d().to_wkt(), self.allow_ballpark
        )
        return np.stack(transformer.transform(lon, lat, h), axis=-1)

    def ecef_from_internal(self) -> pycolmap.Sim3d:
        """Rigid transform (scale 1) of internal coordinates to ECEF."""
        if self.crs is None:
            raise ValueError("a local frame has no ECEF")
        topo = Transformer.from_pipeline(f"+proj=pipeline {self._topo_steps}")
        internal = np.asarray(self.false_origin) + 1e3 * np.vstack(
            [np.zeros(3), np.eye(3)]
        )
        ecef = np.stack(topo.transform(*internal.T, direction="INVERSE"), axis=-1)
        return umeyama(internal, ecef)

    # ---- information and checks ---------------------------------------------

    def __repr__(self) -> str:
        if self.crs is None:
            return f"ReferenceSystem(local, shift {self.origin})"
        lon, lat, h = self.origin
        return (
            f"ReferenceSystem({self.crs.name!r}, ENU origin lon {lon:.4f}, "
            f"lat {lat:.4f}, h {h:.0f} m)"
        )

    def __str__(self) -> str:
        return self.summary()

    def summary(self) -> str:
        """One-paragraph description: CRS, origin, projection scale, convergence."""
        if self.crs is None:
            return f"local Cartesian frame, shift {self.origin}"
        lon, lat, h = self.origin
        lines = [
            f"project CRS {self.crs.name!r}, internal frame: topocentric ENU at "
            f"lon {lon:.4f}, lat {lat:.4f}, h {h:.0f} m (ellipsoidal heights)"
        ]
        if self.crs.is_projected:
            f = Proj(self.crs).get_factors(lon, lat)
            lines.append(
                f"  grid scale {f.meridional_scale:.7f} "
                f"({(f.meridional_scale - 1) * 1e6:+.0f} ppm), "
                f"convergence {f.meridian_convergence:+.3f} deg: "
                "converted exactly, so neither distorts the block"
            )
        return "\n".join(lines)

    def accuracy_m(self, crs: str | CRS | None = None) -> float:
        """Accuracy PROJ states for the transformation from `crs`, -1 if unknown."""
        if self.crs is None or crs is None:
            return 0.0
        _, acc = _transformer(
            CRS.from_user_input(crs).to_3d().to_wkt(),
            self._geodetic3d.to_wkt(),
            self.allow_ballpark,
        )
        return acc

    def check_sigmas(
        self, sigmas: list[np.ndarray], crs: str | CRS | None = None
    ) -> None:
        """Warn if input sigmas do not fit the conversion.

        Two cases: the datum transformation from `crs` is less accurate than half
        the smallest sigma, or E and N sigmas differ while the grid is rotated by
        the convergence (sigmas are not rotated into the internal axes).

        Args:
            sigmas: `(3,)` sigmas (E, N, U) of the inputs, metres.
            crs: CRS the inputs come from, if not the project's.
        """
        sigmas_arr = np.asarray(sigmas, float).reshape(-1, 3)
        accuracy = self.accuracy_m(crs) if crs is not None else 0.0
        if accuracy > 0.5 * sigmas_arr.min():
            warnings.warn(
                f"the datum transformation has accuracy {accuracy} m, more than "
                f"half of the smallest input sigma ({sigmas_arr.min()} m)",
                stacklevel=3,
            )
        if self.crs is not None and self.crs.is_projected:
            lon, lat, _ = self.origin
            convergence = Proj(self.crs).get_factors(lon, lat).meridian_convergence
            if abs(convergence) > _CONVERGENCE_WARN_DEG and not np.allclose(
                sigmas_arr[:, 0], sigmas_arr[:, 1]
            ):
                warnings.warn(
                    f"sigmas differ in E and N but the grid is rotated by "
                    f"{convergence:+.2f} deg from the internal ENU axes, and "
                    "sigmas are not rotated: use equal E and N sigmas.",
                    stacklevel=3,
                )

    # ---- persistence -------------------------------------------------------

    def to_json(self) -> dict[str, Any]:
        """Serialisable description, enough to rebuild the frame."""
        return {
            "crs": None if self.crs is None else json.loads(self.crs.to_json()),
            "origin": list(self.origin),
            "false_origin": list(self.false_origin),
            "allow_ballpark": self.allow_ballpark,
        }

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> ReferenceSystem:
        """Inverse of `to_json`."""
        crs = None if data["crs"] is None else CRS.from_json_dict(data["crs"])
        return cls(
            crs,
            tuple(data["origin"]),
            tuple(data["false_origin"]),
            data.get("allow_ballpark", False),
        )


def _geodetic(
    src: CRS, project: CRS, xyz: np.ndarray, allow_ballpark: bool
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """`xyz` in `src` -> lon, lat, ellipsoidal h in the geodetic CRS of `project`."""
    xyz = np.asarray(xyz, dtype=float)
    transformer, _ = _transformer(
        src.to_3d().to_wkt(), project.geodetic_crs.to_3d().to_wkt(), allow_ballpark
    )
    lon, lat, h = transformer.transform(xyz[..., 0], xyz[..., 1], xyz[..., 2])
    _warn_outside_area(src, np.asarray(lon), np.asarray(lat))
    return np.asarray(lon), np.asarray(lat), np.asarray(h)
