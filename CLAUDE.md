# pycolmap_ba

## Architecture rule: the core stays independent

`pycolmap_ba.core` (and the `geometry` module it relies on) is a bundle-adjustment
library built **on pycolmap**. It works on **plain input data**: dicts, numpy
arrays, pandas DataFrames, `pycolmap` objects. It must never depend on anything
built on top of it.

- Core code must not import `crs`, `project`, `collimation`, `georef`, `plotting`,
  `utils`, or pyproj / open3d / any optional extra. Dependencies point one way: layers on top
  import the core, never the reverse. The one exception: `ref_cloud` imports open3d
  inside its functions, for the nearest-neighbour search.
- Never add a cost function written in Python: on a real block it deadlocks
  (`docs/guide/implementation_notes.md`).
- Everything else is an optional layer: reference systems (`crs`), the
  `Project` data container and its step functions (`project`), alignment
  (`georef`), plotting, export, reports. A new feature that needs project
  metadata, a CRS, file paths or a dataset convention goes in a layer, not in
  the core. If the core needs a new capability, add it as a plain-data
  parameter, then wire it from the layer.
- The core must stay usable without a `Project`: its functions take the inputs
  directly (see `georef_bundle_adjustment.ipynb` in stereosfm, which does).
- `tests/test_core_independence.py` enforces the import rule.

## Conventions

- `Project` only stores data. Processing steps are plain functions taking a
  `Project`; do not grow it into a pipeline or workflow class.
- Heights are ellipsoidal; no geoid handling (`crs`).
