# pycolmap_ba

Custom bundle adjustment on top of pycolmap: ground control points (GCPs), pose priors, reference-cloud constraints, and posterior covariance estimation.

- Code: [src/pycolmap_ba/](src/pycolmap_ba/)

## Setup

```bash
uv sync                    # core: pycolmap, pyceres, numpy, pandas, matplotlib, OpenCV
uv sync --extra cloud      # + open3d (~1 GB), for reference-cloud constraints and export
uv sync --extra examples   # + open3d and what the examples/ notebooks need
```

pycolmap comes from a local ONNX-enabled wheel (PyPI wheels crash on ALIKED/LightGlue), which pins Python to 3.12. See [docs/building_pycolmap_onnx.md](docs/building_pycolmap_onnx.md).

Or skip the local build and use Docker, with CUDA and the COLMAP GUI: see [docs/docker.md](docs/docker.md).

## Tests and example

```bash
uv run pytest
```

The tests ([tests/](tests/)) run on a synthetic pycolmap block with known truth: each one moves the block by a 7-DoF similarity the tie points cannot see, and checks that markers, camera pose priors or a reference cloud bring it back. [examples/synthetic_custom_bundle_adjustment.ipynb](examples/synthetic_custom_bundle_adjustment.ipynb) walks through the same setup step by step, with all three constraints in one bundle (needs the `examples` extra).

## Real-data examples (ENRICH)

[examples/enrich/](examples/enrich/) runs the GCP bundle adjustment on the synthetic [ENRICH](https://doi.org/10.17632/md7f7c5pzn) datasets:

- [enrich_aerial_gcp_ba.ipynb](examples/enrich/enrich_aerial_gcp_ba.ipynb): aerial nadir block, metres.
- [enrich_statue_gcp_ba.ipynb](examples/enrich/enrich_statue_gcp_ba.ipynb): close-range statue, millimetres.

[enrich_data.py](examples/enrich/enrich_data.py) is a small loader returning plain dataframes. The data is not in the repo: `load()` tries to download it from the official record into `examples/enrich/data/`. If that fails, download `ENRICH-Aerial.zip` / `ENRICH-Statue.zip` from the project page, unpack them there (or symlink an existing copy to `examples/enrich/data`), and the loader finds them.

## Docs

- [GCP bundle adjustment](docs/gcp_bundle_adjustment.md)
- [Reference-cloud bundle adjustment](docs/reference_cloud_bundle_adjustment.md)
- [Posterior covariance](docs/posterior_covariance.md)
- [Pre-alignment and reporting plan](docs/prealign_compatibility_and_report_plan.md)
- [Building pycolmap with ONNX](docs/building_pycolmap_onnx.md)
- [Docker image](docs/docker.md)
