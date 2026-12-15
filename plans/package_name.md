# Plan: a better name for the package

Status: **open, nothing renamed.** The decision is pending; the rename itself is a
mechanical change (checklist below).

## Why

`pycolmap_ba` says "bundle adjustment on pycolmap". The package now also holds
reference-system handling (`crs`), a survey data container with its processing steps
(`project`), gcp-collimator import, georeferencing, reports and plots. The "ba" undersells
it, and the `pycolmap_` prefix suggests an official pycolmap add-on.

## What the name should say

- Georeferenced, constrained adjustment (markers, pose and intrinsics priors, a reference
  cloud) with survey data as input.
- Short, importable, lowercase, and not mistaken for COLMAP itself.
- The core stays "based on pycolmap": say it in the README, not necessarily in the name.

## Candidates

All are unused on PyPI (checked 2026-12-15; not checked: trademarks, GitHub, conda).
A name should carry **bundle**: "adjustment" alone covers any surveying network.

| Name | For | Against |
|---|---|---|
| `geobundle` | "georeferenced bundle adjustment" at a glance; short; "bundle" is specific to image-based adjustment | does not say SfM or COLMAP |
| `georef_bundle` | says the main use (georeferencing a block by bundle adjustment) | longer import |
| `controlbundle` | says what it adds: control (markers, priors, reference cloud) in the bundle | no geo; the CRS and survey side is not visible |
| `georef_ba` | short form of the above | "ba" is an acronym |
| `geoba` | shortest | the acronym says nothing to a newcomer |
| `geosfm` | geo + SfM | no adjustment; close to the stereosfm project |
| `geoadjust` | readable | too general: any survey adjustment |
| `geocolmap` | short | reads like an official COLMAP variant |
| `pycolmap_ba` (keep) | no churn | "ba" undersells the package; the prefix suggests an official add-on |

## Recommendation

`geobundle`, with `georef_bundle` as the runner-up if you want the georeferencing use
spelled out. Layers keep their names: `geobundle.core`, `.crs`, `.project`,
`.collimation`, `.plotting`. The README says "built on pycolmap".

## Rename checklist

1. `git mv src/pycolmap_ba src/<name>`; project and distribution name in `pyproject.toml`
   (`name`, `packages`, the `[tool.ruff.lint.isort]` first-party entry), the Docker image
   and compose service names if they carry it.
2. All imports and references: `src/`, `tests/`, `examples/`, `sandbox/`, notebooks, docs,
   `README.md`, `CLAUDE.md`, `plans/`, `docs/` code samples, the test that guards the core
   independence (`FORBIDDEN` module names).
3. Dependent projects: stereosfm (`pyproject.toml` source `pycolmap-ba = {path = ...}`,
   imports in `georef_bundle_adjustment*.ipynb`), then re-lock (`uv lock`).
4. Optional: leave a `pycolmap_ba` shim that re-exports the new package with a
   `DeprecationWarning` for one release. Skip it if the package has no other users.
5. Rename the repository and the folder last, so paths in editors and notebooks do not break
   mid-way.

## When

After the docs restructure and before the core-inputs refactor starts
([core_inputs.md](core_inputs.md)): both touch every import and every doc, so doing the
rename in one commit between them avoids editing the same lines twice.

## Open

- Pick the name (and check trademarks, GitHub and conda for it).
- Keep a deprecation shim, or break cleanly.
