"""Run the benchmark cases, print the table and compare with the reference results.

    python benchmarks/run.py                       # the full scenes, all their cases
    python benchmarks/run.py aerial-nadir --cases gcp cloud
    python benchmarks/run.py --update              # accept as new reference

Exits with an error if a case fails or is clearly less accurate than the reference
in `reference/<scene>.csv`. The last results are kept in `<data>/results/`. Prepare the
scenes first with `prepare.py`.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import pycolmap
from cases import CASES, load_block, run_case
from datasets import SCENES
from scenes import DATA_DIR, REPO, load_truth

REFERENCE = Path(__file__).parent / "reference"
# Errors that must not grow by more than this factor. Solver threads and the version
# of COLMAP move the last digits, not this much.
TOLERANCE = 1.25
ERRORS = ["check_3d", "centre_rmse", "rotation_deg"]
SHOWN = {
    "check_xy": ("check xy", 1000, "{:.1f}"),
    "check_z": ("check z", 1000, "{:.1f}"),
    "check_3d": ("check 3D", 1000, "{:.1f}"),
    "centre_rmse": ("centre", 1000, "{:.1f}"),
    "rotation_deg": ("rot deg", 1, "{:.4f}"),
    "focal_ppm": ("focal ppm", 1, "{:.0f}"),
    "sigma0_ratio": ("s0 ratio", 1, "{:.2f}"),
    "check_chi2": ("chi2 chk", 1, "{:.2f}"),
    "centre_chi2": ("chi2 cam", 1, "{:.2f}"),
    "cloud_matched": ("matched", 1, "{:.2f}"),
    "passes": ("passes", 1, "{:.0f}"),
    "seconds": ("s", 1, "{:.0f}"),
}


def run_scene(name: str, cases: list[str], seeds: int, data: Path) -> pd.DataFrame:
    """Mean scores of each case (RMS for the errors) over the survey realisations."""
    scene = SCENES[name]
    truth = load_truth(scene, data)
    rows: dict[str, list[dict[str, float]]] = {case: [] for case in cases}
    for seed in range(seeds):
        block = load_block(scene, truth, data, seed)
        for case in cases:
            started = time.perf_counter()
            try:
                scores = run_case(block, case)
            except Exception:  # noqa: BLE001 - one failing case must not stop the rest
                traceback.print_exc()
                scores = {"failed": 1.0}
            scores["seconds"] = time.perf_counter() - started
            rows[case].append(scores)
            print(f"  {name} seed {seed}: {case} {scores['seconds']:.0f} s", flush=True)
    table = {}
    for case, scores in rows.items():
        frame = pd.DataFrame(scores)
        mean = frame.mean()
        rms = [c for c in frame if c.startswith("check_") and "chi2" not in c]
        rms += [c for c in ("centre_rmse",) if c in frame]
        mean[rms] = np.sqrt((frame[rms] ** 2).mean())
        table[case] = mean
    return pd.DataFrame(table).T.rename_axis("case")


def show(table: pd.DataFrame) -> str:
    """The main columns as text, lengths in millimetres."""
    text = pd.DataFrame(index=table.index)
    for column, (title, factor, form) in SHOWN.items():
        if column in table:
            text[title] = [
                "-" if pd.isna(v) else form.format(v * factor) for v in table[column]
            ]
    return text.to_string()


def regressions(table: pd.DataFrame, reference: pd.DataFrame) -> list[str]:
    """Cases that failed, or are less accurate than the reference."""
    problems = []
    for case, row in table.iterrows():
        if row.get("failed", 0) > 0:
            problems.append(f"{case}: failed")
        if case not in reference.index:
            continue
        for error in ERRORS:
            new, old = row.get(error, np.nan), reference.loc[case].get(error, np.nan)
            if new > TOLERANCE * old:
                problems.append(f"{case}: {error} {new:.3g}, reference {old:.3g}")
    return problems


def save(table: pd.DataFrame, path: Path) -> None:
    """Write the cases of `table`, keeping the others already in the file."""
    if path.exists():
        old = pd.read_csv(path, index_col=0)
        table = pd.concat([table, old.loc[old.index.difference(table.index)]])
    path.parent.mkdir(parents=True, exist_ok=True)
    order = [case for case in CASES if case in table.index]
    table.loc[order].to_csv(path, float_format="%.5g")
    print(f"wrote {path}")


def _commit() -> str:
    """Commit of the code under test, marked if there are local changes."""
    command = ["git", "-C", str(REPO), "describe", "--always", "--dirty"]
    done = subprocess.run(command, capture_output=True, text=True, check=False)
    return done.stdout.strip() or "unknown"


def main() -> None:
    """Parse the arguments, run, compare."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("scenes", nargs="*", help=f"from {list(SCENES)}")
    parser.add_argument(
        "--cases", nargs="+", choices=CASES, metavar="CASE", help="default: all"
    )
    parser.add_argument("--seeds", type=int, default=1, help="survey realisations")
    parser.add_argument("--data", type=Path, default=DATA_DIR)
    parser.add_argument("--update", action="store_true", help="save as reference")
    args = parser.parse_args()
    scenes = args.scenes or ["aerial", "statue", "courtyard"]
    if unknown := set(scenes) - set(SCENES):
        parser.error(f"unknown scenes {sorted(unknown)}, choose from {list(SCENES)}")

    pycolmap.logging.minloglevel = pycolmap.logging.Level.ERROR.value
    problems = []
    for name in scenes:
        cases = [
            case
            for case in args.cases or CASES
            if SCENES[name].cases is None or case in SCENES[name].cases
        ]
        if not cases:
            print(f"{name}: none of these cases applies")
            continue
        table = run_scene(name, cases, args.seeds, args.data)
        print(f"\n{name} (lengths in mm)\n{show(table)}\n")
        save(
            table.assign(pycolmap=pycolmap.__version__, commit=_commit()),
            args.data / "results" / f"{name}.csv",
        )
        path = REFERENCE / f"{name}.csv"
        if args.update:
            save(table, path)
        elif path.exists():
            found = regressions(table, pd.read_csv(path, index_col=0))
            problems += [f"{name} {p}" for p in found]
        else:
            print(f"no reference for {name}; --update creates it")
            problems += [f"{name} {p}" for p in regressions(table, pd.DataFrame())]
    for problem in problems:
        print("REGRESSION", problem)
    sys.exit(bool(problems))


if __name__ == "__main__":
    main()
