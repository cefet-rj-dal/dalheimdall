"""Shared helpers for the dalheimdall validations against the original articles.

Every validation script writes ``results/<method>/paper_comparison.csv`` with
one row per number printed in the article that the script reproduces:

* ``method``: the dalheimdall detector (``dfr_<name>``);
* ``experiment``: table or figure of the article and the setting;
* ``metric``: what is measured;
* ``observed``: the value obtained with dalheimdall;
* ``paper``: the value printed in the article;
* ``deviation_pct``: ``100 * (observed - paper) / |paper|`` (empty when the
  article value is 0);
* ``abs_difference``: ``observed - paper``;
* ``heimdall``: the value of the R heimdall validation, when it reported one;
* ``primary``: True for the rows that enter the headline deviation of the
  method; False for sensitivity variants of settings the article leaves open;
* ``note``: protocol details.

The data are those of the heimdall validations (``heimdall/data-real``),
mounted read-only at ``DATA`` (default ``/data``).
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = Path(os.environ.get("HEIMDALL_DATA", "/data"))
RESULTS = ROOT / "results"
# heimdall/development/validation/results, mounted read-only (reference-code outputs).
HEIMDALL_RESULTS = Path(os.environ.get("HEIMDALL_RESULTS", "/heimdall_results"))


def out_dir(method: str) -> Path:
    path = RESULTS / method
    path.mkdir(parents=True, exist_ok=True)
    return path


def deviation_pct(observed: float, paper: float) -> float:
    if observed is None or paper is None:
        return math.nan
    observed, paper = float(observed), float(paper)
    if math.isnan(observed) or math.isnan(paper) or paper == 0:
        return math.nan
    return 100.0 * (observed - paper) / abs(paper)


def comparison_row(method: str, experiment: str, metric: str, observed: Any, paper: Any,
                   heimdall: Any = math.nan, note: str = "", primary: bool = True) -> dict[str, Any]:
    obs = float(observed) if observed is not None else math.nan
    pap = float(paper) if paper is not None else math.nan
    return {
        "method": method,
        "experiment": experiment,
        "metric": metric,
        "observed": obs,
        "paper": pap,
        "deviation_pct": deviation_pct(obs, pap),
        "abs_difference": obs - pap,
        "heimdall": float(heimdall) if heimdall is not None else math.nan,
        "primary": bool(primary),
        "note": note,
    }


def write_comparison(method: str, rows: list[dict[str, Any]]) -> pd.DataFrame:
    frame = pd.DataFrame(rows)
    folder = method[4:] if method.startswith("dfr_") else method
    frame.to_csv(out_dir(folder) / "paper_comparison.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20, "display.max_rows", 500):
        print(frame.drop(columns=["note"]).round(4).to_string(index=False))
    pct = frame.loc[frame["primary"], "deviation_pct"].abs()
    print(f"\n{method}: {int(frame['primary'].sum())} primary article values, mean |deviation| "
          f"{np.nanmean(pct):.2f}% (median {np.nanmedian(pct):.2f}%)")
    return frame
