"""Percentage error (observed - article) / article of every dalheimdall validation
result available in results/, without re-running anything.

Sources:
* results/<m>/paper_comparison.csv where the validation finished;
* mmqt: the comparison table printed in results/mmqt/run.txt (the CSV was not kept);
* greedyks: rebuilt from the per-run CSVs in results/greedyks/ and the article
  values of validate_greedyks.py (the run stopped before writing the comparison);
  Table 6 from results/greedyks/run.txt.

Writes results/percentage_error_rows.csv and results/percentage_error_summary.csv.
Usage: python develop/validation/percentage_error.py
"""

from __future__ import annotations

import ast
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
METHODS = ["mmqt", "eikmeans", "mcd", "psi", "onlinebcp", "qts", "cosine", "wwaggr", "indid", "padd", "studd",
           "greedyks", "iks"]


def pct(obs: float, paper: float) -> float:
    if obs is None or paper is None or math.isnan(obs) or math.isnan(paper) or paper == 0:
        return math.nan
    return 100.0 * (obs - paper) / paper


def mmqt_rows() -> list[dict]:
    rows = []
    pat = re.compile(r"^dfr_mmqt\s+(.+?)\s{2,}(\S.*?)\s+(-?[\d.]+)\s+(-?[\d.]+)\s+(-?[\d.]+|NaN)\s+(-?[\d.]+)\s+"
                     r"(-?[\d.]+|NaN)\s+(True|False)$")
    for line in (RES / "mmqt" / "run.txt").read_text().splitlines():
        m = pat.match(line.strip())
        if m:
            rows.append({"method": "dfr_mmqt", "experiment": m[1].strip(), "metric": m[2].strip(),
                         "observed": float(m[3]), "paper": float(m[4]), "heimdall": float(m[7]), "primary": m[8] == "True",
                         "source": "run.txt (4-decimal print)"})
    return rows


def greedyks_rows() -> list[dict]:
    tree = ast.parse((HERE / "greedyks" / "validate_greedyks.py").read_text())
    const = {t.targets[0].id: eval(compile(ast.Expression(t.value), "c", "eval"), {"__builtins__": {}}) for t in tree.body
             if isinstance(t, ast.Assign) and isinstance(t.targets[0], ast.Name)
             and t.targets[0].id in {"PAPER_EFF", "PAPER_ERR"}}
    key = lambda v: float(f"{v:.3g}")  # noqa: E731
    rows = []
    m = re.search(r"index (\d+) .* D = ([\d.]+)", (RES / "greedyks" / "run.txt").read_text())
    if m:
        rows.append({"method": "dfr_greedyks", "experiment": "Table 6, call center", "metric": "drift index",
                     "observed": float(m[1]), "paper": 1638.0, "primary": True, "source": "run.txt"})
        rows.append({"method": "dfr_greedyks", "experiment": "Table 6, call center", "metric": "D at the drift",
                     "observed": float(m[2]), "paper": 0.039804, "primary": True, "source": "run.txt"})
    for exp, (values, paper) in const["PAPER_EFF"].items():
        f = RES / "greedyks" / f"effectiveness_{exp}.csv"
        if not f.exists():
            continue
        res = pd.read_csv(f)
        reps = res["run"].nunique()
        i = 0
        for kind in ["normal", "uniform", "exp"]:
            for v in values:
                x = res[(res["type"] == kind) & (res[exp].map(key) == key(v))]["greedyks"].to_numpy(float)
                ok = x[~np.isnan(x) & (x >= 0)]
                delay = float(ok.mean()) if ok.size else math.nan
                rows.append({"method": "dfr_greedyks", "experiment": f"Tables 2-5, {exp}={v:.4g}, {kind}",
                             "metric": "mean delay", "observed": delay, "paper": float(paper[i].split("/")[2]),
                             "primary": True, "source": f"effectiveness_{exp}.csv ({reps} of 100 runs)"})
                i += 1
    for exp, (values, paper) in const["PAPER_ERR"].items():
        f = RES / "greedyks" / f"error_{exp}.csv"
        if not f.exists():
            continue
        res = pd.read_csv(f)
        reps = res["run"].nunique()
        for kind in ["normal", "uniform", "exp"]:
            for k, v in enumerate(values):
                sub = res[(res["type"] == kind) & (res[exp].map(key) == key(v))]
                rows.append({"method": "dfr_greedyks", "experiment": f"Figures 2/3/5, {exp}={v:g}, {kind}",
                             "metric": "mean absolute error of D (paper read off a log plot)",
                             "observed": sub["error"].mean(), "paper": paper[kind][k], "primary": False,
                             "source": f"error_{exp}.csv ({reps} of 100 runs)"})
    return rows


def main() -> None:
    frames = []
    status = {}
    for m in METHODS:
        f = RES / m / "paper_comparison.csv"
        if f.exists():
            d = pd.read_csv(f)
            if "primary" not in d:
                d["primary"] = True
            d["source"] = "paper_comparison.csv"
            frames.append(d.reindex(columns=["method", "experiment", "metric", "observed", "paper", "heimdall",
                                               "primary", "note", "source"]))
            status[m] = "complete"
        elif m == "mmqt":
            frames.append(pd.DataFrame(mmqt_rows()))
            status[m] = "complete (from run.txt)"
        elif m == "greedyks":
            frames.append(pd.DataFrame(greedyks_rows()))
            status[m] = "partial (run interrupted)"
        else:
            status[m] = "not run / no output"
    data = pd.concat(frames, ignore_index=True)
    data["primary"] = data["primary"].astype(bool)
    data["error_pct"] = [pct(o, p) for o, p in zip(data.observed, data.paper)]
    data["heimdall_error_pct"] = [pct(h, p) for h, p in zip(data.heimdall, data.paper)]
    data.to_csv(RES / "percentage_error_rows.csv", index=False)

    out = []
    for m in METHODS:
        part = data[data.method == f"dfr_{m}"]
        prim = part[part.primary]
        e = prim.error_pct.dropna()
        out.append({"method": f"dfr_{m}", "status": status[m], "rows": len(part), "primary_rows": len(prim),
                    "primary_with_pct": len(e),
                    "mean_error_pct": e.mean() if len(e) else math.nan,
                    "mean_abs_error_pct": e.abs().mean() if len(e) else math.nan,
                    "median_abs_error_pct": e.abs().median() if len(e) else math.nan,
                    "max_abs_error_pct": e.abs().max() if len(e) else math.nan,
                    "share_abs_le_5pct": (e.abs() <= 5).mean() * 100 if len(e) else math.nan,
                    "share_abs_le_10pct": (e.abs() <= 10).mean() * 100 if len(e) else math.nan,
                    "all_rows_mean_abs_error_pct": part.error_pct.abs().mean() if len(part) else math.nan})
    summary = pd.DataFrame(out)
    summary.to_csv(RES / "percentage_error_summary.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(summary.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
