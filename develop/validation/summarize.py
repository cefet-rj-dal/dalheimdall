"""Collects results/<method>/paper_comparison.csv of every validation into

* results/all_comparisons.csv: every compared value;
* results/summary.csv: per method, the number of article values compared and
  the mean / median / largest absolute percentage deviation, over the primary
  rows, for dalheimdall and, where heimdall reported the same value, for
  heimdall.

Usage: python develop/validation/summarize.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RESULTS, deviation_pct  # noqa: E402

ORDER = ["mmqt", "eikmeans", "mcd", "psi", "onlinebcp", "indid", "cosine", "padd", "studd", "wwaggr", "greedyks",
         "iks", "qts"]
CODE_TARGET = {"cosine", "wwaggr"}  # the article prints no reproducible number: target = its published code


def main() -> None:
    frames = []
    for m in ORDER:
        path = RESULTS / m / "paper_comparison.csv"
        if path.exists():
            frame = pd.read_csv(path)
            if "primary" not in frame:  # written before sensitivity rows existed: every row is primary
                frame["primary"] = True
            frames.append(frame)
        else:
            print(f"missing: {path}")
    data = pd.concat(frames, ignore_index=True)
    data["heimdall_deviation_pct"] = [deviation_pct(h, p) for h, p in zip(data.heimdall, data.paper)]
    data.to_csv(RESULTS / "all_comparisons.csv", index=False)

    rows = []
    for method, part in data.groupby("method", sort=False):
        prim = part[part.primary]
        dev = prim.deviation_pct.abs().dropna()
        both = prim.dropna(subset=["deviation_pct", "heimdall_deviation_pct"])
        within = lambda lim: float(np.mean(dev <= lim)) * 100 if len(dev) else np.nan  # noqa: E731
        rows.append({
            "method": method,
            "target": "published code" if method[4:] in CODE_TARGET else "article",
            "values": len(prim),
            "values_with_pct": len(dev),
            "mean_abs_deviation_pct": dev.mean(),
            "median_abs_deviation_pct": dev.median(),
            "max_abs_deviation_pct": dev.max(),
            "share_within_5pct": within(5),
            "share_within_10pct": within(10),
            "heimdall_mean_abs_deviation_pct": both.heimdall_deviation_pct.abs().mean() if len(both) else np.nan,
            "dalheimdall_mean_abs_deviation_pct_same_rows": both.deviation_pct.abs().mean() if len(both) else np.nan,
            "sensitivity_rows": int((~part.primary).sum()),
        })
    summary = pd.DataFrame(rows)
    summary.to_csv(RESULTS / "summary.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(summary.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
