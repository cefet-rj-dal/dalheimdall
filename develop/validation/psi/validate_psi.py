"""Validation of dalheimdall ``psi()`` / ``dfr_psi`` against Kurian and Allali (2024),
"Detecting drifts in data streams using Kullback-Leibler (KL) divergence measure
for data engineering applications", J. Data, Inf. and Management 6, 207-216,
and its SAS code (https://github.com/FrancisKurian/Kullback).

Protocol of heimdall/development/validation/psi/run_psi.R: the base and
"through the door" (TTD) samples of Data_Simulation.sas (100,000 records, four
fields, one data issue per field) are drawn with 20 seeds (numpy instead of
SAS/R random streams). Tables 4-6: total PSI at deciles and demi-deciles,
mean over the seeds, and the PSI predicted for the share of moved records of
the paper's draw (linear fit over the seeds). The stream detector is checked
against psi() on one stream.

Usage: python develop/validation/psi/validate_psi.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import comparison_row, out_dir, write_comparison  # noqa: E402

from dalheimdall.detectors.statistical import dfr_psi, psi  # noqa: E402

METHOD = "dfr_psi"
OUT = out_dir("psi")
FIELDS = ["AdResponse", "SalesVolume", "Deposits", "CBM"]
PAPER = {  # Table 6
    (10, "AdResponse"): 0.06724, (10, "SalesVolume"): 0.12452, (10, "Deposits"): 0.22527, (10, "CBM"): 0.17107,
    (20, "AdResponse"): 0.11105, (20, "SalesVolume"): 0.1343, (20, "Deposits"): 0.34083, (20, "CBM"): 0.22762,
}
HEIMDALL = {
    (10, "AdResponse"): 0.0672, (10, "SalesVolume"): 0.1249, (10, "Deposits"): 0.2260, (10, "CBM"): 0.1769,
    (20, "AdResponse"): 0.1111, (20, "SalesVolume"): 0.1350, (20, "Deposits"): 0.3413, (20, "CBM"): 0.2357,
}
HEIMDALL_COND = {
    (10, "AdResponse"): 0.0675, (10, "Deposits"): 0.2252, (10, "CBM"): 0.1713,
    (20, "AdResponse"): 0.1117, (20, "Deposits"): 0.3402, (20, "CBM"): 0.2279,
}
# Share of records moved by the data issue in the paper's draw (Appendix tables).
PAPER_MOVED = {"AdResponse": 0.0902 / 0.9, "Deposits": 0.1799 / 0.9, "CBM": 0.0237 + 0.0499 + 0.0493}


def simulate(seed: int, n: int = 100_000) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    base = pd.DataFrame({
        "SalesVolume": np.round(rng.normal(350000, 13000, n), -1),
        "Deposits": np.round(rng.normal(75000, 20000, n), -1),
        "AdResponse": np.round(rng.normal(8000, 800, n), -1),
        "CBM": np.round(rng.normal(610, 50, n)),
    })
    ttd = base.copy()
    sales = (base.SalesVolume >= 0) & (base.SalesVolume <= 341224) & (rng.uniform(size=n) <= 0.5)
    ttd.loc[sales, "SalesVolume"] = base.SalesVolume[sales] * 1.1
    dep = rng.uniform(size=n) <= 0.2
    ttd.loc[dep, "Deposits"] = base.Deposits[dep] / 1000
    ad = rng.uniform(size=n) <= 0.1
    ttd.loc[ad, "AdResponse"] = 0.0
    cbm = (base.CBM > 643) & (rng.uniform(size=n) <= 0.5)
    ttd.loc[cbm, "CBM"] = base.CBM[cbm] - 200
    return base[FIELDS], ttd[FIELDS]


def main() -> None:
    runs = []
    for seed in range(1, 21):
        base, ttd = simulate(seed)
        moved = {f: float(np.mean(ttd[f].to_numpy() != base[f].to_numpy())) for f in FIELDS}
        for bins in (10, 20):
            summary = psi(base, ttd, bins=bins)["summary"]
            for _, r in summary.iterrows():
                runs.append({"seed": seed, "bins": bins, "field": r.feature, "psi": r.psi,
                             "level": r.level, "moved": moved[r.feature]})
    runs = pd.DataFrame(runs)
    runs.to_csv(OUT / "psi_runs.csv", index=False)

    rows = []
    table = []
    for (bins, field), part in runs.groupby(["bins", "field"], sort=False):
        mean, sd = part.psi.mean(), part.psi.std()
        paper = PAPER[(bins, field)]
        table.append({"bins": bins, "field": field, "psi": mean, "psi_sd": sd, "paper": paper,
                      "z": (mean - paper) / sd})
        rows.append(comparison_row(METHOD, f"Table 6, {'deciles' if bins == 10 else 'demi-deciles'}",
                                   f"total PSI {field} (mean of 20 draws)", mean, paper, HEIMDALL[(bins, field)]))
    for (bins, field), part in runs.groupby(["bins", "field"], sort=False):
        if field not in PAPER_MOVED:
            continue
        slope, intercept = np.polyfit(part.moved, part.psi, 1)
        predicted = intercept + slope * PAPER_MOVED[field]
        rows.append(comparison_row(
            METHOD, f"Table 6, {'deciles' if bins == 10 else 'demi-deciles'}",
            f"total PSI {field} (predicted for the paper's draw)", predicted, PAPER[(bins, field)],
            HEIMDALL_COND[(bins, field)],
            note="linear fit of PSI on the share of moved records, evaluated at the paper's share"))
    pd.DataFrame(table).to_csv(OUT / "tables_4_6.csv", index=False)

    # Stream detector gives the PSI of psi() on each window.
    base, ttd = simulate(1000)
    stream = pd.concat([base.iloc[:12000], ttd.iloc[12000:14000]], ignore_index=True)
    model = dfr_psi(n_reference=10000, window_size=1000).fit(stream)
    out = model.drifter_output.dropna()
    direct = np.array([psi(stream.iloc[:10000], stream.iloc[10000 + i * 1000:11000 + i * 1000])["summary"].psi
                       for i in range(len(out))])
    same = np.allclose(out[[f"psi_{f}" for f in FIELDS]].to_numpy(dtype=float), direct, atol=1e-12)
    print(f"dfr_psi windows equal to psi(): {same}; drift reported: {model.drifted}")
    write_comparison(METHOD, rows)


if __name__ == "__main__":
    main()
