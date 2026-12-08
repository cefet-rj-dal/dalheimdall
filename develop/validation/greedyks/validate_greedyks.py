"""Validation of dalheimdall ``GreedyKS`` / ``dfr_greedyks`` against Cardoso and
Galeno (2023), "Online evaluation of the Kolmogorov-Smirnov test on arbitrarily
large samples", Journal of Computational Science 67, 101959, and its code
(moretoknow/driftwatch, moretoknow/greedyks_experiments).

Protocol of heimdall/development/validation/greedyks/run_greedyks.R (the
protocols of util.py of greedyks_experiments):

* error (Figures 2, 3 and 5): absolute error of the GreedyKS estimate of D
  against the exact one-sample KS statistic, 100 runs per setting and
  distribution. The paper's values are read off its log-scale plots, so they
  are approximate and do not enter the headline deviation.
* effectiveness (Tables 2-5): ``dfr_greedyks`` on a stream whose first 10 %
  follows the reference distribution and the rest the shifted one, alpha = 1%,
  grace period m; premature alarms, missed drifts and mean delay over 100 runs.
  The mean delay is the primary number; the premature / missed counts are
  listed as well.
* call center (Table 6): the drift point found on the inter-arrival times of
  the Anonymous Bank call center (first work day, reference fitted on
  8:00-8:59).

Runs have no seed in the paper, so these settings agree only statistically.

Usage: python develop/validation/greedyks/validate_greedyks.py [cores=8] [reps=100]
"""

from __future__ import annotations

import math
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import DATA, comparison_row, out_dir, write_comparison  # noqa: E402

from dalheimdall.detectors.sketch import GreedyKS, dfr_greedyks  # noqa: E402

METHOD = "dfr_greedyks"
OUT = out_dir("greedyks")
DISTRIBS = ["normal", "uniform", "exp"]

PAPER_EFF = {  # premature / missed / mean delay, GreedyKS column of Tables 2-5
    "memo_units": ([10, 31, 100], ["12/0/1778.3", "10/0/1665.7", "10/0/1625.0", "10/0/2231.6", "12/0/2212.1",
                                   "6/0/1837.1", "6/0/646.5", "6/0/583.8", "6/0/571.5"]),
    "sample_size": ([3162, 10000, 31622], ["3/0/1051.4", "10/0/1604.2", "8/0/2421.9", "5/7/1282.9", "6/0/1951.6",
                                           "14/0/2590.3", "2/0/372.1", "4/0/572.3", "9/0/952.8"]),
    "mean_diff": ([10 ** -2, 10 ** -1.5, 10 ** -1], ["7/83/2801.6", "7/56/3865.4", "10/0/1537.1", "6/83/2646.0",
                                                     "11/49/5277.6", "6/0/1872.4", "9/76/4318.7", "13/0/2547.4",
                                                     "13/0/574.7"]),
    "std_diff": ([10 ** -2, 10 ** -1.5, 10 ** -1], ["10/82/2556.2", "11/75/5049.4", "6/0/2734.6", "7/85/3923.8",
                                                    "9/50/6083.8", "6/0/1494.4", "4/82/3124.1", "12/0/3031.1",
                                                    "8/0/668.2"]),
}
PAPER_ERR = {  # mean absolute error of D, read off Figures 2, 3 and 5
    "memo_units": ([10, 100, 1000], {"normal": [2e-3, 5e-4, 1.5e-4], "uniform": [2e-3, 5e-4, 1.5e-4],
                                     "exp": [2.5e-4, 2e-4, 8e-5]}),
    "sample_size": ([1000, 10000, 100000], {"normal": [1.3e-3, 4.5e-4, 1.8e-4], "uniform": [1e-3, 4.5e-4, 2e-4],
                                            "exp": [8e-4, 2e-4, 4.5e-5]}),
    "mean_diff": ([1e-3, 1e-2, 1e-1], {"normal": [4.5e-4] * 3, "uniform": [4.5e-4, 4.5e-4, 5e-4],
                                       "exp": [4.5e-4, 4.5e-4, 2.5e-4]}),
    "std_diff": ([1e-3, 1e-2, 1e-1], {"normal": [5e-4] * 3, "uniform": [4.5e-4, 5e-4, 7e-4],
                                      "exp": [4.5e-4, 4e-4, 2e-4]}),
}
ERROR_GRID = {"sample_size": {"sample_size": [1000, 10000, 100000]}, "memo_units": {"memo_units": [10, 100, 1000]},
              "mean_diff": {"mean_diff": [1e-3, 1e-2, 1e-1]},
              "std_diff": {"std_diff": [1e-3, 1e-2, 1e-1], "mean_diff": [0.0]}}
EFF_GRID = {"sample_size": {"sample_size": [3162, 10000, 31622]}, "memo_units": {"memo_units": [10, 31, 100]},
            "mean_diff": {"mean_diff": [10 ** -2, 10 ** -1.5, 10 ** -1]},
            "std_diff": {"std_diff": [10 ** -2, 10 ** -1.5, 10 ** -1], "mean_diff": [0.0]}}
HEIMDALL_TABLE6 = (1638, 0.0398041687342054)


def distributions(mean_diff: float, std_diff: float, kind: str):
    mean, std = 1.0, 1.0
    if kind == "normal":
        return (lambda q: stats.norm.cdf(q, mean, std),
                lambda g, k: g.normal(mean, std, k),
                lambda g, k: g.normal(mean + mean_diff, std + std_diff, k))
    if kind == "uniform":
        loc0, sc0 = mean - std * math.sqrt(12) / 2, std * math.sqrt(12)
        loc1, sc1 = mean + mean_diff - (std + std_diff) * math.sqrt(12) / 2, (std + std_diff) * math.sqrt(12)
        return (lambda q: stats.uniform.cdf(q, loc0, sc0),
                lambda g, k: g.uniform(loc0, loc0 + sc0, k),
                lambda g, k: g.uniform(loc1, loc1 + sc1, k))
    loc1 = (mean + mean_diff) - (std + std_diff)
    return (lambda q: stats.expon.cdf(q, mean - std, std),
            lambda g, k: (mean - std) + g.exponential(std, k),
            lambda g, k: loc1 + g.exponential(std + std_diff, k))


def grid(reps: int, sample_size=(10000,), memo_units=(100,), mean_diff=(0.1,), std_diff=(0.0,)):
    rows = []
    for run in range(reps):
        for ss in sample_size:
            for mu in memo_units:
                for md in mean_diff:
                    for sd in std_diff:
                        for kind in DISTRIBS:
                            rows.append({"type": kind, "std_diff": sd, "mean_diff": md, "memo_units": mu,
                                         "sample_size": ss, "run": run})
    for i, r in enumerate(rows):
        r["index"] = i + 1
    return rows


def ks_statistic(x: np.ndarray, cdf) -> float:
    f = cdf(np.sort(x))
    n = len(x)
    i = np.arange(1, n + 1)
    return float(max(np.max(i / n - f), np.max(f - (i - 1) / n)))


def error_task(r: dict) -> dict:
    g = np.random.default_rng(r["index"])
    cdf, _, alt = distributions(r["mean_diff"], r["std_diff"], r["type"])
    x = alt(g, r["sample_size"])
    sketch = GreedyKS(cdf, m=r["memo_units"]).update(x)
    exact = ks_statistic(x, cdf)
    return {**r, "exact_D": exact, "greedyks_D": sketch.statistic(), "error": abs(sketch.statistic() - exact)}


def effectiveness_task(r: dict) -> dict:
    g = np.random.default_rng(10_000_000 + r["index"])
    cdf, ref, alt = distributions(r["mean_diff"], r["std_diff"], r["type"])
    drift_point = r["sample_size"] // 10
    sample = alt(g, r["sample_size"])[: int(math.floor(r["sample_size"] * 0.9))]
    stream = np.concatenate([ref(g, drift_point), sample])
    det = dfr_greedyks(cdf=cdf, m=r["memo_units"], alpha=0.01, grace_period=r["memo_units"])
    alarm = math.nan
    for t, v in enumerate(stream):
        if det.update_state(float(v)):
            alarm = t - drift_point
            break
    return {**r, "greedyks": alarm}


def fmt(x: np.ndarray) -> tuple[int, int, float]:
    x = np.asarray(x, dtype=float)
    ok = x[~np.isnan(x) & (x >= 0)]
    return int(np.sum(x < 0)), int(np.sum(np.isnan(x))), float(ok.mean()) if ok.size else math.nan


def key(v: float) -> float:
    return float(f"{v:.3g}")


def expon_fit(x: np.ndarray):
    loc = float(np.min(x))
    scale = float(np.mean(x) - loc)
    return lambda q: stats.expon.cdf(q, loc, scale)


def table6() -> tuple[int, float]:
    raw = DATA / "greedyks" / "callcenter" / "raw"
    stamps = []
    for f in sorted(raw.glob("*.txt")):
        d = pd.read_csv(f, sep=r"\s+", dtype=str)
        t = pd.to_datetime(d["date"] + d["vru_entry"], format="%y%m%d%H:%M:%S", utc=True)
        stamps.append((t - pd.Timestamp(0, tz="UTC")).dt.total_seconds().to_numpy())
    stamps = np.sort(np.concatenate(stamps)).astype(float)
    time = pd.to_datetime(stamps, unit="s", utc=True)
    week = time.isocalendar().week.to_numpy().astype(int)
    hour_key = time.strftime("%Y%m%d%H").to_numpy()
    hours = time.hour.to_numpy()
    print(f"call center: {len(stamps)} records, {len(set(week))} weeks", flush=True)
    first = np.where(week == sorted(set(week))[0])[0]
    start = first[np.where(hours[first] == 8)[0][0]]
    sel = np.arange(start, first.max() + 1)
    td = np.diff(stamps[sel])
    first_hour = sel[hour_key[sel] == hour_key[sel[0]]]
    td_first = np.diff(stamps[first_hour])
    cdf = expon_fit(td_first)
    det = dfr_greedyks(cdf=cdf, m=100, alpha=0.01, grace_period=len(td_first))
    alarm = None
    for t, v in enumerate(td):
        if det.update_state(float(v)):
            alarm = t
            break
    d_stat = ks_statistic(td[:alarm], cdf)
    print(f"Table 6: index {alarm} at {time[sel[alarm]]}, D = {d_stat:.6f} (paper 1638, 0.039804)", flush=True)
    return alarm, d_stat


def main() -> None:
    cores = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    reps = int(sys.argv[2]) if len(sys.argv) > 2 else 100
    rows = []
    heim_eff = pd.read_csv(Path(__file__).with_name("heimdall_effectiveness_summary.csv"))
    heim_err = pd.read_csv(Path(__file__).with_name("heimdall_error_summary.csv"))

    alarm, d_stat = table6()
    rows.append(comparison_row(METHOD, "Table 6, call center", "drift index", alarm, 1638, HEIMDALL_TABLE6[0]))
    rows.append(comparison_row(METHOD, "Table 6, call center", "D at the drift", d_stat, 0.039804, HEIMDALL_TABLE6[1]))

    with Pool(cores) as pool:
        for exp, settings in EFF_GRID.items():
            res = pd.DataFrame(pool.map(effectiveness_task, grid(reps, **settings), chunksize=4))
            res.to_csv(OUT / f"effectiveness_{exp}.csv", index=False)
            values, paper = PAPER_EFF[exp]
            i = 0
            for kind in DISTRIBS:
                for v in values:
                    sub = res[(res["type"] == kind) & (res[exp].map(key) == key(v))]
                    pre, mis, delay = fmt(sub["greedyks"].to_numpy())
                    p_pre, p_mis, p_delay = paper[i].split("/")
                    h = heim_eff[(heim_eff.experiment == exp) & (heim_eff.distrib == kind)
                                 & (heim_eff.value.map(key) == key(v))]["heimdall"].iloc[0].split("/")
                    label = f"Tables 2-5, {exp}={v:.4g}, {kind}"
                    rows.append(comparison_row(METHOD, label, "mean delay", delay, float(p_delay), float(h[2])))
                    rows.append(comparison_row(METHOD, label, "premature alarms (of 100)", pre, int(p_pre), int(h[0]),
                                               primary=False))
                    rows.append(comparison_row(METHOD, label, "missed drifts (of 100)", mis, int(p_mis), int(h[1]),
                                               primary=False))
                    i += 1
            print(f"effectiveness {exp} done", flush=True)
        for exp, settings in ERROR_GRID.items():
            res = pd.DataFrame(pool.map(error_task, grid(reps, **settings), chunksize=2))
            res.to_csv(OUT / f"error_{exp}.csv", index=False)
            values, paper = PAPER_ERR[exp]
            for kind in DISTRIBS:
                for k, v in enumerate(values):
                    sub = res[(res["type"] == kind) & (res[exp].map(key) == key(v))]
                    h = heim_err[(heim_err.experiment == exp) & (heim_err.distrib == kind)
                                 & (heim_err.value.map(key) == key(v))]["heimdall"].iloc[0]
                    rows.append(comparison_row(METHOD, f"Figures 2/3/5, {exp}={v:g}, {kind}",
                                               "mean absolute error of D", sub["error"].mean(), paper[kind][k], h,
                                               primary=False, note="paper value read off a log-scale plot"))
            print(f"error {exp} done", flush=True)
    write_comparison(METHOD, rows)


if __name__ == "__main__":
    main()
