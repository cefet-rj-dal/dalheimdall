"""Validation of dalheimdall ``online_bcp()`` / ``dfr_onlinebcp`` against Xu, Yigiter
and Chen (2022), "onlineBcp: An R package for online change point detection
using a Bayesian approach", SoftwareX 17, 100999 (onlineBcp 0.1.4).

The three data sets of the paper, with the calls of Section 4 (exported from
the package's .rda files to data-real/onlinebcp/csv):

| data      | transform     | theta | alpha | beta | threshold |
| aCGH      | none          | 0.95  | 1     | 1    | 0.7       |
| cnv_H2347 | / 1000        | 0.9   | 1     | 1    | 0.7       |
| covid     | sqrt(y + 3/8) | 0.7   | 1.1   | 1.2  | 0.3       |

dalheimdall implements only the numerically stable recursion (log-gamma),
which heimdall offers as ``numerics = "stable"`` (its default). The paper's
outputs for aCGH and cnv_H2347 come from the reference code, whose gamma()
overflows on runs longer than about 340 observations and creates spurious
change points (heimdall README, section 3). The deviations on those two data
sets are therefore expected; they are compared with heimdall's stable results
as well. covid has no long segment, so both numerics agree there.

Usage: python develop/validation/onlinebcp/validate_onlinebcp.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import DATA, comparison_row, out_dir, write_comparison  # noqa: E402

from dalheimdall.detectors.statistical import dfr_onlinebcp, online_bcp  # noqa: E402

METHOD = "dfr_onlinebcp"
OUT = out_dir("onlinebcp")

PAPER_ACGH = {341: 0.9178, 682: 0.8638, 1023: 0.8093, 1463: 0.7002, 1513: 0.7049, 1517: 0.7600, 1519: 0.7394}
HEIMDALL_STABLE = {"aCGH": [1463, 1513, 1992], "cnv_H2347": [], "covid": None}
PAPER_COUNTS = {"aCGH": 7, "cnv_H2347": 51, "covid": 17}
# begin, end, mean, SD, KS normality p-value (paper, COVID-19 output)
PAPER_COVID = np.array([
    [1, 3, 1.1810, 0.9850, 0.76600], [4, 8, 0.9694, 0.5424, 0.59196], [9, 16, 0.9756, 0.4450, 0.49920],
    [17, 19, 0.7991, 0.3234, 0.76600], [20, 23, 0.7524, 0.2801, 0.41674], [24, 27, 0.8446, 0.4644, 0.41674],
    [28, 36, 1.5039, 1.6209, 0.15795], [37, 41, 1.2398, 0.8929, 0.54012], [42, 43, 1.0767, 0.6567, 0.99916],
    [44, 47, 5.9430, 1.7534, 0.84611], [48, 49, 0.6124, 0.0000, 0.03663], [50, 52, 10.5655, 8.6381, 0.70005],
    [53, 57, 12.1448, 8.4023, 0.64715], [58, 61, 57.3231, 10.9355, 0.85537], [62, 63, 0.6124, 0.0000, 0.03663],
    [64, 68, 79.9748, 72.6929, 0.59095], [69, 158, 157.4994, 17.9319, 0.90041], [159, 219, 232.2585, 22.3241, 0.86449]])


def load(name: str) -> np.ndarray:
    return pd.read_csv(DATA / "onlinebcp" / "csv" / f"{name}.csv")["x"].to_numpy(dtype=float)


EXAMPLES = {
    "aCGH": dict(transform=lambda x: x, theta=0.95, alpha=1.0, beta=1.0, threshold=0.7),
    "cnv_H2347": dict(transform=lambda x: x / 1000, theta=0.9, alpha=1.0, beta=1.0, threshold=0.7),
    "covid": dict(transform=lambda x: np.sqrt(x + 3 / 8), theta=0.7, alpha=1.1, beta=1.2, threshold=0.3),
}


def summary_bayescp(x: np.ndarray, trace: pd.DataFrame, threshold: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Final segmentation of summary.BayesCP() (onlineBcp 0.1.4), as heimdall's
    .obcp_segments(), applied to the trace of dalheimdall's online_bcp().
    dalheimdall's online_bcp() does not have this step: it returns every
    location at which the posterior moved (the stream view)."""
    n = len(x)
    rows = np.column_stack([np.arange(1, n + 1), trace[["max_prob", "location", "run"]].to_numpy(dtype=float)])
    if rows[0, 2] != 0:
        rows = np.vstack([rows[0], rows])
        rows[0, 1] = threshold + 0.01
    if rows[0, 2] == 0 and rows[0, 1] < threshold:
        rows[0, 1] = threshold + 0.01
    sel = rows[(rows[:, 1] > threshold) & (rows[:, 3] == 0)]

    def describe(v: np.ndarray, begin: int, end: int, prob: float) -> dict:
        sd = float(np.std(v, ddof=1))
        p = stats.kstest(v, stats.norm(v.mean(), sd).cdf).pvalue if sd > 0 else np.nan
        return {"begin": begin, "end": end, "post_prob": prob, "mean": float(v.mean()), "sd": sd, "normality_p": p}

    if len(sel) < 2:
        return pd.DataFrame(columns=["location", "post_prob"]), pd.DataFrame([describe(x, 1, n, np.nan)])
    label = np.zeros(n)
    k = 1
    for i in range(1, len(sel)):
        j = int(sel[i - 1, 2]) + 1
        if sel[i, 2] != 0 and sel[i, 3] == 0:
            label[j - 1:int(sel[i, 2])] = k
            k += 1
    label[int(sel[-1, 2]):] = k
    keys = sorted(set(label))
    index = [list(np.where(label == key)[0] + 1) for key in keys]
    sizes = [len(v) for v in index]
    long = next(i for i, s in enumerate(sizes) if s > 1)
    if long > 0:
        index[long] = [v for part in index[:long] for v in part] + index[long]
    for i in range(long, len(index)):  # one-observation segments join the previous long one
        if len(index[i]) > 1:
            long = i
        else:
            index[long] = index[long] + index[i]
    index = [v for v in index if len(v) > 1]
    seg = pd.DataFrame([describe(x[np.array(v) - 1], v[0], v[-1], sel[i, 1]) for i, v in enumerate(index)])
    k = len(seg)
    cps = pd.DataFrame({"location": seg["end"].iloc[:k - 1].to_numpy(), "post_prob": seg["post_prob"].iloc[1:].to_numpy()})
    return cps, seg.drop(columns="post_prob")


def main() -> None:
    rows, found, segs, stream_rows = [], {}, {}, []
    for name, e in EXAMPLES.items():
        x = e["transform"](load(name))
        res = online_bcp(x, theta=e["theta"], alpha=e["alpha"], beta=e["beta"], threshold=e["threshold"])
        raw = res["changepoints"]
        cps, seg = summary_bayescp(x, res["trace"], e["threshold"])
        found[name] = cps
        segs[name] = seg
        cps.to_csv(OUT / f"{name}_changepoints.csv", index=False)
        raw.to_csv(OUT / f"{name}_online_bcp_raw.csv", index=False)
        locs = [int(v) for v in cps["location"]]
        print(f"{name}: online_bcp() returns {len(raw)} locations; summary.BayesCP segmentation "
              f"{len(locs)} change points: {locs[:20]}", flush=True)
        heim = HEIMDALL_STABLE[name]
        rows.append(comparison_row(
            METHOD, f"Section 4, {name}", "number of change points (summary.BayesCP segmentation)", len(locs),
            PAPER_COUNTS[name], len(heim) if heim is not None else 17,
            note=("paper output produced by the gamma() overflow of the reference code; "
                  "heimdall column = heimdall numerics='stable'") if name != "covid" else ""))
        rows.append(comparison_row(
            METHOD, f"Section 4, {name}", "number of change points returned by online_bcp()", len(raw),
            PAPER_COUNTS[name], len(heim) if heim is not None else 17, primary=False,
            note="dalheimdall online_bcp() lacks the final segmentation of summary.BayesCP (porting gap)"))
        model = dfr_onlinebcp(theta=e["theta"], alpha=e["alpha"], beta=e["beta"],
                              threshold=e["threshold"]).fit(pd.DataFrame({"x": x}))
        stream_rows.append({"data": name, "drifts": len(model.changepoints),
                            "mean_delay": float((model.changepoints["detected_at"]
                                                 - model.changepoints["location"]).mean())
                            if len(model.changepoints) else np.nan})

    # aCGH: the posterior of the change points shared with the paper.
    acgh = found["aCGH"]
    for loc, paper_p in PAPER_ACGH.items():
        hit = acgh[acgh["location"] == loc]
        if len(hit):
            rows.append(comparison_row(METHOD, "Section 4, aCGH", f"posterior probability at {loc}",
                                       float(hit["post_prob"].iloc[0]), paper_p))
    rows.append(comparison_row(METHOD, "Section 4, aCGH", "paper change points reproduced (of 7)",
                               len(set(PAPER_ACGH) & set(acgh["location"].astype(int))), 7,
                               len(set(PAPER_ACGH) & set(HEIMDALL_STABLE["aCGH"])),
                               note="341, 682, 1023, 1517, 1519 are overflow artefacts of the reference code"))

    # COVID-19 segments.
    seg = segs["covid"]
    seg.to_csv(OUT / "covid_segments.csv", index=False)
    segs["aCGH"].to_csv(OUT / "aCGH_segments.csv", index=False)
    if len(seg) == len(PAPER_COVID):
        same_bounds = bool(np.all(seg[["begin", "end"]].to_numpy() == PAPER_COVID[:, :2]))
        rows.append(comparison_row(METHOD, "Section 4, covid", "segments with the paper's begin/end (of 18)",
                                   int(np.sum(np.all(seg[["begin", "end"]].to_numpy() == PAPER_COVID[:, :2], axis=1))),
                                   18, 18))
        for i, r in seg.iterrows():
            rows.append(comparison_row(METHOD, "Section 4, covid", f"segment {i + 1} mean", r["mean"],
                                       PAPER_COVID[i, 2], primary=same_bounds))
            rows.append(comparison_row(METHOD, "Section 4, covid", f"segment {i + 1} SD", r["sd"],
                                       PAPER_COVID[i, 3], primary=same_bounds))
    pd.DataFrame(stream_rows).to_csv(OUT / "stream.csv", index=False)
    print(pd.DataFrame(stream_rows))
    write_comparison(METHOD, rows)


if __name__ == "__main__":
    main()
