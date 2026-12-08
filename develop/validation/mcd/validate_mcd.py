"""Validation of dalheimdall ``dfr_mcd`` (MCD-DD) against Wan, Liang and Yoon (2024),
"Online drift detection with maximum concept discrepancy" (KDD 2024), Table 2,
on the seven synthetic streams of the reference repository (LiangYiAnita/mcd-dd,
data/toy_data, converted to CSV in data-real/mcdd/csv).

Protocol of heimdall/development/validation/mcd/run_mcd.R: settings of
configs/para_simulated_data.yaml (W = 3000, 10 sub-windows, m = 30, k = 10,
encoder 100-100), 20 runs per data set. Every tested sub-window (300
observations) is "Drift" when a drift starts in it, or, for the incremental
ramps of GM_Inc, when it overlaps a ramp; precision, F1 and MCC of the
detections over the tested sub-windows, mean over the runs. The paper's
evaluation code is not published, so this labelling is heimdall's reading of
Section 6.1.1.

Usage: python develop/validation/mcd/validate_mcd.py [cores=8] [runs=20]
"""

from __future__ import annotations

import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import DATA, HEIMDALL_RESULTS, comparison_row, out_dir, write_comparison  # noqa: E402

from dalheimdall.detectors.neural import dfr_mcd  # noqa: E402

METHOD = "dfr_mcd"
OUT = out_dir("mcd")
SLIDE = 300
TRUTH = {
    "GM_Sud": {"points": [21001]},
    "GM_Rec": {"points": [15001, 25001]},
    "GM_Grad": {"points": [10001, 11001, 12001, 15001, 18001, 21001, 24001]},
    "GM_Inc": {"ramps": [(12001, 12600), (18001, 19200), (24001, 25200)]},
    "GamLog_Sud": {"points": [21001]},
    "LogGamWei_Sud": {"points": [15001, 24001]},
    "GamGM_SudGrad": {"points": [11001, 12001, 15001, 18001, 21001, 24001]},
}
PAPER = {"GM_Sud": (1.00, 1.00, 1.00), "GM_Rec": (1.00, 0.79, 0.81), "GM_Grad": (1.00, 0.79, 0.79),
         "GM_Inc": (0.99, 0.44, 0.51), "GamLog_Sud": (1.00, 1.00, 1.00), "LogGamWei_Sud": (0.98, 0.94, 0.95),
         "GamGM_SudGrad": (0.98, 0.99, 0.99)}  # precision, F1, MCC


def label(name: str, obs: np.ndarray) -> np.ndarray:
    start = obs - SLIDE + 1
    t = TRUTH[name]
    drift = np.zeros(len(obs), bool)
    for p in t.get("points", []):
        drift |= (start <= p) & (p <= obs)
    for a, b in t.get("ramps", []):
        drift |= (start <= b) & (a <= obs)
    return drift


def scores(drift: np.ndarray, detected: np.ndarray) -> dict:
    tp = int(np.sum(drift & detected)); fp = int(np.sum(~drift & detected))
    fn = int(np.sum(drift & ~detected)); tn = int(np.sum(~drift & ~detected))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    den = np.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = (tp * tn - fp * fn) / den if den > 0 else 0.0
    return {"precision": precision, "f1": f1, "mcc": mcc, "detections": tp + fp, "true_detections": tp}


def run(args) -> pd.DataFrame:
    name, r = args
    data = pd.read_csv(DATA / "mcdd" / "csv" / f"{name}.csv", header=None)
    data.columns = [f"V{i + 1}" for i in range(data.shape[1])]
    det = dfr_mcd(window_size=3000, m=30, seed=r).fit(data)
    out = det.drifter_output
    tested = np.flatnonzero(out["mcd"].notna().to_numpy())
    print(f"{name} run {r} done", flush=True)
    return pd.DataFrame({"dataset": name, "run": r, "observation": tested + 1,
                         "mcd": out["mcd"].to_numpy()[tested], "threshold": out["threshold"].to_numpy()[tested]})


def main() -> None:
    cores = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    runs = int(sys.argv[2]) if len(sys.argv) > 2 else 20
    with Pool(cores) as pool:
        tested = pd.concat(pool.map(run, [(d, r) for d in TRUTH for r in range(1, runs + 1)], chunksize=1))
    tested.to_csv(OUT / "dfr_mcd_runs.csv", index=False)
    per_run = pd.DataFrame([{"dataset": d, "run": r, **scores(label(d, p.observation.to_numpy()),
                                                               (p.mcd > p.threshold).to_numpy())}
                            for (d, r), p in tested.groupby(["dataset", "run"])])
    per_run.to_csv(OUT / "table2_runs.csv", index=False)
    summary = per_run.groupby("dataset")[["precision", "f1", "mcc", "detections", "true_detections"]] \
        .agg(["mean", "std"])
    summary.columns = ["_".join(c) for c in summary.columns]
    summary = summary.reset_index()
    summary.to_csv(OUT / "table2.csv", index=False)
    print(summary.round(3).to_string(index=False))

    heim = pd.read_csv(HEIMDALL_RESULTS / "mcd" / "table2.csv")
    rows = []
    for d, paper in PAPER.items():
        s = summary[summary.dataset == d].iloc[0]
        h = heim[(heim.dataset == d) & (heim.implementation == "dfr_mcd")].iloc[0]
        for k, metric in enumerate(("precision", "f1", "mcc")):
            rows.append(comparison_row(METHOD, f"Table 2, {d}", f"{metric} (mean of {runs} runs)",
                                       s[f"{metric}_mean"], paper[k], h[metric],
                                       note="sub-window labelling of heimdall (evaluation code not published)"))
    write_comparison(METHOD, rows)


if __name__ == "__main__":
    main()
