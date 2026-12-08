"""Validation of dalheimdall ``dfr_studd`` against Cerqueira, Gomes, Bifet and Torgo
(2023), "STUDD: a student-teacher method for unsupervised concept drift
detection", Machine Learning 112, 4351-4378 (Table 2 kappa, Table 4 labels),
and its code (vcerqueira/studd).

Protocol of heimdall/development/validation/studd/run_studd.R, part 3: the
data sets of the incremental-ks repository cited by the paper (AbruptInsects,
Insects, Keystroke, Bike, Posture), truncated to 150,000 rows; random forests
as teacher and student (pydaltoolbox ClaRf: scikit-learn, 100 trees,
mtry = floor(sqrt(p))); W = 500 for the small streams and 1000 for the others
(experiments/main.py); Page-Hinkley (dalheimdall default, delta = 0.001) on
the mimicking error; on an alarm the teacher is retrained on the last W rows
and the student on every row seen online. kappa of the teacher's online
predictions and share of labels used; 10 seeds (3 for Posture).

Usage: python develop/validation/studd/validate_studd.py [cores=8]
"""

from __future__ import annotations

import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from pydaltoolbox import ClaRf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import DATA, HEIMDALL_RESULTS, comparison_row, out_dir, write_comparison  # noqa: E402

from dalheimdall.detectors.ensemble import dfr_studd  # noqa: E402

METHOD = "dfr_studd"
OUT = out_dir("studd")
SMALL = {"AbruptInsects", "Insects", "Keystroke"}
PAPER = {"AbruptInsects": (0.73, 0.28), "Insects": (0.81, 0.09), "Keystroke": (0.84, 0.31), "Bike": (0.32, 0.06),
         "Posture": (0.50, 0.02)}


def read_stream(name: str) -> pd.DataFrame:
    frame = pd.read_csv(DATA / "studd" / "datasets" / f"{name}.data", header=None, nrows=150000, comment="@")
    x = frame.iloc[:, :-1].astype(float)
    x.columns = [f"X{i}" for i in range(x.shape[1])]
    x["class"] = frame.iloc[:, -1].astype(str).to_numpy()
    return x


def kappa(y: np.ndarray, pred: np.ndarray) -> float:
    levels = sorted(set(y) | set(pred))
    idx = {v: i for i, v in enumerate(levels)}
    table = np.zeros((len(levels), len(levels)))
    for a, b in zip(y, pred):
        table[idx[a], idx[b]] += 1
    n = table.sum()
    po = np.trace(table) / n
    pe = float(np.sum(table.sum(1) * table.sum(0))) / n ** 2
    return (po - pe) / (1 - pe)


def run(job) -> dict:
    name, seed = job
    stream = read_stream(name)
    window = 500 if name in SMALL else 1000
    slevels = sorted(stream["class"].unique())
    forest = ClaRf("class", slevels, ntree=100, mtry=int(np.floor(np.sqrt(stream.shape[1] - 1))))
    started = time.time()
    model = dfr_studd(forest, window_size=window, seed=seed).fit(stream)
    out = model.drifter_output
    online = np.arange(window, len(stream))
    teacher = out["teacher"].to_numpy()[online]
    pred = np.array([slevels[int(t) - 1] if not np.isnan(t) else "" for t in teacher])
    res = {"dataset": name, "seed": seed, "rows": len(stream), "alarms": int(np.nansum(out["drift"])),
           "kappa": kappa(stream["class"].to_numpy()[online], pred), "labels": model.labels_used / len(stream),
           "seconds": time.time() - started}
    print(res, flush=True)
    return res


def main() -> None:
    cores = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    jobs = [("Posture", s) for s in (1, 2, 3)] + \
           [(d, s) for d in ("Bike", "AbruptInsects", "Insects", "Keystroke") for s in range(1, 11)]
    with Pool(cores) as pool:
        runs = pd.DataFrame(pool.map(run, jobs, chunksize=1))
    runs.to_csv(OUT / "runs_dfr_studd.csv", index=False)
    summary = runs.groupby("dataset").agg(runs=("seed", "size"), kappa=("kappa", "mean"), kappa_sd=("kappa", "std"),
                                          alarms=("alarms", "mean"), labels=("labels", "mean")).reset_index()
    summary.to_csv(OUT / "summary.csv", index=False)
    print(summary.round(3).to_string(index=False))
    heim = pd.read_csv(HEIMDALL_RESULTS / "studd" / "summary.csv").set_index("dataset")
    rows = []
    for name, (k_paper, l_paper) in PAPER.items():
        s = summary[summary.dataset == name].iloc[0]
        rows.append(comparison_row(METHOD, f"Table 2, {name}", f"kappa (mean of {int(s.runs)} seeds)", s.kappa, k_paper,
                                   heim.loc[name, "ours_kappa"],
                                   note="Bike: neither heimdall nor the reference code reach the paper (preprocessing "
                                        "not published)" if name == "Bike" else ""))
        rows.append(comparison_row(METHOD, f"Table 4, {name}", "share of labels used", s.labels, l_paper,
                                   heim.loc[name, "ours_labels"]))
    write_comparison(METHOD, rows)


if __name__ == "__main__":
    main()
