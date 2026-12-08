"""Validation of dalheimdall ``dfr_padd`` against Komorniczak and Ksieniewicz (2024),
"Unsupervised Concept Drift Detection based on Parallel Activations of Neural
Network" (arXiv:2404.07776), experiment 2, and its code (w4k2/padd).

Protocol of heimdall/development/validation/padd/run_padd.R: the 240 synthetic
streams of e2.py regenerated with stream-learn 0.9.2 (data-real/padd/work/
streams: 250 chunks of 200, 30/60/90 features, 3/5/10/15 drifts, gradual or
sudden, 10 replications); settings of e2.py (12 outputs, 12 replications,
samples of 50, 10 hidden units; gradual alpha = 0.13, threshold 0.26; sudden
alpha = 0.07, threshold 0.19). Drift detection errors of utils.dderror:

* D1: mean distance from each detection to the nearest drift;
* D2: mean distance from each drift to the nearest detection;
* R: |drifts / detections - 1|.

The paper's values are the PADD column of the repository tables (table_d1,
table_d2, table_cnt_ratio; Figure 6), which heimdall checked against the stored
detections. Primary: the means over the 12 streams of each drift type (as in
heimdall's README); the 24 streams are listed as well.

Usage: python develop/validation/padd/validate_padd.py [cores=8]
"""

from __future__ import annotations

import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import DATA, HEIMDALL_RESULTS, comparison_row, out_dir, write_comparison  # noqa: E402

from dalheimdall.detectors.neural import dfr_padd  # noqa: E402

METHOD = "dfr_padd"
OUT = out_dir("padd")
WORK = DATA / "padd" / "work"
FEATURES, SPACINGS, DRIFTS, N_CHUNKS = [30, 60, 90], [5, 999], [3, 5, 10, 15], 250
SETTINGS = {5: (0.13, 0.26), 999: (0.07, 0.19)}


def real_drifts(n: int) -> np.ndarray:
    starts = np.linspace(0, N_CHUNKS, n + 1)[:-1]
    return (starts + starts[1] / 2).astype(int)


def dderror(drifts: np.ndarray, detections: np.ndarray) -> tuple[float, float, float]:
    if len(detections) == 0:
        detections = np.arange(N_CHUNKS)
    dist = np.abs(drifts[:, None] - detections[None, :])
    return float(dist.min(axis=0).mean()), float(dist.min(axis=1).mean()), abs(len(drifts) / len(detections) - 1)


def read_table(name: str) -> dict[str, float]:
    out = {}
    for line in (DATA / "padd" / "reference" / "tables" / name).read_text().splitlines():
        if len(line) > 2 and line[0] == " " and line[1] in "GS" and "D" in line.split("&")[0]:
            parts = line.split("&")
            out[parts[0].strip()] = float(parts[3].strip())
    return out


def run(job) -> tuple:
    i, rep, f, c, d = job
    x = np.fromfile(WORK / "streams" / f"r{rep}_f{f}_c{c}_d{d}.bin", dtype="<f4").astype(float).reshape(-1, f)
    alpha, threshold = SETTINGS[c]
    det = dfr_padd(alpha=alpha, threshold=threshold, outputs=12, replications=12, sample_size=50, seed=1000 + i)
    flags = []
    for row in x:
        drift = det.update_state(row)
        flags.append(drift)
    chunk_drift = np.asarray(flags).reshape(N_CHUNKS, 200).any(axis=1)
    return rep, f, c, d, np.flatnonzero(chunk_drift)


def main() -> None:
    cores = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    jobs, i = [], 0
    for d in DRIFTS:  # the order of heimdall's expand.grid(rep, f_id, c_id, d_id)
        for c in SPACINGS:
            for f in FEATURES:
                for rep in range(10):
                    i += 1
                    jobs.append((i, rep, f, c, d))
    with Pool(cores) as pool:
        runs = pool.map(run, jobs, chunksize=1)
    detected = {(rep, f, c, d): det for rep, f, c, d, det in runs}
    pd.DataFrame([{"rep": k[0], "features": k[1], "spacing": k[2], "drifts": k[3], "detections": " ".join(map(str, v))}
                  for k, v in detected.items()]).to_csv(OUT / "detections.csv", index=False)

    paper = {"d1": read_table("table_d1.txt"), "d2": read_table("table_d2.txt"), "r": read_table("table_cnt_ratio.txt")}
    heim = pd.read_csv(HEIMDALL_RESULTS / "padd" / "experiment2.csv").set_index("stream")
    table = []
    for c in SPACINGS:
        for d in DRIFTS:
            for f in FEATURES:
                stream = f"{'G' if c == 5 else 'S'} {d}D {f}F"
                errs = np.array([dderror(real_drifts(d), detected[(rep, f, c, d)]) for rep in range(10)])
                table.append({"stream": stream, "d1": errs[:, 0].mean(), "d2": errs[:, 1].mean(),
                              "r": errs[:, 2].mean(),
                              "detections": np.mean([len(detected[(rep, f, c, d)]) for rep in range(10)]),
                              **{f"{k}_paper": paper[k][stream] for k in paper}})
    table = pd.DataFrame(table)
    table.to_csv(OUT / "experiment2.csv", index=False)
    print(table.round(3).to_string(index=False))

    rows = []
    heim_summary = pd.read_csv(HEIMDALL_RESULTS / "padd" / "experiment2_summary.csv").set_index("type")
    for kind, label in (("G", "gradual"), ("S", "sudden")):
        part = table[table.stream.str.startswith(kind)]
        for k, name in (("d1", "D1"), ("d2", "D2"), ("r", "R")):
            rows.append(comparison_row(METHOD, f"Experiment 2 (Fig. 6), {label} drifts, mean of 12 streams", name,
                                       part[k].mean(), part[f"{k}_paper"].mean(), heim_summary.loc[kind, f"{k}_ours"]))
    for _, r in table.iterrows():
        for k, name in (("d1", "D1"), ("d2", "D2"), ("r", "R")):
            rows.append(comparison_row(METHOD, f"Experiment 2 (Fig. 6), {r.stream}", name, r[k], r[f"{k}_paper"],
                                       heim.loc[r.stream, f"{k}_ours"], primary=False,
                                       note="per stream, mean of 10 replications"))
    write_comparison(METHOD, rows)


if __name__ == "__main__":
    main()
