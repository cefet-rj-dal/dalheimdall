"""Validation of dalheimdall ``mmqt()`` / ``dfr_mmqt`` against Stucchi, Magri, Carrera
and Boracchi (2023), "Multimodal batch-wise change detection", IEEE TNNLS
34(10), with the data prepared by heimdall's validation
(heimdall/development/validation/mmqt/prepare_data.py: synthetic modalities from
the reference quantTree generator, CWRU STFT features).

Protocol of heimdall/development/validation/mmqt/run_mmqt.R:

A. Synthetic Gaussian modalities (Figs. 5-6): N_m = 64 training batches of
   nu = 128 per modality, K = 4d, alpha = alpha' = 5%, 500 stationary and 500
   post-change test batches per modality. The paper shows these as plots; its
   claim is an FPR at the 5% target, against which the FPR is compared (not
   primary).
B. CWRU bearing data (Table VI, top), primary: nu = 32, K = 16, 100 training
   and 150 test batches per speed, 100 changes per scenario, AUC and the FPR
   for target FPRs of 0.5, 1, 2 and 5% (thresholds recomputed per target).

Usage: python develop/validation/mmqt/validate_mmqt.py [cores=8] [synthetic_runs=20] [cwru_runs=100]
"""

from __future__ import annotations

import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import DATA, comparison_row, out_dir, write_comparison  # noqa: E402

from dalheimdall.detectors.statistical import _qt_threshold, mmqt, mmqt_test  # noqa: E402

METHOD = "dfr_mmqt"
OUT = out_dir("mmqt")
PREP = DATA / "mmqt" / "prepared"
N_SIM = 10000
ALPHAS = [0.005, 0.01, 0.02, 0.05]
PAPER_CWRU = {  # Table VI (top): AUC, FPR at 0.5 / 1 / 2 / 5 % (in %), delta M
    ("Single Speed", "MMQT"): [1.000, 0.49, 0.98, 1.78, 4.72, 0.27],
    ("Multi Speed", "MMQT"): [0.999, 0.50, 0.98, 2.04, 4.93, -0.04],
    ("Multi Speed", "QuantTree"): [None, 3.39, 3.84, 9.33, 17.48, None],
}
HEIMDALL_CWRU = {
    ("Single Speed", "MMQT"): [1.000, 0.36, 0.92, 1.50, 4.49, 0.03],
    ("Multi Speed", "MMQT"): [0.999, 0.47, 0.93, 1.93, 4.89, 0.02],
    ("Multi Speed", "QuantTree"): [0.989, 25.9, 28.0, 40.4, 56.2, None],
}
FAULTS = pd.DataFrame({
    "type": np.repeat(["IR", "B", "OR"], 9), "size": np.tile(np.repeat([7, 14, 21], 3), 3),
    "speed": np.tile([1, 2, 3], 9),
    "file": list(range(105, 108)) + list(range(169, 172)) + list(range(209, 212)) + list(range(118, 121))
    + list(range(185, 188)) + list(range(222, 225)) + list(range(130, 133)) + list(range(197, 200))
    + list(range(234, 237))})


def auc(neg: np.ndarray, pos: np.ndarray) -> float:
    from scipy.stats import rankdata
    r = rankdata(np.concatenate([neg, pos]))
    return float((r[len(neg):].sum() - len(pos) * (len(pos) + 1) / 2) / (len(neg) * len(pos)))


def with_alpha(model: dict, alpha: float, rng: np.random.Generator) -> dict:
    m = dict(model)
    m["thresholds"] = np.array([_qt_threshold(np.asarray(model["reference"][j]), model["nu"] * int(model["n_batches"][j]),
                                              model["nu"], alpha, N_SIM, rng) for j in range(model["n_modalities"])])
    m["alpha"] = alpha
    return m


def batches_of(g: np.random.Generator, gaussian: dict, n_batches: int, nu: int) -> list[np.ndarray]:
    mean = np.asarray(gaussian["mean"], float)
    cov = np.asarray(gaussian["cov"], float)
    pts = g.standard_normal((n_batches * nu, len(mean))) @ np.linalg.cholesky(cov).T + mean
    return [pts[b * nu:(b + 1) * nu] for b in range(n_batches)]


def run_synthetic(config: dict) -> list[dict]:
    seed = config["run"] + 7919 * config["M"] + 104729 * config["dim"]
    g = np.random.default_rng(seed)
    nu, n_train, n_test, m = 128, 64, 500, config["M"]
    bins = 4 * config["dim"]
    training = [b for s in config["stationary"] for b in batches_of(g, s, n_train, nu)]
    model = mmqt(training, bins=bins, alpha=0.05, alpha_modalities=0.05, n_repeats=10, n_sim=N_SIM, seed=seed)
    single = mmqt(training, bins=bins, n_modalities=1, calibration=False, partition=model["partition"], n_sim=N_SIM,
                  seed=seed + 1)
    stationary = [b for s in config["stationary"] for b in batches_of(g, s, n_test, nu)]
    change = [b for s in config["change"] for b in batches_of(g, s, n_test, nu)]
    rows = []
    for name, fitted in (("MMQT", model), ("QuantTree", single)):
        before, after = mmqt_test(fitted, stationary), mmqt_test(fitted, change)
        rows.append({"dim": config["dim"], "M": m, "run": config["run"], "method": name,
                     "fpr": float(before.drift.mean()), "auc": auc(before.statistic.to_numpy(), after.statistic.to_numpy()),
                     "tpr": float(after.drift.mean()), "M_hat": model["n_modalities"],
                     "delta_M": model["n_modalities"] - m})
    return rows


def read_batches(file: int, nu: int = 32) -> list[np.ndarray]:
    pts = np.loadtxt(PREP / "cwru" / f"{file}.csv", delimiter=",")
    n = len(pts) // nu
    return [pts[b * nu:(b + 1) * nu] for b in range(n)]


def run_cwru(args) -> list[dict]:
    run, scenario = args
    seed = run + (5000 if scenario == "Multi Speed" else 0)
    g = np.random.default_rng(seed)
    normal = {1: read_batches(97), 2: read_batches(98), 3: read_batches(99)}
    speeds = [1, 2, 3] if scenario == "Multi Speed" else [int(g.integers(1, 4))]
    cand = FAULTS.index[FAULTS.speed.isin(speeds)].to_numpy()
    fault = int(cand[g.integers(len(cand))])
    rows_f = FAULTS.index[(FAULTS.type == FAULTS.type[fault]) & (FAULTS["size"] == FAULTS["size"][fault])
                          & FAULTS.speed.isin(speeds)]
    training, test = [], []
    for s in speeds:
        order = g.permutation(len(normal[s]))
        training += [normal[s][i] for i in order[:100]]
        test += [normal[s][i] for i in order[100:250]]
    change = []
    for f in rows_f:
        fb = read_batches(int(FAULTS.file[f]))
        change += [fb[i] for i in g.choice(len(fb), 150, replace=False)]
    model = mmqt(training, bins=16, alpha=0.05, alpha_modalities=0.05, n_repeats=10, n_sim=N_SIM, seed=seed)
    fitted = {"MMQT": model,
              "QuantTree": mmqt(training, bins=16, n_modalities=1, calibration=False, partition=model["partition"],
                                n_sim=N_SIM, seed=seed + 1)}
    out = []
    for name, f in fitted.items():
        before, after = mmqt_test(f, test), mmqt_test(f, change)
        fpr = [float(mmqt_test(with_alpha(f, a, g), test).drift.mean()) for a in ALPHAS]
        out.append({"scenario": scenario, "run": run, "method": name,
                    "fault": f"{FAULTS.type[fault]}{FAULTS['size'][fault]}",
                    "auc": auc(before.statistic.to_numpy(), after.statistic.to_numpy()),
                    "fpr_0.5": fpr[0], "fpr_1": fpr[1], "fpr_2": fpr[2], "fpr_5": fpr[3],
                    "M_hat": model["n_modalities"], "delta_M": model["n_modalities"] - len(speeds)})
    print(f"cwru {scenario} {run} done", flush=True)
    return out


def main() -> None:
    cores = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    syn_runs = int(sys.argv[2]) if len(sys.argv) > 2 else 20
    cwru_runs = int(sys.argv[3]) if len(sys.argv) > 3 else 100
    configs = [c for c in json.loads((PREP / "synthetic.json").read_text()) if c["run"] < syn_runs]
    rows = []
    with Pool(cores) as pool:
        cwru = pd.DataFrame([r for rs in pool.map(
            run_cwru, [(r, s) for s in ("Single Speed", "Multi Speed") for r in range(1, cwru_runs + 1)],
            chunksize=1) for r in rs])
        cwru.to_csv(OUT / "cwru_runs.csv", index=False)
        table6 = cwru.groupby(["scenario", "method"])[["auc", "fpr_0.5", "fpr_1", "fpr_2", "fpr_5", "delta_M"]] \
            .mean().reset_index()
        table6.to_csv(OUT / "cwru_summary.csv", index=False)
        print(table6.to_string(index=False), flush=True)
        names = ["AUC", "FPR at target 0.5% (%)", "FPR at target 1% (%)", "FPR at target 2% (%)",
                 "FPR at target 5% (%)", "delta M"]
        for (scenario, method), paper in PAPER_CWRU.items():
            r = table6[(table6.scenario == scenario) & (table6.method == method)].iloc[0]
            obs = [r.auc, 100 * r["fpr_0.5"], 100 * r.fpr_1, 100 * r.fpr_2, 100 * r.fpr_5, r.delta_M]
            for k in range(6):
                if paper[k] is None:
                    continue
                rows.append(comparison_row(METHOD, f"Table VI (CWRU), {scenario}, {method}", names[k], obs[k],
                                           paper[k], HEIMDALL_CWRU[(scenario, method)][k],
                                           primary=(method == "MMQT" and k < 5),
                                           note="QuantTree is the paper's single-modality baseline"
                                           if method == "QuantTree" else ""))

        syn = pd.DataFrame([r for rs in pool.map(run_synthetic, configs, chunksize=1) for r in rs])
    syn.to_csv(OUT / "synthetic_runs.csv", index=False)
    summary = syn.groupby(["dim", "M", "method"])[["fpr", "auc", "tpr", "delta_M"]].mean().reset_index()
    summary.to_csv(OUT / "synthetic_summary.csv", index=False)
    print(summary.to_string(index=False))
    for _, r in summary[summary.method == "MMQT"].iterrows():
        rows.append(comparison_row(METHOD, f"Figs. 5-6 (synthetic), d={r.dim}, M={r.M}", "FPR (%) vs. the 5% target",
                                   100 * r.fpr, 5.0, primary=False,
                                   note="the paper plots the FPR; its claim is that MMQT keeps the 5% target"))
    write_comparison(METHOD, rows)


if __name__ == "__main__":
    main()
