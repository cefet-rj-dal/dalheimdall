"""Validation of dalheimdall ``wwaggr()`` / ``dfr_wwaggr`` against Stepikin, Romanenkova
and Zaytsev (2025), "Ensembles of deep change point detectors with Window
Wasserstein-based aggregation" (ICDM 2025), and its code
(stalex2902/wwagr-ensemble-cpd, commit 4b8e31d).

The paper's data sets cannot be used here: Yahoo A4Benchmark needs the Yahoo
Webscope licence, and Explosions / Road Accidents are videos with a
pretrained 3D CNN. heimdall's validation therefore compared implementation
and reference on Human Activity (HAR), a data set the repository configures
but the paper does not report. There is no article number to reproduce; the
targets below are the article's published code:

1. Aggregation units (units.json, written by heimdall's wwaggr_reference.py
   from the unchanged reference functions): 1-, 2-, 3-Wasserstein, MMD rbf /
   multiscale, anchors start / prev / combined, windows 1-5, and the naive
   mean / min / max / median / quantile, on fixed ensemble predictions.
2. HAR ensembles end to end: the test-set scores of the 150 members trained
   with the reference code (data-real/wwaggr/work/har/members: BCE, InDiD,
   TS-CP2, SN-TS2Vec, bootstrap BCE; 3 ensembles x 10 members; raw and
   beta-calibrated) aggregated with dalheimdall's ``wwaggr()``, and the best F1
   over the thresholds of evaluate_ensemble.py, against heimdall's evaluation
   of the same members (results/wwaggr/har_runs.csv, source = reference).
   Training the members is not reproduced (dalheimdall's tscp2 / ts2vec are
   simplified encoders, and the R run took about a day).

Usage: python develop/validation/wwaggr/validate_wwaggr.py [cores=8]
"""

from __future__ import annotations

import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import DATA, HEIMDALL_RESULTS, comparison_row, out_dir, write_comparison  # noqa: E402

from dalheimdall.detectors.neural import wwaggr  # noqa: E402

METHOD = "dfr_wwaggr"
OUT = out_dir("wwaggr")
HAR = DATA / "wwaggr" / "work" / "har"
N_TEST, LEN = 1337, 20
NOTE = "no article value reproducible (paper data unavailable); target = the article's published code"


def thresholds(number: int = 300, distance: bool = False) -> np.ndarray:
    if distance:
        return np.linspace(0, 1, number)
    return np.concatenate([[-0.001], 1 / (1 + np.exp(-np.linspace(-5, 5, number))), [1.001]])


def first_change(mask: np.ndarray) -> np.ndarray:
    idx = np.argmax(mask, axis=1)
    idx[~mask.any(axis=1)] = -1
    return idx


def best_f1(prob: np.ndarray, labels: np.ndarray, ths: np.ndarray) -> float:
    keep = ~np.isnan(prob).any(axis=0)
    prob, labels = prob[:, keep], labels[:, keep]
    real = first_change(labels != labels[0, 0])
    best = -1.0
    for th in ths:
        pred = first_change(prob > th)
        fn = (real != pred) & (pred == -1)
        tp = (real <= pred) & (real != -1)
        fp = ((real > pred) & (real != -1) & (pred != -1)) | ((pred != -1) & (real == -1))
        f1 = 2 * tp.sum() / (2 * tp.sum() + fn.sum() + fp.sum())
        best = max(best, float(f1))
    return best


def member_scores(model: str, ensemble: int, calibrated: bool) -> np.ndarray:
    out = []
    for s in range(10):
        prefix = HAR / "members" / f"{model}_{ensemble}_{s}"
        shape = json.loads(prefix.with_suffix(".json").read_text())["shape"]
        v = np.fromfile(f"{prefix}{'_test_calibrated' if calibrated else '_test'}.bin", dtype="<f8").reshape(shape)
        full = np.full((N_TEST, LEN), np.nan)
        full[:, LEN - shape[1]:] = v
        out.append(full)
    return np.stack(out)


def evaluate(job) -> list[dict]:
    model, ensemble, calibrated = job
    labels = np.fromfile(HAR / "y_test.bin", dtype="<f8").reshape(N_TEST, LEN)
    scores = member_scores(model, ensemble, calibrated)
    rows = []
    for method in ("mean", "min", "max", "median"):
        rows.append({"aggregation": method, "f1": best_f1(wwaggr(scores, method=method), labels, thresholds())})
    for anchor in ("start", "prev"):
        f1s = [best_f1(wwaggr(scores, window_size=w, anchor=anchor), labels, thresholds(distance=True))
               for w in (1, 2, 3)]
        rows.append({"aggregation": f"wwaggr_{anchor}", "f1": max(f1s), "window": int(np.argmax(f1s)) + 1})
    for r in rows:
        r.update({"model": model, "ensemble": ensemble, "calibrated": calibrated})
    print(f"{model} {ensemble} calibrated={calibrated} done", flush=True)
    return rows


def main() -> None:
    cores = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    rows = []

    # 1. Aggregation units against the reference functions.
    agg = json.loads((DATA / "wwaggr" / "work" / "units.json").read_text())["aggregation"]
    preds = np.asarray(agg["preds"], float)
    units = []
    for case in agg["cases"]:
        method = "mmd" if case["distance"] == "mmd" else "wasserstein"
        ours = wwaggr(preds, method=method, window_size=case["window"], anchor=case["anchor"], p=case["p"],
                      kernel=case["kernel"])
        ref = np.asarray(case["scores"], float)
        units.append({"case": f"{method} p={case['p']} {case['kernel'] if method == 'mmd' else ''} "
                              f"{case['anchor']} w={case['window']}",
                      "max_abs_difference": float(np.nanmax(np.abs(ours - ref))),
                      "max_rel_difference": float(np.nanmax(np.abs(ours - ref)) / max(1e-300, np.nanmax(np.abs(ref))))})
    for name, key, kw in [("mean", "mean", {}), ("min", "min", {}), ("max", "max", {}), ("median", "median", {}),
                          ("quantile 0.3", "q30", {"q": 0.3})]:
        method = "quantile" if name.startswith("quantile") else name
        ours = wwaggr(preds, method=method, **kw)
        ref = np.asarray(agg[key], float)
        units.append({"case": name, "max_abs_difference": float(np.nanmax(np.abs(ours - ref))),
                      "max_rel_difference": float(np.nanmax(np.abs(ours - ref)) / np.nanmax(np.abs(ref)))})
    units = pd.DataFrame(units)
    units.to_csv(OUT / "units.csv", index=False)
    print(units.to_string(index=False), flush=True)
    print(f"aggregation units: {len(units)} cases, largest relative difference {units.max_rel_difference.max():.2e}")

    # 2. HAR ensembles of the reference-trained members.
    jobs = [(m, e, c) for m in ("bce", "indid", "tscp", "ts2vec", "bce_boot") for e in (1, 2, 3) for c in (False, True)]
    with Pool(cores) as pool:
        har = pd.DataFrame([r for rs in pool.map(evaluate, jobs, chunksize=1) for r in rs])
    har.to_csv(OUT / "har_runs.csv", index=False)
    heim = pd.read_csv(HEIMDALL_RESULTS / "wwaggr" / "har_runs.csv")
    heim = heim[(heim.source == "reference") & (heim.aggregation != "single")]
    summary = har.groupby(["model", "calibrated", "aggregation"]).f1.mean().reset_index()
    hsum = heim.groupby(["model", "calibrated", "aggregation"]).f1.mean().reset_index()
    both = summary.merge(hsum, on=["model", "calibrated", "aggregation"], suffixes=("", "_heimdall"))
    both.to_csv(OUT / "har_summary.csv", index=False)
    print(both.round(4).to_string(index=False))
    for _, r in both.iterrows():
        rows.append(comparison_row(METHOD, f"HAR, reference-trained {r.model} members, "
                                           f"{'calibrated' if r.calibrated else 'raw'}",
                                   f"F1 {r.aggregation} (mean of 3 ensembles)", r.f1, r.f1_heimdall, r.f1_heimdall,
                                   note=NOTE + " (heimdall's evaluation of the same members)"))

    # dfr_wwaggr aggregates its members' online scores with wwaggr() at every step (the
    # score of the last step of the batch aggregation), so the units above cover it.
    write_comparison(METHOD, rows)


if __name__ == "__main__":
    main()
