"""Validation of dalheimdall ``indid()`` / ``dfr_indid`` against Romanenkova, Stepikin,
Morozov and Zaytsev (2022), "InDiD: Instant disorder detection via a principled
neural network" (ACM Multimedia 2022), Table 2 (SyntheticNormal 1D and 100D),
and its code (romanenkova95/InDiD).

Protocol of heimdall/development/validation/indid/run_indid.R, on the data of
the reference generator (data-real/indid/synthetic: 1000 sequences of length
128, seed 123, split 700/300): one LSTM layer with 4 (1D) or 8 (100D) hidden
units, T = 32, Adam lr 0.001, batches of 64, up to 200 epochs (100 + 100 for
BCE+InDiD), early stopping (patience 10, min_delta 0) on the test-set loss as
the reference's train.py, 5 seeds (102-106). Evaluation: port of
utils/metrics.py with the 102 thresholds of test.py; F1, time to false alarm,
delay and covering at the threshold of the best F1, AUC = area under the
detection curve.

dalheimdall's ``indid()`` has no validation / early stopping (heimdall's has
``validation`` and ``patience``). The primary rows therefore train with the
early-stopping loop of heimdall's ``.indid_fit`` built from dalheimdall's own
LSTM, loss and Adam (``_indid_forward``, ``_indid_objective``,
``_indid_backward``, ``_adam_step``) with the initialization of ``indid()``.
``indid()`` as shipped (fixed 200 epochs) is reported as a non-primary
variant.

Usage: python develop/validation/indid/validate_indid.py [cores=8]
"""

from __future__ import annotations

import json
import math
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import DATA, HEIMDALL_RESULTS, comparison_row, out_dir, write_comparison  # noqa: E402

from dalheimdall.detectors.neural import (  # noqa: E402
    _adam_step, _indid_backward, _indid_forward, _indid_objective, indid, indid_predict)

METHOD = "dfr_indid"
OUT = out_dir("indid")
SYN = DATA / "indid" / "synthetic"
HIDDEN = {"synthetic_1D": 4, "synthetic_100D": 8}
PAPER = {  # time_to_fa, delay, auc, f1, cover
    ("synthetic_1D", "bce"): (94.49, 0.50, 606.00, 0.9904, 0.9941),
    ("synthetic_1D", "indid"): (94.41, 0.54, 598.70, 0.9898, 0.9938),
    ("synthetic_1D", "combined"): (94.59, 0.61, 605.30, 0.9891, 0.9936),
    ("synthetic_100D", "bce"): (94.20, 0.03, 573.39, 0.9968, 0.9996),
    ("synthetic_100D", "indid"): (94.20, 0.03, 573.47, 0.9968, 0.9996),
    ("synthetic_100D", "combined"): (94.20, 0.03, 573.29, 0.9968, 0.9996),
}
METRICS = ["time_to_fa", "delay", "auc", "f1", "cover"]


def read_synthetic(name: str, part: str) -> tuple[np.ndarray, np.ndarray]:
    meta = json.loads((SYN / f"{name}_{part}.json").read_text())
    shape = meta["shape"]
    x = np.fromfile(SYN / f"{name}_{part}_x.bin", dtype="<f8").reshape(shape)
    y = np.fromfile(SYN / f"{name}_{part}_y.bin", dtype="<f8").reshape(shape[:2])
    return x, y


def first_change(mask: np.ndarray) -> np.ndarray:
    idx = np.argmax(mask, axis=1)
    idx[~mask.any(axis=1)] = -1
    return idx


def cover_one(real: int, pred: int, n: int) -> float:
    def parts(cp):
        return [set(range(n))] if cp <= 0 or cp >= n else [set(range(cp)), set(range(cp, n))]
    total = 0.0
    for t in parts(real):
        total += len(t) * max(len(t & p) / len(t | p) for p in parts(pred))
    return total / n


def indid_metrics(prob: np.ndarray, labels: np.ndarray) -> dict:
    n = prob.shape[1]
    thresholds = np.concatenate([[-0.001], 1 / (1 + np.exp(-np.linspace(-5, 5, 100))), [1.001]])
    real = first_change(labels != 0)
    curve = []
    for th in thresholds:
        pred = first_change(prob > th)
        tn = (real == pred) & (real == -1)
        fn = (real != pred) & (pred == -1)
        tp = (real <= pred) & (real != -1)
        fp = ((real > pred) & (real != -1) & (pred != -1)) | ((pred != -1) & (real == -1))
        fp_delay = np.zeros(len(real)); delay = np.zeros(len(real))
        fp_delay[tn | fn] = n
        fp_delay[tp] = real[tp]
        fp_delay[fp] = pred[fp]
        delay[fn] = n - real[fn]
        delay[tp] = pred[tp] - real[tp]
        cover = float(np.mean([cover_one(int(a), int(b), n) for a, b in zip(real, pred)]))
        curve.append({"time_to_fa": fp_delay.mean(), "delay": delay.mean(), "cover": cover,
                      "f1": 2 * tp.sum() / (2 * tp.sum() + fn.sum() + fp.sum())})
    curve = pd.DataFrame(curve)
    x, y = curve.time_to_fa.to_numpy(), curve.delay.to_numpy()
    auc = float(np.sum(np.diff(x) * (y[1:] + y[:-1]) / 2))
    best = int(np.argmax(curve.f1.to_numpy()))
    return {"time_to_fa": curve.time_to_fa[best], "delay": curve.delay[best], "auc": auc,
            "f1": curve.f1[best], "cover": curve.cover[best]}


def indid_early_stopping(x, y, xv, yv, loss, hidden, seed, epochs=200, patience=10, batch=64, lr=0.001, T=32):
    """dalheimdall's indid() with the early stopping of heimdall's .indid_fit."""
    rng = np.random.default_rng(seed)
    n, _, dim = x.shape
    bound = 1.0 / math.sqrt(hidden)
    params = {"W_ih": rng.uniform(-bound, bound, size=(4 * hidden, dim)),
              "W_hh": rng.uniform(-bound, bound, size=(4 * hidden, hidden)),
              "b_ih": rng.uniform(-bound, bound, size=4 * hidden), "b_hh": rng.uniform(-bound, bound, size=4 * hidden),
              "W_out": rng.uniform(-bound, bound, size=(1, hidden)), "b_out": rng.uniform(-bound, bound, size=1)}

    def fresh(p):
        return {"params": p, "adam": {"m": {k: np.zeros_like(v) for k, v in p.items()},
                                      "v": {k: np.zeros_like(v) for k, v in p.items()}, "t": 0}}

    def val_loss(p, stage):
        total = 0.0
        for s in range(0, len(xv), batch):
            prob = _indid_forward(p, xv[s:s + batch], keep=False)["p"]
            total += _indid_objective(prob, yv[s:s + batch], stage, T)[0] * len(prob)
        return total / len(xv)

    stages = [("bce", epochs // 2), ("indid", epochs // 2)] if loss == "combined" else [(loss, epochs)]
    net = fresh(params)
    used = 0
    for stage, n_ep in stages:
        net = fresh(net["params"])
        best, wait = math.inf, 0
        for _ in range(n_ep):
            order = rng.permutation(n)
            for s in range(0, n, batch):
                idx = order[s:s + batch]
                fwd = _indid_forward(net["params"], x[idx], keep=True)
                _, g = _indid_objective(fwd["p"], y[idx], stage, T)
                net = _adam_step(net, _indid_backward(net["params"], x[idx], fwd, g), lr)
            used += 1
            v = val_loss(net["params"], stage)
            if v < best:
                best, wait = v, 0
            else:
                wait += 1
                if wait >= patience:
                    break
    return {"type": "indid", "params": net["params"], "dim": dim, "seq_len": x.shape[1]}, used


def run(job) -> list[dict]:
    dataset, loss, seed = job
    x, y = read_synthetic(dataset, "train")
    xv, yv = read_synthetic(dataset, "test")
    out = []
    started = time.time()
    model, epochs = indid_early_stopping(x, y, xv, yv, loss, HIDDEN[dataset], seed)
    out.append({"variant": "early stopping", "dataset": dataset, "loss": loss, "seed": seed, "epochs": epochs,
                "seconds": time.time() - started, **indid_metrics(indid_predict(model, xv), yv)})
    started = time.time()
    plain = indid(x, y, loss=loss, hidden_size=HIDDEN[dataset], T=32, learning_rate=0.001, batch_size=64,
                  epochs=200, seed=seed)
    out.append({"variant": "indid() 200 epochs", "dataset": dataset, "loss": loss, "seed": seed, "epochs": 200,
                "seconds": time.time() - started, **indid_metrics(indid_predict(plain, xv), yv)})
    print(out, flush=True)
    return out


def main() -> None:
    cores = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    jobs = [(d, l, s) for d in HIDDEN for l in ("bce", "indid", "combined") for s in range(102, 107)]
    with Pool(cores) as pool:
        runs = pd.DataFrame([r for rs in pool.map(run, jobs, chunksize=1) for r in rs])
    runs.to_csv(OUT / "table2_runs.csv", index=False)
    summary = runs.groupby(["variant", "dataset", "loss"])[METRICS + ["epochs"]].agg(["mean", "std"])
    summary.columns = ["_".join(c) for c in summary.columns]
    summary = summary.reset_index()
    summary.to_csv(OUT / "table2.csv", index=False)
    print(summary.round(4).to_string(index=False))

    heim = pd.read_csv(HEIMDALL_RESULTS / "indid" / "table2.csv")
    heim = heim[heim.implementation == "indid()"].set_index(["dataset", "loss"])
    rows = []
    for (dataset, loss), paper in PAPER.items():
        for variant in ("early stopping", "indid() 200 epochs"):
            s = summary[(summary.variant == variant) & (summary.dataset == dataset) & (summary.loss == loss)].iloc[0]
            for k, metric in enumerate(METRICS):
                rows.append(comparison_row(
                    METHOD, f"Table 2, {dataset}, {loss}", f"{metric} (mean of 5 seeds), {variant}",
                    s[f"{metric}_mean"], paper[k], heim.loc[(dataset, loss), metric],
                    primary=(variant == "early stopping"),
                    note="dalheimdall internals with heimdall's early stopping (indid() has none)"
                    if variant == "early stopping" else "dalheimdall indid() as shipped: no early stopping"))
    write_comparison(METHOD, rows)


if __name__ == "__main__":
    main()
