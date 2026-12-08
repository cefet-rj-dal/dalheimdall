"""Validation of dalheimdall ``dfr_qts`` against Ramos, Castro, Coelho and Angelov
(2024), "Unsupervised drift detection using quadtree spatial mapping" (ESANN
2024), and its code (https://github.com/beraram/QTS-method).

Protocol of heimdall/development/validation/qts (run_qts.R and
evaluate_pipeline.py), on the datasets bundled with the reference:

1. Equivalence: the detections of ``dfr_qts`` against those of the unchanged
   reference loop (heimdall results/qts/reference, also mounted from data-real
   when present) and against heimdall's.
2. Table 1: recall, precision and F1 with a delay range of 1000 samples on Toy
   (drifts at 5000, 10000, 15000) and RBF (drift at 10000).
3. Table 2: random forest retrained at the QTS detections on Electricity and
   Weather, with BL1 (never retrains) and BL2 (periodic, as often as QTS).
   The paper does not give the training size; n_train = 2000 is the primary
   row, 500 and 1000 are reported as sensitivity.

Usage: python develop/validation/qts/validate_qts.py [seeds=5]
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import DATA, comparison_row, out_dir, write_comparison  # noqa: E402

from dalheimdall.detectors.structural import dfr_qts  # noqa: E402

METHOD = "dfr_qts"
OUT = out_dir("qts")
DATASETS = {"Toy": "Toy", "RBF": "RBF", "Electricity": "Electricity_Norm", "Weather": "Weather_Norm"}
TRUE_DRIFTS = {"Toy": [5000, 10000, 15000], "RBF": [10000]}
REFERENCE = {  # detections of the unchanged reference loop (heimdall results/qts/equivalence.csv)
    "Toy": [5039, 10047, 13735, 15427], "RBF": [10669],
    "Electricity": [18395, 26512, 32028, 36218], "Weather": [3542, 15531, 18030],
}
PAPER_T1 = {"Toy": {"recall": 0.8443, "precision": 0.9978, "f1": 0.9147, "detections": 4},
            "RBF": {"recall": 0.331, "precision": 1.0, "f1": 0.4974, "detections": 1}}
HEIMDALL_T1 = {"Toy": {"recall": 0.8290, "precision": 0.9996, "f1": 0.9063, "detections": 4},
               "RBF": {"recall": 0.331, "precision": 1.0, "f1": 0.4974, "detections": 1}}
PAPER_T2 = {"Electricity": {"QTS": 0.7318, "BL1": 0.6612, "BL2": 0.7034},
            "Weather": {"QTS": 0.7409, "BL1": 0.7409, "BL2": 0.7358}}
HEIMDALL_T2 = {("Electricity", 2000): {"QTS": 0.725, "BL1": 0.684, "BL2": 0.742},
               ("Electricity", 1000): {"QTS": 0.706, "BL1": 0.681, "BL2": 0.730},
               ("Electricity", 500): {"QTS": 0.652, "BL1": 0.631, "BL2": 0.688},
               ("Weather", 2000): {"QTS": 0.778, "BL1": 0.771, "BL2": 0.775},
               ("Weather", 1000): {"QTS": 0.765, "BL1": 0.769, "BL2": 0.773},
               ("Weather", 500): {"QTS": 0.751, "BL1": 0.758, "BL2": 0.763}}


def load(file: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The data as QTS_method.py sees them: pandas takes the first row as the
    header, the features are min-max scaled (sklearn arithmetic) over the whole
    file, and the first remaining row only sets the dimension of the tree, so
    observation i of the stream is sample i + 1 of the reference."""
    df = pd.read_csv(DATA / "qts" / f"{file}.csv").astype(float)
    feats = df.iloc[:, :-1].copy()
    for c in feats.columns:
        lo, hi = feats[c].min(), feats[c].max()
        scale = 1.0 if hi == lo else 1.0 / (hi - lo)
        feats[c] = feats[c] * scale + (-lo * scale)
    feats.columns = [f"x{i + 1}" for i in range(feats.shape[1])]
    return feats.iloc[1:].reset_index(drop=True), df


def delay_metrics(detected: list[int], drifts: list[int], delay: int = 1000) -> dict[str, float]:
    tp = fn = 0
    used = [False] * len(detected)
    for drift in drifts:
        inside = [i for i, d in enumerate(detected) if drift < d <= drift + delay]
        if not inside:
            fn += delay
            continue
        first = inside[0]
        used[first] = True
        tp += drift + delay - detected[first]
        fn += detected[first] - drift
    fp = sum(not u for u in used)
    recall = tp / (tp + fn)
    precision = tp / (tp + fp) if tp + fp > 0 else 0.0
    f1 = 2 * recall * precision / (recall + precision) if recall + precision > 0 else 0.0
    return {"recall": recall, "precision": precision, "f1": f1, "detections": len(detected)}


def blocks(n: int, n_train: int, retrain_rows: list[int]):
    trigger = sorted(r for r in retrain_rows if r >= n_train)
    out, train, start, i = [], (0, n_train), n_train, 0
    while start < n:
        while i < len(trigger) and trigger[i] < start - 1:
            i += 1
        if i < len(trigger):
            swap = min(trigger[i] + 1 + n_train, n)
            i += 1
        else:
            swap = n
        out.append((start, swap, train))
        train = (swap - n_train, swap)
        start = swap
    return out


def evaluate(X, y, retrain_rows, n_train, seed):
    correct = total = 0
    for start, end, (a, b) in blocks(len(y), n_train, retrain_rows):
        if end <= start:
            continue
        model = RandomForestClassifier(random_state=seed, n_jobs=1).fit(X[a:b], y[a:b])
        correct += int((model.predict(X[start:end]) == y[start:end]).sum())
        total += end - start
    return correct / total


def main() -> None:
    n_seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    rows, equivalence, detections, table1, table2 = [], [], {}, [], []
    for name, file in DATASETS.items():
        stream, raw = load(file)
        model = dfr_qts().fit(stream)
        samples = [int(o) + 1 for o in model.detections["observation"]]
        detections[name] = samples
        equivalence.append({"dataset": name, "samples": len(stream), "dalheimdall": " ".join(map(str, samples)),
                            "reference": " ".join(map(str, REFERENCE[name])), "equal": samples == REFERENCE[name]})
        print(equivalence[-1], flush=True)
        if name in TRUE_DRIFTS:
            m = delay_metrics(samples, TRUE_DRIFTS[name])
            table1.append({"dataset": name, **m})
            for k in ("recall", "precision", "f1", "detections"):
                rows.append(comparison_row(METHOD, f"Table 1, {name}", k, m[k], PAPER_T1[name][k],
                                           HEIMDALL_T1[name][k], note="delay range 1000 samples"))
    pd.DataFrame(equivalence).to_csv(OUT / "equivalence.csv", index=False)
    pd.DataFrame(table1).to_csv(OUT / "table1.csv", index=False)

    for name in ("Electricity", "Weather"):
        _, raw = load(DATASETS[name])
        X, y = raw.iloc[:, :-1].to_numpy(), raw.iloc[:, -1].to_numpy()
        n = len(y)
        qts_rows = [s - 1 for s in detections[name]]
        for n_train in (500, 1000, 2000):
            triggers = [r for r in qts_rows if r >= n_train]
            k = n // (len(triggers) + 1) if triggers else n
            methods = {"QTS": qts_rows, "BL1": [], "BL2": list(range(k, n, k))[:len(triggers)]}
            for method, retrain in methods.items():
                acc = float(np.mean([evaluate(X, y, retrain, n_train, s) for s in range(n_seeds)]))
                table2.append({"dataset": name, "n_train": n_train, "method": method, "accuracy": acc})
                print(table2[-1], flush=True)
                rows.append(comparison_row(
                    METHOD, f"Table 2, {name}, n_train={n_train}", f"accuracy {method}", acc,
                    PAPER_T2[name][method], HEIMDALL_T2[(name, n_train)][method],
                    note="random forest retrained at the QTS detections; n_train not given in the paper",
                    primary=(n_train == 2000 and method == "QTS")))
    pd.DataFrame(table2).to_csv(OUT / "table2.csv", index=False)
    write_comparison(METHOD, rows)


if __name__ == "__main__":
    main()
