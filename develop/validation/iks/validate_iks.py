"""Validation of dalheimdall ``IKS`` / ``dfr_iks`` against dos Reis, Flach, Matwin and
Batista (2016), "Fast unsupervised online drift detection using incremental
Kolmogorov-Smirnov test" (KDD), and its code (denismr/incremental-ks).

Stream classification protocol of Tables 2 and 3, as rebuilt by
heimdall/development/validation/iks/run_iks.R (the authors' code for it is not
available):

* the model is trained on the first W instances (W = 500 for Arabic and
  Posture, 100 for the others), the reference sample of every monitored
  feature; KS with c(alpha) = 1.95 (alpha = 0.001, reference code);
* MR: dfr_iks on the features (decision-tree split features for DT); on a
  drift the window is labelled, the model retrained and the window becomes the
  reference. AB (1-NN): the drifted features of the training set are moved to
  the mean / sd of the window; if they then pass the test the model is
  retrained without labels, otherwise MR. MRP (naive Bayes): monitors the class
  probabilities against their leave-one-out estimates on the training data.
  CD (naive Bayes): two consecutive windows of the class probabilities.
* BL1 (never adapts) and BL2 (retrains at random moments, as many as MR, 100
  runs) are listed for context. TL (retrains before every prediction) does not
  use the detector and is not rerun.
* classifiers: 1-NN (Euclidean), Gaussian naive Bayes and a fully grown
  decision tree (scikit-learn; heimdall used its own 1-NN / naive Bayes and
  rpart).

Arabic: the paper used a broken version of the data; the repository's errata
give corrected numbers only for 1-NN (BL1, MR, AB, TL), which are the ones
compared. The other Arabic cells are listed but are not primary.

Usage: python develop/validation/iks/validate_iks.py [cores=8]
"""

from __future__ import annotations

import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import DATA, comparison_row, out_dir, write_comparison  # noqa: E402

from dalheimdall.detectors.sketch import IKS, dfr_iks  # noqa: E402

METHOD = "dfr_iks"
OUT = out_dir("iks")
CA = 1.95
DATASETS = {"Arabic": "Arabic_Paper_Fixed.data", "Posture": "Posture.data", "Bike": "Bike.data",
            "Keystroke": "Keystroke.data", "Insects": "Insects.data", "AbruptInsects": "AbruptInsects.data"}
LETTER = {"A": "Arabic", "B": "Posture", "C": "Bike", "D": "Keystroke", "E": "Insects", "F": "AbruptInsects"}
COLUMNS = ["NN BL1", "NN BL2", "NN MR", "NN AB", "NN TL", "NB BL1", "NB BL2", "NB MR", "NB MRP", "NB CD", "NB TL",
           "DT BL1", "DT BL2", "DT MR", "DT AT", "DT TL"]
ACC = {
    "A": [29.39, 29.59, 37.18, 29.31, 38.24, 17.28, 17.98, 20.11, 17.28, 18.15, 22.08, 19.95, 18.98, 22.83, 20.85, 23.47],
    "B": [40.84, 50.25, 53.95, 47.52, 53.89, 41.78, 44.96, 46.17, 45.62, 43.06, 45.74, 38.73, 45.60, 47.61, 48.02, 48.65],
    "C": [49.36, 67.04, 75.40, 75.87, 75.41, 48.33, 70.71, 70.60, 70.93, 69.75, 74.76, 58.21, 64.83, 65.42, 65.90, 72.88],
    "D": [59.75, 77.11, 84.56, 84.13, 84.88, 48.31, 71.22, 74.31, 71.81, 48.31, 79.94, 39.75, 70.79, 74.56, 76.25, 82.94],
    "E": [58.14, 71.67, 87.81, 82.01, 88.13, 54.01, 70.43, 77.99, 76.53, 68.38, 86.61, 49.93, 65.29, 71.06, 71.81, 79.91],
    "F": [57.86, 69.75, 79.87, 79.17, 80.06, 58.97, 69.23, 76.54, 77.22, 66.63, 79.42, 52.17, 59.61, 65.31, 65.30, 66.35]}
LAB = {
    "A": [5.68, 25.40, 28.41, 5.68, 100, 5.68, 25.67, 28.41, 5.67, 11.36, 100, 5.68, 25.51, 28.41, 14.91, 100],
    "B": [0.30, 5.91, 6.07, 0.91, 100, 0.30, 5.90, 6.07, 2.73, 0.61, 100, 0.30, 5.90, 6.07, 5.91, 100],
    "C": [0.58, 62.25, 98.39, 32.22, 100, 0.58, 62.54, 98.39, 74.80, 44.31, 100, 0.58, 62.22, 98.39, 92.13, 100],
    "D": [6.25, 12.15, 43.75, 43.75, 100, 6.25, 12.05, 43.75, 25.00, 6.25, 100, 6.25, 12.36, 37.50, 24.13, 100],
    "E": [1.88, 57.56, 84.51, 9.39, 100, 1.88, 57.40, 84.51, 39.44, 30.05, 100, 1.88, 57.64, 69.48, 60.90, 100],
    "F": [1.88, 21.84, 24.41, 9.39, 100, 1.88, 21.93, 24.41, 9.39, 5.63, 100, 1.88, 22.11, 13.15, 15.74, 100]}
ERRATA = {"BL1": (61.77, 5.68), "MR": (78.11, 45.45), "AB": (72.88, 11.36), "TL": (78.24, 100.0)}
DETECTOR_METHODS = {"MR", "AB", "MRP", "CD"}


def load(name: str) -> dict:
    lines = [ln for ln in (DATA / "studd" / "datasets" / DATASETS[name]).read_text().splitlines()
             if ln.strip() and not ln.startswith("@")]
    rows = [ln.split(",") for ln in lines]
    x = np.array([[float(v) for v in r[:-1]] for r in rows])
    y = np.array([r[-1].strip() for r in rows])
    return {"x": x, "y": y, "W": 500 if name in ("Arabic", "Posture") else 100}


class Model:
    """1-NN, Gaussian naive Bayes or a fully grown decision tree."""

    def __init__(self, kind: str, classes: np.ndarray):
        self.kind, self.classes = kind, classes

    def fit(self, x: np.ndarray, y: np.ndarray) -> "Model":
        if self.kind == "NN":
            self.m = KNeighborsClassifier(n_neighbors=1, algorithm="brute").fit(x, y)
        elif self.kind == "NB":
            self.m = GaussianNB().fit(x, y)
        else:
            self.m = DecisionTreeClassifier(random_state=0).fit(x, y)
            used = sorted(set(int(f) for f in self.m.tree_.feature if f >= 0))
            self.used = used if used else list(range(x.shape[1]))
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.m.predict(x) if len(x) else np.array([], dtype=object)

    def proba(self, x: np.ndarray) -> np.ndarray:
        out = np.zeros((len(x), len(self.classes)))
        p = self.m.predict_proba(x)
        idx = np.searchsorted(self.classes, self.m.classes_)
        out[:, idx] = p
        return out


def nb_loo(x: np.ndarray, y: np.ndarray, classes: np.ndarray) -> np.ndarray:
    return np.vstack([Model("NB", classes).fit(np.delete(x, i, 0), np.delete(y, i)).proba(x[i:i + 1])[0]
                      for i in range(len(x))])


def monitor(reference: np.ndarray, window: np.ndarray, W: int, seed: int, mode: str = "fixed") -> dfr_iks:
    """A dfr_iks with a given reference and window (heimdall's .iks_detector_build)."""
    det = dfr_iks(window_size=W, ca=CA, reference=mode, seed=seed)
    det.state["features"] = [f"v{j + 1}" for j in range(reference.shape[1])]
    det._build_sketches(np.asarray(reference, float), np.asarray(window, float))
    return det


def step(det: dfr_iks, values: np.ndarray) -> bool:
    return det.update_state(dict(zip(det.state["features"], map(float, values))))


def run_method(name: str, clf: str, method: str, seed: int = 1) -> dict:
    d = load(name)
    x, y, W = d["x"], d["y"], d["W"]
    N = len(y)
    classes = np.array(sorted(set(y)))
    rng = np.random.default_rng(seed)
    pred = np.empty(N, dtype=object)
    retrain = ab = 0
    x_train, y_train = x[:W].copy(), y[:W].copy()
    model = Model(clf, classes).fit(x_train, y_train)

    def seg(model, a, b):  # rows a..b inclusive (0-based)
        if b >= a:
            pred[a:b + 1] = model.predict(x[a:b + 1])

    if method == "BL1":
        seg(model, W, N - 1)
    elif method in ("MR", "AB"):
        feats = model.used if clf == "DT" else list(range(x.shape[1]))
        ref = x[:W][:, feats]
        det = monitor(ref, ref, W, seed)
        start = W
        for t in range(W, N):
            if not step(det, x[t, feats]):
                continue
            seg(model, start, t)
            start = t + 1
            window = x[t - W + 1:t + 1]
            done = False
            if method == "AB":
                drifted = [feats[i] for i, f in enumerate(det.state["features"]) if f in det.state["drifted_features"]]
                train = x_train.copy()
                for j in drifted:
                    sd_ref = train[:, j].std(ddof=1)
                    if sd_ref > 0:
                        train[:, j] = (train[:, j] - train[:, j].mean()) * window[:, j].std(ddof=1) / sd_ref \
                            + window[:, j].mean()
                    else:
                        train[:, j] = train[:, j] - train[:, j].mean() + window[:, j].mean()
                ok = True
                for j in drifted:
                    s = IKS(seed=seed + t + j + 1)
                    for i in range(W):
                        s.add(train[i, j], 0, rng.uniform())
                        s.add(window[i, j], 1, rng.uniform())
                    if s.test(CA):
                        ok = False
                        break
                if ok:
                    x_train = train
                    model = Model(clf, classes).fit(train, y_train)
                    det = monitor(train[:, feats], window[:, feats], W, seed + t)
                    ab += 1
                    done = True
            if not done:
                x_train, y_train = window, y[t - W + 1:t + 1]
                model = Model(clf, classes).fit(x_train, y_train)
                retrain += 1
                if clf == "DT":
                    feats = model.used
                det = monitor(window[:, feats], window[:, feats], W, seed + t)
        seg(model, start, N - 1)
    elif method in ("MRP", "CD"):
        def start_monitor(xw, yw, s):
            if method == "MRP":
                ref = nb_loo(xw, yw, classes)
                return monitor(ref, ref, W, s)
            det = dfr_iks(window_size=W, ca=CA, reference="consecutive", seed=s)
            det.state["features"] = [f"v{j + 1}" for j in range(len(classes))]
            return det

        det = start_monitor(x[:W], y[:W], seed)
        for t in range(W, N):
            p = model.proba(x[t:t + 1])[0]
            pred[t] = classes[int(np.argmax(p))]
            if not step(det, p):
                continue
            window, yw = x[t - W + 1:t + 1], y[t - W + 1:t + 1]
            model = Model("NB", classes).fit(window, yw)
            retrain += 1
            det = start_monitor(window, yw, seed + t)
    acc = 100 * float(np.mean(pred[W:] == y[W:]))
    return {"dataset": name, "classifier": clf, "method": method, "accuracy": acc,
            "labels": 100 * W * (1 + retrain) / N, "retrainings": retrain, "ab_adaptations": ab}


def run_bl2(name: str, clf: str, adaptations: int, runs: int = 100) -> dict:
    d = load(name)
    x, y, W = d["x"], d["y"], d["W"]
    N = len(y)
    classes = np.array(sorted(set(y)))
    acc = []
    for r in range(runs):
        rng = np.random.default_rng(r + 1)
        moments = np.sort(rng.choice(np.arange(W, N), adaptations, replace=False))
        model = Model(clf, classes).fit(x[:W], y[:W])
        pred = np.empty(N, dtype=object)
        start = W
        for t in moments:
            pred[start:t + 1] = model.predict(x[start:t + 1])
            start = t + 1
            model = Model(clf, classes).fit(x[t - W + 1:t + 1], y[t - W + 1:t + 1])
        if start < N:
            pred[start:] = model.predict(x[start:])
        acc.append(100 * float(np.mean(pred[W:] == y[W:])))
    return {"dataset": name, "classifier": clf, "method": "BL2", "accuracy": float(np.mean(acc)),
            "labels": 100 * W * (1 + adaptations) / N, "retrainings": adaptations, "ab_adaptations": 0}


def job(args):
    res = run_method(*args)
    print(res, flush=True)
    return res


def bl2_job(args):
    res = run_bl2(*args)
    print(res, flush=True)
    return res


def main() -> None:
    cores = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    heim = pd.read_csv(Path(__file__).with_name("heimdall_classification_summary.csv"))
    jobs = []
    for d in DATASETS:
        jobs += [(d, "NN", m) for m in ("BL1", "MR", "AB")]
        jobs += [(d, "NB", m) for m in ("BL1", "MR", "MRP", "CD")]
        jobs += [(d, "DT", m) for m in ("BL1", "MR")]
    jobs.sort(key=lambda j: -((j[0] == "Posture") * 10 + (j[2] in ("MRP", "CD")) * 2))
    with Pool(cores) as pool:
        results = pool.map(job, jobs, chunksize=1)
        mr = {(r["dataset"], r["classifier"]): r["retrainings"] for r in results if r["method"] == "MR"}
        results += pool.map(bl2_job, [(d, c, n) for (d, c), n in mr.items()], chunksize=1)
    table = pd.DataFrame(results)
    table.to_csv(OUT / "classification.csv", index=False)

    rows = []
    for letter, name in LETTER.items():
        for i, col in enumerate(COLUMNS):
            clf, method = col.split()
            hit = table[(table.dataset == name) & (table.classifier == clf) & (table.method == method)]
            if hit.empty:
                continue
            paper_acc, paper_lab = ACC[letter][i], LAB[letter][i]
            note = ""
            primary = method in DETECTOR_METHODS
            if letter == "A":
                if clf == "NN" and method in ERRATA:
                    paper_acc, paper_lab = ERRATA[method]
                    note = "errata of the repository (fixed Arabic data)"
                else:
                    note = "paper used the broken Arabic data"
                    primary = False
            h = heim[(heim.dataset == name) & (heim.classifier == clf) & (heim.method == method)]
            label = f"Tables 2-3, {name}, {clf}"
            rows.append(comparison_row(METHOD, label, f"accuracy {method} (%)", hit.accuracy.iloc[0], paper_acc,
                                       h.heimdall_accuracy.iloc[0] if len(h) else np.nan, note, primary))
            rows.append(comparison_row(METHOD, label, f"labels {method} (%)", hit.labels.iloc[0], paper_lab,
                                       h.heimdall_labels.iloc[0] if len(h) else np.nan, note, primary))
    write_comparison(METHOD, rows)


if __name__ == "__main__":
    main()
