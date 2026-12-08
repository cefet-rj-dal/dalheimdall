"""Validation of dalheimdall ``eikmeans()`` / ``dfr_eikmeans`` against Liu, Lu and
Zhang (2021), "Concept drift detection via equal intensity k-means space
partitioning", IEEE Trans. Cybernetics 51(6), and its reference code
(Anjin-Liu/TCYB2019-EIkMeansDriftDetection).

Protocol of heimdall/development/validation/eikmeans/run_eikmeans.R:

1. Equivalence: on the data of the reference generators (seed 1), the p-value
   and the decision of every test window against those of the unchanged
   reference code (heimdall results/eikmeans/reference/decisions.csv).
2. Experiment 2 (Table III): Type-I and Type-II errors on the six 2-D
   synthetic datasets, partition built on 2000 training points, test windows
   of 200, alpha = 5%, k = 40; mean over 20 data seeds drawn from the
   generator's distributions (primary), and N = 3000-5000 for Table V.
3. Experiment 4 (Tables X-XI): Type-I and Type-II errors on the eight
   real-world tests (one draw of the reference generator, 250 windows of each
   kind).

Usage: python develop/validation/eikmeans/validate_eikmeans.py [cores=8]
"""

from __future__ import annotations

import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import DATA, HEIMDALL_RESULTS, comparison_row, out_dir, write_comparison  # noqa: E402

from dalheimdall.detectors.statistical import _eik_assign, dfr_eikmeans, eikmeans, eikmeans_test  # noqa: E402

METHOD = "dfr_eikmeans"
OUT = out_dir("eikmeans")
ROOT = DATA / "eikmeans"
EXP2 = ["2d-U-mean", "2d-1G-mean", "2d-1G-var", "2d-1G-cov", "2d-2G-mean", "2d-4G-mean"]
EXP4 = {"Higgs-Back": ("1_Higgs/back_higg", 40), "Back-Higgs": ("1_Higgs/higg_back", 40),
        "Sign-Back": ("2_MiniBooNeParticle/singal_backgr", 40), "Back-Sign": ("2_MiniBooNeParticle/backgr_singal", 40),
        "Arabic-A-B": ("3_Arabic_Digit/mix1_mix2", 40), "Arabic-B-A": ("3_Arabic_Digit/mix2_mix1", 40),
        "Localization": ("4_Localization/mix1", 60), "Insect": ("5_Insects/mix1", 40)}
PAPER_EXP2 = {"2d-U-mean": (4.79, 45.00), "2d-1G-mean": (4.90, 40.84), "2d-1G-var": (4.90, 80.46),
              "2d-1G-cov": (4.90, 80.84), "2d-2G-mean": (3.82, 57.43), "2d-4G-mean": (2.31, 46.42)}
HEIMDALL_EXP2 = {"2d-U-mean": (5.06, 46.48), "2d-1G-mean": (5.02, 36.78), "2d-1G-var": (5.02, 78.84),
                 "2d-1G-cov": (5.02, 80.66), "2d-2G-mean": (3.56, 58.2), "2d-4G-mean": (2.12, 47.92)}
PAPER_EXP4 = {"Higgs-Back": (6.34, 87.16), "Back-Higgs": (9.09, 74.02), "Sign-Back": (4.67, 0.0),
              "Back-Sign": (4.06, 0.0), "Arabic-A-B": (4.40, 12.92), "Arabic-B-A": (4.45, 12.10),
              "Localization": (0.0, 62.00), "Insect": (2.81, 12.37)}
HEIMDALL_EXP4 = {"Higgs-Back": (4.0, 82.8), "Back-Higgs": (19.2, 69.6), "Sign-Back": (4.4, 0.0),
                 "Back-Sign": (2.4, 0.0), "Arabic-A-B": (4.0, 11.6), "Arabic-B-A": (4.8, 30.0),
                 "Localization": (0.0, 0.0), "Insect": (3.2, 27.6)}


def read(path: Path) -> np.ndarray:
    first = path.open().readline()
    return np.loadtxt(path, delimiter="," if "," in first else None, ndmin=2)


def window(folder: Path, kind: str, t: int) -> np.ndarray:
    for name in (f"data_{kind}_{t}.csv", f"data_{kind.upper()}_{t}.csv"):
        if (folder / name).exists():
            return read(folder / name)
    raise FileNotFoundError(folder / kind)


def run_setting(args) -> list[dict]:
    name, folder, k, experiment = args
    train = read(folder / "data_train.csv")
    w0 = [window(folder, "w0", t) for t in range(250)]
    w1 = [window(folder, "w1", t) for t in range(250)]
    sizes = [2000, 3000, 4000, 5000] if experiment == 2 else [len(train)]
    rows = []
    for n_train in sizes:
        model = eikmeans(train[:n_train], n_test=len(w0[0]), k=k)
        for kind, ws in (("w0", w0), ("w1", w1)):
            for t, w in enumerate(ws):
                r = eikmeans_test(model, w).iloc[0]
                rows.append({"setting": name, "experiment": experiment, "n_train": n_train,
                             "bins": len(model["centers"]), "window": kind, "t": t,
                             "p_value": r.p_value, "drift": bool(r.drift)})
    print(f"{name}: done", flush=True)
    return rows


def gaussian(rng, n, mean, cov=None):
    cov = np.eye(2) if cov is None else cov
    return rng.standard_normal((int(n), 2)) @ np.linalg.cholesky(cov).T + np.asarray(mean, float)


GENERATORS = {
    "2d-U-mean": lambda g, n, d: g.uniform(size=(n, 2)) + (0.06 if d else 0.0),
    "2d-1G-mean": lambda g, n, d: gaussian(g, n, [0.3 if d else 0.0, 0.0]),
    "2d-1G-var": lambda g, n, d: gaussian(g, n, [0, 0], np.eye(2) * (1.2 if d else 1.0)),
    "2d-1G-cov": lambda g, n, d: gaussian(g, n, [0, 0], np.array([[1, 0.2], [0.2, 1]]) if d else np.eye(2)),
    "2d-2G-mean": lambda g, n, d: np.vstack([gaussian(g, n / 2, [0, 0]), gaussian(g, n / 2, [5 + (0.4 if d else 0), 0])]),
    "2d-4G-mean": lambda g, n, d: np.vstack([gaussian(g, n / 4, [0, 0]), gaussian(g, n / 4, [5, 0]),
                                             gaussian(g, n / 4, [0, 5]),
                                             gaussian(g, n / 4, [5 - (0.8 if d else 0), 5])]),
}


def run_seed(args) -> list[dict]:
    setting, seed = args
    g = np.random.default_rng(seed)
    gen = GENERATORS[setting]
    train = gen(g, 5000, False)
    train = train[g.permutation(len(train))]
    w0 = [gen(g, 200, False) for _ in range(250)]
    w1 = [gen(g, 200, True) for _ in range(250)]
    base = eikmeans(train[:2000], n_test=200, k=40)
    rows = []
    for n_train in (2000, 3000, 4000, 5000):
        model = dict(base)
        model["counts"] = np.bincount(_eik_assign(base["centers"], base["amplify"], train[:n_train]),
                                      minlength=len(base["centers"]))
        t1 = 100 * np.mean([eikmeans_test(model, w)["drift"].iloc[0] for w in w0])
        t2 = 100 - 100 * np.mean([eikmeans_test(model, w)["drift"].iloc[0] for w in w1])
        rows.append({"setting": setting, "seed": seed, "n_train": n_train, "bins": len(base["centers"]),
                     "type_I": t1, "type_II": t2})
    return rows


def main() -> None:
    cores = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    settings = [(s, ROOT / "exp2" / s, 40, 2) for s in EXP2] + \
               [(s, ROOT / "exp3" / f, k, 4) for s, (f, k) in EXP4.items()]
    with Pool(cores) as pool:
        tests = pd.DataFrame([r for rows in pool.map(run_setting, settings, chunksize=1) for r in rows])
        seeded = pd.DataFrame([r for rows in pool.map(run_seed, [(s, seed) for s in EXP2 for seed in range(2, 22)],
                                                      chunksize=1) for r in rows])
    tests.to_csv(OUT / "tests_reference_data.csv", index=False)
    seeded.to_csv(OUT / "exp2_seeds.csv", index=False)

    # 1. Equivalence with the reference code.
    ref = pd.read_csv(HEIMDALL_RESULTS / "eikmeans" / "reference" / "decisions.csv")
    m = tests.merge(ref, on=["setting", "n_train", "window", "t"], suffixes=("", "_reference"))
    eq = m.groupby(["setting", "n_train"]).apply(lambda p: pd.Series({
        "windows": len(p), "max_p_difference": float(np.max(np.abs(p.p_value - p.p_value_reference))),
        "decisions_equal": int(np.sum(p.drift == (p.drift_reference == 1)))}), include_groups=False).reset_index()
    eq.to_csv(OUT / "equivalence.csv", index=False)
    print(eq.to_string(index=False))
    print(f"decisions equal to the reference: {eq.decisions_equal.sum()} of {eq.windows.sum()}")

    errors = tests.groupby(["setting", "experiment", "n_train", "bins"]).apply(lambda p: pd.Series({
        "type_I": 100 * p.drift[p.window == "w0"].mean(),
        "type_II": 100 - 100 * p.drift[p.window == "w1"].mean()}), include_groups=False).reset_index()
    errors.to_csv(OUT / "errors_reference_data.csv", index=False)
    summary = seeded.groupby(["setting", "n_train"]).agg(
        type_I=("type_I", "mean"), type_I_sd=("type_I", "std"), type_II=("type_II", "mean"),
        type_II_sd=("type_II", "std"), bins=("bins", "mean")).reset_index()
    summary.to_csv(OUT / "exp2_seeds_summary.csv", index=False)

    rows = []
    for s in EXP2:
        p = summary[(summary.setting == s) & (summary.n_train == 2000)].iloc[0]
        rows.append(comparison_row(METHOD, f"Table III, {s}, N=2000", "Type-I error (%, mean of 20 seeds)",
                                   p.type_I, PAPER_EXP2[s][0], HEIMDALL_EXP2[s][0]))
        rows.append(comparison_row(METHOD, f"Table III, {s}, N=2000", "Type-II error (%, mean of 20 seeds)",
                                   p.type_II, PAPER_EXP2[s][1], HEIMDALL_EXP2[s][1]))
    for s in EXP4:
        p = errors[errors.setting == s].iloc[0]
        rows.append(comparison_row(METHOD, f"Tables X-XI, {s}", "Type-I error (%)", p.type_I, PAPER_EXP4[s][0],
                                   HEIMDALL_EXP4[s][0], note="one draw of the reference generator"))
        rows.append(comparison_row(METHOD, f"Tables X-XI, {s}", "Type-II error (%)", p.type_II, PAPER_EXP4[s][1],
                                   HEIMDALL_EXP4[s][1], note="one draw of the reference generator"))

    # dfr_eikmeans gives the decision of eikmeans_test on each window.
    train = read(ROOT / "exp2" / "2d-1G-mean" / "data_train.csv")[:2000]
    stream = np.vstack([train] + [window(ROOT / "exp2" / "2d-1G-mean", "w1", t) for t in range(3)])
    det = dfr_eikmeans(n_train=2000, window_size=200, k=40).fit(pd.DataFrame(stream, columns=["x1", "x2"]))
    print(f"dfr_eikmeans on 2000 + 3 x 200 drifted points: drifted = {det.drifted}")
    write_comparison(METHOD, rows)


if __name__ == "__main__":
    main()
