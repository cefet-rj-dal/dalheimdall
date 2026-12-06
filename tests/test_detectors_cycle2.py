"""Tests for Cycle 2 structural, ensemble, OOD, student-teacher, and benchmark modules."""
from __future__ import annotations

import numpy as np
import pandas as pd
from pydaltoolbox import ClaDtree, ClaNb, ClaRf

from dalheimdall import benchmark
from dalheimdall.detectors import (
    dde_curve,
    dde_feature_drift,
    dde_score,
    dfr_adwin,
    dfr_dde,
    dfr_fedd,
    dfr_llr2,
    dfr_page_hinkley,
    dfr_proton,
    dfr_qts,
    dfr_studd,
    ensemble_vote,
    spbn,
    spbn_loglik,
)


def test_qts_detects_spread_shift():
    rng = np.random.default_rng(1)
    before = pd.DataFrame({"x": rng.normal(0.3, 0.04, 400), "y": rng.normal(0.3, 0.04, 400)})
    after = pd.DataFrame({"x": rng.uniform(0.0, 1.0, 400), "y": rng.uniform(0.0, 1.0, 400)})
    det = dfr_qts(window_size=60, reference_size=120, height=4)
    det.fit(pd.concat([before, after], ignore_index=True))
    assert det.drifted is True
    assert len(det.detections) >= 1


def test_dde_curve_score_and_detector():
    rng = np.random.default_rng(2)
    n = 150

    def _make(shift: float) -> pd.DataFrame:
        a = rng.normal(shift, 1.0, n)
        b = rng.normal(0.0, 1.0, n)
        return pd.DataFrame(
            {
                "a1": a + rng.normal(0, 0.2, n),
                "a2": a + rng.normal(0, 0.2, n),
                "a3": a + rng.normal(0, 0.2, n),
                "b1": b + rng.normal(0, 0.2, n),
                "b2": b + rng.normal(0, 0.2, n),
                "b3": b + rng.normal(0, 0.2, n),
            }
        )

    ref = _make(0.0)
    cur = _make(4.0)
    curve = dde_curve(ref, ["a1", "a2", "a3"])
    scores = dde_score(curve, ref, drifting=["a1"], unmonitored=["a2", "b2"])
    assert scores["a2"] > scores["b2"]

    fd = dde_feature_drift(ref, cur, test="ks", threshold=1e-3)
    assert bool(fd.loc[fd["feature"] == "a1", "drift"].iloc[0]) is True

    stream = pd.concat([_make(0.0), _make(4.0), _make(4.0), _make(8.0)], ignore_index=True)
    det = dfr_dde(monitored=["a1", "b1"], test="ks", threshold=1e-3, window_size=80, monitoring_step=20)
    det.fit(stream)
    assert det.drifted is True
    assert det.curve is not None


def test_spbn_and_llr2():
    rng = np.random.default_rng(3)
    n = 400
    a = rng.normal(0.0, 1.0, n)
    b = 2.0 * a + rng.normal(0.0, 0.5, n)
    df = pd.DataFrame({"a": a, "b": b})
    net = spbn(df, node_types={"a": "lg", "b": "lg"})
    ll = spbn_loglik(net, df)
    assert ll.shape == (n, 2)

    b_shift = b.copy()
    b_shift[250:] += 4.0
    det = dfr_llr2(n_baseline=160, window_size=50, step=20, node_types={"a": "lg", "b": "lg"})
    det.fit(pd.DataFrame({"a": a, "b": b_shift}))
    assert det.drifted is True
    assert len(det.drifts) >= 1


def test_studd_and_proton():
    rng = np.random.default_rng(4)
    n = 300
    x1 = rng.normal(0.0, 1.0, n)
    x2 = rng.normal(0.0, 1.0, n)
    y = np.where(x1 + x2 > 0, "a", "b")
    stream = pd.DataFrame({"x1": x1, "x2": x2, "class": y})
    det = dfr_studd(
        teacher=ClaDtree("class", ["a", "b"]),
        student=ClaNb("class", ["a", "b"]),
        window_size=60,
        detector=dfr_page_hinkley(threshold=5.0),
    )
    det.fit(stream)
    assert det.labels_used >= 60
    assert "error" in det.drifter_output.columns

    # PROTON
    def _rows(m: int, center: list[float], p1: float) -> pd.DataFrame:
        e = rng.normal(0.0, 0.05, size=(m, 3)) + np.asarray(center)
        return pd.DataFrame({"e1": e[:, 0], "e2": e[:, 1], "e3": e[:, 2], "p1": p1, "p2": 1.0 - p1})

    p_stream = pd.concat(
        [_rows(20, [1, 0, 0], 0.9), _rows(20, [0, 1, 0], 0.1), _rows(10, [0, 0, 1], 0.9)],
        ignore_index=True,
    )
    proton = dfr_proton(embedding_cols=["e1", "e2", "e3"], prob_cols=["p1", "p2"], k_min=5, threshold=0.0)
    proton.fit(p_stream)
    assert bool(proton.drifter_output["calibrated"].iloc[-1]) is True
    assert proton.drifter_output["proto_score"].iloc[-1] > 0.5


def test_studd_seed_drives_teacher_and_student_fits():
    # With the default student (a copy of the teacher) and no random_state, the
    # seed must give the two random forests different draws, as R's .rng_state().
    rng = np.random.default_rng(1)
    n = 1200
    x = rng.standard_normal((n, 2))
    x[600:, 1] = -x[600:, 0] + rng.normal(0.0, 0.2, 600)
    y = np.where(x[:, 0] + x[:, 1] > 0, "a", "b")
    stream = pd.DataFrame({"x1": x[:, 0], "x2": x[:, 1], "class": y})

    def run(seed: int) -> pd.DataFrame:
        det = dfr_studd(ClaRf("class", ["a", "b"], ntree=10), window_size=200, seed=seed)
        return det.fit(stream).drifter_output

    out = run(1)
    assert out["error"].sum() > 0
    pd.testing.assert_frame_equal(out, run(1))


def test_studd_runs_inside_adp_retrain_with_batch_labels():
    # AdpRetrain passes only the features to its drifter; dfr_studd.drifter_input
    # appends the batch labels so the teacher can be trained and retrained.
    from pydaltoolbox import ClaKnn, ClaSvm, MinMax

    from dalheimdall import AdpRetrain, NrmMemory, StreamPrediction

    rng = np.random.default_rng(3)
    n = 500
    x1 = np.r_[rng.normal(0.0, 1.0, 250), rng.normal(15.0, 1.0, 250)]
    x2 = rng.normal(0.0, 1.0, n)
    y = np.where(x2 > 0, "True", "False")
    df = pd.DataFrame({"x1": x1, "x2": x2, "target": y})
    levels = ["False", "True"]
    det = dfr_studd(
        ClaSvm("target", levels),
        student=ClaKnn("target", levels, k=5),
        detector=dfr_page_hinkley(min_instances=10, delta=0.001, threshold=4),
        window_size=100,
        seed=1,
    )
    ctx = {"features": df[["x1", "x2"]].head(3), "y": df[["target"]].head(3)}
    assert list(det.drifter_input(ctx)["value"]["target"]) == list(y[:3])

    wf = AdpRetrain(ClaDtree("target", levels, random_state=1), det, norm_class=NrmMemory(norm_class=MinMax()))
    sim = StreamPrediction(wf, features=["x1", "x2"], target="target", batch_size=50).fit(df)
    assert wf.drift_method.labels_used >= 100
    assert sim.drifts and min(sim.drifts) >= 6


def test_ensemble_vote_and_dfr_fedd():
    dets = np.zeros((100, 3), dtype=bool)
    dets[40, 0] = True
    dets[43, 1] = True
    dets[47, 2] = True
    crisp, _ = ensemble_vote(dets, voting="majority", tolerance=0)
    fuzzy, _ = ensemble_vote(dets, voting="majority", tolerance=10)
    assert not crisp.any()
    assert fuzzy.any()

    rng = np.random.default_rng(5)
    df = pd.DataFrame({"serie": np.concatenate([rng.normal(0.0, 1.0, 200), rng.normal(5.0, 1.0, 200)])})
    ens = dfr_fedd(
        {"ph": dfr_page_hinkley(threshold=15.0), "adwin": dfr_adwin(delta=1e-3)},
        voting="efer",
        tolerance=20,
    )
    ens.fit(df)
    assert ens.drifted is True
    assert len(ens.events) >= 1


def test_benchmark_generators():
    src = benchmark.dsg_sea(seed=1, test_size=100, n_perm=50, init_size=200, n_clusters=6)
    stream = benchmark.dsg_stream(src, "-v-r", batch_size=50)
    assert len(stream["data"]) == 200
    assert list(stream["segments"]["type"]) == ["-", "v", "-", "r"]

    sine = benchmark.dsg_sine(seed=2, test_size=100, n_perm=50, init_size=200, n_clusters=6)
    sample = benchmark.dsg_take(sine, 20)
    assert len(sample["x"]) == 20 and len(sample["y"]) == 20

    mixed = benchmark.dsg_mixed(seed=3, test_size=100, n_perm=50, init_size=200, n_clusters=6)
    assert len(benchmark.dsg_take(mixed, 10)["x"]) == 10

    agrawal = benchmark.dsg_agrawal(seed=4, test_size=100, n_perm=50, init_size=200, n_clusters=6)
    assert len(benchmark.dsg_take(agrawal, 10)["x"]) == 10
