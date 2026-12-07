"""Tests for Cycle 3 neural and deep change-point drift detectors."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import dalheimdall as ph


def _make_shift_sequences(n: int = 8, length: int = 30, dim: int = 2, seed: int = 42):
    rng = np.random.default_rng(seed)
    x = np.zeros((n, length, dim), dtype=float)
    y = np.zeros((n, length), dtype=float)
    cp = length // 2
    for i in range(n):
        x[i, :cp] = rng.normal(0.0, 0.3, size=(cp, dim))
        x[i, cp:] = rng.normal(3.0, 0.3, size=(length - cp, dim))
        y[i, cp:] = 1.0
    return x, y


def test_dfr_padd_detects_shift():
    rng = np.random.default_rng(10)
    base = pd.DataFrame(rng.normal(0.0, 0.4, size=(40, 2)), columns=["x1", "x2"])
    shifted = pd.DataFrame(rng.normal(4.0, 0.4, size=(40, 2)), columns=["x1", "x2"])
    stream = pd.concat([base, shifted], ignore_index=True)

    det = ph.dfr_padd(
        chunk_size=20,
        alpha=0.05,
        threshold=0.17,
        outputs=10,
        replications=15,
        sample_size=15,
        hidden=8,
        seed=10,
    )
    det.fit(stream)
    assert det.drifter_output is not None
    assert len(det.drifter_output) == len(stream)
    assert det.drifted is True


def test_dfr_mcd_detects_shift():
    rng = np.random.default_rng(11)
    base = pd.DataFrame(rng.normal(0.0, 0.4, size=(40, 2)), columns=["x1", "x2"])
    shifted = pd.DataFrame(rng.normal(6.0, 0.4, size=(40, 2)), columns=["x1", "x2"])
    stream = pd.concat([base, shifted], ignore_index=True)

    det = ph.dfr_mcd(
        window_size=40,
        n_sub=4,
        m=5,
        k=4,
        hidden_size=16,
        output_size=8,
        epochs=2,
        percentile=0.80,
        seed=11,
    )
    det.fit(stream)
    assert det.drifter_output is not None
    assert len(det.drifter_output) == len(stream)
    assert det.drifted is True


def test_indid_train_predict_and_detector():
    x_train, y_train = _make_shift_sequences(n=10, length=24, dim=2, seed=21)
    model = ph.indid(x_train, y_train, hidden_size=8, epochs=15, learning_rate=0.05, loss="indid", seed=21)
    probs = ph.indid_predict(model, x_train)
    assert probs.shape == (10, 24)
    assert np.all((probs >= 0.0) & (probs <= 1.0))
    # Post-change probability should be higher than pre-change probability on average
    assert float(probs[:, 14:].mean()) > float(probs[:, :10].mean())

    det = ph.dfr_indid(model, threshold=0.5)
    det.fit(pd.DataFrame(x_train[0], columns=["x1", "x2"]))
    assert det.drifter_output is not None
    assert len(det.drifter_output) == 24
    assert "probability" in det.drifter_output.columns


def test_indid_reference_is_recollected_after_each_drift():
    x_train, y_train = _make_shift_sequences(n=10, length=24, dim=2, seed=21)
    model = ph.indid(x_train, y_train, hidden_size=8, epochs=5, learning_rate=0.05, seed=21)
    # threshold=0 makes every scored observation a drift, exposing the reset cycle:
    # 5 reference rows (not scored), 1 scored row (drift), 5 new reference rows, ...
    det = ph.dfr_indid(model, threshold=0.0, reference_size=5)
    det.fit(pd.DataFrame(np.random.default_rng(1).standard_normal((18, 2)), columns=["x1", "x2"]))
    scored = det.drifter_output["probability"].notna().to_numpy()
    assert np.flatnonzero(scored).tolist() == [5, 11, 17]

    with pytest.raises(ValueError):
        ph.dfr_indid(model, reference_size=0)


def test_wwaggr_reference_is_recollected_after_each_drift():
    x_train, y_train = _make_shift_sequences(n=6, length=20, dim=2, seed=44)
    ens = ph.cpd_ensemble_fit(x_train, y_train, model="bce", n_models=2, epochs=3, hidden_size=4, seed=44)
    det = ph.dfr_wwaggr(ens, threshold=-1.0, window_size=1, reference_size=4)
    det.fit(pd.DataFrame(np.random.default_rng(2).standard_normal((15, 2)), columns=["x1", "x2"]))
    drifts = np.flatnonzero(det.drifter_output["drift"].to_numpy() == 1.0).tolist()
    assert drifts[0] >= 4  # nothing is scored while the first reference is collected
    assert all(b - a >= 5 for a, b in zip(drifts, drifts[1:]))  # each drift restarts the reference


def test_tscp2_ts2vec_calibrate_and_wwaggr():
    x_train, y_train = _make_shift_sequences(n=6, length=32, dim=2, seed=33)

    m_tscp2 = ph.tscp2(x_train, window=4, step=1, hidden=8, seed=33)
    m_ts2vec = ph.ts2vec(x_train, window=4, step=1, hidden=8, seed=34)
    ens = ph.cpd_ensemble([m_tscp2, m_ts2vec])

    sc = ph.cpd_scores(ens, x_train)
    assert sc.shape == (2, 6, 32)

    cal_beta = ph.cpd_calibrate(ens, x_train, y_train, method="beta")
    cal_temp = ph.cpd_calibrate(ens, x_train, y_train, method="temperature")
    sc_beta = ph.cpd_scores(cal_beta, x_train)
    sc_temp = ph.cpd_scores(cal_temp, x_train)
    assert sc_beta.shape == sc.shape
    assert sc_temp.shape == sc.shape

    for method in ("wasserstein", "mmd", "mean", "median", "quantile"):
        agg = ph.wwaggr(sc, method=method, window_size=3)
        assert agg.shape == (6, 32)

    det = ph.dfr_wwaggr(ens, threshold=0.05, method="wasserstein", window_size=3)
    det.fit(pd.DataFrame(x_train[0], columns=["x1", "x2"]))
    assert det.drifter_output is not None
    assert len(det.drifter_output) == 32
    assert set(det.drifter_output.columns) >= {"score", "drift"}


def test_cpd_ensemble_fit_supervised_and_unsupervised():
    x_train, y_train = _make_shift_sequences(n=6, length=20, dim=1, seed=44)
    ens_bce = ph.cpd_ensemble_fit(x_train, y_train, model="bce", n_models=2, epochs=3, hidden_size=4, seed=44)
    assert ens_bce["type"] == "cpd_ensemble"
    assert len(ens_bce["members"]) == 2

    ens_rep = ph.cpd_ensemble_fit(x_train, model="tscp2", n_models=2, window=4, hidden=6, seed=45)
    assert ens_rep["type"] == "cpd_ensemble"
    assert len(ens_rep["members"]) == 2
