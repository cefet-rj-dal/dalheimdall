"""Tests for Cycle 1 statistical and sketch drift detectors."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import stats as scipy_stats

from dalheimdall.detectors import (
    IKS,
    GreedyKS,
    cosine_score,
    dfr_cosine,
    dfr_eikmeans,
    dfr_fastlr,
    dfr_greedyks,
    dfr_iks,
    dfr_mmqt,
    dfr_onlinebcp,
    dfr_psi,
    eikmeans,
    eikmeans_test,
    fastlr_split,
    iks_ca,
    ks_sf,
    mmqt,
    mmqt_test,
    online_bcp,
    psi,
)


def test_psi_and_dfr_psi():
    rng = np.random.default_rng(1)
    base = rng.normal(610.0, 50.0, 2000)
    shifted = rng.normal(700.0, 50.0, 500)
    res = psi(base, shifted, bins=10)
    assert res["summary"]["psi"].iloc[0] > 0.25
    assert res["summary"]["level"].iloc[0] == "significant"

    stream = pd.DataFrame({"x": np.concatenate([base[:500], rng.normal(610.0, 50.0, 200), shifted[:200]])})
    det = dfr_psi(n_reference=500, window_size=200, threshold=0.25)
    det.fit(stream)
    assert det.drifted is True
    assert "psi_x" in det.drifter_output.columns


def test_cosine_score_and_dfr_cosine():
    rng = np.random.default_rng(2)
    ref = rng.normal(2.0, 0.5, size=(200, 10))
    near = rng.normal(2.0, 0.5, size=(20, 10))
    far = rng.normal(-2.0, 0.5, size=(20, 10))
    assert float(np.mean(cosine_score(ref, near))) > 0.8
    assert float(np.mean(cosine_score(ref, far))) < -0.5

    stream = pd.DataFrame(np.vstack([near, far]))
    det = dfr_cosine(reference=ref, window_size=10, threshold=0.5)
    det.fit(stream)
    assert det.drifted is True
    assert list(det.drifter_output.columns) == ["score", "window_score"]


def test_eikmeans_and_dfr_eikmeans():
    rng = np.random.default_rng(3)
    train = np.vstack([rng.normal(0.0, 1.0, (250, 2)), rng.normal(5.0, 1.0, (250, 2))])
    model = eikmeans(train, n_test=100, k=10, min_points=20)
    same = np.vstack([rng.normal(0.0, 1.0, (50, 2)), rng.normal(5.0, 1.0, (50, 2))])
    moved = np.vstack([rng.normal(0.0, 1.0, (50, 2)), rng.normal(7.0, 1.0, (50, 2))])
    assert bool(eikmeans_test(model, same)["drift"].iloc[0]) is False
    assert bool(eikmeans_test(model, moved)["drift"].iloc[0]) is True

    stream = pd.DataFrame(np.vstack([train, same, moved]), columns=["x1", "x2"])
    det = dfr_eikmeans(n_train=500, window_size=100, k=10, min_points=20)
    det.fit(stream)
    assert det.drifted is True


def test_mmqt_and_dfr_mmqt():
    rng = np.random.default_rng(4)
    batches_train = [rng.normal(0.0, 1.0, (32, 2)) for _ in range(10)] + [
        rng.normal(5.0, 1.0, (32, 2)) for _ in range(10)
    ]
    model = mmqt(batches_train, bins=8, n_modalities=2, n_sim=500, seed=1)
    assert model["n_modalities"] == 2
    res = mmqt_test(model, [rng.normal(0.0, 1.0, (32, 2)), rng.normal(2.5, 1.0, (32, 2))])
    assert bool(res["drift"].iloc[1]) is True

    stream = pd.DataFrame(np.vstack([*batches_train, rng.normal(2.5, 1.0, (32, 2))]), columns=["a", "b"])
    det = dfr_mmqt(nu=32, n_train_batches=20, bins=8, n_modalities=2, n_sim=500, seed=1)
    det.fit(stream)
    assert det.drifted is True


def test_online_bcp_and_dfr_onlinebcp():
    rng = np.random.default_rng(5)
    x = np.concatenate([rng.normal(0.0, 1.0, 60), rng.normal(4.0, 1.0, 60)])
    res = online_bcp(x, theta=0.95, threshold=0.7)
    assert len(res["changepoints"]) >= 1

    det = dfr_onlinebcp(theta=0.95, threshold=0.7, max_run=80)
    det.fit(x)
    assert det.drifted is True
    assert list(det.drifter_output.columns) == ["max_prob", "location"]


def test_fastlr_split_and_dfr_fastlr():
    rng = np.random.default_rng(6)
    x = np.concatenate([rng.binomial(1, 0.15, 200), rng.binomial(1, 0.75, 200)])
    exact = fastlr_split(x, eps=0.0)
    approx = fastlr_split(x, eps=0.2)
    assert approx["score"] >= 0.8 * exact["score"] - 1e-12
    assert 180 <= exact["index"] <= 220

    det = dfr_fastlr(tau=6.0, eps=0.1)
    det.fit(x)
    assert det.drifted is True
    assert list(det.drifter_output.columns) == ["score", "change_point"]


def test_greedyks_and_dfr_greedyks():
    rng = np.random.default_rng(7)
    x = rng.normal(1.2, 1.0, 1000)
    sk = GreedyKS(lambda q: scipy_stats.norm.cdf(q, 1.0, 1.0), m=100).update(x)
    exact_d = float(scipy_stats.kstest(x, scipy_stats.norm(1.0, 1.0).cdf).statistic)
    assert abs(sk.statistic() - exact_d) < 0.02
    assert ks_sf(exact_d, len(x)) == pytest.approx(scipy_stats.kstwo.sf(exact_d, len(x)))

    stream = np.concatenate([rng.normal(0.0, 1.0, 200), rng.normal(1.5, 1.0, 300)])
    det = dfr_greedyks(cdf="norm", m=50, alpha=0.01, reference_size=150)
    det.fit(stream)
    assert det.drifted is True
    assert list(det.drifter_output.columns) == ["D", "p_value", "drift"]


def test_iks_and_dfr_iks():
    rng = np.random.default_rng(8)
    a = rng.normal(0.0, 1.0, 100)
    b = rng.normal(0.8, 1.0, 100)
    sk = IKS(seed=1)
    for v in a:
        sk.add(float(v), 0)
    for v in b:
        sk.add(float(v), 1)
    exact_d = float(scipy_stats.ks_2samp(a, b).statistic)
    assert sk.statistic() == pytest.approx(exact_d, abs=1e-12)
    assert sk.test(ca=iks_ca(0.01)) is True

    df = pd.DataFrame({"a": np.concatenate([rng.normal(0.0, 1.0, 150), rng.normal(2.5, 1.0, 150)])})
    det = dfr_iks(window_size=60, alpha=0.001, seed=1)
    det.fit(df)
    assert det.drifted is True
    assert "D_a" in det.drifter_output.columns
