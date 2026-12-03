"""Mathematical-reference invariants for the detector primitives.

Split out of the former ``test_quality_detectors.py`` (parity M-E5): these guards check the
port against a *known-correct reference library* (scipy) or a brute-force computation. They are
a valuable EXTRA invariant but are NOT R↔Python parity (which lives in
``test_quality_<family>.py``); several of these primitives also back an R-parity guard
(e.g. IKS -> ``test_quality_sketch.py``).
"""
from __future__ import annotations

import numpy as np
from scipy import stats as scipy_stats

import dalheimdall as ph


def test_iks_matches_scipy_ks_2samp_exact():
    rng = np.random.default_rng(101)
    a = rng.normal(0.0, 1.0, 60)
    b = rng.normal(1.2, 1.0, 60)
    iks = ph.IKS()
    for val in a:
        iks.add(float(val), group=0)
    for val in b:
        iks.add(float(val), group=1)
    expected = float(scipy_stats.ks_2samp(a, b).statistic)
    assert abs(iks.statistic() - expected) < 1e-12


def test_ks_sf_matches_scipy_kstwo():
    for n in (10, 25, 60):
        for d in (0.1, 0.25, 0.45):
            got = ph.ks_sf(d, n)
            expected = float(scipy_stats.kstwo.sf(d, n))
            assert abs(got - expected) < 1e-8


def test_cosine_score_matches_bruteforce():
    rng = np.random.default_rng(202)
    x = rng.normal(size=(12, 4))
    y = rng.normal(size=(10, 4))
    got = ph.cosine_score(x, y)
    xn = x / np.linalg.norm(x, axis=1, keepdims=True)
    yn = y / np.linalg.norm(y, axis=1, keepdims=True)
    expected = np.mean(yn @ xn.T, axis=1)
    assert np.allclose(got, expected, atol=1e-12)


def test_fastlr_split_approximation_bound():
    rng = np.random.default_rng(303)
    x = np.concatenate([(rng.random(50) < 0.1).astype(int), (rng.random(50) < 0.8).astype(int)])
    approx = ph.fastlr_split(x, eps=0.1)
    exact = ph.fastlr_split(x, eps=0.0)
    assert approx["score"] >= 0.9 * exact["score"] - 1e-9


def test_wwaggr_wasserstein_zero_on_constant_scores():
    scores = np.full((3, 1, 15), 0.25)
    agg = ph.wwaggr(scores, method="wasserstein", window_size=3)
    assert agg.shape == (1, 15)
    assert np.allclose(agg[0, 3:], 0.0)


def test_ensemble_vote_crisp_vs_fuzzy():
    # Two members trigger 2 steps apart; crisp majority misses, fuzzy catches
    m1 = np.zeros(20, dtype=bool)
    m2 = np.zeros(20, dtype=bool)
    m3 = np.zeros(20, dtype=bool)
    m1[10] = True
    m2[12] = True
    mat = np.column_stack([m1, m2, m3])

    crisp, _ = ph.ensemble_vote(mat, voting="majority", tolerance=0.0)
    fuzzy, _ = ph.ensemble_vote(mat, voting="majority", tolerance=5.0)
    assert not np.any(crisp)
    assert np.any(fuzzy)
