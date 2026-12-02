"""Quality, mathematical parity, contract, and docstring audit guards."""
from __future__ import annotations

import inspect
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats as scipy_stats

import dalheimdall as ph
from dalheimdall import detectors as ph_detectors

FORBIDDEN_DOCSTRING_PHRASES = (
    "native implementation",
    "not a wrapper",
    "no external dependency",
    "zero external dependency",
)


def _all_detector_classes() -> list[type[ph.Drifter]]:
    classes = []
    for name in ph_detectors.__all__:
        obj = getattr(ph_detectors, name)
        if inspect.isclass(obj) and issubclass(obj, ph.Drifter):
            classes.append(obj)
    return classes


def test_public_exports_complete_and_unique():
    assert len(ph.__all__) == len(set(ph.__all__))
    for name in ph.__all__:
        assert hasattr(ph, name), f"Missing exported symbol: {name}"


def test_docstring_hygiene_no_forbidden_phrases():
    src_root = Path(__file__).resolve().parent.parent / "src" / "dalheimdall"
    py_files = sorted(src_root.rglob("*.py"))
    assert len(py_files) > 0
    for path in py_files:
        text = path.read_text(encoding="utf-8").lower()
        for phrase in FORBIDDEN_DOCSTRING_PHRASES:
            assert phrase not in text, f"Forbidden phrase {phrase!r} found in {path}"


def test_all_detector_classes_have_references_and_porting():
    det_classes = _all_detector_classes()
    assert len(det_classes) >= 30
    for cls in det_classes:
        doc = inspect.getdoc(cls) or ""
        assert "Parameters:" in doc, f"{cls.__name__} docstring missing 'Parameters:'"
        assert "References:" in doc, f"{cls.__name__} docstring missing 'References:'"
        assert "Porting:" in doc, f"{cls.__name__} docstring missing 'Porting:'"


def test_all_detector_helpers_benchmarks_and_workflows_have_citations():
    for name in ph_detectors.__all__:
        obj = getattr(ph_detectors, name)
        doc = inspect.getdoc(obj) or ""
        assert "Parameters:" in doc, f"{name} docstring missing 'Parameters:'"
        assert "References:" in doc, f"{name} docstring missing 'References:'"
        assert "Porting:" in doc, f"{name} docstring missing 'Porting:'"

    for name in ph.benchmark.__all__:
        obj = getattr(ph.benchmark, name)
        doc = inspect.getdoc(obj) or ""
        assert "Parameters:" in doc, f"{name} docstring missing 'Parameters:'"
        assert "References:" in doc, f"{name} docstring missing 'References:'"
        assert "Porting:" in doc, f"{name} docstring missing 'Porting:'"

    for cls in (ph.AdpRetrain, ph.AdpRecurrent):
        doc = inspect.getdoc(cls) or ""
        assert "Parameters:" in doc, f"{cls.__name__} docstring missing 'Parameters:'"
        assert "References:" in doc, f"{cls.__name__} docstring missing 'References:'"
        assert "Porting:" in doc, f"{cls.__name__} docstring missing 'Porting:'"


def test_rendered_examples_1to1_exist_and_have_citations():
    root = Path(__file__).resolve().parent.parent / "examples"
    det_files = sorted(p for p in (root / "detection").rglob("*.md") if p.name.casefold() != "readme.md")
    adp_files = sorted(p for p in (root / "online-prediction").rglob("*.md") if p.name.casefold() != "readme.md")
    cm_files = sorted(p for p in (root / "concept-management").rglob("*.md") if p.name.casefold() != "readme.md")
    assert len(det_files) == 33
    assert len(adp_files) == 28
    assert len(cm_files) == 1
    for md in det_files + adp_files + cm_files:
        text = md.read_text(encoding="utf-8")
        assert "**Reference:**" in text, f"Missing citation in {md.name}"


@pytest.mark.parametrize(
    "factory",
    [
        lambda: ph.DfrDdm(min_instances=15),
        lambda: ph.DfrEddm(min_instances=15),
        lambda: ph.DfrHddm(),
        lambda: ph.DfrEcdd(),
        lambda: ph.DfrCusum(lambda_=5.0),
        lambda: ph.DfrFastlr(tau=5.0),
    ],
)
def test_error_based_contract_and_reset(factory):
    rng = np.random.default_rng(1)
    stream = np.concatenate([(rng.random(60) < 0.05).astype(int), (rng.random(60) < 0.5).astype(int)])
    det = factory()
    assert det.drifted is False
    ret = det.fit(stream)
    assert ret is det
    assert det.drifter_output is not None
    assert len(det.drifter_output) == len(stream)
    det.reset_state()
    assert det.drifted is False
    assert det.drifter_output is None


@pytest.mark.parametrize(
    "factory",
    [
        lambda: ph.DfrAdwin(target_feat="x"),
        lambda: ph.DfrPageHinkley(target_feat="x"),
        lambda: ph.DfrKswin(target_feat="x", window_size=40, stat_size=15),
        lambda: ph.DfrLbdd(target_feat="x", window_size=30),
        lambda: ph.DfrMcdd(target_feat="x", window_size=30),
        lambda: ph.DfrPsi(target_feat="x", window_size=30),
        lambda: ph.DfrOnlinebcp(target_feat="x"),
        lambda: ph.DfrGreedyks(target_feat="x"),
        lambda: ph.DfrIks(target_feat="x", window_size=40),
        lambda: ph.DfrQts(target_feat="x", window_size=30),
    ],
)
def test_univariate_contract_and_reset(factory):
    rng = np.random.default_rng(2)
    df = pd.DataFrame({"x": np.concatenate([rng.normal(0.0, 1.0, 80), rng.normal(4.0, 1.0, 80)])})
    det = factory()
    assert det.drifted is False
    ret = det.fit(df)
    assert ret is det
    assert det.drifter_output is not None
    assert len(det.drifter_output) == len(df)
    det.reset_state()
    assert det.drifted is False
    assert det.drifter_output is None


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
