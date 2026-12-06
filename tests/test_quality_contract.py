"""Contract and docstring-hygiene guards for the detectors.

Split out of the former ``test_quality_detectors.py`` (parity M-E5): this file holds the
non-numeric guards — public-export completeness, docstring hygiene / required sections, the
rendered-example 1:1 citations, and the fit/reset contract. The mathematical-reference checks
(vs scipy / brute force) live in ``test_quality_math.py``; the per-family R-parity guards live
in ``test_quality_<family>.py``.
"""
from __future__ import annotations

import inspect
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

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
    assert len(det_files) == 32
    assert len(adp_files) == 32
    assert len(cm_files) == 1
    for md in det_files + adp_files + cm_files:
        text = md.read_text(encoding="utf-8")
        assert "**Reference:**" in text, f"Missing citation in {md.name}"


@pytest.mark.parametrize(
    "factory",
    [
        lambda: ph.dfr_ddm(min_instances=15),
        lambda: ph.dfr_eddm(min_instances=15),
        lambda: ph.dfr_hddm(),
        lambda: ph.dfr_ecdd(),
        lambda: ph.dfr_cusum(lambda_=5.0),
        lambda: ph.dfr_fastlr(tau=5.0),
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
        lambda: ph.dfr_adwin(target_feat="x"),
        lambda: ph.dfr_page_hinkley(target_feat="x"),
        lambda: ph.dfr_kswin(target_feat="x", window_size=40, stat_size=15),
        lambda: ph.dfr_lbdd(target_feat="x", window_size=30),
        lambda: ph.dfr_mcdd(target_feat="x", window_size=30),
        lambda: ph.dfr_psi(target_feat="x", window_size=30),
        lambda: ph.dfr_onlinebcp(target_feat="x"),
        lambda: ph.dfr_greedyks(target_feat="x"),
        lambda: ph.dfr_iks(target_feat="x", window_size=40),
        lambda: ph.dfr_qts(target_feat="x", window_size=30),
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
