"""R-vs-Python parity guard for the deterministic univariate-window detectors.

ADWIN and PageHinkley are pure-arithmetic window statistics, so on the frozen numeric stream
the per-step output must match R ``heimdall`` VALUE-WISE (<= 1e-9) and the per-step drift
decision must match EXACTLY. Reference develop/parity/univariate_ref.json is produced by
develop/parity/univariate.R. See develop/parity.md.

LBDD (Levene p) and MCDD (Shapiro p) are benign-numeric (R vs scipy backends) and KSWIN is
stochastic (random window sample); those are covered in the rollout, not here.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import dalheimdall as ph

_REF = Path(__file__).resolve().parents[1] / "develop" / "parity" / "univariate_ref.json"


def _load():
    with open(_REF, encoding="utf-8") as fh:
        return json.load(fh)


# detector name -> fresh Python builder (mirrors develop/parity/univariate.R)
_BUILDERS = {
    "adwin": lambda: ph.dfr_adwin(target_feat="x"),
    "page_hinkley": lambda: ph.dfr_page_hinkley(target_feat="x"),
}


def _stream():
    return np.asarray(_load()["stream"], dtype=float)


@pytest.mark.skipif(not _REF.exists(), reason="run develop/parity/univariate.R")
@pytest.mark.parametrize("name", list(_BUILDERS))
def test_univariate_numeric_output_matches_r(name):
    ref = _load()["detectors"][name]
    df = pd.DataFrame({"x": _stream()})
    out = _BUILDERS[name]().fit(df).drifter_output
    num = out.select_dtypes("number")
    assert num.shape[1] == 1, f"{name}: expected one numeric column, got {list(out.columns)}"
    got = num.to_numpy(dtype=float).ravel()
    expected = np.asarray(ref["value"], dtype=float)
    assert got.shape == expected.shape, f"{name}: length {got.shape} != R {expected.shape}"
    np.testing.assert_allclose(got, expected, atol=1e-9, rtol=0, equal_nan=True,
                               err_msg=f"{name}: numeric drifter output differs from R")


@pytest.mark.skipif(not _REF.exists(), reason="run develop/parity/univariate.R")
@pytest.mark.parametrize("name", list(_BUILDERS))
def test_univariate_drift_decision_matches_r(name):
    ref = _load()["detectors"][name]
    det = _BUILDERS[name]()
    drift = np.array([bool(det.update_state(float(v))) for v in _stream()])
    expected = np.asarray(ref["drift"], dtype=bool)
    assert np.array_equal(drift, expected), (
        f"{name}: drift vector differs from R at indices "
        f"{list(np.where(drift != expected)[0])}"
    )
    assert bool(drift.any()) == bool(ref["drifted"])
    first = int(np.argmax(drift)) if drift.any() else None
    assert first == ref["first_drift"], f"{name}: first drift {first} != R {ref['first_drift']}"
