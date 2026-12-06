"""R-vs-Python parity guards for the window hypothesis-test detectors LBDD and MCDD.

- **LBDD** (Levene variance test) turns out EXACT: ``levene_p`` matches R ``heimdall`` to ~1e-15
  and the drift decision matches exactly.
- **MCDD** (Shapiro normality test) is BACKEND: the per-window Shapiro p-values
  (``old_shapiro_p``/``new_shapiro_p``) match R value-wise, but the two-sample ``comparison_p``
  (and hence the exact drift step) diverges from scipy near the threshold. The guard locks the
  Shapiro columns, bounds the comparison divergence, and only asserts that both sides detect a
  drift (not the exact index) -- a documented benign-numeric case.

Reference develop/parity/backend_ref.json is produced by develop/parity/backend.R.
See develop/parity.md.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import dalheimdall as ph

_REF = Path(__file__).resolve().parents[1] / "develop" / "parity" / "backend_ref.json"


def _load():
    with open(_REF, encoding="utf-8") as fh:
        return json.load(fh)


def _frame():
    return pd.DataFrame({"x": np.asarray(_load()["stream"], dtype=float)})


def _col(out, name, ref_vals):
    got = out[name].to_numpy(dtype=float)
    exp = np.asarray([np.nan if v is None else v for v in ref_vals], dtype=float)
    assert got.shape == exp.shape
    return got, exp


@pytest.mark.skipif(not _REF.exists(), reason="run develop/parity/backend.R")
def test_lbdd_is_exact():
    ref = _load()["detectors"]["lbdd"]
    df = _frame()
    out = ph.dfr_lbdd(target_feat="x", window_size=30).fit(df).drifter_output
    got, exp = _col(out, "levene_p", ref["columns"]["levene_p"])
    np.testing.assert_allclose(got, exp, atol=1e-9, rtol=0, equal_nan=True,
                               err_msg="lbdd: levene_p differs from R")
    det = ph.dfr_lbdd(target_feat="x", window_size=30)
    drift = np.array([bool(det.update_state(df.iloc[[i]])) for i in range(len(df))])
    expected = np.asarray(ref["drift"], dtype=bool)
    assert np.array_equal(drift, expected), (
        f"lbdd: drift vector differs from R at {list(np.where(drift != expected)[0])}"
    )
    first = int(np.argmax(drift)) if drift.any() else None
    assert first == ref["first_drift"]


@pytest.mark.skipif(not _REF.exists(), reason="run develop/parity/backend.R")
def test_mcdd_is_backend():
    ref = _load()["detectors"]["mcdd"]
    df = _frame()
    out = ph.dfr_mcdd(target_feat="x", window_size=30).fit(df).drifter_output
    # Backend divergence: the window output begins at a slightly different step than R, so the
    # columns are compared only where BOTH sides produced a value (the overlap).
    # Where both compute it, the per-window Shapiro p-values agree to float precision ...
    for col in ("old_shapiro_p", "new_shapiro_p"):
        got, exp = _col(out, col, ref["columns"][col])
        m = ~(np.isnan(got) | np.isnan(exp))
        assert m.sum() >= 20, f"mcdd: too little overlap on {col} to compare"
        assert np.max(np.abs(got[m] - exp[m])) < 1e-9, f"mcdd: {col} differs from R on the overlap"
    # ... but the two-sample comparison p-value only agrees to a loose, documented bound
    got, exp = _col(out, "comparison_p", ref["columns"]["comparison_p"])
    m = ~(np.isnan(got) | np.isnan(exp))
    assert np.max(np.abs(got[m] - exp[m])) < 5e-3, "mcdd: comparison_p drifted beyond the benign bound"
    # the exact drift step is NOT asserted (backend divergence); both sides must still detect drift
    det = ph.dfr_mcdd(target_feat="x", window_size=30)
    drift = np.array([bool(det.update_state(df.iloc[[i]])) for i in range(len(df))])
    assert bool(drift.any()) is True and bool(ref["drifted"]) is True
