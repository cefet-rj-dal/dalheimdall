"""R-vs-Python parity guard for the deterministic multivariate detector KL-distance.

``dfr_kldist`` compares histogram distributions between a reference and a sliding window, a
deterministic computation, so on the frozen multivariate stream the per-step divergence must
match R ``heimdall`` VALUE-WISE (<= 1e-9) and the per-step drift decision must match EXACTLY.
Reference develop/parity/multivariate_ref.json is produced by develop/parity/multivariate.R.
See develop/parity.md.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import dalheimdall as ph

_REF = Path(__file__).resolve().parents[1] / "develop" / "parity" / "multivariate_ref.json"


def _load():
    with open(_REF, encoding="utf-8") as fh:
        return json.load(fh)


def _frame():
    cols = _load()["stream"]
    return pd.DataFrame({k: np.asarray(v, dtype=float) for k, v in cols.items()})


_BUILDERS = {
    "kldist": lambda: ph.dfr_kldist(window_size=30, breaks=20),
}


@pytest.mark.skipif(not _REF.exists(), reason="run develop/parity/multivariate.R")
@pytest.mark.parametrize("name", list(_BUILDERS))
def test_multivariate_numeric_output_matches_r(name):
    ref = _load()["detectors"][name]
    out = _BUILDERS[name]().fit(_frame()).drifter_output
    num = out.select_dtypes("number")
    assert num.shape[1] == 1, f"{name}: expected one numeric column, got {list(out.columns)}"
    got = num.to_numpy(dtype=float).ravel()
    expected = np.asarray(ref["value"], dtype=float)
    assert got.shape == expected.shape, f"{name}: length {got.shape} != R {expected.shape}"
    np.testing.assert_allclose(got, expected, atol=1e-9, rtol=0, equal_nan=True,
                               err_msg=f"{name}: divergence differs from R")


@pytest.mark.skipif(not _REF.exists(), reason="run develop/parity/multivariate.R")
@pytest.mark.parametrize("name", list(_BUILDERS))
def test_multivariate_drift_decision_matches_r(name):
    ref = _load()["detectors"][name]
    df = _frame()
    det = _BUILDERS[name]()
    drift = np.array([bool(det.update_state(df.iloc[[i]])) for i in range(len(df))])
    expected = np.asarray(ref["drift"], dtype=bool)
    assert np.array_equal(drift, expected), (
        f"{name}: drift vector differs from R at indices "
        f"{list(np.where(drift != expected)[0])}"
    )
    assert bool(drift.any()) == bool(ref["drifted"])
    first = int(np.argmax(drift)) if drift.any() else None
    assert first == ref["first_drift"], f"{name}: first drift {first} != R {ref['first_drift']}"
