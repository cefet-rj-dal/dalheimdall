"""R-vs-Python parity guard for the classic error-based detectors (DDM/EDDM/HDDM).

These detectors implement the same deterministic scikit-multiflow algorithms as the R
``heimdall`` package, so on the frozen 0/1 error stream the per-step numeric drifter
output must match R VALUE-WISE (<= 1e-9) and the per-step drift decision must match
EXACTLY. Reference develop/parity/error_based_ref.json is produced by
develop/parity/error_based.R (which drives update_state() to also capture the per-step
drift boolean that fit() does not retain). See develop/parity.md.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

import dalheimdall as ph

_REF = Path(__file__).resolve().parents[1] / "develop" / "parity" / "error_based_ref.json"


def _load():
    with open(_REF, encoding="utf-8") as fh:
        return json.load(fh)


# detector name -> fresh Python builder (mirrors develop/parity/error_based.R)
_BUILDERS = {
    "ddm": lambda: ph.dfr_ddm(min_instances=15),
    "eddm": lambda: ph.dfr_eddm(min_instances=15),
    "hddm": lambda: ph.dfr_hddm(),
    "ecdd": lambda: ph.dfr_ecdd(),
    "cusum": lambda: ph.dfr_cusum(),
}


def _stream():
    return np.asarray(_load()["stream"], dtype=int)


@pytest.mark.skipif(not _REF.exists(), reason="run develop/parity/error_based.R")
@pytest.mark.parametrize("name", list(_BUILDERS))
def test_error_based_numeric_output_matches_r(name):
    ref = _load()["detectors"][name]
    stream = _stream()
    out = _BUILDERS[name]().fit(stream).drifter_output
    num = out.select_dtypes("number")
    assert num.shape[1] == 1, f"{name}: expected one numeric column, got {list(out.columns)}"
    got = num.to_numpy(dtype=float).ravel()
    expected = np.asarray(ref["value"], dtype=float)
    assert got.shape == expected.shape, f"{name}: length {got.shape} != R {expected.shape}"
    np.testing.assert_allclose(got, expected, atol=1e-9, rtol=0, equal_nan=True,
                               err_msg=f"{name}: numeric drifter output differs from R")


@pytest.mark.skipif(not _REF.exists(), reason="run develop/parity/error_based.R")
@pytest.mark.parametrize("name", list(_BUILDERS))
def test_error_based_drift_decision_matches_r(name):
    ref = _load()["detectors"][name]
    stream = _stream()
    det = _BUILDERS[name]()
    drift = np.array([bool(det.update_state(int(v))) for v in stream])
    expected = np.asarray(ref["drift"], dtype=bool)
    assert np.array_equal(drift, expected), (
        f"{name}: drift vector differs from R at indices "
        f"{list(np.where(drift != expected)[0])}"
    )
    assert bool(drift.any()) == bool(ref["drifted"])
    first = int(np.argmax(drift)) if drift.any() else None
    assert first == ref["first_drift"], f"{name}: first drift {first} != R {ref['first_drift']}"
