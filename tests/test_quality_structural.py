"""R-vs-Python parity guard for the structural DDE feature-drift detector (dfr_dde, js test).

``dfr_dde`` with the Jensen-Shannon test is deterministic, so on the frozen multivariate stream
the per-step ``drifting`` count matches R ``heimdall`` VALUE-WISE (<= 1e-9) and the per-step
drift decision matches EXACTLY. Reference develop/parity/structural_ref.json is produced by
develop/parity/structural.R. See develop/parity.md.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import dalheimdall as ph

_REF = Path(__file__).resolve().parents[1] / "develop" / "parity" / "structural_ref.json"


def _load():
    with open(_REF, encoding="utf-8") as fh:
        return json.load(fh)


def _frame():
    cols = _load()["stream"]
    return pd.DataFrame({k: np.asarray(v, dtype=float) for k, v in cols.items()})


def _builder():
    return ph.dfr_dde(target_feat=["a", "b"], window_size=30, seed=int(_load()["seed"]))


@pytest.mark.skipif(not _REF.exists(), reason="run develop/parity/structural.R")
def test_dde_numeric_columns_match_r():
    ref = _load()["detectors"]["dde"]
    out = _builder().fit(_frame()).drifter_output
    for col, expected in ref["columns"].items():
        assert col in out.columns, f"dde: missing column {col!r} (got {list(out.columns)})"
        got = out[col].to_numpy(dtype=float)
        exp = np.asarray([np.nan if v is None else v for v in expected], dtype=float)
        assert got.shape == exp.shape, f"dde[{col}]: length {got.shape} != R {exp.shape}"
        np.testing.assert_allclose(got, exp, atol=1e-9, rtol=0, equal_nan=True,
                                   err_msg=f"dde: column {col} differs from R")


@pytest.mark.skipif(not _REF.exists(), reason="run develop/parity/structural.R")
def test_dde_drift_decision_matches_r():
    ref = _load()["detectors"]["dde"]
    df = _frame()
    det = _builder()
    drift = np.array([bool(det.update_state(df.iloc[[i]])) for i in range(len(df))])
    expected = np.asarray(ref["drift"], dtype=bool)
    assert np.array_equal(drift, expected), (
        f"dde: drift vector differs from R at indices {list(np.where(drift != expected)[0])}"
    )
    assert bool(drift.any()) == bool(ref["drifted"])
    first = int(np.argmax(drift)) if drift.any() else None
    assert first == ref["first_drift"], f"dde: first drift {first} != R {ref['first_drift']}"
