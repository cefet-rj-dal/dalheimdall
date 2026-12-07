"""R-vs-Python parity guard for the incremental Kolmogorov-Smirnov detector (IKS).

``dfr_iks`` breaks ties with a seeded LCG, so with the SAME fixed seed on both sides the KS
statistic ``D`` and the drift decision are reproducible: the per-step ``D`` matches R
``heimdall`` VALUE-WISE (<= 1e-9, in fact exactly) and the per-step drift decision matches
EXACTLY. Reference develop/parity/sketch_ref.json is produced by develop/parity/sketch.R.
See develop/parity.md.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import dalheimdall as ph

_REF = Path(__file__).resolve().parents[1] / "develop" / "parity" / "sketch_ref.json"


def _load():
    with open(_REF, encoding="utf-8") as fh:
        return json.load(fh)


def _frame():
    return pd.DataFrame({"x": np.asarray(_load()["stream"], dtype=float)})


def _builder():
    return ph.dfr_iks(target_feat="x", window_size=40, seed=int(_load()["seed"]))


@pytest.mark.skipif(not _REF.exists(), reason="run develop/parity/sketch.R")
def test_iks_statistic_matches_r():
    ref = _load()["detectors"]["iks"]
    out = _builder().fit(_frame()).drifter_output
    num = out.select_dtypes("number")
    assert num.shape[1] == 1, f"iks: expected one numeric column, got {list(out.columns)}"
    got = num.to_numpy(dtype=float).ravel()
    expected = np.asarray(ref["value"], dtype=float)
    assert got.shape == expected.shape, f"iks: length {got.shape} != R {expected.shape}"
    np.testing.assert_allclose(got, expected, atol=1e-9, rtol=0, equal_nan=True,
                               err_msg="iks: KS statistic D differs from R")


@pytest.mark.skipif(not _REF.exists(), reason="run develop/parity/sketch.R")
def test_iks_drift_decision_matches_r():
    ref = _load()["detectors"]["iks"]
    df = _frame()
    det = _builder()
    drift = np.array([bool(det.update_state(df.iloc[[i]])) for i in range(len(df))])
    expected = np.asarray(ref["drift"], dtype=bool)
    assert np.array_equal(drift, expected), (
        f"iks: drift vector differs from R at indices {list(np.where(drift != expected)[0])}"
    )
    assert bool(drift.any()) == bool(ref["drifted"])
    first = int(np.argmax(drift)) if drift.any() else None
    assert first == ref["first_drift"], f"iks: first drift {first} != R {ref['first_drift']}"
