"""Tests for dalheimdall core contracts, metrics, transforms, norm, memory, and datasets."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from pydaltoolbox import MinMax, ZScore

import dalheimdall as hd


def test_version_and_datasets():
    assert isinstance(hd.__version__, str) and len(hd.__version__) > 0
    ex = hd.datasets.st_drift_examples(seed=1)
    expected_keys = {
        "uv_virtual_drift",
        "uv_vct_real_drift",
        "uv_vdp_real_drift",
        "mv_real_drift",
        "mv_vct_real_drift",
        "mv_vdp_real_drift",
        "uv_error_real_drift",
        "mv_recurrent_drift",
    }
    assert set(ex.keys()) == expected_keys
    for name, df in ex.items():
        assert len(df) == (900 if name == "mv_recurrent_drift" else 500)
    assert int(ex["uv_virtual_drift"]["event"].sum()) == 4
    assert int(ex["mv_real_drift"]["drift"].sum()) == 1
    err = ex["uv_error_real_drift"]
    assert set(err["error"].unique()) <= {0, 1}
    assert err["error"].iloc[250:].mean() > err["error"].iloc[:250].mean() + 0.2


def test_dummy_detectors_contract():
    inactive = hd.dfr_inactive()
    assert inactive.update_state(1.0) is False
    assert inactive.drifted is False
    inactive.fit([1, 2, 3, 4])
    assert inactive.drifted is False
    assert len(inactive.drifter_output) == 4

    passive = hd.dfr_passive()
    assert passive.update_state(1.0) is True
    assert passive.drifted is True
    passive.reset_state()
    assert passive.drifted is False
    passive.fit(pd.DataFrame({"a": [1, 2, 3]}))
    assert passive.drifted is True
    assert len(passive.drifter_output) == 3


def test_metrics_and_confusion_helpers():
    y_pred = [True, False, True, False]
    y_true = [True, True, True, False]

    assert hd.MtAccuracy().evaluate(y_pred, y_true) == pytest.approx(0.75)
    assert hd.MtPrecision().evaluate(y_pred, y_true) == pytest.approx(1.0)
    assert hd.MtRecall().evaluate(y_pred, y_true) == pytest.approx(2.0 / 3.0)
    assert hd.MtFscore(f=1.0).evaluate(y_pred, y_true) == pytest.approx(0.8)

    # All-wrong on positives -> 0.0 (not NaN); no positives at all -> NaN
    assert hd.MtFscore().evaluate([False, False], [True, True]) == pytest.approx(0.0)
    assert math.isnan(hd.MtFscore().evaluate([False, False], [False, False]))

    auc = hd.MtRocauc().evaluate([0.9, 0.2, 0.8, 0.1], [True, False, True, False])
    assert auc == pytest.approx(1.0)

    cm = hd.cm_metrics(tp=8, fp=2, tn=85, fn=5)
    assert cm["accuracy"] == pytest.approx(0.93)
    assert cm["precision"] == pytest.approx(0.8)
    assert cm["recall"] == pytest.approx(8.0 / 13.0)
    assert hd.f1_aggregate(tp=[8, 6], fp=[2, 3], fn=[5, 4]) == pytest.approx(28.0 / 42.0)


def test_one_hot_pipeline_and_nrm_memory():
    df = pd.DataFrame(
        {
            "num": [1.0, 2.0, 3.0, 4.0],
            "cat": ["a", "b", "a", "b"],
            "flag": [True, False, True, False],
        }
    )
    oh = hd.OneHot().fit(df)
    enc = oh.transform(df)
    assert list(enc.columns) == ["num", "cata", "catb", "flagFALSE", "flagTRUE"]
    assert enc["cata"].tolist() == [1.0, 0.0, 1.0, 0.0]

    # Unseen category -> zeros
    enc_new = oh.transform(pd.DataFrame({"num": [5.0], "cat": ["z"], "flag": [True]}))
    assert enc_new["cata"].iloc[0] == 0.0
    assert enc_new["catb"].iloc[0] == 0.0

    pipe = hd.TransPipeline([hd.OneHot(), ZScore()]).fit(df)
    out = pipe.transform(df)
    assert out.shape == enc.shape

    nrm = hd.NrmMemory(norm_class=MinMax(), max_size=3)
    nrm.fit(pd.DataFrame({"x": [0.0, 5.0]}))
    nrm.fit(pd.DataFrame({"x": [10.0, 20.0]}))
    assert len(nrm.data) == 3
    scaled = nrm.transform(pd.DataFrame({"x": [5.0, 20.0]}))
    assert scaled["x"].iloc[0] == pytest.approx(0.0)
    assert scaled["x"].iloc[1] == pytest.approx(1.0)


def test_memory_managers():
    rng = np.random.default_rng(42)
    X = pd.DataFrame({"a": rng.normal(size=120), "b": rng.normal(size=120)})
    y = pd.DataFrame({"target": [True] * 20 + [False] * 100})

    basic = hd.MemoryBasic().fit(X, y)
    b = basic.memory_balance(X, y)
    assert len(b["X"]) == 120

    over = hd.MemoryOversampling()
    o = over.memory_balance(X, y)
    assert int((o["y"]["target"] == True).sum()) == int((o["y"]["target"] == False).sum())

    under = hd.MemoryUndersampling(min_per_class=10, seed=1)
    u = under.memory_balance(X, y)
    assert len(u["X"]) == 40
    assert int((u["y"]["target"] == True).sum()) == 20


def test_crisp_and_drift_step():
    rng = np.random.default_rng(1)
    series = np.concatenate([rng.normal(0.0, 1.0, 100), rng.normal(10.0, 1.0, 100)])
    df = pd.DataFrame({"serie": series})

    mc = hd.dfr_crisp(
        drifter_list={
            "ph": hd.dfr_page_hinkley(target_feat="serie"),
            "ph_fast": hd.dfr_page_hinkley(target_feat="serie", threshold=10.0),
        },
        combination="or",
    )
    mc.fit(df)
    assert mc.drifted is True
    assert list(mc.drifter_output.columns) == ["ph", "ph_fast"]
    assert mc.detections["ph_fast"] >= 1

    mc.reset_state()
    assert mc.drifted is False
    assert all(v == 0 for v in mc.detections.values())

    res = hd.drift_step(hd.dfr_page_hinkley(target_feat="serie"), {"features": df})
    assert res["drifted"] is True
    assert res["drift_method"].drifted is False  # reset after drift
    assert res["drifter_output"] is not None
