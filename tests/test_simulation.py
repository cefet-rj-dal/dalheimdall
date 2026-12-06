"""Tests for the stream simulators (StreamDetection, StreamPrediction)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pydaltoolbox as dal
import pytest

import dalheimdall as hd


def _op_df():
    """The shared online-prediction fixture used by every example."""
    rng = np.random.default_rng(42)
    x1 = rng.normal(0.0, 1.0, size=(120, 2))
    y1 = (x1[:, 0] > 0.0).astype(int)
    x2 = rng.normal(3.0, 1.0, size=(120, 2))
    y2 = (x2[:, 0] <= 3.0).astype(int)
    x = np.vstack([x1, x2])
    y = np.concatenate([y1, y2]).astype(str)
    return pd.DataFrame({"x1": x[:, 0], "x2": x[:, 1], "y": y})


def _make_retrain(drift):
    return hd.AdpRetrain(
        model=dal.ClaDtree("y", slevels=["0", "1"], random_state=42),
        drift_method=drift,
        warmup_size=40,
    )


def _manual_detection(detector, stream):
    """The hand-rolled loop the simulator replaces, for equivalence checks."""
    drifts = []
    for i, val in enumerate(stream):
        if detector.update_state(val):
            drifts.append(i)
            detector.reset_state()
    return drifts


def test_stream_detection_matches_manual_univariate():
    serie = hd.datasets.st_drift_examples(seed=1)["uv_virtual_drift"]["serie"].to_numpy()
    manual = _manual_detection(hd.dfr_adwin(target_feat="serie", delta=0.002), serie)

    sim = hd.StreamDetection(hd.dfr_adwin(target_feat="serie", delta=0.002)).fit(serie)

    assert sim.drifts == manual
    assert len(manual) > 0  # the fixture has known drift points


def test_stream_detection_matches_manual_error_based():
    rng = np.random.default_rng(1)
    errors = np.concatenate(
        [(rng.random(150) < 0.05).astype(int), (rng.random(150) < 0.40).astype(int)]
    )
    manual = _manual_detection(
        hd.dfr_ddm(min_instances=30, warning_level=2.0, out_control_level=3.0), errors
    )

    sim = hd.StreamDetection(
        hd.dfr_ddm(min_instances=30, warning_level=2.0, out_control_level=3.0)
    ).fit(errors)

    assert sim.drifts == manual


def test_stream_detection_events_frame():
    rng = np.random.default_rng(1)
    errors = np.concatenate(
        [(rng.random(150) < 0.05).astype(int), (rng.random(150) < 0.40).astype(int)]
    )
    sim = hd.StreamDetection(hd.dfr_ddm(min_instances=30)).fit(errors)

    assert list(sim.events.columns) == ["idx", "event", "type"]
    assert len(sim.events) == len(errors)
    # event / type are consistent and agree with drifts
    drift_rows = sim.events[sim.events["event"]]
    assert drift_rows["idx"].tolist() == sim.drifts
    assert (drift_rows["type"] == "drift").all()
    assert (sim.events[~sim.events["event"]]["type"] == "").all()


def test_stream_detection_accepts_series():
    serie = hd.datasets.st_drift_examples(seed=1)["uv_virtual_drift"]["serie"]
    from_series = hd.StreamDetection(hd.dfr_adwin(target_feat="serie")).fit(serie)
    from_array = hd.StreamDetection(hd.dfr_adwin(target_feat="serie")).fit(serie.to_numpy())
    assert from_series.drifts == from_array.drifts


def test_stream_detection_reset_on_drift_false_is_sticky():
    rng = np.random.default_rng(1)
    errors = np.concatenate(
        [(rng.random(150) < 0.05).astype(int), (rng.random(150) < 0.40).astype(int)]
    )
    sim = hd.StreamDetection(hd.dfr_ddm(min_instances=30), reset_on_drift=False).fit(errors)
    # Without reset, the detector stays drifted after its first alarm.
    assert sim.detector.drifted is True
    assert len(sim.drifts) >= 1


def test_stream_detection_empty_stream_raises():
    with pytest.raises(ValueError, match="at least one observation"):
        hd.StreamDetection(hd.dfr_adwin(target_feat="x")).fit(np.array([]))


def test_stream_detection_multivariate_rows():
    rng = np.random.default_rng(13)
    part1 = pd.DataFrame(rng.normal([2.0, 0.0, 0.0], 0.2, size=(60, 3)), columns=["x1", "x2", "x3"])
    part2 = pd.DataFrame(rng.normal([0.0, 2.0, 0.0], 0.2, size=(60, 3)), columns=["x1", "x2", "x3"])
    stream = pd.concat([part1, part2], ignore_index=True)

    sim = hd.StreamDetection(hd.dfr_cosine(n_reference=40, window_size=10, threshold=0.5)).fit(stream)

    assert len(sim.events) == len(stream)
    assert isinstance(sim.drifts, list)


def test_stream_prediction_matches_manual_drift_sequence():
    def manual(drift):
        df = _op_df()
        wf = _make_retrain(drift)
        out = []
        for start in range(0, len(df), 40):
            b = df.iloc[start : start + 40]
            wf.fit(b[["x1", "x2"]], b[["y"]])
            out.append(int(wf.drifted))
        return out

    for mk in (lambda: hd.dfr_ddm(min_instances=20), hd.dfr_passive, hd.dfr_inactive):
        expected = manual(mk())
        sim = hd.StreamPrediction(
            _make_retrain(mk()), features=["x1", "x2"], target="y", batch_size=40
        ).fit(_op_df())
        assert sim.results["drifted"].astype(int).tolist() == expected


def test_stream_prediction_summary_and_results():
    sim = hd.StreamPrediction(
        _make_retrain(hd.dfr_ddm(min_instances=20)),
        features=["x1", "x2"],
        target="y",
        batch_size=40,
    ).fit(_op_df())

    assert len(sim.results) == 6  # 240 rows / 40
    for col in ("batch", "tp", "fp", "tn", "fn", "drifted", "accuracy", "f1"):
        assert col in sim.results.columns
    # confusion counts per batch never exceed the batch size
    assert (sim.results[["tp", "fp", "tn", "fn"]].sum(axis=1) <= 40).all()
    assert set(sim.summary) == {"accuracy", "precision", "recall", "f1", "drifts", "elapsed"}
    assert 0.0 <= sim.summary["accuracy"] <= 1.0


def test_stream_prediction_metrics_false_skips_scoring():
    sim = hd.StreamPrediction(
        _make_retrain(hd.dfr_passive()),
        features=["x1", "x2"],
        target="y",
        batch_size=40,
        metrics=False,
    ).fit(_op_df())
    assert sim.summary is None
    assert (sim.results[["tp", "fp", "tn", "fn"]].to_numpy() == 0).all()
    # drift detection still runs
    assert sim.results["drifted"].astype(int).tolist() == [0, 1, 1, 1, 1, 1]


def test_stream_prediction_drops_trailing_partial_batch():
    df = _op_df().iloc[:230]  # 230 rows, batch_size 40 -> 5 full batches, 30 dropped
    sim = hd.StreamPrediction(
        _make_retrain(hd.dfr_inactive()), features=["x1", "x2"], target="y", batch_size=40
    ).fit(df)
    assert len(sim.results) == 5


def test_stream_prediction_too_few_rows_raises():
    with pytest.raises(ValueError, match="at least batch_size"):
        hd.StreamPrediction(
            _make_retrain(hd.dfr_inactive()), features=["x1", "x2"], target="y", batch_size=40
        ).fit(_op_df().iloc[:10])


def test_stream_prediction_recurrent_pool_matches_manual():
    def cm_df():
        rng = np.random.default_rng(99)
        x_a1 = rng.normal(0.0, 0.5, size=(80, 2))
        y_a1 = (x_a1[:, 0] > 0.0).astype(int)
        x_b = rng.normal(4.0, 0.5, size=(80, 2))
        y_b = (x_b[:, 0] <= 4.0).astype(int)
        x_a2 = rng.normal(0.0, 0.5, size=(80, 2))
        y_a2 = (x_a2[:, 0] > 0.0).astype(int)
        x = np.vstack([x_a1, x_b, x_a2])
        y = np.concatenate([y_a1, y_b, y_a2]).astype(str)
        return pd.DataFrame({"x1": x[:, 0], "x2": x[:, 1], "y": y})

    def mk():
        return hd.recurrent_ensemble(
            method=dal.ClaDtree("y", slevels=["0", "1"], random_state=42),
            train_size=40,
            numerical_cols=["x1", "x2"],
            detector=hd.dfr_adwin(target_feat="x1", delta=0.002),
            memory=hd.MemoryBasic(),
            warmup_size=40,
        )

    df = cm_df()
    wf = mk()
    for start in range(0, len(df), 20):
        b = df.iloc[start : start + 20]
        wf.fit(b[["x1", "x2"]], b[["y"]])
    manual = sum(1 for c in wf.model_manager.concept_storage if c.qty > 0)

    sim = hd.StreamPrediction(
        mk(), features=["x1", "x2"], target="y", batch_size=20, metrics=False
    ).fit(cm_df())
    sim_stored = sum(1 for c in sim.workflow.model_manager.concept_storage if c.qty > 0)
    assert sim_stored == manual
