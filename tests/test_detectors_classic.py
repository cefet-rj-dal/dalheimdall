"""Tests for classic error-based, univariate, and multivariate drift detectors."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from pydaltoolbox import AutoencBaseEd

import dalheimdall as hd


def _error_stream_with_shift(n_clean: int = 200, n_err: int = 200) -> np.ndarray:
    rng = np.random.default_rng(7)
    s1 = (rng.random(n_clean) < 0.05).astype(int)
    s2 = (rng.random(n_err) < 0.65).astype(int)
    return np.concatenate([s1, s2])


@pytest.mark.parametrize(
    "detector_fn,expected_cols",
    [
        (lambda: hd.dfr_ddm(), ["miss_prob"]),
        (lambda: hd.dfr_eddm(min_num_errors=5), ["mean_distance"]),
        (lambda: hd.dfr_hddm(), ["estimation"]),
        (lambda: hd.dfr_ecdd(), ["Z"]),
        (lambda: hd.dfr_cusum(lambda_=15.0), ["g"]),
    ],
)
def test_error_based_detectors_detect_shift_and_reset(detector_fn, expected_cols):
    stream = _error_stream_with_shift(250, 250)
    det = detector_fn()
    det.fit(stream)
    assert det.drifted is True
    assert list(det.drifter_output.columns) == expected_cols
    assert len(det.drifter_output) == len(stream)

    det.reset_state()
    assert det.drifted is False
    assert det.drifter_output is None

    # Quiet on zero-error stationary stream
    det.fit(np.zeros(200, dtype=int))
    assert det.drifted is False


def test_adwin_detects_shift_and_quiet_on_stationary():
    rng = np.random.default_rng(1)
    stationary = rng.normal(0.0, 1.0, 500)
    det = hd.dfr_adwin(delta=2e-5)
    det.fit(stationary)
    assert det.drifted is False
    assert list(det.drifter_output.columns) == ["width"]

    shifted = np.concatenate([rng.normal(0.0, 1.0, 300), rng.normal(5.0, 1.0, 300)])
    det.reset_state().fit(shifted)
    assert det.drifted is True


def test_page_hinkley_directions():
    rng = np.random.default_rng(2)
    up_stream = np.concatenate([rng.normal(0.0, 0.5, 100), rng.normal(5.0, 0.5, 100)])
    down_stream = np.concatenate([rng.normal(5.0, 0.5, 100), rng.normal(0.0, 0.5, 100)])

    ph_up = hd.dfr_page_hinkley(direction="increase", threshold=20.0).fit(up_stream)
    assert ph_up.drifted is True
    assert list(ph_up.drifter_output.columns) == ["ph_statistic"]

    ph_up_on_down = hd.dfr_page_hinkley(direction="increase", threshold=20.0).fit(down_stream)
    assert ph_up_on_down.drifted is False

    ph_down = hd.dfr_page_hinkley(direction="decrease", threshold=20.0).fit(down_stream)
    assert ph_down.drifted is True

    ph_both = hd.dfr_page_hinkley(direction="both", threshold=20.0).fit(down_stream)
    assert ph_both.drifted is True


def test_kswin_detects_shift():
    rng = np.random.default_rng(3)
    shifted = np.concatenate([rng.normal(0.0, 1.0, 200), rng.normal(6.0, 1.0, 200)])
    det = hd.dfr_kswin(window_size=120, stat_size=40, alpha=1e-3, monitoring_step=5, seed=42)
    det.fit(shifted)
    assert det.drifted is True
    assert list(det.drifter_output.columns) == ["D", "p"]


def test_lbdd_detects_variance_shift_only():
    rng = np.random.default_rng(4)
    var_shift = np.concatenate([rng.normal(0.0, 1.0, 200), rng.normal(0.0, 8.0, 200)])
    det = hd.dfr_lbdd(window_size=120, alpha=0.001, monitoring_step=5)
    det.fit(var_shift)
    assert det.drifted is True
    assert list(det.drifter_output.columns) == ["levene_p"]


def test_mcdd_detects_mean_shift():
    rng = np.random.default_rng(5)
    mean_shift = np.concatenate([rng.normal(0.0, 1.0, 200), rng.normal(5.0, 1.0, 200)])
    det = hd.dfr_mcdd(window_size=120, alpha=1e-4, monitoring_step=5)
    det.fit(mean_shift)
    assert det.drifted is True
    assert list(det.drifter_output.columns) == ["old_shapiro_p", "new_shapiro_p", "comparison_p"]


def test_kldist_multivariate_shift():
    rng = np.random.default_rng(6)
    df1 = pd.DataFrame({"x1": rng.normal(0.0, 1.0, 100), "x2": rng.normal(0.0, 1.0, 100)})
    df2 = pd.DataFrame({"x1": rng.normal(4.0, 1.0, 100), "x2": rng.normal(4.0, 1.0, 100)})
    df = pd.concat([df1, df2], ignore_index=True)

    det = hd.dfr_kldist(window_size=100, threshold=0.12, monitoring_step=5)
    det.fit(df)
    assert det.drifted is True
    assert list(det.drifter_output.columns) == ["divergence"]


class _MeanAutoencEd(AutoencBaseEd):
    """Lightweight mean-reconstructing autoencoder for testing dfr_aedd without torch."""

    def __init__(self, input_size: int, encoding_size: int, **kwargs) -> None:
        super().__init__(input_size=input_size, encoding_size=encoding_size)
        self._mean: np.ndarray | None = None

    def fit(self, data, **kwargs):
        arr = np.asarray(data, dtype=float)
        self._mean = np.mean(arr, axis=0)
        return self

    def transform(self, data, **kwargs):
        arr = np.asarray(data, dtype=float)
        return np.tile(self._mean, (arr.shape[0], 1))


def test_aedd_with_custom_autoencoder():
    rng = np.random.default_rng(8)
    df1 = pd.DataFrame({"x1": rng.uniform(0.0, 0.2, 60), "x2": rng.uniform(0.0, 0.2, 60)})
    df2 = pd.DataFrame({"x1": rng.uniform(0.7, 1.0, 60), "x2": rng.uniform(0.7, 1.0, 60)})
    df = pd.concat([df1, df2], ignore_index=True)

    det = hd.dfr_aedd(
        encoding_size=1,
        ae_class=_MeanAutoencEd,
        ae_params={"error_function": "mae"},
        window_size=60,
        monitoring_step=10,
        criteria="mann_whitney",
        alpha=0.01,
    )
    det.fit(df)
    assert det.drifted is True
    assert list(det.drifter_output.columns) == ["x1", "x2"]
