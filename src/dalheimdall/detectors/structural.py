"""Structural and graphical multivariate drift detectors: QTS, DDE, and SPBN/LLR2.

Mirrors ``dfr_qts.R``, ``dfr_dde.R``, and ``dfr_llr2.R`` from the R ``heimdall``
package.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats
from scipy.spatial.distance import cdist

from ..base import MvDistBased
from ..utils import (
    check_number,
    check_positive_integer,
    check_probability,
    fit_row_stream,
    select_features,
    trim_window,
)
from .univariate import dfr_adwin

__all__ = [
    "dde_curve",
    "dde_feature_drift",
    "dde_score",
    "dfr_dde",
    "dfr_llr2",
    "dfr_qts",
    "spbn",
    "spbn_loglik",
]


# =============================================================================
# Quadtree Spatial Mapping — QTS (Ramos et al., 2024)
# =============================================================================


def _qts_cells(x: np.ndarray, height: int) -> list[str]:
    clean = np.where(np.isnan(x), 0.0, x)
    out: list[str] = []
    for level in range(1, height + 1):
        cells = 2 ** level
        idx = np.clip(np.ceil(clean * cells).astype(int) - 1, 0, cells - 1)
        out.append(" ".join(str(v) for v in idx))
    return out


def _qts_occupancy(keys: list[list[str]]) -> int:
    n = len(keys)
    if n <= 1:
        return n
    height = len(keys[0])
    parent = np.full(n, n, dtype=int)
    leaves = 0
    for level in range(height):
        col = [row[level] for row in keys]
        counts_map: dict[str, int] = {}
        for k in col:
            counts_map[k] = counts_map.get(k, 0) + 1
        count = np.array([counts_map[k] for k in col], dtype=int)
        split = parent >= 2
        if level < height - 1:
            leaves += int(np.sum(split & (count == 1)))
        else:
            leaves += len({col[i] for i in range(n) if split[i]})
        parent = count
    return leaves


def _qts_ewm(x: Sequence[float]) -> float:
    arr = np.asarray(x, dtype=float)
    n = arr.size
    alpha = 2.0 / (n + 1.0)
    weights = (1.0 - alpha) ** np.arange(n - 1, -1, -1)
    return float(np.sum(weights * arr) / np.sum(weights))


class dfr_qts(MvDistBased):
    """Quadtree Spatial Mapping (QTS) unsupervised multivariate drift detector.

    Maps the sliding window of observations onto a height-limited
    ``d``-dimensional quadtree and monitors its *occupancy* (the number of
    occupied leaf cells) as a univariate curve. Because it tracks only the
    distribution of input features without class labels, it targets **virtual
    concept drift**.

    Two strategies run in parallel once the initial reference window of
    ``reference_size`` occupancy values is populated:

    - **occupancy**: signals drift when the exponentially weighted moving
      average (span ``reference_size``) of recent occupancy leaves the
      Chebyshev-like band ``reference_mean +/- beta * reference_sd``. The
      reference statistics are refreshed ``reference_size`` observations later.
    - **derivative**: computes the sign of consecutive occupancy differences
      (``-1``, ``0``, or ``1``), splits the last ``reference_size`` signs into
      an old segment (``OD``) and a recent segment (``RD`` of length
      ``floor(recent * window_size)``), and signals drift according to
      ``derivative_rule``. While waiting ``window_size + reference_size``
      observations to refresh the reference, the occupancy strategy is paused.

    Parameters:
        target_feat: Feature column name(s) to monitor. ``None`` monitors all
            numeric columns.
        height: Height of the quadtree (number of halvings along each feature
            dimension).
        window_size: Size of the sliding observation window mapped onto the
            quadtree.
        reference_size: Number of occupancy values in the reference,
            summarized sliding, and derivative windows.
        recent: Fraction of ``window_size`` forming the recent derivative
            subwindow ``RD`` (must satisfy ``2 <= floor(recent * window_size)
            < reference_size``).
        alpha: Multiplier of the old-derivative standard deviation in the
            derivative strategy threshold.
        beta: Multiplier of the reference occupancy standard deviation in the
            occupancy strategy band.
        lower: Lower bound(s) for min-max scaling features into ``[0, 1]``
            (scalar or one value per monitored feature).
        upper: Upper bound(s) for min-max scaling features into ``[0, 1]``
            (scalar or one value per monitored feature).
        derivative_rule: Drift condition for the derivative strategy:
            ``"code"`` tests ``|mean(RD)| > mean(OD) + alpha * sd(OD)``;
            ``"paper"`` tests ``|mean(RD) - mean(OD)| > alpha * sd(OD)``.

    Attributes:
        drifted (bool): Whether at least one drift has been detected since the
            last reset.
        detections (pd.DataFrame): DataFrame recording each detected drift
            with columns ``observation`` (1-based index) and ``strategy``
            (``"occupancy"`` or ``"derivative"``).
        drifter_output (pd.DataFrame | None): Populated after ``fit()`` with
            per-observation columns ``occupancy``, ``occupancy_ewm``,
            ``reference_mean``, ``reference_sd``, ``derivative_recent``, and
            ``derivative_threshold``.

    References:
        Ramos, B. A., Castro, C. L., Coelho, T. A. and Angelov, P. P. (2024).
        Unsupervised drift detection using quadtree spatial mapping.
        *ESANN 2024 proceedings*, 467-472.

        Coelho, R., Torres, L. and Castro, C. (2023). Concept drift detection
        with quadtree-based spatial mapping of streaming data.
        *Information Sciences*, 625, 578-592. doi:10.1016/j.ins.2023.01.023.

    Porting:
        Mirrors ``dfr_qts.R`` (``dfr_qts``). Fidelity: exact.
    """

    def __init__(
        self,
        target_feat: str | Sequence[str] | None = None,
        height: int = 4,
        window_size: int = 500,
        reference_size: int = 1500,
        recent: float = 0.1,
        alpha: float = 1.0,
        beta: float = 3.0,
        lower: float | Sequence[float] = 0.0,
        upper: float | Sequence[float] = 1.0,
        derivative_rule: str = "code",
    ) -> None:
        super().__init__(target_feat=target_feat)
        self._height = check_positive_integer(height, "height", min_value=1)
        self._window_size = check_positive_integer(window_size, "window_size", min_value=2)
        self._reference_size = check_positive_integer(reference_size, "reference_size", min_value=2)
        self._alpha = check_number(alpha, "alpha", min_value=0.0)
        self._beta = check_number(beta, "beta", min_value=0.0)
        if isinstance(recent, bool) or not (0.0 < float(recent) < 1.0):
            raise ValueError("recent must be a single value between 0 and 1")
        self._recent = float(recent)
        self._recent_size = math.floor(self._recent * self._window_size)
        if self._recent_size < 2 or self._recent_size >= self._reference_size:
            raise ValueError("recent * window_size must be at least 2 and smaller than reference_size")
        self._lower = np.atleast_1d(np.asarray(lower, dtype=float))
        self._upper = np.atleast_1d(np.asarray(upper, dtype=float))
        if derivative_rule not in ("code", "paper"):
            raise ValueError(f"derivative_rule must be 'code' or 'paper', got '{derivative_rule}'")
        self._derivative_rule = derivative_rule
        self.detections: pd.DataFrame = pd.DataFrame(columns=["observation", "strategy"])
        self.reset_state()

    def _scale(self, row: np.ndarray) -> np.ndarray:
        lo = self._lower if self._lower.size > 1 else np.full(row.size, self._lower[0])
        hi = self._upper if self._upper.size > 1 else np.full(row.size, self._upper[0])
        if lo.size != row.size or hi.size != row.size:
            raise ValueError("lower and upper must have one value or one per monitored feature")
        span = hi - lo
        if np.any(span <= 0):
            raise ValueError("upper must be greater than lower")
        return (row - lo) / span

    def update_state(self, value: Any, **kwargs: Any) -> bool:
        state = self.state
        row = select_features(value, target_feat=self.target_feat)
        cols = list(row.keys())
        if state["features"] is None:
            if not cols:
                raise ValueError("dfr_qts: there are no numeric features to monitor")
            state["features"] = cols
        elif cols != state["features"]:
            raise ValueError("dfr_qts: the monitored features changed during the stream")

        arr = np.array([row[c] for c in state["features"]], dtype=float)
        if np.all(np.isnan(arr)):
            self.last_drifter_output = None
            return False

        cells = _qts_cells(self._scale(arr), self._height)
        if len(state["keys"]) < self._window_size:
            state["keys"].append(cells)
        else:
            state["keys"][state["position"]] = cells
            state["position"] = (state["position"] + 1) % self._window_size
        state["n"] += 1
        occ = _qts_occupancy(state["keys"])

        size = self._reference_size
        deriv = 0.0 if math.isnan(state["previous"]) else float(np.sign(occ - state["previous"]))
        state["previous"] = float(occ)
        state["occupancy"].append(float(occ))
        if len(state["occupancy"]) > size:
            state["occupancy"] = state["occupancy"][-size:]
        state["derivative"].append(deriv)
        if len(state["derivative"]) > size + 1:
            state["derivative"] = state["derivative"][-(size + 1) :]

        full = state["n"] >= self._window_size + size - 1
        if full and state["initial"]:
            occ_arr = np.asarray(state["occupancy"], dtype=float)
            state["reference_mean"] = float(np.mean(occ_arr))
            state["reference_sd"] = float(np.std(occ_arr, ddof=0))
            state["initial"] = False
        if full:
            occ_arr = np.asarray(state["occupancy"], dtype=float)
            state["window_ewm"] = _qts_ewm(occ_arr)
            state["window_mean"] = float(np.mean(occ_arr))
            state["window_sd"] = float(np.std(occ_arr, ddof=0))

        if len(state["derivative"]) > size:
            derivs = np.asarray(state["derivative"][-size:], dtype=float)
            rs = self._recent_size
            old = derivs[: size - rs + 1]
            state["derivative_recent"] = float(np.mean(derivs[-rs:]))
            if self._derivative_rule == "code":
                state["derivative_threshold"] = float(np.mean(old)) + self._alpha * float(np.std(old, ddof=0))
                deriv_stat = abs(state["derivative_recent"])
            else:
                state["derivative_threshold"] = self._alpha * float(np.std(old, ddof=0))
                deriv_stat = abs(state["derivative_recent"] - float(np.mean(old)))
        else:
            deriv_stat = 0.0

        strategy: str | None = None
        if not state["derivative_flag"] and deriv_stat > state["derivative_threshold"]:
            strategy = "derivative"
            state["derivative_flag"] = True
        if state["derivative_flag"]:
            if state["derivative_count"] < self._window_size + size:
                state["derivative_count"] += 1
            else:
                state["derivative_count"] = 0
                state["derivative_flag"] = False
                state["reference_mean"] = state["window_mean"]
                state["reference_sd"] = state["window_sd"]

        if not state["initial"]:
            state["smoothed"] = state["window_ewm"]
        bound = self._beta * state["reference_sd"]
        outside = (
            state["smoothed"] > state["reference_mean"] + bound
            or state["smoothed"] < state["reference_mean"] - bound
        )
        if outside and not state["derivative_flag"] and not state["occupancy_flag"]:
            strategy = "occupancy"
            state["occupancy_flag"] = True
        if state["occupancy_flag"]:
            if state["occupancy_count"] < size:
                state["occupancy_count"] += 1
            else:
                state["occupancy_count"] = 0
                state["occupancy_flag"] = False
                state["reference_mean"] = state["window_mean"]
                state["reference_sd"] = state["window_sd"]

        self.last_drifter_output = {
            "occupancy": float(occ),
            "occupancy_ewm": state["window_ewm"] if full else math.nan,
            "reference_mean": math.nan if state["initial"] else state["reference_mean"],
            "reference_sd": math.nan if state["initial"] else state["reference_sd"],
            "derivative_recent": state["derivative_recent"],
            "derivative_threshold": state["derivative_threshold"],
        }
        if strategy is None:
            return False
        new_row = pd.DataFrame([{"observation": state["n"], "strategy": strategy}])
        self.detections = (
            new_row
            if len(self.detections) == 0
            else pd.concat([self.detections, new_row], ignore_index=True)
        )
        self.drifted = True
        return True

    def fit(self, data: Any, prediction: Any = None, **kwargs: Any) -> dfr_qts:
        if not isinstance(data, pd.DataFrame):
            arr = np.asarray(data)
            data = pd.DataFrame({"V1": arr.ravel()}) if arr.ndim == 1 else pd.DataFrame(arr)
        return fit_row_stream(self, data)

    def reset_state(self) -> dfr_qts:
        self.drifted = False
        self.detections = pd.DataFrame(columns=["observation", "strategy"])
        self.state = {
            "features": None,
            "n": 0,
            "keys": [],
            "position": 0,
            "occupancy": [],
            "derivative": [],
            "previous": math.nan,
            "initial": True,
            "reference_mean": 0.0,
            "reference_sd": 0.0,
            "window_mean": 0.0,
            "window_sd": 0.0,
            "window_ewm": 0.0,
            "smoothed": 0.0,
            "derivative_recent": 0.0,
            "derivative_threshold": 0.0,
            "derivative_flag": False,
            "derivative_count": 0,
            "occupancy_flag": False,
            "occupancy_count": 0,
        }
        self.last_drifter_output = None
        self.drifter_output = None
        return self


# =============================================================================
# Domino Drift Effect — DDE (Szucs & Nemeth, 2025)
# =============================================================================


def _dde_correlation(data: Any) -> pd.DataFrame:
    df = data if isinstance(data, pd.DataFrame) else pd.DataFrame(data)
    if df.shape[1] < 2:
        raise ValueError("the data must have at least two features")
    corr = df.corr(method="pearson").fillna(0.0)
    # Copy before writing: under pandas copy-on-write the frame's array is read-only.
    values = corr.to_numpy(copy=True)
    np.fill_diagonal(values, 1.0)
    return pd.DataFrame(values, index=corr.index, columns=corr.columns)


def dde_curve(
    data: Any,
    drifting: Sequence[str] | Sequence[bool],
    thresholds: Sequence[float] | None = None,
) -> pd.DataFrame:
    """Compute the DDE probability and lift curves for a set of drifting features.

    Quantifies the *domino drift effect* across Pearson correlation thresholds
    ``z``. For each threshold ``z``, counts ``B(z)`` (feature pairs with
    ``|rho_ij| >= z``) and ``b(z)`` (pairs in which both features drift). With
    ``m`` total features and ``k`` drifting features, the DDE probability is
    ``r(z) = (m / k) * b(z) / B(z)`` and the lift is ``r(z) / ((k - 1) /
    (m - 1))``. An increasing lift curve indicates that drift concentrates
    among strongly correlated feature groups.

    Parameters:
        data: Reference-window DataFrame or 2D array with at least two numeric
            features used to estimate Pearson correlations.
        drifting: Sequence of drifting feature names or a boolean mask over
            the columns of ``data`` (at least two drifting features required).
        thresholds: Increasing correlation thresholds ``z`` in ``[0, 1]``.
            Defaults to ``0.0, 0.1, ..., 0.9``.

    Returns:
        DataFrame with one row per threshold and columns ``threshold``,
        ``pairs`` (``B(z)``), ``drifting_pairs`` (``b(z)``), ``probability``
        (``r(z)``, ``NaN`` when ``B(z) == 0``), and ``lift``.

    References:
        Szucs, G. and Nemeth, M. (2025). Domino drift effect approach for
        probability estimation of feature drift in high-dimensional data.
        *Knowledge and Information Systems*, 67, 4597-4621.
        doi:10.1007/s10115-025-02362-0.

    Porting:
        Mirrors ``dfr_dde.R`` (``dde_curve``). Fidelity: exact.
    """
    th = np.round(np.arange(0.0, 0.91, 0.1), 4) if thresholds is None else np.asarray(thresholds, dtype=float)
    corr = _dde_correlation(data)
    features = list(corr.columns)
    if len(drifting) == len(features) and all(isinstance(v, (bool, np.bool_)) for v in drifting):
        drift_mask = np.asarray(drifting, dtype=bool)
    else:
        unknown = [f for f in drifting if f not in features]
        if unknown:
            raise ValueError(f"drifting features are not in the data: {', '.join(map(str, unknown))}")
        drift_set = set(drifting)
        drift_mask = np.array([f in drift_set for f in features], dtype=bool)

    m = len(features)
    k = int(np.sum(drift_mask))
    if k < 2:
        raise ValueError("dde_curve needs at least two drifting features")

    iu = np.triu_indices(m, k=1)
    strength = np.abs(corr.to_numpy(dtype=float)[iu])
    both = np.outer(drift_mask, drift_mask)[iu]

    pairs = np.array([int(np.sum(strength >= z)) for z in th], dtype=float)
    d_pairs = np.array([int(np.sum(both & (strength >= z))) for z in th], dtype=float)
    prob = np.where(pairs > 0, (m / k) * d_pairs / np.where(pairs > 0, pairs, 1.0), np.nan)
    baseline = (k - 1.0) / (m - 1.0)
    return pd.DataFrame(
        {
            "threshold": th,
            "pairs": pairs,
            "drifting_pairs": d_pairs,
            "probability": prob,
            "lift": prob / baseline,
        }
    )


def dde_score(
    curve: pd.DataFrame,
    data: Any,
    drifting: Sequence[str],
    unmonitored: Sequence[str],
) -> dict[str, float]:
    """Predict drift scores for unmonitored features from drifting monitored ones.

    For each unmonitored feature ``f_i``, computes the mean over all drifting
    monitored features ``f_j`` of the DDE curve probability evaluated at
    ``|rho_ij|`` (taking the probability at the largest threshold not
    exceeding ``|rho_ij|``, carrying forward the previous threshold when a
    bin is empty, and clipping probabilities to ``[0, 1]``).

    Parameters:
        curve: DDE probability curve DataFrame as returned by ``dde_curve``.
        data: Reference-window DataFrame or 2D array used to compute Pearson
            correlations between monitored and unmonitored features.
        drifting: Names of the monitored features currently detected as
            drifting.
        unmonitored: Names of the unmonitored features to score.

    Returns:
        Dictionary mapping each unmonitored feature name to its predicted
        drift score in ``[0, 1]`` (``0.0`` when ``drifting`` is empty).

    References:
        Szucs, G. and Nemeth, M. (2025). Domino drift effect approach for
        probability estimation of feature drift in high-dimensional data.
        *Knowledge and Information Systems*, 67, 4597-4621.
        doi:10.1007/s10115-025-02362-0.

    Porting:
        Mirrors ``dfr_dde.R`` (``dde_score``). Fidelity: exact.
    """
    corr = _dde_correlation(data)
    features = set(corr.columns)
    unknown = [f for f in list(drifting) + list(unmonitored) if f not in features]
    if unknown:
        raise ValueError(f"features not in the data: {', '.join(unknown)}")
    if not drifting or not unmonitored:
        return {f: 0.0 for f in unmonitored}

    prob = curve["probability"].to_numpy(dtype=float).copy()
    for i in range(prob.size):
        if math.isnan(prob[i]):
            prob[i] = prob[i - 1] if i > 0 else 0.0
    prob = np.clip(prob, 0.0, 1.0)
    th = curve["threshold"].to_numpy(dtype=float)

    strength = np.abs(corr.loc[list(unmonitored), list(drifting)].to_numpy(dtype=float))
    levels = np.searchsorted(th, strength, side="right")
    vals = np.where(levels > 0, prob[np.maximum(levels - 1, 0)], 0.0)
    means = np.mean(vals, axis=1)
    return {feat: float(score) for feat, score in zip(unmonitored, means)}


def _dde_js_distance(x: np.ndarray, y: np.ndarray) -> float:
    vals = np.concatenate([x, y])
    bins = math.ceil(math.log2(vals.size)) + 1
    lo, hi = float(np.min(vals)), float(np.max(vals))
    if lo == hi:
        return 0.0
    edges = np.linspace(lo, hi, bins + 1)
    p = np.histogram(x, bins=edges)[0].astype(float) / x.size
    q = np.histogram(y, bins=edges)[0].astype(float) / y.size
    p[p == 0] = 1e-4
    q[q == 0] = 1e-4
    p /= float(np.sum(p))
    q /= float(np.sum(q))
    mix = 0.5 * (p + q)
    div = 0.5 * (float(np.sum(p * np.log(p / mix))) + float(np.sum(q * np.log(q / mix))))
    return math.sqrt(max(div, 0.0))


def dde_feature_drift(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    test: str = "js",
    threshold: float | None = None,
) -> pd.DataFrame:
    """Feature-wise univariate drift tests (JS, KS, or normalized Wasserstein).

    Compares each feature between a reference window and an analysis window
    using one of three univariate two-sample tests for **virtual concept
    drift**:

    - ``"js"``: Jensen-Shannon distance (natural log, Sturges histogram bins
      with ``1e-4`` smoothing); drifts when ``statistic >= threshold``
      (default ``0.1``).
    - ``"ks"``: two-sample Kolmogorov-Smirnov test p-value; drifts when
      ``statistic < threshold`` (default ``0.05``).
    - ``"wasserstein"``: 1-Wasserstein distance divided by
      ``max(std(reference), 0.001)``; drifts when ``statistic >= threshold``
      (default ``0.1``).

    Parameters:
        reference: Reference-window DataFrame or 2D array.
        current: Analysis-window DataFrame or 2D array with the same columns
            as ``reference``.
        test: Univariate test to apply (``"js"``, ``"ks"``, or
            ``"wasserstein"``).
        threshold: Optional decision threshold overriding the test default.

    Returns:
        DataFrame with one row per feature and columns ``feature``,
        ``statistic`` (distance or KS p-value), and ``drift`` (boolean).

    References:
        Szucs, G. and Nemeth, M. (2025). Domino drift effect approach for
        probability estimation of feature drift in high-dimensional data.
        *Knowledge and Information Systems*, 67, 4597-4621.
        doi:10.1007/s10115-025-02362-0.

    Porting:
        Mirrors ``dfr_dde.R`` (``dde_feature_drift``). Fidelity: exact.
    """
    if test not in ("js", "ks", "wasserstein"):
        raise ValueError(f"test must be 'js', 'ks', or 'wasserstein', got '{test}'")
    ref_df = reference if isinstance(reference, pd.DataFrame) else pd.DataFrame(reference)
    cur_df = current if isinstance(current, pd.DataFrame) else pd.DataFrame(current)
    if list(ref_df.columns) != list(cur_df.columns):
        raise ValueError("reference and current must have the same columns")
    th = {"js": 0.1, "ks": 0.05, "wasserstein": 0.1}[test] if threshold is None else check_number(threshold, "threshold", min_value=0.0)

    rows = []
    for feat in ref_df.columns:
        x = pd.to_numeric(ref_df[feat], errors="coerce").to_numpy(dtype=float)
        y = pd.to_numeric(cur_df[feat], errors="coerce").to_numpy(dtype=float)
        x = x[np.isfinite(x)]
        y = y[np.isfinite(y)]
        if x.size < 2 or y.size < 2:
            stat = math.nan
            drifted = False
        elif test == "js":
            stat = _dde_js_distance(x, y)
            drifted = stat >= th
        elif test == "ks":
            stat = float(scipy_stats.ks_2samp(x, y).pvalue)
            drifted = stat < th
        else:
            sd = max(float(np.std(x, ddof=0)), 0.001)
            stat = float(scipy_stats.wasserstein_distance(x, y) / sd)
            drifted = stat >= th
        rows.append({"feature": feat, "statistic": stat, "drift": bool(drifted)})
    return pd.DataFrame(rows)


class dfr_dde(MvDistBased):
    """Domino Drift Effect (DDE) high-dimensional feature drift detector.

    Monitors only a subset of features directly and estimates the drift
    probability of unmonitored features from their Pearson correlations with
    drifting monitored features. Because it detects distributional shifts in
    input features without requiring labels, it targets **virtual concept
    drift**.

    During initialization, every feature is monitored until the first
    confirmed drift with at least two drifting features establishes the DDE
    curve via ``dde_curve``. Thereafter, only ``monitored`` features are
    tested (with ``"js"``, ``"ks"``, ``"wasserstein"``, or per-feature
    ``"adwin"``). When any monitored feature signals drift, a confirmation
    window of ``confirmation_delay`` observations collects co-drifting
    features, optionally updates the averaged DDE curve, scores unmonitored
    features via ``dde_score``, and promotes the analysis window to the new
    reference window.

    Parameters:
        target_feat: Feature column name(s) to include. ``None`` uses all
            numeric columns.
        monitored: Explicit subset of feature names to monitor after
            initialization.
        n_monitored: Number of monitored features sampled randomly when
            ``monitored`` is ``None``. If both are ``None``, all features are
            monitored.
        test: Univariate detector applied to monitored features: ``"js"``,
            ``"ks"``, ``"wasserstein"``, or ``"adwin"``.
        threshold: Optional threshold passed to ``dde_feature_drift`` for
            window-based tests.
        window_size: Number of observations in both the reference and analysis
            windows.
        monitoring_step: Stride in observations between consecutive window
            tests.
        confirmation_delay: Observations between the first drift signal and
            confirmation. Defaults to ``window_size // 2``.
        thresholds: Correlation thresholds ``z`` for ``dde_curve``. Defaults
            to ``0.0, 0.1, ..., 0.9``.
        score_threshold: Score threshold above which an unmonitored feature is
            predicted to drift.
        update_curve: Whether to average new monitored-feature DDE curves into
            ``curve`` on subsequent drifts.
        delta: Confidence parameter for ``dfr_adwin`` when ``test="adwin"``.
        seed: Random seed for sampling ``n_monitored`` features.

    Attributes:
        drifted (bool): Whether at least one confirmed drift has occurred
            since the last reset.
        drifter_output (pd.DataFrame | None): Populated after ``fit()`` with
            column ``drifting`` (count of features signalling on tested steps).
        curve (pd.DataFrame | None): Current (averaged) DDE probability and
            lift curve.
        feature_drift (dict[str, float] | None): Per-feature drift decision
            (``0.0``/``1.0`` for monitored features) or predicted score (for
            unmonitored features) from the latest confirmed drift.
        predicted_drift (dict[str, bool] | None): Boolean drift flags per
            feature from the latest confirmed drift.
        detections (list[dict[str, Any]]): History of confirmed drifts with
            keys ``observation``, ``drifting``, ``scores``, and
            ``initialization``.

    References:
        Szucs, G. and Nemeth, M. (2025). Domino drift effect approach for
        probability estimation of feature drift in high-dimensional data.
        *Knowledge and Information Systems*, 67, 4597-4621.
        doi:10.1007/s10115-025-02362-0.

    Porting:
        Mirrors ``dfr_dde.R`` (``dfr_dde``). Fidelity: exact.
    """

    def __init__(
        self,
        target_feat: str | Sequence[str] | None = None,
        monitored: Sequence[str] | None = None,
        n_monitored: int | None = None,
        test: str = "js",
        threshold: float | None = None,
        window_size: int = 500,
        monitoring_step: int = 1,
        confirmation_delay: int | None = None,
        thresholds: Sequence[float] | None = None,
        score_threshold: float = 0.5,
        update_curve: bool = True,
        delta: float = 2e-5,
        seed: int | None = None,
    ) -> None:
        super().__init__(target_feat=target_feat)
        if test not in ("js", "ks", "wasserstein", "adwin"):
            raise ValueError(f"test must be 'js', 'ks', 'wasserstein', or 'adwin', got '{test}'")
        self._monitored_arg = list(monitored) if monitored is not None else None
        self._n_monitored = check_positive_integer(n_monitored, "n_monitored") if n_monitored is not None else None
        self._test = test
        self._threshold = threshold
        self._window_size = check_positive_integer(window_size, "window_size", min_value=2)
        self._monitoring_step = check_positive_integer(monitoring_step, "monitoring_step", min_value=1)
        self._confirmation_delay = (
            self._window_size // 2
            if confirmation_delay is None
            else int(check_number(confirmation_delay, "confirmation_delay", min_value=0.0))
        )
        self._thresholds = np.round(np.arange(0.0, 0.91, 0.1), 4) if thresholds is None else np.asarray(thresholds, dtype=float)
        self._score_threshold = check_probability(score_threshold, "score_threshold")
        self._update_curve = bool(update_curve)
        self._delta = check_probability(delta, "delta")
        self._rng = np.random.default_rng(seed)
        self.curve: pd.DataFrame | None = None
        self.feature_drift: dict[str, float] | None = None
        self.predicted_drift: dict[str, bool] | None = None
        self.detections: list[dict[str, Any]] = []
        self.reset_state()

    def _start(self, features: list[str]) -> None:
        if len(features) < 2:
            raise ValueError("dfr_dde needs at least two features")
        self.state["features"] = features
        if self._monitored_arg is not None:
            unknown = [f for f in self._monitored_arg if f not in features]
            if unknown:
                raise ValueError(f"monitored features are not in the data: {', '.join(unknown)}")
            self.state["monitored"] = [f for f in features if f in self._monitored_arg]
        elif self._n_monitored is not None:
            if self._n_monitored > len(features):
                raise ValueError("n_monitored is larger than the number of features")
            chosen = set(self._rng.choice(features, size=self._n_monitored, replace=False).tolist())
            self.state["monitored"] = [f for f in features if f in chosen]
        else:
            self.state["monitored"] = list(features)
        if self._test == "adwin":
            self.state["adwin"] = {f: dfr_adwin(delta=self._delta) for f in features}

    @staticmethod
    def _average_curves(curves: list[pd.DataFrame]) -> pd.DataFrame | None:
        if not curves:
            return None
        if len(curves) == 1:
            return curves[0]
        base = curves[0].copy()
        probs = np.column_stack([c["probability"].to_numpy(dtype=float) for c in curves])
        lifts = np.column_stack([c["lift"].to_numpy(dtype=float) for c in curves])
        base["pairs"] = np.sum(np.column_stack([c["pairs"].to_numpy(dtype=float) for c in curves]), axis=1)
        base["drifting_pairs"] = np.sum(
            np.column_stack([c["drifting_pairs"].to_numpy(dtype=float) for c in curves]), axis=1
        )
        with np.errstate(all="ignore"):
            base["probability"] = np.nanmean(probs, axis=1)
            base["lift"] = np.nanmean(lifts, axis=1)
        return base

    def update_state(self, value: Any, **kwargs: Any) -> bool:
        state = self.state
        row = select_features(value, target_feat=self.target_feat)
        self.last_drifter_output = {"drifting": math.nan}
        cols = list(row.keys())
        if state["features"] is None:
            self._start(cols)
        elif cols != state["features"]:
            raise ValueError("dfr_dde: the features changed during the stream")

        state["n"] += 1
        w = self._window_size
        row_df = pd.DataFrame([[row[c] for c in state["features"]]], columns=state["features"])
        buf = row_df if state["buffer"] is None else pd.concat([state["buffer"], row_df], ignore_index=True)
        state["buffer"] = trim_window(buf, 2 * w, "sliding")

        initializing = len(state["curves"]) == 0
        checked = state["features"] if initializing else state["monitored"]
        pending = state["pending"] is not None
        full = len(state["buffer"]) == 2 * w

        drifting: list[str] = []
        if self._test == "adwin":
            for feat in checked:
                if math.isnan(row[feat]):
                    continue
                if state["adwin"][feat].update_state(row[feat]):
                    drifting.append(feat)
            self.last_drifter_output = {"drifting": float(len(drifting))}
        elif full and (
            (state["n"] % self._monitoring_step) == 0
            or (pending and (state["n"] - state["pending"]["at"]) >= self._confirmation_delay)
        ):
            tested = dde_feature_drift(
                state["buffer"].iloc[:w][checked],
                state["buffer"].iloc[w : 2 * w][checked],
                test=self._test,
                threshold=self._threshold,
            )
            drifting = tested.loc[tested["drift"], "feature"].tolist()
            self.last_drifter_output = {"drifting": float(len(drifting))}

        if not pending:
            if not drifting:
                return False
            ref_len = max(2, len(state["buffer"]) - w)
            state["pending"] = {
                "at": state["n"],
                "drifting": list(drifting),
                "reference": state["buffer"].iloc[:ref_len].copy(),
            }
        elif self._test == "adwin":
            state["pending"]["drifting"] = list(dict.fromkeys(state["pending"]["drifting"] + drifting))

        if (state["n"] - state["pending"]["at"]) < self._confirmation_delay:
            return False

        if self._test != "adwin":
            state["pending"]["drifting"] = list(drifting)
        confirmed = [f for f in checked if f in state["pending"]["drifting"]]
        reference = state["pending"]["reference"]
        state["pending"] = None
        if not confirmed:
            return False

        if initializing:
            if len(confirmed) >= 2:
                state["curves"] = [dde_curve(reference, confirmed, thresholds=self._thresholds)]
        elif self._update_curve and len(confirmed) >= 2 and len(state["monitored"]) > 2:
            c_new = dde_curve(reference[state["monitored"]], confirmed, thresholds=self._thresholds)
            state["curves"].append(c_new)
        self.curve = self._average_curves(state["curves"])

        decisions = {f: (1.0 if f in confirmed else 0.0) for f in checked}
        scores: dict[str, float] = {}
        if not initializing and self.curve is not None:
            unmon = [f for f in state["features"] if f not in state["monitored"]]
            if unmon:
                scores = dde_score(self.curve, reference, confirmed, unmon)

        combined_scores = {**decisions, **scores}
        self.feature_drift = {f: combined_scores[f] for f in state["features"] if f in combined_scores}
        self.predicted_drift = {
            f: (decisions[f] == 1.0 if f in decisions else scores[f] >= self._score_threshold)
            for f in state["features"]
            if f in combined_scores
        }
        self.detections.append(
            {
                "observation": state["n"],
                "drifting": confirmed,
                "scores": scores if scores else None,
                "initialization": initializing,
            }
        )
        state["buffer"] = state["buffer"].iloc[-w:].reset_index(drop=True)
        self.drifted = True
        return True

    def fit(self, data: Any, prediction: Any = None, **kwargs: Any) -> dfr_dde:
        return fit_row_stream(self, data, output_names=["drifting"])

    def reset_state(self) -> dfr_dde:
        self.drifted = False
        self.curve = None
        self.feature_drift = None
        self.predicted_drift = None
        self.detections = []
        self.state = {
            "features": None,
            "monitored": None,
            "buffer": None,
            "pending": None,
            "curves": [],
            "adwin": {},
            "n": 0,
        }
        self.last_drifter_output = None
        self.drifter_output = None
        return self


# =============================================================================
# Semiparametric Bayesian Network & LLR2 (Sojo, Bielza & Larranaga, 2027)
# =============================================================================


def _spbn_matrix(data: Any, variables: Sequence[str] | None = None) -> tuple[np.ndarray, list[str]]:
    df = data if isinstance(data, pd.DataFrame) else pd.DataFrame(data)
    if variables is not None:
        missing = [v for v in variables if v not in df.columns]
        if missing:
            raise ValueError(f"spbn: data lack variables {', '.join(missing)}")
        df = df[list(variables)]
    cols = [str(c) for c in df.columns]
    arr = df.to_numpy(dtype=float)
    if arr.shape[1] == 0 or np.isnan(arr).any():
        raise ValueError("spbn: data must have numeric variables without missing values")
    return arr, cols


def _spbn_path(parents: dict[str, list[str]], src: str, dst: str) -> bool:
    seen: set[str] = set()
    frontier = [src]
    while frontier:
        cur = frontier.pop()
        if cur == dst:
            return True
        if cur in seen:
            continue
        seen.add(cur)
        for node, pa in parents.items():
            if cur in pa and node not in seen:
                frontier.append(node)
    return False


def _spbn_bic(arr: np.ndarray, col_idx: dict[str, int], node: str, pa: list[str]) -> float:
    y = arr[:, col_idx[node]]
    n = y.size
    X = np.ones((n, 1), dtype=float) if not pa else np.column_stack([np.ones(n), arr[:, [col_idx[p] for p in pa]]])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ coef
    var = max(float(np.mean(resid ** 2)), 1e-300)
    return -0.5 * n * (math.log(2.0 * math.pi * var) + 1.0) - 0.5 * (len(pa) + 2) * math.log(n)


def _spbn_hill_climbing(arr: np.ndarray, variables: list[str], max_parents: int) -> dict[str, list[str]]:
    col_idx = {v: i for i, v in enumerate(variables)}
    parents: dict[str, list[str]] = {v: [] for v in variables}
    cache: dict[tuple[str, tuple[str, ...]], float] = {}

    def _score(node: str, pa: list[str]) -> float:
        key = (node, tuple(sorted(pa)))
        if key not in cache:
            cache[key] = _spbn_bic(arr, col_idx, node, pa)
        return cache[key]

    while True:
        best_delta = 1e-8
        best_op: tuple[str, str, str] | None = None
        for u in variables:
            for v in variables:
                if u == v:
                    continue
                cur_v = parents[v]
                cur_u = parents[u]
                if u in cur_v:
                    rem_v = [p for p in cur_v if p != u]
                    delta = _score(v, rem_v) - _score(v, cur_v)
                    if delta > best_delta:
                        best_delta = delta
                        best_op = ("remove", u, v)
                    if len(cur_u) < max_parents:
                        trial = dict(parents)
                        trial[v] = rem_v
                        if not _spbn_path(trial, u, v):
                            delta = (_score(v, rem_v) - _score(v, cur_v)) + (
                                _score(u, [*cur_u, v]) - _score(u, cur_u)
                            )
                            if delta > best_delta:
                                best_delta = delta
                                best_op = ("reverse", u, v)
                elif v not in cur_u and len(cur_v) < max_parents and not _spbn_path(parents, v, u):
                    delta = _score(v, [*cur_v, u]) - _score(v, cur_v)
                    if delta > best_delta:
                        best_delta = delta
                        best_op = ("add", u, v)
        if best_op is None:
            break
        op, u, v = best_op
        if op == "add":
            parents[v].append(u)
        elif op == "remove":
            parents[v] = [p for p in parents[v] if p != u]
        else:
            parents[v] = [p for p in parents[v] if p != u]
            parents[u].append(v)
    return parents


def _spbn_kernel(bw: np.ndarray) -> dict[str, Any]:
    bw = np.atleast_2d(bw)
    d = bw.shape[0]
    try:
        root = np.linalg.cholesky(bw).T  # upper triangular like R chol()
    except np.linalg.LinAlgError:
        eps = 1e-8 * max(float(np.max(np.diag(bw))), 1e-8)
        root = np.linalg.cholesky(bw + np.eye(d) * eps).T
    whiten = np.linalg.solve(root, np.eye(d))
    log_const = -0.5 * d * math.log(2.0 * math.pi) - float(np.sum(np.log(np.diag(root))))
    return {"whiten": whiten, "log_constant": log_const}


def _spbn_kde_log(x: np.ndarray, sample: np.ndarray, kernel: dict[str, Any]) -> np.ndarray:
    a = x @ kernel["whiten"]
    b = sample @ kernel["whiten"]
    sq = cdist(a, b, metric="sqeuclidean")
    exp_arg = -0.5 * sq
    top = np.max(exp_arg, axis=1)
    return top + np.log(np.sum(np.exp(exp_arg - top[:, None]), axis=1)) - math.log(sample.shape[0]) + kernel["log_constant"]


def _spbn_cpd(arr: np.ndarray, col_idx: dict[str, int], node: str, pa: list[str], cpd_type: str) -> dict[str, Any]:
    if cpd_type == "lg":
        y = arr[:, col_idx[node]]
        X = np.ones((y.size, 1), dtype=float) if not pa else np.column_stack([np.ones(y.size), arr[:, [col_idx[p] for p in pa]]])
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        resid = y - X @ coef
        var = max(float(np.mean(resid ** 2)), 1e-12)
        return {"type": "lg", "node": node, "parents": list(pa), "coefficients": coef, "sd": math.sqrt(var)}

    cols = [col_idx[node], *[col_idx[p] for p in pa]]
    z = arr[:, cols]
    n, d = z.shape
    cov = np.atleast_2d(np.cov(z, rowvar=False)) if n > 1 else np.eye(d)
    np.fill_diagonal(cov, np.maximum(np.diag(cov), 1e-10))
    bw = ((4.0 / (d + 2.0)) ** (2.0 / (d + 4.0))) * cov * (n ** (-2.0 / (d + 4.0)))
    return {
        "type": "ckde",
        "node": node,
        "parents": list(pa),
        "sample": z,
        "joint": _spbn_kernel(bw),
        "marginal": _spbn_kernel(bw[1:, 1:]) if d > 1 else None,
    }


def _spbn_component_loglik(cpd: dict[str, Any], arr: np.ndarray, col_idx: dict[str, int]) -> np.ndarray:
    if cpd["type"] == "lg":
        pa = cpd["parents"]
        X = np.ones((arr.shape[0], 1), dtype=float) if not pa else np.column_stack([np.ones(arr.shape[0]), arr[:, [col_idx[p] for p in pa]]])
        mean = X @ cpd["coefficients"]
        return scipy_stats.norm.logpdf(arr[:, col_idx[cpd["node"]]], loc=mean, scale=cpd["sd"])
    cols = [col_idx[cpd["node"]], *[col_idx[p] for p in cpd["parents"]]]
    z = arr[:, cols]
    val = _spbn_kde_log(z, cpd["sample"], cpd["joint"])
    if cpd["marginal"] is not None:
        val = val - _spbn_kde_log(z[:, 1:], cpd["sample"][:, 1:], cpd["marginal"])
    return val


def _spbn_cv(arr: np.ndarray, col_idx: dict[str, int], node: str, pa: list[str], cpd_type: str, folds: int) -> float:
    indices = np.array_split(np.arange(arr.shape[0]), folds)
    total = 0.0
    for test_idx in indices:
        mask = np.ones(arr.shape[0], dtype=bool)
        mask[test_idx] = False
        cpd = _spbn_cpd(arr[mask], col_idx, node, pa, cpd_type)
        total += float(np.sum(_spbn_component_loglik(cpd, arr[test_idx], col_idx)))
    return total


def spbn(
    data: Any,
    structure: Mapping[str, Sequence[str]] | None = None,
    node_types: Mapping[str, str] | None = None,
    max_parents: int = 4,
    folds: int = 5,
) -> dict[str, Any]:
    """Fit a Semiparametric Bayesian Network (linear Gaussian + CKDE nodes).

    Models a continuous multivariate joint density as a directed acyclic graph
    in which each node has either a linear Gaussian conditional probability
    density (``"lg"``, OLS regression with MLE variance) or a Gaussian
    conditional kernel density estimate (``"ckde"``, ratio of joint and parent
    Gaussian KDEs using the normal reference bandwidth rule). When not
    supplied, the DAG structure is learned by greedy hill climbing under the
    Gaussian BIC score, and each node's CPD type is selected by
    ``folds``-fold cross-validated log-likelihood.

    Parameters:
        data: Numeric DataFrame or 2D array without missing values.
        structure: Optional mapping ``{node: [parent, ...]}`` specifying a
            fixed DAG structure. ``None`` learns the structure by hill
            climbing.
        node_types: Optional mapping ``{node: "lg" | "ckde"}`` specifying each
            node's CPD type. ``None`` selects types via cross-validation.
        max_parents: Maximum number of parents per node during hill climbing.
        folds: Number of contiguous folds used for cross-validated node-type
            selection.

    Returns:
        Dictionary representing the fitted SPBN with keys ``variables``,
        ``parents``, ``node_types``, ``cpds``, and ``n``.

    References:
        Atienza, D., Bielza, C. and Larranaga, P. (2022). Semiparametric
        Bayesian networks. *Information Sciences*, 584, 564-582.
        doi:10.1016/j.ins.2021.10.074.

    Porting:
        Mirrors ``dfr_llr2.R`` (``spbn``). Fidelity: exact.
    """
    max_parents = int(check_number(max_parents, "max_parents", min_value=0.0))
    folds = check_positive_integer(folds, "folds", min_value=2)
    arr, variables = _spbn_matrix(data)
    col_idx = {v: i for i, v in enumerate(variables)}

    if structure is None:
        parents = _spbn_hill_climbing(arr, variables, max_parents)
    else:
        parents = {v: list(structure.get(v, [])) for v in variables}

    if node_types is None:
        types = {
            v: (
                "ckde"
                if _spbn_cv(arr, col_idx, v, parents[v], "ckde", folds)
                > _spbn_cv(arr, col_idx, v, parents[v], "lg", folds)
                else "lg"
            )
            for v in variables
        }
    else:
        types = {v: str(node_types[v]) for v in variables}

    cpds = {
        v: {"components": [_spbn_cpd(arr, col_idx, v, parents[v], types[v])], "weights": [1.0]}
        for v in variables
    }
    return {
        "variables": variables,
        "parents": parents,
        "node_types": types,
        "cpds": cpds,
        "n": arr.shape[0],
    }


def spbn_loglik(model: dict[str, Any], data: Any) -> pd.DataFrame:
    """Evaluate per-node conditional log-likelihoods under a fitted SPBN.

    Computes ``log f(x_i | pa_i)`` for every observation and node in
    ``model`` (supporting both single-component CPDs and weighted geometric
    mixtures produced by parameter updates in ``dfr_llr2``).

    Parameters:
        model: Fitted SPBN dictionary returned by ``spbn``.
        data: Numeric DataFrame or 2D array containing all variables in
            ``model["variables"]`` without missing values.

    Returns:
        DataFrame with one row per observation and one column per network
        variable holding the conditional log-likelihoods.

    References:
        Atienza, D., Bielza, C. and Larranaga, P. (2022). Semiparametric
        Bayesian networks. *Information Sciences*, 584, 564-582.
        doi:10.1016/j.ins.2021.10.074.

    Porting:
        Mirrors ``dfr_llr2.R`` (``spbn_loglik``). Fidelity: exact.
    """
    arr, variables = _spbn_matrix(data, variables=model["variables"])
    col_idx = {v: i for i, v in enumerate(variables)}
    out: dict[str, np.ndarray] = {}
    for v in variables:
        cpd = model["cpds"][v]
        total = np.zeros(arr.shape[0], dtype=float)
        for comp, w in zip(cpd["components"], cpd["weights"]):
            total += w * _spbn_component_loglik(comp, arr, col_idx)
        out[v] = total
    return pd.DataFrame(out)


def _bh_adjust(pvals: np.ndarray) -> np.ndarray:
    m = pvals.size
    order = np.argsort(pvals)
    ranked = pvals[order]
    adj = ranked * m / np.arange(1, m + 1)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    adj = np.clip(adj, 0.0, 1.0)
    out = np.empty(m, dtype=float)
    out[order] = adj
    return out


class dfr_llr2(MvDistBased):
    """LLR2 unsupervised drift detector via Semiparametric Bayesian Networks.

    Learns a Semiparametric Bayesian Network (``spbn``) on the first
    ``n_baseline - window_size`` observations and uses the remaining
    ``window_size`` baseline observations as the initial reference window.
    Every ``step`` observations thereafter, compares each node's mean
    conditional log-likelihood in the sliding window against the reference
    mean via ``Lambda_i = mean_sliding - mean_reference`` and computes the
    chi-square p-value ``p_i = P(chi2_1 >= 2 |Lambda_i|)``. A drift is
    signalled when any node satisfies ``p_i < alpha`` (or, with
    ``fdr=True``, passes Benjamini-Hochberg FDR control at level ``alpha``:
    LLR2-BH), localizing the drifting nodes and updating the network. Because
    it monitors the joint distribution and conditional dependencies of
    unlabelled features, it targets **virtual concept drift**.

    Parameters:
        target_feat: Feature column name(s) to monitor. ``None`` monitors all
            numeric columns.
        n_baseline: Total baseline observations (must exceed
            ``window_size + 1``); split into learning and reference segments.
        window_size: Number of observations in the sliding and reference
            windows.
        step: Observation stride at which the log-likelihood ratio test is
            evaluated.
        alpha: Significance level for per-node (or FDR-adjusted) p-values.
        fdr: If ``True``, applies Benjamini-Hochberg adjustment across nodes
            (LLR2-BH).
        update: Post-drift network update strategy: ``"parameter"`` (weighted
            geometric mixture of sliding-window and source CPDs),
            ``"parameter_sliding"`` (refit CPDs on sliding window with fixed
            structure), ``"sliding"`` (relearn structure and CPDs on sliding
            window), or ``"none"``.
        structure: Optional fixed DAG structure passed to ``spbn``.
        node_types: Optional fixed node CPD types passed to ``spbn``.
        max_parents: Maximum number of parents per node passed to ``spbn``.
        folds: Number of cross-validation folds passed to ``spbn``.

    Attributes:
        drifted (bool): Whether at least one drift has been detected since the
            last reset.
        drifter_output (pd.DataFrame | None): Populated after ``fit()`` with
            columns ``loglik`` (joint log-likelihood of each observation) and
            ``p_<node>`` (per-node p-values on tested steps, ``NaN``
            otherwise).
        network (dict[str, Any] | None): Currently active fitted SPBN.
        source (pd.DataFrame | None): Baseline learning window retained for
            ``"parameter"`` updates.
        drifts (list[dict[str, Any]]): History of detected drifts with keys
            ``observation``, ``nodes``, ``lambda``, and ``p_value``.

    References:
        Sojo, R., Bielza, C. and Larranaga, P. (2027). A fully unsupervised
        concept drift detector via Bayesian networks for machine condition
        monitoring. *Expert Systems with Applications*, 332, 133634.
        doi:10.1016/j.eswa.2026.133634.

        Atienza, D., Bielza, C. and Larranaga, P. (2022). Semiparametric
        Bayesian networks. *Information Sciences*, 584, 564-582.
        doi:10.1016/j.ins.2021.10.074.

    Porting:
        Mirrors ``dfr_llr2.R`` (``dfr_llr2``). Fidelity: exact.
    """

    def __init__(
        self,
        target_feat: str | Sequence[str] | None = None,
        n_baseline: int = 4096,
        window_size: int = 250,
        step: int = 50,
        alpha: float = 0.05,
        fdr: bool = False,
        update: str = "parameter",
        structure: Mapping[str, Sequence[str]] | None = None,
        node_types: Mapping[str, str] | None = None,
        max_parents: int = 4,
        folds: int = 5,
    ) -> None:
        super().__init__(target_feat=target_feat)
        if update not in ("parameter", "parameter_sliding", "sliding", "none"):
            raise ValueError(f"update must be 'parameter', 'parameter_sliding', 'sliding', or 'none', got '{update}'")
        self._window_size = check_positive_integer(window_size, "window_size", min_value=2)
        self._n_baseline = check_positive_integer(n_baseline, "n_baseline", min_value=3)
        if self._n_baseline <= self._window_size + 1:
            raise ValueError("dfr_llr2: n_baseline must exceed window_size + 1")
        self._step = check_positive_integer(step, "step", min_value=1)
        self._alpha = check_probability(alpha, "alpha")
        self._fdr = bool(fdr)
        self._update = update
        self._structure = structure
        self._node_types = node_types
        self._max_parents = int(max_parents)
        self._folds = int(folds)
        self.network: dict[str, Any] | None = None
        self.source: pd.DataFrame | None = None
        self.drifts: list[dict[str, Any]] = []
        self.reset_state()

    def _update_network(self, window_df: pd.DataFrame) -> dict[str, Any]:
        net = self.network
        if self._update == "none":
            return net
        if self._update == "sliding":
            return spbn(window_df, max_parents=self._max_parents, folds=self._folds)
        if self._update == "parameter_sliding":
            return spbn(window_df, structure=net["parents"], node_types=net["node_types"])

        arr_w, variables = _spbn_matrix(window_df, variables=net["variables"])
        arr_s, _ = _spbn_matrix(self.source, variables=net["variables"])
        col_idx = {v: i for i, v in enumerate(variables)}
        eta = min(1.0, len(window_df) / len(self.source))
        for v in variables:
            pa = net["parents"][v]
            t_type = net["node_types"][v]
            target_cpd = _spbn_cpd(arr_w, col_idx, v, pa, t_type)
            origin_cpd = _spbn_cpd(arr_s, col_idx, v, pa, t_type)
            target_cv = _spbn_cv(arr_w, col_idx, v, pa, t_type, min(self._folds, len(window_df)))
            source_ll = float(np.sum(_spbn_component_loglik(origin_cpd, arr_w, col_idx)))
            weight = eta if (abs(target_cv) - abs(source_ll)) > 0 else 1.0
            if weight >= 1.0:
                net["cpds"][v] = {"components": [target_cpd], "weights": [1.0]}
            else:
                net["cpds"][v] = {"components": [target_cpd, origin_cpd], "weights": [weight, 1.0 - weight]}
        return net

    def update_state(self, value: Any, **kwargs: Any) -> bool:
        state = self.state
        row = select_features(value, target_feat=self.target_feat)
        cols = list(row.keys())
        if state["features"] is None:
            state["features"] = cols
        elif cols != state["features"]:
            raise ValueError("dfr_llr2: the monitored features changed during the stream")

        state["n"] += 1
        nodes = state["features"]
        empty = {"loglik": math.nan, **{f"p_{v}": math.nan for v in nodes}}
        self.last_drifter_output = dict(empty)
        vals = [row[c] for c in nodes]
        if any(math.isnan(v) for v in vals):
            return False

        if self.network is None:
            state["baseline"].append(vals)
            if len(state["baseline"]) == self._n_baseline:
                base_df = pd.DataFrame(state["baseline"], columns=nodes)
                n_learn = self._n_baseline - self._window_size
                learn_df = base_df.iloc[:n_learn].reset_index(drop=True)
                ref_df = base_df.iloc[n_learn:].reset_index(drop=True)
                self.network = spbn(
                    learn_df,
                    structure=self._structure,
                    node_types=self._node_types,
                    max_parents=self._max_parents,
                    folds=self._folds,
                )
                self.source = learn_df
                ref_ll = spbn_loglik(self.network, ref_df)
                state["reference"] = ref_ll.mean(axis=0).to_numpy(dtype=float)
                state["window"] = ref_df
                state["loglik"] = ref_ll
                state["baseline"] = []
            return False

        row_df = pd.DataFrame([vals], columns=nodes)
        ll_df = spbn_loglik(self.network, row_df)
        state["window"] = pd.concat([state["window"], row_df], ignore_index=True).iloc[-self._window_size :]
        state["loglik"] = pd.concat([state["loglik"], ll_df], ignore_index=True).iloc[-self._window_size :]

        out = dict(empty)
        out["loglik"] = float(ll_df.iloc[0].sum())
        drift = False
        if len(state["window"]) == self._window_size and (state["n"] % self._step) == 0:
            if state["waiting"]:
                state["reference"] = state["loglik"].mean(axis=0).to_numpy(dtype=float)
                state["waiting"] = False
            else:
                lam = state["loglik"].mean(axis=0).to_numpy(dtype=float) - state["reference"]
                pvals = scipy_stats.chi2.sf(2.0 * np.abs(lam), df=1)
                for v, pv in zip(nodes, pvals):
                    out[f"p_{v}"] = float(pv)
                flagged = (_bh_adjust(pvals) <= self._alpha) if self._fdr else (pvals < self._alpha)
                if np.any(flagged):
                    drift = True
                    self.drifts.append(
                        {
                            "observation": state["n"],
                            "nodes": [nodes[i] for i in range(len(nodes)) if flagged[i]],
                            "lambda": lam[flagged].tolist(),
                            "p_value": pvals[flagged].tolist(),
                        }
                    )
                    self.network = self._update_network(state["window"])
                    state["window"] = state["window"].iloc[:0]
                    state["loglik"] = state["loglik"].iloc[:0]
                    state["waiting"] = True
                    self.drifted = True

        self.last_drifter_output = out
        return drift

    def fit(self, data: Any, prediction: Any = None, **kwargs: Any) -> dfr_llr2:
        if not isinstance(data, pd.DataFrame):
            arr = np.asarray(data)
            data = pd.DataFrame({"V1": arr.ravel()}) if arr.ndim == 1 else pd.DataFrame(arr)
        return fit_row_stream(self, data)

    def reset_state(self) -> dfr_llr2:
        self.drifted = False
        self.network = None
        self.source = None
        self.drifts = []
        self.state = {
            "features": None,
            "n": 0,
            "baseline": [],
            "window": None,
            "loglik": None,
            "reference": None,
            "waiting": False,
        }
        self.last_drifter_output = None
        self.drifter_output = None
        return self
