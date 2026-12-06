"""Classic univariate distribution-based (virtual concept drift) detectors.

Mirrors ``dfr_adwin.R``, ``dfr_page_hinkley.R``, ``dfr_kswin.R``, ``dfr_lbdd.R``,
and ``dfr_mcdd.R`` from the R ``heimdall`` package.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy import stats as scipy_stats

from ..base import DistBased
from ..utils import (
    as_scalar,
    check_number,
    check_positive_integer,
    check_probability,
    check_window_type,
    fit_vector_stream,
    initial_window,
    levene_pvalue,
    trim_window,
)

__all__ = ["dfr_adwin", "dfr_kswin", "dfr_lbdd", "dfr_mcdd", "dfr_page_hinkley"]


class dfr_adwin(DistBased):
    """ADWIN (Adaptive Windowing) sequential change detector.

    Maintains a variable-length window compressed into an exponential histogram
    (at most 5 buckets per power-of-two size) and tests every 32 observations
    (once the window exceeds 10 observations) whether any split into two
    subwindows of length at least 5 has means differing by more than the
    Hoeffding/Bernstein cut threshold controlled by ``delta``. When a cut is
    found, the oldest buckets are dropped and a drift is signalled. Primarily
    used for **virtual concept drift** on a univariate numeric feature stream,
    though it can also detect **real concept drift** when applied to a loss or
    error stream. Missing (``NaN``) observations are skipped.

    Parameters:
        target_feat: Name of the numeric feature to monitor when rows or
            DataFrames are passed, or ``None`` to accept scalar/single-column
            streams (default ``None``).
        delta: Confidence parameter in ``(0, 1)`` controlling the sensitivity
            of the subwindow cut test; smaller values yield fewer false alarms
            (default ``2e-5``).

    Attributes:
        drifted: ``bool`` flag set to ``True`` once at least one drift has been
            detected since initialization or the last ``reset_state()``.
        drifter_output: ``pandas.DataFrame`` populated by ``fit()`` with column
            ``width`` (current adaptive window length at each step) and
            ``drift`` (boolean drift indicator).

    References:
        Bifet, A., and Gavalda, R. (2007). Learning from time-changing data with
        adaptive windowing. In *Proceedings of the 2007 SIAM International
        Conference on Data Mining*, 443-448. doi:10.1137/1.9781611972771.42.

    Porting:
        Mirrors ``dfr_adwin.R`` (``dfr_adwin``). Fidelity: exact.
    """

    _MAX_BUCKETS = 5
    _CLOCK = 32
    _MIN_WINDOW_LONGITUDE = 10
    _MIN_WINDOW_LENGTH = 5

    def __init__(self, target_feat: str | None = None, delta: float = 2e-5) -> None:
        super().__init__(target_feat=target_feat)
        self._delta = check_probability(delta, "delta")
        self.reset_state()

    def _fresh_state(self) -> dict[str, Any]:
        return {
            "delta": self._delta,
            "totals": np.zeros((1, self._MAX_BUCKETS + 1), dtype=float),
            "variances": np.zeros((1, self._MAX_BUCKETS + 1), dtype=float),
            "sizes": [0],
            "total": 0.0,
            "variance": 0.0,
            "width": 0,
            "time": 0,
            "n_detections": 0,
        }

    def _insert_bucket(self, state: dict[str, Any], row: int, total: float, variance: float) -> None:
        pos = state["sizes"][row]
        state["totals"][row, pos] = total
        state["variances"][row, pos] = variance
        state["sizes"][row] = pos + 1

    def _drop_buckets(self, state: dict[str, Any], row: int, n: int) -> None:
        cols = self._MAX_BUCKETS + 1
        rem = cols - n
        state["totals"][row, :rem] = state["totals"][row, n:]
        state["totals"][row, rem:] = 0.0
        state["variances"][row, :rem] = state["variances"][row, n:]
        state["variances"][row, rem:] = 0.0
        state["sizes"][row] -= n

    def _compress(self, state: dict[str, Any]) -> None:
        row = 0
        while state["sizes"][row] == self._MAX_BUCKETS + 1:
            if row == len(state["sizes"]) - 1:
                zeros = np.zeros((1, self._MAX_BUCKETS + 1), dtype=float)
                state["totals"] = np.vstack([state["totals"], zeros])
                state["variances"] = np.vstack([state["variances"], zeros])
                state["sizes"].append(0)
            n = 2 ** row
            u1 = state["totals"][row, 0] / n
            u2 = state["totals"][row, 1] / n
            inc_var = n * n * (u1 - u2) ** 2 / (n + n)
            self._insert_bucket(
                state,
                row + 1,
                state["totals"][row, 0] + state["totals"][row, 1],
                state["variances"][row, 1] + inc_var,
            )
            self._drop_buckets(state, row, 2)
            if state["sizes"][row + 1] <= self._MAX_BUCKETS:
                break
            row += 1

    def _add_element(self, state: dict[str, Any], value: float) -> None:
        state["width"] += 1
        self._insert_bucket(state, 0, value, 0.0)
        if state["width"] > 1:
            prev_mean = state["total"] / (state["width"] - 1)
            state["variance"] += (state["width"] - 1) * (value - prev_mean) ** 2 / state["width"]
        state["total"] += value
        self._compress(state)

    def _delete_element(self, state: dict[str, Any]) -> int:
        last = len(state["sizes"]) - 1
        n1 = 2 ** last
        state["width"] -= n1
        state["total"] -= state["totals"][last, 0]
        u1 = state["totals"][last, 0] / n1
        inc_var = state["variances"][last, 0] + (
            n1 * state["width"] * (u1 - state["total"] / state["width"]) ** 2 / (n1 + state["width"])
        )
        state["variance"] -= inc_var
        self._drop_buckets(state, last, 1)
        if state["sizes"][last] == 0 and last > 0:
            state["totals"] = state["totals"][:-1, :]
            state["variances"] = state["variances"][:-1, :]
            state["sizes"].pop()
        return n1

    def _cut(self, state: dict[str, Any], n0: int, n1: int, diff: float) -> bool:
        dd = math.log(2.0 * math.log(state["width"]) / state["delta"])
        v = state["variance"] / state["width"]
        m = (1.0 / (n0 - self._MIN_WINDOW_LENGTH + 1)) + (1.0 / (n1 - self._MIN_WINDOW_LENGTH + 1))
        eps = math.sqrt(max(0.0, 2.0 * m * v * dd)) + (2.0 / 3.0) * dd * m
        return abs(diff) > eps

    def _detect(self, state: dict[str, Any]) -> bool:
        change = False
        state["time"] += 1
        if (state["time"] % self._CLOCK) != 0 or state["width"] <= self._MIN_WINDOW_LONGITUDE:
            return False

        reduce_width = True
        while reduce_width:
            reduce_width = False
            exit_loop = False
            n0 = 0
            n1 = state["width"]
            u0 = 0.0
            u1 = state["total"]
            row = len(state["sizes"]) - 1

            while not exit_loop and row >= 0:
                n2 = 2 ** row
                limit = max(state["sizes"][row] - 1, 0)
                for k in range(limit):
                    u2 = state["totals"][row, k]
                    n0 += n2
                    n1 -= n2
                    u0 += u2
                    u1 -= u2

                    if (
                        n1 >= self._MIN_WINDOW_LENGTH
                        and n0 >= self._MIN_WINDOW_LENGTH
                        and self._cut(state, n0, n1, (u0 / n0) - (u1 / n1))
                    ):
                        reduce_width = True
                        change = True
                        if state["width"] > 0:
                            deleted_size = self._delete_element(state)
                            n0 -= deleted_size
                            exit_loop = True
                            break
                row -= 1

        if change:
            state["n_detections"] += 1
        return change

    def update_state(self, value: Any, **kwargs: Any) -> bool:
        val = as_scalar(value, target_feat=self.target_feat)
        if math.isnan(val):
            return False

        self._add_element(self.state, val)
        has_drift = self._detect(self.state)
        self.last_drifter_output = self.state["width"]
        if has_drift:
            self.drifted = True
        return has_drift

    def fit(self, data: Any, prediction: Any = None, **kwargs: Any) -> dfr_adwin:
        return fit_vector_stream(self, data, output_names=["width"])

    def reset_state(self) -> dfr_adwin:
        self.drifted = False
        self.state = self._fresh_state()
        self.last_drifter_output = None
        self.drifter_output = None
        return self


class dfr_page_hinkley(DistBased):
    """Page-Hinkley sequential change-point detector.

    Monitors the exponentially weighted cumulative deviation of a univariate
    numeric signal from its running mean, ``U_t = alpha * U_{t-1} + (x_t - x_mean - delta)``
    (and analogously for decreases), and signals a drift when ``U_t - min(U)``
    exceeds ``threshold`` after at least ``min_instances`` observations,
    resetting its state afterward. Primarily used for **virtual concept drift**
    when monitoring a numeric feature stream, and also applicable to error
    streams for **real concept drift**. Missing (``NaN``) observations are
    skipped.

    Parameters:
        target_feat: Name of the numeric feature to monitor, or ``None`` for
            scalar/single-column streams (default ``None``).
        min_instances: Minimum number of observations before a drift can be
            reported (default ``30``).
        delta: Magnitude tolerance subtracted from the deviation at each step
            (default ``0.005``).
        threshold: Non-negative detection threshold ``lambda`` applied to the
            Page-Hinkley statistic (default ``50.0``).
        alpha: Forgetting factor in ``(0, 1]`` weighting the previous cumulative
            sum (default ``1.0 - 1e-4``).
        direction: Direction of mean shift to detect: ``"increase"`` (default),
            ``"decrease"``, or ``"both"``.

    Attributes:
        drifted: ``bool`` flag set to ``True`` once at least one drift has been
            detected since initialization or the last ``reset_state()``.
        drifter_output: ``pandas.DataFrame`` populated by ``fit()`` with column
            ``ph_statistic`` (active Page-Hinkley statistic at each step) and
            ``drift`` (boolean drift indicator).

    References:
        Page, E. S. (1954). Continuous inspection schemes. *Biometrika*,
        41(1/2), 100-115. doi:10.2307/2333009.

    Porting:
        Mirrors ``dfr_page_hinkley.R`` (``dfr_page_hinkley``). Fidelity: exact.
    """

    def __init__(
        self,
        target_feat: str | None = None,
        min_instances: int = 30,
        delta: float = 0.005,
        threshold: float = 50.0,
        alpha: float = 1.0 - 1e-4,
        direction: str = "increase",
    ) -> None:
        super().__init__(target_feat=target_feat)
        min_instances = check_positive_integer(min_instances, "min_instances", min_value=1)
        threshold = check_number(threshold, "threshold", min_value=0.0)
        alpha = check_probability(alpha, "alpha")
        delta = check_number(delta, "delta")
        if direction not in ("increase", "decrease", "both"):
            raise ValueError(f"direction must be 'increase', 'decrease', or 'both', got '{direction}'")

        self._min_instances = min_instances
        self._delta = delta
        self._threshold = threshold
        self._alpha = alpha
        self._direction = direction
        self.reset_state()

    def _fresh_state(self) -> dict[str, Any]:
        return {
            "min_instances": self._min_instances,
            "delta": self._delta,
            "threshold": self._threshold,
            "alpha": self._alpha,
            "direction": self._direction,
            "x_mean": 0.0,
            "sum_up": 0.0,
            "min_sum_up": 0.0,
            "sum_down": 0.0,
            "min_sum_down": 0.0,
            "sample_count": 1,
        }

    def update_state(self, value: Any, **kwargs: Any) -> bool:
        val = as_scalar(value, target_feat=self.target_feat)
        if math.isnan(val):
            self.last_drifter_output = math.nan
            return False

        state = self.state
        state["x_mean"] = state["x_mean"] + (val - state["x_mean"]) / state["sample_count"]
        state["sum_up"] = state["alpha"] * state["sum_up"] + (val - state["x_mean"] - state["delta"])
        state["min_sum_up"] = min(state["min_sum_up"], state["sum_up"])
        state["sum_down"] = state["alpha"] * state["sum_down"] + (state["x_mean"] - val - state["delta"])
        state["min_sum_down"] = min(state["min_sum_down"], state["sum_down"])
        state["sample_count"] += 1

        stat_up = state["sum_up"] - state["min_sum_up"]
        stat_down = state["sum_down"] - state["min_sum_down"]
        if state["direction"] == "increase":
            self.last_drifter_output = stat_up
        elif state["direction"] == "decrease":
            self.last_drifter_output = stat_down
        else:
            self.last_drifter_output = max(stat_up, stat_down)

        if state["sample_count"] < state["min_instances"]:
            return False

        up = stat_up > state["threshold"]
        down = stat_down > state["threshold"]
        if state["direction"] == "increase":
            has_drift = up
        elif state["direction"] == "decrease":
            has_drift = down
        else:
            has_drift = up or down

        if has_drift:
            self.state = self._fresh_state()
            self.drifted = True
            return True

        return False

    def fit(self, data: Any, prediction: Any = None, **kwargs: Any) -> dfr_page_hinkley:
        return fit_vector_stream(self, data, output_names=["ph_statistic"])

    def reset_state(self) -> dfr_page_hinkley:
        self.drifted = False
        self.state = self._fresh_state()
        self.last_drifter_output = None
        self.drifter_output = None
        return self


class dfr_kswin(DistBased):
    """Kolmogorov-Smirnov Windowing (KSWIN) drift detector.

    Nonparametric window-based detector that compares the most recent
    ``stat_size`` observations against a uniform random subsample of
    ``stat_size`` older observations from the reference portion of the window
    using the two-sample Kolmogorov-Smirnov test. Because it monitors the
    marginal distribution of a numeric feature rather than classifier errors, it
    targets **virtual concept drift**.

    A drift is signalled when both the KS p-value is below ``alpha`` and the KS
    statistic ``D`` exceeds ``sqrt(-log(alpha) / stat_size)``; upon drift, the
    window is trimmed to its most recent ``stat_size`` observations. Uses a
    private NumPy RNG stream so the global RNG state is unaffected. Missing
    (``NaN``) observations are skipped.

    Parameters:
        target_feat: Name of the numeric feature to monitor, or ``None`` for
            scalar/single-column streams (default ``None``).
        window_size: Total window capacity; must be strictly greater than
            ``stat_size`` (at least ``2 * stat_size`` recommended; default
            ``300``).
        stat_size: Size of the recent test window and of the random reference
            subsample (default ``100``).
        alpha: Significance level in ``(0, 1)`` for the KS test; should
            typically be below ``0.01`` (default ``1e-4``).
        window_type: Window policy: ``"sliding"`` (default, keeps at most
            ``window_size`` observations) or ``"anchored"`` (retains all
            observations, pinning the reference to the start of the stream).
        monitoring_step: Number of observations between consecutive KS tests
            (default ``1``).
        exact: Passed to ``scipy.stats.ks_2samp``: ``None`` (default,
            ``"auto"``), ``True`` (``"exact"``), or ``False`` (``"asymp"``).
        data: Optional initial observations to pre-populate the window and avoid
            cold start (default ``None``).
        seed: Optional seed for the detector's private random number generator
            used to subsample the reference window (default ``None``).

    Attributes:
        drifted: ``bool`` flag set to ``True`` once at least one drift has been
            detected since initialization or the last ``reset_state()``.
        drifter_output: ``pandas.DataFrame`` populated by ``fit()`` with columns
            ``D`` (KS statistic), ``p`` (KS p-value), and ``drift`` (boolean
            drift indicator).

    References:
        Raab, C., Heusinger, M., and Schleif, F.-M. (2020). Reactive soft
        prototype computing for concept drift streams. *Neurocomputing*, 416,
        340-351. doi:10.1016/j.neucom.2019.11.111.

    Porting:
        Mirrors ``dfr_kswin.R`` (``dfr_kswin``). Fidelity: exact.
    """

    def __init__(
        self,
        target_feat: str | None = None,
        window_size: int = 300,
        stat_size: int = 100,
        alpha: float = 1e-4,
        window_type: str = "sliding",
        monitoring_step: int = 1,
        exact: bool | None = None,
        data: Any = None,
        seed: int | None = None,
    ) -> None:
        super().__init__(target_feat=target_feat)
        alpha = check_probability(alpha, "alpha")
        window_size = check_positive_integer(window_size, "window_size", min_value=2)
        stat_size = check_positive_integer(stat_size, "stat_size", min_value=1)
        monitoring_step = check_positive_integer(monitoring_step, "monitoring_step", min_value=1)
        window_type = check_window_type(window_type)
        if window_size <= stat_size:
            raise ValueError("stat_size must be smaller than window_size")

        self._window_size = window_size
        self._stat_size = stat_size
        self._alpha = alpha
        self._window_type = window_type
        self._monitoring_step = monitoring_step
        self._exact = exact
        self._rng = np.random.default_rng(seed)

        self.state = {
            "window_size": window_size,
            "stat_size": stat_size,
            "alpha": alpha,
            "window_type": window_type,
            "monitoring_step": monitoring_step,
            "exact": exact,
            "p_value": math.nan,
            "n": 0,
            "window": initial_window(data, window_size, window_type),
        }

    def update_state(self, value: Any, **kwargs: Any) -> bool:
        state = self.state
        self.last_drifter_output = {"D": math.nan, "p": math.nan}

        state["n"] += 1
        val = as_scalar(value, target_feat=self.target_feat)
        if math.isnan(val):
            return False

        state["window"].append(val)
        state["window"] = trim_window(state["window"], state["window_size"], state["window_type"])

        if len(state["window"]) < state["window_size"]:
            return False

        if (state["n"] % state["monitoring_step"]) != 0:
            return False

        stat_size = state["stat_size"]
        ref = np.asarray(state["window"][:-stat_size], dtype=float)
        if ref.size > stat_size:
            idx = self._rng.choice(ref.size, size=stat_size, replace=False)
            ref = ref[idx]
        stat_win = np.asarray(state["window"][-stat_size:], dtype=float)

        method = "auto" if state["exact"] is None else ("exact" if state["exact"] else "asymp")
        ks_res = scipy_stats.ks_2samp(ref, stat_win, method=method)
        st = float(ks_res.statistic)
        p_val = float(ks_res.pvalue)
        state["p_value"] = p_val
        threshold = math.sqrt(-math.log(state["alpha"]) / stat_size)

        self.last_drifter_output = {"D": st, "p": p_val}

        if p_val < state["alpha"] and st > threshold:
            state["window"] = state["window"][-stat_size:]
            self.drifted = True
            return True

        return False

    def fit(self, data: Any, prediction: Any = None, **kwargs: Any) -> dfr_kswin:
        return fit_vector_stream(self, data, output_names=["D", "p"])

    def reset_state(self) -> dfr_kswin:
        self.drifted = False
        current_window = list(self.state["window"])
        self.state = {
            "window_size": self._window_size,
            "stat_size": self._stat_size,
            "alpha": self._alpha,
            "window_type": self._window_type,
            "monitoring_step": self._monitoring_step,
            "exact": self._exact,
            "p_value": math.nan,
            "n": 0,
            "window": trim_window(current_window, self._window_size, self._window_type),
        }
        self.last_drifter_output = None
        self.drifter_output = None
        return self


class dfr_lbdd(DistBased):
    """Levene-Based Drift Detection (LBDD) for changes in dispersion/spread.

    Window-based detector that compares the variability of the reference
    (oldest) and recent (newest) halves of a numeric feature window using the
    median-centred (Brown-Forsythe) Levene test. Because it monitors the input
    distribution rather than predictive errors, it targets **virtual concept
    drift**.

    LBDD reacts only to changes in spread/variance; shifts in location with
    unchanged dispersion are not detected (combine with :class:`dfr_mcdd` when
    both location and spread matter). When ``levene_p < alpha``, a drift is
    signalled and the window is trimmed to its most recent half. Missing
    (``NaN``) observations are skipped.

    Parameters:
        target_feat: Name of the numeric feature to monitor, or ``None`` for
            scalar/single-column streams (default ``None``).
        alpha: Significance threshold in ``(0, 1)`` for the Levene test p-value
            (default ``0.001``).
        window_size: Total window size split into two equal halves for
            comparison (default ``300``).
        window_type: Window policy: ``"sliding"`` (default) or ``"anchored"``.
        monitoring_step: Number of observations between consecutive tests
            (default ``1``).
        data: Optional initial observations to pre-populate the window and avoid
            cold start (default ``None``).

    Attributes:
        drifted: ``bool`` flag set to ``True`` once at least one drift has been
            detected since initialization or the last ``reset_state()``.
        drifter_output: ``pandas.DataFrame`` populated by ``fit()`` with column
            ``levene_p`` (Brown-Forsythe Levene test p-value) and ``drift``
            (boolean drift indicator).

    References:
        Giusti, L., Carvalho, L., Gomes, A. T., Coutinho, R., Soares, J., and
        Ogasawara, E. (2021). Analysing flight delay under concept drift.
        *Evolving Systems*. doi:10.1007/s12530-021-09415-z.

    Porting:
        Mirrors ``dfr_lbdd.R`` (``dfr_lbdd``). Fidelity: exact.
    """

    def __init__(
        self,
        target_feat: str | None = None,
        alpha: float = 0.001,
        window_size: int = 300,
        window_type: str = "sliding",
        monitoring_step: int = 1,
        data: Any = None,
    ) -> None:
        super().__init__(target_feat=target_feat)
        alpha = check_probability(alpha, "alpha")
        window_size = check_positive_integer(window_size, "window_size", min_value=2)
        monitoring_step = check_positive_integer(monitoring_step, "monitoring_step", min_value=1)
        window_type = check_window_type(window_type)

        self._alpha = alpha
        self._window_size = window_size
        self._window_type = window_type
        self._monitoring_step = monitoring_step
        self.state = {
            "window_size": window_size,
            "alpha": alpha,
            "window_type": window_type,
            "monitoring_step": monitoring_step,
            "n": 0,
            "p_value": math.nan,
            "window": initial_window(data, window_size, window_type),
        }

    def update_state(self, value: Any, **kwargs: Any) -> bool:
        state = self.state
        self.last_drifter_output = math.nan

        state["n"] += 1
        val = as_scalar(value, target_feat=self.target_feat)
        if math.isnan(val):
            return False

        state["window"].append(val)
        state["window"] = trim_window(state["window"], state["window_size"], state["window_type"])

        if len(state["window"]) < state["window_size"]:
            return False

        if (state["n"] % state["monitoring_step"]) != 0:
            return False

        half = state["window_size"] // 2
        old_win = np.asarray(state["window"][:half], dtype=float)
        new_win = np.asarray(state["window"][-half:], dtype=float)
        if np.allclose(new_win, old_win, equal_nan=True):
            return False

        vals = np.concatenate([old_win, new_win])
        grp = np.array(["History"] * half + ["Recent"] * half)
        p_val = levene_pvalue(vals, grp)
        state["p_value"] = p_val
        self.last_drifter_output = p_val

        if not math.isnan(p_val) and p_val < state["alpha"]:
            state["window"] = state["window"][-half:]
            self.drifted = True
            return True

        return False

    def fit(self, data: Any, prediction: Any = None, **kwargs: Any) -> dfr_lbdd:
        return fit_vector_stream(self, data, output_names=["levene_p"])

    def reset_state(self) -> dfr_lbdd:
        self.drifted = False
        self.state = {
            "window_size": self._window_size,
            "alpha": self._alpha,
            "window_type": self._window_type,
            "monitoring_step": self._monitoring_step,
            "n": 0,
            "p_value": math.nan,
            "window": [],
        }
        self.last_drifter_output = None
        self.drifter_output = None
        return self


class dfr_mcdd(DistBased):
    """Mean Comparison Drift Detection (MCDD) for changes in central tendency.

    Window-based detector that compares the location of the reference (oldest)
    and recent (newest) halves of a numeric feature window. Because it monitors
    the input distribution rather than predictive errors, it targets **virtual
    concept drift**.

    For each comparison, normality of both halves is tested with Shapiro-Wilk
    (when each half has at least 3 unique values and at most 5000 observations);
    if both p-values exceed ``normality_alpha``, Welch's two-sample t-test is
    applied, otherwise a two-sided Wilcoxon rank-sum (Mann-Whitney U) test is
    used. MCDD reacts only to shifts in location (combine with :class:`dfr_lbdd`
    to also monitor spread). When ``comparison_p < alpha``, a drift is signalled
    and the window is trimmed to its most recent half. Missing (``NaN``)
    observations are skipped.

    Parameters:
        target_feat: Name of the numeric feature to monitor, or ``None`` for
            scalar/single-column streams (default ``None``).
        alpha: Significance threshold in ``(0, 1)`` for the location comparison
            test (default ``1e-4``).
        normality_alpha: Significance level in ``(0, 1)`` for the Shapiro-Wilk
            normality test selecting between Welch's t-test and Mann-Whitney U
            (default ``0.05``).
        window_size: Total window size split into two equal halves for
            comparison (default ``300``).
        window_type: Window policy: ``"sliding"`` (default) or ``"anchored"``.
        monitoring_step: Number of observations between consecutive tests
            (default ``1``).
        data: Optional initial observations to pre-populate the window and avoid
            cold start (default ``None``).

    Attributes:
        drifted: ``bool`` flag set to ``True`` once at least one drift has been
            detected since initialization or the last ``reset_state()``.
        drifter_output: ``pandas.DataFrame`` populated by ``fit()`` with columns
            ``old_shapiro_p``, ``new_shapiro_p``, ``comparison_p``, and
            ``drift`` (boolean drift indicator).

    References:
        Giusti, L., Carvalho, L., Gomes, A. T., Coutinho, R., Soares, J., and
        Ogasawara, E. (2021). Analysing flight delay under concept drift.
        *Evolving Systems*. doi:10.1007/s12530-021-09415-z.

    Porting:
        Mirrors ``dfr_mcdd.R`` (``dfr_mcdd``). Fidelity: exact.
    """

    def __init__(
        self,
        target_feat: str | None = None,
        alpha: float = 1e-4,
        normality_alpha: float = 0.05,
        window_size: int = 300,
        window_type: str = "sliding",
        monitoring_step: int = 1,
        data: Any = None,
    ) -> None:
        super().__init__(target_feat=target_feat)
        alpha = check_probability(alpha, "alpha")
        normality_alpha = check_probability(normality_alpha, "normality_alpha")
        window_size = check_positive_integer(window_size, "window_size", min_value=2)
        monitoring_step = check_positive_integer(monitoring_step, "monitoring_step", min_value=1)
        window_type = check_window_type(window_type)

        self._alpha = alpha
        self._normality_alpha = normality_alpha
        self._window_size = window_size
        self._window_type = window_type
        self._monitoring_step = monitoring_step
        self.state = {
            "window_size": window_size,
            "alpha": alpha,
            "normality_alpha": normality_alpha,
            "window_type": window_type,
            "monitoring_step": monitoring_step,
            "n": 0,
            "p_value": math.nan,
            "window": initial_window(data, window_size, window_type),
        }

    def update_state(self, value: Any, **kwargs: Any) -> bool:
        state = self.state
        self.last_drifter_output = {
            "old_shapiro_p": math.nan,
            "new_shapiro_p": math.nan,
            "comparison_p": math.nan,
        }

        state["n"] += 1
        val = as_scalar(value, target_feat=self.target_feat)
        if math.isnan(val):
            return False

        state["window"].append(val)
        state["window"] = trim_window(state["window"], state["window_size"], state["window_type"])

        if len(state["window"]) < state["window_size"]:
            return False

        if (state["n"] % state["monitoring_step"]) != 0:
            return False

        half = state["window_size"] // 2
        old_win = np.asarray(state["window"][:half], dtype=float)
        new_win = np.asarray(state["window"][-half:], dtype=float)
        if np.allclose(new_win, old_win, equal_nan=True):
            return False

        new_p = math.nan
        old_p = math.nan
        use_ttest = False
        testable = (
            np.unique(new_win).size >= 3
            and np.unique(old_win).size >= 3
            and new_win.size <= 5000
            and old_win.size <= 5000
        )
        if testable:
            new_p = float(scipy_stats.shapiro(new_win).pvalue)
            old_p = float(scipy_stats.shapiro(old_win).pvalue)
            use_ttest = (new_p > state["normality_alpha"]) and (old_p > state["normality_alpha"])

        if use_ttest:
            p_val = float(scipy_stats.ttest_ind(new_win, old_win, equal_var=False).pvalue)
        else:
            p_val = float(scipy_stats.mannwhitneyu(new_win, old_win, alternative="two-sided").pvalue)

        state["p_value"] = p_val
        self.last_drifter_output = {
            "old_shapiro_p": old_p,
            "new_shapiro_p": new_p,
            "comparison_p": p_val,
        }

        if not math.isnan(p_val) and p_val < state["alpha"]:
            state["window"] = state["window"][-half:]
            self.drifted = True
            return True

        return False

    def fit(self, data: Any, prediction: Any = None, **kwargs: Any) -> dfr_mcdd:
        return fit_vector_stream(
            self, data, output_names=["old_shapiro_p", "new_shapiro_p", "comparison_p"]
        )

    def reset_state(self) -> dfr_mcdd:
        self.drifted = False
        self.state = {
            "window_size": self._window_size,
            "alpha": self._alpha,
            "normality_alpha": self._normality_alpha,
            "window_type": self._window_type,
            "monitoring_step": self._monitoring_step,
            "n": 0,
            "p_value": math.nan,
            "window": [],
        }
        self.last_drifter_output = None
        self.drifter_output = None
        return self
