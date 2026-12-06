"""Classic error-based (real concept drift) detectors.

Mirrors ``dfr_ddm.R``, ``dfr_eddm.R``, ``dfr_hddm.R``, ``dfr_ecdd.R``, and
``dfr_cusum.R`` from the R ``heimdall`` package.
"""
from __future__ import annotations

import math
from typing import Any

from ..base import ErrorBased
from ..utils import (
    as_error,
    check_number,
    check_positive_integer,
    check_probability,
    fit_vector_stream,
)

__all__ = ["dfr_cusum", "dfr_ddm", "dfr_ecdd", "dfr_eddm", "dfr_hddm"]


class dfr_ddm(ErrorBased):
    """Drift Detection Method (DDM) for binary classification error streams.

    Monitors the online error rate ``p`` and its binomial standard deviation
    ``s = sqrt(p * (1 - p) / n)`` under the PAC-learning assumption that, in a
    stationary environment, the error rate of a predictive model decreases or
    remains stable as more samples are observed. Because it operates on a
    classifier's binary error stream, it targets **real concept drift**.

    At each step once ``min_instances`` observations have been seen, the minimum
    observed ``p_min + s_min`` is tracked. The detector enters the warning zone
    when ``p + s > p_min + warning_level * s_min`` and signals a drift when
    ``p + s > p_min + out_control_level * s_min``, resetting its statistics
    afterward. Only increases in error rate (model degradation) are detected;
    missing values are treated as correct predictions (``0``).

    Parameters:
        min_instances: Minimum number of observations before drift detection is
            enabled (default ``30``).
        warning_level: Standard-deviation multiplier defining the warning zone
            threshold (default ``2.0``).
        out_control_level: Standard-deviation multiplier defining the drift
            threshold; must be ``>= warning_level`` (default ``3.0``).

    Attributes:
        drifted: ``bool`` flag set to ``True`` once at least one drift has been
            detected since initialization or the last ``reset_state()``.
        drifter_output: ``pandas.DataFrame`` populated by ``fit()`` with column
            ``miss_prob`` (running error rate estimate at each step), mirroring R
            ``heimdall``. The per-step drift flag is returned by ``update_state()``,
            not retained in ``drifter_output``; ``drifted`` holds the sticky result.

    References:
        Gama, J., Medas, P., Castillo, G., and Rodrigues, P. P. (2004).
        Learning with drift detection. In *Advances in Artificial Intelligence -
        SBIA 2004*, 286-295. doi:10.1007/978-3-540-28645-5_29.

    Porting:
        Mirrors ``dfr_ddm.R`` (``dfr_ddm``). Fidelity: exact.
    """

    def __init__(
        self,
        min_instances: int = 30,
        warning_level: float = 2.0,
        out_control_level: float = 3.0,
    ) -> None:
        super().__init__()
        min_instances = check_positive_integer(min_instances, "min_instances", min_value=1)
        warning_level = check_number(warning_level, "warning_level", min_value=0.0)
        out_control_level = check_number(out_control_level, "out_control_level", min_value=0.0)
        if out_control_level < warning_level:
            raise ValueError("out_control_level must be greater than or equal to warning_level")

        self._min_instances = min_instances
        self._warning_level = warning_level
        self._out_control_level = out_control_level
        self.reset_state()

    def _fresh_state(self) -> dict[str, Any]:
        return {
            "min_instances": self._min_instances,
            "warning_level": self._warning_level,
            "out_control_level": self._out_control_level,
            "sample_count": 1,
            "miss_prob": 1.0,
            "miss_std": 0.0,
            "miss_prob_sd_min": math.inf,
            "miss_prob_min": math.inf,
            "miss_sd_min": math.inf,
            "estimation": 1.0,
            "in_concept_change": False,
            "in_warning_zone": False,
            "delay": 0,
        }

    def update_state(self, value: Any, **kwargs: Any) -> bool:
        val = as_error(value)
        state = self.state

        state["miss_prob"] = state["miss_prob"] + (val - state["miss_prob"]) / state["sample_count"]
        state["miss_std"] = math.sqrt(
            max(0.0, state["miss_prob"] * (1.0 - state["miss_prob"]) / state["sample_count"])
        )
        state["sample_count"] += 1

        state["estimation"] = state["miss_prob"]
        state["in_concept_change"] = False
        state["in_warning_zone"] = False
        state["delay"] = 0

        if state["sample_count"] < state["min_instances"]:
            self.last_drifter_output = state["miss_prob"]
            return False

        if (state["miss_prob"] + state["miss_std"]) <= state["miss_prob_sd_min"]:
            state["miss_prob_min"] = state["miss_prob"]
            state["miss_sd_min"] = state["miss_std"]
            state["miss_prob_sd_min"] = state["miss_prob"] + state["miss_std"]

        if (state["miss_prob"] + state["miss_std"]) > (
            state["miss_prob_min"] + state["out_control_level"] * state["miss_sd_min"]
        ):
            state["sample_count"] = 1
            state["miss_prob"] = 1.0
            state["miss_std"] = 0.0
            state["miss_prob_sd_min"] = math.inf
            state["miss_prob_min"] = math.inf
            state["miss_sd_min"] = math.inf
            state["in_concept_change"] = True
            self.drifted = True
            self.last_drifter_output = state["miss_prob"]
            return True

        if (state["miss_prob"] + state["miss_std"]) > (
            state["miss_prob_min"] + state["warning_level"] * state["miss_sd_min"]
        ):
            state["in_warning_zone"] = True

        self.last_drifter_output = state["miss_prob"]
        return False

    def fit(self, data: Any, prediction: Any = None, **kwargs: Any) -> dfr_ddm:
        return fit_vector_stream(self, data, output_names=["miss_prob"])

    def reset_state(self) -> dfr_ddm:
        self.drifted = False
        self.state = self._fresh_state()
        self.last_drifter_output = None
        self.drifter_output = None
        return self


class dfr_eddm(ErrorBased):
    """Early Drift Detection Method (EDDM) monitoring inter-error distances.

    Extends DDM by tracking the running mean ``p'`` and standard deviation
    ``s'`` of the distance between consecutive classification errors rather than
    only the raw error rate, increasing sensitivity to gradual degradation.
    Because it operates on the model's binary error stream, it targets **real
    concept drift**.

    As the model learns in a stationary environment, the distance between errors
    grows; EDDM tracks the maximum observed ``m2s_max = max(p' + 2 * s')`` and
    evaluates the ratio ``(p' + 2 * s') / m2s_max`` once both ``min_instances``
    and ``min_num_errors`` have been exceeded. A ratio below ``warning_level``
    triggers the warning zone, and a ratio below ``out_control_level`` signals a
    drift and resets the internal statistics. Missing values are treated as
    correct predictions (``0``).

    Parameters:
        min_instances: Minimum number of observations before drift detection is
            enabled (default ``30``).
        min_num_errors: Minimum number of errors observed before checking the
            warning and drift thresholds (default ``30``).
        warning_level: Upper ratio threshold in ``(0, 1]`` for entering the
            warning zone (default ``0.95``).
        out_control_level: Lower ratio threshold in ``(0, 1]`` for signalling a
            drift; must be ``<= warning_level`` (default ``0.9``).

    Attributes:
        drifted: ``bool`` flag set to ``True`` once at least one drift has been
            detected since initialization or the last ``reset_state()``.
        drifter_output: ``pandas.DataFrame`` populated by ``fit()`` with column
            ``mean_distance`` (running mean distance between consecutive errors),
            mirroring R ``heimdall``. The per-step drift flag is returned by
            ``update_state()``, not retained in ``drifter_output``; ``drifted`` holds
            the sticky result.

    References:
        Baena-Garcia, M., del Campo-Avila, J., Fidalgo, R., Bifet, A.,
        Gavalda, R., and Morales-Bueno, R. (2006). Early drift detection method.
        In *Fourth International Workshop on Knowledge Discovery from Data Streams*.

    Porting:
        Mirrors ``dfr_eddm.R`` (``dfr_eddm``). Fidelity: exact.
    """

    def __init__(
        self,
        min_instances: int = 30,
        min_num_errors: int = 30,
        warning_level: float = 0.95,
        out_control_level: float = 0.9,
    ) -> None:
        super().__init__()
        min_instances = check_positive_integer(min_instances, "min_instances", min_value=1)
        min_num_errors = check_positive_integer(min_num_errors, "min_num_errors", min_value=1)
        warning_level = check_probability(warning_level, "warning_level")
        out_control_level = check_probability(out_control_level, "out_control_level")
        if warning_level < out_control_level:
            raise ValueError("warning_level must be greater than or equal to out_control_level")

        self._min_instances = min_instances
        self._min_num_errors = min_num_errors
        self._warning_level = warning_level
        self._out_control_level = out_control_level
        self.reset_state()

    def _fresh_state(self) -> dict[str, Any]:
        return {
            "min_instances": self._min_instances,
            "m_min_num_errors": self._min_num_errors,
            "warning_level": self._warning_level,
            "out_control_level": self._out_control_level,
            "m_last_level": None,
            "m_n": 1,
            "m_num_errors": 0,
            "m_d": 0,
            "m_lastd": 0,
            "m_mean": 0.0,
            "m_std_temp": 0.0,
            "m_m2s_max": 0.0,
            "estimation": 0.0,
            "concept_change": False,
            "in_warning_zone": False,
        }

    def update_state(self, value: Any, **kwargs: Any) -> bool:
        val = as_error(value)
        state = self.state
        state["m_n"] += 1

        if val != 1.0:
            self.last_drifter_output = state["m_mean"]
            return False

        state["delay"] = 0
        state["m_num_errors"] += 1
        state["m_lastd"] = state["m_d"]
        state["m_d"] = state["m_n"] - 1
        distance = state["m_d"] - state["m_lastd"]
        old_mean = state["m_mean"]
        state["m_mean"] = state["m_mean"] + (distance - state["m_mean"]) / state["m_num_errors"]
        state["estimation"] = state["m_mean"]
        state["m_std_temp"] = state["m_std_temp"] + (distance - state["m_mean"]) * (distance - old_mean)
        std = math.sqrt(max(0.0, state["m_std_temp"] / state["m_num_errors"]))
        m2s = state["m_mean"] + 2.0 * std

        if state["m_n"] < state["min_instances"]:
            self.last_drifter_output = state["m_mean"]
            return False

        if m2s > state["m_m2s_max"]:
            state["m_m2s_max"] = m2s
            self.last_drifter_output = state["m_mean"]
            return False

        p = m2s / state["m_m2s_max"]

        if state["m_num_errors"] > state["m_min_num_errors"] and p < state["out_control_level"]:
            state["m_n"] = 1
            state["m_num_errors"] = 0
            state["m_d"] = 0
            state["m_lastd"] = 0
            state["m_mean"] = 0.0
            state["m_std_temp"] = 0.0
            state["m_m2s_max"] = 0.0
            state["estimation"] = 0.0
            state["concept_change"] = False
            self.drifted = True
            self.last_drifter_output = state["m_mean"]
            return True

        if state["m_num_errors"] > state["m_min_num_errors"] and p < state["warning_level"]:
            state["in_warning_zone"] = True
            self.last_drifter_output = state["m_mean"]
            return False

        state["in_warning_zone"] = False
        self.last_drifter_output = state["m_mean"]
        return False

    def fit(self, data: Any, prediction: Any = None, **kwargs: Any) -> dfr_eddm:
        return fit_vector_stream(self, data, output_names=["mean_distance"])

    def reset_state(self) -> dfr_eddm:
        self.drifted = False
        self.state = self._fresh_state()
        self.last_drifter_output = None
        self.drifter_output = None
        return self


class dfr_hddm(ErrorBased):
    """Hoeffding Drift Detection Method (HDDM_A) using Hoeffding's bounds.

    Nonparametric sequential detector based on Hoeffding's inequality that tests
    whether the moving average of a bounded binary error stream has increased
    beyond statistically expected fluctuations. Because it monitors classifier
    errors, it is primarily aimed at **real concept drift**.

    Maintains the running cumulative error count ``total_c`` over ``total_n``
    observations alongside the cut-point estimates ``(c_min, n_min)`` and
    ``(c_max, n_max)``. A drift is reported when the difference between the
    overall mean and the minimum-bound prefix mean exceeds the Hoeffding bound
    at ``drift_confidence``, resetting the statistics. When ``two_side_option``
    is ``True``, a significant decrease in error rate also resets the statistics
    without reporting a drift. Missing values are treated as correct predictions
    (``0``).

    Parameters:
        drift_confidence: Significance level (probability in ``(0, 1)``) for the
            Hoeffding bound triggering a drift (default ``0.001``).
        warning_confidence: Significance level (probability in ``(0, 1)``) for
            entering the warning zone (default ``0.005``).
        two_side_option: If ``True`` (default), also monitors significant error
            decreases and resets the statistics when one occurs; if ``False``,
            monitors only increases.

    Attributes:
        drifted: ``bool`` flag set to ``True`` once at least one drift has been
            detected since initialization or the last ``reset_state()``.
        drifter_output: ``pandas.DataFrame`` populated by ``fit()`` with column
            ``estimation`` (running mean error estimate), mirroring R ``heimdall``.
            The per-step drift flag is returned by ``update_state()``, not retained in
            ``drifter_output``; ``drifted`` holds the sticky result.

    References:
        Frias-Blanco, I., del Campo-Avila, J., Ramos-Jimenez, G., Morales-Bueno, R.,
        Ortiz-Diaz, A., and Caballero-Mota, Y. (2015). Online and nonparametric
        drift detection methods based on Hoeffding's bounds. *IEEE Transactions on
        Knowledge and Data Engineering*, 27(3), 810-823.
        doi:10.1109/TKDE.2014.2345382.

    Porting:
        Mirrors ``dfr_hddm.R`` (``dfr_hddm``). Fidelity: exact.
    """

    def __init__(
        self,
        drift_confidence: float = 0.001,
        warning_confidence: float = 0.005,
        two_side_option: bool = True,
    ) -> None:
        super().__init__()
        drift_confidence = check_probability(drift_confidence, "drift_confidence")
        warning_confidence = check_probability(warning_confidence, "warning_confidence")
        if not isinstance(two_side_option, bool):
            raise TypeError("two_side_option must be a single boolean value")

        self._drift_confidence = drift_confidence
        self._warning_confidence = warning_confidence
        self._two_side_option = two_side_option
        self.reset_state()

    def _fresh_state(self) -> dict[str, Any]:
        return {
            "n_min": 0,
            "c_min": 0.0,
            "total_n": 0,
            "total_c": 0.0,
            "n_max": 0,
            "c_max": 0.0,
            "n_estimation": 0,
            "c_estimation": 0.0,
            "estimation": 0.0,
            "delay": 0,
            "in_warning_zone": False,
            "drift_confidence": self._drift_confidence,
            "warning_confidence": self._warning_confidence,
            "two_side_option": self._two_side_option,
        }

    @staticmethod
    def _mean_incr(c_min: float, n_min: int, total_c: float, total_n: int, confidence: float) -> bool:
        if n_min == total_n:
            return False
        m = ((total_n - n_min) / n_min) * (1.0 / total_n)
        cota = math.sqrt((m / 2.0) * math.log(2.0 / confidence))
        return ((total_c / total_n) - (c_min / n_min)) >= cota

    @staticmethod
    def _mean_decr(c_max: float, n_max: int, total_c: float, total_n: int, confidence: float) -> bool:
        if n_max == total_n:
            return False
        m = ((total_n - n_max) / n_max) * (1.0 / total_n)
        cota = math.sqrt((m / 2.0) * math.log(2.0 / confidence))
        return ((c_max / n_max) - (total_c / total_n)) >= cota

    def update_state(self, value: Any, **kwargs: Any) -> bool:
        val = as_error(value)
        state = self.state
        has_drift = False

        state["total_n"] += 1
        state["total_c"] += val
        if state["n_min"] == 0:
            state["n_min"] = state["total_n"]
            state["c_min"] = state["total_c"]
        if state["n_max"] == 0:
            state["n_max"] = state["total_n"]
            state["c_max"] = state["total_c"]

        cota = math.sqrt(1.0 / (2.0 * state["n_min"]) * math.log(1.0 / state["drift_confidence"]))
        cota1 = math.sqrt(1.0 / (2.0 * state["total_n"]) * math.log(1.0 / state["drift_confidence"]))

        if ((state["c_min"] / state["n_min"]) + cota) >= ((state["total_c"] / state["total_n"]) + cota1):
            state["c_min"] = state["total_c"]
            state["n_min"] = state["total_n"]

        cota = math.sqrt(1.0 / (2.0 * state["n_max"]) * math.log(1.0 / state["drift_confidence"]))
        if ((state["c_max"] / state["n_max"]) - cota) <= ((state["total_c"] / state["total_n"]) - cota1):
            state["c_max"] = state["total_c"]
            state["n_max"] = state["total_n"]

        if self._mean_incr(
            state["c_min"], state["n_min"], state["total_c"], state["total_n"], state["drift_confidence"]
        ):
            state["n_estimation"] = state["total_n"] - state["n_min"]
            state["c_estimation"] = state["total_c"] - state["c_min"]
            state["n_min"] = 0
            state["n_max"] = 0
            state["total_n"] = 0
            state["c_min"] = 0.0
            state["c_max"] = 0.0
            state["total_c"] = 0.0
            state["in_warning_zone"] = False
            has_drift = True
            self.drifted = True
        elif self._mean_incr(
            state["c_min"], state["n_min"], state["total_c"], state["total_n"], state["warning_confidence"]
        ):
            state["in_warning_zone"] = True
        else:
            state["in_warning_zone"] = False

        if state["two_side_option"] and self._mean_decr(
            state["c_max"], state["n_max"], state["total_c"], state["total_n"], state["drift_confidence"]
        ):
            state["n_estimation"] = state["total_n"] - state["n_max"]
            state["c_estimation"] = state["total_c"] - state["c_max"]
            state["n_min"] = 0
            state["n_max"] = 0
            state["total_n"] = 0
            state["c_min"] = 0.0
            state["c_max"] = 0.0
            state["total_c"] = 0.0

        if state["total_n"] > 0:
            state["estimation"] = state["total_c"] / state["total_n"]
            state["delay"] = state["total_n"]

        self.last_drifter_output = state["estimation"]
        return has_drift

    def fit(self, data: Any, prediction: Any = None, **kwargs: Any) -> dfr_hddm:
        return fit_vector_stream(self, data, output_names=["estimation"])

    def reset_state(self) -> dfr_hddm:
        self.drifted = False
        self.state = self._fresh_state()
        self.last_drifter_output = None
        self.drifter_output = None
        return self


class dfr_ecdd(ErrorBased):
    """EWMA for Concept Drift Detection (ECDD) control chart on error streams.

    Applies an exponentially weighted moving average (EWMA) control chart to a
    binary classification error stream to detect increases in the error rate.
    Because it monitors predictive errors directly, it is designed for **real
    concept drift**.

    Updates the running error rate ``p`` and the EWMA statistic
    ``Z_t = (1 - lambda_) * Z_{t-1} + lambda_ * x_t`` together with its
    time-dependent standard deviation ``sigma_Z``. Once more than
    ``min_run_instances`` observations have been seen, a drift is signalled and
    the chart restarts when ``Z_t > p + L(p) * sigma_Z``, where ``L(p)`` is the
    published polynomial control limit calibrated to the desired
    ``average_run_length``. Missing values are treated as correct predictions
    (``0``).

    Parameters:
        lambda_: EWMA smoothing parameter in ``(0, 1]`` controlling the weight
            placed on recent observations (default ``0.2``).
        min_run_instances: Minimum number of observations before checking the
            control limit (default ``30``).
        average_run_length: Desired Average Run Length (ARL, expected number of
            observations between false alarms), in ``[1, 1000]``. Published
            control-limit polynomials are defined for 100, 400, and 1000;
            intermediate values use the next bracket up (default ``400``).

    Attributes:
        drifted: ``bool`` flag set to ``True`` once at least one drift has been
            detected since initialization or the last ``reset_state()``.
        drifter_output: ``pandas.DataFrame`` populated by ``fit()`` with column
            ``Z`` (EWMA statistic at each step), mirroring R ``heimdall``. The
            per-step drift flag is returned by ``update_state()``, not retained in
            ``drifter_output``; ``drifted`` holds the sticky result.

    References:
        Ross, G. J., Adams, N. M., Tasoulis, D. K., and Hand, D. J. (2012).
        Exponentially weighted moving average charts for detecting concept drift.
        *Pattern Recognition Letters*, 33(2), 191-198.
        doi:10.1016/j.patrec.2011.08.019.

    Porting:
        Mirrors ``dfr_ecdd.R`` (``dfr_ecdd``). Fidelity: exact.
    """

    def __init__(
        self,
        lambda_: float = 0.2,
        min_run_instances: int = 30,
        average_run_length: int = 400,
    ) -> None:
        super().__init__()
        lambda_ = check_probability(lambda_, "lambda_")
        min_run_instances = check_positive_integer(min_run_instances, "min_run_instances", min_value=1)
        average_run_length = check_positive_integer(average_run_length, "average_run_length", min_value=1)
        if average_run_length > 1000:
            raise ValueError("average_run_length must be lower than or equal to 1000")

        self._lambda = lambda_
        self._min_run_instances = min_run_instances
        self._average_run_length = average_run_length
        self.reset_state()

    def _fresh_state(self) -> dict[str, Any]:
        return {
            "size": 0,
            "p": 0.0,
            "last_p": None,
            "Z": 0.0,
            "last_Z": None,
            "lambda": self._lambda,
            "min_run_instances": self._min_run_instances,
            "average_run_length": self._average_run_length,
        }

    def update_state(self, value: Any, **kwargs: Any) -> bool:
        val = as_error(value)
        state = self.state

        state["size"] += 1
        state["last_p"] = state["p"]
        state["p"] = state["last_p"] + (val - state["last_p"]) / state["size"]
        state["last_Z"] = state["Z"]
        lam = state["lambda"]
        state["Z"] = (1.0 - lam) * state["last_Z"] + lam * val

        z_out = state["Z"]
        if state["size"] > state["min_run_instances"]:
            p = state["p"]
            error_rate_variance = p * (1.0 - p)
            z_variance = math.sqrt(
                abs((lam / (2.0 - lam)) * (1.0 - (1.0 - lam) ** (2 * state["size"])) * error_rate_variance)
            )
            arl = state["average_run_length"]
            if arl <= 100:
                control_limit = 2.76 - 6.23 * p + 18.12 * (p ** 3) - 312.45 * (p ** 5) + 1002.18 * (p ** 7)
            elif arl <= 400:
                control_limit = 3.97 - 6.56 * p + 48.73 * (p ** 3) - 330.13 * (p ** 5) + 848.18 * (p ** 7)
            else:
                control_limit = 1.17 + 7.56 * p - 21.24 * (p ** 3) + 112.12 * (p ** 5) - 987.23 * (p ** 7)

            if state["Z"] > (p + control_limit * z_variance):
                self.state = self._fresh_state()
                self.drifted = True
                self.last_drifter_output = z_out
                return True

        self.last_drifter_output = z_out
        return False

    def fit(self, data: Any, prediction: Any = None, **kwargs: Any) -> dfr_ecdd:
        return fit_vector_stream(self, data, output_names=["Z"])

    def reset_state(self) -> dfr_ecdd:
        self.drifted = False
        self.state = self._fresh_state()
        self.last_drifter_output = None
        self.drifter_output = None
        return self


class dfr_cusum(ErrorBased):
    """Cumulative Sum (CUSUM) detector for binary classification error streams.

    Sequential change-detection procedure that accumulates positive deviations
    above the running error rate, ``g_t = max(0, g_{t-1} + x_t - x_mean - delta)``,
    and raises a drift alarm when ``g_t > lambda_`` after at least
    ``min_instances`` observations. Because it operates on a classifier's binary
    error stream, it targets **real concept drift**.

    Following the MOA ``CusumDM`` formulation, the statistic reacts to any
    sustained increase in the error rate regardless of its baseline level and
    resets from scratch after reporting a drift. Missing values are treated as
    correct predictions (``0``).

    Parameters:
        lambda_: Non-negative detection threshold applied to the cumulative sum
            ``g``; smaller values react faster at the cost of more false alarms
            (default ``50.0``).
        delta: Non-negative tolerance subtracted at each step, representing the
            acceptable increase in error rate (default ``0.005``).
        min_instances: Minimum number of observations before a drift can be
            reported (default ``30``).

    Attributes:
        drifted: ``bool`` flag set to ``True`` once at least one drift has been
            detected since initialization or the last ``reset_state()``.
        drifter_output: ``pandas.DataFrame`` populated by ``fit()`` with column
            ``g`` (cumulative sum statistic at each step), mirroring R ``heimdall``.
            The per-step drift flag is returned by ``update_state()``, not retained in
            ``drifter_output``; ``drifted`` holds the sticky result.

    References:
        Muthukrishnan, S., Berg, E., and Wu, Y. (2007). Sequential change detection
        on data streams. In *Seventh IEEE International Conference on Data Mining
        Workshops (ICDMW 2007)*. doi:10.1109/ICDMW.2007.89.

    Porting:
        Mirrors ``dfr_cusum.R`` (``dfr_cusum``). Fidelity: exact.
    """

    def __init__(
        self,
        lambda_: float = 50.0,
        delta: float = 0.005,
        min_instances: int = 30,
    ) -> None:
        super().__init__()
        lambda_ = check_number(lambda_, "lambda_", min_value=0.0)
        delta = check_number(delta, "delta", min_value=0.0)
        min_instances = check_positive_integer(min_instances, "min_instances", min_value=1)

        self._lambda = lambda_
        self._delta = delta
        self._min_instances = min_instances
        self.reset_state()

    def _fresh_state(self) -> dict[str, Any]:
        return {
            "lambda": self._lambda,
            "delta": self._delta,
            "min_instances": self._min_instances,
            "n": 0,
            "x_mean": 0.0,
            "g": 0.0,
        }

    def update_state(self, value: Any, **kwargs: Any) -> bool:
        val = as_error(value)
        state = self.state
        state["n"] += 1
        state["x_mean"] = state["x_mean"] + (val - state["x_mean"]) / state["n"]
        state["g"] = max(0.0, state["g"] + val - state["x_mean"] - state["delta"])

        g_out = state["g"]
        if state["n"] >= state["min_instances"] and state["g"] > state["lambda"]:
            self.state = self._fresh_state()
            self.drifted = True
            self.last_drifter_output = g_out
            return True

        self.last_drifter_output = g_out
        return False

    def fit(self, data: Any, prediction: Any = None, **kwargs: Any) -> dfr_cusum:
        return fit_vector_stream(self, data, output_names=["g"])

    def reset_state(self) -> dfr_cusum:
        self.drifted = False
        self.state = self._fresh_state()
        self.last_drifter_output = None
        self.drifter_output = None
        return self
