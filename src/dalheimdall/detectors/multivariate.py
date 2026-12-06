"""Classic multivariate distribution-based (virtual concept drift) detectors.

Mirrors ``dfr_kldist.R`` and ``dfr_aedd.R`` from the R ``heimdall`` package.
"""
from __future__ import annotations

import math
import warnings
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
from pydaltoolbox import AutoencBaseE, AutoencBaseEd

from ..base import MvDistBased
from ..utils import (
    bonferroni_pvalue,
    check_number,
    check_positive_integer,
    check_probability,
    check_window_type,
    column_pvalues,
    fit_row_stream,
    select_features,
    trim_window,
)

__all__ = ["dfr_aedd", "dfr_kldist"]


def _kldist_divergence(history: pd.DataFrame, recent: pd.DataFrame, breaks: int) -> float:
    """Symmetrised KL (Jeffreys) divergence between two binned DataFrames."""
    features = [
        c
        for c in history.columns
        if c in recent.columns and pd.api.types.is_numeric_dtype(history[c])
    ]
    if not features:
        return math.nan

    smoothing = 0.005
    divergence = 0.0
    for feat in features:
        h_vals = history[feat].to_numpy(dtype=float)
        r_vals = recent[feat].to_numpy(dtype=float)
        combined = np.concatenate([h_vals, r_vals])
        finite = combined[np.isfinite(combined)]
        if finite.size == 0:
            continue
        vmin = float(np.min(finite))
        vmax = float(np.max(finite))
        if vmin == vmax:
            continue

        # Equal-width, right-closed bins over joint range matching R's findInterval(..., left.open=TRUE)
        inner_edges = np.linspace(vmin, vmax, breaks + 1)[1:-1]

        def _bin_counts(arr: np.ndarray, edges: np.ndarray = inner_edges) -> np.ndarray:
            clean = arr[~np.isnan(arr)]
            bins = np.searchsorted(edges, clean, side="left")
            return np.bincount(bins, minlength=breaks).astype(float)

        expected = _bin_counts(h_vals) / len(h_vals)
        observed = _bin_counts(r_vals) / len(r_vals)

        p = (observed + smoothing) / (1.0 + breaks * smoothing)
        q = (expected + smoothing) / (1.0 + breaks * smoothing)
        divergence += float(np.sum((p - q) * np.log(p / q)))

    return divergence / breaks / len(features)


class dfr_kldist(MvDistBased):
    """Symmetrised Kullback-Leibler (Jeffreys) divergence drift detector.

    Multivariate window-based detector that compares the reference (oldest) and
    recent (newest) halves of a window through the symmetrised Kullback-Leibler
    (Jeffreys) divergence ``sum((p - q) * log(p / q))`` of their equal-width
    binned empirical distributions across all monitored numeric columns. Because
    it monitors the input feature distribution rather than model errors, it
    targets **virtual concept drift**.

    For each monitored feature, ``breaks`` equal-width bins are constructed over
    the joint range of both halves, bin proportions are additively smoothed
    (``0.005``) to avoid division by zero, and the resulting divergences are
    averaged over bins and features. A drift is signalled when the score reaches
    or exceeds ``threshold``, trimming the window to its recent half. Rows whose
    monitored values are all missing are skipped.

    Parameters:
        target_feat: Column name or sequence of column names to monitor, or
            ``None`` to monitor every numeric column (default ``None``).
        window_size: Total number of rows held by the window, split into equal
            reference and recent halves (default ``100``).
        threshold: Non-negative drift threshold applied to the averaged
            divergence score (default ``0.12``).
        window_type: Window policy: ``"sliding"`` (default) or ``"anchored"``.
        breaks: Number of equal-width bins used to discretise each feature
            (default ``20``).
        monitoring_step: Number of rows between consecutive divergence
            evaluations (default ``1``).
        data: Optional initial data (DataFrame or array-like) to pre-populate
            the window and avoid cold start (default ``None``).

    Attributes:
        drifted: ``bool`` flag set to ``True`` once at least one drift has been
            detected since initialization or the last ``reset_state()``.
        drifter_output: ``pandas.DataFrame`` populated by ``fit()`` with column
            ``divergence`` (averaged Jeffreys divergence) and ``drift`` (boolean
            drift indicator).

    References:
        Kullback, S., and Leibler, R. A. (1951). On information and sufficiency.
        *The Annals of Mathematical Statistics*, 22(1), 79-86.
        doi:10.1214/aoms/1177729694.

    Porting:
        Mirrors ``dfr_kldist.R`` (``dfr_kldist``). Fidelity: exact.
    """

    def __init__(
        self,
        target_feat: str | Sequence[str] | None = None,
        window_size: int = 100,
        threshold: float = 0.12,
        window_type: str = "sliding",
        breaks: int = 20,
        monitoring_step: int = 1,
        data: Any = None,
    ) -> None:
        super().__init__(target_feat=target_feat)
        window_size = check_positive_integer(window_size, "window_size", min_value=2)
        breaks = check_positive_integer(breaks, "breaks", min_value=2)
        monitoring_step = check_positive_integer(monitoring_step, "monitoring_step", min_value=1)
        threshold = check_number(threshold, "threshold", min_value=0.0)
        window_type = check_window_type(window_type)

        self._window_size = window_size
        self._threshold = threshold
        self._window_type = window_type
        self._breaks = breaks
        self._monitoring_step = monitoring_step

        self.reset_state()

        if data is not None:
            df = data if isinstance(data, pd.DataFrame) else pd.DataFrame(data)
            for i in range(len(df)):
                self._append(df.iloc[[i]])
            if self.state["window"] is not None:
                self.state["window"] = trim_window(
                    self.state["window"], self._window_size, self._window_type
                )

    def _fresh_state(self) -> dict[str, Any]:
        return {
            "window_size": self._window_size,
            "threshold": self._threshold,
            "window_type": self._window_type,
            "breaks": self._breaks,
            "monitoring_step": self._monitoring_step,
            "n": 0,
            "divergence": math.nan,
            "features": None,
            "window": None,
        }

    def _append(self, value: Any) -> bool:
        state = self.state
        row = select_features(value, target_feat=self.target_feat)
        if state["features"] is None:
            state["features"] = list(row.keys())
        vals = [row.get(c, math.nan) for c in state["features"]]
        if all(math.isnan(v) for v in vals):
            return False
        row_arr = np.asarray([vals], dtype=float)
        if state["window"] is None:
            state["window"] = row_arr
        else:
            state["window"] = np.vstack([state["window"], row_arr])
        return True

    def update_state(self, value: Any, **kwargs: Any) -> bool:
        state = self.state
        self.last_drifter_output = math.nan
        state["n"] += 1

        if not self._append(value):
            return False

        state["window"] = trim_window(state["window"], state["window_size"], state["window_type"])
        if state["window"].shape[0] < state["window_size"]:
            return False

        if (state["n"] % state["monitoring_step"]) != 0:
            return False

        half = state["window_size"] // 2
        cols = state["features"]
        history_df = pd.DataFrame(state["window"][:half], columns=cols)
        recent_df = pd.DataFrame(state["window"][-half:], columns=cols)

        div = _kldist_divergence(history_df, recent_df, state["breaks"])
        state["divergence"] = div
        self.last_drifter_output = div

        if not math.isnan(div) and div >= state["threshold"]:
            state["window"] = state["window"][-half:]
            self.drifted = True
            return True

        return False

    def fit(self, data: Any, prediction: Any = None, **kwargs: Any) -> dfr_kldist:
        if not isinstance(data, pd.DataFrame):
            arr = np.asarray(data)
            data = pd.DataFrame({"V1": arr.ravel()}) if arr.ndim == 1 else pd.DataFrame(arr)
        return fit_row_stream(self, data, output_names=["divergence"])

    def reset_state(self) -> dfr_kldist:
        self.drifted = False
        self.state = self._fresh_state()
        self.last_drifter_output = None
        self.drifter_output = None
        return self


def _default_autoencoder() -> Callable[..., Any]:
    try:
        from pydaltoolboxdp import AutoencEd

        return AutoencEd
    except ImportError as exc:
        raise ImportError(
            "dfr_aedd(): the default autoencoder needs 'pydaltoolboxdp'. "
            "Install it or pass an explicit 'ae_class'."
        ) from exc


class dfr_aedd(MvDistBased):
    """Autoencoder-Based Drift Detection (AEDD) for multivariate streams.

    Unsupervised multivariate detector that trains an autoencoder on the
    reference (oldest) half of a window and compares the resulting
    reconstruction errors (for encoder-decoder models, ``AutoencBaseEd``) or
    latent representations (for encoder models, ``AutoencBaseE``) between the
    reference and recent halves using one of seven criteria. Because it monitors
    changes in the multivariate input distribution without labels, it targets
    **virtual concept drift**.

    Inputs are expected in ``[0, 1]`` (out-of-range values are clipped with a
    one-time warning). The autoencoder is fitted when the window first fills and
    retrained after every detected drift or whenever new columns appear. When
    ``column_threshold`` is ``None``, hypothesis-test criteria combine
    per-column p-values via Bonferroni correction; otherwise, a drift is
    signalled when the proportion of individually flagged columns strictly
    exceeds ``column_threshold``.

    Parameters:
        encoding_size: Latent representation dimensionality passed to the
            autoencoder constructor.
        ae_class: Autoencoder class/constructor accepting ``input_size``,
            ``encoding_size``, and ``ae_params``, producing an object inheriting
            from ``pydaltoolbox.AutoencBaseEd`` or ``AutoencBaseE``. When
            ``None`` (default), uses ``pydaltoolboxdp.AutoencEd``.
        ae_params: Optional mapping of keyword arguments forwarded to
            ``ae_class``, plus ``error_function`` (``"mae"`` or ``"rmse"``,
            default ``"mae"``) for summarising row reconstruction errors
            (default ``None`` uses ``batch_size=32``, ``num_epochs=1000``,
            ``learning_rate=0.001``, ``error_function="mae"``).
        window_size: Number of rows kept by the window, split into equal
            reference and recent halves (default ``100``).
        window_type: Window policy: ``"sliding"`` (default) or ``"anchored"``.
        monitoring_step: Number of rows between consecutive checks; ``None``
            defaults to ``max(1, window_size // 2)`` (default ``None``).
        criteria: Drift comparison criterion: one of ``"mann_whitney"``
            (default), ``"kolmogorov_smirnov"``, ``"levene"``, ``"psi"``,
            ``"parametric_threshold"``, ``"nonparametric_threshold"``, or
            ``"diff_threshold"``.
        alpha: Significance level in ``(0, 1)`` for hypothesis-test criteria
            (``"mann_whitney"``, ``"kolmogorov_smirnov"``, ``"levene"``;
            default ``0.01``).
        threshold: Non-negative raw threshold for ``"psi"`` and
            ``"diff_threshold"`` criteria (default ``0.01``).
        column_threshold: Optional proportion in ``[0, 1]`` of flagged columns
            required to declare a drift, or ``None`` to aggregate across columns
            (default ``None``).
        target_feat: Column name or sequence of column names to monitor, or
            ``None`` to monitor every numeric column (default ``None``).

    Attributes:
        drifted: ``bool`` flag set to ``True`` once at least one drift has been
            detected since initialization or the last ``reset_state()``.
        drifter_output: ``pandas.DataFrame`` populated by ``fit()`` containing
            the per-step reconstruction error columns (for ``AutoencBaseEd``) or
            latent columns ``V1..Vk`` (for ``AutoencBaseE``) on evaluated steps,
            along with ``drift`` (boolean drift indicator).

    References:
        Kaminskyi, D., Li, B., and Muller, E. (2022). Reconstruction-based
        unsupervised drift detection over multivariate streaming data. In
        *2022 IEEE International Conference on Data Mining Workshops (ICDMW)*.
        doi:10.1109/ICDMW58026.2022.00109.

    Porting:
        Mirrors ``dfr_aedd.R`` (``dfr_aedd``). Fidelity: exact.
    """

    _VALID_CRITERIA = (
        "mann_whitney",
        "kolmogorov_smirnov",
        "levene",
        "psi",
        "parametric_threshold",
        "nonparametric_threshold",
        "diff_threshold",
    )

    def __init__(
        self,
        encoding_size: int,
        ae_class: Callable[..., Any] | None = None,
        ae_params: Mapping[str, Any] | None = None,
        window_size: int = 100,
        window_type: str = "sliding",
        monitoring_step: int | None = None,
        criteria: str = "mann_whitney",
        alpha: float = 0.01,
        threshold: float = 0.01,
        column_threshold: float | None = None,
        target_feat: str | Sequence[str] | None = None,
    ) -> None:
        super().__init__(target_feat=target_feat)
        if criteria not in self._VALID_CRITERIA:
            raise ValueError(f"criteria must be one of {self._VALID_CRITERIA}, got '{criteria}'")
        alpha = check_probability(alpha, "alpha")
        threshold = check_number(threshold, "threshold", min_value=0.0)
        if column_threshold is not None:
            column_threshold = check_probability(column_threshold, "column_threshold")
        encoding_size = check_positive_integer(encoding_size, "encoding_size", min_value=1)
        window_size = check_positive_integer(window_size, "window_size", min_value=2)
        if monitoring_step is None:
            monitoring_step = max(1, window_size // 2)
        monitoring_step = check_positive_integer(monitoring_step, "monitoring_step", min_value=1)
        window_type = check_window_type(window_type)

        params = (
            dict(ae_params)
            if ae_params is not None
            else {"batch_size": 32, "num_epochs": 1000, "learning_rate": 0.001, "error_function": "mae"}
        )
        error_function = params.pop("error_function", "mae")
        if error_function not in ("mae", "rmse"):
            raise ValueError(f"error_function must be 'mae' or 'rmse', got '{error_function}'")

        if ae_class is None:
            ae_class = _default_autoencoder()

        self.ae_class = ae_class
        self.error_function: str = error_function
        self.ae_params: dict[str, Any] = params
        self.alpha: float = alpha
        self.threshold: float = threshold
        self.column_threshold: float | None = column_threshold
        self.encoding_size: int = encoding_size
        self.window_type: str = window_type
        self._window_size: int = window_size
        self._monitoring_step: int = monitoring_step
        self._criteria: str = criteria
        self._warned_clipping: bool = False
        self.reset_state()

    def _fresh_state(self) -> dict[str, Any]:
        return {
            "window_size": self._window_size,
            "window_type": self.window_type,
            "monitoring_step": self._monitoring_step,
            "criteria": self._criteria,
            "data": None,
            "n": 0,
            "autoencoder": None,
            "is_fitted": False,
        }

    def _build_autoencoder(self, input_size: int) -> Any:
        return self.ae_class(input_size=input_size, encoding_size=self.encoding_size, **self.ae_params)

    @staticmethod
    def _column_flags(
        history: pd.DataFrame,
        recent: pd.DataFrame,
        criteria: str,
        alpha: float,
        threshold: float,
        breaks: int,
    ) -> list[bool | None]:
        if criteria in ("mann_whitney", "kolmogorov_smirnov", "levene"):
            pvals = column_pvalues(history, recent, criteria)
            return [None if math.isnan(p) else (p < alpha) for p in pvals.values()]

        features = [c for c in history.columns if c in recent.columns]
        flags: list[bool | None] = []
        for feat in features:
            h = history[feat].to_numpy(dtype=float)
            r = recent[feat].to_numpy(dtype=float)
            if np.all(np.isnan(h)) or np.all(np.isnan(r)):
                flags.append(None)
                continue
            if criteria == "psi":
                div = _kldist_divergence(history[[feat]], recent[[feat]], breaks)
                flags.append(None if math.isnan(div) else (div >= threshold))
            elif criteria == "parametric_threshold":
                sd_h = float(np.nanstd(h, ddof=1)) if np.sum(~np.isnan(h)) > 1 else math.nan
                if math.isnan(sd_h):
                    flags.append(None)
                else:
                    flags.append(abs(float(np.nanmean(r))) >= abs(float(np.nanmean(h))) + 3.0 * sd_h)
            elif criteria == "nonparametric_threshold":
                top = float(np.nanquantile(h, 0.99))
                flags.append(abs(float(np.nanmedian(r))) >= top)
            else:  # diff_threshold
                diff = float(np.nanmedian(r - h))
                flags.append(None if math.isnan(diff) else (diff >= threshold))
        return flags

    def update_state(self, value: Any, **kwargs: Any) -> bool:
        state = self.state
        self.last_drifter_output = None
        has_drift = False

        row = select_features(value, target_feat=self.target_feat)
        row_df = pd.DataFrame([row])

        arr = row_df.to_numpy(dtype=float)
        if np.any(~np.isnan(arr) & ((arr > 1.0) | (arr < 0.0))):
            if not self._warned_clipping:
                warnings.warn(
                    "dfr_aedd: values outside [0, 1] were clipped. Normalize the data "
                    "(e.g., with pydaltoolbox.MinMax()) before feeding the detector.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                self._warned_clipping = True
            row_df = row_df.clip(lower=0.0, upper=1.0)

        if state["data"] is not None:
            missing_in_hist = [c for c in row_df.columns if c not in state["data"].columns]
            if missing_in_hist:
                warnings.warn(
                    "dfr_aedd: Some categories present in most recent data are not on the "
                    "history dataset. Creating zero columns.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                for col in missing_in_hist:
                    state["data"][col] = 0.0
                state["is_fitted"] = False
            missing_in_rec = [c for c in state["data"].columns if c not in row_df.columns]
            for col in missing_in_rec:
                row_df[col] = 0.0
            row_df = row_df[list(state["data"].columns)]
            combined = pd.concat([state["data"], row_df], ignore_index=True)
        else:
            combined = row_df.reset_index(drop=True)

        state["data"] = trim_window(combined, state["window_size"], state["window_type"])
        state["n"] += 1
        if state["n"] >= state["monitoring_step"]:
            state["n"] = 0
        else:
            return False

        if len(state["data"]) < state["window_size"]:
            return False

        half = state["window_size"] // 2
        ref_win = state["data"].iloc[-state["window_size"] :].reset_index(drop=True)
        hist_win = ref_win.iloc[:half].reset_index(drop=True)
        rec_win = ref_win.iloc[-half:].reset_index(drop=True)

        if not state["is_fitted"]:
            ae = self._build_autoencoder(input_size=state["data"].shape[1])
            ae.fit(hist_win)
            state["autoencoder"] = ae
            state["is_fitted"] = True

        ae = state["autoencoder"]
        hist_out = pd.DataFrame(ae.transform(hist_win))
        rec_out = pd.DataFrame(ae.transform(rec_win))

        if isinstance(ae, AutoencBaseEd):
            hist_err = hist_out.to_numpy(dtype=float) - hist_win.to_numpy(dtype=float)
            rec_err = rec_out.to_numpy(dtype=float) - rec_win.to_numpy(dtype=float)
            self.last_drifter_output = pd.DataFrame([rec_err[-1]], columns=rec_win.columns)
            if self.error_function == "rmse":
                hist_marker = pd.DataFrame({"V1": np.sqrt(np.mean(hist_err ** 2, axis=1))})
                rec_marker = pd.DataFrame({"V1": np.sqrt(np.mean(rec_err ** 2, axis=1))})
            else:
                hist_marker = pd.DataFrame({"V1": np.mean(np.abs(hist_err), axis=1)})
                rec_marker = pd.DataFrame({"V1": np.mean(np.abs(rec_err), axis=1)})
        elif isinstance(ae, AutoencBaseE):
            hist_marker = hist_out.copy()
            rec_marker = rec_out.copy()
            hist_marker.columns = [f"V{i + 1}" for i in range(hist_marker.shape[1])]
            rec_marker.columns = [f"V{i + 1}" for i in range(rec_marker.shape[1])]
            self.last_drifter_output = rec_marker.iloc[[-1]].reset_index(drop=True)
        else:
            raise TypeError(
                "dfr_aedd(): unsupported autoencoder class. Expected a subclass of "
                "pydaltoolbox.AutoencBaseEd or pydaltoolbox.AutoencBaseE."
            )

        criteria = state["criteria"]
        breaks = max(2, state["window_size"] // 5)

        if self.column_threshold is not None:
            flags = self._column_flags(
                hist_marker, rec_marker, criteria, self.alpha, self.threshold, breaks
            )
            evaluated = [f for f in flags if f is not None]
            has_drift = len(evaluated) > 0 and (sum(evaluated) / len(evaluated)) > self.column_threshold
        elif criteria in ("mann_whitney", "kolmogorov_smirnov", "levene"):
            p_val = bonferroni_pvalue(column_pvalues(hist_marker, rec_marker, criteria))
            has_drift = not math.isnan(p_val) and (p_val < self.alpha)
        elif criteria == "psi":
            div = _kldist_divergence(hist_marker, rec_marker, breaks)
            has_drift = not math.isnan(div) and (div >= self.threshold)
        elif criteria == "parametric_threshold":
            mean_h = abs(float(hist_marker.mean().mean()))
            sd_h = abs(float(hist_marker.std(ddof=1).mean()))
            mean_r = abs(float(rec_marker.mean().mean()))
            has_drift = mean_r >= (mean_h + 3.0 * sd_h)
        elif criteria == "nonparametric_threshold":
            top_limit = float(np.nanquantile(hist_marker.to_numpy(dtype=float).ravel(), 0.99))
            med_r = abs(float(rec_marker.median().median()))
            has_drift = med_r >= top_limit
        elif criteria == "diff_threshold":
            diff = float(np.nanmedian(rec_marker.to_numpy(dtype=float) - hist_marker.to_numpy(dtype=float)))
            has_drift = not math.isnan(diff) and (diff >= self.threshold)

        if has_drift:
            self.drifted = True
            state["is_fitted"] = False
        return bool(has_drift)

    def fit(self, data: Any, prediction: Any = None, **kwargs: Any) -> dfr_aedd:
        df = data if isinstance(data, pd.DataFrame) else pd.DataFrame(data)
        if self.state["data"] is not None and len(self.state["data"]) > 0:
            missing_in_rec = [c for c in self.state["data"].columns if c not in df.columns]
            if missing_in_rec:
                warnings.warn(
                    "dfr_aedd: Some categories present in history data are not on the "
                    "most recent dataset. Creating zero columns.",
                    RuntimeWarning,
                    stacklevel=2,
                )
        return fit_row_stream(self, df)

    def reset_state(self) -> dfr_aedd:
        self.drifted = False
        self.state = self._fresh_state()
        self.last_drifter_output = None
        self.drifter_output = None
        return self
