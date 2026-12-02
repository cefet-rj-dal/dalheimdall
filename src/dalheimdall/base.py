"""Core Experiment Line base classes for drift detection and adaptation.

Mirrors ``ac_drifter.R`` and ``ac_drift_workflow.R`` from the R ``heimdall`` package.
"""
from __future__ import annotations

import copy
import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
from pydaltoolbox import DalBase

from .utils import (
    as_binary,
    check_positive_integer,
    check_target_feat,
    fit_row_stream,
    fit_vector_stream,
)

__all__ = [
    "DfrInactive",
    "DfrMultiCriteria",
    "DfrPassive",
    "DistBased",
    "DriftWorkflow",
    "Drifter",
    "Dummy",
    "ErrorBased",
    "MvDistBased",
    "drift_step",
]


class Drifter(DalBase):
    """Ancestor class for all concept drift detectors.

    Every detector in ``dalheimdall`` follows the same Experiment Line contract:

    * :meth:`update_state` processes a single observation, updates internal state
      in-place, and returns ``bool`` indicating whether a drift was detected in
      **that call**.
    * :attr:`drifted` is sticky: it remains ``True`` after the first detection
      until :meth:`reset_state` is called.
    * :meth:`reset_state` returns the detector to its initial state and returns ``self``.
    * :meth:`fit` processes a full stream and populates :attr:`drifter_output`
      (a ``pandas.DataFrame`` with one row per observation).

    Porting:
        Mirrors ``ac_drifter.R`` (``drifter``). Fidelity: adapted.
        - Idiomatic-Python API: ``update_state(value)`` mutates ``self`` in-place and
          returns ``bool`` instead of R's ``list(obj = obj, drift = ...)``.
    """

    def __init__(self) -> None:
        self.drifted: bool = False
        self.state: dict[str, Any] = {}
        self.last_drifter_output: Any = None
        self.drifter_output: pd.DataFrame | None = None

    def reset_state(self) -> Drifter:
        """Reset the detector to its initial state."""
        self.drifted = False
        self.state = {}
        self.last_drifter_output = None
        self.drifter_output = None
        return self

    def update_state(self, value: Any, **kwargs: Any) -> bool:
        """Update detector state with a single observation."""
        return bool(self.drifted)

    def fit(self, data: Any, prediction: Any = None, **kwargs: Any) -> Drifter:
        """Process a batch or stream of observations."""
        return self

    def drifter_input(self, ctx: Mapping[str, Any]) -> dict[str, Any]:
        """Build the monitored signal from a prepared batch context.

        Returns a dict with ``value`` (signal passed to ``fit()``) and ``rows``
        (0-based row indices covered by ``value``).
        """
        features = ctx["features"]
        return {"value": features, "rows": list(range(len(features)))}


class Dummy(Drifter):
    """Ancestor class for baseline detectors that ignore the monitored signal.

    Porting:
        Mirrors ``ac_drifter.R`` (``dummy``). Fidelity: exact.
    """


class DfrInactive(Dummy):
    """Inactive dummy detector that never reports a drift.

    Useful as a lower baseline when evaluating adaptation strategies.

    Porting:
        Mirrors ``ac_drifter.R`` (``dfr_inactive``). Fidelity: exact.
    """

    def update_state(self, value: Any, **kwargs: Any) -> bool:
        self.last_drifter_output = None
        return False

    def fit(self, data: Any, prediction: Any = None, **kwargs: Any) -> DfrInactive:
        if isinstance(data, pd.DataFrame) or (isinstance(data, np.ndarray) and data.ndim == 2):
            return fit_row_stream(self, data)
        return fit_vector_stream(self, data)

    def reset_state(self) -> DfrInactive:
        self.drifted = False
        self.last_drifter_output = None
        self.drifter_output = None
        return self


class DfrPassive(Dummy):
    """Passive dummy detector that always reports a drift.

    Useful as an upper baseline that forces model retraining on every batch.

    Porting:
        Mirrors ``ac_drifter.R`` (``dfr_passive``). Fidelity: exact.
    """

    def update_state(self, value: Any, **kwargs: Any) -> bool:
        self.last_drifter_output = None
        self.drifted = True
        return True

    def fit(self, data: Any, prediction: Any = None, **kwargs: Any) -> DfrPassive:
        if isinstance(data, pd.DataFrame) or (isinstance(data, np.ndarray) and data.ndim == 2):
            return fit_row_stream(self, data)
        return fit_vector_stream(self, data)

    def reset_state(self) -> DfrPassive:
        self.drifted = False
        self.last_drifter_output = None
        self.drifter_output = None
        return self


class ErrorBased(Drifter):
    """Base class for error-based (supervised / real concept drift) detectors.

    Monitors binary prediction residuals where ``1`` (or ``True``) denotes an error
    and ``0`` (or ``False``) denotes a correct prediction. Missing values are treated
    as correct predictions.

    Porting:
        Mirrors ``ac_drifter.R`` (``error_based``). Fidelity: exact.
    """

    def drifter_input(self, ctx: Mapping[str, Any]) -> dict[str, Any]:
        model = ctx["model"]
        features = ctx["features"]
        y = ctx["y"]
        th = ctx["th"]

        preds = model.predict(features)
        if isinstance(preds, pd.DataFrame):
            prob = preds.iloc[:, 1].to_numpy(dtype=float) if preds.shape[1] > 1 else preds.iloc[:, 0].to_numpy(dtype=float)
        else:
            arr = np.asarray(preds, dtype=float)
            prob = arr[:, 1] if arr.ndim == 2 and arr.shape[1] > 1 else arr.ravel()

        y_pred = prob > th
        y_true = as_binary(y, "y")
        valid = ~pd.isna(y_true) & ~np.isnan(prob)
        rows = np.flatnonzero(valid).tolist()
        err = (y_true[valid].astype(bool) != y_pred[valid]).astype(int)
        return {"value": err, "rows": rows}


class DistBased(Drifter):
    """Base class for univariate distribution-based (virtual concept drift) detectors.

    Monitors a single numeric feature; missing observations are skipped rather than
    imputed.

    Porting:
        Mirrors ``ac_drifter.R`` (``dist_based``). Fidelity: exact.
    """

    def __init__(self, target_feat: str | None = None) -> None:
        super().__init__()
        self.target_feat: str | None = check_target_feat(target_feat, multiple=False)

    def drifter_input(self, ctx: Mapping[str, Any]) -> dict[str, Any]:
        features = ctx["features"]
        df = features if isinstance(features, pd.DataFrame) else pd.DataFrame(features)
        if self.target_feat is None:
            value = df.mean(axis=1).to_numpy(dtype=float)
        elif ctx.get("target_uni", False):
            y_bin = as_binary(ctx["y"], "y")
            value = np.where(pd.isna(y_bin), np.nan, y_bin.astype(float))
        else:
            value = df[self.target_feat].to_numpy(dtype=float)
        return {"value": value, "rows": list(range(len(df)))}


class MvDistBased(Drifter):
    """Base class for multivariate distribution-based (virtual concept drift) detectors.

    Consumes one row of a DataFrame at a time and monitors its numeric columns
    (or the subset named in ``target_feat``).

    Porting:
        Mirrors ``ac_drifter.R`` (``mv_dist_based``). Fidelity: exact.
    """

    def __init__(self, target_feat: str | Sequence[str] | None = None) -> None:
        super().__init__()
        self.target_feat: list[str] | None = check_target_feat(target_feat, multiple=True)


class DfrMultiCriteria(Drifter):
    """Combines multiple distribution-based detectors into a single decision.

    Supports three combination rules:

    * ``"or"``: reports a drift as soon as any member detector does;
    * ``"and"``: reports a drift when every member has reported one within the last
      ``fuzzy_window`` observations;
    * ``"fuzzy"``: gives each detection a weight decaying linearly from 1 to 0 over
      ``fuzzy_window`` observations and reports a drift when the weight sum exceeds
      half the number of detectors.

    Porting:
        Mirrors ``ac_drifter.R`` (``dfr_multi_criteria``). Fidelity: exact.
    """

    def __init__(
        self,
        drifter_list: Mapping[str, Drifter] | Sequence[Drifter],
        combination: str = "or",
        fuzzy_window: int = 10,
    ) -> None:
        super().__init__()
        if combination not in ("or", "and", "fuzzy"):
            raise ValueError(f"combination must be 'or', 'and', or 'fuzzy', got '{combination}'")
        check_positive_integer(fuzzy_window, "fuzzy_window", min_value=1)

        if isinstance(drifter_list, Mapping):
            if len(drifter_list) == 0:
                raise ValueError("drifter_list must be a non-empty collection of drifters")
            named = dict(drifter_list)
        elif isinstance(drifter_list, Sequence) and len(drifter_list) > 0:
            named = {f"drifter_{i + 1}": d for i, d in enumerate(drifter_list)}
        else:
            raise ValueError("drifter_list must be a non-empty collection of drifters")

        offending = [
            name for name, det in named.items() if not isinstance(det, (DistBased, MvDistBased))
        ]
        if offending:
            raise ValueError(
                "drifter_list elements must inherit from DistBased or MvDistBased; "
                f"offending elements: {', '.join(offending)}"
            )

        self.drifter_list: dict[str, Drifter] = copy.deepcopy(named)
        self.combination: str = combination
        self.fuzzy_window: int = int(fuzzy_window)
        self._init_runtime_state()

    def _init_runtime_state(self) -> None:
        self.detections: dict[str, int] = {name: 0 for name in self.drifter_list}
        self.last_drifts: dict[str, bool] = {name: False for name in self.drifter_list}
        self.state = {
            "drifter_list": copy.deepcopy(self.drifter_list),
            "age": {name: math.inf for name in self.drifter_list},
        }
        self.drifted = False
        self.last_drifter_output = None
        self.drifter_output = None

    def update_state(self, value: Any, **kwargs: Any) -> bool:
        state = self.state
        drifts: dict[str, bool] = {}

        for name, detector in state["drifter_list"].items():
            if isinstance(detector, DistBased) and detector.target_feat is None:
                if isinstance(value, pd.DataFrame):
                    arr = value.to_numpy(dtype=float).ravel()
                elif isinstance(value, Mapping):
                    arr = np.asarray(list(value.values()), dtype=float).ravel()
                else:
                    arr = np.asarray(value, dtype=float).ravel()
                finite = arr[~np.isnan(arr)]
                scalar = float(np.mean(finite)) if finite.size > 0 else math.nan
                d = detector.update_state(scalar)
            else:
                d = detector.update_state(value)
            drifts[name] = bool(d)

        self.last_drifts = drifts
        for name, flag in drifts.items():
            if flag:
                self.detections[name] += 1
        self.last_drifter_output = dict(drifts)

        for name, flag in drifts.items():
            state["age"][name] = 0.0 if flag else state["age"][name] + 1.0

        ages = list(state["age"].values())
        if self.combination == "or":
            has_drift = any(drifts.values())
        elif self.combination == "and":
            has_drift = all(a < self.fuzzy_window for a in ages)
        else:  # fuzzy
            weights = sum(max(0.0, (self.fuzzy_window - a) / self.fuzzy_window) for a in ages)
            has_drift = weights > (len(drifts) / 2.0)

        if has_drift:
            for name in state["age"]:
                state["age"][name] = math.inf
            self.drifted = True

        return has_drift

    def fit(self, data: Any, prediction: Any = None, **kwargs: Any) -> DfrMultiCriteria:
        return fit_row_stream(self, data, output_names=list(self.drifter_list.keys()))

    def reset_state(self) -> DfrMultiCriteria:
        self._init_runtime_state()
        return self


class DriftWorkflow(DalBase):
    """Ancestor of drift-adaptation workflows (``AdpRetrain`` and ``AdpRecurrent``).

    Holds shared process state (``drift_method``, ``warmup_size``, ``verbose``,
    sticky ``drifted`` flag).

    Porting:
        Mirrors ``ac_drift_workflow.R`` (``drift_workflow``). Fidelity: exact.
    """

    def __init__(
        self,
        drift_method: Drifter,
        warmup_size: int = 100,
        verbose: bool = False,
    ) -> None:
        self.drift_method: Drifter = drift_method
        self.warmup_size: int = warmup_size
        self.verbose: bool = bool(verbose)
        self.drifted: bool = False


def drift_step(drift_method: Drifter, ctx: Mapping[str, Any]) -> dict[str, Any]:
    """Run a drift detector on a prepared batch context and reset it on drift.

    Porting:
        Mirrors ``ac_drift_workflow.R`` (``drift_step``). Fidelity: exact.
    """
    inp = drift_method.drifter_input(ctx)
    drift_method.fit(inp["value"])
    drifted = bool(drift_method.drifted)
    output = drift_method.drifter_output
    if drifted:
        drift_method.reset_state()
    return {
        "drift_method": drift_method,
        "drifted": drifted,
        "rows": inp["rows"],
        "drifter_output": output,
    }
