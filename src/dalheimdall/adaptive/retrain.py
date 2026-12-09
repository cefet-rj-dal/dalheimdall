"""Retrain-on-drift adaptive model workflow (``AdpRetrain``).

Mirrors ``adp_retrain.R`` from the R ``heimdall`` package.
"""
from __future__ import annotations

import copy
from typing import Any

import numpy as np
import pandas as pd
from pydaltoolbox import ClaMajority, DalTransform, ZScore

from ..base import Drifter, DriftWorkflow, drift_step
from ..norm import NrmMemory
from ..utils import (
    as_binary,
    bind_rows_fill,
    check_positive_integer,
    check_probability,
    keep_last_rows,
    one_hot_apply,
    one_hot_fit,
)

__all__ = ["AdpRetrain"]


def _batch_output(
    drifter_output: pd.DataFrame | None,
    n_rows: int,
    rows: list[int] | None = None,
) -> pd.DataFrame:
    """Place per-observation drifter diagnostics onto the batch row positions."""
    if drifter_output is None or drifter_output.shape[1] == 0:
        return pd.DataFrame(index=range(n_rows))
    if rows is None:
        rows = list(range(n_rows))
    out: dict[str, np.ndarray] = {}
    for col in drifter_output.columns:
        vals = np.full(n_rows, np.nan, dtype=object)
        col_vals = drifter_output[col].to_numpy()
        for pos, val in zip(rows, col_vals):
            vals[pos] = val
        # Preserve numeric dtype when possible
        try:
            out[col] = vals.astype(float)
        except (TypeError, ValueError):
            out[col] = vals
    return pd.DataFrame(out)


def _prepare_target_for_model(y_df: pd.DataFrame, model: Any) -> pd.DataFrame:
    """Ensure boolean targets are string-encoded so sklearn accepts object-dtype labels."""
    out = y_df.copy().reset_index(drop=True)
    col = out.columns[0]
    if pd.api.types.is_bool_dtype(out[col]):
        slevels = getattr(model, "slevels", None)
        if slevels is not None and len(slevels) == 2 and all(isinstance(s, str) for s in slevels):
            out[col] = np.where(out[col].to_numpy(dtype=bool), slevels[1], slevels[0])
        else:
            out[col] = out[col].astype(str)
            if slevels is not None and any(isinstance(s, bool) for s in slevels):
                model.slevels = [str(s) for s in slevels]
    return out


class AdpRetrain(DriftWorkflow):
    """Retrain-on-drift adaptive model (formerly ``stealthy``).

    Wraps a predictive model (such as a ``pydaltoolbox`` classifier) and a
    ``Drifter``, preprocessing incoming batches with fitted one-hot encoding
    and normalization, monitoring for drift prequentially before updating the
    model, and discarding stale training data to retrain whenever a drift is
    reported. For reuse of recurring concepts, see :class:`AdpRecurrent`.

    Parameters:
        model: Base predictive model (e.g. a ``pydaltoolbox`` classifier).
        drift_method: :class:`Drifter` instance used to monitor each batch.
        norm_class: Optional ``pydaltoolbox`` normalization transform (defaults
            to ``ZScore()``).
        warmup_size: Minimum number of rows required before drift detection and
            initial model fitting begin.
        th: Classification decision threshold in ``[0, 1]``.
        target_uni_drifter: If ``True``, passes the binary prediction target to
            univariate distribution-based drifters.
        incremental_memory: If ``True``, retrains with all accumulated data on
            every ``fit`` call; otherwise retrains only when drift is reported.
        active_warmup: If ``True``, retrains on each batch during warmup before
            ``warmup_size`` is reached.
        class_balance: Class balancing strategy: ``"inactive"`` or ``"buffer"``
            (keeps a balanced buffer of the last ``warmup_size // 2`` rows per
            class).
        obsolete_model: Prediction fallback while no model is fitted:
            ``"null"`` (all ``False``), ``"majority"`` (majority class of last
            training window), or ``"last_model"`` (previous fitted model).
        reporting: If ``True``, accumulates incoming batches in
            ``drifter_input``.
        history_size: Optional maximum number of rows retained in
            ``drifter_output`` and ``drifter_input``.
        verbose: If ``True``, prints drift event messages.

    Attributes:
        drifted: Whether drift was detected on the most recent batch.
        drifter_output: Per-observation diagnostics returned by the wrapped
            drifter across all processed batches.
        model: Currently fitted predictive model.

    References:
        Gama, J., Žliobaitė, I., Bifet, A., Pechenizkiy, M. and Bouchachia, A.
        (2014). A survey on concept drift adaptation. *ACM Computing Surveys*,
        46(4), 1-37. doi:10.1145/2523813.

    Porting:
        Mirrors ``adp_retrain.R`` (``adp_retrain``). Fidelity: exact.
    """

    def __init__(
        self,
        model: Any,
        drift_method: Drifter,
        norm_class: DalTransform | None = None,
        warmup_size: int = 100,
        th: float = 0.5,
        target_uni_drifter: bool = False,
        incremental_memory: bool = False,
        active_warmup: bool = False,
        class_balance: str = "inactive",
        obsolete_model: str = "null",
        reporting: bool = False,
        history_size: int | None = None,
        verbose: bool = False,
    ) -> None:
        if class_balance not in ("inactive", "buffer"):
            raise ValueError(f"class_balance must be 'inactive' or 'buffer', got '{class_balance}'")
        if obsolete_model not in ("null", "majority", "last_model"):
            raise ValueError(
                f"obsolete_model must be 'null', 'majority', or 'last_model', got '{obsolete_model}'"
            )
        warmup_size = check_positive_integer(warmup_size, "warmup_size", min_value=1)
        th = check_probability(th, "th")
        if history_size is not None:
            history_size = check_positive_integer(history_size, "history_size", min_value=1)

        super().__init__(drift_method=drift_method, warmup_size=warmup_size, verbose=verbose)
        self.model: Any = model
        self.fitted: bool = False
        self.x_train: pd.DataFrame = pd.DataFrame()
        self.y_train: pd.DataFrame = pd.DataFrame()
        self.th: float = th
        self.norm_model: DalTransform = norm_class if norm_class is not None else ZScore()
        self.target_uni_drifter: bool = bool(target_uni_drifter)
        self.incremental_memory: bool = bool(incremental_memory)
        self.active_warmup: bool = bool(active_warmup)
        self.class_balance: str = class_balance
        self.obsolete_model: str = obsolete_model
        self.reporting: bool = bool(reporting)
        self.history_size: int | None = history_size
        self.train_model: bool = True
        self.dummy: dict[str, Any] | None = None
        self.majority_model: Any = None
        self.drifter_output: pd.DataFrame | None = None
        self.drifter_input: pd.DataFrame | None = None

        if class_balance == "buffer":
            self.class_buffer: dict[str, dict[str, pd.DataFrame | None]] = {
                "true": {"x": None, "y": None},
                "false": {"x": None, "y": None},
            }

    def update_state(self, value: Any, **kwargs: Any) -> bool:
        """Forward a single observation directly to the underlying drift detector."""
        drift = self.drift_method.update_state(value, **kwargs)
        if drift:
            self.drifted = True
        return drift

    def _project_batch(self, x: pd.DataFrame) -> pd.DataFrame:
        x_oh = one_hot_apply(self.dummy, x)
        if isinstance(self.norm_model, NrmMemory):
            combined = pd.concat([self.norm_model.data, x_oh], ignore_index=True)
            self.norm_model.data = keep_last_rows(combined, self.norm_model.max_size)
        return self.norm_model.transform(x_oh)

    def fit(self, x: pd.DataFrame, y: pd.DataFrame | pd.Series, **kwargs: Any) -> AdpRetrain:
        """Process a labeled batch: check drift prequentially, then update/retrain model."""
        x_df = x.reset_index(drop=True) if isinstance(x, pd.DataFrame) else pd.DataFrame(x)
        if isinstance(y, pd.DataFrame):
            y_df = y.reset_index(drop=True)
        else:
            y_name = getattr(self.model, "attribute", None) or "target"
            y_df = pd.DataFrame({y_name: pd.Series(y).reset_index(drop=True)})

        self.drift_method.drifter_output = None
        batch_out: pd.DataFrame | None = None
        self.drifted = False

        # 1. Prequential drift check (before updating model)
        if self.fitted and len(self.x_train) >= self.warmup_size:
            norm_batch = self._project_batch(x_df)
            ctx = {
                "features": norm_batch,
                "model": self.model,
                "y": y_df,
                "th": self.th,
                "target_uni": self.target_uni_drifter,
            }
            res = drift_step(self.drift_method, ctx)
            self.drift_method = res["drift_method"]
            batch_out = _batch_output(res["drifter_output"], len(x_df), res["rows"])

            if res["drifted"]:
                if self.verbose:
                    print("AdpRetrain detected a drift, discarding old data")
                self.x_train = pd.DataFrame()
                self.y_train = pd.DataFrame()
                self.drifted = True
                self.fitted = False

        # 2. Class balance buffer
        if self.class_balance == "buffer":
            y_bin = as_binary(y_df.iloc[:, 0], "y")
            mask_true = ~pd.isna(y_bin) & (y_bin == True)
            mask_false = ~pd.isna(y_bin) & (y_bin == False)
            half_w = self.warmup_size // 2

            for key, mask in (("true", mask_true), ("false", mask_false)):
                bx = x_df.loc[mask]
                by = y_df.loc[mask]
                prev_x = self.class_buffer[key]["x"]
                prev_y = self.class_buffer[key]["y"]
                new_x = bx if prev_x is None else pd.concat([prev_x, bx], ignore_index=True)
                new_y = by if prev_y is None else pd.concat([prev_y, by], ignore_index=True)
                self.class_buffer[key]["x"] = new_x.iloc[-half_w:].reset_index(drop=True)
                self.class_buffer[key]["y"] = new_y.iloc[-half_w:].reset_index(drop=True)

            enough_true = len(self.class_buffer["true"]["y"]) >= half_w
            enough_false = len(self.class_buffer["false"]["y"]) >= half_w
            self.train_model = enough_true and enough_false
        else:
            self.train_model = True

        # 3. Model update / retraining
        if (
            self.incremental_memory
            or (not self.fitted)
            or (self.active_warmup and len(self.x_train) < self.warmup_size)
        ):
            self.x_train = (
                x_df.copy()
                if len(self.x_train) == 0
                else pd.concat([self.x_train, x_df], ignore_index=True)
            )
            self.y_train = (
                y_df.copy()
                if len(self.y_train) == 0
                else pd.concat([self.y_train, y_df], ignore_index=True)
            )

            enough_rows = (len(self.x_train) >= self.warmup_size) or self.active_warmup
            if enough_rows and self.train_model:
                if self.class_balance == "buffer":
                    x_model_train = pd.concat(
                        [self.class_buffer["false"]["x"], self.class_buffer["true"]["x"]],
                        ignore_index=True,
                    )
                    y_model_train = pd.concat(
                        [self.class_buffer["false"]["y"], self.class_buffer["true"]["y"]],
                        ignore_index=True,
                    )
                else:
                    x_model_train = self.x_train
                    y_model_train = self.y_train

                self.dummy = one_hot_fit(x_model_train)
                x_train_dummy = one_hot_apply(self.dummy, x_model_train)

                self.norm_model.fit(x_train_dummy)
                norm_train = self.norm_model.transform(x_train_dummy)

                model_copy = copy.deepcopy(self.model)
                y_fit = _prepare_target_for_model(y_model_train, model_copy)
                norm_data = pd.concat(
                    [norm_train.reset_index(drop=True), y_fit],
                    axis=1,
                )
                self.model = model_copy.fit(norm_data)
                self.model.feat_names = list(norm_data.columns)

                if self.obsolete_model == "majority":
                    maj = ClaMajority(y_fit.columns[0], getattr(self.model, "slevels", None))
                    self.majority_model = maj.fit(norm_data)

                self.fitted = True

        # 4. Accumulate diagnostics
        if batch_out is None:
            batch_out = pd.DataFrame(index=range(len(x_df)))
        self.drifter_output = keep_last_rows(
            bind_rows_fill(self.drifter_output, batch_out), self.history_size
        )

        if self.reporting:
            combined_in = pd.concat([x_df, y_df], axis=1)
            self.drifter_input = keep_last_rows(
                combined_in
                if self.drifter_input is None
                else pd.concat([self.drifter_input, combined_in], ignore_index=True),
                self.history_size,
            )

        return self

    def predict(self, data: pd.DataFrame, **kwargs: Any) -> pd.DataFrame:
        """Predict class scores on an incoming batch."""
        df = data.reset_index(drop=True) if isinstance(data, pd.DataFrame) else pd.DataFrame(data)
        if not self.fitted:
            if self.obsolete_model == "null":
                slevels = getattr(self.model, "slevels", None) or [False, True]
                cols = [str(lv) for lv in slevels]
                return pd.DataFrame(False, index=range(len(df)), columns=cols)
            if self.dummy is None:
                raise RuntimeError(
                    "AdpRetrain.predict: no model has been fitted yet, so 'obsolete_model' "
                    "cannot fall back to a previous one."
                )

        pred_model = (
            self.majority_model
            if (not self.fitted and self.obsolete_model == "majority")
            else self.model
        )
        data_oh = one_hot_apply(self.dummy, df)
        norm_data_oh = self.norm_model.transform(data_oh)
        return pred_model.predict(norm_data_oh)
