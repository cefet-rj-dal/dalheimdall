"""Evaluation metrics for streaming classification under concept drift.

Mirrors ``ac_metrics.R`` and ``metrics.R`` from the R ``heimdall`` package.
"""
from __future__ import annotations

import math
import warnings
from typing import Any

import numpy as np
import pandas as pd
from pydaltoolbox import DalBase
from sklearn.metrics import roc_auc_score

from .utils import as_binary, check_same_length

__all__ = [
    "Metric",
    "MtAccuracy",
    "MtFscore",
    "MtPrecision",
    "MtRecall",
    "MtRocauc",
    "cm_metrics",
    "f1_aggregate",
]


class Metric(DalBase):
    """Ancestor class for metric calculation.

    Porting:
        Mirrors ``ac_metrics.R`` (``metric``). Fidelity: exact.
    """

    def evaluate(self, y_pred: Any, y_true: Any, **kwargs: Any) -> float:
        raise NotImplementedError


class MtAccuracy(Metric):
    """Classification accuracy metric.

    Binary labels (bool, 0/1, or string representations) are compared by value;
    other labels are compared as strings.

    Porting:
        Mirrors ``ac_metrics.R`` (``mt_accuracy``). Fidelity: exact.
    """

    def evaluate(self, y_pred: Any, y_true: Any, **kwargs: Any) -> float:
        check_same_length(y_pred, y_true)
        try:
            pred = as_binary(y_pred, "y_pred")
            true = as_binary(y_true, "y_true")
            valid = ~pd.isna(pred) & ~pd.isna(true)
            if not valid.any():
                return math.nan
            return float(np.mean(pred[valid].astype(bool) == true[valid].astype(bool)))
        except ValueError:
            pred_s = np.asarray(y_pred, dtype=object).ravel()
            true_s = np.asarray(y_true, dtype=object).ravel()
            valid = ~pd.isna(pred_s) & ~pd.isna(true_s)
            if not valid.any():
                return math.nan
            return float(np.mean(pred_s[valid].astype(str) == true_s[valid].astype(str)))


class MtPrecision(Metric):
    """Binary precision metric (TP / (TP + FP), NaN when no predicted positives).

    Porting:
        Mirrors ``ac_metrics.R`` (``mt_precision``). Fidelity: exact.
    """

    def evaluate(self, y_pred: Any, y_true: Any, **kwargs: Any) -> float:
        check_same_length(y_pred, y_true)
        true = as_binary(y_true, "y_true")
        pred = as_binary(y_pred, "y_pred")
        valid = ~pd.isna(pred) & ~pd.isna(true)
        pred_pos = valid & (pred == True)
        if not pred_pos.any():
            return math.nan
        return float(np.mean(true[pred_pos].astype(bool)))


class MtRecall(Metric):
    """Binary recall metric (TP / (TP + FN), NaN when no actual positives).

    Porting:
        Mirrors ``ac_metrics.R`` (``mt_recall``). Fidelity: exact.
    """

    def evaluate(self, y_pred: Any, y_true: Any, **kwargs: Any) -> float:
        check_same_length(y_pred, y_true)
        true = as_binary(y_true, "y_true")
        pred = as_binary(y_pred, "y_pred")
        valid = ~pd.isna(pred) & ~pd.isna(true)
        actual_pos = valid & (true == True)
        if not actual_pos.any():
            return math.nan
        return float(np.mean(pred[actual_pos].astype(bool)))


class MtFscore(Metric):
    """F-beta score computed directly from confusion-matrix counts.

    Returns ``0.0`` when positives exist yet ``TP == 0`` (penalizing an all-wrong
    model in model selection), and ``NaN`` only when neither ``y_true`` nor
    ``y_pred`` contains any positive.

    Porting:
        Mirrors ``ac_metrics.R`` (``mt_fscore``). Fidelity: exact.
    """

    def __init__(self, f: float = 1.0) -> None:
        if isinstance(f, bool) or not isinstance(f, (int, float, np.number)) or math.isnan(float(f)) or float(f) <= 0:
            raise ValueError("f must be a single positive numeric value")
        self.f: float = float(f)

    def evaluate(self, y_pred: Any, y_true: Any, **kwargs: Any) -> float:
        check_same_length(y_pred, y_true)
        beta2 = self.f ** 2
        pred = as_binary(y_pred, "y_pred")
        true = as_binary(y_true, "y_true")
        valid = ~pd.isna(pred) & ~pd.isna(true)
        p = pred[valid].astype(bool)
        t = true[valid].astype(bool)

        tp = int(np.sum(p & t))
        fp = int(np.sum(p & ~t))
        fn = int(np.sum(~p & t))

        denom = (1.0 + beta2) * tp + beta2 * fn + fp
        if denom == 0.0:
            return math.nan
        return float((1.0 + beta2) * tp / denom)


class MtRocauc(Metric):
    """ROC AUC metric for binary classification probability scores.

    Porting:
        Mirrors ``ac_metrics.R`` (``mt_rocauc``). Fidelity: exact.
    """

    def evaluate(self, y_pred: Any, y_true: Any, **kwargs: Any) -> float:
        check_same_length(y_pred, y_true)
        pred_vals = np.asarray(y_pred, dtype=float).ravel()
        true_vals = np.asarray(y_true, dtype=object).ravel()

        missing = np.isnan(pred_vals) | pd.isna(true_vals)
        if missing.any():
            warnings.warn(
                f"MtRocauc: {int(missing.sum())} observations with missing values were removed.",
                RuntimeWarning,
                stacklevel=2,
            )
            pred_vals = pred_vals[~missing]
            true_vals = true_vals[~missing]

        if len(set(true_vals.tolist())) < 2 or len(set(pred_vals.tolist())) < 2:
            warnings.warn(
                "MtRocauc: ROC AUC is undefined when observed or predicted values are constant. Returning NaN.",
                RuntimeWarning,
                stacklevel=2,
            )
            return math.nan

        try:
            y_bin = as_binary(true_vals, "y_true").astype(int)
        except ValueError:
            levels = sorted({str(v) for v in true_vals})
            y_bin = np.array([1 if str(v) == levels[-1] else 0 for v in true_vals], dtype=int)

        return float(roc_auc_score(y_bin, pred_vals))


def cm_metrics(
    tp: float | np.ndarray,
    fp: float | np.ndarray,
    tn: float | np.ndarray,
    fn: float | np.ndarray,
) -> dict[str, Any]:
    """Compute accuracy, precision, recall, and F1 from confusion-matrix counts.

    Porting:
        Mirrors ``metrics.R`` (``cm_metrics``). Fidelity: exact.
    """
    tp_a = np.asarray(tp, dtype=float)
    fp_a = np.asarray(fp, dtype=float)
    tn_a = np.asarray(tn, dtype=float)
    fn_a = np.asarray(fn, dtype=float)

    total = tp_a + tn_a + fp_a + fn_a
    accuracy = np.where(total > 0, (tp_a + tn_a) / total, np.nan)
    precision = np.where(tp_a + fp_a > 0, tp_a / (tp_a + fp_a), np.nan)
    recall = np.where(tp_a + fn_a > 0, tp_a / (tp_a + fn_a), np.nan)
    valid_f1 = ~np.isnan(precision) & ~np.isnan(recall) & ((precision + recall) > 0)
    f1 = np.where(valid_f1, 2.0 * precision * recall / (precision + recall), np.nan)

    if tp_a.ndim == 0:
        return {
            "accuracy": float(accuracy),
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
        }
    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def f1_aggregate(
    tp: float | np.ndarray,
    fp: float | np.ndarray,
    fn: float | np.ndarray,
) -> float:
    """Aggregate F1 across multiple batches by summing confusion-matrix counts.

    Porting:
        Mirrors ``metrics.R`` (``f1_aggregate``). Fidelity: exact.
    """
    sum_tp = float(np.sum(tp))
    sum_fp = float(np.sum(fp))
    sum_fn = float(np.sum(fn))
    denom = 2.0 * sum_tp + sum_fp + sum_fn
    return float(2.0 * sum_tp / denom) if denom > 0.0 else math.nan
