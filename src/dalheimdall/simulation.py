"""Stream simulators that drive detectors and workflows over a data stream.

These helpers replace the boilerplate ``for`` loops that every detection and
online-prediction example used to hand-roll. They keep the examples focused on
*which* detector or workflow is being demonstrated rather than on the mechanics
of iterating a stream.

Porting:
    Mirrors ``stream_detection.R`` / ``stream_prediction.R`` from the R
    ``heimdall`` package. Fidelity: exact (designed jointly across both ports).
"""
from __future__ import annotations

from collections.abc import Sequence
from time import perf_counter
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from .metrics import cm_metrics
from .utils import as_binary

if TYPE_CHECKING:
    from .base import Drifter, DriftWorkflow

__all__ = ["StreamDetection", "StreamPrediction"]


class StreamDetection:
    """Replay a stream through a single detector, resetting it on every alarm.

    This encapsulates the sequential detection loop shared by the univariate and
    error-based detection examples::

        drifts = []
        for i, val in enumerate(serie):
            if detector.update_state(val):
                drifts.append(i)
                detector.reset_state()

    After :meth:`fit`, the detected alarm positions are available in
    :attr:`drifts` and a per-observation log in :attr:`events`.

    Parameters:
        detector: Any :class:`~dalheimdall.base.Drifter`. It is reset once at the
            start of :meth:`fit` so repeated runs are deterministic.
        reset_on_drift: When ``True`` (default), the detector is reset after each
            alarm so the whole stream is scanned for *every* drift point. When
            ``False``, the detector keeps running after the first alarm (its
            sticky ``drifted`` flag stays set), matching a single ``fit()`` call.

    Attributes:
        drifts: ``list[int]`` of 0-based observation indices where a drift fired.
        events: ``pandas.DataFrame`` with one row per observation and columns
            ``idx`` (0-based position), ``event`` (bool) and ``type``
            (``"drift"`` or ``""``).

    Porting:
        Mirrors ``stream_detection.R`` (``stream_detection``). Fidelity: exact.
        - Idiomatic-Python API: ``fit(stream)`` mutates ``self`` in place and
          returns ``self``; the R ``detection`` data.frame becomes :attr:`events`.
    """

    def __init__(self, detector: Drifter, reset_on_drift: bool = True) -> None:
        self.detector: Drifter = detector
        self.reset_on_drift: bool = bool(reset_on_drift)
        self.drifts: list[int] = []
        self.events: pd.DataFrame | None = None

    def _iter_observations(self, stream: Any) -> list[Any]:
        """Split a stream into the observations fed to ``update_state`` one by one.

        Scalars go to distribution-based and error-based detectors; single-row
        DataFrames go to multivariate (row-at-a-time) detectors.
        """
        if isinstance(stream, pd.DataFrame):
            return [stream.iloc[[i]] for i in range(len(stream))]
        if isinstance(stream, pd.Series):
            return [stream.iloc[i] for i in range(len(stream))]
        if isinstance(stream, np.ndarray):
            if stream.ndim == 2:
                df = pd.DataFrame(stream)
                return [df.iloc[[i]] for i in range(len(df))]
            return list(stream.ravel())
        return list(stream)

    def fit(self, stream: Any) -> StreamDetection:
        """Replay ``stream`` through the detector and record every alarm."""
        observations = self._iter_observations(stream)
        if len(observations) == 0:
            raise ValueError("fit: 'stream' must contain at least one observation")

        self.detector.reset_state()
        self.drifts = []
        records: list[dict[str, Any]] = []

        for idx, value in enumerate(observations):
            drift = bool(self.detector.update_state(value))
            if drift:
                self.drifts.append(idx)
                if self.reset_on_drift:
                    self.detector.reset_state()
            records.append({"idx": idx, "event": drift, "type": "drift" if drift else ""})

        self.events = pd.DataFrame(records, columns=["idx", "event", "type"])
        return self


class StreamPrediction:
    """Replay a labeled stream batch-by-batch through a drift-adaptation workflow.

    This encapsulates the prequential batch loop shared by the online-prediction
    and concept-management examples. For each batch it first *predicts* the
    **current batch** using the model trained on the **previous batches**, scores
    that prediction against the ground truth, and only then *fits* the current
    batch (which is when the workflow checks for drift and may retrain). Each
    batch is therefore evaluated before it is learned from. It works for both
    :class:`~dalheimdall.adaptive.AdpRetrain` and
    :class:`~dalheimdall.adaptive.AdpRecurrent`.

    It replaces loops such as::

        batch_drifts = []
        for start in range(0, len(df), 40):
            batch = df.iloc[start : start + 40]
            wf.fit(batch[["x1", "x2"]], batch[["y"]])
            batch_drifts.append(int(wf.drifted))

    Parameters:
        workflow: A :class:`~dalheimdall.base.DriftWorkflow` (``AdpRetrain`` or
            ``AdpRecurrent``).
        features: Column name(s) of the predictive features.
        target: Column name of the class label.
        batch_size: Number of rows per batch. A trailing partial batch is
            dropped, mirroring the R examples.
        th: Decision threshold on the positive-class probability. Defaults to the
            workflow's own ``th`` when it has one, else ``0.5``.
        metrics: When ``True`` (default), predict and score each batch (filling
            :attr:`results` confusion counts and :attr:`summary`). When ``False``,
            only drive ``fit`` per batch (useful when you only care about drift
            alarms or the concept pool).
        positive: Which class counts as positive, as the index of the predicted
            probability column (default ``1``, the second class).

    Attributes:
        results: ``pandas.DataFrame`` with one row per batch and columns ``batch``
            (1-based), ``tp``, ``fp``, ``tn``, ``fn``, ``drifted``, ``elapsed``,
            ``accuracy``, ``precision``, ``recall``, ``f1`` (and ``concept`` when
            the workflow exposes the concept that answered). When
            ``metrics=False`` only ``batch``, ``drifted`` and ``elapsed`` are
            meaningful.
        summary: ``dict`` of aggregated ``accuracy``/``precision``/``recall``/
            ``f1`` over the pooled confusion matrix, plus ``drifts`` (count) and
            ``elapsed`` (total seconds). ``None`` when ``metrics=False``.
        drifts: ``list[int]`` of 1-based batch numbers where a drift fired.

    Porting:
        Mirrors ``stream_prediction.R`` (``stream_prediction``). Fidelity: exact.
        - Unifies the two R example loops (the ``adp_retrain`` online-prediction
          loop over previous/current batches and the ``adp_recurrent``
          ``run_stream`` helper) into one prequential driver that evaluates each
          batch before learning from it; ``fit(df)`` mutates ``self`` and returns
          ``self``.
    """

    def __init__(
        self,
        workflow: DriftWorkflow,
        features: str | Sequence[str],
        target: str,
        batch_size: int,
        th: float | None = None,
        metrics: bool = True,
        positive: int = 1,
    ) -> None:
        self.workflow: DriftWorkflow = workflow
        self.features: list[str] = [features] if isinstance(features, str) else list(features)
        self.target: str = target
        self.batch_size: int = int(batch_size)
        if self.batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        self.th: float | None = th
        self.metrics: bool = bool(metrics)
        self.positive: int = int(positive)
        self.results: pd.DataFrame | None = None
        self.summary: dict[str, float] | None = None
        self.drifts: list[int] = []

    def _positive_prob(self, preds: Any) -> np.ndarray:
        """Extract the positive-class probability from a workflow prediction."""
        if isinstance(preds, pd.DataFrame):
            col = self.positive if preds.shape[1] > self.positive else preds.shape[1] - 1
            return preds.iloc[:, col].to_numpy(dtype=float)
        arr = np.asarray(preds, dtype=float)
        if arr.ndim == 2:
            col = self.positive if arr.shape[1] > self.positive else arr.shape[1] - 1
            return arr[:, col]
        return arr.ravel()

    def fit(self, df: pd.DataFrame) -> StreamPrediction:
        """Replay ``df`` in batches, scoring prequentially and fitting the workflow."""
        if not isinstance(df, pd.DataFrame):
            df = pd.DataFrame(df)
        wf_th = getattr(self.workflow, "th", None)
        th = self.th if self.th is not None else (float(wf_th) if wf_th is not None else 0.5)
        n_batches = len(df) // self.batch_size
        if n_batches == 0:
            raise ValueError(
                f"fit: need at least batch_size={self.batch_size} rows, got {len(df)}"
            )

        records: list[dict[str, Any]] = []
        self.drifts = []
        has_concept = False

        for k in range(n_batches):
            batch = df.iloc[k * self.batch_size : (k + 1) * self.batch_size]
            x = batch[self.features].reset_index(drop=True)
            y = batch[[self.target]].reset_index(drop=True)

            tp = fp = tn = fn = 0
            concept_uid: Any = None
            usable = self.metrics and bool(getattr(self.workflow, "fitted", True))

            start = perf_counter()
            if usable:
                prob = self._positive_prob(self.workflow.predict(x))
                concept_uid = getattr(self.workflow, "last_predict_concept_uid", None)
                y_pred = prob > th
                y_true = as_binary(y.iloc[:, 0], "y")
                valid = ~pd.isna(y_true) & ~np.isnan(prob)
                yp = y_pred[valid]
                yt = y_true[valid].astype(bool)
                tp = int(np.sum(yp & yt))
                fp = int(np.sum(yp & ~yt))
                tn = int(np.sum(~yp & ~yt))
                fn = int(np.sum(~yp & yt))

            self.workflow.fit(x, y)
            elapsed = perf_counter() - start
            drifted = bool(getattr(self.workflow, "drifted", False))
            if drifted:
                self.drifts.append(k + 1)

            with np.errstate(invalid="ignore", divide="ignore"):
                row = cm_metrics(tp, fp, tn, fn)
            record = {
                "batch": k + 1,
                "tp": tp,
                "fp": fp,
                "tn": tn,
                "fn": fn,
                "drifted": drifted,
                "elapsed": elapsed,
                "accuracy": row["accuracy"],
                "precision": row["precision"],
                "recall": row["recall"],
                "f1": row["f1"],
            }
            if concept_uid is not None:
                record["concept"] = concept_uid
                has_concept = True
            records.append(record)

        columns = ["batch", "tp", "fp", "tn", "fn", "drifted", "elapsed",
                   "accuracy", "precision", "recall", "f1"]
        if has_concept:
            columns.append("concept")
        self.results = pd.DataFrame(records, columns=columns)

        if self.metrics:
            with np.errstate(invalid="ignore", divide="ignore"):
                tot = cm_metrics(
                    int(self.results["tp"].sum()),
                    int(self.results["fp"].sum()),
                    int(self.results["tn"].sum()),
                    int(self.results["fn"].sum()),
                )
            self.summary = {
                "accuracy": tot["accuracy"],
                "precision": tot["precision"],
                "recall": tot["recall"],
                "f1": tot["f1"],
                "drifts": len(self.drifts),
                "elapsed": float(self.results["elapsed"].sum()),
            }
        else:
            self.summary = None
        return self
