"""Recurrent-concept adaptive classifier (``AdpRecurrent``) and reference derivations.

Mirrors ``adp_recurrent.R`` and ``ac_reference.R`` from the R ``heimdall`` package.
"""
from __future__ import annotations

import copy
import math
import time
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from pydaltoolbox import DalTransform, ZScore

from ..base import Drifter, DriftWorkflow, dfr_inactive, dfr_passive, drift_step
from ..detectors.error import dfr_ddm
from ..memory import MemoryBasic, MemoryManager, MemoryUndersampling
from ..transforms import OneHot, TransPipeline
from ..utils import as_binary
from .concept import (
    Concept,
    ConceptPool,
    ConceptPoolInactive,
    ModelTrainer,
    TrainIncremental,
    TrainRetrain,
    TrainStatic,
    full_train,
    push_window,
)
from .policy import RareDrop, RareKeep, RarePolicy, RecAlways, RecordPolicy, RecStable
from .selectors import (
    ConceptRanker,
    EvtLeastUsed,
    RankRatio,
    SlctPsi,
    _positive_proba,
    slct_psi_mean,
)

__all__ = [
    "AdpRecurrent",
    "adapt_incremental",
    "adapt_reset",
    "adapt_retrain",
    "adapt_static",
    "recurrent_ensemble",
    "recurrent_incremental",
]


class AdpRecurrent(DriftWorkflow):
    """Recurrent-concept adaptive classifier with concept pool management (REMIND).

    Maintains an active :class:`Concept` (model, preprocessors, sliding data
    memory, and decision threshold) alongside a :class:`ConceptPool` of stored
    concepts across recurring regimes. On each labeled batch, :meth:`fit` runs
    drift detection, delegates concept storage, reuse, or creation to
    ``model_manager``, evolves the active concept via ``trainer``, and updates
    its F1-optimal decision threshold.

    Parameters:
        method: Base classifier prototype cloned for each concept.
        drift_method: :class:`Drifter` used to monitor incoming batches.
        model_manager: :class:`ConceptPool` (stores/reuses concepts) or
            :class:`ConceptPoolInactive` (creates a fresh concept on each drift).
        memory: :class:`MemoryManager` prototype for sliding windows and
            class balancing during full training.
        trainer: :class:`ModelTrainer` defining how an active concept evolves
            after initial training (:class:`TrainStatic`, :class:`TrainRetrain`,
            or :class:`TrainIncremental`).
        train_size: Minimum number of rows required to train a new concept and
            capacity of each concept's sliding window.
        th: Fixed decision threshold in ``[0, 1]``, or ``None`` to tune the
            F1-optimal threshold on each concept's memory.
        check: Optional :class:`SlctPsi` instance enabling feature-only concept
            selection at prediction time.
        warmup_size: Minimum number of rows before drift detection and checks
            activate.
        rare_policy: :class:`RarePolicy` handling batches with ``< 1%`` positive
            labels (:class:`RareKeep` or :class:`RareDrop`).
        record_policy: :class:`RecordPolicy` deciding which batches update
            learned selector limits (:class:`RecStable` or :class:`RecAlways`).
        check_rank: :class:`ConceptRanker` used by ``check`` at prediction time
            (:class:`RankRatio` or :class:`RankPsi`).
        preprocess: Preprocessing pipeline applied per concept (defaults to
            ``TransPipeline([OneHot(), ZScore()])``).
        verbose: If ``True``, prints adaptation diagnostics.

    Attributes:
        drifted: Whether drift was detected on the last batch.
        trained: Whether the active concept was trained/updated on the last batch.
        act_concept: Currently active :class:`Concept`.
        time_drifter: Elapsed seconds spent in drift detection on the last batch.
        time_adaptation: Elapsed seconds spent in concept pool management.
        time_training: Elapsed seconds spent training the active concept.
        time_threshold: Elapsed seconds spent updating the decision threshold.
        total_time: Total elapsed seconds for the last :meth:`fit` call.

    References:
        Gama, J., Žliobaitė, I., Bifet, A., Pechenizkiy, M. and Bouchachia, A.
        (2014). A survey on concept drift adaptation. *ACM Computing Surveys*,
        46(4), 1-37. doi:10.1145/2523813.

    Porting:
        Mirrors ``adp_recurrent.R`` (``adp_recurrent``). Fidelity: exact.
    """

    def __init__(
        self,
        method: Any,
        drift_method: Drifter,
        model_manager: ConceptPool | None = None,
        memory: MemoryManager | None = None,
        trainer: ModelTrainer | None = None,
        train_size: int = 100,
        th: float | None = None,
        check: SlctPsi | None = None,
        warmup_size: int = 100,
        rare_policy: RarePolicy | None = None,
        record_policy: RecordPolicy | None = None,
        check_rank: ConceptRanker | None = None,
        preprocess: DalTransform | None = None,
        verbose: bool = False,
    ) -> None:
        if isinstance(train_size, bool) or not isinstance(train_size, (int, float)) or train_size <= 0:
            raise ValueError("train_size must be a single positive number")
        trainer = trainer if trainer is not None else TrainStatic()
        if not isinstance(trainer, ModelTrainer):
            raise TypeError("trainer must be a ModelTrainer object")
        rare_policy = rare_policy if rare_policy is not None else RareKeep()
        if not isinstance(rare_policy, RarePolicy):
            raise TypeError("rare_policy must be a RarePolicy object")
        record_policy = record_policy if record_policy is not None else RecStable()
        if not isinstance(record_policy, RecordPolicy):
            raise TypeError("record_policy must be a RecordPolicy object")
        check_rank = check_rank if check_rank is not None else RankRatio()
        if not isinstance(check_rank, ConceptRanker):
            raise TypeError("check_rank must be a ConceptRanker object")
        if check is not None and not isinstance(check, SlctPsi):
            raise TypeError("check must be None or a SlctPsi object")

        super().__init__(drift_method=drift_method, warmup_size=int(warmup_size), verbose=verbose)
        self.method = method
        self.model_manager: ConceptPool = (
            model_manager if model_manager is not None else ConceptPoolInactive()
        )
        self.memory: MemoryManager = memory if memory is not None else MemoryBasic()
        self.trainer: ModelTrainer = trainer
        self.train_size: int = int(train_size)
        self.th: float | None = th
        if check is not None:
            check = copy.deepcopy(check)
            check.limit.key = "check_psi"
        self.check: SlctPsi | None = check
        self.rare_policy: RarePolicy = rare_policy
        self.record_policy: RecordPolicy = record_policy
        self.rank_check: ConceptRanker = check_rank
        self.preprocess: DalTransform = (
            preprocess if preprocess is not None else TransPipeline([OneHot(), ZScore()])
        )

        self.buffer: dict[str, pd.DataFrame | None] = {"x": None, "y": None}
        self.n_created: int = 0
        self.act_concept: Concept = Concept(self.memory)
        self.fallback_concept: Concept | None = None

        self.trained: bool = False
        self.postponed: bool = False
        self.dropped: bool = False
        self.time_drifter: float = math.nan
        self.time_adaptation: float = math.nan
        self.time_training: float = math.nan
        self.time_threshold: float = math.nan
        self.total_time: float = math.nan
        self.last_predict_concept_uid: int | None = None
        self.last_predict_check_ratio: float = math.nan

    def _train_rsrc(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "memory": self.memory,
            "preprocess": self.preprocess,
            "train_size": self.train_size,
            "warmup_size": self.warmup_size,
        }

    def _fit_standalone_concept(self, x: pd.DataFrame, y: pd.DataFrame) -> Concept | None:
        concept = Concept(self.memory)
        mem = copy.deepcopy(self.memory).fit(x, y)
        concept.memory = mem
        ft = full_train(concept, mem, self._train_rsrc())
        if not ft["trained"]:
            return None
        return self._update_threshold(ft["concept"])

    def _update_threshold(self, concept: Concept) -> Concept:
        if self.th is not None:
            concept.th = self.th
            return concept
        if concept.model is None or concept.th_version == concept.version:
            return concept
        d = concept.memory
        truth = as_binary(d.y.iloc[:, 0], "y").astype(bool)
        if not truth.any():
            return concept
        score = _positive_proba(concept.model, concept.project(d.X))
        grid = np.round(np.arange(0.05, 0.96, 0.05), 2)
        f1s: list[float] = []
        n_true = int(np.sum(truth))
        for t in grid:
            pred = score > t
            denom = int(np.sum(pred)) + n_true
            f1s.append((2.0 * int(np.sum(pred & truth)) / denom) if denom > 0 else 0.0)
        concept.th = float(grid[int(np.argmax(f1s))])
        concept.th_version = dict(concept.version)
        return concept

    def _step_drift(self, x: pd.DataFrame, y: pd.DataFrame) -> None:
        concept = self.act_concept
        if concept.model is None or len(concept.memory.X) < self.warmup_size:
            return
        t0 = time.perf_counter()
        ctx = {
            "features": concept.project(x),
            "model": concept.model,
            "y": y,
            "th": concept.th,
        }
        res = drift_step(self.drift_method, ctx)
        self.drift_method = res["drift_method"]
        self.time_drifter = time.perf_counter() - t0
        if res["drifted"]:
            self.drifted = True

    def _step_manage(self, x: pd.DataFrame, y: pd.DataFrame) -> None:
        record = self.record_policy.record_limits(self.drifted, self.drift_method)
        self.act_concept = self.model_manager.update_concept(
            self.act_concept, x, y, stage="before", record=record, trainer=self.trainer
        )
        if self.drifted:
            previous = self.act_concept
            self.model_manager.add_concept(previous)
            res = self.model_manager.check_concept(x, y)
            self.model_manager = res["mm"]
            self.act_concept = Concept(self.memory) if res["sc"] is None else res["sc"]
            if self.act_concept.model is None and previous.model is not None:
                self.fallback_concept = previous
        self.act_concept = self.model_manager.update_concept(
            self.act_concept, x, y, stage="after", record=record, trainer=self.trainer
        )

    def _step_train(self, x: pd.DataFrame, y: pd.DataFrame, usable: bool) -> None:
        concept = self.act_concept
        rsrc = self._train_rsrc()
        self.buffer = push_window(self.buffer, x, y, self.train_size)
        concept.qty += 1
        self.act_concept = concept

        if concept.model is not None:
            t0 = time.perf_counter()
            res = self.trainer.advance_concept(concept, x, y, usable, rsrc)
            self.act_concept = res["concept"]
            if res["trained"]:
                self.trained = True
                self.fallback_concept = None
                self.time_training = time.perf_counter() - t0
            return

        if len(self.buffer["x"]) < self.train_size:
            return
        if self.model_manager.history_init == "blocks" and self.train_size < 2 * len(x):
            raise ValueError("history_init = 'blocks' requires train_size >= 2 x batch size")

        t0 = time.perf_counter()
        mem = copy.deepcopy(self.memory).fit(self.buffer["x"], self.buffer["y"])
        ft = full_train(concept, mem, rsrc)
        if not ft["trained"]:
            return
        concept = ft["concept"]
        concept.memory = mem
        concept.history = {}
        concept.cache = {}
        concept = self.model_manager.init_history(
            concept, len(x), fit_block=self._fit_standalone_concept
        )
        if self.check is not None and self.model_manager.history_init == "blocks":
            concept = self.check.init_history(concept, len(x))
        concept.version = {"data": 0, "model": 0}
        self.n_created += 1
        concept.uid = self.n_created
        self.fallback_concept = None
        self.act_concept = concept
        self.trained = True
        self.time_training = time.perf_counter() - t0

    def fit(self, x: pd.DataFrame, y: pd.DataFrame | pd.Series, **kwargs: Any) -> AdpRecurrent:
        """Process a labeled batch through detect -> manage -> train -> threshold."""
        start = time.perf_counter()
        self.time_drifter = math.nan
        self.time_adaptation = math.nan
        self.time_training = math.nan
        self.time_threshold = math.nan
        self.drifted = False
        self.trained = False
        self.postponed = False
        self.dropped = False

        x_df = x.reset_index(drop=True) if isinstance(x, pd.DataFrame) else pd.DataFrame(x)
        if isinstance(y, pd.DataFrame):
            y_df = y.reset_index(drop=True)
        else:
            y_name = getattr(self.method, "attribute", None) or "target"
            y_df = pd.DataFrame({y_name: pd.Series(y).reset_index(drop=True)})

        target = as_binary(y_df.iloc[:, 0], "y").astype(bool)
        usable = float(np.mean(target)) >= 0.01

        dropped = self.rare_policy.rare_dropped(usable)
        if not usable and (self.act_concept.model is None or dropped):
            self.postponed = True
            self.dropped = dropped
            self.total_time = time.perf_counter() - start
            return self

        self._step_drift(x_df, y_df)

        t0 = time.perf_counter()
        if self.drifted and not usable:
            if self.verbose:
                print("AdpRecurrent: drift on a batch with < 1% positives, adaptation postponed")
            self.postponed = True
        else:
            if self.drifted and self.verbose:
                print("AdpRecurrent detected a drift")
            self._step_manage(x_df, y_df)
        self.time_adaptation = time.perf_counter() - t0

        self._step_train(x_df, y_df, usable)
        t0 = time.perf_counter()
        self.act_concept = self._update_threshold(self.act_concept)
        self.time_threshold = time.perf_counter() - t0

        if self.check is not None and not self.postponed and self.act_concept.model is not None:
            self.act_concept = self.check.update_concept(self.act_concept, x_df, y_df)

        self.total_time = time.perf_counter() - start
        return self

    def predict(self, data: pd.DataFrame, type: str = "prob", **kwargs: Any) -> pd.DataFrame | np.ndarray:
        """Predict class probabilities (``type='prob'``) or binary decisions (``type='class'``)."""
        if type not in ("prob", "class"):
            raise ValueError(f"type must be 'prob' or 'class', got '{type}'")
        df = data.reset_index(drop=True) if isinstance(data, pd.DataFrame) else pd.DataFrame(data)
        concept = self.act_concept
        ratio = math.nan

        if self.check is not None and len(df) >= self.warmup_size:
            chk = self.check
            stored = [cn for cn in self.model_manager.concept_storage if cn.model is not None]
            raw_cands = ([concept] if concept.model is not None else []) + stored
            seen_uids: set[int | None] = set()
            cands: list[Concept] = []
            for cn in raw_cands:
                if cn.uid not in seen_uids:
                    seen_uids.add(cn.uid)
                    cands.append(cn)

            if cands:
                no_history = chk.max_psi is None and all(chk.limit.is_empty(cn) for cn in cands)
                psis = np.full(len(cands), math.inf, dtype=float)
                ratios = np.full(len(cands), math.inf, dtype=float)
                for i, cn in enumerate(cands):
                    p = slct_psi_mean(df, cn.memory.X, chk.numerical_cols, chk.n_tiles)
                    if math.isnan(p):
                        continue
                    psis[i] = p
                    if no_history:
                        ratios[i] = 0.0
                    else:
                        lim = chk.limit.value(cands, i)
                        ratios[i] = (p / lim) if lim > 0 else (0.0 if p == 0.0 else math.inf)
                crit = self.rank_check.rank_criterion(psis, ratios)
                if np.any(np.isfinite(crit)):
                    best = int(np.argmin(crit))
                    concept = cands[best]
                    ratio = float(ratios[best])

        if concept.model is None and self.fallback_concept is not None and self.fallback_concept.model is not None:
            concept = self.fallback_concept

        self.last_predict_concept_uid = concept.uid
        self.last_predict_check_ratio = ratio

        if concept.model is None:
            if type == "class":
                return np.zeros(len(df), dtype=bool)
            slevels = getattr(self.method, "slevels", None) or [False, True]
            return pd.DataFrame(False, index=range(len(df)), columns=[str(lv) for lv in slevels])

        prob = concept.model.predict(concept.project(df))
        if type == "prob":
            return prob
        return _positive_proba(concept.model, concept.project(df)) > concept.th


# =============================================================================
# Reference derivations (adapt_* and recurrent_*)
# =============================================================================


def adapt_static(
    method: Any,
    train_size: int,
    memory: MemoryManager | None = None,
    warmup_size: int = 100,
    th: float | None = None,
) -> AdpRecurrent:
    """Baseline: static model trained once and never adapted.

    Porting:
        Mirrors ``ac_reference.R`` (``adapt_static``). Fidelity: exact.
    """
    return AdpRecurrent(
        method=method,
        drift_method=dfr_inactive(),
        model_manager=ConceptPoolInactive(),
        memory=memory if memory is not None else MemoryUndersampling(),
        trainer=TrainStatic(),
        train_size=train_size,
        warmup_size=warmup_size,
        th=th,
        rare_policy=RareDrop(),
        record_policy=RecAlways(),
    )


def adapt_retrain(
    method: Any,
    train_size: int,
    memory: MemoryManager | None = None,
    warmup_size: int = 100,
    th: float | None = None,
) -> AdpRecurrent:
    """Baseline: periodic retraining on the sliding window at every batch.

    Porting:
        Mirrors ``ac_reference.R`` (``adapt_retrain``). Fidelity: exact.
    """
    return AdpRecurrent(
        method=method,
        drift_method=dfr_inactive(),
        model_manager=ConceptPoolInactive(),
        memory=memory if memory is not None else MemoryUndersampling(),
        trainer=TrainRetrain(),
        train_size=train_size,
        warmup_size=warmup_size,
        th=th,
        rare_policy=RareDrop(),
        record_policy=RecAlways(),
    )


def adapt_incremental(
    method: Any,
    train_size: int,
    epochs: int = 5,
    memory: MemoryManager | None = None,
    warmup_size: int = 100,
    th: float | None = None,
) -> AdpRecurrent:
    """Baseline: incremental model updated with each batch.

    Porting:
        Mirrors ``ac_reference.R`` (``adapt_incremental``). Fidelity: exact.
    """
    return AdpRecurrent(
        method=method,
        drift_method=dfr_inactive(),
        model_manager=ConceptPoolInactive(),
        memory=memory if memory is not None else MemoryUndersampling(),
        trainer=TrainIncremental(epochs=epochs),
        train_size=train_size,
        warmup_size=warmup_size,
        th=th,
        rare_policy=RareDrop(),
        record_policy=RecAlways(),
    )


def adapt_reset(
    method: Any,
    train_size: int,
    detector: Drifter | None = None,
    memory: MemoryManager | None = None,
    warmup_size: int = 100,
    th: float | None = None,
) -> AdpRecurrent:
    """Baseline: detect-and-reset with no concept reuse.

    Porting:
        Mirrors ``ac_reference.R`` (``adapt_reset``). Fidelity: exact.
    """
    return AdpRecurrent(
        method=method,
        drift_method=detector if detector is not None else dfr_ddm(),
        model_manager=ConceptPoolInactive(),
        memory=memory if memory is not None else MemoryUndersampling(),
        trainer=TrainStatic(),
        train_size=train_size,
        warmup_size=warmup_size,
        th=th,
        rare_policy=RareDrop(),
        record_policy=RecAlways(),
    )


def recurrent_incremental(
    method: Any,
    train_size: int,
    numerical_cols: Sequence[str] | None = None,
    detector: Drifter | None = None,
    n_slots: int = 20,
    n_tiles: int = 5,
    max_psi: float | None = None,
    tol_quantile: float = 0.8,
    epochs: int = 5,
    memory: MemoryManager | None = None,
    warmup_size: int = 100,
    th: float | None = None,
    check: SlctPsi | None = None,
) -> AdpRecurrent:
    """Recurrent-concept method with incremental training (REMIND-I).

    Porting:
        Mirrors ``ac_reference.R`` (``recurrent_incremental``). Fidelity: exact.
    """
    return AdpRecurrent(
        method=method,
        drift_method=detector if detector is not None else dfr_passive(),
        model_manager=ConceptPool(
            SlctPsi(
                max_psi=max_psi,
                tol_quantile=tol_quantile,
                numerical_cols=numerical_cols,
                n_tiles=n_tiles,
            ),
            EvtLeastUsed(),
            n_slots=n_slots,
            history_order="before",
            history_init="blocks",
        ),
        memory=memory if memory is not None else MemoryUndersampling(),
        trainer=TrainIncremental(epochs=epochs),
        train_size=train_size,
        warmup_size=warmup_size,
        th=th,
        check=check,
        rare_policy=RareDrop(),
        record_policy=RecAlways(),
        check_rank=RankRatio(),
    )


def recurrent_ensemble(
    method: Any,
    train_size: int,
    numerical_cols: Sequence[str] | None = None,
    detector: Drifter | None = None,
    n_slots: int = 20,
    n_tiles: int = 5,
    max_psi: float | None = None,
    tol_quantile: float = 0.8,
    memory: MemoryManager | None = None,
    warmup_size: int = 100,
    th: float | None = None,
    check: SlctPsi | None = None,
) -> AdpRecurrent:
    """Recurrent-concept method with frozen concepts (REMIND-E).

    Porting:
        Mirrors ``ac_reference.R`` (``recurrent_ensemble``). Fidelity: exact.
    """
    return AdpRecurrent(
        method=method,
        drift_method=detector if detector is not None else dfr_passive(),
        model_manager=ConceptPool(
            SlctPsi(
                max_psi=max_psi,
                tol_quantile=tol_quantile,
                numerical_cols=numerical_cols,
                n_tiles=n_tiles,
            ),
            EvtLeastUsed(),
            n_slots=n_slots,
            history_order="before",
            history_init="blocks",
        ),
        memory=memory if memory is not None else MemoryUndersampling(),
        trainer=TrainStatic(),
        train_size=train_size,
        warmup_size=warmup_size,
        th=th,
        check=check,
        rare_policy=RareDrop(),
        record_policy=RecAlways(),
        check_rank=RankRatio(),
    )
