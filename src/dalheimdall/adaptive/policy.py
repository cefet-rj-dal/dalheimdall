"""Optional admission/recording policies and learned acceptance limits.

Mirrors ``ac_policy.R`` and ``learned_limit`` in ``ac_selector.R`` from the R
``heimdall`` package.
"""
from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np
from pydaltoolbox import DalBase

from ..base import Drifter, dfr_passive

__all__ = [
    "LearnedLimit",
    "RareDrop",
    "RareKeep",
    "RarePolicy",
    "RecAlways",
    "RecStable",
    "RecordPolicy",
]


class RarePolicy(DalBase):
    """Base class of the rare-batch admission activity (< 1% positives).

    Porting:
        Mirrors ``ac_policy.R`` (``rare_policy``). Fidelity: exact.
    """

    def rare_dropped(self, usable: bool) -> bool:
        raise NotImplementedError


class RareKeep(RarePolicy):
    """Neutral admission policy: never drops rare batches (only postpones adaptation).

    Porting:
        Mirrors ``ac_policy.R`` (``rare_keep``). Fidelity: exact.
    """

    def rare_dropped(self, usable: bool) -> bool:
        return False


class RareDrop(RarePolicy):
    """Admission policy that discards labeled batches with < 1% positives.

    Porting:
        Mirrors ``ac_policy.R`` (``rare_drop``). Fidelity: exact.
    """

    def rare_dropped(self, usable: bool) -> bool:
        return not bool(usable)


class RecordPolicy(DalBase):
    """Base class of the learned-limit recording activity.

    Porting:
        Mirrors ``ac_policy.R`` (``record_policy``). Fidelity: exact.
    """

    def record_limits(self, drifted: bool, drift_method: Drifter) -> bool:
        raise NotImplementedError


class RecAlways(RecordPolicy):
    """Neutral recording policy: every batch reaching the concept pool records.

    Porting:
        Mirrors ``ac_policy.R`` (``rec_always``). Fidelity: exact.
    """

    def record_limits(self, drifted: bool, drift_method: Drifter) -> bool:
        return True


class RecStable(RecordPolicy):
    """Records only batches not flagged by a real (non-passive) drift detector.

    Porting:
        Mirrors ``ac_policy.R`` (``rec_stable``). Fidelity: exact.
    """

    def record_limits(self, drifted: bool, drift_method: Drifter) -> bool:
        return not (bool(drifted) and not isinstance(drift_method, dfr_passive))


class LearnedLimit:
    """Acceptance limit shared by concept selectors (fixed or quantile-learned).

    Porting:
        Mirrors ``ac_selector.R`` (``learned_limit``). Fidelity: exact.
    """

    def __init__(
        self,
        fixed: float | None = None,
        quantile: float = 0.8,
        key: str = "limit",
        min_history: int = 5,
    ) -> None:
        self.fixed: float | None = fixed
        self.quantile: float = float(quantile)
        self.key: str = key
        self.min_history: int = int(min_history)

    def record(self, concept: Any, value: float) -> Any:
        """Append a finite statistic to ``concept.history[self.key]``."""
        if value is not None and not math.isnan(float(value)):
            hist = concept.history.setdefault(self.key, [])
            hist.append(float(value))
        return concept

    def init(self, concept: Any, values: Iterable[float]) -> Any:
        """Initialize ``concept.history[self.key]`` from block values."""
        clean = [float(v) for v in values if v is not None and not math.isnan(float(v))]
        if clean:
            concept.history[self.key] = clean
        return concept

    def is_empty(self, concept: Any) -> bool:
        return len(concept.history.get(self.key, [])) == 0

    def value(self, concept_list: Sequence[Any], idx: int) -> float:
        """Compute acceptance limit for concept ``idx`` (with cross-concept pooling)."""
        if self.fixed is not None:
            return float(self.fixed)
        h = list(concept_list[idx].history.get(self.key, []))
        if len(h) < self.min_history:
            pooled: list[float] = []
            for cn in concept_list:
                pooled.extend(cn.history.get(self.key, []))
            h = pooled
        if not h:
            return 0.0
        return float(np.quantile(h, self.quantile))
