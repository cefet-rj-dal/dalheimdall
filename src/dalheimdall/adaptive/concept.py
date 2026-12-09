"""Concept representation, trainers, and concept pool for recurrent drift adaptation.

Mirrors ``adp_recurrent.R`` (``new_concept``/``project``), ``ac_trainer.R``, and
``ac_manager.R`` from the R ``heimdall`` package.
"""
from __future__ import annotations

import copy
from typing import Any

import numpy as np
import pandas as pd
from pydaltoolbox import DalBase

from ..memory import MemoryBasic, MemoryManager

__all__ = [
    "Concept",
    "ConceptPool",
    "ConceptPoolInactive",
    "ModelTrainer",
    "TrainIncremental",
    "TrainRetrain",
    "TrainStatic",
]


class Concept:
    """A concept learned for one regime in ``AdpRecurrent``.

    Holds the fitted ``model``, preprocessing ``pipeline``, data ``memory``
    window, decision threshold ``th``, learned-limit ``history``, selector
    ``cache``, ``uid``, pool ``slot`` (``-1`` = not in pool), and ``version``.

    Porting:
        Mirrors ``adp_recurrent.R`` (``new_concept`` / ``project.concept``). Fidelity: exact.
    """

    def __init__(self, memory: MemoryManager | None = None) -> None:
        self.model: Any = None
        self.uid: int | None = None
        self.memory: MemoryManager = copy.deepcopy(memory) if memory is not None else MemoryBasic()
        self.qty: int = 0
        self.slot: int = -1
        self.pipeline: Any = None
        self.history: dict[str, list[float]] = {}
        self.cache: dict[str, Any] = {}
        self.version: dict[str, int] = {"data": 0, "model": 0}
        self.th: float = 0.5
        self.th_version: dict[str, int] | None = None

    def project(self, data: pd.DataFrame) -> pd.DataFrame:
        """Project ``data`` into this concept's model input space."""
        return self.pipeline.transform(data)


def push_window(
    win: dict[str, pd.DataFrame | None],
    x: pd.DataFrame,
    y: pd.DataFrame,
    train_size: int,
) -> dict[str, pd.DataFrame]:
    """Append a batch to a sliding window of at most ``train_size`` rows."""
    prev_x = win.get("x")
    prev_y = win.get("y")
    new_x = x.reset_index(drop=True) if (prev_x is None or len(prev_x) == 0) else pd.concat(
        [prev_x, x], ignore_index=True
    )
    new_y = y.reset_index(drop=True) if (prev_y is None or len(prev_y) == 0) else pd.concat(
        [prev_y, y], ignore_index=True
    )
    if len(new_x) > train_size:
        new_x = new_x.iloc[-train_size:].reset_index(drop=True)
        new_y = new_y.iloc[-train_size:].reset_index(drop=True)
    return {"x": new_x, "y": new_y}


def advance_window(
    concept: Concept,
    x: pd.DataFrame,
    y: pd.DataFrame,
    rsrc: dict[str, Any],
) -> Concept:
    """Slide a concept's data window and refit its memory."""
    win = push_window({"x": concept.memory.X, "y": concept.memory.y}, x, y, rsrc["train_size"])
    mem = copy.deepcopy(rsrc["memory"])
    mem.fit(win["x"], win["y"])
    concept.memory = mem
    concept.version["data"] += 1
    return concept


def _prepare_target_for_model(y_df: pd.DataFrame, model: Any) -> pd.DataFrame:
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


def full_train(
    concept: Concept,
    mem: MemoryManager,
    rsrc: dict[str, Any],
) -> dict[str, Any]:
    """Fit preprocessing, balance projected features, and fit the concept's model."""
    pipeline = copy.deepcopy(rsrc["preprocess"]).fit(mem.X)
    concept.pipeline = pipeline
    xp = pipeline.transform(mem.X)
    balanced = rsrc["memory"].memory_balance(xp, mem.y)
    if len(balanced["X"]) < rsrc["warmup_size"]:
        return {"concept": concept, "trained": False}
    model_copy = copy.deepcopy(rsrc["method"])
    y_fit = _prepare_target_for_model(balanced["y"], model_copy)
    train_df = pd.concat(
        [balanced["X"].reset_index(drop=True), y_fit],
        axis=1,
    )
    concept.model = model_copy.fit(train_df)
    return {"concept": concept, "trained": True}


class ModelTrainer(DalBase):
    """Base class for model-training activities on an existing concept.

    Porting:
        Mirrors ``ac_trainer.R`` (``model_trainer``). Fidelity: exact.
    """

    def advance_concept(
        self,
        concept: Concept,
        x: pd.DataFrame,
        y: pd.DataFrame,
        usable: bool,
        rsrc: dict[str, Any],
    ) -> dict[str, Any]:
        raise NotImplementedError


class TrainStatic(ModelTrainer):
    """Frozen concept trainer: neither memory nor model change after initial training.

    Porting:
        Mirrors ``ac_trainer.R`` (``train_static``). Fidelity: exact.
    """

    def advance_concept(
        self,
        concept: Concept,
        x: pd.DataFrame,
        y: pd.DataFrame,
        usable: bool,
        rsrc: dict[str, Any],
    ) -> dict[str, Any]:
        return {"concept": concept, "trained": False}


class TrainRetrain(ModelTrainer):
    """Slides the concept window and retrains the model from scratch on each batch.

    Porting:
        Mirrors ``ac_trainer.R`` (``train_retrain``). Fidelity: exact.
    """

    def advance_concept(
        self,
        concept: Concept,
        x: pd.DataFrame,
        y: pd.DataFrame,
        usable: bool,
        rsrc: dict[str, Any],
    ) -> dict[str, Any]:
        concept = advance_window(concept, x, y, rsrc)
        ft = full_train(concept, concept.memory, rsrc)
        concept = ft["concept"]
        if ft["trained"]:
            concept.version["model"] += 1
        return {"concept": concept, "trained": ft["trained"]}


class TrainIncremental(ModelTrainer):
    """Slides the concept window and updates the existing model with the current batch only.

    Porting:
        Mirrors ``ac_trainer.R`` (``train_incremental``). Fidelity: exact.
    """

    def __init__(self, epochs: int | None = None) -> None:
        if epochs is not None and (isinstance(epochs, bool) or not isinstance(epochs, (int, float)) or epochs < 1):
            raise ValueError("epochs must be None or a single number >= 1")
        self.epochs: int | None = int(epochs) if epochs is not None else None

    def advance_concept(
        self,
        concept: Concept,
        x: pd.DataFrame,
        y: pd.DataFrame,
        usable: bool,
        rsrc: dict[str, Any],
    ) -> dict[str, Any]:
        concept = advance_window(concept, x, y, rsrc)
        if not usable:
            return {"concept": concept, "trained": False}
        model = concept.model
        if self.epochs is not None and hasattr(model, "epochs"):
            model.epochs = self.epochs
        y_fit = _prepare_target_for_model(y, model)
        batch_df = pd.concat(
            [concept.project(x).reset_index(drop=True), y_fit],
            axis=1,
        )
        concept.model = model.fit(batch_df)
        concept.version["model"] += 1
        return {"concept": concept, "trained": True}


class ConceptPool(DalBase):
    """Stores concepts in fixed slots and selects/evicts them across recurring regimes.

    Porting:
        Mirrors ``ac_manager.R`` (``concept_pool``). Fidelity: exact.
    """

    def __init__(
        self,
        model_selector: Any,
        model_deleter: Any,
        n_slots: int = 1,
        history_order: str = "before",
        history_init: str = "none",
    ) -> None:
        if history_order not in ("before", "after"):
            raise ValueError(f"history_order must be 'before' or 'after', got '{history_order}'")
        if history_init not in ("none", "blocks"):
            raise ValueError(f"history_init must be 'none' or 'blocks', got '{history_init}'")
        if history_order == "after" and history_init == "none":
            raise ValueError("history_order = 'after' requires history_init = 'blocks'")

        self.model_selector = model_selector
        self.model_deleter = model_deleter
        self.n_slots: int = int(n_slots)
        self.history_order: str = history_order
        self.history_init: str = history_init
        self.concept_storage: list[Concept] = [Concept() for _ in range(self.n_slots)]

    def add_concept(self, concept: Concept) -> ConceptPool:
        slot = concept.slot
        if slot < 0:
            empty = [i for i, cn in enumerate(self.concept_storage) if cn.qty == 0]
            slot = empty[0] if empty else self.model_deleter.evict(self.concept_storage)
        concept.slot = -1
        self.concept_storage[slot] = concept
        return self

    def check_concept(self, X: pd.DataFrame, y: pd.DataFrame) -> dict[str, Any]:
        valid = [i for i, cn in enumerate(self.concept_storage) if cn.qty > 0]
        if not valid:
            return {"mm": self, "sc": None}
        sel = self.model_selector.select_model(self.concept_storage, valid, X, y)
        self.concept_storage = sel["cl"]
        if sel["sc"] is None:
            return {"mm": self, "sc": None}
        chosen = self.concept_storage[sel["sc"]]
        chosen.slot = sel["sc"]
        return {"mm": self, "sc": chosen}

    def update_concept(
        self,
        concept: Concept,
        X: pd.DataFrame,
        y: pd.DataFrame,
        stage: str = "before",
        record: bool = True,
        **kwargs: Any,
    ) -> Concept:
        if self.model_selector is None:
            return concept
        before = self.history_order == "before"
        if stage == "before":
            return self.model_selector.update_concept(
                concept, X, y, phase="observe", record=record and before, **kwargs
            )
        if not before and record and concept.model is not None:
            concept = self.model_selector.update_concept(
                concept, X, y, phase="observe", record=True, **kwargs
            )
        return self.model_selector.update_concept(concept, X, y, phase="adapt", **kwargs)

    def init_history(self, concept: Concept, block_size: int, **kwargs: Any) -> Concept:
        if self.history_init != "blocks" or self.model_selector is None:
            return concept
        return self.model_selector.init_history(concept, block_size, **kwargs)


class ConceptPoolInactive(ConceptPool):
    """Inactive concept pool that never stores or reuses concepts.

    Porting:
        Mirrors ``ac_manager.R`` (``concept_pool_inactive``). Fidelity: exact.
    """

    def __init__(self) -> None:
        super().__init__(model_selector=None, model_deleter=None, n_slots=1)

    def add_concept(self, concept: Concept) -> ConceptPoolInactive:
        return self

    def check_concept(self, X: pd.DataFrame, y: pd.DataFrame) -> dict[str, Any]:
        return {"mm": self, "sc": None}
