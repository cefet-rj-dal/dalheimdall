"""Concept memory managers and class-balancing policies.

Mirrors ``ac_memory_manager.R``, ``memory_oversampling.R``, and
``memory_undersampling.R`` from the R ``heimdall`` package.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from pydaltoolbox import BalOversampling, DalBase

__all__ = [
    "MemoryBasic",
    "MemoryManager",
    "MemoryOversampling",
    "MemoryUndersampling",
]


class MemoryManager(DalBase):
    """Stores a concept's data window and defines how training data is balanced.

    Porting:
        Mirrors ``ac_memory_manager.R`` (``memory_manager``). Fidelity: exact.
    """

    def __init__(self) -> None:
        self.X: pd.DataFrame = pd.DataFrame()
        self.y: pd.DataFrame = pd.DataFrame()

    def fit(self, X: pd.DataFrame, y: pd.DataFrame, **kwargs: Any) -> MemoryManager:
        self.X = X
        self.y = y
        return self

    def memory_balance(self, X: pd.DataFrame, y: pd.DataFrame) -> dict[str, pd.DataFrame]:
        """Return balanced ``{"X": X, "y": y}`` for training."""
        return {"X": X, "y": y}


class MemoryBasic(MemoryManager):
    """No balancing: returns the observed data window unchanged.

    Porting:
        Mirrors ``ac_memory_manager.R`` (``memory_basic``). Fidelity: exact.
    """


class MemoryOversampling(MemoryManager):
    """Balances concept memory using SMOTE oversampling via ``pydaltoolbox.BalOversampling``.

    Porting:
        Mirrors ``memory_oversampling.R`` (``memory_oversampling``). Fidelity: exact.
    """

    def memory_balance(self, X: pd.DataFrame, y: pd.DataFrame) -> dict[str, pd.DataFrame]:
        y_series = y.iloc[:, 0] if isinstance(y, pd.DataFrame) else pd.Series(y)
        counts = y_series.value_counts()
        if len(counts) != 2 or int(counts.min()) < 2:
            return {"X": X, "y": y}

        yname = y.columns[0] if isinstance(y, pd.DataFrame) else "target"
        data = X.copy().reset_index(drop=True)
        data[yname] = y_series.reset_index(drop=True)
        k = max(1, min(5, int(counts.min()) - 1))
        balanced = BalOversampling(yname, method="smote", k=k).transform(data)

        x_cols = [c for c in balanced.columns if c != yname]
        return {
            "X": balanced[x_cols].reset_index(drop=True),
            "y": balanced[[yname]].reset_index(drop=True),
        }


class MemoryUndersampling(MemoryManager):
    """Balances concept memory by randomly undersampling the majority class in temporal order.

    Porting:
        Mirrors ``memory_undersampling.R`` (``memory_undersampling``). Fidelity: exact.
    """

    def __init__(self, min_per_class: int = 50, seed: int | None = None) -> None:
        super().__init__()
        self.min_per_class: int = int(min_per_class)
        self.seed: int | None = seed

    def memory_balance(self, X: pd.DataFrame, y: pd.DataFrame) -> dict[str, pd.DataFrame]:
        y_vals = (y.iloc[:, 0] if isinstance(y, pd.DataFrame) else pd.Series(y)).to_numpy()
        idx_true = np.flatnonzero(y_vals == True)
        idx_false = np.flatnonzero(y_vals == False)
        if min(idx_true.size, idx_false.size) < self.min_per_class:
            return {"X": X, "y": y}

        rng = np.random.default_rng(self.seed)
        n_minor = min(idx_true.size, idx_false.size)
        if idx_true.size <= idx_false.size:
            idx_false = rng.choice(idx_false, size=n_minor, replace=False)
        else:
            idx_true = rng.choice(idx_true, size=n_minor, replace=False)

        keep = np.sort(np.concatenate([idx_true, idx_false]))
        return {
            "X": X.iloc[keep].reset_index(drop=True),
            "y": y.iloc[keep].reset_index(drop=True),
        }
