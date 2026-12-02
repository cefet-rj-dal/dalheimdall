"""Streaming normalizers with bounded or full history memory.

Mirrors ``ac_norm.R`` from the R ``heimdall`` package.
"""
from __future__ import annotations

import warnings
from typing import Any

import pandas as pd
from pydaltoolbox import DalTransform, MinMax

from .utils import check_positive_integer, keep_last_rows

__all__ = ["NrmBase", "NrmMemory"]


class NrmBase(DalTransform):
    """Ancestor class for streaming normalization wrappers.

    Porting:
        Mirrors ``ac_norm.R`` (``nrm_base``). Fidelity: exact.
    """

    def __init__(self, norm_class: DalTransform) -> None:
        self.model: DalTransform = norm_class
        self.data: pd.DataFrame = pd.DataFrame()


class NrmMemory(NrmBase):
    """Normalizer that retains a history of seen rows to estimate parameters.

    Parameters
    ----------
    norm_class : DalTransform, optional
        Underlying normalizer instance (defaults to ``pydaltoolbox.MinMax()``).
    max_size : int or None, optional
        Maximum number of rows kept in memory (oldest dropped first). ``None``
        retains the entire history.

    Porting:
        Mirrors ``ac_norm.R`` (``nrm_memory``). Fidelity: exact.
    """

    def __init__(
        self,
        norm_class: DalTransform | None = None,
        max_size: int | None = None,
    ) -> None:
        if max_size is not None:
            max_size = check_positive_integer(max_size, "max_size", min_value=1)
        super().__init__(norm_class=norm_class if norm_class is not None else MinMax())
        self.max_size: int | None = max_size

    def fit(self, data: Any, **kwargs: Any) -> NrmMemory:
        df = data.copy() if isinstance(data, pd.DataFrame) else pd.DataFrame(data)
        if self.data is None or len(self.data) == 0:
            self.data = df.reset_index(drop=True)
        else:
            missing_in_history = [c for c in df.columns if c not in self.data.columns]
            if missing_in_history:
                warnings.warn(
                    "NrmMemory: Some categories present in most recent data are not on the "
                    "history dataset. Creating zero columns.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                for col in missing_in_history:
                    self.data[col] = 0.0

            missing_in_recent = [c for c in self.data.columns if c not in df.columns]
            if missing_in_recent:
                warnings.warn(
                    "NrmMemory: Some categories present in history data are not on the "
                    "most recent dataset. Creating zero columns.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                for col in missing_in_recent:
                    df[col] = 0.0

            self.data = pd.concat(
                [self.data, df[list(self.data.columns)]],
                ignore_index=True,
            )

        self.data = keep_last_rows(self.data, self.max_size)
        self.model.fit(self.data)
        return self

    def transform(self, data: Any, **kwargs: Any) -> pd.DataFrame:
        df = data.copy() if isinstance(data, pd.DataFrame) else pd.DataFrame(data)
        if self.data is not None and len(self.data.columns) > 0:
            missing_in_recent = [c for c in self.data.columns if c not in df.columns]
            if missing_in_recent:
                warnings.warn(
                    "NrmMemory: Some categories present in history data are not on the "
                    "most recent dataset. Creating zero columns.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                for col in missing_in_recent:
                    df[col] = 0.0
            df = df[list(self.data.columns)]
        return self.model.transform(df)

    def inverse_transform(self, data: Any, **kwargs: Any) -> pd.DataFrame:
        df = data if isinstance(data, pd.DataFrame) else pd.DataFrame(data)
        return self.model.inverse_transform(df)
