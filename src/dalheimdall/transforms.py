"""Preprocessing transforms for streaming data pipelines.

Mirrors ``trans_one_hot.R`` and ``trans_pipeline.R`` from the R ``heimdall`` package.
"""
from __future__ import annotations

import copy
from collections.abc import Sequence
from typing import Any

import pandas as pd
from pydaltoolbox import DalTransform

from .utils import one_hot_apply, one_hot_fit

__all__ = ["OneHot", "TransPipeline"]


class OneHot(DalTransform):
    """Fitted one-hot encoder transform for categorical, string, and boolean columns.

    Learns the set of categories during :meth:`fit` and always emits the same column
    schema during :meth:`transform`: absent categories become zero columns, unseen
    categories are ignored, and numeric columns pass through unchanged.

    Porting:
        Mirrors ``trans_one_hot.R`` (``one_hot``). Fidelity: exact.
    """

    def __init__(self) -> None:
        self.encoder: dict[str, Any] | None = None

    def fit(self, data: Any, **kwargs: Any) -> OneHot:
        df = data if isinstance(data, pd.DataFrame) else pd.DataFrame(data)
        self.encoder = one_hot_fit(df)
        return self

    def transform(self, data: Any, **kwargs: Any) -> pd.DataFrame:
        if self.encoder is None:
            raise RuntimeError("OneHot: call fit() before transform().")
        df = data if isinstance(data, pd.DataFrame) else pd.DataFrame(data)
        return one_hot_apply(self.encoder, df)


class TransPipeline(DalTransform):
    """Sequential pipeline of ``DalTransform`` steps.

    Porting:
        Mirrors ``trans_pipeline.R`` (``trans_pipeline``). Fidelity: exact.
    """

    def __init__(self, steps: Sequence[DalTransform]) -> None:
        self.steps: list[DalTransform] = list(steps)
        self.fitted: list[DalTransform] | None = None

    def fit(self, data: Any, **kwargs: Any) -> TransPipeline:
        fitted: list[DalTransform] = []
        current = data
        for step in self.steps:
            step_copy = copy.deepcopy(step)
            step_copy.fit(current)
            current = step_copy.transform(current)
            fitted.append(step_copy)
        self.fitted = fitted
        return self

    def transform(self, data: Any, **kwargs: Any) -> Any:
        steps = self.fitted if self.fitted is not None else self.steps
        current = data
        for step in steps:
            current = step.transform(current)
        return current
