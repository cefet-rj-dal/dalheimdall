"""Concept selectors, evictors, and predict-time rankers for ``AdpRecurrent``.

Mirrors ``ac_selector.R``, ``slct_psi.R``, ``slct_error_metrics.R``,
``slct_psi_then_best.R``, ``slct_psi_then_error.R``, ``slct_ae.R``,
``slct_less_used.R``, and ``slct_redundant.R`` from the R ``heimdall`` package.
"""
from __future__ import annotations

import copy
import math
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import pandas as pd
from pydaltoolbox import AutoencBaseE, AutoencBaseEd, DalBase

from ..metrics import Metric, MtAccuracy
from ..utils import as_binary
from .concept import Concept, TrainIncremental
from .policy import LearnedLimit

__all__ = [
    "ConceptRanker",
    "Evictor",
    "EvtLeastUsed",
    "EvtRedundant",
    "RankPsi",
    "RankRatio",
    "Selector",
    "SlctAe",
    "SlctErrorMetrics",
    "SlctInactive",
    "SlctPsi",
    "SlctPsiThenBest",
    "SlctPsiThenError",
]


def _positive_proba(model: Any, features: pd.DataFrame) -> np.ndarray:
    preds = model.predict(features)
    if isinstance(preds, pd.DataFrame):
        return (
            preds.iloc[:, 1].to_numpy(dtype=float)
            if preds.shape[1] > 1
            else preds.iloc[:, 0].to_numpy(dtype=float)
        )
    arr = np.asarray(preds, dtype=float)
    return arr[:, 1] if arr.ndim == 2 and arr.shape[1] > 1 else arr.ravel()


def slct_psi_symmetric(p: np.ndarray, q: np.ndarray, pseudo: float = 0.005) -> float:
    """Symmetric PSI with additive smoothing."""
    p_s = (p + pseudo) / (float(np.sum(p)) + p.size * pseudo)
    q_s = (q + pseudo) / (float(np.sum(q)) + q.size * pseudo)
    return float(np.sum((p_s - q_s) * np.log(p_s / q_s)))


def slct_psi_numerical(
    x_batch: np.ndarray | pd.Series,
    x_concept: np.ndarray | pd.Series,
    n_tiles: int,
) -> float:
    """PSI of a numerical feature using quantile bins over the combined sample."""
    xb = np.asarray(x_batch, dtype=float).ravel()
    xc = np.asarray(x_concept, dtype=float).ravel()
    x_all = np.concatenate([xb, xc])
    x_all = x_all[~np.isnan(x_all)]
    if x_all.size < 2:
        return 0.0

    probs = np.linspace(0.0, 1.0, n_tiles + 1)
    breaks = np.unique(np.quantile(x_all, probs))
    if breaks.size == 1:
        breaks = np.array([breaks[0] - 1e-6, breaks[0] + 1e-6], dtype=float)

    def _dist(arr: np.ndarray) -> np.ndarray:
        clean = arr[(~np.isnan(arr)) & (arr >= breaks[0]) & (arr <= breaks[-1])]
        if clean.size == 0:
            return np.zeros(breaks.size - 1, dtype=float)
        counts, _ = np.histogram(clean, bins=breaks)
        total = float(np.sum(counts))
        return counts.astype(float) / total if total > 0 else np.zeros(breaks.size - 1, dtype=float)

    return slct_psi_symmetric(_dist(xb), _dist(xc))


def slct_psi_categorical(
    x_batch: np.ndarray | pd.Series,
    x_concept: np.ndarray | pd.Series,
) -> float:
    """PSI of a categorical feature from level frequencies."""
    sb = pd.Series(x_batch).dropna().astype(str)
    sc = pd.Series(x_concept).dropna().astype(str)
    levels = list(dict.fromkeys(sb.tolist() + sc.tolist()))
    if not levels:
        return 0.0

    def _freq(s: pd.Series) -> np.ndarray:
        if len(s) == 0:
            return np.zeros(len(levels), dtype=float)
        vc = s.value_counts()
        return np.array([vc.get(lv, 0) / len(s) for lv in levels], dtype=float)

    return slct_psi_symmetric(_freq(sb), _freq(sc))


def slct_psi_mean(
    X: pd.DataFrame,
    x_concept: pd.DataFrame,
    numerical_cols: Sequence[str] | None,
    n_tiles: int,
) -> float:
    """Mean PSI over shared columns between ``X`` and ``x_concept``."""
    if x_concept is None or len(x_concept) == 0:
        return math.nan
    num_cols = (
        [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c]) and not pd.api.types.is_bool_dtype(X[c])]
        if numerical_cols is None
        else list(numerical_cols)
    )
    cols = [c for c in X.columns if c in x_concept.columns]
    if not cols:
        return math.nan
    vals = [
        slct_psi_numerical(X[c], x_concept[c], n_tiles)
        if c in num_cols
        else slct_psi_categorical(X[c], x_concept[c])
        for c in cols
    ]
    return float(np.mean(vals))


class Selector(DalBase):
    """Base class for concept selectors in ``ConceptPool``.

    Porting:
        Mirrors ``ac_selector.R`` (``selector``). Fidelity: exact.
    """

    def select_model(
        self,
        concept_list: list[Concept],
        valid_indices: list[int],
        X: pd.DataFrame,
        y: pd.DataFrame | None,
    ) -> dict[str, Any]:
        raise NotImplementedError

    def update_concept(
        self,
        concept: Concept,
        X: pd.DataFrame,
        y: pd.DataFrame | None,
        phase: str = "observe",
        record: bool = True,
        **kwargs: Any,
    ) -> Concept:
        return concept

    def init_history(self, concept: Concept, block_size: int, **kwargs: Any) -> Concept:
        return concept


class SlctInactive(Selector):
    """Inactive selector that always reactivates slot 0.

    Porting:
        Mirrors ``ac_selector.R`` (``slct_inactive``). Fidelity: exact.
    """

    def select_model(
        self,
        concept_list: list[Concept],
        valid_indices: list[int],
        X: pd.DataFrame,
        y: pd.DataFrame | None,
    ) -> dict[str, Any]:
        return {"cl": concept_list, "sc": 0}


class SlctPsi(Selector):
    """PSI-based concept selector with fixed or quantile-learned acceptance limit.

    Porting:
        Mirrors ``slct_psi.R`` (``slct_psi``). Fidelity: exact.
    """

    def __init__(
        self,
        max_psi: float | None = None,
        tol_quantile: float = 0.8,
        numerical_cols: Sequence[str] | None = None,
        n_tiles: int = 10,
        rank_by: str = "psi",
    ) -> None:
        if rank_by not in ("psi", "ratio"):
            raise ValueError(f"rank_by must be 'psi' or 'ratio', got '{rank_by}'")
        self.max_psi: float | None = max_psi
        self.tol_quantile: float = float(tol_quantile)
        self.numerical_cols: list[str] | None = list(numerical_cols) if numerical_cols is not None else None
        self.n_tiles: int = int(n_tiles)
        self.rank_by: str = rank_by
        self.limit: LearnedLimit = LearnedLimit(fixed=max_psi, quantile=tol_quantile, key="slct_psi")

    def rank_approved(
        self,
        concept_list: list[Concept],
        valid_indices: list[int],
        X: pd.DataFrame,
    ) -> list[int]:
        approved: list[tuple[int, float, float]] = []
        for idx in valid_indices:
            p = slct_psi_mean(X, concept_list[idx].memory.X, self.numerical_cols, self.n_tiles)
            if math.isnan(p):
                continue
            lim = self.limit.value(concept_list, idx)
            if p > lim:
                continue
            ratio = (p / lim) if lim > 0 else 0.0
            approved.append((idx, p, ratio))
        if self.rank_by == "ratio":
            approved.sort(key=lambda item: (item[2], item[1]))
        else:
            approved.sort(key=lambda item: item[1])
        return [item[0] for item in approved]

    def select_model(
        self,
        concept_list: list[Concept],
        valid_indices: list[int],
        X: pd.DataFrame,
        y: pd.DataFrame | None,
    ) -> dict[str, Any]:
        approved = self.rank_approved(concept_list, valid_indices, X)
        return {"cl": concept_list, "sc": approved[0] if approved else None}

    def update_concept(
        self,
        concept: Concept,
        X: pd.DataFrame,
        y: pd.DataFrame | None,
        phase: str = "observe",
        record: bool = True,
        **kwargs: Any,
    ) -> Concept:
        if phase != "observe" or not record or self.max_psi is not None:
            return concept
        val = slct_psi_mean(X, concept.memory.X, self.numerical_cols, self.n_tiles)
        return self.limit.record(concept, val)

    def init_history(self, concept: Concept, block_size: int, **kwargs: Any) -> Concept:
        if self.max_psi is not None:
            return concept
        x = concept.memory.X
        n = len(x)
        k_blocks = n // block_size
        if k_blocks < 2:
            return concept
        offset = n - k_blocks * block_size
        vals: list[float] = []
        for k in range(k_blocks):
            start = offset + k * block_size
            end = start + block_size
            block = x.iloc[start:end]
            rest = pd.concat([x.iloc[:start], x.iloc[end:]], ignore_index=True)
            vals.append(slct_psi_mean(block, rest, self.numerical_cols, self.n_tiles))
        return self.limit.init(concept, vals)


class SlctErrorMetrics(Selector):
    """Error-metric concept selector comparing batch error to concept memory error.

    Porting:
        Mirrors ``slct_error_metrics.R`` (``slct_error_metrics``). Fidelity: exact.
    """

    def __init__(
        self,
        tolerance: float | None = None,
        tol_quantile: float = 0.8,
        th: float | None = None,
        metric: Metric | None = None,
        init_blocks: bool = False,
    ) -> None:
        self.tolerance: float | None = tolerance
        self.tol_quantile: float = float(tol_quantile)
        self.th: float | None = th
        self.metric: Metric = metric if metric is not None else MtAccuracy()
        self.init_blocks: bool = bool(init_blocks)
        self.limit: LearnedLimit = LearnedLimit(fixed=tolerance, quantile=tol_quantile, key="error_gap")

    def error_values(
        self,
        concept: Concept,
        X: pd.DataFrame,
        y: pd.DataFrame,
    ) -> dict[str, Any]:
        out: dict[str, Any] = {"concept": concept, "err_batch": math.nan, "err_concept": math.nan}
        if concept.model is None:
            return out
        th = concept.th if self.th is None else self.th

        def _metric_on(x_df: pd.DataFrame, y_series: pd.Series) -> float:
            pred = _positive_proba(concept.model, concept.project(x_df)) > th
            truth = as_binary(y_series, "y")
            m = self.metric.evaluate(pred, truth)
            return math.nan if (m is None or math.isnan(float(m))) else float(m)

        m_batch = _metric_on(X, y.iloc[:, 0])
        if math.isnan(m_batch):
            return out
        out["err_batch"] = 1.0 - m_batch

        v = concept.version
        st = concept.cache.get("error")
        if st is not None and st["data_v"] == v["data"] and st["model_v"] == v["model"] and st["th"] == th:
            m_concept = st["result"]
        else:
            if len(concept.memory.X) == 0:
                return out
            m_concept = _metric_on(concept.memory.X, concept.memory.y.iloc[:, 0])
            if math.isnan(m_concept):
                return out
            concept.cache["error"] = {
                "result": m_concept,
                "data_v": v["data"],
                "model_v": v["model"],
                "th": th,
            }
        out["err_concept"] = 1.0 - m_concept
        return out

    def select_model(
        self,
        concept_list: list[Concept],
        valid_indices: list[int],
        X: pd.DataFrame,
        y: pd.DataFrame | None,
    ) -> dict[str, Any]:
        sc: int | None = None
        min_err = math.inf
        for idx in valid_indices:
            res = self.error_values(concept_list[idx], X, y)
            concept_list[idx] = res["concept"]
            if math.isnan(res["err_concept"]):
                continue
            tol = self.limit.value(concept_list, idx)
            if res["err_batch"] <= res["err_concept"] + tol and res["err_batch"] < min_err:
                sc = idx
                min_err = res["err_batch"]
        return {"cl": concept_list, "sc": sc}

    def update_concept(
        self,
        concept: Concept,
        X: pd.DataFrame,
        y: pd.DataFrame | None,
        phase: str = "observe",
        record: bool = True,
        **kwargs: Any,
    ) -> Concept:
        if phase != "observe" or not record or self.tolerance is not None or y is None:
            return concept
        res = self.error_values(concept, X, y)
        return self.limit.record(res["concept"], res["err_batch"] - res["err_concept"])

    def init_history(
        self,
        concept: Concept,
        block_size: int,
        fit_block: Callable[[pd.DataFrame, pd.DataFrame], Concept | None] | None = None,
        **kwargs: Any,
    ) -> Concept:
        if not self.init_blocks or self.tolerance is not None or fit_block is None:
            return concept
        x = concept.memory.X
        y = concept.memory.y
        n = len(x)
        k_blocks = n // block_size
        if k_blocks < 2:
            return concept
        offset = n - k_blocks * block_size
        vals: list[float] = []
        for k in range(k_blocks):
            start = offset + k * block_size
            end = start + block_size
            x_rest = pd.concat([x.iloc[:start], x.iloc[end:]], ignore_index=True)
            y_rest = pd.concat([y.iloc[:start], y.iloc[end:]], ignore_index=True)
            cn = fit_block(x_rest, y_rest)
            if cn is None:
                continue
            res = self.error_values(cn, x.iloc[start:end], y.iloc[start:end])
            vals.append(res["err_batch"] - res["err_concept"])
        return self.limit.init(concept, vals)


class SlctPsiThenBest(Selector):
    """Hybrid selector: PSI gate followed by best F1 on the labeled batch.

    Porting:
        Mirrors ``slct_psi_then_best.R`` (``slct_psi_then_best``). Fidelity: exact.
    """

    def __init__(
        self,
        max_psi: float | None = None,
        tol_quantile: float = 0.8,
        numerical_cols: Sequence[str] | None = None,
        n_tiles: int = 10,
        among: str = "all",
    ) -> None:
        if among not in ("all", "approved"):
            raise ValueError(f"among must be 'all' or 'approved', got '{among}'")
        self.psi = SlctPsi(max_psi, tol_quantile, numerical_cols, n_tiles)
        self.among = among

    def select_model(
        self,
        concept_list: list[Concept],
        valid_indices: list[int],
        X: pd.DataFrame,
        y: pd.DataFrame | None,
    ) -> dict[str, Any]:
        approved = self.psi.rank_approved(concept_list, valid_indices, X)
        if not approved:
            return {"cl": concept_list, "sc": None}

        truth = as_binary(y.iloc[:, 0], "y").astype(bool)
        cands = approved if self.among == "approved" else valid_indices
        scored: list[tuple[float, int, int]] = []
        for idx in cands:
            cn = concept_list[idx]
            if cn.model is None:
                continue
            pred = _positive_proba(cn.model, cn.project(X)) > cn.th
            tp = int(np.sum(pred & truth))
            fp = int(np.sum(pred & ~truth))
            fn = int(np.sum(~pred & truth))
            denom = 2 * tp + fp + fn
            f1 = (2.0 * tp / denom) if denom > 0 else -1.0
            scored.append((-f1, fp + fn, idx))
        if not scored:
            return {"cl": concept_list, "sc": approved[0]}
        scored.sort(key=lambda item: (item[0], item[1]))
        return {"cl": concept_list, "sc": scored[0][2]}

    def update_concept(self, concept: Concept, X: pd.DataFrame, y: pd.DataFrame | None, **kwargs: Any) -> Concept:
        return self.psi.update_concept(concept, X, y, **kwargs)

    def init_history(self, concept: Concept, block_size: int, **kwargs: Any) -> Concept:
        return self.psi.init_history(concept, block_size)


class SlctPsiThenError(Selector):
    """Hybrid selector: PSI filter followed by error-tolerance acceptance.

    Porting:
        Mirrors ``slct_psi_then_error.R`` (``slct_psi_then_error``). Fidelity: exact.
    """

    def __init__(
        self,
        max_psi: float | None = None,
        tolerance: float | None = None,
        tol_quantile: float = 0.8,
        numerical_cols: Sequence[str] | None = None,
        n_tiles: int = 10,
        th: float | None = None,
        metric: Metric | None = None,
        init_blocks: bool = False,
        pick: str = "first",
    ) -> None:
        if pick not in ("first", "min_error"):
            raise ValueError(f"pick must be 'first' or 'min_error', got '{pick}'")
        self.psi = SlctPsi(max_psi, tol_quantile, numerical_cols, n_tiles)
        self.error = SlctErrorMetrics(tolerance, tol_quantile, th, metric, init_blocks)
        self.pick = pick

    def select_model(
        self,
        concept_list: list[Concept],
        valid_indices: list[int],
        X: pd.DataFrame,
        y: pd.DataFrame | None,
    ) -> dict[str, Any]:
        best: int | None = None
        best_err = math.inf
        for idx in self.psi.rank_approved(concept_list, valid_indices, X):
            res = self.error.error_values(concept_list[idx], X, y)
            concept_list[idx] = res["concept"]
            if math.isnan(res["err_concept"]):
                continue
            tol = self.error.limit.value(concept_list, idx)
            if res["err_batch"] <= res["err_concept"] + tol:
                if self.pick != "min_error":
                    return {"cl": concept_list, "sc": idx}
                if res["err_batch"] < best_err:
                    best = idx
                    best_err = res["err_batch"]
        return {"cl": concept_list, "sc": best}

    def update_concept(self, concept: Concept, X: pd.DataFrame, y: pd.DataFrame | None, **kwargs: Any) -> Concept:
        concept = self.psi.update_concept(concept, X, y, **kwargs)
        return self.error.update_concept(concept, X, y, **kwargs)

    def init_history(self, concept: Concept, block_size: int, **kwargs: Any) -> Concept:
        concept = self.psi.init_history(concept, block_size)
        return self.error.init_history(concept, block_size, **kwargs)


class SlctAe(Selector):
    """Autoencoder-based concept selector using PSI of reconstruction errors.

    Porting:
        Mirrors ``slct_ae.R`` (``slct_ae``). Fidelity: exact.
    """

    def __init__(
        self,
        encoding_size: int,
        ae_class: Callable[..., Any] | None = None,
        batch_size: int = 32,
        num_epochs: int = 1000,
        num_epochs_incremental: int | None = 100,
        learning_rate: float = 0.001,
        max_psi: float | None = None,
        tol_quantile: float = 0.8,
        n_tiles: int = 10,
        init_blocks: bool = False,
    ) -> None:
        if ae_class is None:
            from ..detectors.multivariate import _default_autoencoder

            ae_class = _default_autoencoder()
        self.encoding_size = int(encoding_size)
        self.ae_class = ae_class
        self.batch_size = int(batch_size)
        self.num_epochs = int(num_epochs)
        self.num_epochs_incremental = num_epochs_incremental
        self.learning_rate = float(learning_rate)
        self.max_psi = max_psi
        self.tol_quantile = float(tol_quantile)
        self.n_tiles = int(n_tiles)
        self.init_blocks = bool(init_blocks)
        self.limit = LearnedLimit(fixed=max_psi, quantile=tol_quantile, key="slct_ae")

    @staticmethod
    def _ae_input(pipeline: Any, X: pd.DataFrame) -> pd.DataFrame:
        df = pd.DataFrame(pipeline.transform(X))
        for col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
        return df

    @staticmethod
    def _ae_marker(ae_model: Any, x: pd.DataFrame) -> np.ndarray:
        out = np.asarray(ae_model.transform(x), dtype=float)
        if isinstance(ae_model, AutoencBaseEd):
            return np.mean(np.abs(out - x.to_numpy(dtype=float)), axis=1)
        if isinstance(ae_model, AutoencBaseE):
            return np.mean(np.abs(out), axis=1)
        raise TypeError("Unsupported autoencoder class in SlctAe.")

    def _ae_state(self, concept: Concept, reuse: dict[str, Any] | None = None) -> dict[str, Any]:
        x_ref = self._ae_input(concept.pipeline, concept.memory.X)
        if reuse is not None and reuse["feat_names"] == list(x_ref.columns):
            ae_model = reuse["ae_model"]
        else:
            ae_model = self.ae_class(
                input_size=x_ref.shape[1],
                encoding_size=self.encoding_size,
                batch_size=self.batch_size,
                num_epochs=self.num_epochs,
                learning_rate=self.learning_rate,
            ).fit(x_ref)
        return {
            "ae_model": ae_model,
            "feat_names": list(x_ref.columns),
            "ref_row": self._ae_marker(ae_model, x_ref),
            "data_v": concept.version["data"],
            "pipeline": concept.pipeline,
        }

    def select_model(
        self,
        concept_list: list[Concept],
        valid_indices: list[int],
        X: pd.DataFrame,
        y: pd.DataFrame | None,
    ) -> dict[str, Any]:
        sc: int | None = None
        min_psi = math.inf
        for idx in valid_indices:
            concept = concept_list[idx]
            st = concept.cache.get("slct_ae")
            if st is None or st.get("data_v") != concept.version["data"]:
                if len(concept.memory.X) == 0 or concept.pipeline is None:
                    continue
                reusable = st is not None and st.get("ae_model") is not None and st.get("pipeline") is concept.pipeline
                st = self._ae_state(concept, st if reusable else None)
                concept.cache["slct_ae"] = st
            psi_val = slct_psi_numerical(
                self._ae_marker(st["ae_model"], self._ae_input(st["pipeline"], X)),
                st["ref_row"],
                self.n_tiles,
            )
            lim = self.limit.value(concept_list, idx)
            if not math.isnan(psi_val) and psi_val <= lim and psi_val < min_psi:
                sc = idx
                min_psi = psi_val
        return {"cl": concept_list, "sc": sc}

    def update_concept(
        self,
        concept: Concept,
        X: pd.DataFrame,
        y: pd.DataFrame | None,
        phase: str = "observe",
        record: bool = True,
        trainer: Any = None,
        **kwargs: Any,
    ) -> Concept:
        st = concept.cache.get("slct_ae")
        if phase == "observe":
            if self.max_psi is not None or concept.model is None or len(concept.memory.X) == 0:
                return concept
            if st is None or st.get("ae_model") is None:
                st = self._ae_state(concept)
                concept.cache["slct_ae"] = st
            if not record:
                return concept
            x_ref = self._ae_input(st["pipeline"], concept.memory.X)
            x_new = self._ae_input(st["pipeline"], X)
            psi_val = slct_psi_numerical(
                self._ae_marker(st["ae_model"], x_new),
                self._ae_marker(st["ae_model"], x_ref),
                self.n_tiles,
            )
            return self.limit.record(concept, psi_val)

        if not isinstance(trainer, TrainIncremental) or st is None or st.get("ae_model") is None:
            return concept
        if st.get("pipeline") is not concept.pipeline:
            return concept
        x_new = self._ae_input(st["pipeline"], X)
        ae_model = st["ae_model"]
        epochs = self.num_epochs if self.num_epochs_incremental is None else self.num_epochs_incremental
        if hasattr(ae_model, "epochs"):
            ae_model.epochs = epochs
        if hasattr(ae_model, "num_epochs"):
            ae_model.num_epochs = epochs
        st["ae_model"] = ae_model.fit(x_new)
        st["data_v"] = None
        concept.cache["slct_ae"] = st
        return concept

    def init_history(
        self,
        concept: Concept,
        block_size: int,
        fit_block: Callable[[pd.DataFrame, pd.DataFrame], Concept | None] | None = None,
        **kwargs: Any,
    ) -> Concept:
        if not self.init_blocks or self.max_psi is not None or concept.model is None:
            return concept
        x = concept.memory.X
        y = concept.memory.y
        n = len(x)
        k_blocks = n // block_size
        if k_blocks < 2:
            return concept
        offset = n - k_blocks * block_size
        vals: list[float] = []
        for k in range(k_blocks):
            start = offset + k * block_size
            end = start + block_size
            x_rest = pd.concat([x.iloc[:start], x.iloc[end:]], ignore_index=True)
            y_rest = pd.concat([y.iloc[:start], y.iloc[end:]], ignore_index=True)
            if fit_block is None:
                rest = copy.deepcopy(concept)
                rest.memory.X = x_rest
            else:
                rest = fit_block(x_rest, y_rest)
            if rest is None:
                continue
            st = self._ae_state(rest)
            vals.append(
                slct_psi_numerical(
                    self._ae_marker(st["ae_model"], self._ae_input(st["pipeline"], x.iloc[start:end])),
                    st["ref_row"],
                    self.n_tiles,
                )
            )
        return self.limit.init(concept, vals)


class Evictor(DalBase):
    """Base class for concept pool eviction policies.

    Porting:
        Mirrors ``ac_selector.R`` (``evictor``). Fidelity: exact.
    """

    def evict(self, concept_list: list[Concept]) -> int:
        raise NotImplementedError


class EvtLeastUsed(Evictor):
    """Evicts the stored concept with the fewest active batches (``qty``).

    Porting:
        Mirrors ``slct_less_used.R`` (``evt_least_used``). Fidelity: exact.
    """

    def evict(self, concept_list: list[Concept]) -> int:
        used = [i for i, cn in enumerate(concept_list) if cn.qty > 0]
        return min(used, key=lambda i: concept_list[i].qty)


class EvtRedundant(Evictor):
    """Evicts the less-used concept of the most similar (lowest PSI) stored pair.

    Porting:
        Mirrors ``slct_redundant.R`` (``evt_redundant``). Fidelity: exact.
    """

    def __init__(
        self,
        numerical_cols: Sequence[str] | None = None,
        n_tiles: int = 10,
        min_qty: int = 5,
    ) -> None:
        self.numerical_cols = list(numerical_cols) if numerical_cols is not None else None
        self.n_tiles = int(n_tiles)
        self.min_qty = int(min_qty)

    def evict(self, concept_list: list[Concept]) -> int:
        elig = [
            i
            for i, cn in enumerate(concept_list)
            if cn.qty >= self.min_qty and len(cn.memory.X) > 0
        ]
        if len(elig) < 2:
            return EvtLeastUsed().evict(concept_list)

        best_psi = math.inf
        best_pair: tuple[int, int] | None = None
        for a in range(len(elig) - 1):
            for b in range(a + 1, len(elig)):
                i, j = elig[a], elig[b]
                p = slct_psi_mean(
                    concept_list[i].memory.X,
                    concept_list[j].memory.X,
                    self.numerical_cols,
                    self.n_tiles,
                )
                if not math.isnan(p) and p < best_psi:
                    best_psi = p
                    best_pair = (i, j)

        if best_pair is None:
            return EvtLeastUsed().evict(concept_list)
        return best_pair[0] if concept_list[best_pair[0]].qty <= concept_list[best_pair[1]].qty else best_pair[1]


class ConceptRanker(DalBase):
    """Base class for predict-time concept rankers used by ``AdpRecurrent(check=...)``.

    Porting:
        Mirrors ``ac_selector.R`` (``concept_ranker``). Fidelity: exact.
    """

    def rank_criterion(self, psi: np.ndarray, ratio: np.ndarray) -> np.ndarray:
        raise NotImplementedError


class RankRatio(ConceptRanker):
    """Picks the concept with the smallest PSI/limit ratio.

    Porting:
        Mirrors ``ac_selector.R`` (``rank_ratio``). Fidelity: exact.
    """

    def rank_criterion(self, psi: np.ndarray, ratio: np.ndarray) -> np.ndarray:
        return ratio


class RankPsi(ConceptRanker):
    """Picks the concept with the smallest raw PSI.

    Porting:
        Mirrors ``ac_selector.R`` (``rank_psi``). Fidelity: exact.
    """

    def rank_criterion(self, psi: np.ndarray, ratio: np.ndarray) -> np.ndarray:
        return psi
