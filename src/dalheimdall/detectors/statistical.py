"""Recent statistical drift detectors: PSI, Cosine, EI-kMeans, MMQT, and OnlineBCP.

Mirrors ``dfr_psi.R``, ``dfr_cosine.R``, ``dfr_eikmeans.R``, ``dfr_mmqt.R``, and
``dfr_onlinebcp.R`` from the R ``heimdall`` package.
"""
from __future__ import annotations

import math
import warnings
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from scipy import special as scipy_special
from scipy import stats as scipy_stats
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans

from ..base import DistBased, MvDistBased
from ..utils import (
    check_number,
    check_positive_integer,
    check_probability,
    fit_row_stream,
    select_features,
)

__all__ = [
    "cosine_score",
    "dfr_cosine",
    "dfr_eikmeans",
    "dfr_mmqt",
    "dfr_onlinebcp",
    "dfr_psi",
    "eikmeans",
    "eikmeans_test",
    "mmqt",
    "mmqt_test",
    "online_bcp",
    "psi",
]


# =============================================================================
# PSI (Kurian & Allali, 2024)
# =============================================================================


def _psi_frame(data: Any, name: str) -> pd.DataFrame:
    if isinstance(data, pd.DataFrame):
        df = data.copy()
    elif isinstance(data, np.ndarray) and data.ndim == 2:
        df = pd.DataFrame(data, columns=[f"V{i + 1}" for i in range(data.shape[1])])
    else:
        arr = np.asarray(data, dtype=float).ravel()
        df = pd.DataFrame({"value": arr})
    for col in df.columns:
        if not pd.api.types.is_numeric_dtype(df[col]):
            raise ValueError(f"psi: every feature of {name} must be numeric")
    return df


def _psi_feature(expected: np.ndarray, actual: np.ndarray, bins: int) -> pd.DataFrame:
    exp = np.asarray(expected, dtype=float)
    exp = exp[~np.isnan(exp)]
    if exp.size == 0:
        raise ValueError("psi: the baseline has no values")
    n = exp.size
    ranks = scipy_stats.rankdata(exp, method="average")
    groups = np.floor(ranks * bins / (n + 1)).astype(int)
    unique_groups = np.unique(groups)

    lower = np.array([float(np.min(exp[groups == g])) for g in unique_groups], dtype=float)
    upper = np.array([float(np.max(exp[groups == g])) for g in unique_groups], dtype=float)
    base_counts = np.array([int(np.sum(groups == g)) for g in unique_groups], dtype=float)

    act = np.asarray(actual, dtype=float)
    act_valid = act[~np.isnan(act)]
    clipped = np.clip(act_valid, lower[0], upper[-1])
    # findInterval(values, lower) in R: rightmost index where lower <= value
    idx = np.searchsorted(lower, clipped, side="right") - 1
    idx = np.clip(idx, 0, len(lower) - 1)
    actual_counts = np.bincount(idx, minlength=len(lower)).astype(float)

    expected_share = base_counts / n
    actual_share = actual_counts / act.size if act.size > 0 else np.zeros(len(lower), dtype=float)
    part = np.where(
        actual_share > 0,
        (actual_share - expected_share) * np.log(np.where(actual_share > 0, actual_share / expected_share, 1.0)),
        0.0,
    )
    return pd.DataFrame(
        {
            "bin": np.arange(1, len(lower) + 1),
            "lower": lower,
            "upper": upper,
            "expected": expected_share,
            "actual": actual_share,
            "part": part,
        }
    )


def psi(
    expected: Any,
    actual: Any,
    bins: int = 10,
    thresholds: tuple[float, float] = (0.1, 0.25),
) -> dict[str, Any]:
    """Population Stability Index (PSI) between baseline and new samples.

    Compares the marginal distribution of a new sample against a baseline
    sample, feature by feature, via the symmetrised Kullback-Leibler divergence
    over quantile bins of the baseline:
    ``PSI = sum((P_i - Q_i) * ln(P_i / Q_i))``, where ``Q_i`` and ``P_i`` are
    the baseline and new-sample proportions in bin ``i``.

    Baseline observations are ranked (average tie-breaking) and partitioned into
    ``bins`` quantile groups via ``floor(rank * bins / (n + 1))``. New values
    outside the baseline range are clipped to the outer bins, empty new-sample
    bins contribute ``0``, and missing new values count in the denominator
    without entering any bin.

    Parameters:
        expected: Baseline sample as a 1D numeric sequence, 2D array, or
            numeric ``pandas.DataFrame``.
        actual: New sample containing at least the same numeric features as
            ``expected``.
        bins: Number of quantile groups formed from the baseline (default
            ``10`` for deciles; ``20`` for demi-deciles).
        thresholds: Increasing pair ``(moderate, significant)`` classifying each
            feature's PSI into ``"little"``, ``"moderate"``, or
            ``"significant"`` drift (default ``(0.1, 0.25)``).

    Returns:
        Dictionary with keys:
            - ``"summary"``: ``pandas.DataFrame`` with columns ``feature``,
              ``psi``, ``level``, and ``bins``.
            - ``"bins"``: ``pandas.DataFrame`` with per-bin breakdown columns
              ``feature``, ``bin``, ``lower``, ``upper``, ``expected``,
              ``actual``, and ``part``.
            - ``"thresholds"``: Tuple of the two classification thresholds used.

    References:
        Kurian, J. F. and Allali, M. (2024). Detecting drifts in data streams
        using Kullback-Leibler (KL) divergence measure for data engineering
        applications. *Journal of Data, Information and Management*, 6, 207-216.
        doi:10.1007/s42488-024-00119-y.

    Porting:
        Mirrors ``dfr_psi.R`` (``psi``). Fidelity: exact.
    """
    bins = check_positive_integer(bins, "bins", min_value=2)
    th = tuple(float(x) for x in thresholds)
    if len(th) != 2 or any(math.isnan(x) for x in th) or th[0] > th[1]:
        raise ValueError("psi: thresholds must be two increasing numbers")

    exp_df = _psi_frame(expected, "expected")
    act_df = _psi_frame(actual, "actual")
    missing = [c for c in exp_df.columns if c not in act_df.columns]
    if missing:
        raise ValueError(f"psi: actual lacks the features {', '.join(missing)}")

    parts = []
    totals = []
    n_bins = []
    for feat in exp_df.columns:
        tbl = _psi_feature(exp_df[feat].to_numpy(), act_df[feat].to_numpy(), bins)
        tbl.insert(0, "feature", feat)
        parts.append(tbl)
        totals.append(float(tbl["part"].sum()))
        n_bins.append(len(tbl))

    level_names = ["little", "moderate", "significant"]
    levels = [
        level_names[0 if t <= th[0] else (1 if t <= th[1] else 2)]
        for t in totals
    ]
    summary = pd.DataFrame(
        {"feature": list(exp_df.columns), "psi": totals, "level": levels, "bins": n_bins}
    )
    return {"summary": summary, "bins": pd.concat(parts, ignore_index=True), "thresholds": th}


class dfr_psi(MvDistBased):
    """PSI stream drift detector comparing non-overlapping windows to a baseline.

    Collects the first ``n_reference`` observations as a fixed baseline and
    evaluates every subsequent non-overlapping window of ``window_size``
    observations against it using :func:`psi` feature by feature. Signals a
    drift on the last observation of a window whenever any monitored feature's
    PSI exceeds ``threshold``. Because it monitors input feature distributions
    without labels, it targets **virtual concept drift**. Calling
    ``reset_state()`` discards the baseline so the next ``n_reference``
    observations establish a new one.

    Parameters:
        target_feat: Column name or sequence of column names to monitor, or
            ``None`` to monitor every numeric column (default ``None``).
        n_reference: Number of initial observations forming the baseline
            (default ``1000``).
        window_size: Number of observations per non-overlapping test window
            (default ``1000``).
        bins: Number of quantile bins constructed from the baseline (default
            ``10``).
        threshold: Non-negative PSI threshold above which a drift is signalled
            (default ``0.25`` for significant drift; ``0.1`` flags moderate
            drift).

    Attributes:
        drifted: ``bool`` flag set to ``True`` once at least one drift has been
            detected since initialization or the last ``reset_state()``.
        reference: ``pandas.DataFrame`` holding the collected baseline once
            ``n_reference`` rows have been observed, or ``None`` beforehand.
        drifter_output: ``pandas.DataFrame`` populated by ``fit()`` with
            per-feature columns ``psi_<feature>`` on window-completion steps and
            ``drift`` (boolean drift indicator).

    References:
        Kurian, J. F. and Allali, M. (2024). Detecting drifts in data streams
        using Kullback-Leibler (KL) divergence measure for data engineering
        applications. *Journal of Data, Information and Management*, 6, 207-216.
        doi:10.1007/s42488-024-00119-y.

    Porting:
        Mirrors ``dfr_psi.R`` (``dfr_psi``). Fidelity: exact.
    """

    def __init__(
        self,
        target_feat: str | Sequence[str] | None = None,
        n_reference: int = 1000,
        window_size: int = 1000,
        bins: int = 10,
        threshold: float = 0.25,
    ) -> None:
        super().__init__(target_feat=target_feat)
        self._n_reference = check_positive_integer(n_reference, "n_reference", min_value=2)
        self._window_size = check_positive_integer(window_size, "window_size", min_value=1)
        self._bins = check_positive_integer(bins, "bins", min_value=2)
        self._threshold = check_number(threshold, "threshold", min_value=0.0)
        self.reference: pd.DataFrame | None = None
        self.reset_state()

    def update_state(self, value: Any, **kwargs: Any) -> bool:
        state = self.state
        row = select_features(value, target_feat=self.target_feat)
        cols = list(row.keys())
        if state["features"] is None:
            state["features"] = cols
        elif cols != state["features"]:
            raise ValueError("dfr_psi: the monitored features changed during the stream")

        needed = state["n_reference"] if self.reference is None else state["window_size"]
        state["buffer"].append([row[c] for c in state["features"]])
        if len(state["buffer"]) < needed:
            return False

        sample = pd.DataFrame(state["buffer"], columns=state["features"])
        state["buffer"] = []
        if self.reference is None:
            self.reference = sample
            return False

        res = psi(self.reference, sample, bins=state["bins"])["summary"]
        self.last_drifter_output = {
            f"psi_{feat}": float(val) for feat, val in zip(res["feature"], res["psi"])
        }
        if bool((res["psi"] > state["threshold"]).any()):
            self.drifted = True
            return True
        return False

    def fit(self, data: Any, prediction: Any = None, **kwargs: Any) -> dfr_psi:
        if not isinstance(data, pd.DataFrame):
            arr = np.asarray(data)
            data = pd.DataFrame({"V1": arr.ravel()}) if arr.ndim == 1 else pd.DataFrame(arr)
        return fit_row_stream(self, data)

    def reset_state(self) -> dfr_psi:
        self.drifted = False
        self.reference = None
        self.state = {
            "n_reference": self._n_reference,
            "window_size": self._window_size,
            "bins": self._bins,
            "threshold": self._threshold,
            "features": None,
            "buffer": [],
        }
        self.last_drifter_output = None
        self.drifter_output = None
        return self


# =============================================================================
# Cosine similarity of embeddings (Nigenda et al., 2022)
# =============================================================================


def _cosine_matrix(x: Any, name: str, vector_as_row: bool = False) -> np.ndarray:
    arr = x.to_numpy(dtype=float) if isinstance(x, pd.DataFrame) else np.asarray(x, dtype=float)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1) if vector_as_row else arr.reshape(-1, 1)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"cosine_score: {name} has missing or infinite values")
    return arr


def _cosine_direction(reference: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(reference, axis=1)
    keep = norms > 0
    if not np.any(keep):
        raise ValueError("cosine_score: the reference has no embedding with a positive norm")
    return np.mean(reference[keep] / norms[keep, None], axis=0)


def _cosine_apply(direction: np.ndarray, x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        scores = (x @ direction) / norms
    scores[norms == 0] = np.nan
    return scores


def cosine_score(reference: Any, x: Any) -> np.ndarray:
    """Average cosine similarity of each embedding in ``x`` to ``reference``.

    Computes ``s(x) = (1 / N) * sum_i (x . e_i) / (||x|| * ||e_i||)`` for each
    row of ``x`` against the baseline embeddings ``reference``, following the
    Amazon SageMaker Model Monitor data drift check for NLP embeddings. By
    linearity, this equals the inner product of each normalised input with the
    mean normalised baseline vector, costing one dot product per input. Zero-norm
    baseline vectors are omitted; zero-norm inputs receive ``NaN``.

    Parameters:
        reference: Baseline embeddings as a 2D numeric array or DataFrame (one
            row per embedding) with finite values.
        x: Embeddings to score as a 2D numeric array/DataFrame with the same
            number of columns as ``reference``, or a 1D vector for a single
            embedding.

    Returns:
        1D ``numpy.ndarray`` of average cosine similarity scores, one per row of
        ``x``.

    References:
        Nigenda, D., Karnin, Z., Zafar, M. B., Ramesha, R., Tan, A., Donini, M.
        and Kenthapadi, K. (2022). Amazon SageMaker Model Monitor: A system for
        real-time insights into deployed machine learning models. In
        *Proceedings of the 28th ACM SIGKDD Conference on Knowledge Discovery
        and Data Mining*, 3671-3681. doi:10.1145/3534678.3539145.

    Porting:
        Mirrors ``dfr_cosine.R`` (``cosine_score``). Fidelity: exact.
    """
    direction = _cosine_direction(_cosine_matrix(reference, "reference"))
    x_mat = _cosine_matrix(x, "x", vector_as_row=True)
    if x_mat.shape[1] != direction.size:
        raise ValueError("cosine_score: reference and x must have the same number of columns")
    return _cosine_apply(direction, x_mat)


class dfr_cosine(MvDistBased):
    """Cosine similarity drift detector for embedding streams.

    Monitors a stream of numeric embedding vectors (such as sentence embeddings)
    by scoring each observation via its average cosine similarity to a baseline
    (see :func:`cosine_score`), averaging scores over non-overlapping windows of
    ``window_size`` observations, and signalling a drift when the window average
    falls below ``threshold``. Because it monitors the input representation
    distribution, it targets **virtual concept drift**. Observations with
    missing values or zero norm are skipped.

    Parameters:
        target_feat: Column name or sequence of column names holding the
            embedding dimensions, or ``None`` to use all numeric columns
            (default ``None``).
        reference: Optional baseline embeddings (2D array or DataFrame). When
            ``None`` (default), the first ``n_reference`` observations of the
            stream form the baseline.
        n_reference: Number of initial stream observations used to build the
            baseline when ``reference`` is ``None`` (default ``1000``).
        window_size: Number of consecutive observations whose cosine scores are
            averaged before comparing to ``threshold`` (default ``1`` checks
            every observation individually).
        threshold: Minimum acceptable window average cosine similarity in
            ``[-1, inf)``; values strictly below it trigger a drift (default
            ``0.5``).

    Attributes:
        drifted: ``bool`` flag set to ``True`` once at least one drift has been
            detected since initialization or the last ``reset_state()``.
        direction: Mean normalised baseline embedding vector (``numpy.ndarray``)
            once established, or ``None`` while collecting the baseline.
        drifter_output: ``pandas.DataFrame`` populated by ``fit()`` with columns
            ``score`` (per-observation cosine score), ``window_score`` (window
            mean on the last observation of each window, ``NaN`` otherwise), and
            ``drift`` (boolean drift indicator).

    References:
        Nigenda, D., Karnin, Z., Zafar, M. B., Ramesha, R., Tan, A., Donini, M.
        and Kenthapadi, K. (2022). Amazon SageMaker Model Monitor: A system for
        real-time insights into deployed machine learning models. In
        *Proceedings of the 28th ACM SIGKDD Conference on Knowledge Discovery
        and Data Mining*, 3671-3681. doi:10.1145/3534678.3539145.

    Porting:
        Mirrors ``dfr_cosine.R`` (``dfr_cosine``). Fidelity: exact.
    """

    def __init__(
        self,
        target_feat: str | Sequence[str] | None = None,
        reference: Any = None,
        n_reference: int = 1000,
        window_size: int = 1,
        threshold: float = 0.5,
    ) -> None:
        super().__init__(target_feat=target_feat)
        self._n_reference = check_positive_integer(n_reference, "n_reference", min_value=1)
        self._window_size = check_positive_integer(window_size, "window_size", min_value=1)
        self._threshold = check_number(threshold, "threshold", min_value=-1.0)

        direction = None
        if reference is not None:
            ref = reference
            if self.target_feat is not None and isinstance(ref, pd.DataFrame) and all(
                c in ref.columns for c in self.target_feat
            ):
                ref = ref[self.target_feat]
            direction = _cosine_direction(_cosine_matrix(ref, "reference"))
        self._fixed_direction: np.ndarray | None = direction
        self.direction: np.ndarray | None = direction
        self.reset_state()

    def update_state(self, value: Any, **kwargs: Any) -> bool:
        state = self.state
        row = select_features(value, target_feat=self.target_feat)
        cols = list(row.keys())
        if state["features"] is None:
            state["features"] = cols
        elif cols != state["features"]:
            raise ValueError("dfr_cosine: the monitored features changed during the stream")

        vals = [row[c] for c in state["features"]]
        if any(math.isnan(v) for v in vals):
            return False

        if self.direction is None:
            state["buffer"].append(vals)
            if len(state["buffer"]) == self._n_reference:
                self.direction = _cosine_direction(np.asarray(state["buffer"], dtype=float))
                state["buffer"] = []
            return False

        if len(vals) != self.direction.size:
            raise ValueError("dfr_cosine: the embedding and the reference have different dimensions")

        score = float(_cosine_apply(self.direction, np.asarray([vals], dtype=float))[0])
        if math.isnan(score):
            return False

        state["scores"].append(score)
        out = {"score": score, "window_score": math.nan}
        drift = False
        if len(state["scores"]) == self._window_size:
            win_score = float(np.mean(state["scores"]))
            out["window_score"] = win_score
            state["scores"] = []
            drift = win_score < self._threshold

        self.last_drifter_output = out
        if drift:
            self.drifted = True
        return drift

    def fit(self, data: Any, prediction: Any = None, **kwargs: Any) -> dfr_cosine:
        if not isinstance(data, pd.DataFrame):
            arr = np.asarray(data)
            data = pd.DataFrame({"V1": arr.ravel()}) if arr.ndim == 1 else pd.DataFrame(arr)
        return fit_row_stream(self, data)

    def reset_state(self) -> dfr_cosine:
        self.drifted = False
        self.direction = self._fixed_direction
        self.state = {"features": None, "buffer": [], "scores": []}
        self.last_drifter_output = None
        self.drifter_output = None
        return self


# =============================================================================
# EI-kMeans (Liu, Lu & Zhang, 2021)
# =============================================================================


def _eik_matrix(data: Any, features: Sequence[str] | None = None) -> tuple[np.ndarray, list[str] | None]:
    if isinstance(data, pd.DataFrame):
        df = data
        if features is not None:
            missing = [c for c in features if c not in df.columns]
            if missing:
                raise ValueError(f"eikmeans: the sample lacks the features {', '.join(missing)}")
            df = df[list(features)]
        for c in df.columns:
            if not pd.api.types.is_numeric_dtype(df[c]):
                raise ValueError("eikmeans: every feature must be numeric")
        arr = df.to_numpy(dtype=float)
        cols = list(df.columns)
    else:
        arr = np.asarray(data, dtype=float)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        cols = list(features) if features is not None else None
    if np.isnan(arr).any():
        raise ValueError("eikmeans: the sample contains missing values")
    return arr, cols


def _eik_greedy_init(distances: np.ndarray, k: int) -> np.ndarray:
    m = distances.shape[0]
    size = m // k
    alive = np.ones(m, dtype=bool)
    group = np.zeros(m, dtype=int)
    ordering = np.argsort(distances, axis=0, kind="mergesort")

    for i in range(1, k):
        remaining = np.flatnonzero(alive)
        kth = np.empty(remaining.size, dtype=float)
        for pos, col_idx in enumerate(remaining):
            col_ord = ordering[:, col_idx]
            rem_neighbors = col_ord[alive[col_ord]]
            kth[pos] = distances[rem_neighbors[size - 1], col_idx]
        max_val = np.max(kth)
        chosen = remaining[np.flatnonzero(kth == max_val)[-1]]
        col_ord = ordering[:, chosen]
        neighbors = col_ord[alive[col_ord]][:size]
        group[neighbors] = i
        alive[neighbors] = False

    group[group == 0] = k
    return np.array([int(np.flatnonzero(group == i)[0]) for i in range(1, k + 1)], dtype=int)


def _eik_assign(centers: np.ndarray, amplify: np.ndarray, x: np.ndarray) -> np.ndarray:
    dists = cdist(x, centers) * amplify[None, :]
    return np.argmin(dists, axis=1)


def _eik_chisq(table: np.ndarray) -> dict[str, Any]:
    keep = np.sum(table, axis=0) > 0
    tbl = table[:, keep]
    df = tbl.shape[1] - 1
    if df < 1 or np.any(np.sum(tbl, axis=1) == 0):
        return {"statistic": 0.0, "df": max(df, 0), "p_value": 1.0}
    stat, p_val, dof, _ = scipy_stats.chi2_contingency(tbl, correction=(df == 1))
    return {"statistic": float(stat), "df": int(dof), "p_value": float(p_val)}


def eikmeans(
    training: Any,
    n_test: int,
    k: int = 40,
    alpha: float = 0.05,
    min_points: int = 50,
    n_build: int = 2000,
    thetas: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Equal intensity k-means space partitioning for two-sample drift tests.

    Builds a multivariate histogram partitioning using greedy equal-intensity
    initialization, Lloyd's k-means clustering, and amplify-shrink distance
    weighting ``exp(theta * (r - 1))`` so that each cluster bin contains at
    least ``min_points`` training observations without straddling low-density
    gaps. New samples can then be tested against the training bin counts with
    :func:`eikmeans_test` using Pearson's chi-square test.

    Parameters:
        training: Training sample as a numeric 2D array or ``pandas.DataFrame``
            with at least two rows and no missing values.
        n_test: Expected size of future test samples; caps the bin count at
            ``min(k, floor(n_test / 5), floor(n_train / 50))`` so expected test
            bin counts remain at least 5.
        k: Maximum number of cluster bins (default ``40``).
        alpha: Significance level in ``(0, 1)`` stored for subsequent chi-square
            tests (default ``0.05``).
        min_points: Minimum number of training observations required per bin
            during amplify-shrink tuning (default ``50``).
        n_build: Maximum number of leading training rows used to construct the
            clusters; final training bin counts are tallied over all rows of
            ``training`` (default ``2000``).
        thetas: Sequence of amplify-shrink shape parameters tried in order, or
            ``None`` for ``0.0, 0.05, ..., 0.95`` (default ``None``).

    Returns:
        Dictionary representing the fitted EI-kMeans model with keys
        ``"centers"``, ``"amplify"``, ``"counts"``, ``"alpha"``, ``"n_test"``,
        ``"features"``, and ``"dim"``.

    References:
        Liu, A., Lu, J. and Zhang, G. (2021). Concept drift detection via equal
        intensity k-means space partitioning. *IEEE Transactions on Cybernetics*,
        51(6), 3198-3211. doi:10.1109/TCYB.2020.2983962.

    Porting:
        Mirrors ``dfr_eikmeans.R`` (``eikmeans``). Fidelity: exact.
    """
    n_test = check_positive_integer(n_test, "n_test", min_value=1)
    k = check_positive_integer(k, "k", min_value=1)
    alpha = check_probability(alpha, "alpha")
    min_points = check_positive_integer(min_points, "min_points", min_value=1)
    n_build = check_positive_integer(n_build, "n_build", min_value=2)
    theta_vals = np.round(np.arange(0.0, 0.96, 0.05), 4) if thetas is None else np.asarray(thetas, dtype=float)

    data, features = _eik_matrix(training)
    if data.shape[0] < 2:
        raise ValueError("eikmeans: the training sample must have at least two rows")

    m = data.shape[0]
    initial = data[: min(m, n_build)]
    m_init = initial.shape[0]
    k_eff = min(int(min(n_test / 5, m / 50)), k)
    if k_eff < 1:
        raise ValueError("eikmeans: the training or test sample is too small for a single bin")

    distances = cdist(initial, initial)
    counts = np.array([0])
    clusters = k_eff + 1
    amplify = np.ones(k_eff, dtype=float)
    centers = initial[:1]

    while int(np.min(counts)) < min_points:
        clusters -= 1
        if clusters == 1:
            init_idx = _eik_greedy_init(distances, k_eff)
            km = KMeans(n_clusters=k_eff, init=initial[init_idx], n_init=1, max_iter=300, tol=1e-4).fit(initial)
            centers = km.cluster_centers_
            amplify = np.ones(k_eff, dtype=float)
            break

        init_idx = _eik_greedy_init(distances, clusters)
        km = KMeans(n_clusters=clusters, init=initial[init_idx], n_init=1, max_iter=300, tol=1e-4).fit(initial)
        centers = km.cluster_centers_
        present = np.bincount(km.labels_, minlength=clusters)
        counts = present[present > 0]
        ratio = counts / (m_init / clusters)
        amplify = np.ones(clusters, dtype=float)
        for theta in theta_vals:
            if ratio.size < clusters:
                break
            amplify = np.exp((ratio - 1.0) * theta)
            lbls = _eik_assign(centers, amplify, initial)
            counts = np.bincount(lbls, minlength=clusters)
            ratio = counts / max(1, m_init // clusters)
            if int(np.min(counts)) > min_points:
                break

    labels = _eik_assign(centers, amplify, data)
    train_counts = np.bincount(labels, minlength=centers.shape[0])
    return {
        "centers": centers,
        "amplify": amplify,
        "counts": train_counts,
        "alpha": alpha,
        "n_test": n_test,
        "features": features,
        "dim": data.shape[1],
    }


def eikmeans_test(model: dict[str, Any], sample: Any) -> pd.DataFrame:
    """Test a sample against a fitted EI-kMeans partitioning via chi-square.

    Assigns every point of ``sample`` to the nearest amplify-shrink weighted
    centroid in ``model`` and compares the resulting bin counts against the
    training bin counts using Pearson's chi-square contingency test (with Yates'
    correction when ``df == 1`` and excluding bins empty in both samples).

    Parameters:
        model: Fitted EI-kMeans dictionary returned by :func:`eikmeans`.
        sample: Numeric 2D array or ``pandas.DataFrame`` with the same features
            as the training sample and no missing values.

    Returns:
        Single-row ``pandas.DataFrame`` with columns ``statistic`` (chi-square
        statistic), ``df`` (degrees of freedom), ``p_value``, and ``drift``
        (``p_value < model["alpha"]``).

    References:
        Liu, A., Lu, J. and Zhang, G. (2021). Concept drift detection via equal
        intensity k-means space partitioning. *IEEE Transactions on Cybernetics*,
        51(6), 3198-3211. doi:10.1109/TCYB.2020.2983962.

    Porting:
        Mirrors ``dfr_eikmeans.R`` (``eikmeans_test``). Fidelity: exact.
    """
    data, _ = _eik_matrix(sample, features=model["features"])
    if data.shape[1] != model["dim"]:
        raise ValueError("eikmeans_test: sample has a different number of features from training")
    labels = _eik_assign(model["centers"], model["amplify"], data)
    observed = np.bincount(labels, minlength=model["centers"].shape[0])
    res = _eik_chisq(np.vstack([model["counts"], observed]))
    return pd.DataFrame(
        [
            {
                "statistic": res["statistic"],
                "df": res["df"],
                "p_value": res["p_value"],
                "drift": res["p_value"] < model["alpha"],
            }
        ]
    )


class dfr_eikmeans(MvDistBased):
    """EI-kMeans stream drift detector.

    Monitors a multivariate numeric stream using an Equal Intensity k-Means
    space partitioning (see :func:`eikmeans` and :func:`eikmeans_test`). The
    first ``n_train`` non-missing observations fit the partitioning, and every
    subsequent non-overlapping window of ``window_size`` observations is tested
    against it with Pearson's chi-square test. Because it monitors the input
    feature distribution without labels, it targets **virtual concept drift**.
    Calling ``reset_state()`` discards the fitted partitioning so the next
    ``n_train`` observations train a new one. Rows with missing values are
    skipped.

    Parameters:
        target_feat: Column name or sequence of column names to monitor, or
            ``None`` to monitor every numeric column (default ``None``).
        n_train: Number of initial observations used to fit the EI-kMeans
            partitioning (default ``2000``).
        window_size: Size of each subsequent non-overlapping test window
            (default ``200``).
        **kwargs: Optional keyword arguments forwarded to :func:`eikmeans`
            (``k``, ``alpha``, ``min_points``, ``n_build``, ``thetas``).

    Attributes:
        drifted: ``bool`` flag set to ``True`` once at least one drift has been
            detected since initialization or the last ``reset_state()``.
        model: Fitted EI-kMeans dictionary once ``n_train`` observations have
            been collected, or ``None`` beforehand.
        drifter_output: ``pandas.DataFrame`` populated by ``fit()`` with columns
            ``statistic``, ``df``, ``p_value`` on window-completion steps, and
            ``drift`` (boolean drift indicator).

    References:
        Liu, A., Lu, J. and Zhang, G. (2021). Concept drift detection via equal
        intensity k-means space partitioning. *IEEE Transactions on Cybernetics*,
        51(6), 3198-3211. doi:10.1109/TCYB.2020.2983962.

    Porting:
        Mirrors ``dfr_eikmeans.R`` (``dfr_eikmeans``). Fidelity: exact.
    """

    def __init__(
        self,
        target_feat: str | Sequence[str] | None = None,
        n_train: int = 2000,
        window_size: int = 200,
        **kwargs: Any,
    ) -> None:
        super().__init__(target_feat=target_feat)
        self._n_train = check_positive_integer(n_train, "n_train", min_value=2)
        self._window_size = check_positive_integer(window_size, "window_size", min_value=1)
        allowed = {"k", "alpha", "min_points", "n_build", "thetas"}
        unknown = set(kwargs) - allowed
        if unknown:
            raise ValueError(f"dfr_eikmeans: unknown arguments for eikmeans(): {', '.join(sorted(unknown))}")
        self._settings = dict(kwargs)
        self.model: dict[str, Any] | None = None
        self.reset_state()

    def update_state(self, value: Any, **kwargs: Any) -> bool:
        state = self.state
        row = select_features(value, target_feat=self.target_feat)
        cols = list(row.keys())
        if state["features"] is None:
            state["features"] = cols
        elif cols != state["features"]:
            raise ValueError("dfr_eikmeans: the monitored features changed during the stream")
        state["n"] += 1
        vals = [row[c] for c in state["features"]]
        if any(math.isnan(v) for v in vals):
            return False

        state["buffer"].append(vals)
        needed = self._n_train if self.model is None else self._window_size
        if len(state["buffer"]) < needed:
            return False

        sample = pd.DataFrame(state["buffer"], columns=state["features"])
        state["buffer"] = []
        if self.model is None:
            self.model = eikmeans(sample, n_test=self._window_size, **self._settings)
            return False

        res = eikmeans_test(self.model, sample).iloc[0]
        self.last_drifter_output = {
            "statistic": float(res["statistic"]),
            "df": int(res["df"]),
            "p_value": float(res["p_value"]),
        }
        if bool(res["drift"]):
            self.drifted = True
            return True
        return False

    def fit(self, data: Any, prediction: Any = None, **kwargs: Any) -> dfr_eikmeans:
        if not isinstance(data, pd.DataFrame):
            arr = np.asarray(data)
            data = pd.DataFrame({"V1": arr.ravel()}) if arr.ndim == 1 else pd.DataFrame(arr)
        return fit_row_stream(self, data)

    def reset_state(self) -> dfr_eikmeans:
        self.drifted = False
        self.model = None
        self.state = {"features": None, "buffer": [], "n": 0}
        self.last_drifter_output = None
        self.drifter_output = None
        return self


# =============================================================================
# Multimodal QuantTree — MMQT (Stucchi et al., 2023)
# =============================================================================


def _qt_build(points: np.ndarray, pi_values: np.ndarray, rng: np.random.Generator) -> dict[str, Any]:
    n, d = points.shape
    bins = pi_values.size
    dims = np.zeros(bins, dtype=int)
    lower = np.full(bins, -np.inf, dtype=float)
    upper = np.full(bins, np.inf, dtype=float)
    side = np.zeros(bins, dtype=int)
    lower_lim = np.full(d, -np.inf, dtype=float)
    upper_lim = np.full(d, np.inf, dtype=float)
    available = np.ones(n, dtype=bool)

    for k in range(bins - 1):
        dim = int(rng.integers(0, d))
        idx = np.flatnonzero(available)
        vals = points[idx, dim]
        order = np.argsort(vals, kind="mergesort")
        vals = vals[order]
        rem = idx.size
        share = pi_values[k] / (1.0 - float(np.sum(pi_values[:k])))
        size = int(min(max(round(share * rem), 1), rem))
        dims[k] = dim
        if bool(rng.integers(0, 2)):
            lower[k] = lower_lim[dim]
            upper[k] = vals[size - 1]
            side[k] = -1
            lower_lim[dim] = vals[size - 1]
            taken = order[:size]
        else:
            lower[k] = vals[rem - size]
            upper[k] = upper_lim[dim]
            side[k] = 1
            upper_lim[dim] = vals[rem - size]
            taken = order[rem - size :]
        available[idx[taken]] = False

    dim = int(rng.integers(0, d))
    dims[bins - 1] = dim
    lower[bins - 1] = lower_lim[dim]
    upper[bins - 1] = upper_lim[dim]
    return {"bins": bins, "dim": dims, "lower": lower, "upper": upper, "side": side}


def _qt_find_bin(tree: dict[str, Any], points: np.ndarray) -> np.ndarray:
    n = points.shape[0]
    bins = tree["bins"]
    res = np.full(n, bins - 1, dtype=int)
    avail = np.arange(n, dtype=int)
    for k in range(bins - 1):
        if avail.size == 0:
            break
        vals = points[avail, tree["dim"][k]]
        if tree["side"][k] < 0:
            inside = (tree["lower"][k] < vals) & (vals <= tree["upper"][k])
        else:
            inside = (tree["lower"][k] <= vals) & (vals < tree["upper"][k])
        res[avail[inside]] = k
        avail = avail[~inside]
    return res


def _mmqt_calibrate(tree: dict[str, Any], points: np.ndarray, point_bins: np.ndarray) -> np.ndarray:
    bins = tree["bins"]
    n = points.shape[0]
    counts = np.bincount(point_bins, minlength=bins).astype(float)
    g = np.zeros(bins - 1, dtype=float)
    available = np.ones(n, dtype=bool)
    for k in range(bins - 1):
        vals = points[available, tree["dim"][k]]
        inside = point_bins[available] == k
        if np.any(inside) and np.any(~inside):
            if tree["side"][k] < 0:
                boundary = tree["upper"][k]
                last_in = float(np.max(vals[inside]))
                first_out = float(np.min(vals[~inside]))
                gap = first_out - last_in
                g[k] = (boundary - last_in) / gap if gap > 0 else 0.0
            else:
                boundary = tree["lower"][k]
                last_in = float(np.min(vals[inside]))
                first_out = float(np.max(vals[~inside]))
                gap = last_in - first_out
                g[k] = (last_in - boundary) / gap if gap > 0 else 0.0
        avail_idx = np.flatnonzero(available)
        available[avail_idx[inside]] = False

    g = np.clip(g, 0.0, 1.0)
    remaining = n - np.cumsum(counts[:-1])
    factors = 1.0 - g / (remaining + 1.0)
    cal = np.zeros(bins, dtype=float)
    for k in range(bins - 1):
        prod_prev = float(np.prod(factors[:k])) if k > 0 else 1.0
        cal[k] = ((counts[k] + g[k]) / (n + 1.0)) * prod_prev
    cal[bins - 1] = max(0.0, 1.0 - float(np.sum(cal[:-1])))
    return cal


def _qt_threshold(
    pi_values: np.ndarray,
    n_train: int,
    nu: int,
    alpha: float,
    n_sim: int,
    rng: np.random.Generator,
) -> float:
    bins = pi_values.size
    expected = pi_values * n_train
    sizes = np.floor(expected).astype(int)
    extra = n_train - int(np.sum(sizes))
    if extra > 0:
        order = np.argsort(-(expected - sizes))
        sizes[order[:extra]] += 1
    shape = np.concatenate([sizes[:-1], [max(1, n_train + 1 - int(np.sum(sizes[:-1])))]]).astype(float)
    shape = np.maximum(shape, 1e-6)
    probs = rng.dirichlet(shape, size=n_sim)

    counts = np.zeros((n_sim, bins), dtype=float)
    left = np.full(n_sim, nu, dtype=int)
    mass = np.ones(n_sim, dtype=float)
    for k in range(bins - 1):
        share = np.where(mass > 0, np.clip(probs[:, k] / np.maximum(mass, 1e-12), 0.0, 1.0), 0.0)
        c_k = rng.binomial(left, share)
        counts[:, k] = c_k
        left -= c_k
        mass -= probs[:, k]
    counts[:, bins - 1] = left

    stats = 0.5 * np.sum(np.abs(counts - (nu * pi_values)[None, :]), axis=1)
    sorted_stats = np.sort(stats)
    unique_vals = np.unique(sorted_stats)
    ecdf = np.searchsorted(sorted_stats, unique_vals, side="right") / n_sim
    pos = min(int(np.sum(ecdf <= 1.0 - alpha)), unique_vals.size - 1)
    return float(unique_vals[pos] / nu)


def _mmqt_statistics(
    vectors: np.ndarray,
    reference: np.ndarray,
    thresholds: np.ndarray,
) -> pd.DataFrame:
    dists = cdist(vectors, reference)
    mod = np.argmin(dists, axis=1)
    stat = 0.5 * np.sum(np.abs(vectors - reference[mod]), axis=1)
    th = thresholds[mod]
    return pd.DataFrame({"modality": mod + 1, "statistic": stat, "threshold": th, "drift": stat > th})


def mmqt(
    training: Any,
    nu: int | None = None,
    bins: int = 16,
    alpha: float = 0.05,
    n_modalities: int | None = None,
    alpha_modalities: float = 0.05,
    max_modalities: int = 10,
    calibration: bool = True,
    n_repeats: int = 10,
    n_sim: int = 10000,
    partition: dict[str, Any] | None = None,
    seed: int | None = None,
) -> dict[str, Any]:
    """Multimodal QuantTree (MMQT) batch-wise change detector.

    Builds a multivariate QuantTree histogram over stationary training batches
    drawn from one or more unknown operating *modalities*, clusters their
    bin-probability vectors via k-means++ to identify each modality, optionally
    calibrates each modality's reference bin probabilities, and computes
    modality-specific total-variation thresholds ``T = 0.5 * sum(|p - pi|)`` via
    Dirichlet-multinomial Monte Carlo simulation to control the batch-wise false
    positive rate at ``alpha``.

    Parameters:
        training: Either a sequence of batch arrays/DataFrames of ``nu`` rows
            each, or a single 2D array/DataFrame cut into consecutive batches of
            ``nu`` rows (trailing incomplete rows are dropped).
        nu: Number of observations per batch; required when ``training`` is a
            single array or DataFrame, inferred otherwise (default ``None``).
        bins: Number of QuantTree histogram bins ``K`` with uniform target
            probabilities ``1 / K`` (default ``16``).
        alpha: Target batch-wise false positive rate in ``(0, 1)`` (default
            ``0.05``).
        n_modalities: Known number of modalities ``M``, or ``None`` (default) to
            estimate ``M`` as the smallest count whose training FPR does not
            exceed ``alpha_modalities``.
        alpha_modalities: Target training FPR used when estimating
            ``n_modalities`` (default ``0.05``).
        max_modalities: Maximum number of modalities considered during
            automatic estimation (default ``10``).
        calibration: If ``True`` (default), calibrates each modality's bin
            probabilities to correct for constructing a single QuantTree across
            all modalities.
        n_repeats: Number of independent histogram repetitions used when
            estimating ``n_modalities`` (default ``10``; ignored if
            ``n_modalities`` or ``partition`` is provided).
        n_sim: Number of Monte Carlo draws for computing each modality's
            total-variation threshold (default ``10000``).
        partition: Optional pre-built QuantTree partition dictionary from
            another ``mmqt`` model to reuse (default ``None``).
        seed: Optional seed for the private NumPy random generator (default
            ``None``).

    Returns:
        Dictionary representing the trained MMQT model with keys
        ``"partition"``, ``"reference"``, ``"thresholds"``, ``"n_batches"``,
        ``"n_modalities"``, ``"training_fpr"``, ``"nu"``, ``"alpha"``,
        ``"alpha_modalities"``, ``"calibration"``, ``"features"``, and ``"dim"``.

    References:
        Stucchi, D., Magri, L., Carrera, D. and Boracchi, G. (2023). Multimodal
        batch-wise change detection. *IEEE Transactions on Neural Networks and
        Learning Systems*, 34(10), 6783-6797. doi:10.1109/TNNLS.2023.3294846.

        Boracchi, G., Carrera, D., Cervellera, C. and Maccio, D. (2018).
        QuantTree: histograms for change detection in multivariate data streams.
        In *Proceedings of the 35th International Conference on Machine
        Learning*, PMLR 80, 639-648.

    Porting:
        Mirrors ``dfr_mmqt.R`` (``mmqt``). Fidelity: exact.
    """
    bins = check_positive_integer(bins, "bins", min_value=2)
    alpha = check_probability(alpha, "alpha")
    alpha_modalities = check_probability(alpha_modalities, "alpha_modalities")
    max_modalities = check_positive_integer(max_modalities, "max_modalities", min_value=1)
    n_repeats = check_positive_integer(n_repeats, "n_repeats", min_value=1)
    n_sim = check_positive_integer(n_sim, "n_sim", min_value=100)
    if n_modalities is not None:
        n_modalities = check_positive_integer(n_modalities, "n_modalities", min_value=1)

    features: list[str] | None = None
    if isinstance(training, (pd.DataFrame, np.ndarray)):
        if nu is None:
            raise ValueError("mmqt: nu is required when training is a single matrix or DataFrame")
        nu = check_positive_integer(nu, "nu", min_value=1)
        if isinstance(training, pd.DataFrame):
            features = list(training.columns)
            arr = training.to_numpy(dtype=float)
        else:
            arr = np.asarray(training, dtype=float)
        n_batches = arr.shape[0] // nu
        if n_batches < 2:
            raise ValueError("mmqt: training set must contain at least two batches")
        batches = [arr[b * nu : (b + 1) * nu] for b in range(n_batches)]
    else:
        batches = []
        for b in training:
            if isinstance(b, pd.DataFrame):
                if features is None:
                    features = list(b.columns)
                batches.append(b[features].to_numpy(dtype=float))
            else:
                batches.append(np.asarray(b, dtype=float))
        if len(batches) < 2:
            raise ValueError("mmqt: training set must contain at least two batches")
        nu = batches[0].shape[0]

    points = np.vstack(batches)
    batch_of = np.repeat(np.arange(len(batches)), nu)
    rng = np.random.default_rng(seed)

    repeats = n_repeats if (n_modalities is None and partition is None) else 1
    fits = []
    for _ in range(repeats):
        tree = _qt_build(points, np.full(bins, 1.0 / bins), rng) if partition is None else partition
        pbins = _qt_find_bin(tree, points)
        vectors = np.zeros((len(batches), tree["bins"]), dtype=float)
        for b_idx in range(len(batches)):
            vectors[b_idx] = np.bincount(pbins[batch_of == b_idx], minlength=tree["bins"]) / nu

        def _fit_m(m: int, _tree=tree, _pbins=pbins, _vecs=vectors) -> dict[str, Any] | None:
            if m == 1:
                labels = np.zeros(len(batches), dtype=int)
            else:
                if np.unique(_vecs, axis=0).shape[0] < m:
                    return None
                km = KMeans(n_clusters=m, init="k-means++", n_init=10, max_iter=300, random_state=int(rng.integers(0, 1_000_000)))
                labels = km.fit_predict(_vecs)
                if np.unique(labels).size < m:
                    return None

            ref = np.zeros((m, _tree["bins"]), dtype=float)
            ths = np.zeros(m, dtype=float)
            n_b = np.zeros(m, dtype=int)
            for j in range(m):
                members = np.flatnonzero(labels == j)
                n_b[j] = members.size
                ref[j] = np.mean(_vecs[members], axis=0)
                if calibration:
                    inside = np.isin(batch_of, members)
                    ref[j] = _mmqt_calibrate(_tree, points[inside], _pbins[inside])
                ths[j] = _qt_threshold(ref[j], nu * members.size, nu, alpha, n_sim, rng)
            stats_df = _mmqt_statistics(_vecs, ref, ths)
            return {
                "partition": _tree,
                "reference": ref,
                "thresholds": ths,
                "n_batches": n_b,
                "n_modalities": m,
                "training_fpr": float(stats_df["drift"].mean()),
            }

        if n_modalities is not None:
            fit_res = _fit_m(n_modalities)
            if fit_res is None:
                raise ValueError(f"mmqt: training batches cannot be split into {n_modalities} modalities")
            fits.append(fit_res)
        else:
            limit = min(max_modalities, np.unique(vectors, axis=0).shape[0])
            best_fit = None
            for m in range(1, limit + 1):
                cand = _fit_m(m)
                if cand is None:
                    break
                best_fit = cand
                if cand["training_fpr"] <= alpha_modalities:
                    break
            if best_fit is None:
                raise ValueError("mmqt: modalities could not be estimated")
            fits.append(best_fit)

    estimates = np.array([f["n_modalities"] for f in fits])
    fprs = np.array([f["training_fpr"] for f in fits])
    vals, cnts = np.unique(estimates, return_counts=True)
    chosen_m = int(np.min(vals[cnts == np.max(cnts)]))
    cands_idx = np.flatnonzero(estimates == chosen_m)
    chosen = int(cands_idx[int(np.argmin(np.abs(fprs[cands_idx] - alpha_modalities)))])
    model = fits[chosen]
    model.update(
        {
            "nu": nu,
            "alpha": alpha,
            "alpha_modalities": alpha_modalities,
            "calibration": calibration,
            "features": features,
            "dim": points.shape[1],
        }
    )
    if n_modalities is None and chosen_m == max_modalities and model["training_fpr"] > alpha_modalities:
        warnings.warn(
            "mmqt: training false positive rate is above alpha_modalities with max_modalities",
            RuntimeWarning,
            stacklevel=2,
        )
    return model


def mmqt_test(model: dict[str, Any], batches: Any) -> pd.DataFrame:
    """Test one or more batches against a trained MMQT model.

    Maps each batch of ``nu`` rows into the QuantTree bins of ``model``, assigns
    it to the nearest modality in Euclidean distance between bin-probability
    vectors, computes the total variation statistic ``0.5 * sum(|p - pi^m|)``,
    and flags a drift when the statistic exceeds that modality's threshold.

    Parameters:
        model: Trained MMQT dictionary returned by :func:`mmqt`.
        batches: Single batch (2D array or ``pandas.DataFrame`` of ``nu`` rows)
            or a sequence of such batches matching ``model["dim"]`` features.

    Returns:
        ``pandas.DataFrame`` with one row per tested batch and columns
        ``modality`` (1-based assigned modality index), ``statistic`` (total
        variation distance), ``threshold`` (modality threshold), and ``drift``
        (``statistic > threshold``).

    References:
        Stucchi, D., Magri, L., Carrera, D. and Boracchi, G. (2023). Multimodal
        batch-wise change detection. *IEEE Transactions on Neural Networks and
        Learning Systems*, 34(10), 6783-6797. doi:10.1109/TNNLS.2023.3294846.

    Porting:
        Mirrors ``dfr_mmqt.R`` (``mmqt_test``). Fidelity: exact.
    """
    batch_list = [batches] if isinstance(batches, (pd.DataFrame, np.ndarray)) else list(batches)
    vecs = []
    for b in batch_list:
        if isinstance(b, pd.DataFrame):
            arr = b[model["features"]].to_numpy(dtype=float) if model["features"] is not None else b.to_numpy(dtype=float)
        else:
            arr = np.asarray(b, dtype=float)
        if arr.shape[1] != model["dim"]:
            raise ValueError("mmqt_test: batch has a different number of features from training")
        if arr.shape[0] != model["nu"]:
            raise ValueError(f"mmqt_test: every batch must have nu = {model['nu']} rows")
        pbins = _qt_find_bin(model["partition"], arr)
        vecs.append(np.bincount(pbins, minlength=model["partition"]["bins"]) / model["nu"])
    return _mmqt_statistics(np.vstack(vecs), model["reference"], model["thresholds"])


class dfr_mmqt(MvDistBased):
    """Multimodal QuantTree (MMQT) stream drift detector.

    Groups incoming multivariate observations into consecutive non-overlapping
    batches of ``nu`` rows, trains a Multimodal QuantTree model (:func:`mmqt`)
    on the first ``n_train_batches`` batches (unless a pre-trained ``model`` is
    supplied), and tests every subsequent batch with :func:`mmqt_test`. Because
    it monitors the input feature distribution across multiple stationary modes
    without labels, it targets **virtual concept drift**. Rows with missing
    values are skipped; ``reset_state()`` discards an internally trained model
    while preserving a user-supplied ``model``.

    Parameters:
        target_feat: Column name or sequence of column names to monitor, or
            ``None`` to monitor every numeric column (default ``None``).
        nu: Number of observations per batch (default ``128``; overridden by
            ``model["nu"]`` if ``model`` is provided).
        n_train_batches: Number of initial batches used to train the MMQT model
            when ``model`` is ``None`` (default ``64``).
        model: Optional pre-trained MMQT dictionary from :func:`mmqt` (default
            ``None``).
        **kwargs: Optional keyword arguments forwarded to :func:`mmqt`
            (``bins``, ``alpha``, ``n_modalities``, ``alpha_modalities``,
            ``max_modalities``, ``calibration``, ``n_repeats``, ``n_sim``,
            ``seed``).

    Attributes:
        drifted: ``bool`` flag set to ``True`` once at least one drift has been
            detected since initialization or the last ``reset_state()``.
        model: Trained MMQT dictionary once available, or ``None`` during
            initial training collection.
        drifter_output: ``pandas.DataFrame`` populated by ``fit()`` with columns
            ``modality``, ``statistic``, ``threshold`` on batch-completion
            steps, and ``drift`` (boolean drift indicator).

    References:
        Stucchi, D., Magri, L., Carrera, D. and Boracchi, G. (2023). Multimodal
        batch-wise change detection. *IEEE Transactions on Neural Networks and
        Learning Systems*, 34(10), 6783-6797. doi:10.1109/TNNLS.2023.3294846.

        Boracchi, G., Carrera, D., Cervellera, C. and Maccio, D. (2018).
        QuantTree: histograms for change detection in multivariate data streams.
        In *Proceedings of the 35th International Conference on Machine
        Learning*, PMLR 80, 639-648.

    Porting:
        Mirrors ``dfr_mmqt.R`` (``dfr_mmqt``). Fidelity: exact.
    """

    def __init__(
        self,
        target_feat: str | Sequence[str] | None = None,
        nu: int = 128,
        n_train_batches: int = 64,
        model: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(target_feat=target_feat)
        self._nu = check_positive_integer(nu if model is None else model["nu"], "nu", min_value=1)
        self._n_train_batches = check_positive_integer(n_train_batches, "n_train_batches", min_value=2)
        self._given_model = model
        self._settings = dict(kwargs)
        self.model: dict[str, Any] | None = model
        self.reset_state()

    def update_state(self, value: Any, **kwargs: Any) -> bool:
        state = self.state
        row = select_features(value, target_feat=self.target_feat)
        cols = list(row.keys())
        if state["features"] is None:
            state["features"] = cols
        elif cols != state["features"]:
            raise ValueError("dfr_mmqt: the monitored features changed during the stream")
        vals = [row[c] for c in state["features"]]
        if any(math.isnan(v) for v in vals):
            return False

        state["buffer"].append(vals)
        if len(state["buffer"]) < self._nu:
            return False

        batch = pd.DataFrame(state["buffer"], columns=state["features"])
        state["buffer"] = []
        if self.model is None:
            state["training"].append(batch)
            if len(state["training"]) == self._n_train_batches:
                self.model = mmqt(state["training"], **self._settings)
                state["training"] = []
            return False

        res = mmqt_test(self.model, batch).iloc[0]
        self.last_drifter_output = {
            "modality": int(res["modality"]),
            "statistic": float(res["statistic"]),
            "threshold": float(res["threshold"]),
        }
        if bool(res["drift"]):
            self.drifted = True
            return True
        return False

    def fit(self, data: Any, prediction: Any = None, **kwargs: Any) -> dfr_mmqt:
        if not isinstance(data, pd.DataFrame):
            arr = np.asarray(data)
            data = pd.DataFrame({"V1": arr.ravel()}) if arr.ndim == 1 else pd.DataFrame(arr)
        return fit_row_stream(self, data)

    def reset_state(self) -> dfr_mmqt:
        self.drifted = False
        self.model = self._given_model
        self.state = {"features": None, "buffer": [], "training": []}
        self.last_drifter_output = None
        self.drifter_output = None
        return self


# =============================================================================
# Online Bayesian Change Point Detection (Yigiter et al., 2015; Xu et al., 2022)
# =============================================================================


def _obcp_step(state: dict[str, Any], value: float, theta: float, alpha: float, beta: float, threshold: float) -> dict[str, Any]:
    t = state["t"]
    tau = state["tau"]
    sum1 = state["sum1"] + [state["sum1"][-1] + value]
    sum2 = state["sum2"] + [state["sum2"][-1] + value * value]

    j = np.arange(tau, t, dtype=int)
    s1 = np.asarray(sum1, dtype=float)
    s2 = np.asarray(sum2, dtype=float)
    prob_prev = state["prob"]

    log_prob = np.full(t + 1, -np.inf, dtype=float)
    if j.size > 0:
        y2 = s1[t] - s1[j]
        ys2 = s2[t] - s2[j]
        y1 = s1[t + 1] - s1[j]
        ys1 = s2[t + 1] - s2[j]
        a1 = np.maximum(0.0, ys1 - (y1 * y1) / (t - j + 2.0))
        a2 = np.maximum(0.0, ys2 - (y2 * y2) / (t - j + 1.0))
        us1 = (t - j + 2.0 * alpha) / 2.0
        us2 = (t - j + 2.0 * alpha + 1.0) / 2.0
        log_w1 = (
            -0.5 * math.log(math.pi)
            + scipy_special.gammaln(us2)
            - scipy_special.gammaln(us1)
            + 0.5 * (np.log(t - j + 1.0) - np.log(t - j + 2.0))
            + us1 * np.log(a2 + 2.0 * beta)
            - us2 * np.log(a1 + 2.0 * beta)
        )
        with np.errstate(divide="ignore"):
            log_prob[j] = log_w1 + math.log(theta) + np.log(prob_prev[j])

    us3 = (2.0 * alpha + 1.0) / 2.0
    a3 = (value * value) / 2.0
    log_w2 = alpha * math.log(2.0) + math.lgamma(us3) - 0.5 * math.log(2.0 * math.pi) - us3 * math.log(a3 + beta)
    prev_sum = float(np.sum(prob_prev[:t]))
    log_prob[t] = log_w2 + math.log(1.0 - theta) + (math.log(prev_sum) if prev_sum > 0 else -math.inf)

    top = float(np.max(log_prob))
    prob = np.exp(log_prob - top)
    prob = prob / float(np.sum(prob))

    max_prob = float(np.max(prob))
    location = 0
    if not math.isnan(max_prob) and max_prob > threshold:
        location = int(np.argmax(prob))
        tau = location

    return {
        "state": {"t": t + 1, "tau": tau, "prob": prob, "sum1": sum1, "sum2": sum2},
        "max_prob": max_prob,
        "location": location,
    }


def online_bcp(
    x: Sequence[float],
    theta: float = 0.9,
    alpha: float = 1.0,
    beta: float = 1.0,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Online Bayesian change point detection for normal data (log-scale stable).

    Sequentially updates the posterior distribution of the most recent change
    point location under a geometric hazard (probability ``1 - theta`` of a
    change at each step) and normal segments with a conjugate
    normal-inverse-gamma prior on segment mean and variance, evaluated in
    numerically stable log scale using ``gammaln``. Whenever the maximum
    posterior probability exceeds ``threshold`` at a new location, that location
    becomes the active change point and the search restarts from it.

    Parameters:
        x: Univariate sequence of at least two finite numeric observations.
        theta: Prior probability in ``(0, 1)`` that no change occurs at a given
            step (default ``0.9``).
        alpha: Positive shape hyperparameter of the inverse-gamma variance prior
            (default ``1.0``).
        beta: Positive scale hyperparameter of the inverse-gamma variance prior
            (default ``1.0``).
        threshold: Posterior probability threshold in ``(0, 1)`` above which a
            change point is declared (default ``0.5``).

    Returns:
        Dictionary with keys:
            - ``"changepoints"``: ``pandas.DataFrame`` with columns ``location``
              (last index before the change) and ``post_prob``.
            - ``"trace"``: ``pandas.DataFrame`` with per-step columns
              ``max_prob``, ``location`` (``0`` when below ``threshold``), and
              ``run`` (consecutive steps sharing the same location).

    References:
        Yigiter, A., Chen, J., An, L. and Danacioglu, N. (2015). An on-line CNV
        detection method for short sequencing reads. *Journal of Applied
        Statistics*, 42(7), 1556-1571. doi:10.1080/02664763.2014.1001330.

        Xu, H., Yigiter, A. and Chen, J. (2022). onlineBcp: An R package for
        online change point detection using a Bayesian approach. *SoftwareX*,
        17, 100999. doi:10.1016/j.softx.2022.100999.

    Porting:
        Mirrors ``dfr_onlinebcp.R`` (``online_bcp``). Fidelity: exact.
    """
    theta = check_probability(theta, "theta")
    threshold = check_probability(threshold, "threshold")
    if alpha <= 0 or beta <= 0:
        raise ValueError("alpha and beta must be positive")
    arr = np.asarray(x, dtype=float).ravel()
    if arr.size < 2 or np.isnan(arr).any():
        raise ValueError("online_bcp: x must have at least two finite numeric values")

    state: dict[str, Any] = {
        "t": 1,
        "tau": 0,
        "prob": np.array([1.0], dtype=float),
        "sum1": [0.0, float(arr[0])],
        "sum2": [0.0, float(arr[0] ** 2)],
    }
    trace = np.zeros((arr.size, 3), dtype=float)
    cps = []
    for t in range(arr.size - 1):
        prev_tau = state["tau"]
        step = _obcp_step(state, float(arr[t + 1]), theta, alpha, beta, threshold)
        state = step["state"]
        trace[t, 0] = step["max_prob"]
        trace[t, 1] = step["location"]
        if t > 0 and trace[t - 1, 1] == trace[t, 1]:
            trace[t, 2] = trace[t - 1, 2] + 1
        if step["location"] != 0 and state["tau"] != prev_tau:
            cps.append({"location": step["location"], "post_prob": step["max_prob"]})

    return {
        "changepoints": pd.DataFrame(cps, columns=["location", "post_prob"]),
        "trace": pd.DataFrame(trace, columns=["max_prob", "location", "run"]),
    }


class dfr_onlinebcp(DistBased):
    """Online Bayesian Change Point (onlineBcp) univariate stream drift detector.

    Monitors a univariate numeric stream using the log-scale online Bayesian
    change-point model of :func:`online_bcp`: each observation updates the
    posterior over candidate change-point locations under a normal-inverse-gamma
    segment model, and a drift is signalled when the maximum posterior exceeds
    ``threshold`` at a newly identified location. Because it monitors the
    distribution of an observed feature without labels, it targets **virtual
    concept drift**. Segments are assumed approximately normal; missing
    (``NaN``) observations are skipped.

    Parameters:
        target_feat: Name of the numeric feature to monitor, or ``None`` for
            scalar/single-column streams (default ``None``).
        theta: Prior probability in ``(0, 1)`` that no change occurs at a step
            (default ``0.9``).
        alpha: Positive shape hyperparameter of the inverse-gamma variance prior
            (default ``1.0``).
        beta: Positive scale hyperparameter of the inverse-gamma variance prior
            (default ``1.0``).
        threshold: Posterior probability threshold in ``(0, 1)`` for signalling
            a change point (default ``0.5``).
        max_run: Optional maximum number of candidate run-length locations kept
            in memory (dropping the oldest to bound per-step cost on long
            stationary streams), or ``None`` to retain all candidates (default
            ``None``).

    Attributes:
        drifted: ``bool`` flag set to ``True`` once at least one drift has been
            detected since initialization or the last ``reset_state()``.
        changepoints: ``pandas.DataFrame`` accumulating detected change points
            with columns ``location``, ``post_prob``, and ``detected_at``.
        drifter_output: ``pandas.DataFrame`` populated by ``fit()`` with columns
            ``max_prob``, ``location`` (``0`` when below ``threshold``), and
            ``drift`` (boolean drift indicator).

    References:
        Yigiter, A., Chen, J., An, L. and Danacioglu, N. (2015). An on-line CNV
        detection method for short sequencing reads. *Journal of Applied
        Statistics*, 42(7), 1556-1571. doi:10.1080/02664763.2014.1001330.

        Xu, H., Yigiter, A. and Chen, J. (2022). onlineBcp: An R package for
        online change point detection using a Bayesian approach. *SoftwareX*,
        17, 100999. doi:10.1016/j.softx.2022.100999.

    Porting:
        Mirrors ``dfr_onlinebcp.R`` (``dfr_onlinebcp``). Fidelity: exact.
    """

    def __init__(
        self,
        target_feat: str | None = None,
        theta: float = 0.9,
        alpha: float = 1.0,
        beta: float = 1.0,
        threshold: float = 0.5,
        max_run: int | None = None,
    ) -> None:
        super().__init__(target_feat=target_feat)
        self._theta = check_probability(theta, "theta")
        self._alpha = check_number(alpha, "alpha", min_value=1e-12)
        self._beta = check_number(beta, "beta", min_value=1e-12)
        self._threshold = check_probability(threshold, "threshold")
        self._max_run = (
            check_positive_integer(max_run, "max_run", min_value=2) if max_run is not None else None
        )
        self.changepoints: pd.DataFrame = pd.DataFrame(columns=["location", "post_prob", "detected_at"])
        self.reset_state()

    def update_state(self, value: Any, **kwargs: Any) -> bool:
        from ..utils import as_scalar

        val = as_scalar(value, target_feat=self.target_feat)
        self.last_drifter_output = {"max_prob": math.nan, "location": math.nan}
        if math.isnan(val):
            return False

        state = self.state
        state["n"] += 1
        if state["engine"] is None:
            state["engine"] = {
                "t": 1,
                "tau": 0,
                "prob": np.array([1.0], dtype=float),
                "sum1": [0.0, val],
                "sum2": [0.0, val * val],
            }
            return False

        prev_tau = state["engine"]["tau"]
        step = _obcp_step(
            state["engine"], val, self._theta, self._alpha, self._beta, self._threshold
        )
        eng = step["state"]
        drift = step["location"] != 0 and eng["tau"] != prev_tau
        location = (step["location"] + state["offset"]) if step["location"] != 0 else 0
        self.last_drifter_output = {"max_prob": step["max_prob"], "location": location}

        if self._max_run is not None and (eng["t"] - eng["tau"]) > self._max_run:
            drop = eng["t"] - self._max_run
            eng["prob"] = eng["prob"][drop:]
            eng["prob"] = eng["prob"] / float(np.sum(eng["prob"]))
            base1 = eng["sum1"][drop]
            base2 = eng["sum2"][drop]
            eng["sum1"] = [v - base1 for v in eng["sum1"][drop:]]
            eng["sum2"] = [v - base2 for v in eng["sum2"][drop:]]
            eng["t"] -= drop
            eng["tau"] = max(0, eng["tau"] - drop)
            state["offset"] += drop

        state["engine"] = eng
        if drift:
            new_row = pd.DataFrame(
                [{"location": location, "post_prob": step["max_prob"], "detected_at": state["n"]}]
            )
            self.changepoints = (
                new_row
                if len(self.changepoints) == 0
                else pd.concat([self.changepoints, new_row], ignore_index=True)
            )
            self.drifted = True
        return drift

    def fit(self, data: Any, prediction: Any = None, **kwargs: Any) -> dfr_onlinebcp:
        from ..utils import fit_vector_stream

        return fit_vector_stream(self, data, output_names=["max_prob", "location"])

    def reset_state(self) -> dfr_onlinebcp:
        self.drifted = False
        self.state = {"engine": None, "offset": 0, "n": 0}
        self.changepoints = pd.DataFrame(columns=["location", "post_prob", "detected_at"])
        self.last_drifter_output = None
        self.drifter_output = None
        return self
