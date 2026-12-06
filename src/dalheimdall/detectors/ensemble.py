"""Student-teacher, prototype OOD, and ensemble drift detectors: STUDD, PROTON, CEDD/FEDD.

Mirrors ``dfr_studd.R``, ``dfr_proton.R``, and ``dfr_ensemble.R`` from the R
``heimdall`` package.
"""
from __future__ import annotations

import copy
import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
from pydaltoolbox import Classification

from ..base import DistBased, Drifter, ErrorBased, MvDistBased
from ..utils import (
    as_drifter_output,
    check_number,
    check_positive_integer,
    check_probability,
    check_target_feat,
    fit_row_stream,
    select_features,
)
from .univariate import DfrPageHinkley

__all__ = ["DfrFedd", "DfrProton", "DfrStudd", "ensemble_vote"]


# =============================================================================
# STUDD (Cerqueira et al., 2023)
# =============================================================================


class DfrStudd(MvDistBased):
    """Student-Teacher Unsupervised Drift Detection (STUDD).

    Trains a teacher classifier on an initial labelled window of
    ``window_size`` observations and a student classifier to imitate the
    teacher's predictions on the same inputs. During monitoring, no ground-truth
    labels are consumed: each incoming observation is classified by both models,
    and the binary mimicking disagreement (``1.0`` when teacher and student
    disagree, ``0.0`` otherwise) is fed to a univariate change detector
    (``DfrPageHinkley(delta=0.001)`` by default). Because monitoring relies
    solely on input-driven model disagreement rather than true labels, it
    targets **virtual concept drift**. When an alarm fires, labels from the
    most recent ``window_size`` observations are used to retrain the teacher
    (when ``fit_teacher=True``) and the student is retrained on the new
    teacher's predictions.

    Parameters:
        teacher: ``pydaltoolbox.Classification`` object defining the teacher
            model, its label column ``attribute``, and class levels
            ``slevels``.
        student: Optional ``pydaltoolbox.Classification`` object for the
            student with the same ``attribute`` and ``slevels``. Defaults to a
            deep copy of ``teacher``.
        detector: Univariate drift detector (``DistBased`` or ``ErrorBased``,
            not ``MvDistBased``) monitoring the mimicking error stream.
            Defaults to ``DfrPageHinkley(delta=0.001)``.
        window_size: Number of observations in the initial training window and
            in the retraining window requested after each drift.
        student_memory: Observations used to retrain the student after a drift:
            ``"all"`` uses every observation seen since monitoring began;
            ``"window"`` retains only the last ``window_size`` observations.
        fit_teacher: If ``True``, trains the teacher on the initial window and
            retrains it on labels after each drift. If ``False``, uses the
            already-fitted ``teacher`` without retraining or requiring labels.
        target_feat: Feature column name(s) to monitor. ``None`` uses all
            numeric columns except the teacher's label column.
        seed: Optional seed of the random stream used when the models are
            trained. Each fit of a classifier whose ``random_state`` is ``None``
            draws its own ``random_state`` from this stream, so the teacher and
            a student copied from it differ, and runs are reproducible.

    Attributes:
        drifted (bool): Whether at least one drift has been detected since the
            last reset.
        drifter_output (pd.DataFrame | None): Populated after ``fit()`` with
            columns ``teacher`` (1-based class index), ``student`` (1-based
            class index), ``error`` (mimicking disagreement ``0.0``/``1.0``),
            ``statistic`` (underlying detector statistic), and ``drift``
            (``0.0``/``1.0``).
        teacher (dict[str, Any] | None): Active fitted teacher wrapper.
        student (dict[str, Any] | None): Active fitted student wrapper.
        detector (Drifter): Active univariate change detector monitoring
            mimicking errors.
        labels_used (int): Total number of labelled observations consumed to
            train and retrain the teacher.

    References:
        Cerqueira, V., Gomes, H. M., Bifet, A. and Torgo, L. (2023). STUDD: a
        student-teacher method for unsupervised concept drift detection.
        *Machine Learning*, 112, 4351-4378. doi:10.1007/s10994-022-06188-7.

    Porting:
        Mirrors ``dfr_studd.R`` (``dfr_studd``). Fidelity: exact.
    """

    def __init__(
        self,
        teacher: Classification,
        student: Classification | None = None,
        detector: Drifter | None = None,
        window_size: int = 500,
        student_memory: str = "all",
        fit_teacher: bool = True,
        target_feat: str | Sequence[str] | None = None,
        seed: int | None = None,
    ) -> None:
        super().__init__(target_feat=target_feat)
        student = copy.deepcopy(teacher) if student is None else student
        if not isinstance(teacher, Classification) or not isinstance(student, Classification):
            raise TypeError("DfrStudd: teacher and student must be pydaltoolbox Classification objects")
        if teacher.attribute != student.attribute or teacher.slevels != student.slevels:
            raise ValueError("DfrStudd: teacher and student must have the same attribute and levels")
        detector = DfrPageHinkley(delta=0.001) if detector is None else detector
        if not isinstance(detector, (DistBased, ErrorBased)) or isinstance(detector, MvDistBased):
            raise TypeError("DfrStudd: detector must be a univariate drift detector")
        if student_memory not in ("all", "window"):
            raise ValueError(f"student_memory must be 'all' or 'window', got '{student_memory}'")

        self.teacher_template = copy.deepcopy(teacher)
        self.student_template = copy.deepcopy(student)
        self.detector: Drifter = copy.deepcopy(detector)
        self._window_size = check_positive_integer(window_size, "window_size", min_value=2)
        self._student_memory = student_memory
        self._fit_teacher = bool(fit_teacher)
        self._attribute = teacher.attribute
        self._slevels = [str(lv) for lv in teacher.slevels] if teacher.slevels is not None else []
        self._seed = seed
        # Mirrors R's ``.rng_state(seed)``: one seeded stream drives every model fit,
        # so the teacher and a student copied from it are trained with different draws.
        self._rng = np.random.default_rng(seed)

        self.teacher: dict[str, Any] | None = None if self._fit_teacher else {"model": teacher, "constant": None}
        self.student: dict[str, Any] | None = None
        self.labels_used: int = 0
        self.state = {"features": None, "x_mem": [], "y_mem": [], "monitoring": False}

    def _fit_clf(self, template: Classification, x_rows: list[list[float]], labels: list[str | None]) -> dict[str, Any]:
        cols = self.state["features"]
        keep = [i for i, lbl in enumerate(labels) if lbl is not None]
        if not keep:
            raise ValueError("DfrStudd: no label is available to train the teacher")
        x_df = pd.DataFrame([x_rows[i] for i in keep], columns=cols)
        y_vals = [str(labels[i]) for i in keep]
        present = [lv for lv in self._slevels if lv in set(y_vals)] if self._slevels else sorted(set(y_vals))
        if len(present) == 1:
            return {"model": None, "constant": present[0]}
        clf = copy.deepcopy(template)
        clf.slevels = present
        if getattr(clf, "random_state", 0) is None:
            clf.random_state = int(self._rng.integers(2**31 - 1))
        x_df[self._attribute] = y_vals
        return {"model": clf.fit(x_df), "constant": None}

    @staticmethod
    def _predict_clf(fitted: dict[str, Any], x_df: pd.DataFrame) -> list[str]:
        if fitted["constant"] is not None:
            return [fitted["constant"]] * len(x_df)
        proba = fitted["model"].predict(x_df)
        cols = list(proba.columns)
        idx = np.argmax(proba.to_numpy(dtype=float), axis=1)
        return [str(cols[i]) for i in idx]

    def _train_pair(self, teacher_x: list[list[float]], teacher_y: list[str | None], student_x: list[list[float]]) -> None:
        if self._fit_teacher:
            self.teacher = self._fit_clf(self.teacher_template, teacher_x, teacher_y)
            self.labels_used += len(teacher_x)
        student_df = pd.DataFrame(student_x, columns=self.state["features"])
        teacher_preds = self._predict_clf(self.teacher, student_df)
        self.student = self._fit_clf(self.student_template, student_x, teacher_preds)

    def update_state(self, value: Any, **kwargs: Any) -> bool:
        df = value if isinstance(value, pd.DataFrame) else pd.DataFrame([value])
        if self._fit_teacher and self._attribute not in df.columns:
            raise ValueError(f"DfrStudd: label column '{self._attribute}' is not in the data")
        raw_lbl = df[self._attribute].iloc[0] if self._attribute in df.columns else None
        label = None if (raw_lbl is None or pd.isna(raw_lbl)) else str(raw_lbl)

        feat_df = df.drop(columns=[self._attribute], errors="ignore")
        row = select_features(feat_df, target_feat=self.target_feat)
        cols = list(row.keys())
        if self.state["features"] is None:
            self.state["features"] = cols
        elif cols != self.state["features"]:
            raise ValueError("DfrStudd: the monitored features changed during the stream")

        vals = [row[c] for c in cols]
        if any(math.isnan(v) for v in vals):
            return False

        self.state["x_mem"].append(vals)
        self.state["y_mem"].append(label)
        if self._student_memory == "window" and len(self.state["x_mem"]) > 2 * self._window_size:
            self.state["x_mem"] = self.state["x_mem"][-self._window_size :]
            self.state["y_mem"] = self.state["y_mem"][-self._window_size :]

        if not self.state["monitoring"]:
            if len(self.state["x_mem"]) < self._window_size:
                return False
            self._train_pair(self.state["x_mem"], self.state["y_mem"], self.state["x_mem"])
            self.state["x_mem"] = []
            self.state["y_mem"] = []
            self.state["monitoring"] = True
            return False

        row_df = pd.DataFrame([vals], columns=cols)
        t_pred = self._predict_clf(self.teacher, row_df)[0]
        s_pred = self._predict_clf(self.student, row_df)[0]
        err = 1.0 if t_pred != s_pred else 0.0
        drift = self.detector.update_state(err)
        stat = self.detector.last_drifter_output
        stat_val = float(stat) if isinstance(stat, (int, float, np.number)) else math.nan

        self.last_drifter_output = {
            "teacher": (self._slevels.index(t_pred) + 1) if t_pred in self._slevels else math.nan,
            "student": (self._slevels.index(s_pred) + 1) if s_pred in self._slevels else math.nan,
            "error": err,
            "statistic": stat_val,
            "drift": 1.0 if drift else 0.0,
        }
        if drift:
            w = self._window_size
            t_x = self.state["x_mem"][-w:]
            t_y = self.state["y_mem"][-w:]
            s_x = self.state["x_mem"] if self._student_memory == "all" else t_x
            self._train_pair(t_x, t_y, s_x)
            self.drifted = True
        return drift

    def drifter_input(self, ctx: Mapping[str, Any]) -> dict[str, Any]:
        """Pass the batch features plus the label column inside a workflow.

        Inside :class:`~dalheimdall.adaptive.AdpRetrain`, the batch labels are
        appended under the teacher's ``attribute``, so the teacher can be trained
        on the initial window and retrained after each drift. The labels are
        never used for monitoring itself.

        Porting:
            Python-only extension; R ``adp_retrain()`` passes only the features,
            so ``dfr_studd()`` with ``fit_teacher = TRUE`` cannot run inside it.
        """
        features = ctx["features"]
        df = features if isinstance(features, pd.DataFrame) else pd.DataFrame(features)
        df = df.reset_index(drop=True)
        y = ctx.get("y")
        if self._fit_teacher and y is not None and self._attribute not in df.columns:
            labels = y.iloc[:, 0] if isinstance(y, pd.DataFrame) else pd.Series(y)
            values = [None if pd.isna(v) else str(v) for v in labels]
            df = df.assign(**{self._attribute: values})
        return {"value": df, "rows": list(range(len(df)))}

    def fit(self, data: Any, prediction: Any = None, **kwargs: Any) -> DfrStudd:
        return fit_row_stream(self, data)

    def reset_state(self) -> DfrStudd:
        self.drifted = False
        self.detector.reset_state()
        self.last_drifter_output = None
        self.drifter_output = None
        return self


# =============================================================================
# PROTON (Das et al., 2026)
# =============================================================================


class DfrProton(MvDistBased):
    """PROTON: Prototype-based test-time online OOD/drift detector.

    Performs unsupervised online out-of-distribution (OOD) and **virtual
    concept drift** (covariate shift) detection on the outputs of a frozen
    classifier with an embedding space. For each observation, PROTON
    L2-normalizes its embedding ``e_t``, computes a base OOD score (by default
    the Maximum Concept Matching score ``S_MCM = -max(p_t)``), and updates its
    running variance ``sigma^2_t`` via Welford's algorithm. Once every class's
    FIFO embedding bank holds at least ``k_min`` confidently classified
    embeddings (``max(p_t) >= gamma``), it computes the cosine distance to the
    nearest normalized class prototype ``S_proto = 1 - max_c (e_t^T mu_c)``
    and fuses the two scores via
    ``S_t = alpha_t * S_base + (1 - alpha_t) * S_proto``, where
    ``alpha_t = alpha_max - sigmoid(100 * (sigma^2_t - sigma2_0)) *
    (alpha_max - alpha_min)``.

    Parameters:
        embedding_cols: Column names holding the input embedding vector.
        prob_cols: Column names holding class probabilities (at least two
            classes, in fixed order).
        score_col: Optional column name providing an alternative base OOD
            score (higher means more OOD) instead of ``-max(p)``.
        gamma: Confidence gate threshold; an embedding is enqueued into its
            predicted class bank only when ``max(p) >= gamma``.
        bank_size: Maximum number of embeddings retained per class FIFO bank.
        k_min: Minimum embeddings required in every class bank before
            prototype fusion activates.
        alpha_min: Lower bound on the base-score fusion weight ``alpha_t``.
        alpha_max: Upper bound on the base-score fusion weight ``alpha_t``.
        sigma2_0: Reference in-distribution variance of the base score.
        threshold: Optional alarm threshold on the fused score ``S_t``. When
            ``None``, no drift flags are raised and scores are exposed via
            ``drifter_output``.

    Attributes:
        drifted (bool): Whether any observation exceeded ``threshold`` since
            the last reset.
        drifter_output (pd.DataFrame | None): Populated after ``fit()`` with
            columns ``score``, ``base_score``, ``proto_score``, ``alpha``,
            ``variance``, ``calibrated``, ``class`` (1-based predicted class),
            and ``enqueued``.

    References:
        Das, A., Wasalathilaka, N., Lu, Y., Dukre, A., Mahapatra, D., Khan, S.,
        and Razzak, I. (2026). PROTON: Prototype-Based Test-Time Online OOD
        Detection for Medical VLMs. arXiv:2606.20913.

        Ming, Y., Cai, Z., Gu, J., Sun, Y., Li, W., and Li, Y. (2022). Delving
        into out-of-distribution detection with vision-language
        representations. *Advances in Neural Information Processing Systems*,
        35, 35087-35102.

    Porting:
        Mirrors ``dfr_proton.R`` (``dfr_proton``). Fidelity: exact.
    """

    def __init__(
        self,
        embedding_cols: Sequence[str],
        prob_cols: Sequence[str],
        score_col: str | None = None,
        gamma: float = 0.7,
        bank_size: int = 100,
        k_min: int = 5,
        alpha_min: float = 0.3,
        alpha_max: float = 0.7,
        sigma2_0: float = 0.02,
        threshold: float | None = None,
    ) -> None:
        emb = list(embedding_cols)
        probs = list(prob_cols)
        if not emb:
            raise ValueError("embedding_cols must be a non-empty sequence of column names")
        if len(probs) < 2:
            raise ValueError("prob_cols must name at least two probability columns")
        if score_col is not None:
            check_target_feat(score_col)
        cols = emb + probs + ([score_col] if score_col is not None else [])
        if len(set(cols)) != len(cols):
            raise ValueError("embedding_cols, prob_cols and score_col must not share columns")

        gamma = check_probability(gamma, "gamma")
        bank_size = check_positive_integer(bank_size, "bank_size", min_value=1)
        k_min = check_positive_integer(k_min, "k_min", min_value=1)
        if k_min > bank_size:
            raise ValueError("k_min must not be greater than bank_size")
        alpha_min = check_probability(alpha_min, "alpha_min")
        alpha_max = check_probability(alpha_max, "alpha_max")
        if alpha_min > alpha_max:
            raise ValueError("alpha_min must not be greater than alpha_max")
        sigma2_0 = check_number(sigma2_0, "sigma2_0", min_value=0.0)
        if threshold is not None:
            threshold = check_number(threshold, "threshold")

        super().__init__(target_feat=cols)
        self.embedding_cols = emb
        self.prob_cols = probs
        self.score_col = score_col
        self.gamma = gamma
        self.bank_size = bank_size
        self.k_min = k_min
        self.alpha_min = alpha_min
        self.alpha_max = alpha_max
        self.sigma2_0 = sigma2_0
        self.threshold = threshold
        self.reset_state()

    @staticmethod
    def _normalize(x: np.ndarray) -> np.ndarray:
        norm = float(np.linalg.norm(x))
        return x if norm == 0.0 else x / norm

    def _step(self, e: np.ndarray, p: np.ndarray, base: float) -> bool:
        state = self.state
        e = self._normalize(e)

        state["n"] += 1
        delta = base - state["mean"]
        state["mean"] += delta / state["n"]
        state["m2"] += delta * (base - state["mean"])
        variance = (state["m2"] / (state["n"] - 1)) if state["n"] > 1 else 0.0

        calibrated = all(len(b) >= self.k_min for b in state["banks"])
        if calibrated:
            proto_score = float(1.0 - np.max(state["prototypes"] @ e))
            z = 100.0 * (variance - self.sigma2_0)
            sig = 1.0 / (1.0 + math.exp(-max(-500.0, min(500.0, z))))
            alpha = self.alpha_max - sig * (self.alpha_max - self.alpha_min)
            score = alpha * base + (1.0 - alpha) * proto_score
        else:
            proto_score = math.nan
            alpha = 1.0
            score = base

        predicted = int(np.argmax(p))
        enqueued = float(np.max(p)) >= self.gamma
        if enqueued:
            bank = state["banks"][predicted]
            bank.append(e)
            state["sums"][predicted] += e
            if len(bank) > self.bank_size:
                oldest = bank.pop(0)
                state["sums"][predicted] -= oldest
            state["prototypes"][predicted] = self._normalize(state["sums"][predicted] / len(bank))

        has_drift = self.threshold is not None and score > self.threshold
        if has_drift:
            self.drifted = True
        self.last_drifter_output = {
            "score": score,
            "base_score": base,
            "proto_score": proto_score,
            "alpha": alpha,
            "variance": variance,
            "calibrated": calibrated,
            "class": predicted + 1,
            "enqueued": enqueued,
        }
        return has_drift

    def update_state(self, value: Any, **kwargs: Any) -> bool:
        row = select_features(value, target_feat=self.target_feat)
        e = np.array([row[c] for c in self.embedding_cols], dtype=float)
        p = np.array([row[c] for c in self.prob_cols], dtype=float)
        base = -float(np.max(p)) if self.score_col is None else float(row[self.score_col])
        if np.isnan(e).any() or np.isnan(p).any() or math.isnan(base):
            self.last_drifter_output = None
            return False
        return self._step(e, p, base)

    def fit(self, data: Any, prediction: Any = None, **kwargs: Any) -> DfrProton:
        df = data if isinstance(data, pd.DataFrame) else pd.DataFrame(data)
        if len(df) == 0:
            raise ValueError("fit: 'data' must contain at least one row")
        collected = []
        for i in range(len(df)):
            self.last_drifter_output = None
            self.update_state(df.iloc[[i]])
            collected.append(self.last_drifter_output)
        self.drifter_output = as_drifter_output(collected)
        return self

    def reset_state(self) -> DfrProton:
        self.drifted = False
        n_cls = len(self.prob_cols)
        dim = len(self.embedding_cols)
        self.state = {
            "n": 0,
            "mean": 0.0,
            "m2": 0.0,
            "banks": [[] for _ in range(n_cls)],
            "sums": np.zeros((n_cls, dim), dtype=float),
            "prototypes": np.full((n_cls, dim), np.nan, dtype=float),
        }
        self.last_drifter_output = None
        self.drifter_output = None
        return self


# =============================================================================
# CEDD / FEDD Ensemble (Giusti Tavares et al., 2025)
# =============================================================================


def _ens_passes(vote: float | np.ndarray, voting: str, n: int, threshold: float | None) -> Any:
    if voting == "efer":
        return vote >= 1.0
    if voting == "majority":
        return vote > (n / 2.0)
    return vote >= threshold


def ensemble_vote(
    detections: Any,
    voting: str = "majority",
    threshold: float | None = None,
    tolerance: float = 0.0,
    lookahead: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply crisp (CEDD) or triangular fuzzy (FEDD) voting to precomputed detections.

    Combines binary detection series from multiple drift detectors at each time
    step. When ``tolerance <= 1.0``, scores are crisp (CEDD: ``1.0`` at the
    exact detection step, ``0.0`` otherwise). When ``tolerance > 1.0``, a
    detection at step ``d`` contributes a triangular fuzzy membership
    ``max(0, 1 - |t - d| / tolerance)`` at step ``t`` (FEDD), allowing
    non-simultaneous detections within ``tolerance`` steps to reinforce each
    other. After an ensemble drift at time ``t``, earlier detections and the
    contributing detection of each active member are consumed so a single
    alarm cannot trigger duplicate ensemble events.

    Parameters:
        detections: 2D array or DataFrame of shape ``(T, M)`` with boolean or
            ``0``/``1`` entries (no ``NaN``), one row per time step and one
            column per member detector.
        voting: Voting rule: ``"majority"`` (``vote > M / 2``), ``"efer"``
            (early find, early report: ``vote >= 1``), or ``"threshold"``
            (``vote >= threshold``).
        threshold: Minimum vote required when ``voting="threshold"``.
        tolerance: Temporal tolerance ``k`` for fuzzy triangular scoring;
            values ``<= 1.0`` yield crisp voting.
        lookahead: When ``True`` and fuzzy voting is active, detections both
            before and after time ``t`` contribute to the vote at ``t``. When
            ``False``, only past and current detections contribute.

    Returns:
        Tuple ``(drifts, votes)`` where ``drifts`` is a boolean array of length
        ``T`` indicating ensemble drift steps and ``votes`` is a float array of
        length ``T`` containing the per-step aggregate vote score.

    References:
        Giusti Tavares, L., Lima, J., Melo, M., Chen, C., Garibaldi, J.,
        Scatena, G. S., Costa, A. H. R., Gomi, E. S., Salles, R., Pacitti, E.,
        Santos, I., Siqueira, I. G., Carvalho, D., Coutinho, R., Porto, F. and
        Ogasawara, E. (2025). Fuzzy-based ensemble method for robust concept
        drift detection in multivariate time series. *2025 International Joint
        Conference on Neural Networks (IJCNN)*.
        doi:10.1109/IJCNN64981.2025.11228919.

    Porting:
        Mirrors ``dfr_ensemble.R`` (``ensemble_vote``). Fidelity: exact.
    """
    if voting not in ("majority", "efer", "threshold"):
        raise ValueError(f"voting must be 'majority', 'efer', or 'threshold', got '{voting}'")
    if voting == "threshold" and threshold is None:
        raise ValueError("ensemble_vote: threshold voting needs a threshold")
    tolerance = check_number(tolerance, "tolerance", min_value=0.0)
    fuzzy = tolerance > 1.0

    mat = detections.to_numpy(dtype=float) if isinstance(detections, pd.DataFrame) else np.asarray(detections, dtype=float)
    if mat.ndim != 2 or np.isnan(mat).any():
        raise ValueError("ensemble_vote: detections must be a 2D array without NaN")

    n_steps, n_members = mat.shape
    times = [np.flatnonzero(mat[:, j] != 0) + 1 for j in range(n_members)]
    result = np.zeros(n_steps, dtype=bool)
    vote_arr = np.full(n_steps, np.nan, dtype=float)
    start = 1

    while start <= n_steps:
        span = np.arange(start, n_steps + 1, dtype=int)
        scores = np.zeros((span.size, n_members), dtype=float)
        for j, d in enumerate(times):
            if d.size == 0:
                continue
            pos = np.searchsorted(d, span, side="right")
            before = np.where(pos > 0, span - d[np.maximum(pos - 1, 0)], np.inf)
            after = (
                np.where(pos < d.size, d[np.minimum(pos, d.size - 1)] - span, np.inf)
                if (lookahead or not fuzzy)
                else np.inf
            )
            dist = np.minimum(before, after)
            if not fuzzy:
                scores[:, j] = (dist == 0).astype(float)
            else:
                scores[:, j] = np.where(dist == 0, 1.0, np.where(dist < tolerance, (tolerance - dist) / tolerance, 0.0))

        votes = np.sum(scores, axis=1)
        vote_arr[start - 1 :] = votes
        passes = np.flatnonzero(_ens_passes(votes, voting, n_members, threshold))
        if passes.size == 0:
            break
        first = int(passes[0])
        t_hit = int(span[first])
        result[t_hit - 1] = True
        for j in np.flatnonzero(scores[first] != 0):
            later = np.flatnonzero(times[j] >= t_hit)
            if later.size > 0:
                times[j] = np.delete(times[j], later[0])
        times = [d[d >= t_hit] for d in times]
        if t_hit < n_steps:
            vote_arr[t_hit:] = np.nan
        start = t_hit + 1

    return result, vote_arr


class DfrFedd(Drifter):
    """Ensemble drift detector supporting crisp (CEDD) and fuzzy (FEDD) voting.

    Runs a collection of distribution-based drift detectors (``DistBased`` or
    ``MvDistBased``) in parallel on a stream and aggregates their signals at
    every time step via crisp (CEDD, ``tolerance <= 1.0``) or triangular fuzzy
    (FEDD, ``tolerance > 1.0``) voting. Because all members are unsupervised
    distribution-based detectors, the ensemble targets **virtual concept
    drift**. With ``lookahead=True`` and fuzzy voting, each step ``t`` is
    decided once step ``t + ceil(tolerance) - 1`` arrives (and remaining
    pending steps are flushed at the end of ``fit()``).

    Parameters:
        drifter_list: Non-empty mapping ``{name: drifter}`` or sequence of
            ``DistBased`` / ``MvDistBased`` detectors run in parallel.
        voting: Voting rule: ``"majority"`` (``vote > M / 2``), ``"efer"``
            (``vote >= 1``), or ``"threshold"`` (``vote >= threshold``).
        threshold: Minimum vote required when ``voting="threshold"``.
        tolerance: Temporal tolerance ``k`` for triangular fuzzy voting;
            ``0.0`` (or any value ``<= 1.0``) selects crisp CEDD voting.
        lookahead: Whether fuzzy voting waits up to ``ceil(tolerance) - 1``
            steps to incorporate future detections symmetrically around ``t``.

    Attributes:
        drifted (bool): Whether at least one ensemble drift event has been
            recorded since the last reset.
        drifter_output (pd.DataFrame | None): Populated after ``fit()`` with
            one boolean column per member detector name, plus ``time`` (the
            1-based step decided at that observation, or ``NaN`` during
            lookahead warm-up) and ``vote`` (the decided aggregate vote score).
        events (list[int]): 1-based time steps of all detected ensemble drift
            events, including those flushed at the end of ``fit()``.
        drifter_list (dict[str, Drifter]): Deep-copied template dictionary of
            member detectors.

    References:
        Giusti Tavares, L., Lima, J., Melo, M., Chen, C., Garibaldi, J.,
        Scatena, G. S., Costa, A. H. R., Gomi, E. S., Salles, R., Pacitti, E.,
        Santos, I., Siqueira, I. G., Carvalho, D., Coutinho, R., Porto, F. and
        Ogasawara, E. (2025). Fuzzy-based ensemble method for robust concept
        drift detection in multivariate time series. *2025 International Joint
        Conference on Neural Networks (IJCNN)*.
        doi:10.1109/IJCNN64981.2025.11228919.

    Porting:
        Mirrors ``dfr_ensemble.R`` (``dfr_ensemble``, renamed ``DfrFedd`` here). Fidelity: exact.
    """

    def __init__(
        self,
        drifter_list: Mapping[str, Drifter] | Sequence[Drifter],
        voting: str = "majority",
        threshold: float | None = None,
        tolerance: float = 0.0,
        lookahead: bool = True,
    ) -> None:
        super().__init__()
        if voting not in ("majority", "efer", "threshold"):
            raise ValueError(f"voting must be 'majority', 'efer', or 'threshold', got '{voting}'")
        if voting == "threshold" and threshold is None:
            raise ValueError("DfrFedd: threshold voting needs a threshold")
        tolerance = check_number(tolerance, "tolerance", min_value=0.0)

        if isinstance(drifter_list, Mapping):
            if not drifter_list:
                raise ValueError("drifter_list must be non-empty")
            named = dict(drifter_list)
        elif isinstance(drifter_list, Sequence) and len(drifter_list) > 0:
            named = {f"drifter_{i + 1}": d for i, d in enumerate(drifter_list)}
        else:
            raise ValueError("drifter_list must be non-empty")

        offending = [k for k, d in named.items() if not isinstance(d, (DistBased, MvDistBased))]
        if offending:
            raise ValueError(f"DfrFedd: members must inherit from DistBased or MvDistBased: {', '.join(offending)}")

        self.drifter_list = copy.deepcopy(named)
        self._voting = voting
        self._threshold = threshold
        self._tolerance = tolerance
        self._fuzzy = tolerance > 1.0
        self._lookahead = bool(lookahead)
        self._delay = (math.ceil(tolerance) - 1) if (self._fuzzy and self._lookahead) else 0
        self.events: list[int] = []
        self.reset_state()

    def _scores_at(self, time_t: int) -> list[float]:
        eng = self.state["vote"]
        out: list[float] = []
        for dets in eng["detections"]:
            valid = [d for d in dets if d >= eng["cut"]]
            if not valid:
                out.append(0.0)
                continue
            dists = [abs(d - time_t) for d in valid]
            if not self._fuzzy:
                out.append(1.0 if any(dist == 0 for dist in dists) else 0.0)
            else:
                near = [dist for dist in dists if dist < self._tolerance]
                out.append(
                    max((1.0 if dist == 0 else (self._tolerance - dist) / self._tolerance) for dist in near)
                    if near
                    else 0.0
                )
        return out

    def _decide_until(self, last: int) -> tuple[list[int], int | None, float]:
        eng = self.state["vote"]
        events: list[int] = []
        last_time: int | None = None
        last_vote: float = math.nan
        n = len(self.drifter_list)
        while eng["next_time"] <= last:
            t_cur = eng["next_time"]
            scores = self._scores_at(t_cur)
            vote = sum(scores)
            drift = bool(_ens_passes(vote, self._voting, n, self._threshold))
            if drift:
                eng["cut"] = t_cur
                for i, sc in enumerate(scores):
                    if sc != 0.0:
                        later = [idx for idx, d in enumerate(eng["detections"][i]) if d >= t_cur]
                        if later:
                            earliest = min(later, key=lambda idx: eng["detections"][i][idx])
                            eng["detections"][i].pop(earliest)
                        else:
                            eng["skip"][i] += 1
                eng["detections"] = [[d for d in dets if d >= t_cur] for dets in eng["detections"]]
                events.append(t_cur)
            last_time = t_cur
            last_vote = vote
            eng["next_time"] = t_cur + 1

        reach = math.ceil(self._tolerance) if self._fuzzy else 1
        eng["detections"] = [[d for d in dets if d > eng["next_time"] - reach] for dets in eng["detections"]]
        return events, last_time, last_vote

    def update_state(self, value: Any, **kwargs: Any) -> bool:
        members = self.state["members"]
        flags: dict[str, bool] = {}
        for name, member in members.items():
            if isinstance(member, DistBased) and member.target_feat is None:
                arr = value.to_numpy(dtype=float).ravel() if isinstance(value, pd.DataFrame) else np.asarray(value, dtype=float).ravel()
                finite = arr[~np.isnan(arr)]
                scalar = float(np.mean(finite)) if finite.size > 0 else math.nan
                flags[name] = bool(member.update_state(scalar))
            else:
                flags[name] = bool(member.update_state(value))

        eng = self.state["vote"]
        eng["t"] += 1
        for i, flag in enumerate(flags.values()):
            if flag:
                if eng["skip"][i] > 0:
                    eng["skip"][i] -= 1
                else:
                    eng["detections"][i].append(eng["t"])

        events, t_dec, v_dec = self._decide_until(eng["t"] - self._delay)
        self.last_drifter_output = {**flags, "time": t_dec if t_dec is not None else math.nan, "vote": v_dec}
        if events:
            self.events.extend(events)
            self.drifted = True
            return True
        return False

    def fit(self, data: Any, prediction: Any = None, **kwargs: Any) -> DfrFedd:
        if not isinstance(data, pd.DataFrame):
            arr = np.asarray(data)
            data = pd.DataFrame({"V1": arr.ravel()}) if arr.ndim == 1 else pd.DataFrame(arr)
        fit_row_stream(self, data)
        events, _, _ = self._decide_until(self.state["vote"]["t"])
        if events:
            self.events.extend(events)
            self.drifted = True
        return self

    def reset_state(self) -> DfrFedd:
        self.drifted = False
        members = {k: copy.deepcopy(d).reset_state() for k, d in self.drifter_list.items()}
        n = len(members)
        self.state = {
            "members": members,
            "vote": {"detections": [[] for _ in range(n)], "skip": [0] * n, "cut": 1, "t": 0, "next_time": 1},
        }
        self.events = []
        self.last_drifter_output = None
        self.drifter_output = None
        return self
