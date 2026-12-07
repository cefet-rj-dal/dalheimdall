"""Online sketch and likelihood-ratio drift detectors: FastLR, GreedyKS, and IKS.

Mirrors ``dfr_fastlr.R``, ``ks_distribution.R``, ``dfr_greedyks.R``, and
``dfr_iks.R`` from the R ``heimdall`` package.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

from ..base import DistBased, ErrorBased, MvDistBased
from ..utils import (
    as_error,
    as_scalar,
    check_number,
    check_positive_integer,
    check_probability,
    fit_vector_stream,
    select_features,
    select_stream,
)

__all__ = [
    "IKS",
    "GreedyKS",
    "dfr_fastlr",
    "dfr_greedyks",
    "dfr_iks",
    "fastlr_split",
    "iks_ca",
    "ks_sf",
]


# =============================================================================
# FastLR (Tatti, 2019)
# =============================================================================


def _fastlr_append(cu: list[float], cv: list[float], s: float) -> None:
    k = len(cu)
    lu = s
    lv = 1.0 - s
    while k >= 1:
        pu = cu[k - 1] - (cu[k - 2] if k > 1 else 0.0)
        pv = cv[k - 1] - (cv[k - 2] if k > 1 else 0.0)
        if lu * (pu + pv) <= pu * (lu + lv):
            lu += pu
            lv += pv
            k -= 1
        else:
            break
    del cu[k:]
    del cv[k:]
    bu = cu[-1] if cu else 0.0
    bv = cv[-1] if cv else 0.0
    cu.append(bu + lu)
    cv.append(bv + lv)


def _fastlr_llmax(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    t = a + b
    out = np.zeros_like(t, dtype=float)
    pos_a = a > 0
    out[pos_a] += a[pos_a] * np.log(a[pos_a] / t[pos_a])
    pos_b = b > 0
    out[pos_b] += b[pos_b] * np.log(b[pos_b] / t[pos_b])
    return out


def _fastlr_find_segment(cu0: np.ndarray, cv0: np.ndarray, k: int, p1: float, p2: float) -> int:
    x = math.log(p1) - math.log(p2)
    y = math.log1p(-p1) - math.log1p(-p2)

    def _positive(j: int) -> bool:
        u = cu0[j] - cu0[j - 1]
        v = cv0[j] - cv0[j - 1]
        d = (u * x if u > 0 else 0.0) + (v * y if v > 0 else 0.0)
        return not math.isnan(d) and d > 0.0

    if _positive(k):
        return k + 1
    lo, hi = 1, k
    while lo < hi:
        mid = (lo + hi) // 2
        if _positive(mid):
            lo = mid + 1
        else:
            hi = mid
    return lo


def _fastlr_find_change(cu: list[float], cv: list[float], eps: float) -> dict[str, Any]:
    k = len(cu)
    if k <= 1:
        return {"block": 1, "score": 0.0, "tests": k, "cands": k}
    a = cu[-1]
    b = cv[-1]
    base = float(_fastlr_llmax(np.array([a]), np.array([b]))[0])

    if eps == 0.0:
        a1 = np.array([0.0, *cu[:-1]], dtype=float)
        b1 = np.array([0.0, *cv[:-1]], dtype=float)
        s = _fastlr_llmax(a1, b1) + _fastlr_llmax(a - a1, b - b1) - base
        idx = int(np.argmax(s))
        return {"block": idx + 1, "score": float(s[idx]), "tests": k, "cands": k}

    cu0 = np.array([0.0, *cu], dtype=float)
    cv0 = np.array([0.0, *cv], dtype=float)
    tot = a + b

    lq = math.log(a / tot)
    c2 = [1]
    i = 1
    while i < k:
        rho = (math.log((a - cu0[i - 1]) / (tot - cu0[i - 1] - cv0[i - 1])) - lq) / (1.0 - eps)
        if math.log((a - cu0[k - 1]) / (tot - cu0[k - 1] - cv0[k - 1])) - lq > rho:
            lo, hi = i + 1, k
            while lo < hi:
                mid = (lo + hi) // 2
                if math.log((a - cu0[mid - 1]) / (tot - cu0[mid - 1] - cv0[mid - 1])) - lq > rho:
                    hi = mid
                else:
                    lo = mid + 1
            i = lo
        else:
            i = k
        c2.append(i)

    l1q = math.log1p(-a / tot)
    c1 = [k]
    i = k
    while i > 1:
        rho = (math.log1p(-cu0[i - 1] / (cu0[i - 1] + cv0[i - 1])) - l1q) / (1.0 - eps)
        if i >= 3 and math.log1p(-cu0[1] / (cu0[1] + cv0[1])) - l1q > rho:
            lo, hi = 2, i - 1
            while lo < hi:
                mid = (lo + hi + 1) // 2
                if math.log1p(-cu0[mid - 1] / (cu0[mid - 1] + cv0[mid - 1])) - l1q > rho:
                    lo = mid
                else:
                    hi = mid - 1
            i = lo
        else:
            i = 1
        c1.append(i)

    cands = sorted(set(c1 + c2))
    tested = list(cands)
    for j in range(1, len(cands)):
        if cands[j - 1] + 1 < cands[j]:
            r1 = cu0[cands[j] - 1] / (cu0[cands[j] - 1] + cv0[cands[j] - 1])
            r2 = (a - cu0[cands[j - 1] - 1]) / (tot - cu0[cands[j - 1] - 1] - cv0[cands[j - 1] - 1])
            if r1 < r2:
                tested.append(_fastlr_find_segment(cu0, cv0, k, r1, r2))

    tested_arr = np.array(sorted(set(tested)), dtype=int)
    a1 = cu0[tested_arr - 1]
    b1 = cv0[tested_arr - 1]
    s = _fastlr_llmax(a1, b1) + _fastlr_llmax(a - a1, b - b1) - base
    best_i = int(np.argmax(s))
    return {
        "block": int(tested_arr[best_i]),
        "score": float(s[best_i]),
        "tests": int(tested_arr.size),
        "cands": len(cands),
    }


def _fastlr_change(
    inc_u: list[float],
    inc_v: list[float],
    dec_u: list[float],
    dec_v: list[float],
    eps: float,
) -> dict[str, Any]:
    r1 = _fastlr_find_change(inc_u, inc_v, eps)
    r2 = _fastlr_find_change(dec_u, dec_v, eps)

    def _pos(cu: list[float], cv: list[float], block: int) -> int:
        return int(cu[block - 2] + cv[block - 2] + 1) if block > 1 else 1

    if r2["score"] > r1["score"]:
        pos = _pos(dec_u, dec_v, r2["block"])
        score = r2["score"]
    else:
        pos = _pos(inc_u, inc_v, r1["block"])
        score = r1["score"]

    return {
        "score": score,
        "position": pos,
        "tests": r1["tests"] + r2["tests"],
        "cands": r1["cands"] + r2["cands"],
        "blocks": len(inc_u) + len(dec_u),
    }


def fastlr_split(x: Sequence[int | bool | float], eps: float = 0.0) -> dict[str, Any]:
    """Find the optimal two-segment Bernoulli log-likelihood ratio split of a binary vector.

    Solves the two-segment change-point maximization problem of Tatti (2019),
    comparing a two-Bernoulli-segment model against a single-Bernoulli model.
    Maintains monotone block sequences via the pool adjacent violators (PAV)
    update on both ``x`` and ``1 - x`` so that only border indices are
    considered, achieving an exact split when ``eps == 0`` and a
    ``(1 - eps)``-approximation in ``O(eps^-1 log^2 n)`` time when ``eps > 0``.

    Parameters:
        x: Binary sequence of ``0``/``1`` (or boolean) values without missing
            entries.
        eps: Approximation tolerance in ``[0, 1)`` guaranteeing that the
            returned score is at least ``(1 - eps)`` times the optimum; ``0.0``
            evaluates every border index exactly (default ``0.0``).

    Returns:
        Dictionary with keys:
            - ``"score"``: Maximum log-likelihood ratio (natural logarithm).
            - ``"index"``: 1-based start index of the second segment (``1`` when
              no split improves the likelihood).
            - ``"tests"``: Number of candidate split indices evaluated.
            - ``"candidates"``: Number of primary candidates before refinement.
            - ``"blocks"``: Total number of PAV blocks across ``x`` and ``1 - x``.

    References:
        Tatti, N. (2019). Fast likelihood-based change point detection. In
        *Machine Learning and Knowledge Discovery in Databases (ECML PKDD 2019)*,
        662-677. doi:10.1007/978-3-030-46150-8_39.

    Porting:
        Mirrors ``dfr_fastlr.R`` (``fastlr_split``). Fidelity: exact.
    """
    arr = np.asarray(x, dtype=float).ravel()
    if np.isnan(arr).any() or not np.all(np.isin(arr, [0.0, 1.0])):
        raise ValueError("fastlr: values must be 0 or 1")
    eps = check_number(eps, "eps", min_value=0.0)
    if eps >= 1.0:
        raise ValueError("eps must be smaller than 1")

    inc_u: list[float] = []
    inc_v: list[float] = []
    dec_u: list[float] = []
    dec_v: list[float] = []
    for s in arr:
        _fastlr_append(inc_u, inc_v, float(s))
        _fastlr_append(dec_u, dec_v, 1.0 - float(s))
    r = _fastlr_change(inc_u, inc_v, dec_u, dec_v, eps)
    return {
        "score": r["score"],
        "index": r["position"],
        "tests": r["tests"],
        "candidates": r["cands"],
        "blocks": r["blocks"],
    }


class dfr_fastlr(ErrorBased):
    """Fast likelihood-ratio change point detector for binary error streams.

    Error-based sequential detector of Tatti (2019) that models observations
    since the last change as either a single Bernoulli segment or two Bernoulli
    segments. Because it monitors a binary classification error stream, it
    targets **real concept drift** (detecting changes in both error-rate
    directions, unlike DDM).

    After each observation, the maximum two-segment log-likelihood ratio is
    computed over the PAV-compressed border indices (see :func:`fastlr_split`).
    A drift is declared when ``n >= 2`` and ``score > tau + log(n)`` (BIC
    penalty plus ``tau``), recording the 1-based estimated change-point index
    and restarting the window from scratch. Missing values are treated as ``0``.

    Parameters:
        tau: Threshold parameter added to ``log(n)`` for the likelihood-ratio
            alarm test (default ``6.0``).
        eps: Approximation tolerance in ``[0, 1)`` guaranteeing a
            ``(1 - eps)``-optimal score; ``0.0`` tests every border index
            exactly (default ``0.0``).

    Attributes:
        drifted: ``bool`` flag set to ``True`` once at least one drift has been
            detected since initialization or the last ``reset_state()``.
        drifter_output: ``pandas.DataFrame`` populated by ``fit()`` with columns
            ``score`` (natural log-likelihood ratio at each step),
            ``change_point`` (1-based estimated change-point index on drift
            steps, ``NaN`` otherwise), and ``drift`` (boolean drift indicator).

    References:
        Tatti, N. (2019). Fast likelihood-based change point detection. In
        *Machine Learning and Knowledge Discovery in Databases (ECML PKDD 2019)*,
        662-677. doi:10.1007/978-3-030-46150-8_39.

    Porting:
        Mirrors ``dfr_fastlr.R`` (``dfr_fastlr``). Fidelity: exact.
    """

    def __init__(self, tau: float = 6.0, eps: float = 0.0) -> None:
        super().__init__()
        self._tau = check_number(tau, "tau")
        self._eps = check_number(eps, "eps", min_value=0.0)
        if self._eps >= 1.0:
            raise ValueError("eps must be smaller than 1")
        self.reset_state()

    def _fresh_state(self, seen: int = 0) -> dict[str, Any]:
        return {
            "tau": self._tau,
            "eps": self._eps,
            "n": 0,
            "seen": seen,
            "start": seen + 1,
            "inc_u": [],
            "inc_v": [],
            "dec_u": [],
            "dec_v": [],
            "score": 0.0,
            "change_point": math.nan,
            "tests": 0,
            "cands": 0,
        }

    def update_state(self, value: Any, **kwargs: Any) -> bool:
        s = as_error(value)
        state = self.state
        _fastlr_append(state["inc_u"], state["inc_v"], s)
        _fastlr_append(state["dec_u"], state["dec_v"], 1.0 - s)
        state["n"] += 1
        state["seen"] += 1
        r = _fastlr_change(state["inc_u"], state["inc_v"], state["dec_u"], state["dec_v"], state["eps"])
        state["score"] = r["score"]
        state["tests"] = r["tests"]
        state["cands"] = r["cands"]
        state["change_point"] = math.nan

        drift = state["n"] >= 2 and r["score"] > state["tau"] + math.log(state["n"])
        if drift:
            cp = state["start"] + r["position"] - 1
            seen = state["seen"]
            self.state = self._fresh_state(seen=seen)
            self.state["score"] = r["score"]
            self.state["change_point"] = cp
            self.drifted = True
            self.last_drifter_output = {"score": r["score"], "change_point": cp}
            return True

        self.last_drifter_output = {"score": r["score"], "change_point": math.nan}
        return False

    def fit(self, data: Any, prediction: Any = None, **kwargs: Any) -> dfr_fastlr:
        return fit_vector_stream(self, data, output_names=["score", "change_point"])

    def reset_state(self) -> dfr_fastlr:
        self.drifted = False
        seen = self.state.get("seen", 0) if self.state else 0
        self.state = self._fresh_state(seen=seen)
        self.last_drifter_output = None
        self.drifter_output = None
        return self


# =============================================================================
# KS Survival Function & GreedyKS (Cardoso & Galeno, 2023)
# =============================================================================


def ks_sf(d: float | np.ndarray, n: int | np.ndarray, exact: bool = True) -> float | np.ndarray:
    """Upper tail probability ``P(D_n >= d)`` of the one-sample KS statistic.

    Evaluates the survival function of the two-sided one-sample
    Kolmogorov-Smirnov statistic ``D_n = sup_x |F_n(x) - F(x)|`` for a sample
    of size ``n`` drawn from a continuous distribution, using the exact
    finite-sample distribution (``scipy.stats.kstwo``) or the limiting
    Kolmogorov distribution of ``sqrt(n) * D_n`` (``scipy.stats.kstwobign``).

    Parameters:
        d: Statistic value(s) in ``[0, 1]`` (scalar or array-like).
        n: Positive integer sample size(s), broadcastable with ``d``.
        exact: If ``True`` (default), computes the exact finite-sample survival
            probability; if ``False``, uses the asymptotic Kolmogorov
            distribution.

    Returns:
        Upper tail probability ``P(D_n >= d)`` as a ``float`` when both ``d``
        and ``n`` are scalars, or a ``numpy.ndarray`` otherwise.

    References:
        Simard, R. and L'Ecuyer, P. (2011). Computing the two-sided
        Kolmogorov-Smirnov distribution. *Journal of Statistical Software*,
        39(11), 1-18. doi:10.18637/jss.v039.i11.

        Marsaglia, G., Tsang, W. W. and Wang, J. (2003). Evaluating
        Kolmogorov's distribution. *Journal of Statistical Software*, 8(18),
        1-4. doi:10.18637/jss.v008.i18.

    Porting:
        Mirrors ``ks_distribution.R`` (``ks_sf``). Fidelity: exact.
    """
    is_scalar = np.isscalar(d) and np.isscalar(n)
    d_arr = np.asarray(d, dtype=float)
    n_arr = np.asarray(n, dtype=int)
    if np.any(n_arr < 1):
        raise ValueError("'n' must contain positive integers")
    out = scipy_stats.kstwo.sf(d_arr, n_arr) if exact else scipy_stats.kstwobign.sf(np.sqrt(n_arr) * d_arr)
    return float(out) if is_scalar else out


class GreedyKS:
    """Constant-memory online approximation of the one-sample KS statistic.

    Maintains an online estimate of ``D = sup_x |F_n(x) - F(x)|`` against a
    reference cumulative distribution function ``cdf`` in ``O(log m)`` time per
    observation and ``O(m)`` memory regardless of stream length. Each
    observation ``x`` is mapped to ``f = cdf(x)`` and assigned to bucket
    ``b = ceil(f * m)`` in ``0..m``; a Fenwick tree tracks prefix counts while
    each bucket stores its count and extreme ``f`` values, allowing greedy
    updates of ``D+`` and ``D-`` and returning ``max(D+, D-)``.

    Parameters:
        cdf: Callable mapping a 1D ``numpy.ndarray`` of observations to
            reference cumulative probabilities in ``[0, 1]``.
        m: Number of memory units (yielding ``m + 1`` buckets; default ``100``).
        min_instances: Minimum number of observations processed before the
            statistic becomes non-zero (default ``0``).

    Attributes:
        cdf: Reference CDF callable.
        m: Number of memory units.
        min_instances: Warm-up threshold for statistic updates.
        n: Total number of non-missing observations processed.
        dp: Current upper one-sided KS deviation estimate ``D+``.
        dn: Current lower one-sided KS deviation estimate ``D-``.

    References:
        Cardoso, D. O. and Galeno, T. D. (2023). Online evaluation of the
        Kolmogorov-Smirnov test on arbitrarily large samples. *Journal of
        Computational Science*, 67, 101959. doi:10.1016/j.jocs.2023.101959.

    Porting:
        Mirrors ``dfr_greedyks.R`` (``greedyks``). Fidelity: exact.
    """

    def __init__(self, cdf: Callable[[np.ndarray], np.ndarray], m: int = 100, min_instances: int = 0) -> None:
        if not callable(cdf):
            raise TypeError("'cdf' must be callable")
        self.cdf = cdf
        self.m = check_positive_integer(m, "m", min_value=1)
        self.min_instances = int(check_number(min_instances, "min_instances", min_value=0.0))
        self.reset()

    def reset(self) -> GreedyKS:
        size = self.m + 1
        self.n: int = 0
        self.dp: float = 0.0
        self.dn: float = 0.0
        self.old_p: int = 0
        self.old_n: int = -1
        self.num: list[int] = [0] * size
        self.most: list[float] = [0.0] * size
        self.least: list[float] = [1.0] * size
        self.tree: list[int] = [0] * size
        return self

    def _prefix(self, last: int) -> int:
        i = last + 1
        total = 0
        tree = self.tree
        while i > 0:
            total += tree[i - 1]
            i -= i & -i
        return total

    def update(self, x: float | Sequence[float] | np.ndarray) -> GreedyKS:
        arr = np.asarray([x] if np.isscalar(x) else x, dtype=float).ravel()
        arr = arr[~np.isnan(arr)]
        if arr.size == 0:
            return self
        fs = np.asarray(self.cdf(arr), dtype=float).ravel()
        if fs.size != arr.size or np.any(np.isnan(fs) | (fs < 0.0) | (fs > 1.0)):
            raise ValueError("'cdf' must return probabilities in [0, 1]")

        m = self.m
        size = m + 1
        tree = self.tree
        for f_val in fs:
            f = float(f_val)
            self.n += 1
            b = math.ceil(f * m)
            self.num[b] += 1
            i = b + 1
            while i <= size:
                tree[i - 1] += 1
                i += i & -i
            self.most[b] = max(self.most[b], f)
            self.least[b] = min(self.least[b], f)

            before = self._prefix(b - 1)
            dn_alt = self.least[b] - before / self.n
            self.dn = (self.least[self.old_n] - self._prefix(self.old_n - 1) / self.n) if self.old_n != -1 else 0.0
            if self.n >= self.min_instances and self.dn < dn_alt:
                self.dn = dn_alt
                self.old_n = b

            dp_alt = (before + self.num[b]) / self.n - self.most[b]
            self.dp = self._prefix(self.old_p) / self.n - self.most[self.old_p]
            if self.n >= self.min_instances and self.dp < dp_alt:
                self.dp = dp_alt
                self.old_p = b
        return self

    def statistic(self) -> float:
        return max(self.dn, self.dp) if self.n >= self.min_instances else 0.0

    def pvalue(self, exact: bool = True) -> float:
        if self.n == 0:
            return 1.0
        return float(ks_sf(self.statistic(), self.n, exact=exact))


class dfr_greedyks(DistBased):
    """GreedyKS online one-sample Kolmogorov-Smirnov drift detector.

    Monitors a univariate numeric stream against a known or MLE-fitted
    reference distribution using the :class:`GreedyKS` constant-memory sketch.
    Once more than ``grace_period`` observations have been seen, a drift is
    signalled whenever the KS p-value (via :func:`ks_sf`) is ``<= alpha``,
    resetting the sketch (and refitting the reference family when ``cdf`` is a
    family name). Primarily used for **virtual concept drift** on a numeric
    feature stream, and also applicable to continuous loss/error streams.
    Missing (``NaN``) observations are skipped.

    Parameters:
        cdf: Reference distribution either as a callable CDF (fixed for the
            entire stream) or one of ``"norm"`` (default), ``"exp"``, or
            ``"unif"``, whose parameters are fitted by maximum likelihood on
            the first ``reference_size`` observations (and refitted after each
            drift).
        m: Number of memory units (buckets) in the :class:`GreedyKS` sketch
            (default ``100``).
        alpha: Significance level in ``(0, 1)``; drift is signalled when
            ``p_value <= alpha`` (default ``0.01``).
        grace_period: Number of observations processed before testing begins;
            ``None`` defaults to ``m`` (default ``None``).
        reference_size: Number of initial observations used to fit the
            parametric family when ``cdf`` is a string (default ``1000``).
        exact: Passed to :func:`ks_sf` for p-value evaluation: ``True``
            (default) for the exact distribution, ``False`` for asymptotic.
        min_instances: Minimum observations before the sketch updates ``D``
            (default ``0``).
        target_feat: Name of the numeric feature to monitor, or ``None`` for
            scalar/single-column streams (default ``None``).

    Attributes:
        drifted: ``bool`` flag set to ``True`` once at least one drift has been
            detected since initialization or the last ``reset_state()``.
        drifter_output: ``pandas.DataFrame`` populated by ``fit()`` with columns
            ``D`` (estimated KS statistic), ``p_value`` (KS p-value after the
            grace period, ``NaN`` before), and ``drift`` (boolean drift
            indicator).

    References:
        Cardoso, D. O. and Galeno, T. D. (2023). Online evaluation of the
        Kolmogorov-Smirnov test on arbitrarily large samples. *Journal of
        Computational Science*, 67, 101959. doi:10.1016/j.jocs.2023.101959.

    Porting:
        Mirrors ``dfr_greedyks.R`` (``dfr_greedyks``). Fidelity: exact.
    """

    def __init__(
        self,
        cdf: str | Callable[[np.ndarray], np.ndarray] = "norm",
        m: int = 100,
        alpha: float = 0.01,
        grace_period: int | None = None,
        reference_size: int = 1000,
        exact: bool = True,
        min_instances: int = 0,
        target_feat: str | None = None,
    ) -> None:
        super().__init__(target_feat=target_feat)
        self._m = check_positive_integer(m, "m", min_value=1)
        self._alpha = check_probability(alpha, "alpha")
        self._grace_period = int(self._m if grace_period is None else check_number(grace_period, "grace_period", min_value=0.0))
        self._min_instances = int(check_number(min_instances, "min_instances", min_value=0.0))
        self._exact = bool(exact)
        self._family: str | None = None
        self._cdf: Callable[[np.ndarray], np.ndarray] | None = None
        if isinstance(cdf, str):
            if cdf not in ("norm", "exp", "unif"):
                raise ValueError(f"cdf family must be 'norm', 'exp', or 'unif', got '{cdf}'")
            self._family = cdf
            self._reference_size = check_positive_integer(reference_size, "reference_size", min_value=2)
        elif callable(cdf):
            self._cdf = cdf
            self._reference_size = reference_size
        else:
            raise TypeError("'cdf' must be callable or one of 'norm', 'exp', 'unif'")
        self.reset_state()

    @staticmethod
    def _fit_cdf(family: str, vals: list[float]) -> Callable[[np.ndarray], np.ndarray] | None:
        arr = np.asarray(vals, dtype=float)
        if family == "norm":
            mu = float(np.mean(arr))
            sigma = float(np.std(arr, ddof=0))
            if sigma <= 0:
                return None
            return lambda q: scipy_stats.norm.cdf(q, loc=mu, scale=sigma)
        if family == "exp":
            loc = float(np.min(arr))
            scale = float(np.mean(arr) - loc)
            if scale <= 0:
                return None
            return lambda q: scipy_stats.expon.cdf(q, loc=loc, scale=scale)
        lo = float(np.min(arr))
        hi = float(np.max(arr))
        if hi <= lo:
            return None
        return lambda q: scipy_stats.uniform.cdf(q, loc=lo, scale=hi - lo)

    def update_state(self, value: Any, **kwargs: Any) -> bool:
        val = as_scalar(value, target_feat=self.target_feat)
        self.last_drifter_output = {"D": math.nan, "p_value": math.nan}
        if math.isnan(val):
            return False

        state = self.state
        if state["sketch"] is None:
            state["reference"].append(val)
            if len(state["reference"]) < self._reference_size:
                return False
            cdf_fn = self._fit_cdf(self._family, state["reference"])
            if cdf_fn is None:
                state["reference"].pop(0)
                return False
            sketch = GreedyKS(cdf_fn, m=self._m, min_instances=self._min_instances)
            sketch.update(state["reference"])
            state["sketch"] = sketch
            state["reference"] = []
        else:
            state["sketch"].update(val)

        sketch = state["sketch"]
        d_val = sketch.statistic()
        if sketch.n <= self._grace_period:
            self.last_drifter_output = {"D": d_val, "p_value": math.nan}
            return False

        p_val = sketch.pvalue(exact=self._exact)
        self.last_drifter_output = {"D": d_val, "p_value": p_val}
        if p_val <= self._alpha:
            self.state = {
                "sketch": GreedyKS(self._cdf, self._m, self._min_instances) if self._family is None else None,
                "reference": [],
            }
            self.drifted = True
            return True
        return False

    def fit(self, data: Any, prediction: Any = None, **kwargs: Any) -> dfr_greedyks:
        stream = select_stream(data, target_feat=self.target_feat, where="fit")
        if stream.size == 0:
            raise ValueError("fit: 'data' must contain at least one observation")
        rows = []
        drifts = []
        for v in stream:
            d = self.update_state(v)
            rows.append(dict(self.last_drifter_output))
            drifts.append(d)
        out = pd.DataFrame(rows)
        out["drift"] = drifts
        self.drifter_output = out
        return self

    def reset_state(self) -> dfr_greedyks:
        self.drifted = False
        self.state = {
            "sketch": GreedyKS(self._cdf, self._m, self._min_instances) if self._family is None else None,
            "reference": [],
        }
        self.last_drifter_output = None
        self.drifter_output = None
        return self


# =============================================================================
# Incremental Kolmogorov-Smirnov — IKS (dos Reis et al., 2016)
# =============================================================================


def iks_ca(alpha: float) -> float:
    """Critical value coefficient ``c(alpha) = sqrt(-0.5 * ln(alpha / 2))``.

    Computes the asymptotic two-sample Kolmogorov-Smirnov critical-value
    multiplier used by :class:`IKS` and :class:`dfr_iks`, where the null
    hypothesis of equal distributions is rejected when
    ``D > c(alpha) * sqrt((n + m) / (n * m))``.

    Parameters:
        alpha: Significance level in ``(0, 1)``.

    Returns:
        Positive ``float`` critical-value coefficient ``c(alpha)``.

    References:
        dos Reis, D. M., Flach, P., Matwin, S. and Batista, G. (2016). Fast
        unsupervised online drift detection using incremental Kolmogorov-Smirnov
        test. In *Proceedings of the 22nd ACM SIGKDD International Conference
        on Knowledge Discovery and Data Mining*, 1545-1554.
        doi:10.1145/2939672.2939836.

    Porting:
        Mirrors ``dfr_iks.R`` (``iks_ca``). Fidelity: exact.
    """
    alpha = check_probability(alpha, "alpha")
    return math.sqrt(-0.5 * math.log(alpha / 2.0))


class _TreapNode:
    __slots__ = ("group", "lazy", "left", "maxv", "minv", "priority", "right", "tie", "value", "x")

    def __init__(self, x: float, tie: float, group: int, priority: float, value: float) -> None:
        self.x = x
        self.tie = tie
        self.group = group
        self.priority = priority
        self.value = value
        self.maxv = value
        self.minv = value
        self.lazy = 0.0
        self.left: _TreapNode | None = None
        self.right: _TreapNode | None = None


def _sum_all(node: _TreapNode | None, v: float) -> None:
    if node is None:
        return
    node.value += v
    node.maxv += v
    node.minv += v
    node.lazy += v


def _unlazy(node: _TreapNode) -> None:
    if node.lazy != 0.0:
        _sum_all(node.left, node.lazy)
        _sum_all(node.right, node.lazy)
        node.lazy = 0.0


def _update_node(node: _TreapNode | None) -> None:
    if node is None:
        return
    _unlazy(node)
    mx = node.value
    mn = mx
    if node.left is not None:
        mx = max(mx, node.left.maxv)
        mn = min(mn, node.left.minv)
    if node.right is not None:
        mx = max(mx, node.right.maxv)
        mn = min(mn, node.right.minv)
    node.maxv = mx
    node.minv = mn


def _split(node: _TreapNode | None, key: tuple[float, float, int]) -> tuple[_TreapNode | None, _TreapNode | None]:
    if node is None:
        return None, None
    _unlazy(node)
    if key <= (node.x, node.tie, node.group):
        left, mid = _split(node.left, key)
        node.left = mid
        _update_node(left)
        _update_node(node)
        return left, node
    mid, right = _split(node.right, key)
    node.right = mid
    _update_node(node)
    _update_node(right)
    return node, right


def _merge(left: _TreapNode | None, right: _TreapNode | None) -> _TreapNode | None:
    if left is None:
        return right
    if right is None:
        return left
    if left.priority > right.priority:
        _unlazy(left)
        left.right = _merge(left.right, right)
        _update_node(left)
        return left
    _unlazy(right)
    right.left = _merge(left, right.left)
    _update_node(right)
    return right


def _split_smallest(node: _TreapNode | None) -> tuple[_TreapNode | None, _TreapNode | None]:
    if node is None:
        return None, None
    _unlazy(node)
    if node.left is not None:
        smallest, rest = _split_smallest(node.left)
        node.left = rest
        _update_node(smallest)
        _update_node(node)
        return smallest, node
    right = node.right
    node.right = None
    _update_node(node)
    _update_node(right)
    return node, right


def _split_greatest(node: _TreapNode | None) -> tuple[_TreapNode | None, _TreapNode | None]:
    if node is None:
        return None, None
    _unlazy(node)
    if node.right is not None:
        rest, greatest = _split_greatest(node.right)
        node.right = rest
        _update_node(node)
        _update_node(greatest)
        return node, greatest
    left = node.left
    node.left = None
    _update_node(left)
    _update_node(node)
    return left, node


class IKS:
    """Incremental two-sample Kolmogorov-Smirnov treap with lazy propagation.

    Maintains two samples A (group ``0``) and B (group ``1``) in a randomised
    binary search tree (treap) ordered by ``(x, tie, group)`` with lazy range
    additions, supporting observation insertion and removal in ``O(log N)``
    expected time and querying the two-sample KS statistic
    ``D = max |F_A(x) - F_B(x)|`` or Kuiper statistic in ``O(1)`` time. Each
    node tracks ``G = F'_A - r * F'_B`` (where ``r = ratio``), and subtree
    extrema give ``D = max(max G, -min G) / |A|``.

    Parameters:
        ratio: Positive constant ratio ``|A| / |B|`` weighting each group-1
            observation (default ``1.0`` for equal-sized windows).
        seed: Optional integer seed for the Park-Miller LCG generating treap
            priorities (default ``None`` draws from NumPy's RNG).

    Attributes:
        ratio: Group-1 observation weight.
        n: Two-element list ``[n_0, n_1]`` giving the current sizes of groups
            ``0`` and ``1``.
        root: Root node of the internal treap, or ``None`` when empty.

    References:
        dos Reis, D. M., Flach, P., Matwin, S. and Batista, G. (2016). Fast
        unsupervised online drift detection using incremental Kolmogorov-Smirnov
        test. In *Proceedings of the 22nd ACM SIGKDD International Conference
        on Knowledge Discovery and Data Mining*, 1545-1554.
        doi:10.1145/2939672.2939836.

    Porting:
        Mirrors ``dfr_iks.R`` (``iks``). Fidelity: exact.
    """

    def __init__(self, ratio: float = 1.0, seed: int | None = None) -> None:
        ratio = check_number(ratio, "ratio", min_value=0.0)
        if ratio <= 0:
            raise ValueError("'ratio' must be positive")
        self.ratio = ratio
        self.n = [0, 0]
        self.root: _TreapNode | None = None
        if seed is None:
            seed = int(np.random.default_rng().integers(1, 2147483646))
        self._lcg = (int(seed) % 2147483646) or 1

    def _next_priority(self) -> float:
        self._lcg = (48271 * self._lcg) % 2147483647
        return self._lcg / 2147483647.0

    def add(self, x: float, group: int, tie: float = 0.0) -> IKS:
        if group not in (0, 1):
            raise ValueError("'group' must be 0 or 1")
        step = 1.0 if group == 0 else -self.ratio
        left, right = _split(self.root, (float(x), float(tie), int(group)))
        self.n[group] += 1
        lhs_rest, greatest = _split_greatest(left)
        val = 0.0 if greatest is None else greatest.value
        lhs = _merge(lhs_rest, greatest)
        new_node = _TreapNode(float(x), float(tie), int(group), self._next_priority(), val)
        rhs = _merge(new_node, right)
        _sum_all(rhs, step)
        self.root = _merge(lhs, rhs)
        return self

    def remove(self, x: float, group: int, tie: float = 0.0) -> IKS:
        if group not in (0, 1):
            raise ValueError("'group' must be 0 or 1")
        step = 1.0 if group == 0 else -self.ratio
        left, right = _split(self.root, (float(x), float(tie), int(group)))
        target, rhs = _split_smallest(right)
        if target is None or target.x != float(x) or target.tie != float(tie) or target.group != int(group):
            raise ValueError("IKS.remove: observation is not in the sample")
        self.n[group] -= 1
        _sum_all(rhs, -step)
        self.root = _merge(left, rhs)
        return self

    def statistic(self) -> float:
        if self.n[0] == 0 or self.root is None:
            return 0.0
        return max(self.root.maxv, -self.root.minv) / self.n[0]

    def kuiper(self) -> float:
        if self.n[0] == 0 or self.root is None:
            return 0.0
        return (self.root.maxv - self.root.minv) / self.n[0]

    def test(self, ca: float = 1.95) -> bool:
        n0, n1 = self.n
        if n0 == 0 or n1 == 0:
            return False
        return self.statistic() > ca * math.sqrt((n0 + n1) / (n0 * n1))


class dfr_iks(MvDistBased):
    """Incremental Kolmogorov-Smirnov (IKS) multivariate stream drift detector.

    Unsupervised multivariate detector that maintains one :class:`IKS` treap
    sketch per monitored numeric feature, comparing a reference sample of size
    ``window_size`` against a sliding window of the latest ``window_size``
    observations. A drift is signalled whenever at least one feature's KS
    statistic exceeds ``ca * sqrt(2 / window_size)``. Because it monitors
    feature distributions without labels, it targets **virtual concept drift**.
    Rows with missing values are skipped.

    In ``"fixed"`` mode (the paper's method), the first ``window_size`` rows
    form the reference and after a drift the current window becomes the new
    reference. In ``"consecutive"`` mode (Zliobaite, 2010), two adjacent sliding
    windows are compared and both restart after a drift.

    Parameters:
        target_feat: Column name or sequence of column names to monitor, or
            ``None`` to monitor every numeric column (default ``None``).
        window_size: Size ``W`` of both the reference sample and the sliding
            window (default ``100``).
        alpha: Significance level in ``(0, 1)`` used to compute ``ca`` when
            ``ca`` is ``None`` (default ``0.001``).
        ca: Optional explicit critical-value coefficient; defaults to
            ``iks_ca(alpha)`` (default ``None``).
        reference: Reference window strategy: ``"fixed"`` (default) or
            ``"consecutive"``.
        tie_break: If ``True`` (default), pairs each observation with a
            pseudo-random tie-breaker to prevent KS overestimation on repeated
            values.
        seed: Optional integer seed for the private LCG driving tie-breaking
            and treap priorities (default ``None``).

    Attributes:
        drifted: ``bool`` flag set to ``True`` once at least one drift has been
            detected since initialization or the last ``reset_state()``.
        drifter_output: ``pandas.DataFrame`` populated by ``fit()`` with
            per-feature columns ``D_<feature>`` (two-sample KS statistic at each
            step) and ``drift`` (boolean drift indicator).

    References:
        dos Reis, D. M., Flach, P., Matwin, S. and Batista, G. (2016). Fast
        unsupervised online drift detection using incremental Kolmogorov-Smirnov
        test. In *Proceedings of the 22nd ACM SIGKDD International Conference
        on Knowledge Discovery and Data Mining*, 1545-1554.
        doi:10.1145/2939672.2939836.

        Zliobaite, I. (2010). Change with delayed labeling: when is it
        detectable? In *2010 IEEE International Conference on Data Mining
        Workshops*, 843-850. doi:10.1109/ICDMW.2010.49.

    Porting:
        Mirrors ``dfr_iks.R`` (``dfr_iks``). Fidelity: exact.
    """

    def __init__(
        self,
        target_feat: str | Sequence[str] | None = None,
        window_size: int = 100,
        alpha: float = 0.001,
        ca: float | None = None,
        reference: str = "fixed",
        tie_break: bool = True,
        seed: int | None = None,
    ) -> None:
        super().__init__(target_feat=target_feat)
        self._window_size = check_positive_integer(window_size, "window_size", min_value=2)
        self._alpha = check_probability(alpha, "alpha")
        self._ca = check_number(iks_ca(alpha) if ca is None else ca, "ca", min_value=0.0)
        if reference not in ("fixed", "consecutive"):
            raise ValueError(f"reference must be 'fixed' or 'consecutive', got '{reference}'")
        self._reference = reference
        self._tie_break = bool(tie_break)
        self._init_seed = int(np.random.default_rng().integers(1, 2147483646)) if seed is None else int(seed)
        self.reset_state()

    def _next_tie(self) -> float:
        if not self._tie_break:
            return 0.0
        self.state["seed"] = (48271 * self.state["seed"]) % 2147483647
        return self.state["seed"] / 2147483647.0

    def _build_sketches(self, ref_mat: np.ndarray, win_mat: np.ndarray) -> None:
        k = ref_mat.shape[1]
        sketches: list[IKS] = []
        ref_vals: list[list[tuple[float, float]]] = [[] for _ in range(k)]
        win_vals: list[list[tuple[float, float]]] = [[] for _ in range(k)]
        for j in range(k):
            sk = IKS(seed=self.state["seed"] + j + 1)
            for i in range(ref_mat.shape[0]):
                tie = self._next_tie()
                v = float(ref_mat[i, j])
                sk.add(v, 0, tie)
                ref_vals[j].append((v, tie))
            for i in range(win_mat.shape[0]):
                tie = self._next_tie()
                v = float(win_mat[i, j])
                sk.add(v, 1, tie)
                win_vals[j].append((v, tie))
            sketches.append(sk)
        self.state["sketches"] = sketches
        self.state["reference_values"] = ref_vals
        self.state["window_values"] = win_vals

    def update_state(self, value: Any, **kwargs: Any) -> bool:
        state = self.state
        row = select_features(value, target_feat=self.target_feat)
        if state["features"] is None:
            if not row:
                raise ValueError("dfr_iks: no numeric feature to monitor")
            state["features"] = list(row.keys())
        missing = [c for c in state["features"] if c not in row]
        if missing:
            raise ValueError(f"dfr_iks: missing features {', '.join(missing)}")

        vals = [row[c] for c in state["features"]]
        self.last_drifter_output = {f"D_{c}": math.nan for c in state["features"]}
        if any(math.isnan(v) for v in vals):
            return False

        w = self._window_size
        if state["sketches"] is None:
            state["buffer"].append(vals)
            needed = w if self._reference == "fixed" else 2 * w
            if len(state["buffer"]) < needed:
                return False
            buf = np.asarray(state["buffer"], dtype=float)
            state["buffer"] = []
            if self._reference == "fixed":
                self._build_sketches(buf, buf)
            else:
                self._build_sketches(buf[:w], buf[w : 2 * w])
            self.last_drifter_output = {
                f"D_{c}": sk.statistic() for c, sk in zip(state["features"], state["sketches"])
            }
            return False

        stats_now: dict[str, float] = {}
        rejected: list[str] = []
        for j, feat in enumerate(state["features"]):
            sk = state["sketches"][j]
            old_v, old_t = state["window_values"][j].pop(0)
            sk.remove(old_v, 1, old_t)
            if self._reference == "consecutive":
                ref_v, ref_t = state["reference_values"][j].pop(0)
                sk.remove(ref_v, 0, ref_t)
                sk.add(old_v, 0, old_t)
                state["reference_values"][j].append((old_v, old_t))
            new_t = self._next_tie()
            sk.add(vals[j], 1, new_t)
            state["window_values"][j].append((vals[j], new_t))
            stats_now[f"D_{feat}"] = sk.statistic()
            if sk.test(self._ca):
                rejected.append(feat)

        self.last_drifter_output = stats_now
        if rejected:
            if self._reference == "fixed":
                win_mat = np.array(
                    [[state["window_values"][j][i][0] for j in range(len(state["features"]))] for i in range(w)],
                    dtype=float,
                )
                self._build_sketches(win_mat, win_mat)
            else:
                state["sketches"] = None
                state["reference_values"] = None
                state["window_values"] = None
                state["buffer"] = []
            state["drifted_features"] = rejected
            self.drifted = True
            return True
        return False

    def fit(self, data: Any, prediction: Any = None, **kwargs: Any) -> dfr_iks:
        df = data if isinstance(data, pd.DataFrame) else pd.DataFrame(data)
        if len(df) == 0:
            raise ValueError("fit: 'data' must contain at least one row")
        rows = []
        drifts = []
        for i in range(len(df)):
            d = self.update_state(df.iloc[[i]])
            rows.append(dict(self.last_drifter_output))
            drifts.append(d)
        out = pd.DataFrame(rows)
        out["drift"] = drifts
        self.drifter_output = out
        return self

    def reset_state(self) -> dfr_iks:
        self.drifted = False
        self.state = {
            "seed": self._init_seed,
            "features": None,
            "sketches": None,
            "reference_values": None,
            "window_values": None,
            "buffer": [],
            "drifted_features": [],
        }
        self.last_drifter_output = None
        self.drifter_output = None
        return self
