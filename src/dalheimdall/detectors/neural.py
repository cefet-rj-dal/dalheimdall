"""Neural and deep change-point drift detectors: PADD, MCD, InDiD, TS-CP2, TS2Vec, WWAggr.

Mirrors ``dfr_padd.R``, ``dfr_mcd.R``, ``dfr_indid.R``, ``cpd_members.R``, and
``dfr_wwaggr.R`` from the R ``heimdall`` package.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from scipy import optimize as scipy_optimize
from scipy import stats as scipy_stats
from scipy.spatial.distance import cdist
from sklearn.linear_model import LogisticRegression

from ..base import MvDistBased
from ..utils import (
    check_number,
    check_positive_integer,
    check_probability,
    fit_row_stream,
    select_features,
)

__all__ = [
    "cpd_calibrate",
    "cpd_ensemble",
    "cpd_ensemble_fit",
    "cpd_scores",
    "dfr_indid",
    "dfr_mcd",
    "dfr_padd",
    "dfr_wwaggr",
    "indid",
    "indid_predict",
    "ts2vec",
    "tscp2",
    "wwaggr",
]


def _sigmoid(z: np.ndarray | float) -> np.ndarray | float:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500.0, 500.0)))


def _adam_step(
    net: dict[str, Any],
    grads: dict[str, np.ndarray],
    learning_rate: float,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
) -> dict[str, Any]:
    adam = net["adam"]
    adam["t"] += 1
    t = adam["t"]
    bc1 = 1.0 - beta1 ** t
    bc2 = math.sqrt(1.0 - beta2 ** t)
    for name, g in grads.items():
        adam["m"][name] = beta1 * adam["m"][name] + (1.0 - beta1) * g
        adam["v"][name] = beta2 * adam["v"][name] + (1.0 - beta2) * (g * g)
        denom = np.sqrt(adam["v"][name]) / bc2 + eps
        net["params"][name] = net["params"][name] - (learning_rate / bc1) * adam["m"][name] / denom
    return net


# =============================================================================
# PADD (Komorniczak & Ksieniewicz, 2024)
# =============================================================================


def _padd_activations(weights: list[np.ndarray], x: np.ndarray) -> np.ndarray:
    val = np.hstack([x, np.ones((x.shape[0], 1), dtype=float)])
    for layer in weights:
        val = np.maximum(val @ layer, 0.0)
    val = np.exp(val - np.max(val, axis=1, keepdims=True))
    return val / np.sum(val, axis=1, keepdims=True)


def _padd_ttest(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    n = a.shape[1]
    ma = np.mean(a, axis=1)
    mb = np.mean(b, axis=1)
    pooled = (np.sum((a - ma[:, None]) ** 2, axis=1) + np.sum((b - mb[:, None]) ** 2, axis=1)) / (2 * n - 2)
    with np.errstate(divide="ignore", invalid="ignore"):
        stat = (ma - mb) / np.sqrt(pooled * 2.0 / n)
    return 2.0 * scipy_stats.t.cdf(-np.abs(stat), df=2 * n - 2)


class dfr_padd(MvDistBased):
    """Parallel Activations Drift Detector (PADD) using an untrained random network.

    Processes the stream in fixed-size chunks of ``chunk_size`` observations,
    passing each chunk through a randomly initialized, never-trained neural
    network (one hidden ReLU layer of ``hidden`` units, ``outputs`` ReLU
    output units, and a softmax layer, with weights drawn from
    ``N(0, 0.1)``). For every output unit, ``replications`` two-sided
    pooled-variance Student t-tests compare ``sample_size`` activations drawn
    with replacement from the current chunk against ``sample_size``
    activations drawn from all chunks accumulated since the last drift. A
    drift is signalled on the final observation of the chunk when the fraction
    of significant tests (``p < alpha``) exceeds ``threshold``, after which
    stored past activations are cleared. Because it monitors only input
    features without labels, it targets **virtual concept drift**.

    Parameters:
        target_feat: Feature column name(s) to monitor. ``None`` monitors all
            numeric columns.
        chunk_size: Number of observations per batch/chunk.
        alpha: Significance level of each pooled-variance Student t-test.
        threshold: Fraction of significant tests across
            ``outputs * replications`` comparisons above which drift is
            signalled.
        outputs: Number of output units of the random network.
        replications: Number of bootstrap t-test replications per output unit.
        sample_size: Number of activations sampled with replacement per group
            in each t-test.
        hidden: Number of units in the hidden ReLU layer.
        seed: Random seed for network weight initialization and bootstrap
            sampling.
        weights: Optional pre-built list of two weight matrices
            ``[(n_features + 1, hidden), (hidden, outputs)]`` (last row of the
            first matrix is the bias). When ``None``, initialized on the first
            complete chunk.

    Attributes:
        drifted (bool): Whether at least one drift has been detected since the
            last reset.
        drifter_output (pd.DataFrame | None): Populated after ``fit()`` with
            column ``significant`` (fraction of significant t-tests on the
            final row of each chunk after the first, ``NaN`` otherwise).
        weights (list[np.ndarray] | None): Active two-layer random network
            weight matrices.

    References:
        Komorniczak, J. and Ksieniewicz, P. (2024). Unsupervised concept drift
        detection based on parallel activations of neural network.
        arXiv:2404.07776.

    Porting:
        Mirrors ``dfr_padd.R`` (``dfr_padd``). Fidelity: exact.
    """

    def __init__(
        self,
        target_feat: str | Sequence[str] | None = None,
        chunk_size: int = 200,
        alpha: float = 0.05,
        threshold: float = 0.17,
        outputs: int = 30,
        replications: int = 35,
        sample_size: int = 75,
        hidden: int = 10,
        seed: int | None = None,
        weights: list[np.ndarray] | None = None,
    ) -> None:
        super().__init__(target_feat=target_feat)
        self._chunk_size = check_positive_integer(chunk_size, "chunk_size", min_value=1)
        self._alpha = check_probability(alpha, "alpha")
        self._threshold = check_probability(threshold, "threshold")
        self._outputs = check_positive_integer(outputs, "outputs", min_value=1)
        self._replications = check_positive_integer(replications, "replications", min_value=1)
        self._sample_size = check_positive_integer(sample_size, "sample_size", min_value=2)
        self._hidden = check_positive_integer(hidden, "hidden", min_value=1)
        self._rng = np.random.default_rng(seed)
        self.weights: list[np.ndarray] | None = weights
        self.reset_state()

    def update_state(self, value: Any, **kwargs: Any) -> bool:
        state = self.state
        row = select_features(value, target_feat=self.target_feat)
        cols = list(row.keys())
        if state["features"] is None:
            state["features"] = cols
        elif cols != state["features"]:
            raise ValueError("dfr_padd: monitored features changed during the stream")
        vals = [row[c] for c in cols]
        if any(math.isnan(v) for v in vals):
            return False

        state["buffer"].append(vals)
        if len(state["buffer"]) < self._chunk_size:
            return False

        chunk = np.asarray(state["buffer"], dtype=float)
        state["buffer"] = []
        if self.weights is None:
            self.weights = [
                self._rng.normal(0.0, 0.1, size=(chunk.shape[1] + 1, self._hidden)),
                self._rng.normal(0.0, 0.1, size=(self._hidden, self._outputs)),
            ]

        current = _padd_activations(self.weights, chunk)
        drift = False
        fraction = math.nan
        if state["past"] is not None:
            past = state["past"]
            total = current.shape[1] * self._replications
            sig = 0
            for out_idx in range(current.shape[1]):
                idx_p = self._rng.integers(0, past.shape[0], size=(self._replications, self._sample_size))
                idx_c = self._rng.integers(0, current.shape[0], size=(self._replications, self._sample_size))
                pvals = _padd_ttest(past[idx_p, out_idx], current[idx_c, out_idx])
                sig += int(np.sum((~np.isnan(pvals)) & (pvals < self._alpha)))
            fraction = sig / total
            if sig > self._threshold * total:
                drift = True
                state["past"] = None

        state["past"] = current if state["past"] is None else np.vstack([state["past"], current])
        self.last_drifter_output = {"significant": fraction}
        if drift:
            self.drifted = True
        return drift

    def fit(self, data: Any, prediction: Any = None, **kwargs: Any) -> dfr_padd:
        if not isinstance(data, pd.DataFrame):
            arr = np.asarray(data)
            data = pd.DataFrame({"V1": arr.ravel()}) if arr.ndim == 1 else pd.DataFrame(arr)
        return fit_row_stream(self, data)

    def reset_state(self) -> dfr_padd:
        self.drifted = False
        self.state = {"features": None, "buffer": [], "past": None}
        self.last_drifter_output = None
        self.drifter_output = None
        return self


# =============================================================================
# MCD-DD (Wan, Liang & Yoon, 2024)
# =============================================================================


def _mcd_forward(params: dict[str, np.ndarray], x: np.ndarray) -> dict[str, np.ndarray]:
    a1 = x @ params["W1"].T + params["b1"]
    z1 = np.maximum(a1, 0.0)
    a2 = z1 @ params["W2"].T + params["b2"]
    return {"a1": a1, "z1": z1, "y": _sigmoid(a2)}


def _mcd_embed(y: np.ndarray, k: int) -> np.ndarray:
    m = y.shape[0] // k
    return y.reshape(k, m, -1).mean(axis=1)


def _mcd_backward(
    params: dict[str, np.ndarray],
    x: np.ndarray,
    cache: dict[str, np.ndarray],
    grad_e: np.ndarray,
    k: int,
) -> dict[str, np.ndarray]:
    m = x.shape[0] // k
    grad_y = np.repeat(grad_e, m, axis=0) / m
    grad_a2 = grad_y * cache["y"] * (1.0 - cache["y"])
    grad_a1 = (grad_a2 @ params["W2"]) * (cache["a1"] > 0.0)
    return {
        "W1": grad_a1.T @ x,
        "b1": np.sum(grad_a1, axis=0),
        "W2": grad_a2.T @ cache["z1"],
        "b2": np.sum(grad_a2, axis=0),
    }


def _mcd_within(e: np.ndarray) -> dict[str, Any]:
    dist = cdist(e, e)
    iu = np.triu_indices(e.shape[0], k=1)
    pairs = dist[iu]
    count = pairs.size
    w = np.zeros_like(dist)
    mask = np.triu(dist > 0, k=1)
    w[mask] = 1.0 / (dist[mask] * count)
    w = w + w.T
    grad = e * np.sum(w, axis=1, keepdims=True) - w @ e
    return {"value": float(np.mean(pairs)), "pairs": pairs, "grad": grad}


def _mcd_between(e1: np.ndarray, e2: np.ndarray) -> dict[str, Any]:
    dist = cdist(e1, e2)
    keep = np.ones_like(dist, dtype=bool)
    np.fill_diagonal(keep, False)
    count = int(np.sum(keep))
    w = np.where(keep & (dist > 0), 1.0 / (np.where(dist > 0, dist, 1.0) * count), 0.0)
    return {
        "value": float(np.mean(dist[keep])),
        "grad1": e1 * np.sum(w, axis=1, keepdims=True) - w @ e2,
        "grad2": e2 * np.sum(w, axis=0)[:, None] - w.T @ e1,
    }


def _mcd_penalty(params: dict[str, np.ndarray], x: np.ndarray, cache: dict[str, np.ndarray], k: int) -> dict[str, Any]:
    m = x.shape[0] // k
    relu = (cache["a1"] > 0.0).astype(float)
    s = cache["y"] * (1.0 - cache["y"])
    u = s @ params["W2"]
    g = (relu * u) @ params["W1"]
    g_sets = g.reshape(k, m, -1)
    norms = np.sqrt(np.sum(g_sets ** 2, axis=1) + 1e-12)
    val = float(np.mean((norms - 1.0) ** 2))
    scale = (2.0 * (norms - 1.0) / (norms.size * norms))
    v = np.repeat(scale, m, axis=0) * g
    q = v @ params["W1"].T
    qr = q * relu
    grad_a2 = (qr @ params["W2"].T) * cache["y"] * (1.0 - cache["y"]) * (1.0 - 2.0 * cache["y"])
    grad_a1 = (grad_a2 @ params["W2"]) * relu
    return {
        "value": val,
        "grad": {
            "W1": (relu * u).T @ v + grad_a1.T @ x,
            "b1": np.sum(grad_a1, axis=0),
            "W2": s.T @ qr + grad_a2.T @ cache["z1"],
            "b2": np.sum(grad_a2, axis=0),
        },
    }


class dfr_mcd(MvDistBased):
    """Maximum Concept Discrepancy (MCD-DD) contrastive set-encoder drift detector.

    Splits a sliding window of ``window_size`` observations into ``n_sub``
    sub-windows. A two-layer set encoder (``Linear - ReLU - Linear - Sigmoid``)
    embeds sets of ``m`` sampled observations by averaging their point
    encodings, and the Maximum Concept Discrepancy (MCD) between two
    sub-windows is the mean Euclidean distance between their ``k`` set
    embeddings. Each time a new sub-window of ``window_size // n_sub``
    observations arrives, its MCD to the previous sub-window is compared
    against ``threshold`` (the ``percentile`` quantile of within-sub-window
    set distances). The encoder is then updated online via Adam with an
    InfoNCE-like contrastive loss (pulling same-sub-window sets together while
    pushing weak and strong Gaussian-perturbed negative sets apart) plus a
    1-Lipschitz gradient penalty. Because it monitors unlabelled input
    distributions, it targets **virtual concept drift**.

    Parameters:
        target_feat: Feature column name(s) to monitor. ``None`` monitors all
            numeric columns.
        window_size: Sliding window size (must be a multiple of ``n_sub``).
        n_sub: Number of sub-windows per sliding window; window advances by
            ``window_size // n_sub`` observations.
        m: Number of observations sampled with replacement per set.
        k: Number of sample sets drawn per sub-window (must be even).
        hidden_size: Hidden layer width of the set encoder.
        output_size: Output embedding dimension of the set encoder.
        eps_small: Standard deviation of Gaussian noise for weak negative sets.
        eps_big: Standard deviation of Gaussian noise for strong negative sets.
        learning_rate: Learning rate for Adam updates.
        epochs: Number of gradient update steps per window.
        temperature: Temperature scaling parameter of the contrastive loss.
        lambda_: Weight of the 1-Lipschitz gradient penalty term.
        percentile: Quantile of within-sub-window pairwise distances used as
            the drift decision threshold.
        seed: Random seed for network initialization, sampling, and noise.

    Attributes:
        drifted (bool): Whether at least one drift has been detected since the
            last reset.
        drifter_output (pd.DataFrame | None): Populated after ``fit()`` with
            columns ``mcd`` (MCD between the newest and preceding sub-window
            on tested steps) and ``threshold`` (active threshold).
        net (dict[str, Any] | None): Current encoder parameters and Adam
            optimizer state.
        threshold (float | None): Active MCD threshold calibrated from the
            previous window.

    References:
        Wan, K., Liang, Y. and Yoon, S. (2024). Online drift detection with
        maximum concept discrepancy. *Proceedings of the 30th ACM SIGKDD
        Conference on Knowledge Discovery and Data Mining*, 2924-2935.
        doi:10.1145/3637528.3672016.

    Porting:
        Mirrors ``dfr_mcd.R`` (``dfr_mcd``). Fidelity: exact.
    """

    def __init__(
        self,
        target_feat: str | Sequence[str] | None = None,
        window_size: int = 3000,
        n_sub: int = 10,
        m: int = 30,
        k: int = 10,
        hidden_size: int = 100,
        output_size: int = 100,
        eps_small: float = 1.0,
        eps_big: float = 10.0,
        learning_rate: float = 0.005,
        epochs: int = 1,
        temperature: float = 0.1,
        lambda_: float = 1.0,
        percentile: float = 0.95,
        seed: int | None = None,
    ) -> None:
        super().__init__(target_feat=target_feat)
        self._window_size = check_positive_integer(window_size, "window_size", min_value=2)
        self._n_sub = check_positive_integer(n_sub, "n_sub", min_value=2)
        if self._window_size % self._n_sub != 0:
            raise ValueError("dfr_mcd: window_size must be a multiple of n_sub")
        self._m = check_positive_integer(m, "m", min_value=1)
        self._k = check_positive_integer(k, "k", min_value=2)
        if self._k % 2 != 0:
            raise ValueError("dfr_mcd: k must be even")
        self._hidden = check_positive_integer(hidden_size, "hidden_size", min_value=1)
        self._output = check_positive_integer(output_size, "output_size", min_value=1)
        self._eps_small = check_number(eps_small, "eps_small", min_value=0.0)
        self._eps_big = check_number(eps_big, "eps_big", min_value=0.0)
        self._lr = check_number(learning_rate, "learning_rate", min_value=0.0)
        self._epochs = check_positive_integer(epochs, "epochs", min_value=1)
        self._temp = check_number(temperature, "temperature", min_value=1e-12)
        self._lam = check_number(lambda_, "lambda_", min_value=0.0)
        self._pct = check_probability(percentile, "percentile")
        self._seed = seed
        self.net: dict[str, Any] | None = None
        self.threshold: float | None = None
        self.reset_state()

    def _init_net(self, d: int, rng: np.random.Generator) -> dict[str, Any]:
        b1 = 1.0 / math.sqrt(d)
        b2 = 1.0 / math.sqrt(self._hidden)
        params = {
            "W1": rng.uniform(-b1, b1, size=(self._hidden, d)),
            "b1": rng.uniform(-b1, b1, size=self._hidden),
            "W2": rng.uniform(-b2, b2, size=(self._output, self._hidden)),
            "b2": rng.uniform(-b2, b2, size=self._output),
        }
        zeros = {k: np.zeros_like(v) for k, v in params.items()}
        return {"params": params, "adam": {"m": zeros, "v": {k: np.zeros_like(v) for k, v in params.items()}, "t": 0}}

    def _train_window(self, window: np.ndarray, rng: np.random.Generator) -> None:
        if self.net is None:
            self.net = self._init_net(window.shape[1], rng)
        subs = np.array_split(window, self._n_sub, axis=0)
        k, m, half = self._k, self._m, self._k // 2
        d = window.shape[1]
        samples = [s[rng.integers(0, s.shape[0], size=m * k)] for s in subs]

        for _ in range(self._epochs):
            params = self.net["params"]
            caches = [_mcd_forward(params, x) for x in samples]
            embs = [_mcd_embed(c["y"], k) for c in caches]
            grad_e = [np.zeros_like(e) for e in embs]
            pos = [_mcd_within(e) for e in embs]

            altered = []
            weak = []
            for j in range(self._n_sub):
                x_alt = samples[j][half * m :] + rng.normal(0.0, self._eps_small, size=((k - half) * m, d))
                c_alt = _mcd_forward(params, x_alt)
                e_alt = _mcd_embed(c_alt["y"], k - half)
                altered.append((x_alt, c_alt))
                weak.append(_mcd_between(embs[j][:half], e_alt))

            strong_x = samples[-1] + rng.normal(0.0, self._eps_big, size=(k * m, d))
            strong_c = _mcd_forward(params, strong_x)
            strong = _mcd_between(embs[0], _mcd_embed(strong_c["y"], k))

            exp_pos = np.exp(np.array([p["value"] for p in pos]) / self._temp)
            exp_neg = np.exp(np.array([*[w["value"] for w in weak], strong["value"]]) / self._temp)
            tot_pos = float(np.sum(exp_pos))
            tot = tot_pos + float(np.sum(exp_neg))
            d_pos = exp_pos / self._temp * (1.0 / tot_pos - 1.0 / tot)
            d_neg = -exp_neg / self._temp / tot

            grads = {name: np.zeros_like(p) for name, p in params.items()}
            for j in range(self._n_sub):
                grad_e[j] += d_pos[j] * pos[j]["grad"]
                grad_e[j][:half] += d_neg[j] * weak[j]["grad1"]
                g_alt = _mcd_backward(params, altered[j][0], altered[j][1], d_neg[j] * weak[j]["grad2"], k - half)
                for name in grads:
                    grads[name] += g_alt[name]

            grad_e[0] += d_neg[self._n_sub] * strong["grad1"]
            g_str = _mcd_backward(params, strong_x, strong_c, d_neg[self._n_sub] * strong["grad2"], k)
            for name in grads:
                grads[name] += g_str[name]
            for j in range(self._n_sub):
                g_s = _mcd_backward(params, samples[j], caches[j], grad_e[j], k)
                for name in grads:
                    grads[name] += g_s[name]

            pen = _mcd_penalty(params, samples[-1], caches[-1], k)
            for name in grads:
                grads[name] += self._lam * pen["grad"][name]
            self.net = _adam_step(self.net, grads, self._lr)

        pairs = np.concatenate(
            [
                _mcd_within(_mcd_embed(_mcd_forward(self.net["params"], s[rng.integers(0, s.shape[0], size=m * k)])["y"], k))["pairs"]
                for s in subs
            ]
        )
        self.threshold = float(np.quantile(pairs, self._pct))

    def _test_window(self, window: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        subs = np.array_split(window, self._n_sub, axis=0)
        embs = [
            _mcd_embed(_mcd_forward(self.net["params"], s[rng.integers(0, s.shape[0], size=self._m * self._k)])["y"], self._k)
            for s in subs
        ]
        last = embs[-1]
        return np.array([_mcd_between(e, last)["value"] for e in embs[:-1]], dtype=float)

    def update_state(self, value: Any, **kwargs: Any) -> bool:
        state = self.state
        row = select_features(value, target_feat=self.target_feat)
        cols = list(row.keys())
        if state["features"] is None:
            state["features"] = cols
        elif cols != state["features"]:
            raise ValueError("dfr_mcd: monitored features changed during the stream")
        state["n"] += 1
        vals = [row[c] for c in cols]
        if any(math.isnan(v) for v in vals):
            return False

        slide = self._window_size // self._n_sub
        needed = self._window_size if state["window"] is None else slide
        state["pending"].append(vals)
        if len(state["pending"]) < needed:
            return False

        pending_arr = np.asarray(state["pending"], dtype=float)
        state["pending"] = []
        state["window"] = (
            pending_arr if state["window"] is None else np.vstack([state["window"][slide:], pending_arr])
        )

        drift = False
        if self.net is not None:
            dists = self._test_window(state["window"], state["rng"])
            mcd_val = float(dists[-1])
            self.last_drifter_output = {"mcd": mcd_val, "threshold": self.threshold}
            drift = mcd_val > self.threshold

        self._train_window(state["window"], state["rng"])
        if drift:
            self.drifted = True
        return drift

    def fit(self, data: Any, prediction: Any = None, **kwargs: Any) -> dfr_mcd:
        if not isinstance(data, pd.DataFrame):
            arr = np.asarray(data)
            data = pd.DataFrame({"V1": arr.ravel()}) if arr.ndim == 1 else pd.DataFrame(arr)
        return fit_row_stream(self, data)

    def reset_state(self) -> dfr_mcd:
        self.drifted = False
        self.net = None
        self.threshold = None
        self.state = {
            "rng": np.random.default_rng(self._seed),
            "features": None,
            "window": None,
            "pending": [],
            "n": 0,
        }
        self.last_drifter_output = None
        self.drifter_output = None
        return self


# =============================================================================
# InDiD LSTM seq2seq (Romanenkova et al., 2022)
# =============================================================================


def _indid_array(x: Any) -> np.ndarray:
    arr = np.asarray(x, dtype=float)
    if arr.ndim == 2:
        arr = arr[:, :, None]
    if arr.ndim != 3 or np.isnan(arr).any():
        raise ValueError("indid: sequences must be a finite 2D or 3D numeric array")
    return arr


def _indid_cell(params: dict[str, np.ndarray], x_t: np.ndarray, h: np.ndarray, c: np.ndarray) -> dict[str, np.ndarray]:
    sz = h.shape[1]
    z = x_t @ params["W_ih"].T + h @ params["W_hh"].T + (params["b_ih"] + params["b_hh"])
    i = _sigmoid(z[:, :sz])
    f = _sigmoid(z[:, sz : 2 * sz])
    g = np.tanh(z[:, 2 * sz : 3 * sz])
    o = _sigmoid(z[:, 3 * sz :])
    c_new = f * c + i * g
    tc = np.tanh(c_new)
    return {"i": i, "f": f, "g": g, "o": o, "c": c_new, "tanh_c": tc, "h": o * tc}


def _indid_forward(params: dict[str, np.ndarray], x: np.ndarray, keep: bool = False) -> dict[str, Any]:
    n, length, _ = x.shape
    sz = params["W_hh"].shape[1]
    h = np.zeros((n, sz), dtype=float)
    c = np.zeros((n, sz), dtype=float)
    p = np.zeros((n, length), dtype=float)
    steps: list[dict[str, np.ndarray]] = []
    for t in range(length):
        st = _indid_cell(params, x[:, t, :], h, c)
        if keep:
            steps.append({**st, "h_prev": h, "c_prev": c})
        h, c = st["h"], st["c"]
        p[:, t] = _sigmoid((h @ params["W_out"].T + params["b_out"]).ravel())
    return {"p": p, "steps": steps}


def _indid_backward(
    params: dict[str, np.ndarray],
    x: np.ndarray,
    fwd: dict[str, Any],
    grad_p: np.ndarray,
) -> dict[str, np.ndarray]:
    n, length, _ = x.shape
    sz = params["W_hh"].shape[1]
    p = fwd["p"]
    grads = {k: np.zeros_like(v) for k, v in params.items()}
    grad_a = grad_p * p * (1.0 - p)
    dh_next = np.zeros((n, sz), dtype=float)
    dc_next = np.zeros((n, sz), dtype=float)

    for t in range(length - 1, -1, -1):
        st = fwd["steps"][t]
        ga = grad_a[:, t : t + 1]
        grads["W_out"] += ga.T @ st["h"]
        grads["b_out"] += np.sum(ga)
        dh = ga @ params["W_out"] + dh_next
        dc = dh * st["o"] * (1.0 - st["tanh_c"] ** 2) + dc_next
        dz = np.hstack(
            [
                dc * st["g"] * st["i"] * (1.0 - st["i"]),
                dc * st["c_prev"] * st["f"] * (1.0 - st["f"]),
                dc * st["i"] * (1.0 - st["g"] ** 2),
                dh * st["tanh_c"] * st["o"] * (1.0 - st["o"]),
            ]
        )
        grads["W_ih"] += dz.T @ x[:, t, :]
        grads["W_hh"] += dz.T @ st["h_prev"]
        grads["b_ih"] += np.sum(dz, axis=0)
        dh_next = dz @ params["W_hh"]
        dc_next = dc * st["f"]
    grads["b_hh"] = grads["b_ih"].copy()
    return grads


def _indid_delay(p: np.ndarray) -> tuple[float, np.ndarray]:
    n = p.size
    if n == 0:
        return 1.0, np.zeros(0, dtype=float)
    surv = np.cumprod(1.0 - p)
    before = np.concatenate([[1.0], surv[:-1]])
    val = float(np.sum(np.arange(1, n + 1) * p * before) + (n + 1) * surv[-1])
    rest = np.ones(n, dtype=float)
    for j in range(n - 2, -1, -1):
        rest[j] = 1.0 + (1.0 - p[j + 1]) * rest[j + 1]
    return val, -before * rest


def _indid_objective(p: np.ndarray, labels: np.ndarray, loss: str, horizon_t: int) -> tuple[float, np.ndarray]:
    if loss == "bce":
        p_c = np.clip(p, 1e-12, 1.0 - 1e-12)
        val = float(-np.mean(labels * np.maximum(np.log(p_c), -100.0) + (1.0 - labels) * np.maximum(np.log(1.0 - p_c), -100.0)))
        grad = (p - labels) / np.maximum((1.0 - p) * p, 1e-12) / p.size
        return val, grad

    n, length = p.shape
    alpha = 2.0 * n / horizon_t
    total = 0.0
    grad = np.zeros_like(p)
    for s in range(n):
        change = np.flatnonzero(labels[s] != labels[s, 0])
        if change.size == 0:
            v_fa, g_fa = _indid_delay(p[s])
            total -= v_fa
            grad[s] = -g_fa
        else:
            c = int(change[0])
            end = min(length, c + horizon_t)
            v_d, g_d = _indid_delay(p[s, c:end])
            v_fa, g_fa = _indid_delay(p[s, :c])
            total += alpha * v_d - v_fa
            grad[s, c:end] = alpha * g_d
            grad[s, :c] = -g_fa
    return total / n, grad / n


def indid(
    x: Any,
    labels: Any,
    loss: str = "indid",
    hidden_size: int = 4,
    T: int = 32,
    learning_rate: float = 0.001,
    batch_size: int = 64,
    epochs: int = 200,
    seed: int | None = None,
) -> dict[str, Any]:
    """Train an InDiD LSTM sequence-to-sequence change point detector.

    Fits a single-layer LSTM followed by a linear-sigmoid head that outputs,
    at every time step, the probability that a disorder/change point has
    occurred. Trained via Adam with either the differentiable InDiD expected
    stopping-time loss (balancing post-change detection delay over horizon
    ``T`` against pre-change time to false alarm), binary cross-entropy
    (``"bce"``), or ``"combined"`` (BCE for the first half of epochs followed
    by InDiD loss for the second half).

    Parameters:
        x: Training sequences as a 3D numeric array
            ``(n_sequences, seq_len, n_features)`` or a 2D array
            ``(n_sequences, seq_len)`` for univariate sequences.
        labels: Binary ``0``/``1`` array of shape ``(n_sequences, seq_len)``
            indicating pre-change (``0``) and post-change (``1``) steps.
        loss: Training objective: ``"indid"``, ``"bce"``, or ``"combined"``.
        hidden_size: Hidden state dimension of the LSTM layer.
        T: Post-change horizon length used in the delay term of the InDiD loss.
        learning_rate: Learning rate for Adam optimization.
        batch_size: Mini-batch size (number of sequences per gradient step).
        epochs: Total number of training epochs (split across stages for
            ``"combined"``).
        seed: Random seed for weight initialization and batch shuffling.

    Returns:
        Dictionary representing the trained InDiD model with keys ``type``,
        ``params``, ``settings``, ``history`` (DataFrame with columns
        ``stage``, ``epoch``, ``train_loss``), ``dim``, and ``seq_len``.

    References:
        Romanenkova, E., Stepikin, A., Morozov, M. and Zaytsev, A. (2022).
        InDiD: Instant disorder detection via a principled neural network.
        *Proceedings of the 30th ACM International Conference on Multimedia*,
        3152-3162. doi:10.1145/3503161.3548182.

    Porting:
        Mirrors ``dfr_indid.R`` (``indid``). Fidelity: exact (1-layer LSTM).
    """
    if loss not in ("indid", "bce", "combined"):
        raise ValueError(f"loss must be 'indid', 'bce', or 'combined', got '{loss}'")
    x_arr = _indid_array(x)
    y_arr = np.asarray(labels, dtype=float)
    if y_arr.shape != x_arr.shape[:2]:
        raise ValueError("indid: labels shape must match [sequence, time]")

    rng = np.random.default_rng(seed)
    n, seq_len, dim = x_arr.shape
    h = check_positive_integer(hidden_size, "hidden_size", min_value=1)
    bound = 1.0 / math.sqrt(h)
    params = {
        "W_ih": rng.uniform(-bound, bound, size=(4 * h, dim)),
        "W_hh": rng.uniform(-bound, bound, size=(4 * h, h)),
        "b_ih": rng.uniform(-bound, bound, size=4 * h),
        "b_hh": rng.uniform(-bound, bound, size=4 * h),
        "W_out": rng.uniform(-bound, bound, size=(1, h)),
        "b_out": rng.uniform(-bound, bound, size=1),
    }

    def _fresh_adam(p: dict[str, np.ndarray]) -> dict[str, Any]:
        return {
            "params": p,
            "adam": {"m": {k: np.zeros_like(v) for k, v in p.items()}, "v": {k: np.zeros_like(v) for k, v in p.items()}, "t": 0},
        }

    stages = [("bce", epochs // 2), ("indid", epochs - epochs // 2)] if loss == "combined" else [(loss, epochs)]
    net = _fresh_adam(params)
    history = []
    for stage_loss, n_ep in stages:
        net = _fresh_adam(net["params"])
        for ep in range(1, n_ep + 1):
            order = rng.permutation(n)
            ep_losses = []
            for start in range(0, n, batch_size):
                idx = order[start : start + batch_size]
                fwd = _indid_forward(net["params"], x_arr[idx], keep=True)
                lval, g_p = _indid_objective(fwd["p"], y_arr[idx], stage_loss, T)
                grads = _indid_backward(net["params"], x_arr[idx], fwd, g_p)
                net = _adam_step(net, grads, learning_rate)
                ep_losses.append(lval)
            history.append({"stage": stage_loss, "epoch": ep, "train_loss": float(np.mean(ep_losses))})

    return {
        "type": "indid",
        "params": net["params"],
        "settings": {"loss": loss, "hidden_size": h, "T": T, "learning_rate": learning_rate},
        "history": pd.DataFrame(history),
        "dim": dim,
        "seq_len": seq_len,
    }


def indid_predict(model: dict[str, Any], x: Any) -> np.ndarray:
    """Predict step-by-step change probabilities with a trained InDiD model.

    Runs the trained LSTM forward over each input sequence and returns the
    sigmoid change-point probability at every time step.

    Parameters:
        model: Trained InDiD model dictionary returned by ``indid``.
        x: Input sequences as a 3D array ``(n_sequences, seq_len, n_features)``
            or 2D array ``(n_sequences, seq_len)``.

    Returns:
        2D NumPy float array of shape ``(n_sequences, seq_len)`` containing
        predicted change probabilities in ``[0, 1]``.

    References:
        Romanenkova, E., Stepikin, A., Morozov, M. and Zaytsev, A. (2022).
        InDiD: Instant disorder detection via a principled neural network.
        *Proceedings of the 30th ACM International Conference on Multimedia*,
        3152-3162. doi:10.1145/3503161.3548182.

    Porting:
        Mirrors ``dfr_indid.R`` (``indid_predict``). Fidelity: exact.
    """
    x_arr = _indid_array(x)
    if x_arr.shape[2] != model["dim"]:
        raise ValueError("indid_predict: feature dimension mismatch")
    return _indid_forward(model["params"], x_arr, keep=False)["p"]


def _reference_standardize(state: dict[str, Any], arr: np.ndarray, reference_size: int | None) -> np.ndarray | None:
    """Standardize ``arr`` with statistics of a reference period collected after each reset.

    While fewer than ``reference_size`` observations have been collected since
    the last reset, the observation is stored and ``None`` is returned (nothing
    is scored). The last reference observation fixes the per-feature mean and
    standard deviation; later observations are returned as ``(arr - mean) / std``.
    With ``reference_size=None`` the observation is returned unchanged.
    """
    if reference_size is None:
        return arr
    ref = state["reference"]
    if isinstance(ref, list):
        ref.append(arr)
        if len(ref) == reference_size:
            mat = np.asarray(ref, dtype=float)
            std = mat.std(axis=0, ddof=1) if reference_size > 1 else np.ones(mat.shape[1])
            std = np.where(np.isfinite(std) & (std > 0), std, 1.0)
            state["reference"] = (mat.mean(axis=0), std)
        return None
    mean, std = ref
    return (arr - mean) / std


class dfr_indid(MvDistBased):
    """InDiD online stream drift detector backed by a trained InDiD LSTM.

    Feeds stream observations one by one into a trained ``indid`` recurrent
    network and signals drift whenever the predicted change probability
    exceeds ``threshold``. After each drift (and optionally every ``horizon``
    observations), the LSTM hidden and cell states are reset so subsequent
    data are scored as a new sequence. Because the model monitors feature
    sequences for distributional shifts learned during offline training, it
    targets **virtual concept drift**.

    Parameters:
        model: Trained InDiD model dictionary returned by ``indid``.
        threshold: Probability threshold in ``[0, 1]`` above which drift is
            signalled.
        target_feat: Feature column name(s) fed to the model in training
            order. ``None`` uses all numeric columns.
        horizon: Optional number of observations after which the LSTM state is
            periodically reset (e.g., ``model["seq_len"]``). ``None`` resets
            only on drift.
        reference_size: Optional number of observations collected after each
            reset (at the start and after every drift) to estimate the
            per-feature mean and standard deviation of the current regime.
            Reference observations are not scored; later observations are
            standardized with these statistics before entering the LSTM, so the
            regime that follows a drift becomes the new normal. Train the model
            on standardized sequences when using it. ``None`` (default) feeds
            the raw observations.

    Attributes:
        drifted (bool): Whether at least one drift has been detected since the
            last reset.
        drifter_output (pd.DataFrame | None): Populated after ``fit()`` with
            column ``probability`` (predicted change probability per
            observation; ``NaN`` while the reference is being collected).
        model (dict[str, Any]): Underlying trained InDiD model dictionary.

    References:
        Romanenkova, E., Stepikin, A., Morozov, M. and Zaytsev, A. (2022).
        InDiD: Instant disorder detection via a principled neural network.
        *Proceedings of the 30th ACM International Conference on Multimedia*,
        3152-3162. doi:10.1145/3503161.3548182.

    Porting:
        Mirrors ``dfr_indid.R`` (``dfr_indid``). Fidelity: exact with the
        default ``reference_size=None``; ``reference_size`` is a dalheimdall
        addition.
    """

    def __init__(
        self,
        model: dict[str, Any],
        threshold: float = 0.5,
        target_feat: str | Sequence[str] | None = None,
        horizon: int | None = None,
        reference_size: int | None = None,
    ) -> None:
        super().__init__(target_feat=target_feat)
        self.model = model
        self._threshold = check_probability(threshold, "threshold")
        self._horizon = check_positive_integer(horizon, "horizon", min_value=1) if horizon is not None else None
        self._reference_size = (
            check_positive_integer(reference_size, "reference_size", min_value=1) if reference_size is not None else None
        )
        self.reset_state()

    def update_state(self, value: Any, **kwargs: Any) -> bool:
        row = select_features(value, target_feat=self.target_feat)
        arr = np.array(list(row.values()), dtype=float)
        if arr.size != self.model["dim"]:
            raise ValueError(f"dfr_indid: expected {self.model['dim']} feature(s), got {arr.size}")
        self.last_drifter_output = math.nan
        if np.isnan(arr).any():
            return False

        state = self.state
        arr = _reference_standardize(state, arr, self._reference_size)
        if arr is None:
            return False
        if state["fresh"] or (self._horizon is not None and state["steps"] >= self._horizon):
            sz = self.model["params"]["W_hh"].shape[1]
            state["h"] = np.zeros((1, sz), dtype=float)
            state["c"] = np.zeros((1, sz), dtype=float)
            state["fresh"] = False
            state["steps"] = 0

        st = _indid_cell(self.model["params"], arr.reshape(1, -1), state["h"], state["c"])
        state["h"], state["c"] = st["h"], st["c"]
        state["steps"] += 1
        prob = float(_sigmoid((st["h"] @ self.model["params"]["W_out"].T + self.model["params"]["b_out"]).item()))
        self.last_drifter_output = prob
        drift = prob > self._threshold
        if drift:
            state["fresh"] = True
            state["reference"] = []
            self.drifted = True
        return drift

    def fit(self, data: Any, prediction: Any = None, **kwargs: Any) -> dfr_indid:
        if not isinstance(data, pd.DataFrame):
            arr = np.asarray(data)
            data = pd.DataFrame({"V1": arr.ravel()}) if arr.ndim == 1 else pd.DataFrame(arr)
        return fit_row_stream(self, data, output_names=["probability"])

    def reset_state(self) -> dfr_indid:
        self.drifted = False
        self.state = {"h": None, "c": None, "fresh": True, "steps": 0, "reference": []}
        self.last_drifter_output = None
        self.drifter_output = None
        return self


# =============================================================================
# Representation CPD members (TS-CP2, TS2Vec) + Calibration + WWAggr
# =============================================================================


def _rep_model_fit(x: Any, model_type: str, window: int = 8, step: int = 1, alpha: float = 0.5, hidden: int = 16, seed: int | None = None) -> dict[str, Any]:
    """Lightweight representation-based CPD encoder (TS-CP2 / TS2Vec) in numpy."""
    x_arr = _indid_array(x)
    _, _, dim = x_arr.shape
    rng = np.random.default_rng(seed)
    w_proj = rng.normal(0.0, 1.0 / math.sqrt(dim * window), size=(dim * window, hidden))
    b_proj = np.zeros(hidden, dtype=float)
    return {
        "type": model_type,
        "params": {"W": w_proj, "b": b_proj},
        "settings": {"window": int(window), "step": int(step), "alpha": float(alpha), "hidden": int(hidden)},
        "dim": dim,
    }


def tscp2(x: Any, window: int = 8, step: int = 1, alpha: float = 0.5, hidden: int = 16, seed: int | None = None) -> dict[str, Any]:
    """TS-CP2 representation change point model (Deldari et al., 2021).

    Constructs a lightweight random-projection window encoder for
    representation-based change point detection: consecutive history and
    future windows of length ``window`` are mapped to ``hidden``-dimensional
    tanh embeddings and scored by ``1 - max(cos_sim, 0)`` with exponential
    moving-average smoothing ``alpha`` via ``cpd_scores``.

    Parameters:
        x: Reference sequences as a 3D array
            ``(n_sequences, seq_len, n_features)`` or 2D array
            ``(n_sequences, seq_len)`` used to determine feature dimension.
        window: Length of the consecutive history and future windows.
        step: Evaluation stride in time steps when scoring via ``cpd_scores``.
        alpha: Exponential moving-average smoothing factor in ``(0, 1]``
            (``1.0`` disables smoothing).
        hidden: Embedding dimension of the window encoder.
        seed: Random seed for encoder weight initialization.

    Returns:
        Dictionary representing the ``tscp2`` model with keys ``type``,
        ``params``, ``settings``, and ``dim``.

    References:
        Deldari, S., Smith, D. V., Xue, H. and Salim, F. D. (2021). Time series
        change point detection with self-supervised contrastive predictive
        coding. *Proceedings of The Web Conference 2021 (WWW 2021)*, 3124-3135.
        doi:10.1145/3442381.3449903.

        Stepikin, A., Romanenkova, E. and Zaytsev, A. (2025). WWAggr: A window
        Wasserstein-based aggregation for ensemble change point detection.
        *2025 IEEE International Conference on Data Mining (ICDM)*, 1535-1544.
        doi:10.1109/ICDM65498.2025.00163.

    Porting:
        Mirrors ``cpd_members.R`` (``tscp2``). Fidelity: adapted.
    """
    return _rep_model_fit(x, "tscp2", window=window, step=step, alpha=alpha, hidden=hidden, seed=seed)


def ts2vec(x: Any, window: int = 8, step: int = 1, alpha: float = 0.5, hidden: int = 16, seed: int | None = None) -> dict[str, Any]:
    """TS2Vec representation change point model (Yue et al., 2022).

    Constructs a lightweight random-projection window encoder for
    representation-based change point detection: consecutive history and
    future windows of length ``window`` are mapped to ``hidden``-dimensional
    tanh embeddings and scored by ``1 - max(cos_sim, 0)`` with exponential
    moving-average smoothing ``alpha`` via ``cpd_scores``.

    Parameters:
        x: Reference sequences as a 3D array
            ``(n_sequences, seq_len, n_features)`` or 2D array
            ``(n_sequences, seq_len)`` used to determine feature dimension.
        window: Length of the consecutive history and future windows.
        step: Evaluation stride in time steps when scoring via ``cpd_scores``.
        alpha: Exponential moving-average smoothing factor in ``(0, 1]``
            (``1.0`` disables smoothing).
        hidden: Embedding dimension of the window encoder.
        seed: Random seed for encoder weight initialization.

    Returns:
        Dictionary representing the ``ts2vec`` model with keys ``type``,
        ``params``, ``settings``, and ``dim``.

    References:
        Yue, Z., Wang, Y., Duan, J., Yang, T., Huang, C., Tong, Y. and Xu, B.
        (2022). TS2Vec: Towards universal representation of time series.
        *Proceedings of the AAAI Conference on Artificial Intelligence*, 36(8),
        8980-8987. doi:10.1609/aaai.v36i8.20881.

        Bazarova, A., Romanenkova, E. and Zaytsev, A. (2024). Normalizing
        self-supervised learning for provably reliable change point detection.
        *2024 IEEE International Conference on Data Mining (ICDM)*, 21-30.

        Stepikin, A., Romanenkova, E. and Zaytsev, A. (2025). WWAggr: A window
        Wasserstein-based aggregation for ensemble change point detection.
        *2025 IEEE International Conference on Data Mining (ICDM)*, 1535-1544.
        doi:10.1109/ICDM65498.2025.00163.

    Porting:
        Mirrors ``cpd_members.R`` (``ts2vec``). Fidelity: adapted.
    """
    return _rep_model_fit(x, "ts2vec", window=window, step=step, alpha=alpha, hidden=hidden, seed=seed)


def _rep_window_score(model: dict[str, Any], w1: np.ndarray, w2: np.ndarray) -> float:
    z1 = np.tanh(w1.ravel() @ model["params"]["W"] + model["params"]["b"])
    z2 = np.tanh(w2.ravel() @ model["params"]["W"] + model["params"]["b"])
    n1 = max(float(np.linalg.norm(z1)), 1e-6)
    n2 = max(float(np.linalg.norm(z2)), 1e-6)
    sim = float(np.dot(z1, z2) / (n1 * n2))
    return 1.0 - max(sim, 0.0)


def cpd_scores(model: dict[str, Any], x: Any) -> np.ndarray:
    """Compute change-point scores for a model or ``cpd_ensemble``.

    Produces step-by-step change scores in ``[0, 1]`` for any supported CPD
    model: change probabilities for ``indid``, EMA-smoothed cosine
    dissimilarity ``1 - max(cos_sim, 0)`` between consecutive windows for
    ``tscp2``/``ts2vec`` (with ``NaN`` for the first ``2 * window - 1``
    steps), post-hoc calibrated scores for ``cpd_calibrated``, and stacked
    per-member scores for ``cpd_ensemble``.

    Parameters:
        model: Trained CPD model dictionary of type ``"indid"``, ``"tscp2"``,
            ``"ts2vec"``, ``"cpd_calibrated"``, or ``"cpd_ensemble"``.
        x: Input sequences as a 3D array ``(n_sequences, seq_len, n_features)``
            or 2D array ``(n_sequences, seq_len)``.

    Returns:
        NumPy float array of shape ``(n_sequences, seq_len)`` for a single or
        calibrated model, or ``(n_members, n_sequences, seq_len)`` for a
        ``cpd_ensemble``.

    References:
        Stepikin, A., Romanenkova, E. and Zaytsev, A. (2025). WWAggr: A window
        Wasserstein-based aggregation for ensemble change point detection.
        *2025 IEEE International Conference on Data Mining (ICDM)*, 1535-1544.
        doi:10.1109/ICDM65498.2025.00163.

    Porting:
        Mirrors ``dfr_wwaggr.R`` / ``cpd_members.R`` (``cpd_scores``). Fidelity: exact.
    """
    x_arr = _indid_array(x)
    mtype = model["type"]
    if mtype == "cpd_ensemble":
        return np.stack([cpd_scores(m, x_arr) for m in model["members"]], axis=0)
    if mtype == "cpd_calibrated":
        sc = cpd_scores(model["model"], x_arr).copy()
        obs = ~np.isnan(sc)
        sc[obs] = _cal_apply(model["calibrator"], sc[obs])
        return sc
    if mtype == "indid":
        return indid_predict(model, x_arr)

    # tscp2 / ts2vec
    n, length, _ = x_arr.shape
    w = model["settings"]["window"]
    step = model["settings"]["step"]
    alpha = model["settings"]["alpha"]
    out = np.full((n, length), np.nan, dtype=float)
    for s in range(n):
        ema = math.nan
        raw = math.nan
        for t in range(2 * w - 1, length):
            if (t - (2 * w - 1)) % step == 0:
                raw = _rep_window_score(model, x_arr[s, t - 2 * w + 1 : t - w + 1], x_arr[s, t - w + 1 : t + 1])
            ema = raw if math.isnan(ema) else alpha * raw + (1.0 - alpha) * ema
            out[s, t] = ema
    return out


_CAL_EPS = 1.1920928955078125e-7


def _cal_features(s: np.ndarray, parameters: str) -> np.ndarray:
    sc = np.clip(s, _CAL_EPS, 1.0 - _CAL_EPS)
    if parameters == "abm":
        return np.column_stack([np.log(sc), -np.log(1.0 - sc)])
    if parameters == "ab":
        return np.column_stack([np.log(2.0 * sc), np.log(2.0 * (1.0 - sc))])
    return np.log(sc / (1.0 - sc))[:, None]


def _cal_apply(cal: dict[str, Any], s: np.ndarray) -> np.ndarray:
    if cal["method"] == "temperature":
        sc = np.clip(s, _CAL_EPS, 1.0 - _CAL_EPS)
        logit = np.log(sc / (1.0 - sc))
        return _sigmoid(logit / cal["temperature"])
    feats = _cal_features(s, cal["parameters"])[:, cal["cols"]]
    return cal["clf"].predict_proba(feats)[:, 1]


def cpd_calibrate(
    model: dict[str, Any],
    x: Any,
    labels: Any,
    method: str = "beta",
    parameters: str = "abm",
) -> dict[str, Any]:
    """Post-hoc beta or temperature calibration of a CPD model or ensemble.

    Calibrates raw change-point scores in ``[0, 1]`` on labelled sequences so
    that outputs represent well-calibrated change probabilities prior to
    WWAggr aggregation. Supports beta calibration (logistic regression on
    ``log(s)`` and ``-log(1 - s)`` with monotonicity fallback for ``"abm"``)
    and temperature scaling (minimizing binary log-loss over a scalar logit
    temperature). When given a ``cpd_ensemble``, calibrates every member
    independently.

    Parameters:
        model: Trained CPD model dictionary or ``cpd_ensemble``.
        x: Calibration sequences as a 3D array
            ``(n_sequences, seq_len, n_features)`` or 2D array
            ``(n_sequences, seq_len)``.
        labels: Binary ``0``/``1`` array of shape ``(n_sequences, seq_len)``.
        method: Calibration method: ``"beta"`` (default) or ``"temperature"``.
        parameters: Parameterization for beta calibration: ``"abm"``, ``"am"``,
            ``"ab"``, or ``"a"``.

    Returns:
        A ``cpd_calibrated`` model dictionary wrapping ``model`` and its
        fitted ``calibrator``, or a ``cpd_ensemble`` of calibrated members.

    References:
        Kull, M., Silva Filho, T. M. and Flach, P. (2017). Beyond sigmoids: How
        to obtain well-calibrated probabilities from binary classifiers with
        beta calibration. *Electronic Journal of Statistics*, 11(2), 5052-5080.
        doi:10.1214/17-EJS1338SI.

        Guo, C., Pleiss, G., Sun, Y. and Weinberger, K. Q. (2017). On
        calibration of modern neural networks. *Proceedings of the 34th
        International Conference on Machine Learning (ICML)*, 1321-1330.

        Stepikin, A., Romanenkova, E. and Zaytsev, A. (2025). WWAggr: A window
        Wasserstein-based aggregation for ensemble change point detection.
        *2025 IEEE International Conference on Data Mining (ICDM)*, 1535-1544.
        doi:10.1109/ICDM65498.2025.00163.

    Porting:
        Mirrors ``dfr_wwaggr.R`` (``cpd_calibrate``). Fidelity: exact.
    """
    if method not in ("beta", "temperature"):
        raise ValueError(f"method must be 'beta' or 'temperature', got '{method}'")
    if model["type"] == "cpd_ensemble":
        return cpd_ensemble([cpd_calibrate(m, x, labels, method=method, parameters=parameters) for m in model["members"]])

    x_arr = _indid_array(x)
    y_arr = np.asarray(labels, dtype=int)
    scores = cpd_scores(model, x_arr)
    obs = ~np.isnan(scores)
    s_obs = scores[obs]
    y_obs = y_arr[obs]
    if s_obs.size == 0 or np.unique(y_obs).size < 2:
        raise ValueError("cpd_calibrate: calibration data need scores of both labels")

    if method == "temperature":
        sc = np.clip(s_obs, _CAL_EPS, 1.0 - _CAL_EPS)
        logit = np.log(sc / (1.0 - sc))

        def _loss(log_t: float) -> float:
            p = np.clip(_sigmoid(logit / math.exp(log_t)), 1e-15, 1.0 - 1e-15)
            return float(-np.mean(y_obs * np.log(p) + (1 - y_obs) * np.log(1.0 - p)))

        res = scipy_optimize.minimize_scalar(_loss, bounds=(-10.0, 10.0), method="bounded")
        cal = {"method": "temperature", "temperature": math.exp(float(res.x))}
    else:
        design = _cal_features(s_obs, parameters)
        fit_int = parameters in ("abm", "am")
        cols = list(range(design.shape[1]))
        clf = LogisticRegression(C=1e11, fit_intercept=fit_int, max_iter=500).fit(design, y_obs)
        if parameters == "abm":
            if clf.coef_[0, 0] < 0:
                cols = [1]
                clf = LogisticRegression(C=1e11, fit_intercept=True, max_iter=500).fit(design[:, cols], y_obs)
            elif clf.coef_[0, 1] < 0:
                cols = [0]
                clf = LogisticRegression(C=1e11, fit_intercept=True, max_iter=500).fit(design[:, cols], y_obs)
        cal = {"method": "beta", "parameters": parameters, "cols": cols, "clf": clf}

    return {"type": "cpd_calibrated", "model": model, "calibrator": cal, "dim": model["dim"]}


def cpd_ensemble(members: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Group trained CPD models into an ensemble.

    Validates that all member models share the same input feature dimension
    and packages them into a ``cpd_ensemble`` dictionary suitable for
    ``cpd_scores``, ``cpd_calibrate``, ``wwaggr``, and ``dfr_wwaggr``.

    Parameters:
        members: Non-empty sequence of trained (or calibrated) CPD model
            dictionaries with matching ``dim``.

    Returns:
        Dictionary with keys ``type`` (``"cpd_ensemble"``), ``members``, and
        ``dim``.

    References:
        Stepikin, A., Romanenkova, E. and Zaytsev, A. (2025). WWAggr: A window
        Wasserstein-based aggregation for ensemble change point detection.
        *2025 IEEE International Conference on Data Mining (ICDM)*, 1535-1544.
        doi:10.1109/ICDM65498.2025.00163.

    Porting:
        Mirrors ``dfr_wwaggr.R`` (``cpd_ensemble``). Fidelity: exact.
    """
    m_list = list(members)
    if not m_list:
        raise ValueError("cpd_ensemble: members must be non-empty")
    dims = {m["dim"] for m in m_list}
    if len(dims) != 1:
        raise ValueError("cpd_ensemble: members have different feature dimensions")
    return {"type": "cpd_ensemble", "members": m_list, "dim": m_list[0]["dim"]}


def cpd_ensemble_fit(
    x: Any,
    labels: Any = None,
    model: str = "bce",
    n_models: int = 10,
    boot_sample_size: int | None = None,
    seed: int | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Train an ensemble of CPD models (``bce``, ``indid``, ``tscp2``, or ``ts2vec``).

    Fits ``n_models`` independent base change-point detectors using distinct
    random seeds (and optional bootstrap resampling of training sequences) and
    bundles them into a ``cpd_ensemble``.

    Parameters:
        x: Training sequences as a 3D array
            ``(n_sequences, seq_len, n_features)`` or 2D array
            ``(n_sequences, seq_len)``.
        labels: Binary ``0``/``1`` array of shape ``(n_sequences, seq_len)``,
            required when ``model`` is ``"bce"`` or ``"indid"``.
        model: Base model type: ``"bce"``, ``"indid"``, ``"tscp2"``, or
            ``"ts2vec"``.
        n_models: Number of ensemble members to train.
        boot_sample_size: Optional bootstrap sample size drawn with
            replacement per member. When ``None``, every member trains on all
            sequences and differs only by seed.
        seed: Base random seed (member ``i`` uses ``seed + i``).
        **kwargs: Additional keyword arguments forwarded to ``indid``,
            ``tscp2``, or ``ts2vec``.

    Returns:
        A ``cpd_ensemble`` dictionary containing the ``n_models`` trained
        members.

    References:
        Stepikin, A., Romanenkova, E. and Zaytsev, A. (2025). WWAggr: A window
        Wasserstein-based aggregation for ensemble change point detection.
        *2025 IEEE International Conference on Data Mining (ICDM)*, 1535-1544.
        doi:10.1109/ICDM65498.2025.00163.

    Porting:
        Mirrors ``dfr_wwaggr.R`` (``cpd_ensemble_fit``). Fidelity: exact.
    """
    if model not in ("bce", "indid", "tscp2", "ts2vec"):
        raise ValueError(f"model must be 'bce', 'indid', 'tscp2', or 'ts2vec', got '{model}'")
    x_arr = _indid_array(x)
    n = x_arr.shape[0]
    y_arr = None if labels is None else np.asarray(labels, dtype=float)
    if model in ("bce", "indid") and y_arr is None:
        raise ValueError("cpd_ensemble_fit: supervised models need labels")
    rng = np.random.default_rng(seed)
    base_seed = int(rng.integers(0, 1_000_000)) if seed is None else int(seed)

    members = []
    for i in range(n_models):
        idx = np.arange(n) if boot_sample_size is None else rng.integers(0, n, size=boot_sample_size)
        xi = x_arr[idx]
        if model in ("bce", "indid"):
            members.append(indid(xi, y_arr[idx], loss=model, seed=base_seed + i, **kwargs))
        elif model == "tscp2":
            members.append(tscp2(xi, seed=base_seed + i, **kwargs))
        else:
            members.append(ts2vec(xi, seed=base_seed + i, **kwargs))
    return cpd_ensemble(members)


def _wwaggr_mmd(x: np.ndarray, y: np.ndarray, kernel: str, bandwidth: Sequence[float]) -> float:
    dxx = cdist(x, x, metric="sqeuclidean")
    dyy = cdist(y, y, metric="sqeuclidean")
    dxy = cdist(x, y, metric="sqeuclidean")

    def _k(d: np.ndarray) -> np.ndarray:
        total = np.zeros_like(d)
        for a in bandwidth:
            total += np.exp(-0.5 * d / a) if kernel == "rbf" else (a ** 2) / (a ** 2 + d)
        return total

    return float(np.mean(_k(dxx) + _k(dyy) - 2.0 * _k(dxy)))


def wwaggr(
    scores: np.ndarray,
    method: str = "wasserstein",
    window_size: int = 3,
    anchor: str = "prev",
    p: float = 1.0,
    kernel: str = "rbf",
    bandwidth: Sequence[float] | None = None,
    q: float = 0.5,
) -> np.ndarray:
    """Window Wasserstein (WWAggr) or naive aggregation of CPD ensemble scores.

    Aggregates per-member change-point scores into a single score per time
    step. For ``method="wasserstein"`` (WWAggr) or ``"mmd"``, compares the
    distribution of ensemble scores in a future window of ``window_size``
    steps against an anchor (history) window using either the ``p``-Wasserstein
    distance over flattened window scores or multi-bandwidth Maximum Mean
    Discrepancy (MMD) with steps as samples and members as dimensions. Naive
    baselines (``"mean"``, ``"min"``, ``"max"``, ``"median"``, ``"quantile"``)
    aggregate across members at each step independently.

    Parameters:
        scores: Ensemble score array of shape
            ``(n_members, n_sequences, seq_len)`` or ``(n_members, seq_len)``
            for a single sequence.
        method: Aggregation method: ``"wasserstein"``, ``"mmd"``, ``"mean"``,
            ``"min"``, ``"max"``, ``"median"``, or ``"quantile"``.
        window_size: Window length for ``"wasserstein"`` and ``"mmd"``.
        anchor: Anchor window placement: ``"prev"`` (preceding
            ``window_size`` steps), ``"start"`` (first ``window_size`` valid
            steps), or ``"combined"`` (half from start, half preceding).
        p: Order of the Wasserstein distance (``p >= 1``).
        kernel: Kernel family for ``method="mmd"``: ``"rbf"`` or
            ``"multiscale"``.
        bandwidth: Kernel bandwidths for ``method="mmd"``. Defaults to
            ``[10, 15, 20, 50]`` (``"rbf"``) or ``[0.2, 0.5, 0.9, 1.3]``
            (``"multiscale"``).
        q: Quantile level in ``[0, 1]`` used when ``method="quantile"``.

    Returns:
        NumPy float array of aggregated scores with shape
        ``(n_sequences, seq_len)`` (or ``(seq_len,)`` when ``scores`` is 2D).

    References:
        Stepikin, A., Romanenkova, E. and Zaytsev, A. (2025). WWAggr: A window
        Wasserstein-based aggregation for ensemble change point detection.
        *2025 IEEE International Conference on Data Mining (ICDM)*, 1535-1544.
        doi:10.1109/ICDM65498.2025.00163.

    Porting:
        Mirrors ``dfr_wwaggr.R`` (``wwaggr``). Fidelity: exact.
    """
    if method not in ("wasserstein", "mmd", "mean", "min", "max", "median", "quantile"):
        raise ValueError(f"unsupported method '{method}'")
    bw = ([10.0, 15.0, 20.0, 50.0] if kernel == "rbf" else [0.2, 0.5, 0.9, 1.3]) if bandwidth is None else list(bandwidth)

    arr = np.asarray(scores, dtype=float)
    single = arr.ndim == 2
    if single:
        arr = arr[:, None, :]
    _, n_seq, length = arr.shape
    missing = np.any(np.isnan(arr), axis=(0, 1))
    valid_steps = np.flatnonzero(~missing)
    out = np.full((n_seq, length), np.nan, dtype=float)
    if valid_steps.size == 0:
        return out[0] if single else out

    first = int(valid_steps[0])
    for s in range(n_seq):
        mat = arr[:, s, first:]
        l_sub = mat.shape[1]
        if method == "mean":
            out[s, first:] = np.mean(mat, axis=0)
        elif method == "min":
            out[s, first:] = np.min(mat, axis=0)
        elif method == "max":
            out[s, first:] = np.max(mat, axis=0)
        elif method == "median":
            out[s, first:] = np.quantile(mat, 0.5, axis=0)
        elif method == "quantile":
            out[s, first:] = np.quantile(mat, q, axis=0)
        else:
            seq_out = np.zeros(l_sub, dtype=float)
            w = int(window_size)
            for t in range(w, l_sub):
                if anchor == "start":
                    a_idx = np.arange(0, w)
                    f_idx = np.arange(t - w, t)
                elif anchor == "prev":
                    st = max(0, t - 2 * w)
                    a_idx = np.arange(st, st + w)
                    f_idx = np.arange(t - w, t)
                else:
                    h = w // 2
                    a_idx = np.concatenate([np.arange(0, h), np.arange(t - 2 * h, t - h)])
                    f_idx = np.arange(t - 2 * h, t)
                a_win = mat[:, a_idx]
                f_win = mat[:, f_idx]
                if method == "wasserstein":
                    diff = np.abs(np.sort(a_win.ravel()) - np.sort(f_win.ravel()))
                    seq_out[t] = float(np.mean(diff)) if p == 1.0 else float(np.mean(diff ** p) ** (1.0 / p))
                else:
                    seq_out[t] = _wwaggr_mmd(a_win.T, f_win.T, kernel, bw)
            out[s, first:] = seq_out

    return out[0] if single else out


class dfr_wwaggr(MvDistBased):
    """WWAggr online ensemble change-point drift detector.

    Monitors a multivariate stream online using a ``cpd_ensemble`` (preferably
    calibrated with ``cpd_calibrate``). Each member updates its recurrent or
    sliding-window state on every observation; once all members emit valid
    scores, the score history is aggregated via ``wwaggr`` (Window Wasserstein
    distance by default) and a drift is signalled when the aggregated score
    exceeds ``threshold``. Upon drift (or every ``horizon`` observations), all
    member states and accumulated scores are reset. Because it monitors
    feature sequences without ground-truth stream labels, it targets
    **virtual concept drift**.

    Parameters:
        ensemble: Trained (or calibrated) ``cpd_ensemble`` dictionary.
        threshold: Alarm threshold on the aggregated score (for calibrated
            members with 1-Wasserstein distance, values near ``0.5`` work well
            without tuning).
        method: Aggregation method passed to ``wwaggr`` (``"wasserstein"``,
            ``"mmd"``, ``"mean"``, ``"min"``, ``"max"``, ``"median"``, or
            ``"quantile"``).
        window_size: Window size passed to ``wwaggr``.
        anchor: Anchor window strategy passed to ``wwaggr`` (``"prev"``,
            ``"start"``, or ``"combined"``).
        p: Wasserstein distance order passed to ``wwaggr``.
        kernel: MMD kernel family passed to ``wwaggr``.
        bandwidth: Optional MMD kernel bandwidths passed to ``wwaggr``.
        q: Quantile level passed to ``wwaggr`` when ``method="quantile"``.
        target_feat: Feature column name(s) fed to the ensemble in training
            order. ``None`` uses all numeric columns.
        horizon: Optional number of observations after which member states and
            score buffers restart periodically. ``None`` restarts only on
            drift.
        reference_size: Optional number of observations collected after each
            reset (at the start and after every drift) to estimate the
            per-feature mean and standard deviation of the current regime.
            Reference observations are not scored; later observations are
            standardized with these statistics before entering the ensemble,
            so the regime that follows a drift becomes the new normal. Train
            the ensemble on standardized sequences when using it. ``None``
            (default) feeds the raw observations.

    Attributes:
        drifted (bool): Whether at least one drift has been detected since the
            last reset.
        drifter_output (pd.DataFrame | None): Populated after ``fit()`` with
            columns ``score`` (aggregated WWAggr score per observation, ``NaN``
            during warm-up and while the reference is being collected) and
            ``drift`` (``0.0``/``1.0``).
        ensemble (dict[str, Any]): Underlying ``cpd_ensemble`` dictionary.

    References:
        Stepikin, A., Romanenkova, E. and Zaytsev, A. (2025). WWAggr: A window
        Wasserstein-based aggregation for ensemble change point detection.
        *2025 IEEE International Conference on Data Mining (ICDM)*, 1535-1544.
        doi:10.1109/ICDM65498.2025.00163.

    Porting:
        Mirrors ``dfr_wwaggr.R`` (``dfr_wwaggr``). Fidelity: exact with the
        default ``reference_size=None``; ``reference_size`` is a dalheimdall
        addition.
    """

    def __init__(
        self,
        ensemble: dict[str, Any],
        threshold: float = 0.5,
        method: str = "wasserstein",
        window_size: int = 3,
        anchor: str = "prev",
        p: float = 1.0,
        kernel: str = "rbf",
        bandwidth: Sequence[float] | None = None,
        q: float = 0.5,
        target_feat: str | Sequence[str] | None = None,
        horizon: int | None = None,
        reference_size: int | None = None,
    ) -> None:
        super().__init__(target_feat=target_feat)
        if ensemble.get("type") != "cpd_ensemble":
            raise TypeError("dfr_wwaggr: ensemble must be a cpd_ensemble")
        self.ensemble = ensemble
        self._threshold = check_number(threshold, "threshold")
        self._method = method
        self._window_size = check_positive_integer(window_size, "window_size", min_value=1)
        self._anchor = anchor
        self._p = check_number(p, "p", min_value=1.0)
        self._kernel = kernel
        self._bandwidth = bandwidth
        self._q = check_probability(q, "q")
        self._horizon = check_positive_integer(horizon, "horizon", min_value=1) if horizon is not None else None
        self._reference_size = (
            check_positive_integer(reference_size, "reference_size", min_value=1) if reference_size is not None else None
        )
        self.reset_state()

    def _member_step(self, member: dict[str, Any], row: np.ndarray, mstate: Any) -> tuple[float, Any]:
        if member["type"] == "cpd_calibrated":
            sc, st = self._member_step(member["model"], row, mstate)
            if not math.isnan(sc):
                sc = float(_cal_apply(member["calibrator"], np.array([sc]))[0])
            return sc, st
        if member["type"] == "indid":
            sz = member["params"]["W_hh"].shape[1]
            if mstate is None:
                mstate = {"h": np.zeros((1, sz)), "c": np.zeros((1, sz))}
            st = _indid_cell(member["params"], row.reshape(1, -1), mstate["h"], mstate["c"])
            prob = float(_sigmoid((st["h"] @ member["params"]["W_out"].T + member["params"]["b_out"]).item()))
            return prob, {"h": st["h"], "c": st["c"]}
        w = member["settings"]["window"]
        if mstate is None:
            mstate = {"buf": [], "count": 0, "raw": math.nan, "ema": math.nan}
        mstate["buf"].append(row)
        if len(mstate["buf"]) > 2 * w:
            mstate["buf"].pop(0)
        mstate["count"] += 1
        k = mstate["count"] - 2 * w
        if k < 0:
            return math.nan, mstate
        if k % member["settings"]["step"] == 0:
            buf = np.asarray(mstate["buf"], dtype=float)
            mstate["raw"] = _rep_window_score(member, buf[:w], buf[w:])
        alpha = member["settings"]["alpha"]
        mstate["ema"] = mstate["raw"] if math.isnan(mstate["ema"]) else alpha * mstate["raw"] + (1.0 - alpha) * mstate["ema"]
        return mstate["ema"], mstate

    def update_state(self, value: Any, **kwargs: Any) -> bool:
        row = select_features(value, target_feat=self.target_feat)
        arr = np.array(list(row.values()), dtype=float)
        if arr.size != self.ensemble["dim"]:
            raise ValueError(f"dfr_wwaggr: expected {self.ensemble['dim']} feature(s), got {arr.size}")
        self.last_drifter_output = {"score": math.nan, "drift": 0.0}
        if np.isnan(arr).any():
            return False

        state = self.state
        arr = _reference_standardize(state, arr, self._reference_size)
        if arr is None:
            return False
        if self._horizon is not None and state["steps"] >= self._horizon:
            state["members"] = [None] * len(self.ensemble["members"])
            state["scores"] = []
            state["steps"] = 0

        cur_scores = []
        for idx, member in enumerate(self.ensemble["members"]):
            sc, st = self._member_step(member, arr, state["members"][idx])
            state["members"][idx] = st
            cur_scores.append(sc)
        state["steps"] += 1

        score = math.nan
        if not any(math.isnan(s) for s in cur_scores):
            state["scores"].append(cur_scores)
            mat = np.asarray(state["scores"], dtype=float).T
            agg = wwaggr(
                mat,
                method=self._method,
                window_size=self._window_size,
                anchor=self._anchor,
                p=self._p,
                kernel=self._kernel,
                bandwidth=self._bandwidth,
                q=self._q,
            )
            score = float(agg[-1])

        drift = (not math.isnan(score)) and (score > self._threshold)
        if drift:
            state["members"] = [None] * len(self.ensemble["members"])
            state["scores"] = []
            state["steps"] = 0
            state["reference"] = []
            self.drifted = True

        self.last_drifter_output = {"score": score, "drift": 1.0 if drift else 0.0}
        return drift

    def fit(self, data: Any, prediction: Any = None, **kwargs: Any) -> dfr_wwaggr:
        if not isinstance(data, pd.DataFrame):
            arr = np.asarray(data)
            data = pd.DataFrame({"V1": arr.ravel()}) if arr.ndim == 1 else pd.DataFrame(arr)
        return fit_row_stream(self, data, output_names=["score", "drift"])

    def reset_state(self) -> dfr_wwaggr:
        self.drifted = False
        self.state = {
            "members": [None] * len(self.ensemble["members"]),
            "scores": [],
            "steps": 0,
            "reference": [],
        }
        self.last_drifter_output = None
        self.drifter_output = None
        return self
