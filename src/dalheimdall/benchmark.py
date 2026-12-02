"""Benchmark stream generators with verified real and virtual concept drift.

Mirrors ``dsg_benchmark.R`` from the R ``heimdall`` package (Hinder et al., 2026).
"""
from __future__ import annotations

import math
import warnings
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier, RandomTreesEmbedding

from .utils import check_positive_integer, check_probability

__all__ = [
    "dsg_agrawal",
    "dsg_drift",
    "dsg_mixed",
    "dsg_mmd_test",
    "dsg_sea",
    "dsg_sine",
    "dsg_source",
    "dsg_source_data",
    "dsg_source_regions",
    "dsg_stream",
    "dsg_take",
]


def dsg_mmd_test(
    x1: Any,
    x2: Any,
    n_perm: int = 2500,
    n_trees: int = 100,
    max_depth: int = 5,
    seed: int | None = None,
) -> dict[str, float]:
    """Kernel two-sample permutation test (MMD) with a random-trees kernel.

    Tests the null hypothesis that two multivariate samples ``x1`` and ``x2``
    are drawn from the same distribution using the biased Maximum Mean
    Discrepancy (MMD) statistic with a random-trees kernel (two points have
    similarity equal to the fraction of totally random trees in which they
    share a leaf). Significance is assessed via ``n_perm`` random label
    permutations, providing the statistical verification of **virtual concept
    drift** in ``dsg_drift``.

    Parameters:
        x1: First sample as a 1D/2D numeric array or DataFrame.
        x2: Second sample with the same number of columns as ``x1``.
        n_perm: Number of random permutations used to compute the p-value.
        n_trees: Number of trees in ``RandomTreesEmbedding``.
        max_depth: Maximum depth of each random tree.
        seed: Optional random seed for tree construction and permutations.

    Returns:
        Dictionary with keys ``statistic`` (observed squared MMD) and
        ``p_value`` (fraction of permutation statistics strictly greater than
        the observed statistic).

    References:
        Gretton, A., Borgwardt, K. M., Rasch, M. J., Scholkopf, B., and Smola,
        A. (2012). A kernel two-sample test. *Journal of Machine Learning
        Research*, 13, 723-773.

        Hinder, F., Brinkrolf, J., Lammers, K., and Hammer, B. (2026). Real vs.
        Virtual Drift: Creating Realistic Stream Learning Benchmarks. In
        *Proceedings of the European Symposium on Artificial Neural Networks,
        Computational Intelligence and Machine Learning (ESANN 2026)*, 133-138.

    Porting:
        Mirrors ``dsg_benchmark.R`` (``dsg_mmd_test``). Fidelity: exact.
    """
    n_perm = check_positive_integer(n_perm, "n_perm", min_value=1)
    a1 = x1.to_numpy(dtype=float) if isinstance(x1, pd.DataFrame) else np.asarray(x1, dtype=float)
    a2 = x2.to_numpy(dtype=float) if isinstance(x2, pd.DataFrame) else np.asarray(x2, dtype=float)
    if a1.ndim == 1:
        a1 = a1.reshape(-1, 1)
    if a2.ndim == 1:
        a2 = a2.reshape(-1, 1)
    if a1.shape[1] != a2.shape[1]:
        raise ValueError("x1 and x2 must have the same columns")

    n1, n2 = a1.shape[0], a2.shape[0]
    X = np.vstack([a1, a2])
    rng = np.random.default_rng(seed)

    rte = RandomTreesEmbedding(
        n_estimators=n_trees,
        max_depth=max_depth,
        random_state=int(rng.integers(0, 1_000_000)),
    )
    emb = rte.fit_transform(X)
    # K = (emb @ emb.T) / n_trees; compute w^T K w = ||emb^T w||^2 / n_trees in O(n * n_trees)
    w = np.concatenate([np.full(n1, 1.0 / n1), np.full(n2, -1.0 / n2)])
    emb_t = emb.T
    obs_vec = emb_t @ w
    stat_obs = float(np.dot(obs_vec, obs_vec) / n_trees)

    # Vectorized permutation matrix
    perm_stats = np.empty(n_perm, dtype=float)
    for i in range(n_perm):
        wp = rng.permutation(w)
        v = emb_t @ wp
        perm_stats[i] = float(np.dot(v, v) / n_trees)

    return {"statistic": stat_obs, "p_value": float(np.mean(perm_stats > stat_obs))}


def dsg_source(
    samplers: Sequence[Callable[[int], pd.DataFrame]],
    labelers: Sequence[Callable[[pd.DataFrame], np.ndarray]],
    real_drift_level: float = 0.01,
    virtual_p_value: float = 0.001,
    test_size: int = 1000,
    n_perm: int = 2500,
    max_tries: int = 100,
    seed: int | None = None,
) -> dict[str, Any]:
    """Create a benchmark source combining virtual samplers and real labelers.

    Constructs a Cartesian grid of ``len(samplers) * len(labelers)`` concepts
    decoupling the marginal feature distribution ``P(X)`` (virtual drift
    states) from the conditional labelling rule ``P(Y | X)`` (real drift
    states). Transitioning between concepts that share a labeler induces pure
    **virtual concept drift**, while transitioning between concepts that share
    a sampler induces pure **real concept drift**.

    Parameters:
        samplers: Non-empty sequence of callables ``sampler(n) -> DataFrame``
            drawing up to ``n`` feature rows from each virtual state.
        labelers: Non-empty sequence of callables ``labeler(x) -> ndarray``
            assigning one label per row of ``x`` for each real state.
        real_drift_level: Minimum fraction of labels that must change on
            ``test_size`` points for a candidate real drift to be accepted.
        virtual_p_value: Maximum ``dsg_mmd_test`` p-value required for a
            candidate virtual drift to be accepted.
        test_size: Sample size drawn to verify each drift transition.
        n_perm: Number of permutations passed to ``dsg_mmd_test``.
        max_tries: Maximum candidate transitions tested by ``dsg_drift``
            before falling back to the strongest real drift observed.
        seed: Optional random seed initializing the source's private RNG.

    Returns:
        Dictionary representing the benchmark source with keys ``samplers``,
        ``labelers``, ``states``, ``state``, ``real_drift_level``,
        ``virtual_p_value``, ``test_size``, ``n_perm``, ``max_tries``, and
        ``rng``.

    References:
        Hinder, F., Brinkrolf, J., Lammers, K., and Hammer, B. (2026). Real vs.
        Virtual Drift: Creating Realistic Stream Learning Benchmarks. In
        *Proceedings of the European Symposium on Artificial Neural Networks,
        Computational Intelligence and Machine Learning (ESANN 2026)*, 133-138.

    Porting:
        Mirrors ``dsg_benchmark.R`` (``dsg_source``). Fidelity: exact.
    """
    if not samplers or not all(callable(s) for s in samplers):
        raise ValueError("samplers must be a non-empty sequence of callables")
    if not labelers or not all(callable(lb) for lb in labelers):
        raise ValueError("labelers must be a non-empty sequence of callables")
    real_drift_level = check_probability(real_drift_level, "real_drift_level")
    virtual_p_value = check_probability(virtual_p_value, "virtual_p_value")
    test_size = check_positive_integer(test_size, "test_size", min_value=2)
    n_perm = check_positive_integer(n_perm, "n_perm", min_value=1)
    max_tries = check_positive_integer(max_tries, "max_tries", min_value=1)

    nv, nr = len(samplers), len(labelers)
    states = pd.DataFrame(
        {
            "virtual": np.repeat(np.arange(nv), nr),
            "real": np.tile(np.arange(nr), nv),
        }
    )
    rng = np.random.default_rng(seed)
    return {
        "samplers": list(samplers),
        "labelers": list(labelers),
        "states": states,
        "state": int(rng.integers(0, len(states))),
        "real_drift_level": real_drift_level,
        "virtual_p_value": virtual_p_value,
        "test_size": test_size,
        "n_perm": n_perm,
        "max_tries": max_tries,
        "rng": rng,
    }


def dsg_take(source: dict[str, Any], n: int = 1) -> dict[str, Any]:
    """Draw ``n`` labeled samples from the current concept of ``source``.

    Repeatedly invokes the active virtual state's sampler until at least ``n``
    rows are collected (subsampling without replacement if the sampler
    overshoots), then labels the resulting feature table with the active real
    state's labeler.

    Parameters:
        source: Benchmark source dictionary created by ``dsg_source`` (or one
            of its builders such as ``dsg_source_data`` or ``dsg_sea``).
        n: Positive integer number of labelled observations to draw.

    Returns:
        Dictionary with keys ``x`` (DataFrame of ``n`` feature rows) and ``y``
        (1D NumPy array of ``n`` corresponding labels).

    References:
        Hinder, F., Brinkrolf, J., Lammers, K., and Hammer, B. (2026). Real vs.
        Virtual Drift: Creating Realistic Stream Learning Benchmarks. In
        *Proceedings of the European Symposium on Artificial Neural Networks,
        Computational Intelligence and Machine Learning (ESANN 2026)*, 133-138.

    Porting:
        Mirrors ``dsg_benchmark.R`` (``dsg_take``). Fidelity: exact.
    """
    n = check_positive_integer(n, "n", min_value=1)
    concept = source["states"].iloc[source["state"]]
    sampler = source["samplers"][int(concept["virtual"])]
    parts: list[pd.DataFrame] = []
    received = 0
    attempts = 0
    while received < n:
        part = sampler(n - received)
        part = part if isinstance(part, pd.DataFrame) else pd.DataFrame(part)
        attempts += 1
        if len(part) == 0 and attempts > 1000:
            raise RuntimeError("the sampler of the current concept returns no data")
        parts.append(part)
        received += len(part)
    x = pd.concat(parts, ignore_index=True)
    if len(x) > n:
        idx = source["rng"].choice(len(x), size=n, replace=False)
        x = x.iloc[idx].reset_index(drop=True)
    y = np.asarray(source["labelers"][int(concept["real"])](x))
    if y.size != len(x):
        raise ValueError("a labeler must return one label per row")
    return {"x": x, "y": y}


def dsg_drift(source: dict[str, Any], type: str = "a") -> dict[str, Any]:
    """Move ``source`` to another concept and verify the induced drift.

    Transitions ``source`` to a candidate concept matching the requested drift
    type and statistically verifies that the drift is noticeable: a **virtual
    concept drift** must be rejected by ``dsg_mmd_test`` at level
    ``source["virtual_p_value"]``, and a **real concept drift** must flip at
    least ``source["real_drift_level"]`` of labels on the new points relative
    to the previous labeler. Candidates failing verification are retried up to
    ``source["max_tries"]`` times.

    Parameters:
        source: Benchmark source dictionary created by ``dsg_source``.
        type: Requested drift transition code: ``"-"`` or ``"_"`` (no drift),
            ``"v"`` (pure virtual drift), ``"r"`` (pure real drift), ``"c"``
            (combined virtual and real drift), or ``"a"`` (any drift).

    Returns:
        Dictionary with keys ``source`` (updated source), ``virtual`` (bool),
        ``real`` (bool), ``p_value`` (MMD permutation p-value, or ``NaN``
        without virtual drift), and ``label_change`` (fraction of changed
        labels, or ``NaN`` without real drift).

    References:
        Hinder, F., Brinkrolf, J., Lammers, K., and Hammer, B. (2026). Real vs.
        Virtual Drift: Creating Realistic Stream Learning Benchmarks. In
        *Proceedings of the European Symposium on Artificial Neural Networks,
        Computational Intelligence and Machine Learning (ESANN 2026)*, 133-138.

    Porting:
        Mirrors ``dsg_benchmark.R`` (``dsg_drift``). Fidelity: exact.
    """
    if type == "_":
        type = "-"
    if type not in ("-", "a", "v", "r", "c"):
        raise ValueError("type must be one of '-', '_', 'a', 'v', 'r', or 'c'")
    if type == "-":
        return {"source": source, "virtual": False, "real": False, "p_value": math.nan, "label_change": math.nan}

    old_state = source["state"]
    states = source["states"]
    old_v = int(states.iloc[old_state]["virtual"])
    old_r = int(states.iloc[old_state]["real"])
    reference = dsg_take(source, source["test_size"])["x"]

    best_state: int | None = None
    best_change = -1.0
    rng = source["rng"]

    for _ in range(source["max_tries"]):
        order = rng.permutation(len(states))
        picked: tuple[int, bool, bool] | None = None
        for cand in order:
            nv = int(states.iloc[cand]["virtual"])
            nr = int(states.iloc[cand]["real"])
            v_flag = nv != old_v
            r_flag = nr != old_r
            ok = (
                (v_flag or r_flag)
                if type == "a"
                else (v_flag and not r_flag)
                if type == "v"
                else (r_flag and not v_flag)
                if type == "r"
                else (v_flag and r_flag)
            )
            if ok:
                picked = (int(cand), v_flag, r_flag)
                break
        if picked is None:
            raise ValueError(f"the source has no concept for a drift of type '{type}'")

        cand_state, v_flag, r_flag = picked
        source["state"] = cand_state
        drawn = dsg_take(source, source["test_size"])
        p_val = math.nan
        lbl_change = math.nan
        if v_flag:
            p_val = dsg_mmd_test(
                reference, drawn["x"], n_perm=source["n_perm"], seed=int(rng.integers(0, 1_000_000))
            )["p_value"]
            if p_val > source["virtual_p_value"]:
                continue
        if r_flag:
            old_y = np.asarray(source["labelers"][old_r](drawn["x"]))
            lbl_change = float(np.mean(drawn["y"] != old_y))
            if lbl_change > best_change:
                best_state = cand_state
                best_change = lbl_change
            if lbl_change < source["real_drift_level"]:
                continue
        return {"source": source, "virtual": v_flag, "real": r_flag, "p_value": p_val, "label_change": lbl_change}

    if best_state is None or best_change <= 0:
        source["state"] = old_state
        raise RuntimeError(f"unable to create a verified drift of type '{type}'")
    source["state"] = best_state
    warnings.warn(
        f"unable to create a noticeable drift; using strongest real drift found ({best_change:.3f})",
        RuntimeWarning,
        stacklevel=2,
    )
    v_flag = int(states.iloc[best_state]["virtual"]) != old_v
    return {"source": source, "virtual": v_flag, "real": True, "p_value": math.nan, "label_change": best_change}


def dsg_stream(source: dict[str, Any], pattern: str, batch_size: int = 500) -> dict[str, Any]:
    """Generate a benchmark stream segment by segment following ``pattern``.

    Iterates over the characters of ``pattern`` (``"-"``/``"_"`` no drift,
    ``"v"`` pure virtual drift, ``"r"`` pure real drift, ``"c"`` combined
    drift, ``"a"`` any drift), calling ``dsg_drift`` and then ``dsg_take`` for
    ``batch_size`` observations per segment.

    Parameters:
        source: Benchmark source dictionary created by ``dsg_source``.
        pattern: Non-empty string of drift codes (e.g. ``"--v--r-"``).
        batch_size: Number of labelled samples generated per segment.

    Returns:
        Dictionary with keys:
        - ``data``: DataFrame containing all feature columns plus ``y``
          (label), ``segment`` (1-based segment index), and ``drift`` (code
          ``0`` none, ``1`` virtual, ``2`` real, ``3`` combined).
        - ``segments``: DataFrame with one row per segment and columns
          ``segment``, ``type``, ``drift``, ``virtual_state``, ``real_state``,
          ``p_value``, and ``label_change``.
        - ``source``: The source dictionary in its final concept state.

    References:
        Hinder, F., Brinkrolf, J., Lammers, K., and Hammer, B. (2026). Real vs.
        Virtual Drift: Creating Realistic Stream Learning Benchmarks. In
        *Proceedings of the European Symposium on Artificial Neural Networks,
        Computational Intelligence and Machine Learning (ESANN 2026)*, 133-138.

    Porting:
        Mirrors ``dsg_benchmark.R`` (``dsg_stream``). Fidelity: exact.
    """
    batch_size = check_positive_integer(batch_size, "batch_size", min_value=1)
    types = list(pattern.replace("_", "-"))
    if not types or any(t not in ("-", "v", "r", "c", "a") for t in types):
        raise ValueError("pattern must contain only '-', '_', 'v', 'r', 'c', and 'a'")

    batches = []
    segments = []
    for idx, t in enumerate(types, start=1):
        drift = dsg_drift(source, t)
        source = drift["source"]
        drawn = dsg_take(source, batch_size)
        code = int(drift["virtual"]) + 2 * int(drift["real"])
        seg_df = drawn["x"].copy()
        seg_df["y"] = drawn["y"]
        seg_df["segment"] = idx
        seg_df["drift"] = code
        batches.append(seg_df)
        st = source["states"].iloc[source["state"]]
        segments.append(
            {
                "segment": idx,
                "type": t,
                "drift": code,
                "virtual_state": int(st["virtual"]) + 1,
                "real_state": int(st["real"]) + 1,
                "p_value": drift["p_value"],
                "label_change": drift["label_change"],
            }
        )
    return {
        "data": pd.concat(batches, ignore_index=True),
        "segments": pd.DataFrame(segments),
        "source": source,
    }


def _dsg_boundaries(blocks: int | Sequence[float], n: int) -> np.ndarray:
    if isinstance(blocks, (int, np.integer)):
        k = int(blocks)
        pos = np.arange(1, k + 1) / (k + 1)
    else:
        pos = np.sort(np.asarray(blocks, dtype=float))
    if pos[-1] < 1.0:
        pos = np.floor(pos * n)
    out = pos.astype(int)
    if out[0] < 1 or out[-1] >= n or np.unique(out).size != out.size:
        raise ValueError("blocks must split the data into non-empty parts")
    return out


def dsg_source_data(
    data: pd.DataFrame,
    target: str,
    real_blocks: int | Sequence[float] = 5,
    virtual_blocks: int | Sequence[float] = 5,
    model: Callable[[pd.DataFrame, np.ndarray], Callable[[pd.DataFrame], np.ndarray]] | None = None,
    nodesize: int = 10,
    seed: int | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Turn a real-world time-ordered stream into a controlled ``dsg_source``.

    Partitions a time-ordered dataset along two independent blockings to
    decouple **virtual concept drift** from **real concept drift**:
    ``virtual_blocks`` defines empirical feature-sampling segments (sampling
    rows with replacement), while ``real_blocks`` defines time segments fed
    as a ``block`` covariate into a probabilistic classifier estimating
    ``P(y | block, x)``. Fixing ``block`` to segment ``r`` yields a stochastic
    labeler for real drift state ``r``, producing
    ``(n_virtual_segments) * (n_real_segments)`` controlled concepts.

    Parameters:
        data: Time-ordered DataFrame (or 2D array) containing numeric features
            and the ``target`` column (must not contain a column named
            ``"block"``).
        target: Name of the label column in ``data``.
        real_blocks: Integer number of evenly spaced boundaries (yielding
            ``real_blocks + 1`` real segments), or an explicit sequence of
            relative positions in ``(0, 1)`` or row indices.
        virtual_blocks: Integer number of evenly spaced boundaries (yielding
            ``virtual_blocks + 1`` virtual segments), or an explicit sequence
            of relative positions or row indices.
        model: Optional factory ``model(x_with_block, y) -> predict_proba``
            returning class probability matrices. When ``None``, fits a
            100-tree ``RandomForestClassifier`` with
            ``min_samples_leaf=nodesize``.
        nodesize: Minimum leaf size for the default random forest classifier.
        seed: Optional random seed for sampling, classifier fitting, and the
            returned ``dsg_source``.
        **kwargs: Additional keyword arguments forwarded to ``dsg_source``
            (e.g. ``test_size``, ``n_perm``, ``real_drift_level``).

    Returns:
        A ``dsg_source`` dictionary augmented with keys ``features``,
        ``target``, and ``classes``.

    References:
        Hinder, F., Brinkrolf, J., Lammers, K., and Hammer, B. (2026). Real vs.
        Virtual Drift: Creating Realistic Stream Learning Benchmarks. In
        *Proceedings of the European Symposium on Artificial Neural Networks,
        Computational Intelligence and Machine Learning (ESANN 2026)*, 133-138.

    Porting:
        Mirrors ``dsg_benchmark.R`` (``dsg_source_data``). Fidelity: adapted
        (default label model uses ``RandomForestClassifier`` from scikit-learn).
    """
    df = data if isinstance(data, pd.DataFrame) else pd.DataFrame(data)
    if target not in df.columns:
        raise ValueError("target must name a column of data")
    features = [c for c in df.columns if c != target]
    if "block" in features:
        raise ValueError("data must not have a column named 'block'")
    x = df[features].reset_index(drop=True)
    y = df[target].to_numpy()
    n = len(df)
    rng = np.random.default_rng(seed)

    v_bounds = _dsg_boundaries(virtual_blocks, n)
    starts = [0, *v_bounds.tolist()]
    ends = [*v_bounds.tolist(), n]

    def _make_sampler(s: int, e: int) -> Callable[[int], pd.DataFrame]:
        sub = x.iloc[s:e].reset_index(drop=True)
        return lambda size: sub.iloc[rng.integers(0, len(sub), size=size)].reset_index(drop=True)

    samplers = [_make_sampler(s, e) for s, e in zip(starts, ends)]

    r_bounds = _dsg_boundaries(real_blocks, n)
    block = np.searchsorted(r_bounds, np.arange(n), side="right")
    x_with_block = x.copy()
    x_with_block.insert(0, "block", block)

    classes = np.sort(np.unique(y))
    if model is None:
        rf = RandomForestClassifier(
            n_estimators=100,
            min_samples_leaf=max(1, int(nodesize)),
            random_state=int(rng.integers(0, 1_000_000)),
        )
        rf.fit(x_with_block, y)
        predict_proba = rf.predict_proba
    else:
        predict_proba = model(x_with_block, y)

    def _make_labeler(b_id: int) -> Callable[[pd.DataFrame], np.ndarray]:
        def _lbl(newx: pd.DataFrame) -> np.ndarray:
            inp = newx.copy()
            inp.insert(0, "block", b_id)
            probs = np.asarray(predict_proba(inp), dtype=float)
            cum = np.cumsum(probs, axis=1)
            draws = rng.random(probs.shape[0])[:, None]
            idx = np.clip(np.sum(cum < draws, axis=1), 0, classes.size - 1)
            return classes[idx]

        return _lbl

    labelers = [_make_labeler(r) for r in range(len(r_bounds) + 1)]
    src = dsg_source(samplers, labelers, seed=seed, **kwargs)
    src["features"] = features
    src["target"] = target
    src["classes"] = classes
    return src


def dsg_source_regions(
    generator: Callable[[int], pd.DataFrame],
    labelers: Sequence[Callable[[pd.DataFrame], np.ndarray]],
    n_clusters: int = 20,
    n_variants: int = 2,
    init_size: int = 1000,
    seed: int | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Build a ``dsg_source`` with regional sub-sampling virtual drift states.

    Combines a synthetic feature generator and a sequence of real-drift
    labelling functions with Voronoi-cell regional sub-sampling to induce
    controlled **virtual concept drift**: fits k-means with
    ``((n_clusters // n_variants) + 1) * n_variants`` clusters on an initial
    draw of ``init_size`` samples, assigns clusters modulo ``n_variants``, and
    defines each virtual sampler to retain only samples falling in its assigned
    Voronoi regions.

    Parameters:
        generator: Callable ``generator(n) -> DataFrame`` producing ``n``
            synthetic feature vectors.
        labelers: Non-empty sequence of labelling callables (real drift
            states) as expected by ``dsg_source``.
        n_clusters: Approximate number of k-means Voronoi regions (rounded up
            to the next multiple of ``n_variants`` above ``n_clusters``).
        n_variants: Number of virtual drift states (region groups).
        init_size: Number of samples drawn from ``generator`` to fit k-means.
        seed: Optional random seed for k-means and the returned ``dsg_source``.
        **kwargs: Additional keyword arguments forwarded to ``dsg_source``.

    Returns:
        A ``dsg_source`` dictionary augmented with keys ``centers`` (k-means
        cluster centers) and ``n_variants``.

    References:
        Hinder, F., Brinkrolf, J., Lammers, K., and Hammer, B. (2026). Real vs.
        Virtual Drift: Creating Realistic Stream Learning Benchmarks. In
        *Proceedings of the European Symposium on Artificial Neural Networks,
        Computational Intelligence and Machine Learning (ESANN 2026)*, 133-138.

    Porting:
        Mirrors ``dsg_benchmark.R`` (``dsg_source_regions``). Fidelity: exact.
    """
    n_variants = check_positive_integer(n_variants, "n_variants", min_value=1)
    n_clusters = check_positive_integer(n_clusters, "n_clusters", min_value=1)
    init_size = check_positive_integer(init_size, "init_size", min_value=2)
    n_k = (n_clusters // n_variants + 1) * n_variants

    sample_df = generator(init_size)
    km = KMeans(n_clusters=n_k, n_init=10, max_iter=50, random_state=seed).fit(sample_df.to_numpy(dtype=float))
    centers = km.cluster_centers_

    def _make_sampler(variant: int) -> Callable[[int], pd.DataFrame]:
        def _sample(n: int) -> pd.DataFrame:
            df = generator(max(100, n))
            nearest = np.argmin(cdist(df.to_numpy(dtype=float), centers), axis=1)
            return df.iloc[(nearest % n_variants) == variant].reset_index(drop=True)

        return _sample

    samplers = [_make_sampler(i) for i in range(n_variants)]
    src = dsg_source(samplers, labelers, seed=seed, **kwargs)
    src["centers"] = centers
    src["n_variants"] = n_variants
    return src


def dsg_sea(seed: int | None = None, **kwargs: Any) -> dict[str, Any]:
    """SEA synthetic benchmark source (Street & Kim, 2001).

    Generates three independent features ``x1``, ``x2``, ``x3`` uniformly in
    ``[0, 10]`` with four binary real-drift concepts defined by
    ``x1 + x2 > theta`` for ``theta in (8.0, 9.0, 7.0, 9.5)`` (``x3`` is
    irrelevant), paired with regional sub-sampling virtual drift states via
    ``dsg_source_regions``.

    Parameters:
        seed: Optional random seed for feature generation and source setup.
        **kwargs: Additional keyword arguments forwarded to
            ``dsg_source_regions`` and ``dsg_source`` (e.g. ``n_clusters``,
            ``n_variants``, ``test_size``, ``n_perm``).

    Returns:
        A ``dsg_source`` dictionary configured for the SEA benchmark.

    References:
        Street, W. N., and Kim, Y. (2001). A streaming ensemble algorithm (SEA)
        for large-scale classification. In *Proceedings of the 7th ACM SIGKDD
        International Conference on Knowledge Discovery and Data Mining
        (KDD 2001)*, 377-382. doi:10.1145/502512.502568.

        Hinder, F., Brinkrolf, J., Lammers, K., and Hammer, B. (2026). Real vs.
        Virtual Drift: Creating Realistic Stream Learning Benchmarks. In
        *Proceedings of the European Symposium on Artificial Neural Networks,
        Computational Intelligence and Machine Learning (ESANN 2026)*, 133-138.

    Porting:
        Mirrors ``dsg_benchmark.R`` (``dsg_sea``). Fidelity: exact.
    """
    rng = np.random.default_rng(seed)
    gen = lambda n: pd.DataFrame(
        {"x1": rng.uniform(0, 10, n), "x2": rng.uniform(0, 10, n), "x3": rng.uniform(0, 10, n)}
    )
    labelers = [
        (lambda x, th=theta: (x["x1"].to_numpy() + x["x2"].to_numpy() > th).astype(int))
        for theta in (8.0, 9.0, 7.0, 9.5)
    ]
    return dsg_source_regions(gen, labelers, seed=seed, **kwargs)


def dsg_sine(seed: int | None = None, **kwargs: Any) -> dict[str, Any]:
    """SINE synthetic benchmark source (Gama et al., 2004).

    Generates two features ``x1``, ``x2`` uniformly in ``[0, 1]`` with four
    binary real-drift concepts separated by ``x1 = sin(x2)`` and
    ``x1 = 0.5 + 0.3 * sin(3 * pi * x2)`` (and their label inversions), paired
    with regional sub-sampling virtual drift states via ``dsg_source_regions``.

    Parameters:
        seed: Optional random seed for feature generation and source setup.
        **kwargs: Additional keyword arguments forwarded to
            ``dsg_source_regions`` and ``dsg_source``.

    Returns:
        A ``dsg_source`` dictionary configured for the SINE benchmark.

    References:
        Gama, J., Medas, P., Castillo, G., and Rodrigues, P. (2004). Learning
        with drift detection. In *Advances in Artificial Intelligence - SBIA
        2004*, Lecture Notes in Computer Science, 3171, 286-295.
        doi:10.1007/978-3-540-28645-5_29.

        Hinder, F., Brinkrolf, J., Lammers, K., and Hammer, B. (2026). Real vs.
        Virtual Drift: Creating Realistic Stream Learning Benchmarks. In
        *Proceedings of the European Symposium on Artificial Neural Networks,
        Computational Intelligence and Machine Learning (ESANN 2026)*, 133-138.

    Porting:
        Mirrors ``dsg_benchmark.R`` (``dsg_sine``). Fidelity: exact.
    """
    rng = np.random.default_rng(seed)
    gen = lambda n: pd.DataFrame({"x1": rng.uniform(0, 1, n), "x2": rng.uniform(0, 1, n)})
    labelers = [
        lambda x: (~(x["x1"].to_numpy() >= np.sin(x["x2"].to_numpy()))).astype(int),
        lambda x: (~(x["x1"].to_numpy() < np.sin(x["x2"].to_numpy()))).astype(int),
        lambda x: (~(x["x1"].to_numpy() >= 0.5 + 0.3 * np.sin(3.0 * np.pi * x["x2"].to_numpy()))).astype(int),
        lambda x: (~(x["x1"].to_numpy() < 0.5 + 0.3 * np.sin(3.0 * np.pi * x["x2"].to_numpy()))).astype(int),
    ]
    return dsg_source_regions(gen, labelers, seed=seed, **kwargs)


def dsg_mixed(seed: int | None = None, **kwargs: Any) -> dict[str, Any]:
    """MIXED synthetic benchmark source (Gama et al., 2004).

    Generates two binary features ``x1``, ``x2`` in ``{0, 1}`` and two
    continuous features ``x3``, ``x4`` uniform in ``[0, 1]``, with two
    real-drift concepts defined by the 2-of-3 majority rule over ``x1 == 1``,
    ``x2 == 1``, and ``x4 < 0.5 + 0.3 * sin(3 * pi * x3)`` (and its negation),
    paired with regional sub-sampling virtual drift states via
    ``dsg_source_regions``.

    Parameters:
        seed: Optional random seed for feature generation and source setup.
        **kwargs: Additional keyword arguments forwarded to
            ``dsg_source_regions`` and ``dsg_source``.

    Returns:
        A ``dsg_source`` dictionary configured for the MIXED benchmark.

    References:
        Gama, J., Medas, P., Castillo, G., and Rodrigues, P. (2004). Learning
        with drift detection. In *Advances in Artificial Intelligence - SBIA
        2004*, Lecture Notes in Computer Science, 3171, 286-295.
        doi:10.1007/978-3-540-28645-5_29.

        Hinder, F., Brinkrolf, J., Lammers, K., and Hammer, B. (2026). Real vs.
        Virtual Drift: Creating Realistic Stream Learning Benchmarks. In
        *Proceedings of the European Symposium on Artificial Neural Networks,
        Computational Intelligence and Machine Learning (ESANN 2026)*, 133-138.

    Porting:
        Mirrors ``dsg_benchmark.R`` (``dsg_mixed``). Fidelity: exact.
    """
    rng = np.random.default_rng(seed)
    gen = lambda n: pd.DataFrame(
        {
            "x1": (rng.random(n) >= 0.5).astype(int),
            "x2": (rng.random(n) >= 0.5).astype(int),
            "x3": rng.random(n),
            "x4": rng.random(n),
        }
    )

    def _rule(x: pd.DataFrame) -> np.ndarray:
        v = x["x1"].to_numpy() == 1
        w = x["x2"].to_numpy() == 1
        z = x["x4"].to_numpy() < 0.5 + 0.3 * np.sin(3.0 * np.pi * x["x3"].to_numpy())
        return (v & w) | (v & z) | (w & z)

    labelers = [
        lambda x: (~_rule(x)).astype(int),
        lambda x: _rule(x).astype(int),
    ]
    return dsg_source_regions(gen, labelers, seed=seed, **kwargs)


def dsg_agrawal(seed: int | None = None, **kwargs: Any) -> dict[str, Any]:
    """Agrawal loan-application synthetic benchmark source (Agrawal et al., 1993).

    Generates nine loan-application attributes (``salary``, ``commission``,
    ``age``, ``elevel``, ``car``, ``zipcode``, ``hvalue``, ``hyears``,
    ``loan``) with four binary classification functions from Agrawal et al.
    (1993) as real-drift states, paired with regional sub-sampling virtual
    drift states via ``dsg_source_regions``.

    Parameters:
        seed: Optional random seed for feature generation and source setup.
        **kwargs: Additional keyword arguments forwarded to
            ``dsg_source_regions`` and ``dsg_source``.

    Returns:
        A ``dsg_source`` dictionary configured for the Agrawal benchmark.

    References:
        Agrawal, R., Imielinski, T., and Swami, A. (1993). Database mining: a
        performance perspective. *IEEE Transactions on Knowledge and Data
        Engineering*, 5(6), 914-925. doi:10.1109/69.250074.

        Hinder, F., Brinkrolf, J., Lammers, K., and Hammer, B. (2026). Real vs.
        Virtual Drift: Creating Realistic Stream Learning Benchmarks. In
        *Proceedings of the European Symposium on Artificial Neural Networks,
        Computational Intelligence and Machine Learning (ESANN 2026)*, 133-138.

    Porting:
        Mirrors ``dsg_benchmark.R`` (``dsg_agrawal``). Fidelity: exact.
    """
    rng = np.random.default_rng(seed)

    def _gen(n: int) -> pd.DataFrame:
        salary = 20000.0 + 130000.0 * rng.random(n)
        commission = np.where(salary >= 75000.0, 0.0, 10000.0 + 75000.0 * rng.random(n))
        zipcode = rng.integers(0, 9, size=n)
        return pd.DataFrame(
            {
                "salary": salary,
                "commission": commission,
                "age": rng.integers(20, 81, size=n),
                "elevel": rng.integers(0, 5, size=n),
                "car": rng.integers(1, 21, size=n),
                "zipcode": zipcode,
                "hvalue": (8 - zipcode) * 100000.0 * (0.5 + rng.random(n)),
                "hyears": rng.integers(1, 31, size=n),
                "loan": rng.random(n) * 500000.0,
            }
        )

    def _between(v: np.ndarray, lo: float, hi: float) -> np.ndarray:
        return (v >= lo) & (v <= hi)

    def _by_age(age: np.ndarray, y: np.ndarray, m: np.ndarray, o: np.ndarray) -> np.ndarray:
        return np.where(age < 40, y, np.where(age < 60, m, o))

    labelers = [
        lambda x: ((x["age"].to_numpy() < 40) | (x["age"].to_numpy() >= 60)).astype(int),
        lambda x: _by_age(
            x["age"].to_numpy(),
            _between(x["salary"].to_numpy(), 50000, 100000),
            _between(x["salary"].to_numpy(), 75000, 125000),
            _between(x["salary"].to_numpy(), 25000, 75000),
        ).astype(int),
        lambda x: _by_age(
            x["age"].to_numpy(),
            np.isin(x["elevel"].to_numpy(), [0, 1]),
            np.isin(x["elevel"].to_numpy(), [1, 2, 3]),
            np.isin(x["elevel"].to_numpy(), [2, 3, 4]),
        ).astype(int),
        lambda x: (
            ~(2.0 * (x["salary"].to_numpy() + x["commission"].to_numpy()) / 3.0 - x["loan"].to_numpy() / 5.0 - 20000.0 > 1.0)
        ).astype(int),
    ]
    return dsg_source_regions(_gen, labelers, seed=seed, **kwargs)
