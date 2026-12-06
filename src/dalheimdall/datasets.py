"""Synthetic time-series datasets for concept drift detection.

Mirrors ``data.R`` and ``data-gen/data_gen_st_examples.R`` from the R ``heimdall``
package.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = ["st_drift_examples"]


def st_drift_examples(seed: int = 1) -> dict[str, pd.DataFrame]:
    """Generate the synthetic drift series used by the examples.

    Returns a dict with keys:

    * ``"uv_virtual_drift"``: 500-row univariate series with 4 virtual shifts (``event``).
    * ``"uv_vct_real_drift"``: 500-row univariate series with virtual mean shift + real drift.
    * ``"uv_vdp_real_drift"``: 500-row univariate series with virtual variance shift + real drift.
    * ``"mv_real_drift"``: 500-row bivariate series with pure real drift (XOR flip).
    * ``"mv_vct_real_drift"``: 500-row bivariate series with mean shift + real drift.
    * ``"mv_vdp_real_drift"``: 500-row bivariate series with variance shift + real drift.
    * ``"uv_error_real_drift"``: 500-row binary stream of prediction errors (``error``:
      1 = wrong prediction, 0 = correct). The error rate rises from 10% to 50% at row
      250 (real drift), the input expected by error-based detectors such as DDM.
    * ``"mv_recurrent_drift"``: 900-row bivariate stream (``x1``, ``x2``) with recurring
      regimes A -> B -> A, three batches of 100 rows each (``regime``). Regime B shifts
      ``x1`` by +0.8 and flips the decision boundary (``target``: ``x2 > 0.3`` in A,
      ``x2 < -0.3`` in B), so a model trained for A does not fit B.

    Porting:
        The series are generated here with NumPy's PRNG (``seed=1``) and exported to R
        heimdall as CSV files (``data-gen/st_drift_examples/``), from which
        ``data-gen/data_gen_st_examples.R`` builds ``data/st_drift_examples.RData``. Both
        packages therefore ship identical data. Fidelity: exact.
    """
    examples: dict[str, pd.DataFrame] = {}

    # 1. uv_virtual_drift (deterministic)
    n_seg = 100
    t = np.arange(1, n_seg + 1, dtype=float)
    x = np.concatenate(
        [
            np.sin(t / np.pi),
            2.0 * np.sin(t / np.pi),
            10.0 + np.sin(t / np.pi),
            10.0 - (10.0 / n_seg) * t + np.sin(t / np.pi) / 2.0,
            np.sin(t / np.pi) / 2.0,
        ]
    )
    event = np.zeros(x.size, dtype=bool)
    event[[99, 199, 299, 399]] = True
    examples["uv_virtual_drift"] = pd.DataFrame({"serie": x, "event": event})

    n = 500
    half = n // 2
    idx = np.arange(1, n + 1, dtype=int)
    drift_col = np.zeros(n, dtype=int)
    drift_col[half - 1] = 1

    # 2. uv_vct_real_drift
    rng = np.random.default_rng(seed)
    s = rng.standard_normal(n)
    s_before = s[:half].copy()
    s_after = s[half:].copy() + 10.0
    target = np.concatenate([s_before < 0.0, s_after > 10.0])
    examples["uv_vct_real_drift"] = pd.DataFrame(
        {"serie": np.concatenate([s_before, s_after]), "target": target, "i": idx, "drift": drift_col}
    )

    # 3. uv_vdp_real_drift
    rng = np.random.default_rng(seed)
    s = rng.standard_normal(n)
    s_before = s[:half].copy()
    s_after = rng.normal(0.0, 10.0, size=half)
    target = np.concatenate([s_before > 0.0, s_after < 0.0])
    examples["uv_vdp_real_drift"] = pd.DataFrame(
        {"serie": np.concatenate([s_before, s_after]), "target": target, "i": idx, "drift": drift_col}
    )

    # 4. mv_real_drift
    rng = np.random.default_rng(seed)
    s1 = rng.standard_normal(n)
    s2 = rng.standard_normal(n)
    t_before = ((s1[:half] > 0) & (s2[:half] > 0)) | ((s1[:half] < 0) & (s2[:half] < 0))
    t_after = ((s1[half:] < 0) & (s2[half:] > 0)) | ((s1[half:] > 0) & (s2[half:] < 0))
    examples["mv_real_drift"] = pd.DataFrame(
        {
            "serie1": s1,
            "serie2": s2,
            "target": np.concatenate([t_before, t_after]),
            "i": idx,
            "drift": drift_col,
        }
    )

    # 5. mv_vct_real_drift
    rng = np.random.default_rng(seed)
    s1 = rng.standard_normal(n)
    s2 = rng.standard_normal(n)
    t_before = ((s1[:half] > 0) & (s2[:half] > 0)) | ((s1[:half] < 0) & (s2[:half] < 0))
    t_after = ((s1[half:] < 0) & (s2[half:] > 0)) | ((s1[half:] > 0) & (s2[half:] < 0))
    s1_out = np.concatenate([s1[:half], s1[half:] + 15.0])
    s2_out = np.concatenate([s2[:half], s2[half:] + 15.0])
    examples["mv_vct_real_drift"] = pd.DataFrame(
        {
            "serie1": s1_out,
            "serie2": s2_out,
            "target": np.concatenate([t_before, t_after]),
            "i": idx,
            "drift": drift_col,
        }
    )

    # 6. mv_vdp_real_drift
    rng = np.random.default_rng(seed)
    s1 = rng.standard_normal(n)
    s2 = rng.standard_normal(n)
    t_before = ((s1[:half] > 0) & (s2[:half] > 0)) | ((s1[:half] < 0) & (s2[:half] < 0))
    t_after = ((s1[half:] < 0) & (s2[half:] > 0)) | ((s1[half:] > 0) & (s2[half:] < 0))
    s1_out = np.concatenate([s1[:half], rng.normal(0.0, 2.0, size=half)])
    s2_out = np.concatenate([s2[:half], rng.normal(0.0, 2.0, size=half)])
    examples["mv_vdp_real_drift"] = pd.DataFrame(
        {
            "serie1": s1_out,
            "serie2": s2_out,
            "target": np.concatenate([t_before, t_after]),
            "i": idx,
            "drift": drift_col,
        }
    )

    # 7. uv_error_real_drift: error stream of a classifier that degrades after the drift
    rng = np.random.default_rng(seed)
    error_rate = np.where(idx <= half, 0.1, 0.5)
    error = (rng.random(n) < error_rate).astype(int)
    examples["uv_error_real_drift"] = pd.DataFrame(
        {"error": error, "i": idx, "drift": drift_col}
    )

    # 8. mv_recurrent_drift: recurring regimes A -> B -> A, 3 batches of 100 rows each
    rng = np.random.default_rng(seed)
    parts = []
    for regime in ["A"] * 3 + ["B"] * 3 + ["A"] * 3:
        x1 = rng.uniform(-1, 1, 100) + (0.8 if regime == "B" else 0.0)
        x2 = rng.uniform(-1, 1, 100)
        positive = (x2 > 0.3) if regime == "A" else (x2 < -0.3)
        parts.append(pd.DataFrame({"x1": x1, "x2": x2, "target": positive, "regime": regime}))
    examples["mv_recurrent_drift"] = pd.concat(parts, ignore_index=True)

    return examples
