"""Internal helpers shared by dalheimdall detectors and workflows.

Mirrors ``utils.R`` from the R ``heimdall`` package.
"""
from __future__ import annotations

import math
import warnings
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats


def check_probability(value: Any, name: str) -> float:
    """Validate a probability-like parameter in [0, 1]."""
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        raise TypeError(f"{name} must be a single numeric value")
    val = float(value)
    if math.isnan(val) or val < 0.0 or val > 1.0:
        raise ValueError(f"{name} must be between 0 and 1")
    return val


def check_number(value: Any, name: str, min_value: float = -math.inf) -> float:
    """Validate a finite numeric parameter >= min_value."""
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        raise TypeError(f"{name} must be a single finite numeric value")
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"{name} must be a single finite numeric value")
    if val < min_value:
        raise ValueError(f"{name} must be greater than or equal to {min_value}")
    return val


def check_positive_integer(value: Any, name: str, min_value: int = 1) -> int:
    """Validate an integer-like parameter >= min_value."""
    val = check_number(value, name, min_value=float(min_value))
    if val != math.floor(val):
        raise ValueError(f"{name} must be a whole number")
    return int(val)


def check_target_feat(
    target_feat: str | Sequence[str] | None,
    *,
    multiple: bool = False,
) -> str | list[str] | None:
    """Validate monitored feature name(s)."""
    if target_feat is None:
        return None
    if multiple:
        if isinstance(target_feat, str):
            return [target_feat]
        if (
            not isinstance(target_feat, Sequence)
            or len(target_feat) == 0
            or any(not isinstance(c, str) for c in target_feat)
        ):
            raise ValueError("target_feat must be None or a sequence of column names")
        return list(target_feat)
    if not isinstance(target_feat, str):
        raise TypeError("target_feat must be None or a single column name")
    return target_feat


def check_window_type(window_type: str) -> str:
    """Validate window policy ('sliding' or 'anchored'; maps legacy 'fixed'/'moving')."""
    if not isinstance(window_type, str):
        raise TypeError("window_type must be a single string value")
    legacy = {"fixed": "sliding", "moving": "anchored"}
    if window_type in legacy:
        mapped = legacy[window_type]
        warnings.warn(
            f"window_type = '{window_type}' is deprecated; use '{mapped}' instead.",
            DeprecationWarning,
            stacklevel=3,
        )
        return mapped
    if window_type not in ("sliding", "anchored"):
        raise ValueError(f"window_type must be 'sliding' or 'anchored', got '{window_type}'")
    return window_type


def trim_window(window: Any, window_size: int, window_type: str) -> Any:
    """Drop the oldest observations when window_type == 'sliding'."""
    if window_type != "sliding":
        return window
    if isinstance(window, pd.DataFrame):
        if len(window) <= window_size:
            return window
        return window.iloc[-window_size:].reset_index(drop=True)
    if isinstance(window, np.ndarray):
        if window.shape[0] <= window_size:
            return window
        return window[-window_size:]
    if len(window) <= window_size:
        return window
    return window[-window_size:]


def initial_window(data: Any, window_size: int, window_type: str = "sliding") -> list[float]:
    """Build initial univariate finite float window from optional warm-start data."""
    if data is None:
        return []
    arr = np.asarray(data, dtype=float).ravel()
    arr = arr[np.isfinite(arr)]
    vals = arr.tolist()
    return trim_window(vals, window_size, window_type)


def select_stream(data: Any, target_feat: str | None = None, where: str = "fit") -> np.ndarray:
    """Pick the monitored 1D stream from a DataFrame, ndarray, Series, or sequence."""
    if isinstance(data, pd.DataFrame):
        if target_feat is not None:
            if target_feat not in data.columns:
                raise ValueError(
                    f"{where}: the monitored feature '{target_feat}' is not in the data"
                )
            return data[target_feat].to_numpy()
        if data.shape[1] == 1:
            return data.iloc[:, 0].to_numpy()
        raise ValueError(
            f"{where}: the data has {data.shape[1]} columns; set 'target_feat' to choose the monitored one"
        )
    if isinstance(data, pd.Series):
        if target_feat is not None and data.index.dtype == object and target_feat in data.index:
            return np.asarray([data[target_feat]])
        return data.to_numpy()
    if isinstance(data, Mapping):
        if target_feat is not None:
            if target_feat not in data:
                raise ValueError(
                    f"{where}: the monitored feature '{target_feat}' is not in the data"
                )
            return np.asarray([data[target_feat]])
        if len(data) == 1:
            return np.asarray([next(iter(data.values()))])
        raise ValueError(
            f"{where}: the data has {len(data)} columns; set 'target_feat' to choose the monitored one"
        )
    if isinstance(data, np.ndarray) and data.ndim == 2:
        if data.shape[1] == 1:
            return data[:, 0]
        if data.shape[0] == 1 and target_feat is None:
            return data.ravel()
        raise ValueError(
            f"{where}: the data has {data.shape[1]} columns; set 'target_feat' to choose the monitored one"
        )
    if np.isscalar(data):
        return np.asarray([data])
    return np.asarray(list(data))


def as_scalar(value: Any, target_feat: str | None = None) -> float:
    """Coerce an incoming observation to a single float (non-finite -> NaN)."""
    if value is None:
        return math.nan
    arr = select_stream(value, target_feat=target_feat, where="update_state")
    if arr.size == 0:
        return math.nan
    if arr.size != 1:
        raise ValueError(f"update_state expects a single observation, got {arr.size} values")
    item = arr.item()
    if item is None or (isinstance(item, float) and math.isnan(item)) or pd.isna(item):
        return math.nan
    if isinstance(item, (bool, np.bool_)):
        return 1.0 if bool(item) else 0.0
    if isinstance(item, str):
        if item == "TRUE" or item == "True":
            return 1.0
        if item == "FALSE" or item == "False":
            return 0.0
        try:
            num = float(item)
        except ValueError as exc:
            raise ValueError(f"update_state: '{item}' is not a numeric observation") from exc
        item = num
    if not isinstance(item, (int, float, np.number)):
        raise TypeError("update_state expects a numeric observation")
    val = float(item)
    if math.isinf(val):
        warnings.warn(
            "update_state: a non-finite observation was treated as missing",
            RuntimeWarning,
            stacklevel=3,
        )
        return math.nan
    return val


def as_error(value: Any) -> float:
    """Coerce an error-stream observation to 0.0 or 1.0 (missing -> 0.0)."""
    val = as_scalar(value)
    if math.isnan(val):
        return 0.0
    if val not in (0.0, 1.0):
        raise ValueError(
            f"error-based detectors expect 1 (error) or 0 (correct prediction), got {val}"
        )
    return val


def as_binary(x: Any, name: str = "x") -> np.ndarray:
    """Coerce binary labels to a 1D float/object array of booleans with NaN preserved.

    Returns a tuple ``(values, valid_mask)``? No: returns a pandas BooleanArray-compatible
    1D numpy object/float array? Better: returns ``np.ndarray`` of dtype ``object`` where
    entries are ``True``, ``False``, or ``np.nan`` if missing, or dtype ``bool`` when no NA.
    """
    if isinstance(x, pd.DataFrame):
        if x.shape[1] == 0:
            return np.asarray([], dtype=bool)
        vals = x.iloc[:, 0].to_numpy()
    elif isinstance(x, pd.Series):
        vals = x.to_numpy()
    elif np.isscalar(x):
        vals = np.asarray([x])
    else:
        vals = np.asarray(list(x))

    if vals.size == 0:
        return np.asarray([], dtype=bool)

    na_mask = pd.isna(vals)
    non_na = vals[~na_mask]

    if non_na.size == 0:
        return np.full(vals.size, np.nan, dtype=float)

    if vals.dtype == bool or all(isinstance(v, (bool, np.bool_)) for v in non_na):
        out = np.empty(vals.size, dtype=object)
        out[na_mask] = np.nan
        out[~na_mask] = [bool(v) for v in non_na]
        return out if na_mask.any() else out.astype(bool)

    if all(isinstance(v, (int, float, np.number)) and not isinstance(v, bool) for v in non_na):
        nums = np.asarray(non_na, dtype=float)
        if np.all(np.isin(nums, [0.0, 1.0])):
            out = np.empty(vals.size, dtype=object)
            out[na_mask] = np.nan
            out[~na_mask] = (nums == 1.0).tolist()
            return out if na_mask.any() else out.astype(bool)

    if all(isinstance(v, str) for v in non_na):
        valid_strs = {"TRUE", "FALSE", "True", "False", "1", "0"}
        if all(v in valid_strs for v in non_na):
            out = np.empty(vals.size, dtype=object)
            out[na_mask] = np.nan
            out[~na_mask] = [v in ("TRUE", "True", "1") for v in non_na]
            return out if na_mask.any() else out.astype(bool)

    raise ValueError(f"{name} must hold binary labels (True/False or 1/0)")


def check_same_length(y_pred: Any, y_true: Any) -> None:
    """Ensure predictions and labels have the same length."""
    p = np.asarray(y_pred).ravel()
    t = np.asarray(y_true).ravel()
    if p.size != t.size:
        raise ValueError(f"y_pred has {p.size} values but y_true has {t.size}")


def select_features(
    value: Any,
    target_feat: Sequence[str] | None = None,
    where: str = "update_state",
) -> dict[str, float]:
    """Select monitored columns of a single multivariate observation as {col: float}."""
    if isinstance(value, pd.DataFrame):
        if len(value) != 1:
            raise ValueError(f"{where} expects a single observation (one row)")
        row_df = value.iloc[[0]]
    elif isinstance(value, pd.Series):
        row_df = value.to_frame().T
    elif isinstance(value, Mapping):
        row_df = pd.DataFrame([dict(value)])
    elif isinstance(value, np.ndarray):
        arr = np.asarray(value)
        if arr.ndim == 2:
            if arr.shape[0] != 1:
                raise ValueError(f"{where} expects a single observation (one row)")
            arr = arr[0]
        cols = [f"V{i + 1}" for i in range(arr.size)]
        row_df = pd.DataFrame([arr.tolist()], columns=cols)
    elif np.isscalar(value):
        row_df = pd.DataFrame([[value]], columns=["V1"])
    else:
        vals = list(value)
        cols = [f"V{i + 1}" for i in range(len(vals))]
        row_df = pd.DataFrame([vals], columns=cols)

    if target_feat is None:
        selected_cols = [
            c
            for c in row_df.columns
            if pd.api.types.is_numeric_dtype(row_df[c]) or pd.api.types.is_bool_dtype(row_df[c])
        ]
    else:
        missing = [c for c in target_feat if c not in row_df.columns]
        if missing:
            raise ValueError(
                f"{where}: the monitored features are not in the data: {', '.join(missing)}"
            )
        selected_cols = list(target_feat)

    result: dict[str, float] = {}
    for col in selected_cols:
        raw = row_df[col].iloc[0]
        if pd.isna(raw):
            result[col] = math.nan
        else:
            try:
                v = float(raw)
                result[col] = math.nan if math.isinf(v) else v
            except (TypeError, ValueError):
                result[col] = math.nan
    return result


def levene_pvalue(values: Sequence[float], group: Sequence[Any]) -> float:
    """Levene's test for homogeneity of variance (Brown-Forsythe, median-centred)."""
    vals = np.asarray(values, dtype=float)
    grp = np.asarray(group)
    keep = ~np.isnan(vals) & ~pd.isna(grp)
    vals = vals[keep]
    grp = grp[keep]
    unique_groups = np.unique(grp)
    k = unique_groups.size
    n = vals.size
    if k < 2 or n <= k:
        return math.nan

    samples = [vals[grp == g] for g in unique_groups]
    z_samples = [np.abs(s - np.median(s)) for s in samples]
    z_all = np.concatenate(z_samples)
    z_mean = float(np.mean(z_all))

    between = sum(s.size * (float(np.mean(s)) - z_mean) ** 2 for s in z_samples)
    within = sum(float(np.sum((s - float(np.mean(s))) ** 2)) for s in z_samples)
    if not math.isfinite(within) or within <= 0.0:
        return math.nan

    f_stat = (between / (k - 1)) / (within / (n - k))
    return float(scipy_stats.f.sf(f_stat, dfn=k - 1, dfd=n - k))


def column_pvalues(history: pd.DataFrame, recent: pd.DataFrame, test: str) -> dict[str, float]:
    """Apply a two-sample test column by column to shared columns of history and recent."""
    features = [c for c in history.columns if c in recent.columns]
    result: dict[str, float] = {}
    for feat in features:
        h = history[feat].dropna().to_numpy(dtype=float)
        r = recent[feat].dropna().to_numpy(dtype=float)
        if h.size == 0 or r.size == 0:
            result[feat] = math.nan
            continue
        try:
            if test == "mann_whitney":
                p_val = float(scipy_stats.mannwhitneyu(h, r, alternative="two-sided").pvalue)
            elif test == "kolmogorov_smirnov":
                p_val = float(scipy_stats.ks_2samp(h, r).pvalue)
            elif test == "levene":
                vals = np.concatenate([h, r])
                grp = np.array(["History"] * h.size + ["Recent"] * r.size)
                p_val = levene_pvalue(vals, grp)
            else:
                raise ValueError(f"unknown test '{test}'")
        except ValueError:
            p_val = math.nan
        result[feat] = p_val
    return result


def bonferroni_pvalue(p_values: Mapping[str, float] | Iterable[float]) -> float:
    """Combine p-values with a Bonferroni correction."""
    vals = p_values.values() if isinstance(p_values, Mapping) else p_values
    clean = [float(p) for p in vals if p is not None and not math.isnan(float(p))]
    if not clean:
        return math.nan
    return min(1.0, min(clean) * len(clean))


def _as_output_row(value: Any) -> dict[str, Any] | None:
    if value is None:
        return None
    if isinstance(value, pd.DataFrame):
        if len(value) == 0:
            return None
        return value.iloc[0].to_dict()
    if isinstance(value, pd.Series):
        return value.to_dict()
    if isinstance(value, Mapping):
        return dict(value)
    if isinstance(value, (list, tuple, np.ndarray)):
        arr = np.asarray(value).ravel()
        return {f"V{i + 1}": arr[i].item() for i in range(arr.size)}
    return {"V1": value}


def as_drifter_output(
    collected: Sequence[Any],
    output_names: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Gather per-observation diagnostics collected during ``fit()`` into a DataFrame."""
    rows = [_as_output_row(item) for item in collected]
    present = [r for r in rows if r is not None]
    if not present:
        return pd.DataFrame(index=range(len(collected)))

    columns: list[str] = []
    for row in present:
        for key in row:
            if key not in columns:
                columns.append(key)

    data = {
        col: [row[col] if (row is not None and col in row) else np.nan for row in rows]
        for col in columns
    }
    df = pd.DataFrame(data)
    if output_names is not None and df.shape[1] == len(output_names):
        df.columns = list(output_names)
    return df


def fit_vector_stream(
    obj: Any,
    data: Any,
    output_names: Sequence[str] | None = None,
) -> Any:
    """Feed a univariate stream to a detector, one observation at a time."""
    stream = select_stream(data, target_feat=getattr(obj, "target_feat", None), where="fit")
    if stream.size == 0:
        raise ValueError("fit: 'data' must contain at least one observation")

    obj.drifter_output = None
    collected: list[Any] = []
    for val in stream:
        obj.last_drifter_output = None
        obj.update_state(val)
        collected.append(obj.last_drifter_output)

    obj.drifter_output = as_drifter_output(collected, output_names=output_names)
    return obj


def fit_row_stream(
    obj: Any,
    data: Any,
    output_names: Sequence[str] | None = None,
) -> Any:
    """Feed a multivariate stream to a detector, one row at a time."""
    df = data if isinstance(data, pd.DataFrame) else pd.DataFrame(data)
    if len(df) == 0:
        raise ValueError("fit: 'data' must contain at least one row")

    obj.drifter_output = None
    collected: list[Any] = []
    for i in range(len(df)):
        obj.last_drifter_output = None
        obj.update_state(df.iloc[[i]])
        collected.append(obj.last_drifter_output)

    obj.drifter_output = as_drifter_output(collected, output_names=output_names)
    return obj


def keep_last_rows(data: pd.DataFrame | None, max_rows: int | None = None) -> pd.DataFrame | None:
    """Keep only the most recent ``max_rows`` rows of a DataFrame."""
    if data is None or max_rows is None or len(data) <= max_rows:
        return data
    return data.iloc[-max_rows:].reset_index(drop=True)


def bind_rows_fill(
    first: pd.DataFrame | None,
    second: pd.DataFrame | None,
) -> pd.DataFrame | None:
    """Stack two diagnostic DataFrames, aligning columns and filling missing ones with NaN."""
    if first is None:
        return second
    if second is None:
        return first
    if first.shape[1] == 0 and second.shape[1] == 0:
        return pd.DataFrame(index=range(len(first) + len(second)))
    return pd.concat([first, second], ignore_index=True, sort=False)


def one_hot_fit(data: pd.DataFrame) -> dict[str, Any]:
    """Learn a one-hot encoding for a DataFrame (mirrors ``.one_hot_fit`` in R)."""
    df = data if isinstance(data, pd.DataFrame) else pd.DataFrame(data)
    column_levels: dict[str, list[str] | None] = {}
    separators: dict[str, str] = {}
    for col in df.columns:
        series = df[col]
        if isinstance(series.dtype, pd.CategoricalDtype):
            column_levels[col] = [str(lv) for lv in series.cat.categories]
            separators[col] = "."
        elif pd.api.types.is_bool_dtype(series):
            column_levels[col] = ["FALSE", "TRUE"]
            separators[col] = ""
        elif pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series):
            vals = sorted({str(v) for v in series.dropna().unique()})
            column_levels[col] = vals
            separators[col] = ""
        else:
            column_levels[col] = None
            separators[col] = ""

    encoder: dict[str, Any] = {
        "columns": list(df.columns),
        "levels": column_levels,
        "separators": separators,
    }
    template, origin = _one_hot_apply_with_origin(encoder, df.iloc[:0])
    encoder["feat_names"] = list(template.columns)
    encoder["origin"] = origin
    return encoder


def _one_hot_apply_with_origin(
    encoder: dict[str, Any],
    data: pd.DataFrame,
) -> tuple[pd.DataFrame, list[str]]:
    df = data if isinstance(data, pd.DataFrame) else pd.DataFrame(data)
    missing = [c for c in encoder["columns"] if c not in df.columns]
    if missing:
        raise ValueError(f"the data is missing the columns: {', '.join(missing)}")

    encoded: dict[str, np.ndarray] = {}
    origin: list[str] = []
    n = len(df)
    for col in encoder["columns"]:
        levels = encoder["levels"][col]
        series = df[col]
        if levels is None:
            encoded[col] = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
            origin.append(col)
        else:
            sep = encoder["separators"][col]
            if pd.api.types.is_bool_dtype(series):
                str_vals = np.where(series.to_numpy(dtype=bool), "TRUE", "FALSE")
                na_mask = np.zeros(n, dtype=bool)
            else:
                na_mask = pd.isna(series).to_numpy()
                str_vals = series.astype(str).to_numpy()
            for lv in levels:
                arr = (str_vals == lv).astype(float)
                if na_mask.any():
                    arr[na_mask] = np.nan
                encoded[f"{col}{sep}{lv}"] = arr
                origin.append(col)

    out = pd.DataFrame(encoded, index=range(n))
    return out, origin


def one_hot_apply(encoder: dict[str, Any], data: pd.DataFrame) -> pd.DataFrame:
    """Apply a one-hot encoding learned by :func:`one_hot_fit`."""
    out, _ = _one_hot_apply_with_origin(encoder, data)
    return out
