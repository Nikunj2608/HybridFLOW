from __future__ import annotations

import math
import logging
from typing import Optional, Tuple

import numpy as np
import pandas as pd

try:
    from . import telemetry as telemetry_mod
except Exception:  # pragma: no cover
    telemetry_mod = None  # type: ignore

logger = logging.getLogger("hybridflow.features")


# ---------------------------
# Binning utilities
# ---------------------------

def bin_cpu_load(pct: Optional[float]) -> Optional[int]:
    if pct is None or (isinstance(pct, float) and math.isnan(pct)):
        return None
    if pct < 30:
        return 0
    if pct <= 70:
        return 1
    return 2


def bin_gpu_load(pct: Optional[float]) -> Optional[int]:
    if pct is None or (isinstance(pct, float) and math.isnan(pct)):
        return None
    if pct < 20:
        return 0
    if pct <= 80:
        return 1
    return 2


def bin_gpu_mem_free(free_mb: Optional[float], total_mb: Optional[float]) -> Optional[int]:
    if free_mb is None or total_mb is None:
        return None
    if isinstance(free_mb, float) and math.isnan(free_mb):
        return None
    if isinstance(total_mb, float) and math.isnan(total_mb):
        return None
    if total_mb <= 0:
        return None
    frac = float(free_mb) / float(total_mb)
    # low/med/high by fraction of free VRAM
    if frac < 0.20:
        return 0
    if frac <= 0.50:
        return 1
    return 2


def bin_gpu_temp(temp_c: Optional[float]) -> Optional[int]:
    if temp_c is None or (isinstance(temp_c, float) and math.isnan(temp_c)):
        return None
    if temp_c < 70:
        return 0
    if temp_c <= 85:
        return 1
    return 2


# ---------------------------
# Feature engineering
# ---------------------------

def _normalize_dtype(x: Optional[str]) -> Optional[str]:
    if x is None:
        return None
    s = str(x).strip().lower()
    if s in {"fp32", "float32", "single"}:
        return "fp32"
    if s in {"fp16", "float16", "half"}:
        return "fp16"
    if s in {"int8", "i8"}:
        return "int8"
    if s in {"bf16", "bfloat16"}:
        return "bf16"
    return s


def engineer_task_features(df: pd.DataFrame) -> pd.DataFrame:
    """Engineer task features from raw columns.

    Expected input columns (any reasonable casing accepted):
    - operation_type (or op_type)
    - size_elements OR log_size (if log_size already precomputed it will be used)
    - dtype

    Output columns:
    - op_type__* one-hot
    - log_size (log10(size_elements+1))
    - dtype__* one-hot
    """
    work = df.copy()

    # Column normalization
    col_map = {c.lower(): c for c in work.columns}
    op_col = col_map.get("operation_type") or col_map.get("op_type")
    size_col = col_map.get("size_elements") or col_map.get("size")
    log_size_col = col_map.get("log_size")
    dtype_col = col_map.get("dtype")

    if op_col is None:
        raise KeyError("Missing required column: operation_type/op_type")
    if size_col is None and log_size_col is None:
        raise KeyError("Missing required column: size_elements/size or log_size")
    if dtype_col is None:
        raise KeyError("Missing required column: dtype")

    # log_size
    if log_size_col is not None and size_col is None:
        # Use provided log_size directly
        work["log_size"] = work[log_size_col].astype(float)
    elif size_col is not None:
        work["log_size"] = np.log10(work[size_col].astype(float).clip(lower=0) + 1.0)
    else:
        # Both missing should have been caught earlier
        raise KeyError("Missing required column: size_elements/size or log_size")

    # op_type one-hot
    work["op_type"] = work[op_col].astype(str)
    op_dummies = pd.get_dummies(work["op_type"], prefix="op_type", prefix_sep="__")

    # dtype normalize + one-hot
    work["dtype_norm"] = work[dtype_col].map(_normalize_dtype)
    dtype_dummies = pd.get_dummies(work["dtype_norm"], prefix="dtype", prefix_sep="__")

    feat = pd.concat([work[["log_size"]], op_dummies, dtype_dummies], axis=1)
    return feat


def engineer_system_features(
    df: pd.DataFrame, vram_total_mb: Optional[float] = None
) -> pd.DataFrame:
    """Engineer system features by binning.

    Input columns (optional/used if present):
    - cpu_load_pct
    - gpu_load_pct
    - gpu_mem_free_mb
    - gpu_mem_total_mb (preferred if provided)
    - gpu_temp_c

    Returns DataFrame with columns:
    - cpu_load_bin, gpu_load_bin, gpu_mem_bin, gpu_temp_bin
    Missing inputs produce NaNs for the corresponding bins.
    """
    work = df.copy()
    col = {c.lower(): c for c in work.columns}

    cpu_col = col.get("cpu_load_pct")
    gpu_col = col.get("gpu_load_pct")
    free_col = col.get("gpu_mem_free_mb")
    used_col = col.get("gpu_mem_used_mb")
    total_col = col.get("gpu_mem_total_mb")
    temp_col = col.get("gpu_temp_c")

    # Resolve total VRAM if needed
    resolved_total = None
    if total_col is not None:
        # If row-wise totals exist, we'll use them individually later
        pass
    else:
        resolved_total = vram_total_mb
        if resolved_total is None and telemetry_mod is not None:
            try:
                resolved_total = telemetry_mod.get_total_vram_mb()
            except Exception:
                resolved_total = None

    out = pd.DataFrame(index=work.index)
    # CPU
    if cpu_col is not None:
        out["cpu_load_bin"] = work[cpu_col].apply(bin_cpu_load)
    else:
        out["cpu_load_bin"] = np.nan
    # GPU load
    if gpu_col is not None:
        out["gpu_load_bin"] = work[gpu_col].apply(bin_gpu_load)
    else:
        out["gpu_load_bin"] = np.nan
    # GPU mem
    # Determine free memory series prioritizing explicit free, then total-used
    if free_col is not None:
        free_series = work[free_col]
        total_series = work[total_col] if total_col is not None else None
    elif used_col is not None and total_col is not None:
        free_series = work[total_col].astype(float) - work[used_col].astype(float)
        total_series = work[total_col]
    else:
        free_series = None
        total_series = None

    if free_series is not None:
        if total_series is not None:
            out["gpu_mem_bin"] = [
                bin_gpu_mem_free(f, t) for f, t in zip(free_series, total_series)
            ]
        else:
            out["gpu_mem_bin"] = free_series.apply(
                lambda f: bin_gpu_mem_free(f, resolved_total)
            )
    else:
        out["gpu_mem_bin"] = np.nan
    # GPU temp
    if temp_col is not None:
        out["gpu_temp_bin"] = work[temp_col].apply(bin_gpu_temp)
    else:
        out["gpu_temp_bin"] = np.nan

    return out


def compute_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Compute training labels from performance columns.

    Required columns:
    - cpu_runtime_ms
    - gpu_runtime_ms
    - transfer_time_ms

    Returns columns:
    - gpu_total_time
    - winner (0 CPU, 1 GPU)
    """
    work = df.copy()
    col = {c.lower(): c for c in work.columns}

    cpu_ms = col.get("cpu_runtime_ms")
    gpu_ms = col.get("gpu_runtime_ms")
    xfer_ms = col.get("transfer_time_ms")

    if cpu_ms is None or gpu_ms is None or xfer_ms is None:
        raise KeyError("Missing performance columns: cpu_runtime_ms, gpu_runtime_ms, transfer_time_ms")

    labels = pd.DataFrame(index=work.index)
    labels["gpu_total_time"] = work[gpu_ms].astype(float) + work[xfer_ms].astype(float)
    labels["winner"] = (labels["gpu_total_time"] < work[cpu_ms].astype(float)).astype(int)
    return labels


def engineer_dataset(
    df: pd.DataFrame, vram_total_mb: Optional[float] = None, include_labels: bool = True
) -> Tuple[pd.DataFrame, Optional[pd.DataFrame]]:
    """Engineer task + system features, and optional labels.

    Returns (features_df, labels_df|None)
    """
    task = engineer_task_features(df)
    system = engineer_system_features(df, vram_total_mb=vram_total_mb)
    features = pd.concat([task, system], axis=1)
    labels = compute_labels(df) if include_labels else None
    return features, labels
