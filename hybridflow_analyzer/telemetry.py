from __future__ import annotations

import psutil
from typing import Dict, Optional

try:
    import pynvml
    _NVML_AVAILABLE = True
except Exception:  # pragma: no cover
    _NVML_AVAILABLE = False

from .features import (
    bin_cpu_load,
    bin_gpu_load,
    bin_gpu_mem_free,
    bin_gpu_temp,
)


def ensure_nvml_initialized() -> None:
    if not _NVML_AVAILABLE:
        raise RuntimeError("pynvml is not installed. Install it to enable GPU telemetry.")
    try:
        pynvml.nvmlInit()
    except Exception:
        # Might already be initialized
        pass


def get_total_vram_mb(device_index: int = 0) -> Optional[float]:
    if not _NVML_AVAILABLE:
        return None
    ensure_nvml_initialized()
    h = pynvml.nvmlDeviceGetHandleByIndex(device_index)
    info = pynvml.nvmlDeviceGetMemoryInfo(h)
    return info.total / (1024.0 * 1024.0)


def get_gpu_stats(device_index: int = 0) -> Dict[str, float]:
    """Return a snapshot of GPU stats for one device.

    Keys: gpu_load_pct, gpu_mem_free_mb, gpu_mem_total_mb, gpu_temp_c
    """
    if not _NVML_AVAILABLE:
        return {
            "gpu_load_pct": float("nan"),
            "gpu_mem_free_mb": float("nan"),
            "gpu_mem_total_mb": float("nan"),
            "gpu_temp_c": float("nan"),
        }
    ensure_nvml_initialized()
    h = pynvml.nvmlDeviceGetHandleByIndex(device_index)
    util = pynvml.nvmlDeviceGetUtilizationRates(h)
    mem = pynvml.nvmlDeviceGetMemoryInfo(h)
    temp = pynvml.nvmlDeviceGetTemperature(h, pynvml.NVML_TEMPERATURE_GPU)
    return {
        "gpu_load_pct": float(util.gpu),
        "gpu_mem_free_mb": mem.free / (1024.0 * 1024.0),
        "gpu_mem_total_mb": mem.total / (1024.0 * 1024.0),
        "gpu_temp_c": float(temp),
    }


def snapshot_system_bins(device_index: int = 0) -> Dict[str, Optional[int]]:
    cpu_pct = float(psutil.cpu_percent(interval=0.1))
    gpu = get_gpu_stats(device_index=device_index)
    return {
        "cpu_load_bin": bin_cpu_load(cpu_pct),
        "gpu_load_bin": bin_gpu_load(gpu.get("gpu_load_pct")),
        "gpu_mem_bin": bin_gpu_mem_free(gpu.get("gpu_mem_free_mb"), gpu.get("gpu_mem_total_mb")),
        "gpu_temp_bin": bin_gpu_temp(gpu.get("gpu_temp_c")),
    }
