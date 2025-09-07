## Static C/C++ analysis → prediction → dispatch (end-to-end)

1) Analyze your C/C++/CUDA sources to extract ops
This emits JSON records with:
- `operation_type` (e.g., `matmul`, `conv2d`)
- `size_elements` (for GEMM: computed as M*N*K when integer literals are present)
- `dtype` (inferred for sgemm/hgemm/dgemm)

2) Predict CPU vs GPU for each callsite using your trained model
This produces `manifest.csv` with lines `id,decision` where decision is `CPU` or `GPU`.

3) Dispatch in C++ using the generated manifest
Include header `cpp/hybridflow_decider.h` and set the environment variable `HYBRIDFLOW_MANIFEST` to point to your manifest.

```cpp
# HybridFlow Static Code Analyzer (IICT Hackathon)

A lightweight, hackathon-ready static analyzer and feature engineering toolkit tailored to HybridFlow-style CPU/GPU decision problems. It extracts/engineers features from your dataset, snapshots system state (CPU/GPU) into bins, and offers optional static code analysis for Python and C/C++ (via LLVM/libclang) to infer operation metadata.

## What it does

- Feature engineering from dataset columns into the final feature set you specified:
  - Task features:
    - `op_type` (one-hot from `operation_type`)
    - `log_size = log10(size_elements + 1)`
    - `dtype` (one-hot, normalized to fp32/fp16/int8/bf16)
  - System features (binned):
    - `cpu_load_bin`: low(<30%), med(30–70%), high(>70%) → 0/1/2
    - `gpu_load_bin`: idle(<20%), med(20–80%), high(>80%) → 0/1/2
    - `gpu_mem_bin`: free VRAM fraction low(<20%), med(20–50%), high(>50%) → 0/1/2
    - `gpu_temp_bin`: safe(<70°C), warm(70–85°C), throttle(>85°C) → 0/1/2
- Label computation for training-only targets:
  - `gpu_total_time = gpu_runtime_ms + transfer_time_ms`
  - `winner = 1 if gpu_total_time < cpu_runtime_ms else 0`
- Optional static code analyzers:
  - Python AST analyzer: finds common ops (matmul/conv2d) and attempts to infer dtype and rough size.
  - C/C++ analyzer via LLVM/libclang: detects calls like `cublasGemmEx`, `cudnnConvolutionForward`, etc. (heuristic).
- CLI to run end-to-end on your `merged_dataset.csv` and to snapshot system bins.

## Why LLVM/libclang and static analysis?

- LLVM/libclang exposes a robust C/C++ AST for precise function-call discovery without executing code.
- It’s the standard way to statically inspect CUDA/C++ sources for GPU-kernel library usage (cuBLAS/cuDNN). We include a minimal, safe detector and keep it optional.
- For Python, we use the built-in `ast` module to detect typical compute ops from NumPy, PyTorch, and TensorFlow.

## Install (Windows PowerShell)

- Python 3.9–3.12 recommended.
- NVIDIA GPU (optional) for `pynvml` telemetry.

```powershell
# From the repo root
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt

# Optional: enable C/C++ analysis via LLVM/libclang
# 1) Install LLVM (e.g., from https://github.com/llvm/llvm-project/releases)
# 2) pip install libclang
# 3) Ensure libclang can locate the LLVM shared libraries (add to PATH if needed)
Run:

```powershell
```

> Note: `libclang` is optional. If unavailable, the `analyze-cpp` command will print a helpful error and other features still work.

## Dataset schema

Required input columns (case-insensitive where noted):
- Task:
  - `operation_type` (or `op_type`): e.g., matmul, conv2d, elementwise
  - `size_elements` (or `size`): total elements involved in the op
  - `dtype`: categorical (fp32/fp16/int8/bf16 supported; others mapped to string labels)
- System state (optional but recommended):
  - `cpu_load_pct`
  - `gpu_load_pct`
  - `gpu_mem_free_mb`
  - `gpu_mem_total_mb` (preferred; if absent we’ll try NVML, else leave NaN)
  - `gpu_temp_C`
- Performance labels (training only):
  - `cpu_runtime_ms`
  - `gpu_runtime_ms`
  - `transfer_time_ms`

Engineered outputs:
- Features
  - `log_size`
  - `op_type__*` (one-hot)
  - `dtype__*` (one-hot)
  - `cpu_load_bin`, `gpu_load_bin`, `gpu_mem_bin`, `gpu_temp_bin`
- Labels
  - `gpu_total_time`, `winner`

## CLI quickstart

Engineer features and labels from `merged_dataset.csv`:

```powershell
# From repo root
python -m hybridflow_analyzer.cli engineer-csv .\merged_dataset.csv -o .\engineered.csv
```

Snapshot current system bins (CPU/GPU 0):

```powershell
python -m hybridflow_analyzer.cli snapshot-system --gpu 0
```

Static analyze Python files for ops:

```powershell
python -m hybridflow_analyzer.cli analyze-python .\path\to\model.py
```

Static analyze C/C++ files via LLVM/libclang (optional):

```powershell
python -m hybridflow_analyzer.cli analyze-cpp .\src\kernels.cu --clang-args -x cuda --cuda-path C:\\Program Files\\NVIDIA GPU Computing Toolkit\\CUDA\\v12.2
```

## How each feature is engineered (minute details)

- `log_size`:
  - If your CSV already has `log_size`, it will be used as-is.
  - Otherwise computed as `log10(size_elements + 1)` in float64 to reduce skew; the +1 avoids log(0).
- `op_type`:
  - One-hot via pandas `get_dummies`. Column prefix: `op_type__*`.
  - Input sourced from `operation_type` or `op_type`.
- `dtype`:
  - Normalized to canonical set: {`fp32`, `fp16`, `int8`, `bf16`} using case-insensitive mapping (e.g., `float32` → `fp32`, `bfloat16` → `bf16`).
  - One-hot via pandas `get_dummies`. Column prefix: `dtype__*`.
- `cpu_load_bin`:
  - Thresholds: `<30` → 0, `30–70` → 1, `>70` → 2 (percent CPU usage from `cpu_load_pct`).
  - If missing, value is `NaN`.
- `gpu_load_bin`:
  - Thresholds: `<20` → 0, `20–80` → 1, `>80` → 2 (percent GPU usage from `gpu_load_pct`).
  - If missing, value is `NaN`.
- `gpu_mem_bin`:
  - Uses fraction `free_mb / total_mb`.
  - Thresholds: `<20%` → 0, `20–50%` → 1, `>50%` → 2.
  - If `gpu_mem_free_mb` is missing but `gpu_mem_used_mb` and `gpu_mem_total_mb` exist, we compute `free = total - used`.
  - If `gpu_mem_total_mb` is missing, we try NVML for a device-wide total; if not available, `NaN`.
- `gpu_temp_bin`:
  - Thresholds: `<70°C` → 0, `70–85°C` → 1, `>85°C` → 2.
  - If missing, `NaN`.

### Labels (training only)
- `gpu_total_time = gpu_runtime_ms + transfer_time_ms` (float64).
- `winner = 1 if gpu_total_time < cpu_runtime_ms else 0`, cast to `int`.

## Static code analyzers used

- Python AST analyzer (`hybridflow_analyzer/analyzers/python_ast.py`)
  - Based on the built-in `ast` module (pure static, no execution).
  - Detects calls to common ops:
    - Matmul-like: `numpy.matmul/dot`, `torch.matmul/mm/bmm`, `tf.matmul`, etc.
    - Conv-like: `torch.nn.functional.conv2d`, `tensorflow.nn.conv2d`.
  - Heuristics:
    - `dtype` inferred from `dtype=` keyword (when present) or dtype constants (e.g., `torch.float16`).
    - `size_elements` guessed from literal shape tuples/lists when present (product of first two dims).
  - Limitations: cannot fully infer dynamic tensor shapes or runtime paths.

- C/C++ analyzer via LLVM/libclang (`hybridflow_analyzer/analyzers/clang_cpp.py`)
  - Uses libclang Python bindings to traverse the AST and detect target function calls.
  - Functions recognized (extendable): `cublasGemmEx`, `cublasSgemm`, `cublasHgemm`, `cublasDgemm`, `cudnnConvolutionForward`, generic `gemm/matmul`.
  - How it works:
    - Parses translation units with given `--clang-args` to match your compile flags (include paths, `-std=c++17`, CUDA switches, etc.).
    - Walks call expressions; when a target symbol matches, records an op with type and source location.
  - Extracted fields:
    - `operation_type`: e.g., `matmul`, `conv2d`.
    - `size_elements`: for GEMM, estimates `M*N*K` when `m`, `n`, `k` are integer literals in the call.
    - `dtype`: inferred from function name for classic BLAS variants (`sgemm`→`fp32`, `hgemm`→`fp16`, `dgemm`→`fp64`); `GemmEx` left `null` unless enums parsed.
  - System-level note: This is static; no runtime GPU state is read. It complements dataset-driven features and telemetry.

## System-level considerations (crucial details)

- CPU load via `psutil.cpu_percent(interval=0.1)`: small 100ms sampling to keep the snapshot quick and representative.
- GPU stats via NVML (`pynvml`):
  - `gpu_load_pct`: NVML utilization (0–100%).
  - `gpu_mem_free_mb` and `gpu_mem_total_mb`: from NVML memory info; converted to MiB.
  - `gpu_temp_C`: NVML temperature reading.
  - Multi-GPU: we snapshot a single GPU index (default 0). Extend or aggregate as needed.
- Binning rationale: discretization stabilizes noisy instantaneous metrics and increases model robustness, particularly under cross-device variability (temperature curves, background loads, VRAM sizes).

## Extend/Customize

- Add more op detectors in both analyzers by extending the function-name tables.
- Refine dtype/size inference rules for your codebase patterns.
- Swap bin thresholds if your fleet behaves differently (e.g., tighter temp limits on small form factor GPUs).

## Minimal API

- `features.engineer_dataset(df, vram_total_mb=None, include_labels=True)` → `(features_df, labels_df|None)`
- `telemetry.snapshot_system_bins(device_index=0)` → `{cpu_load_bin, gpu_load_bin, gpu_mem_bin, gpu_temp_bin}`
- `analyzers.analyze_python_files(paths)` → list of `{operation_type, size_elements, dtype, source_file, line}`
- `analyzers.analyze_cpp_files(paths, clang_args=None)` → same shape (requires libclang)

## Try it with your dataset

```powershell
# 1) Activate env and install deps (see Install above)

# 2) Engineer features + labels
python -m hybridflow_analyzer.cli engineer-csv .\merged_dataset.csv -o .\engineered.csv

# 3) Snapshot current system bins for context (optional)
python -m hybridflow_analyzer.cli snapshot-system
```

## Troubleshooting

- `ImportError: No module named pandas`: ensure your venv is active and `pip install -r requirements.txt` succeeded.
- `RuntimeError: libclang ... not available`: install LLVM + `pip install libclang`, then pass appropriate `--clang-args`.
- `pynvml` returns NaNs: you may be on a non-NVIDIA system or missing drivers; system bins will be NaN for GPU fields.

## License

MIT (hackathon-friendly). Contributions welcome.
