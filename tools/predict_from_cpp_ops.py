import argparse, json, math, pickle
from pathlib import Path
import numpy as np
import pandas as pd
from joblib import load as joblib_load


def cpu_load_bin():
    import psutil
    v = psutil.cpu_percent(interval=0.1)
    return 0 if v < 30 else (1 if v <= 70 else 2)


def gpu_bins(device_index=0):
    try:
        import pynvml as N
        N.nvmlInit()
        h = N.nvmlDeviceGetHandleByIndex(device_index)
        util = N.nvmlDeviceGetUtilizationRates(h).gpu
        mem = N.nvmlDeviceGetMemoryInfo(h)
        temp = N.nvmlDeviceGetTemperature(h, N.NVML_TEMPERATURE_GPU)
        gpu_load = 0 if util < 20 else (1 if util <= 80 else 2)
        frac_free = mem.free / max(1, mem.total)
        gpu_mem = 0 if frac_free < 0.2 else (1 if frac_free <= 0.5 else 2)
        gpu_temp = 0 if temp < 70 else (1 if temp <= 85 else 2)
        N.nvmlShutdown()
        return gpu_load, gpu_mem, gpu_temp
    except Exception:
        return np.nan, np.nan, np.nan


def load_model(path):
    try:
        return joblib_load(path)
    except Exception:
        return pickle.loads(Path(path).read_bytes())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-m", "--model", required=True, help="path to pickled model (Pipeline preferred)")
    ap.add_argument("-f", "--features", required=False, help="optional JSON with feature_order list")
    ap.add_argument("-i", "--ops", required=True, help="ops.json from analyze_cpp.py")
    ap.add_argument("-o", "--manifest", default="manifest.csv", help="output mapping id,decision")
    ap.add_argument("--gpu-index", type=int, default=0)
    args = ap.parse_args()

    pipe = load_model(args.model)
    feat_order = None
    if args.features and Path(args.features).exists():
        feat_order = json.loads(Path(args.features).read_text()).get("feature_order")

    ops = json.loads(Path(args.ops).read_text())
    clb = cpu_load_bin()
    glb, gmb, gtb = gpu_bins(args.gpu_index)

    rows = []
    for op in ops:
        feat = {
            "log_size": math.log10((op.get("size_elements") or 0) + 1.0),
            "op_type__conv2d": 1 if op["operation_type"] == "conv2d" else 0,
            "op_type__elementwise": 0,
            "op_type__fft": 0,
            "op_type__matmul": 1 if op["operation_type"] == "matmul" else 0,
            "op_type__reduce_sum": 0,
            "op_type__scan": 0,
            "op_type__sort": 0,
            "op_type__transpose": 0,
            "dtype__fp16": 1 if op.get("dtype") == "fp16" else 0,
            "dtype__fp32": 1 if op.get("dtype") == "fp32" else 0,
            # Extend if your model expects other dtypes (int8, bf16)
            "cpu_load_bin": clb,
            "gpu_load_bin": glb,
            "gpu_mem_bin": gmb,
            "gpu_temp_bin": gtb,
        }
        if feat_order:
            row = {c: feat.get(c, np.nan) for c in feat_order}
        else:
            row = feat
        X = pd.DataFrame([row])
        for c in X.columns:
            if X[c].dtype == bool:
                X[c] = X[c].astype(int)
        pred = int(pipe.predict(X)[0])
        rows.append((op.get("id") or f"{op.get('source_file')}:{op.get('line')}", "GPU" if pred == 1 else "CPU"))

    with open(args.manifest, "w", newline="") as f:
        f.write("id,decision\n")
        for k, v in rows:
            f.write(f"{k},{v}\n")
    print(f"Wrote {args.manifest} with {len(rows)} decisions.")


if __name__ == "__main__":
    main()
