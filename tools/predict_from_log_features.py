import argparse, json, math
from pathlib import Path
import numpy as np
import pandas as pd
import pickle
from joblib import load as joblib_load


def load_model(path: str):
    try:
        return joblib_load(path)
    except Exception:
        return pickle.loads(Path(path).read_bytes())


def main():
    ap = argparse.ArgumentParser(description="Predict CPU/GPU from minimal features (operation_type, log_size)")
    ap.add_argument("-m", "--model", required=True, help="path to pickled model")
    ap.add_argument("-f", "--features", required=False, help="JSON with feature_order from training")
    ap.add_argument("-i", "--input", required=True, help="CSV with id,operation_type,log_size[,dtype]")
    ap.add_argument("-o", "--manifest", default="manifest.csv", help="output CSV id,decision")
    ap.add_argument("--with-system-bins", action="store_true", help="augment rows with live cpu/gpu bins")
    ap.add_argument("--gpu-index", type=int, default=0)
    args = ap.parse_args()

    pipe = load_model(args.model)

    feat_order = None
    if args.features and Path(args.features).exists():
        feat_order = json.loads(Path(args.features).read_text()).get("feature_order")

    df = pd.read_csv(args.input)
    rows = []

    # If no feature order provided, derive minimal set from data
    derived_op_cols = None
    if feat_order is None:
        # best-effort: create columns for op types present
        ops = sorted(df["operation_type"].dropna().unique().tolist())
        derived_op_cols = [f"op_type__{op}" for op in ops]
        # include common dtype one-hots if dtype is present
        dtype_cols = []
        if "dtype" in df.columns:
            dtypes = sorted([str(x) for x in df["dtype"].dropna().unique().tolist()])
            for d in dtypes:
                dtype_cols.append(f"dtype__{d}")
        # add common system bin columns if requested
        sys_cols = ["cpu_load_bin", "gpu_load_bin", "gpu_mem_bin", "gpu_temp_bin"] if args.with_system_bins else []
        feat_order = ["log_size"] + derived_op_cols + dtype_cols + sys_cols

    for _, r in df.iterrows():
        # Start with NaNs so imputer can handle unknowns
        feat = {c: np.nan for c in feat_order}
        # Normalize log_size in case input had size_elements instead
        if "log_size" in r and not pd.isna(r["log_size"]):
            feat["log_size"] = float(r["log_size"])
        elif "size_elements" in r and not pd.isna(r["size_elements"]):
            feat["log_size"] = math.log10(float(r["size_elements"]) + 1.0)
        else:
            feat["log_size"] = 0.0
        # Set one-hot for operation type if the column exists
        op = str(r["operation_type"]) if not pd.isna(r["operation_type"]) else None
        if op:
            col = f"op_type__{op}"
            if col in feat:
                feat[col] = 1
        # Zero-fill typical boolean one-hots if present but unset
        for c in list(feat.keys()):
            if c.startswith("op_type__") and pd.isna(feat[c]):
                feat[c] = 0
        # Dtype one-hots
        if "dtype" in df.columns and not pd.isna(r.get("dtype", np.nan)):
            d = str(r["dtype"]).lower()
            col = f"dtype__{d}"
            if col in feat:
                feat[col] = 1
        for c in list(feat.keys()):
            if c.startswith("dtype__") and pd.isna(feat[c]):
                feat[c] = 0
        # Optional live system bins
        if args.with_system_bins:
            # import here to avoid hard dependency if not requested
            import psutil
            try:
                import pynvml as N
                N.nvmlInit()
                h = N.nvmlDeviceGetHandleByIndex(args.gpu_index)
                util = N.nvmlDeviceGetUtilizationRates(h).gpu
                mem = N.nvmlDeviceGetMemoryInfo(h)
                temp = N.nvmlDeviceGetTemperature(h, N.NVML_TEMPERATURE_GPU)
                N.nvmlShutdown()
            except Exception:
                util, mem, temp = np.nan, None, np.nan
            cpu_pct = psutil.cpu_percent(interval=0.1)
            feat["cpu_load_bin"] = 0 if cpu_pct < 30 else (1 if cpu_pct <= 70 else 2)
            if not np.isnan(util):
                feat["gpu_load_bin"] = 0 if util < 20 else (1 if util <= 80 else 2)
            else:
                feat["gpu_load_bin"] = np.nan
            if mem is not None and getattr(mem, 'total', 0) > 0:
                frac_free = mem.free / mem.total
                feat["gpu_mem_bin"] = 0 if frac_free < 0.2 else (1 if frac_free <= 0.5 else 2)
            else:
                feat["gpu_mem_bin"] = np.nan
            if not np.isnan(temp):
                feat["gpu_temp_bin"] = 0 if temp < 70 else (1 if temp <= 85 else 2)
            else:
                feat["gpu_temp_bin"] = np.nan
        X = pd.DataFrame([feat])
        pred = int(pipe.predict(X)[0])
        rows.append((r["id"], "GPU" if pred == 1 else "CPU"))

    with open(args.manifest, "w", newline="") as f:
        f.write("id,decision\n")
        for k, v in rows:
            f.write(f"{k},{v}\n")

    print(f"Wrote {args.manifest} with {len(rows)} decisions.")


if __name__ == "__main__":
    main()
