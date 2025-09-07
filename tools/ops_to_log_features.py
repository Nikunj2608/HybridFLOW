import argparse
import json
import math
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description="Convert ops.json to minimal features: id, operation_type, log_size[, dtype]")
    ap.add_argument("-i", "--input", required=True, help="ops.json from static analysis")
    ap.add_argument("-o", "--output", default="optype_logsize.csv", help="output CSV path")
    args = ap.parse_args()

    ops = json.loads(Path(args.input).read_text())

    with open(args.output, "w", newline="") as f:
        # Include dtype column if present in any record
        include_dtype = any("dtype" in op and op.get("dtype") is not None for op in ops)
        header = "id,operation_type,log_size,dtype\n" if include_dtype else "id,operation_type,log_size\n"
        f.write(header)
        for op in ops:
            op_type = op.get("operation_type")
            if not op_type:
                continue
            size_elems = op.get("size_elements") or 0
            try:
                log_size = math.log10(float(size_elems) + 1.0)
            except Exception:
                log_size = 0.0
            id_ = op.get("id") or f"{op.get('source_file')}:{op.get('line')}"
            if include_dtype:
                dtype = op.get("dtype") or ""
                f.write(f"{id_},{op_type},{log_size},{dtype}\n")
            else:
                f.write(f"{id_},{op_type},{log_size}\n")

    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
