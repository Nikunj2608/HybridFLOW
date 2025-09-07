from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Optional

import pandas as pd

from .features import engineer_dataset
from .telemetry import snapshot_system_bins
from .analyzers import analyze_python_files, analyze_cpp_files


def cmd_engineer_csv(args: argparse.Namespace) -> None:
    src = Path(args.input)
    df = pd.read_csv(src)
    features, labels = engineer_dataset(df, include_labels=not args.no_labels)
    outf = Path(args.output or (src.parent / f"{src.stem}.engineered.csv"))
    if args.no_labels or labels is None:
        features.to_csv(outf, index=False)
    else:
        out = pd.concat([features, labels], axis=1)
        out.to_csv(outf, index=False)
    print(f"Wrote {outf}")


def cmd_snapshot_system(args: argparse.Namespace) -> None:
    bins = snapshot_system_bins(device_index=args.gpu)
    print(json.dumps(bins, indent=2))


def cmd_analyze_python(args: argparse.Namespace) -> None:
    items = analyze_python_files(args.files)
    print(json.dumps(items, indent=2))


def cmd_analyze_cpp(args: argparse.Namespace) -> None:
    try:
        items = analyze_cpp_files(args.files, clang_args=args.clang_args)
    except Exception as e:
        print(f"Error: {e}")
        return
    print(json.dumps(items, indent=2))


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser("hybridflow-analyzer")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_eng = sub.add_parser("engineer-csv", help="Engineer features/labels from CSV dataset")
    p_eng.add_argument("input", help="Path to merged_dataset.csv")
    p_eng.add_argument("--output", "-o", help="Output CSV path")
    p_eng.add_argument("--no-labels", action="store_true", help="Do not compute labels")
    p_eng.set_defaults(func=cmd_engineer_csv)

    p_sys = sub.add_parser("snapshot-system", help="Print binned system snapshot as JSON")
    p_sys.add_argument("--gpu", type=int, default=0, help="GPU index (default 0)")
    p_sys.set_defaults(func=cmd_snapshot_system)

    p_py = sub.add_parser("analyze-python", help="Static analyze Python files for ops")
    p_py.add_argument("files", nargs='+', help=".py files to analyze")
    p_py.set_defaults(func=cmd_analyze_python)

    p_cpp = sub.add_parser("analyze-cpp", help="Static analyze C/C++ files for ops via libclang")
    p_cpp.add_argument("files", nargs='+', help=".c/.cpp/.cu files to analyze")
    p_cpp.add_argument("--clang-args", nargs='*', help="Extra compiler flags for parsing", default=None)
    p_cpp.set_defaults(func=cmd_analyze_cpp)

    return p


def main(argv: Optional[List[str]] = None) -> None:
    p = build_argparser()
    ns = p.parse_args(argv)
    ns.func(ns)


if __name__ == "__main__":  # pragma: no cover
    main()
