import argparse, json
from pathlib import Path
from typing import List, Dict

try:
    from clang import cindex  # type: ignore
except Exception as e:
    raise SystemExit("libclang not available. Install LLVM + 'pip install libclang'.") from e

TARGET_FUNCS = {
    "cublasSgemm": ("matmul", "fp32"),
    "cublasHgemm": ("matmul", "fp16"),
    "cublasDgemm": ("matmul", "fp64"),
    "cublasGemmEx": ("matmul", None),
    "cudnnConvolutionForward": ("conv2d", None),
}


def is_integer_literal(cur):
    return cur.kind.name == "INTEGER_LITERAL"


def int_from_literal(cur):
    toks = [t.spelling for t in cur.get_tokens()]
    try:
        return int("".join(toks))
    except Exception:
        return None


def guess_mnk_for_gemm(args):
    if len(args) >= 6 and all(is_integer_literal(a) for a in args[3:6]):
        m = int_from_literal(args[3])
        n = int_from_literal(args[4])
        k = int_from_literal(args[5])
        if None not in (m, n, k):
            return m, n, k
    ints = [int_from_literal(a) for a in args if is_integer_literal(a)]
    if len(ints) >= 3 and all(v is not None for v in ints[:3]):
        return ints[0], ints[1], ints[2]
    return None, None, None


def visit(node, out: List[Dict], srcpath: str):
    if node.kind.name == "CALL_EXPR":
        callee = None
        for c in node.get_children():
            if c.kind.name in ("DECL_REF_EXPR", "MEMBER_REF_EXPR"):
                callee = c.spelling or c.displayname
                break
        if callee and callee in TARGET_FUNCS:
            op_type, dtype = TARGET_FUNCS[callee]
            try:
                args = list(node.get_arguments())  # type: ignore[attr-defined]
            except Exception:
                args = []
            size_elems = None
            if op_type == "matmul":
                m, n, k = guess_mnk_for_gemm(args)
                if None not in (m, n, k):
                    size_elems = int(m) * int(n) * int(k)
            loc = node.location
            out.append({
                "id": f"{loc.file}:{loc.line}",
                "operation_type": op_type,
                "size_elements": size_elems,
                "dtype": dtype,
                "func": callee,
                "source_file": str(loc.file) if loc.file else srcpath,
                "line": loc.line,
            })
    for c in node.get_children():
        visit(c, out, srcpath)


def analyze(paths: List[str], clang_args: List[str]) -> List[Dict]:
    idx = cindex.Index.create()
    results = []
    for p in paths:
        tu = idx.parse(p, args=clang_args)
        if not tu:
            raise RuntimeError(f"Failed to parse {p}")
        visit(tu.cursor, results, p)
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+", help="C/C++/CUDA source files")
    ap.add_argument("--clang-args", nargs="*", default=[], help="extra compile flags for libclang")
    ap.add_argument("-o", "--output", default="ops.json", help="output JSON")
    args = ap.parse_args()
    res = analyze(args.paths, args.clang_args)
    Path(args.output).write_text(json.dumps(res, indent=2))
    print(f"Wrote {args.output} with {len(res)} ops.")


if __name__ == "__main__":
    main()
