from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List, Optional

try:
    from clang import cindex  # type: ignore
    _CLANG_AVAILABLE = True
except Exception:  # pragma: no cover
    _CLANG_AVAILABLE = False


_TARGET_CALLS = {
    "cublasGemmEx": "matmul",
    "cublasSgemm": "matmul",
    "cublasHgemm": "matmul",
    "cublasDgemm": "matmul",
    "cudnnConvolutionForward": "conv2d",
    "gemm": "matmul",
    "matmul": "matmul",
}


def _cursor_to_int(cur: "cindex.Cursor") -> Optional[int]:
    """Attempt to evaluate a cursor as an integer literal.

    Supports INTEGER_LITERAL and simple unary negation.
    Does not resolve variables; returns None if not a direct literal.
    """
    if cur.kind == cindex.CursorKind.INTEGER_LITERAL:
        # token spelling should be the integer text
        toks = list(cur.get_tokens())
        if toks:
            try:
                return int(toks[0].spelling, 0)
            except Exception:
                return None
    if cur.kind == cindex.CursorKind.UNARY_OPERATOR:
        # pattern: '-' INTEGER_LITERAL
        ch = list(cur.get_children())
        if len(ch) == 1 and ch[0].kind == cindex.CursorKind.INTEGER_LITERAL:
            v = _cursor_to_int(ch[0])
            return -v if v is not None else None
    return None


def _extract_gemm_mnk(call_cursor: "cindex.Cursor") -> Optional[int]:
    """For GEMM calls, try to extract M, N, K and return M*N*K.

    cublas*gemm(handle, transa, transb, m, n, k, ...)
    Returns None if arguments not directly integer literals.
    """
    try:
        args = list(call_cursor.get_arguments())  # type: ignore[attr-defined]
    except Exception:
        args = []
    # Expected m,n,k at args[3], args[4], args[5]
    if len(args) >= 6:
        m = _cursor_to_int(args[3])
        n = _cursor_to_int(args[4])
        k = _cursor_to_int(args[5])
        if m is not None and n is not None and k is not None:
            try:
                return int(m) * int(n) * int(k)
            except Exception:
                return None
    return None


def _infer_dtype_from_name(name: str) -> Optional[str]:
    low = name.lower()
    if "sgemm" in low:
        return "fp32"
    if "hgemm" in low:
        return "fp16"
    if "dgemm" in low:
        return "fp64"
    # GemmEx could be many; leave None unless enums are parsed later
    return None


def _walk(node, out: List[Dict[str, object]]):
    if node.kind == cindex.CursorKind.CALL_EXPR:
        callee = node.displayname or node.spelling
        if callee in _TARGET_CALLS:
            op_type = _TARGET_CALLS[callee]
            size_elems: Optional[int] = None
            dtype: Optional[str] = None
            # Attempt GEMM size and dtype inference
            if op_type == "matmul":
                size_elems = _extract_gemm_mnk(node)
                dtype = _infer_dtype_from_name(callee)

            out.append(
                {
                    "operation_type": op_type,
                    "size_elements": size_elems,
                    "dtype": dtype,
                    "source_file": str(node.location.file) if node.location.file else None,
                    "line": node.location.line if node.location else None,
                }
            )
    for ch in node.get_children():
        _walk(ch, out)


def analyze_cpp_files(paths: Iterable[str | Path], clang_args: Iterable[str] | None = None) -> List[Dict[str, object]]:
    if not _CLANG_AVAILABLE:
        raise RuntimeError(
            "libclang Python bindings not available. Install LLVM and the 'libclang' Python package."
        )
    idx = cindex.Index.create()
    results: List[Dict[str, object]] = []
    for p in paths:
        p = Path(p)
        if not p.exists() or p.suffix.lower() not in {".c", ".cc", ".cpp", ".cu", ".hpp", ".h"}:
            continue
        tu = idx.parse(str(p), args=list(clang_args or []))
        _walk(tu.cursor, results)
    return results
