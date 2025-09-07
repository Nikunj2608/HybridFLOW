from __future__ import annotations

import ast
from pathlib import Path
from typing import Dict, Iterable, List, Optional


_MATMUL_FUNCS = {
    ("numpy", "matmul"),
    ("numpy", "dot"),
    ("np", "matmul"),
    ("np", "dot"),
    ("torch", "matmul"),
    ("torch", "mm"),
    ("torch", "bmm"),
    ("tf", "matmul"),
    ("tensorflow", "matmul"),
}

_CONV_FUNCS = {
    ("torch.nn.functional", "conv2d"),
    ("torch", "conv2d"),
    ("tensorflow.nn", "conv2d"),
}

_DTYPE_NAMES = {
    "float32": "fp32",
    "float16": "fp16",
    "half": "fp16",
    "bfloat16": "bf16",
    "int8": "int8",
}


def _qual_name(node: ast.AST) -> Optional[str]:
    if isinstance(node, ast.Attribute):
        base = _qual_name(node.value)
        if base:
            return base + "." + node.attr
        return node.attr
    if isinstance(node, ast.Name):
        return node.id
    return None


def _op_from_call(call: ast.Call) -> Optional[Dict[str, object]]:
    qname = _qual_name(call.func)
    if qname is None:
        return None

    def any_match(q: str, patterns: Iterable[tuple[str, str]]) -> bool:
        for mod, func in patterns:
            if q.endswith(mod + "." + func) or q == func:
                return True
        return False

    op_type: Optional[str] = None
    if any_match(qname, _MATMUL_FUNCS):
        op_type = "matmul"
    elif any_match(qname, _CONV_FUNCS):
        op_type = "conv2d"
    else:
        return None

    # Simple dtype inference from keyword args like dtype=..., or "to(torch.float16)"
    dtype: Optional[str] = None
    for kw in call.keywords:
        if kw.arg == "dtype":
            name = _qual_name(kw.value)
            if name:
                dn = name.lower().split(".")[-1]
                dtype = _DTYPE_NAMES.get(dn, dn)
            break

    # Try detect size_elements if literal shapes present (very heuristic)
    size_elements: Optional[int] = None
    # Look for arguments that are tuples/lists of ints representing shapes
    for arg in call.args:
        if isinstance(arg, (ast.Tuple, ast.List)):
            vals = []
            for el in arg.elts:
                if isinstance(el, ast.Constant) and isinstance(el.value, int):
                    vals.append(el.value)
            if len(vals) >= 2:
                # Heuristic: product of first two dims
                prod = 1
                for v in vals[:2]:
                    prod *= v
                size_elements = prod
                break

    return {
        "operation_type": op_type,
        "size_elements": size_elements,
        "dtype": dtype,
    }


def analyze_python_files(paths: Iterable[str | Path]) -> List[Dict[str, object]]:
    results: List[Dict[str, object]] = []
    for p in paths:
        p = Path(p)
        if not p.exists() or p.suffix.lower() != ".py":
            continue
        try:
            src = p.read_text(encoding="utf-8")
            tree = ast.parse(src, filename=str(p))
        except Exception:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                rec = _op_from_call(node)
                if rec:
                    rec["source_file"] = str(p)
                    rec["line"] = getattr(node, "lineno", None)
                    results.append(rec)
    return results
