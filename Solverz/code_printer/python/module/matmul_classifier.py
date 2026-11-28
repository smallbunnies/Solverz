"""Mat_Mul placeholder classification, fallback diagnostics, and mutable-matrix
fallback printer node for the Python module code generator.

Extracted from ``module_printer.py`` to keep placeholder classification and
user-facing L1/L2 fallback warning logic isolated and independently testable.
"""
from __future__ import annotations

import os
import sys
import warnings
from typing import Any, Dict, List, Set, Tuple

from sympy import Add, Function, Mul, S

from Solverz.sym_algebra.functions import Diag, Mat_Mul, SpDiag, transpose
from Solverz.sym_algebra.symbols import Para


class MutableMatJacDataModule(Function):
    """Evaluate a mutable matrix Jacobian expression and extract data.

    The slower-but-always-correct fallback used when the symbolic
    analyser cannot decompose a block into the diag / row-scale /
    col-scale / biscale terms that the vectorised fast path understands.
    """

    def __new__(cls, expr, coo_row, coo_col):
        sparse_expr = expr.replace(Diag, SpDiag)
        obj = super().__new__(cls, sparse_expr)
        obj._coo_row = coo_row.tolist()
        obj._coo_col = coo_col.tolist()
        return obj

    def _numpycode(self, printer, **kwargs):
        inner = printer._print(self.args[0])
        rows = self._coo_row
        cols = self._coo_col
        return (
            f'SolCF.mutable_mat_fallback_extract('
            f'{inner}, {rows}, {cols})'
        )

    def _pythoncode(self, printer, **kwargs):
        return self._numpycode(printer, **kwargs)


def _classify_matmul_placeholders(precompute_info, PARAM, emit_warnings=False):
    """Classify every extracted ``Mat_Mul`` placeholder into fast /
    fallback and compute which ``Para`` symbols the fallback code
    path still needs to have loaded in the ``F_`` wrapper.

    Returns
    -------
    fast_info : dict[str, tuple[str, sympy.Expr]]
        Maps a fast-path placeholder's name to ``(matrix_name, operand_arg)``.
    fallback_names : set[str]
        Names of placeholders computed in the ``F_`` wrapper via SciPy.
    fallback_symbols : set[str]
        Para names referenced by any fallback placeholder's matrix or operand.
    """
    fast_info: Dict[str, Tuple[str, Any]] = {}
    fallback_names: Set[str] = set()
    fallback_symbols: Set[str] = set()

    if not precompute_info:
        return fast_info, fallback_names, fallback_symbols

    all_triples: List[Tuple[str, Any, Any]] = []
    seen: Set[str] = set()
    for eqn_info in precompute_info:
        for placeholder, matrix_arg, operand_arg in eqn_info['matmuls']:
            if placeholder.name in seen:
                continue
            seen.add(placeholder.name)
            all_triples.append((placeholder.name, matrix_arg, operand_arg))

    def _shape_is_fast(mat, op):
        if not isinstance(mat, Para):
            return False
        if mat.name not in PARAM:
            return False
        p = PARAM[mat.name]
        if not (getattr(p, 'dim', 0) == 2
                and getattr(p, 'sparse', False)):
            return False
        if hasattr(op, 'has') and op.has(Mat_Mul):
            return False
        if hasattr(op, 'free_symbols'):
            for s in op.free_symbols:
                if isinstance(s, Para) and s.name in PARAM:
                    p_op = PARAM[s.name]
                    if (getattr(p_op, 'dim', 0) == 2
                            and getattr(p_op, 'sparse', False)):
                        return False
        return True

    fast_candidates: Set[str] = set()
    for name, mat, op in all_triples:
        if _shape_is_fast(mat, op):
            fast_candidates.add(name)

    demotion_edges: Dict[str, str] = {}
    changed = True
    while changed:
        changed = False
        for name, mat, op in all_triples:
            if name in fast_candidates:
                continue
            for expr in (mat, op):
                if not hasattr(expr, 'free_symbols'):
                    continue
                for s in expr.free_symbols:
                    s_name = getattr(s, 'name', None)
                    if s_name and s_name in fast_candidates:
                        fast_candidates.discard(s_name)
                        demotion_edges[s_name] = name
                        changed = True

    for name, mat, op in all_triples:
        if name in fast_candidates:
            fast_info[name] = (mat.name, op)
        else:
            fallback_names.add(name)
            for expr in (mat, op):
                if hasattr(expr, 'free_symbols'):
                    for s in expr.free_symbols:
                        if isinstance(s, Para):
                            fallback_symbols.add(s.name)

    if emit_warnings:
        _emit_l1_fallback_warnings(all_triples, fast_candidates, PARAM,
                                   demotion_edges)

    return fast_info, fallback_names, fallback_symbols


def _is_matrix_factor(arg, PARAM):
    """Return ``True`` if ``arg`` is a matrix-valued symbolic operand."""
    if isinstance(arg, Para):
        p = PARAM.get(arg.name)
        return p is not None and getattr(p, 'dim', 0) == 2
    if isinstance(arg, transpose):
        return any(_is_matrix_factor(a, PARAM) for a in arg.args)
    return False


def _classify_l1_fallback_reason(mat, op, PARAM):
    """Identify which Layer 1 fallback shape this ``(matrix_arg, operand_arg)``
    pair hits and return ``(reason, expression_str, suggestion)``."""
    if (isinstance(mat, Mul)
            and len(mat.args) >= 2
            and mat.args[0] == S.NegativeOne):
        rest = mat.args[1:]
        if len(rest) == 1 and isinstance(rest[0], Para):
            inner = rest[0]
            p = PARAM.get(inner.name)
            if (p is not None
                    and getattr(p, 'dim', 0) == 2
                    and getattr(p, 'sparse', False)):
                return (
                    f"matrix operand is `-{inner.name}` (negation of a "
                    f"sparse Param), not a bare Param",
                    f"-{inner.name}",
                    f"-Mat_Mul({inner.name}, <operand>) — move the "
                    f"negation outside Mat_Mul",
                )

    if isinstance(mat, transpose) and len(mat.args) == 1:
        inner = mat.args[0]
        if isinstance(inner, Para):
            p = PARAM.get(inner.name)
            if (p is not None
                    and getattr(p, 'dim', 0) == 2):
                return (
                    f"matrix operand is `transpose({inner.name})` — the "
                    f"@njit fast path can't transpose a sparse matrix at "
                    f"runtime",
                    f"transpose({inner.name})",
                    f"predeclare ``{inner.name}_T = Param("
                    f"'{inner.name}_T', value={inner.name}_value.T, "
                    f"dim=2, sparse=True)`` and write "
                    f"``Mat_Mul({inner.name}_T, <operand>)``",
                )

    if isinstance(mat, Mul):
        matrix_factors = [a for a in mat.args if _is_matrix_factor(a, PARAM)]
        scalar_factors = [a for a in mat.args if not _is_matrix_factor(a, PARAM)]
        already_negation = (
            len(scalar_factors) == 1
            and scalar_factors[0] == S.NegativeOne
            and len(matrix_factors) == 1
        )
        if matrix_factors and not already_negation:
            if len(matrix_factors) == 1:
                inner = matrix_factors[0]
                inner_str = (inner.name if isinstance(inner, Para)
                             else str(inner))
                coeff = (Mul(*scalar_factors) if scalar_factors else S.One)
                return (
                    f"matrix operand is `({coeff})*{inner_str}` — a "
                    f"scalar multiple of a matrix, not a bare Param",
                    str(mat),
                    f"({coeff}) * Mat_Mul({inner_str}, <operand>) — "
                    f"factor the scalar coefficient outside ``Mat_Mul``",
                )
            names = ' * '.join(
                a.name if isinstance(a, Para) else str(a)
                for a in matrix_factors
            )
            return (
                f"matrix operand is an element-wise ``Mul`` of "
                f"{len(matrix_factors)} matrix factors ({names}) — "
                f"Python ``*`` between matrices is element-wise, not "
                f"matrix-product",
                str(mat),
                "rewrite the matrix product as nested ``Mat_Mul(A, "
                "Mat_Mul(B, <operand>))``, or distribute to a sum of "
                "single-matrix ``Mat_Mul`` calls",
            )

    if hasattr(op, 'has') and op.has(Mat_Mul):
        return (
            "operand contains an unresolved ``Mat_Mul`` — "
            "``extract_matmuls`` folded a multi-argument ``Mat_Mul`` "
            "and left the inner product in the operand",
            str(op),
            "nest explicitly: ``Mat_Mul(A, Mat_Mul(B, x))`` so the "
            "inner ``Mat_Mul`` is walked to its own placeholder",
        )

    if hasattr(op, 'free_symbols'):
        sparse_paras = set()
        for s in op.free_symbols:
            if isinstance(s, Para) and s.name in PARAM:
                p_op = PARAM[s.name]
                if (getattr(p_op, 'dim', 0) == 2
                        and getattr(p_op, 'sparse', False)):
                    sparse_paras.add(s.name)
        if sparse_paras:
            names = ', '.join(sorted(sparse_paras))
            return (
                f"operand references sparse ``dim=2`` Param(s): {names} — "
                f"not available by name inside ``inner_F``",
                str(op),
                f"precompute the lookup as a ``dim=1`` vector Param "
                f"before passing into ``Mat_Mul``",
            )

    if isinstance(mat, Add):
        arg_strs = [
            arg.name if isinstance(arg, Para) else str(arg)
            for arg in mat.args
        ]
        distributed = ' + '.join(
            f'Mat_Mul({s}, <operand>)' for s in arg_strs
        )
        all_para = all(isinstance(a, Para) for a in mat.args)
        if all_para:
            return (
                f"matrix operand is a sum of {len(mat.args)} matrices "
                f"({' + '.join(arg_strs)}), not a bare Param",
                str(mat),
                f"distribute: {distributed}",
            )
        return (
            f"matrix operand is a sum of {len(mat.args)} terms, "
            f"not a bare sparse ``dim=2`` Param",
            str(mat),
            f"distribute Mat_Mul over the sum: {distributed}",
        )

    return (
        "matrix operand is not a bare sparse `dim=2` Param",
        str(mat),
        "rewrite the matrix expression so the matrix argument is a "
        "bare sparse `dim=2` Param",
    )


def _format_fallback_warning(header, body):
    lines = [f"  {label}: {value}" for label, value in body]
    return header + "\n" + "\n".join(lines)


_CODE_PRINTER_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _user_stacklevel():
    """The ``stacklevel`` pointing at the first frame outside ``Solverz/code_printer``."""
    level = 1
    frame = sys._getframe(1)
    while frame is not None:
        if not os.path.abspath(frame.f_code.co_filename).startswith(_CODE_PRINTER_DIR):
            return level
        frame = frame.f_back
        level += 1
    return level


def _emit_l1_fallback_warnings(all_triples, fast_candidates, PARAM,
                               demotion_edges=None):
    if demotion_edges is None:
        demotion_edges = {}
    for name, mat, op in all_triples:
        if name in fast_candidates:
            continue
        if isinstance(mat, Para):
            p = PARAM.get(mat.name)
            if (p is not None
                    and getattr(p, 'dim', 0) == 2
                    and not getattr(p, 'sparse', False)):
                continue
        if name in demotion_edges:
            upstream = demotion_edges[name]
            warnings.warn(
                _format_fallback_warning(
                    f"Mat_Mul placeholder {name!r} was demoted from the "
                    f"fast path because {upstream!r} consumes it as an "
                    f"operand and is itself on the fallback path.",
                    [(f"Fix the upstream fallback ({upstream!r}) first",
                      "demoted placeholders recover automatically")],
                ),
                UserWarning, stacklevel=_user_stacklevel()
            )
            continue
        reason, expression_str, suggestion = _classify_l1_fallback_reason(
            mat, op, PARAM)
        warnings.warn(
            _format_fallback_warning(
                f"Mat_Mul placeholder {name!r} falls back to scipy.sparse "
                f"SpMV (slower than the @njit csr_matvec fast path).",
                [
                    ("Reason", reason),
                    ("Expression", f"Mat_Mul({expression_str}, <operand>)"),
                    ("Suggested rewrite", suggestion),
                ],
            ),
            UserWarning, stacklevel=_user_stacklevel()
        )


def _classify_l2_fallback_reason(piece):
    from Solverz.code_printer.python.module.mutable_mat_analyzer import (
        _extract_sign_and_core,
    )
    _, core = _extract_sign_and_core(piece)

    if isinstance(core, Mat_Mul):
        args = list(core.args)
        left_diag = bool(args) and isinstance(args[0], Diag)
        right_diag = bool(args) and isinstance(args[-1], Diag)
        if left_diag and right_diag and len(args) == 2:
            return (
                "two-argument ``Mat_Mul(Diag(u), Diag(v))`` — both ends "
                "are ``Diag`` but there's no middle matrix factor",
                "rewrite as ``Diag(u * v)`` — two diagonal matrices "
                "compose element-wise on their diagonals",
            )
        if left_diag and right_diag:
            return (
                "biscale shape ``Diag(u) @ M @ Diag(v)`` where ``M`` "
                "isn't a recognised constant sparse matrix (must be a "
                "sparse ``dim=2`` Param or a Mat_Mul chain of constants)",
                "ensure the middle factor materialises to a constant "
                "sparse matrix; if it depends on a variable, split the "
                "term into a sum of supported shapes",
            )
        if left_diag or right_diag:
            shape = "Diag(v) @ M" if left_diag else "M @ Diag(v)"
            return (
                f"single-Diag shape ``{shape}`` where ``M`` isn't a "
                f"recognised constant sparse matrix",
                "ensure the matrix factor materialises to a constant "
                "sparse ``dim=2`` Param or a Mat_Mul chain of constants",
            )
        return (
            "``Mat_Mul`` of matrix operands without a ``Diag`` wrapper "
            "at either end — neither row-scale, col-scale, nor biscale",
            "wrap one operand in ``Diag(...)`` to use a fast-path "
            "shape, or split the term into a sum of supported shapes",
        )

    if isinstance(core, Mul):
        diag_count = sum(1 for a in core.args if isinstance(a, Diag))
        if diag_count:
            return (
                f"term is an element-wise ``Mul`` with {diag_count} "
                f"``Diag`` factor(s), not a matrix-product (``Mat_Mul``)",
                "rewrite as ``Mat_Mul(Diag(u), M, Diag(v))`` (or the "
                "matching single-side shape) — Python ``*`` between "
                "matrices is element-wise and doesn't match the "
                "row/col/biscale fast paths",
            )
        return (
            "term is an element-wise ``Mul`` of matrix operands, not "
            "a matrix-product (``Mat_Mul``)",
            "rewrite as ``Mat_Mul(...)`` so the analyzer can match a "
            "row-scale / col-scale / biscale shape",
        )

    if isinstance(core, Para):
        return (
            "bare matrix ``Param`` not wrapped in ``Diag`` or "
            "``Mat_Mul`` — no fast-path shape applies",
            "wrap the matrix in ``Diag(...)`` if it represents a "
            "diagonal contribution, or compose with a row/col scale "
            "via ``Mat_Mul``",
        )

    return (
        f"term shape ``{type(core).__name__}`` doesn't match any "
        f"supported fast-path (Diag / row-scale / col-scale / biscale)",
        "rewrite as one of: ``Diag(inner)``, ``Mat_Mul(Diag(v), M)``, "
        "``Mat_Mul(M, Diag(v))``, or ``Mat_Mul(Diag(u), M, Diag(v))``",
    )


def _emit_l2_fallback_warnings(eqn_name, var_name, fallback_pieces):
    for piece in fallback_pieces:
        reason, suggestion = _classify_l2_fallback_reason(piece)
        warnings.warn(
            _format_fallback_warning(
                f"Mutable Jacobian block (eqn {eqn_name!r}, var "
                f"{var_name!r}) contains a term that doesn't match the "
                f"diag / row-scale / col-scale / biscale fast path.",
                [
                    ("Term", piece),
                    ("Reason", reason),
                    ("Suggested rewrite", suggestion),
                ],
            ),
            UserWarning, stacklevel=_user_stacklevel()
        )
