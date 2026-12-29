"""LoopEqn Jacobian Phase J1/J2 symbolic classifier and index resolver."""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import sympy as sp
from sympy.functions.special.tensor_functions import KroneckerDelta

from Solverz.equation.loop_jac_canon import _index_matches, _name_of, _references_index
from Solverz.sym_algebra.symbols import Para
from Solverz.utilities.type_checker import is_zero


def loop_jac_to_solverz_expr(expr: sp.Expr,
                              outer_idx: sp.Idx,
                              diff_idx: sp.Idx,
                              n_outer: int,
                              var_map: Dict[str, object],
                              n_diff: int = 0) -> sp.Expr:
    """Translate a *canonicalized* LoopEqn Jacobian expression back
    to a Solverz expression that ``FormJac`` and ``JacBlock`` can
    process through the existing constant / mutable-matrix paths.

    Phase J1 — **constant** patterns handled via
    ``is_constant_matrix_deri``:

    - ``KroneckerDelta(outer, diff)`` → ``_LoopJacEye(n_outer)``
    - ``Indexed(Param, outer, diff)`` with ``Param`` a 2-D ``Param``
      → ``Para(name, dim=2)``
    - ``Add`` / ``Mul`` / numeric coeffs over the above

    Phase J2 — **mutable** patterns handled via the existing
    ``mutable_mat_analyzer`` (Solverz ``Diag`` / ``Mat_Mul``
    decomposition into diag / row-scale / col-scale terms):

    - ``δ(outer, diff) * Sum(Param[outer, dummy] * Var[dummy], dummy)``
      (DiagTerm) → ``Diag(Mat_Mul(Para(name, dim=2), iVar(name)))``
    - ``Indexed(Param, outer, diff) * Indexed(Var, outer)``
      (RowScale) → ``Mat_Mul(Diag(iVar(name)), Para(name, dim=2))``
    - ``Indexed(Param, outer, diff) * Indexed(Var, diff)``
      (ColScale) → ``Mat_Mul(Para(name, dim=2), Diag(iVar(name)))``

    Phase J3 (deferred):

    - ``Indexed(Param, outer, diff) * h(Var[outer], Var[diff])``
      with arbitrary ``h`` (e.g. ``cos(Va[i] - Va[k])``) — requires
      a LoopEqn-native per-entry scatter kernel.
    - Fully dense bilinear blocks with no ``Param`` carrier.

    ``TimeSeriesParam`` guard
    -------------------------
    If any of ``expr``'s ``Para`` factors corresponds to a
    ``TimeSeriesParam`` in ``var_map``, the function raises
    ``NotImplementedError`` to force the caller to fall through to
    the LoopEqnDiff dense-kernel path (which generates dynamic
    code that re-evaluates the Param's value via ``get_v_t(t)``
    at every J call).

    Without this guard, expressions like ``-Gbus - Diag(G_shunt)``
    (the rectangular EPS current-injection Jacobian with a
    fault-injection ``G_shunt`` TimeSeriesParam) would translate
    cleanly into a Solverz ``Diag``/``Para`` expression. The
    expression's free symbols are all ``Para``, so
    ``is_constant_matrix_deri`` (even with the PARAM-aware fix)
    must still walk every Para to detect TimeSeriesParam — but
    the mutable-matrix block path emits a fallback warning for
    bare-matrix terms like ``-Gbus`` and **silently produces no
    runtime kernel** for the slot. The result is a J that
    freezes at the build-time TimeSeriesParam value (zero) and
    silently mismatches F at every fault-event integration step.
    Forcing the LoopEqnDiff path here avoids the mutable-matrix
    classifier entirely.
    """
    from Solverz.equation.loop_eqn import _LoopJacEye
    from Solverz.equation.param import ParamBase, TimeSeriesParam

    # TimeSeriesParam guard: if any symbol in the canonical expression
    # corresponds to a TimeSeriesParam in ``var_map``, refuse
    # translation and force the LoopEqnDiff dense-kernel fallback.
    # The check is by *name* (not ``isinstance(sym, Para)``) because
    # canonicalize_kronecker returns sympy Symbols rather than
    # Solverz Para objects — the original ``m.G_shunt`` Para enters
    # the body, but ``sp.diff`` walks rebuild the free-symbol set
    # from sympy Symbol primitives.
    # Also walk ``Indexed`` bases — the symbol set may include
    # ``Indexed`` nodes whose base name we want to check.
    candidate_names = {s.name for s in expr.free_symbols if hasattr(s, 'name')}
    for idx_node in expr.atoms(sp.Indexed):
        candidate_names.add(idx_node.base.name)
    for nm in candidate_names:
        sol_obj = var_map.get(nm)
        # Sparse matrix arithmetic (even a row selection) can discard
        # explicitly stored zeros. Keep their slots in the entry kernel,
        # which projects the stored coordinates before evaluating values.
        if (isinstance(sol_obj, ParamBase) and sol_obj.dim == 2
                and sol_obj.sparse and sol_obj.v is not None
                and np.count_nonzero(sol_obj.v.data) != sol_obj.v.nnz):
            raise NotImplementedError("Stored zeros require structural projection")
        if isinstance(sol_obj, TimeSeriesParam):
            raise NotImplementedError(
                f"LoopEqn J translator: expression contains "
                f"TimeSeriesParam {nm!r}. The mutable-matrix "
                f"classifier cannot keep this term alive at runtime "
                f"(it bakes it at module-build value). Falling back "
                f"to LoopEqnDiff so the kernel re-evaluates the "
                f"Param via get_v_t(t) every J call."
            )

    # Top-level: distribute Add. Each addend is classified and
    # translated independently; the result is reassembled with sp.Add.
    if isinstance(expr, sp.Add):
        return sp.Add(*(
            loop_jac_to_solverz_expr(t, outer_idx, diff_idx,
                                      n_outer, var_map, n_diff=n_diff)
            for t in expr.args
        ))

    # After collapsing Sum_j delta(j, k), a number is the value at
    # *every* (i, k). A scalar EqnDiff would instead mean a diagonal
    # block, and adding one to a sparse Param would fail outright.
    if isinstance(expr, (sp.Integer, sp.Float, sp.Rational, sp.Number)):
        if expr.is_zero:
            return expr
        raise NotImplementedError(
            "A constant LoopEqn entry needs a full Jacobian block")

    # Single-atom cases that don't need the Mul-splitting classifier.
    if isinstance(expr, KroneckerDelta):
        result = _translate_kronecker_delta(
            expr, outer_idx, diff_idx, n_outer, var_map, n_diff=n_diff)
        if result is not None:
            return result
        raise NotImplementedError(
            f"LoopEqn J translator: unsupported KroneckerDelta args "
            f"{expr.args}"
        )

    if isinstance(expr, sp.Indexed):
        return _translate_indexed_param(
            expr, outer_idx, diff_idx, var_map,
            n_outer=n_outer, n_diff=n_diff,
        )

    # Everything from here is a Mul (or a Sum without sign — fall
    # through to classifier) representing one term of the sum.
    # Extract the sign, examine the remaining factors, and classify.
    return _classify_and_translate_term(
        expr, outer_idx, diff_idx, n_outer, var_map, n_diff=n_diff
    )


# Recursion cap for :func:`resolve_outer_index_values`. Index maps
# nest at most two deep in practice (``back[S[g]]``); the cap only
# guards against a pathological hand-built expression.
_MAX_INDEX_MAP_DEPTH = 8


def resolve_outer_index_values(expr: sp.Expr,
                                outer_idx: sp.Idx,
                                n_outer: int,
                                var_map: Dict[str, object],
                                _depth: int = 0):
    """Materialise an integer index expression written over the outer
    loop index into a concrete ``ndarray`` of length ``n_outer``.

    Returns ``None`` when the expression is not resolvable at build
    time, so every caller can fall back to its own conservative path.

    Recognised shapes, applied *recursively* so that compositions of
    any depth resolve:

    * ``outer_idx``                 → ``arange(n_outer)``
    * ``outer_idx + c``, integer c  → ``arange(n_outer) + c``
    * ``P[<resolvable>]``           → ``P.v[<resolved>]``, with ``P`` a
      1-D integer ``Param``

    The last rule is what makes a ``Set``-backed outer index behave
    like a positional one. ``m.b[m.back[g]]`` with ``g`` produced by
    ``Set.idx`` desugars to ``b[back[S[g]]]``; the inner ``S[g]``
    resolves to the set's values and the outer ``back[...]`` gathers
    through them, giving the same column vector the positional
    formulation ``m.b[m.map[i]]`` produces directly.

    ``TimeSeriesParam`` is refused: its value is a function of time,
    so baking the build-time sample into a structural pattern would
    be wrong the moment the profile moves.
    """
    from Solverz.equation.param import ParamBase, TimeSeriesParam

    if _depth > _MAX_INDEX_MAP_DEPTH:
        return None

    if isinstance(expr, sp.Idx):
        if _name_of(expr) == _name_of(outer_idx):
            return np.arange(n_outer, dtype=np.int64)
        return None

    if isinstance(expr, sp.Indexed):
        if len(expr.indices) != 1:
            return None
        map_obj = var_map.get(expr.base.name)
        if not isinstance(map_obj, ParamBase):
            return None
        if isinstance(map_obj, TimeSeriesParam):
            return None
        if getattr(map_obj, 'dim', None) != 1:
            return None
        inner_vals = resolve_outer_index_values(
            expr.indices[0], outer_idx, n_outer, var_map, _depth + 1)
        if inner_vals is None:
            return None
        map_v = np.asarray(map_obj.v).reshape(-1)
        if not np.issubdtype(map_v.dtype, np.integer):
            # Accept an integral float array (index Params built via
            # np.concatenate are routinely upcast to float), reject a
            # genuinely fractional one.
            if not np.all(map_v == np.floor(map_v)):
                return None
            map_v = map_v.astype(np.int64)
        if inner_vals.size and (int(inner_vals.min()) < 0
                                or int(inner_vals.max()) >= map_v.size):
            return None
        return map_v[inner_vals].astype(np.int64, copy=False)

    if isinstance(expr, sp.Add):
        base_vals = None
        shift = 0
        for arg in expr.args:
            if arg.is_Integer:
                shift += int(arg)
                continue
            if base_vals is not None:
                return None  # two index-bearing addends — not an offset
            base_vals = resolve_outer_index_values(
                arg, outer_idx, n_outer, var_map, _depth + 1)
            if base_vals is None:
                return None
        if base_vals is None:
            return None
        return base_vals + shift

    return None


def _translate_kronecker_delta(
        expr: KroneckerDelta,
        outer_idx: sp.Idx,
        diff_idx: sp.Idx,
        n_outer: int,
        var_map: Dict[str, object],
        n_diff: int = 0,
):
    """Translate a ``KroneckerDelta`` to a constant J2 expression.

    Returns ``None`` if the pattern is not recognized.

    Recognized patterns:

    - ``KD(outer, diff)`` → ``_LoopJacEye(n_outer[, n_diff])``
    - ``KD(diff, <index expression over outer>)`` →
      ``_LoopJacSelectMat(...)``, where the index expression is
      anything :func:`resolve_outer_index_values` can materialise —
      ``map[outer]``, ``back[S[outer]]``, ``outer + c``. The result
      is a sparse selection matrix with one 1 per row.
    """
    from Solverz.equation.loop_eqn import _LoopJacEye, _LoopJacSelectMat

    outer_name = _name_of(outer_idx)
    diff_name = _name_of(diff_idx)

    a0, a1 = expr.args

    # --- direct diagonal: KD(outer, diff) ---
    if ({_name_of(a0), _name_of(a1)}
            == {outer_name, diff_name}):
        # Rectangular whenever the outer range is shorter than the Var
        # being differentiated, e.g. a 15-step loop over a 16-entry Var.
        if n_diff > 0 and n_diff != n_outer:
            return _LoopJacEye(sp.Integer(n_outer), sp.Integer(n_diff))
        return _LoopJacEye(sp.Integer(n_outer))

    # --- indirect diagonal: KD(diff, <index expression>) ---
    for arg_d, arg_m in [(a0, a1), (a1, a0)]:
        if not (isinstance(arg_d, sp.Idx)
                and _name_of(arg_d) == diff_name):
            continue
        col_map = resolve_outer_index_values(
            arg_m, outer_idx, n_outer, var_map)
        if col_map is None or col_map.size != n_outer:
            continue
        if int(col_map.min()) < 0:
            continue
        # Build the selection matrix node.  Use the caller-supplied
        # n_diff (the actual variable size) when available; fall back
        # to max(col_map)+1 which is a safe lower bound.
        nd = n_diff if n_diff > 0 else int(col_map.max()) + 1
        if int(col_map.max()) >= nd:
            continue
        return _LoopJacSelectMat(
            sp.Tuple(*[sp.Integer(int(c)) for c in col_map]),
            sp.Integer(n_outer),
            sp.Integer(nd),
        )

    return None


def _translate_indexed_param(e: sp.Indexed,
                              outer_idx: sp.Idx,
                              diff_idx: sp.Idx,
                              var_map: Dict[str, object],
                              n_outer: int = None,
                              n_diff: int = None) -> sp.Expr:
    """Translate a bare ``Indexed(Param, (outer, diff))`` node — the
    constant 2-D-Param case — into ``Para(name, dim=2)``.

    Used both by the top-level walker (for unwrapped single-term
    expressions) and by the per-term classifier inside
    :func:`_classify_and_translate_term`.

    When the Param has more rows than the outer range (a plain
    ``Idx('i', k)`` over a larger matrix, issue #151) the block is the
    leading ``n_outer`` rows, so the constant is emitted as
    ``Mat_Mul(row_selector, Para)`` with a ``(n_outer, nrows)``
    :class:`_LoopJacSelectMat`; the product has no free symbols and
    stays on the constant path.
    """
    from Solverz.equation.param import ParamBase

    base_name = e.base.name
    sol_obj = var_map.get(base_name)
    if sol_obj is None:
        raise NotImplementedError(
            f"LoopEqn J translator: IndexedBase {base_name!r} has "
            f"no var_map entry"
        )
    if not (isinstance(sol_obj, ParamBase) and sol_obj.dim == 2):
        raise NotImplementedError(
            f"LoopEqn J translator: bare IndexedBase {base_name!r} "
            f"of {type(sol_obj).__name__} dim="
            f"{getattr(sol_obj, 'dim', None)} — expected a 2-D Param"
        )
    if len(e.indices) != 2:
        raise NotImplementedError(
            f"LoopEqn J translator: expected 2 indices on "
            f"{base_name!r}, got {e}"
        )
    # Returning the bare matrix is only valid in its declared axis order.
    if tuple(map(_name_of, e.indices)) != (_name_of(outer_idx), _name_of(diff_idx)):
        raise NotImplementedError(
            f"LoopEqn J translator: 2-D Param {base_name!r} accessed "
            f"with indices {e.indices} — expected [outer, diff] in that order"
        )
    para = Para(sol_obj.name, dim=2)
    shape = getattr(getattr(sol_obj, 'v', None), 'shape', None)
    if n_outer is None or shape is None or len(shape) != 2:
        return para
    nrows, ncols = int(shape[0]), int(shape[1])
    if n_diff and ncols > n_diff:
        raise NotImplementedError(
            f"LoopEqn J translator: 2-D Param {base_name!r} has {ncols} "
            f"columns but the differentiated Var has {n_diff} entries"
        )
    if nrows > n_outer:
        from Solverz.equation.loop_eqn import _LoopJacSelectMat
        from Solverz.sym_algebra.functions import Mat_Mul
        rows = _LoopJacSelectMat(
            sp.Tuple(*[sp.Integer(i) for i in range(n_outer)]),
            sp.Integer(n_outer),
            sp.Integer(nrows),
        )
        return Mat_Mul(rows, para)
    return para


def _classify_and_translate_term(term: sp.Expr,
                                  outer_idx: sp.Idx,
                                  diff_idx: sp.Idx,
                                  n_outer: int,
                                  var_map: Dict[str, object],
                                  n_diff: int = 0) -> sp.Expr:
    """Classify a single *term* (post canonicalize_kronecker) into
    one of the Phase J1 / J2 shapes and translate it to a Solverz
    expression.

    A term is either a bare factor or a ``Mul`` of factors. We
    bucket the factors into KroneckerDeltas / Indexed / Sums /
    numeric coefficients / other, and then match against the known
    shapes in priority order (most specific first).
    """
    from Solverz.equation.loop_eqn import _LoopJacEye, _LoopJacSelectMat
    from Solverz.equation.param import ParamBase
    from Solverz.sym_algebra.functions import Diag, Mat_Mul
    from Solverz.sym_algebra.symbols import iVar

    # Split leading ±1 / numeric coefficients from "real" factors.
    if isinstance(term, sp.Mul):
        factors = list(term.args)
    else:
        factors = [term]

    coeff = sp.S.One
    delta_factors = []
    indexed_factors = []
    sum_factors = []
    other_factors = []
    add_factors = []
    for f in factors:
        if isinstance(f, KroneckerDelta):
            delta_factors.append(f)
        elif isinstance(f, sp.Indexed):
            indexed_factors.append(f)
        elif isinstance(f, sp.Sum):
            sum_factors.append(f)
        elif isinstance(f, (sp.Integer, sp.Float, sp.Rational, sp.Number)):
            coeff = coeff * f
        elif isinstance(f, sp.Add):
            add_factors.append(f)
        else:
            other_factors.append(f)

    outer_name = _name_of(outer_idx)
    diff_name = _name_of(diff_idx)

    # --- Distribute Add factors ---------------------------------------
    # A term like ``(Sum(A) + Sum(B)) * KD * Ts[...]`` — the Add sits
    # inside a Mul and the per-summand shapes don't get classified.
    # Distribute: expand each ``Add.args`` into a separate term and
    # recurse. This covers Pattern 3's ``(Sum + Sum) * KD`` and
    # Pattern 2's ``(Sum + Sum) * outer_indexed``.
    if add_factors:
        rest_factors = (delta_factors + indexed_factors
                        + sum_factors + other_factors)
        rest_expr = sp.Mul(*rest_factors) if rest_factors else sp.S.One
        # Pick one Add and distribute; remaining Adds handled by recursion
        head_add = add_factors[0]
        tail_adds = add_factors[1:]
        tail_mul = sp.Mul(*tail_adds) if tail_adds else sp.S.One
        translated_summands = []
        for summand in head_add.args:
            expanded = summand * rest_expr * tail_mul
            translated_summands.append(
                loop_jac_to_solverz_expr(
                    coeff * expanded, outer_idx, diff_idx,
                    n_outer, var_map, n_diff=n_diff,
                )
            )
        return sp.Add(*translated_summands)

    # --- Phase J1 shapes ---------------------------------------------

    # Constant identity / selection: KroneckerDelta(...) * numeric
    if (len(delta_factors) == 1
            and len(indexed_factors) == 0
            and len(sum_factors) == 0
            and not other_factors):
        d = delta_factors[0]
        result = _translate_kronecker_delta(
            d, outer_idx, diff_idx, n_outer, var_map, n_diff=n_diff)
        if result is not None:
            return coeff * result
        raise NotImplementedError(
            f"LoopEqn J translator: unsupported KroneckerDelta {d}"
        )

    # Constant 2-D Param entry: Indexed(Param, outer, diff) * numeric
    if (len(indexed_factors) == 1
            and len(delta_factors) == 0
            and len(sum_factors) == 0
            and not other_factors):
        return coeff * _translate_indexed_param(
            indexed_factors[0], outer_idx, diff_idx, var_map,
            n_outer=n_outer, n_diff=n_diff,
        )

    # --- Phase J2 shapes ---------------------------------------------

    # RowScale / ColScale: two Indexed factors — one a 2-D Param
    # accessed as [outer, diff] (or [diff, outer]), the other a 1-D
    # Var accessed as [outer] (RowScale) or [diff] (ColScale).
    if (len(indexed_factors) == 2
            and len(delta_factors) == 0
            and len(sum_factors) == 0
            and not other_factors):
        param_idx, var_idx = _split_param_var_indexed(
            indexed_factors, var_map, outer_name, diff_name
        )
        if param_idx is not None and var_idx is not None:
            param_name = param_idx.base.name
            var_name = var_idx.base.name
            var_sol_obj = var_map[var_name]
            if not isinstance(var_sol_obj.symbol, iVar):
                raise NotImplementedError(
                    f"LoopEqn J translator: row/col scale with "
                    f"non-iVar {var_name!r}"
                )
            var_sym = var_sol_obj.symbol
            # Classify as RowScale or ColScale based on the Var's
            # sole index.
            var_index_name = _name_of(var_idx.indices[0])
            # A whole-matrix scale needs the exact block axes. A prefix
            # must not acquire extra rows by NumPy broadcasting.
            shape = getattr(var_map[param_name].v, 'shape', None)
            if (tuple(map(_name_of, param_idx.indices)) != (outer_name, diff_name)
                    or shape is None or shape[0] != n_outer
                    or (n_diff and shape[1] != n_diff)):
                raise NotImplementedError("Scaled matrix needs an indexed projection")
            size = n_outer if var_index_name == outer_name else shape[1]
            if getattr(var_sol_obj.value, 'size', None) != size:
                raise NotImplementedError("Scale vector needs an indexed projection")
            param_expr = Para(param_name, dim=2)
            if var_index_name == outer_name:
                return coeff * Mat_Mul(Diag(var_sym), param_expr)
            if var_index_name == diff_name:
                return coeff * Mat_Mul(param_expr, Diag(var_sym))
            raise NotImplementedError(
                f"LoopEqn J translator: Var {var_name}[{var_idx.indices[0]}] "
                f"— index must be outer or diff"
            )

    # Pattern 1 (#133 DiagSelectTerm): ``KD(diff, map[outer]) *
    # scalar_factors(outer)`` where the scalar factors are any mix of
    # indexed / unary-function factors that only reference ``outer`` (not
    # ``diff``). Emits ``Diag(scalar_vec)`` (direct KD) or
    # ``Mat_Mul(Diag(scalar_vec), _LoopJacSelectMat(...))`` (indirect KD).
    if (len(delta_factors) == 1
            and len(sum_factors) == 0
            and (len(indexed_factors) + len(other_factors)) >= 1):
        scalar_factors = indexed_factors + other_factors
        # All scalar factors must depend only on the outer axis.
        if all(not _touches_idx(f, diff_idx) for f in scalar_factors):
            pattern1 = _try_kd_outer_scalars(
                delta_factors[0], scalar_factors,
                outer_idx, diff_idx, n_outer, n_diff, var_map,
            )
            if pattern1 is not None:
                return coeff * pattern1

    # Pattern 2 (#133 bilinear mixing): ``outer_indexed_scalar * Sum(...)``
    # where the Sum has ``KD(diff, map[dummy])`` inside. Example:
    # ``Ts[fht_ns[outer]] * Sum(V[fht_ns[outer], p] * KD(k, fht_orig[p]) *
    # Sign(ms[fht_orig[p]]), p)``. After collapsing the inner Sum via
    # Pattern 4 we get a (mutable) matrix ``M_inner``; the outer
    # ``Ts[fht_ns[outer]]`` scales rows by an outer-indexed Var vector.
    # Emit ``Mat_Mul(Diag(outer_scalar_vec), M_inner)``.
    if (len(sum_factors) == 1
            and len(delta_factors) == 0
            and (len(indexed_factors) + len(other_factors)) >= 1):
        scalar_factors = indexed_factors + other_factors
        if all(not _touches_idx(f, diff_idx) for f in scalar_factors):
            pattern2 = _try_outer_scalar_times_sum_kd(
                scalar_factors, sum_factors[0],
                outer_idx, diff_idx, n_outer, n_diff, var_map,
            )
            if pattern2 is not None:
                return coeff * pattern2

    # DiagTermWithSum: KroneckerDelta(...) * Sum(...)
    # Direct diagonal KD(outer,diff)*Sum → Diag(Mat_Mul(...))
    # Indirect KD(diff,map[outer])*Sum → SelectMat * Diag(Sum_scalar)
    #   — but the Sum is a scalar per outer iteration, so the
    #   overall expression stays a selection matrix scaled per-row.
    #   For now we only handle the direct diagonal form; the indirect
    #   KD * Sum is left to Phase J3 (still correctly sparse via the
    #   Sum-KD sparsity analyzer).
    if (len(delta_factors) == 1
            and len(sum_factors) >= 1
            and len(indexed_factors) == 0
            and not other_factors):
        if n_diff and n_diff != n_outer:
            raise NotImplementedError("A rectangular block cannot be a bare diagonal")
        d = delta_factors[0]
        d_names = {_name_of(d.args[0]), _name_of(d.args[1])}
        if d_names == {outer_name, diff_name} and len(sum_factors) == 1:
            inner_mm = _sum_to_matmul(
                sum_factors[0], outer_idx, var_map, n_outer=n_outer
            )
            return coeff * Diag(inner_mm)
        # Indirect KD with identity map (``KD(diff, map[outer])`` where
        # ``map == arange(n_outer)`` and ``n_outer == n_diff``) behaves
        # exactly like the direct KD — collapse to ``Diag(inner_mm)``.
        # Non-identity indirect KD falls through to Phase J3.
        if len(sum_factors) == 1:
            identity_indirect = _indirect_kd_is_identity(
                d, outer_idx, diff_idx, n_outer, var_map, n_diff,
            )
            if identity_indirect:
                inner_mm = _sum_to_matmul(
                    sum_factors[0], outer_idx, var_map, n_outer=n_outer
                )
                return coeff * Diag(inner_mm)
        raise NotImplementedError(
            f"LoopEqn J translator: DiagTerm with unsupported "
            f"KroneckerDelta {d}"
        )

    # Pattern 4 (#133): Sum-KD → sliced Param.
    # ``Sum(f(outer, dummy) * KD(diff, map[dummy]), (dummy, ...))`` collapses
    # via ``dummy := inv_map[diff]`` to ``f(outer, inv_map[diff])``. When
    # ``map`` is the identity, the result is ``f(outer, diff)`` — a bare
    # 2-D Param access that ``_translate_indexed_param`` already handles.
    if (len(sum_factors) == 1
            and len(delta_factors) == 0
            and len(indexed_factors) == 0
            and not other_factors):
        collapsed = _try_sum_kd_collapse(
            sum_factors[0], outer_idx, diff_idx,
            n_outer, var_map, n_diff,
        )
        if collapsed is not None:
            return coeff * collapsed

    # No shape matched — Phase J3 territory.
    raise NotImplementedError(
        f"LoopEqn J translator: cannot classify term {term!r}. "
        f"Factors: deltas={len(delta_factors)}, "
        f"indexed={len(indexed_factors)}, sums={len(sum_factors)}, "
        f"other={len(other_factors)}. Reserved for Phase J3 "
        f"(LoopEqn-native per-entry kernel emitter)."
    )


def _touches_idx(expr: sp.Expr, idx: sp.Idx) -> bool:
    """True when ``expr`` references ``idx`` anywhere in its subtree."""
    target = _name_of(idx)
    return any(isinstance(s, sp.Idx) and _name_of(s) == target
               for s in expr.free_symbols)


def _try_kd_outer_scalars(
    kd: KroneckerDelta,
    scalar_factors: List[sp.Expr],
    outer_idx: sp.Idx,
    diff_idx: sp.Idx,
    n_outer: int,
    n_diff: int,
    var_map: Dict[str, object],
):
    """Pattern 1 (#133): ``KD(diff, [map[outer] | outer]) * Π scalar_factors(outer)``.

    Every ``scalar_factors`` entry must depend only on the outer axis
    (already checked by the caller). They are multiplied together and
    translated into a single 1-D Solverz vector of length ``n_outer``
    via :func:`_translate_index_scalar_to_vec`.

    KD shape handling:

    * Direct ``KD(outer, diff)`` — emit ``Diag(scalar_vec)``.
    * Indirect ``KD(diff, <index expression over outer>)`` resolving
      to ``n_outer`` columns via :func:`resolve_outer_index_values` —
      emit ``Mat_Mul(Diag(scalar_vec), _LoopJacSelectMat(map,
      n_outer, n_diff))``.

    Returns ``None`` on unsupported KD shapes or when the scalar
    product cannot be translated (caller falls back to J3).
    """
    from Solverz.equation.loop_eqn import _LoopJacSelectMat
    from Solverz.sym_algebra.functions import Diag, Mat_Mul

    outer_name = _name_of(outer_idx)
    diff_name = _name_of(diff_idx)

    # Classify the KD shape.
    a0, a1 = kd.args
    col_map_v = None  # None → direct KD
    # Direct: {outer, diff}
    if ({_name_of(a0), _name_of(a1)} == {outer_name, diff_name}):
        col_map_v = None
    else:
        # Indirect: KD(diff, <index expression over outer>)
        matched = False
        for arg_d, arg_m in ((a0, a1), (a1, a0)):
            if not (isinstance(arg_d, sp.Idx) and _name_of(arg_d) == diff_name):
                continue
            map_v = resolve_outer_index_values(
                arg_m, outer_idx, n_outer, var_map)
            if map_v is None or len(map_v) != n_outer:
                continue
            if n_diff > 0 and (int(map_v.min()) < 0 or int(map_v.max()) >= n_diff):
                continue
            col_map_v = map_v
            matched = True
            break
        if not matched:
            return None

    scalar_prod = (sp.Mul(*scalar_factors)
                   if len(scalar_factors) > 1 else scalar_factors[0])
    scalar_vec = _translate_index_scalar_to_vec(
        scalar_prod, outer_idx, var_map, extent=n_outer,
    )
    if scalar_vec is None:
        return None

    diag_expr = Diag(scalar_vec)
    if col_map_v is None:
        if n_diff and n_outer != n_diff:
            return None
        return diag_expr
    nd = n_diff if n_diff > 0 else (int(col_map_v.max()) + 1)
    select = _LoopJacSelectMat(
        sp.Tuple(*[sp.Integer(int(c)) for c in col_map_v]),
        sp.Integer(n_outer),
        sp.Integer(nd),
    )
    return Mat_Mul(diag_expr, select)


def _try_outer_scalar_times_sum_kd(
    outer_scalar_factors: List[sp.Expr],
    sum_node: sp.Sum,
    outer_idx: sp.Idx,
    diff_idx: sp.Idx,
    n_outer: int,
    n_diff: int,
    var_map: Dict[str, object],
):
    """Pattern 2 (#133 bilinear): ``Π outer_scalars(outer) * Sum(...)``
    where the Sum is a Pattern 4 Sum-KD shape.

    Strategy: translate the Sum alone via :func:`_try_sum_kd_collapse`
    to get a matrix expression ``M_inner`` (shape ``n_outer × n_diff``).
    Multiply its rows by the outer scalar vector:

        ``Mat_Mul(Diag(outer_scalar_vec), M_inner)``

    Works whether ``M_inner`` is a bare ``Para``, a
    ``Mat_Mul(SelectMat, Para)`` row-gather, or any composite the
    mutable-mat analyzer accepts.
    """
    from Solverz.sym_algebra.functions import Diag, Mat_Mul

    m_inner = _try_sum_kd_collapse(
        sum_node, outer_idx, diff_idx, n_outer, var_map, n_diff,
    )
    if m_inner is None:
        return None

    scalar_prod = (sp.Mul(*outer_scalar_factors)
                   if len(outer_scalar_factors) > 1
                   else outer_scalar_factors[0])
    outer_vec = _translate_index_scalar_to_vec(
        scalar_prod, outer_idx, var_map, extent=n_outer,
    )
    if outer_vec is None:
        return None
    return Mat_Mul(Diag(outer_vec), m_inner)


def _try_sum_kd_collapse(
    sum_node: sp.Sum,
    outer_idx: sp.Idx,
    diff_idx: sp.Idx,
    n_outer: int,
    var_map: Dict[str, object],
    n_diff: int,
):
    """Pattern 4 (#133): recognise

        Sum(f(outer, dummy) * KroneckerDelta(diff, map[dummy]),
            (dummy, lo, hi))

    and collapse it via ``dummy := inv_map[diff]``.

    **Identity map** (``map[p] == p``): the result is
    ``f(outer, diff)`` — typically a bare ``Indexed(Param[outer, diff])``
    that downstream translation lowers to ``Para(name, dim=2)``.

    **Non-identity map** (bijection ``[0, M) → subset of [0, n_diff)``):
    the body must simplify to a single 2-D ``Param[outer, dummy]``
    (after dropping the KD). The collapsed expression is emitted as

        ``Mat_Mul(Para(V, dim=2), _LoopJacSelectMat(map, M, n_diff))``

    — a constant sparse matrix product. The sparsity analyzer already
    reports the right nnz positions for the Sum-KD shape, and the
    ``is_constant_matrix_deri`` predicate routes the block to the
    constant-value fast path (Value0 baked into ``_data_`` at
    module-build time).

    Returns the translated Solverz expression, or ``None`` when the
    shape doesn't match.
    """
    from Solverz.equation.loop_eqn import _LoopJacSelectMat
    from Solverz.equation.param import ParamBase
    from Solverz.sym_algebra.functions import Mat_Mul
    from Solverz.sym_algebra.symbols import Para

    if len(sum_node.args) != 2:
        return None
    body, sum_range = sum_node.args
    if len(sum_range) != 3:
        return None
    dummy = sum_range[0]
    dummy_name = _name_of(dummy)
    diff_name = _name_of(diff_idx)

    factors = list(body.args) if isinstance(body, sp.Mul) else [body]

    kd_factor = None
    map_obj = None
    for f in factors:
        if not isinstance(f, KroneckerDelta):
            continue
        a0, a1 = f.args
        for arg_d, arg_m in ((a0, a1), (a1, a0)):
            if not (isinstance(arg_d, sp.Idx) and _name_of(arg_d) == diff_name):
                continue
            if not isinstance(arg_m, sp.Indexed):
                continue
            if len(arg_m.indices) != 1:
                continue
            inner = arg_m.indices[0]
            if not (isinstance(inner, sp.Idx) and _name_of(inner) == dummy_name):
                continue
            base_name = arg_m.base.name
            mobj = var_map.get(base_name)
            if not (isinstance(mobj, ParamBase) and mobj.dim == 1):
                continue
            if kd_factor is not None:
                return None  # two KDs — ambiguous, skip
            kd_factor = f
            map_obj = mobj
    if kd_factor is None:
        return None

    map_v = np.asarray(map_obj.v, dtype=np.int64).reshape(-1)
    M = len(map_v)
    # Both matrix rewrites below consume the entire mapping. For a
    # subrange (including an empty sum), keep the bounded entry kernel.
    if sum_range[1:] != (0, M - 1):
        return None
    nd = n_diff if n_diff > 0 else (int(map_v.max()) + 1 if M else 0)
    if nd <= 0 or M == 0:
        return None
    # map must be an injection into [0, n_diff) — otherwise two dummies
    # would collide at the same diff column and the collapse would
    # double-count.
    if int(map_v.min()) < 0 or int(map_v.max()) >= nd:
        return None
    if len(set(map_v.tolist())) != M:
        return None

    is_identity = (M == nd and np.array_equal(map_v, np.arange(nd)))

    # Identity map: substitute dummy := diff and classify the resulting
    # body into a matrix factor + optional scalar-of-diff / scalar-of-outer
    # factors. Emit the matching Solverz expression (bare Para,
    # Mat_Mul(SelectMat_row, Para), or the same composed with
    # Diag(scalar_var) on either side).
    if is_identity:
        other_factors = [f for f in factors if f is not kd_factor]
        substituted_factors = [f.subs(dummy, diff_idx) for f in other_factors]
        return _emit_constant_plus_scalars(
            substituted_factors, outer_idx, diff_idx,
            n_outer, nd, var_map,
        )

    # Non-identity map: require that the body (minus the KD) is a single
    # Indexed(V, outer, dummy) 2-D-Param access. Emit
    # ``Mat_Mul(Para(V, dim=2), _LoopJacSelectMat(map, M, n_diff))``.
    other_factors = [f for f in factors if f is not kd_factor]
    if len(other_factors) != 1:
        return None
    indexed_v = other_factors[0]
    if not isinstance(indexed_v, sp.Indexed):
        return None
    if len(indexed_v.indices) != 2:
        return None
    base_name = indexed_v.base.name
    if base_name not in var_map:
        return None
    v_obj = var_map[base_name]
    if not (isinstance(v_obj, ParamBase) and v_obj.dim == 2):
        return None
    # This product uses V, not its transpose.
    if tuple(map(_name_of, indexed_v.indices)) != (_name_of(outer_idx), dummy_name):
        return None
    val_shape = v_obj.value.shape if v_obj.value is not None else None
    if val_shape is None or len(val_shape) != 2:
        return None
    # V must be (n_outer, M): n_outer rows, one column per dummy entry.
    if val_shape[0] != n_outer or val_shape[1] != M:
        return None

    select_mat = _LoopJacSelectMat(
        sp.Tuple(*[sp.Integer(int(c)) for c in map_v]),
        sp.Integer(M),
        sp.Integer(nd),
    )
    return Mat_Mul(Para(base_name, dim=2), select_mat)


def _emit_constant_plus_scalars(
    substituted_factors: List[sp.Expr],
    outer_idx: sp.Idx,
    diff_idx: sp.Idx,
    n_outer: int,
    n_diff: int,
    var_map: Dict[str, object],
):
    """Given factors of the collapsed body ``Mul(*substituted_factors)``
    after an identity-map Sum-KD dummy substitution, classify each
    factor and assemble a Solverz Jacobian expression.

    Exactly one factor must be the "matrix carrier" — an
    ``Indexed(V, row_axis, diff_idx)`` 2-D-Param access — whose row
    axis is either the bare outer Idx, an indirect gather
    ``row_map[outer]``, or a constant row. All other factors must be
    either numeric constants, scalar expressions that depend only on
    the diff axis, or scalar expressions that depend only on the
    outer axis.

    Returns a Solverz expression routed through the existing constant
    / row-scale / col-scale paths. ``None`` on unsupported shapes.
    """
    from Solverz.equation.loop_eqn import _LoopJacSelectMat
    from Solverz.equation.param import ParamBase
    from Solverz.sym_algebra.functions import Diag, Mat_Mul
    from Solverz.sym_algebra.symbols import Para

    outer_name = _name_of(outer_idx)
    diff_name = _name_of(diff_idx)

    matrix_factor = None
    diff_scalars: List[sp.Expr] = []
    outer_scalars: List[sp.Expr] = []
    coeff = sp.S.One

    def touches(idx: sp.Idx, expr: sp.Expr) -> bool:
        target_name = _name_of(idx)
        return any(_name_of(s) == target_name for s in expr.free_symbols
                   if isinstance(s, sp.Idx))

    for f in substituted_factors:
        if isinstance(f, (sp.Integer, sp.Float, sp.Rational, sp.Number)):
            coeff = coeff * f
            continue
        if isinstance(f, sp.Indexed) and len(f.indices) == 2:
            idx_touches_outer = tuple(
                touches(outer_idx, sp.sympify(ix)) for ix in f.indices
            )
            idx_touches_diff = tuple(
                touches(diff_idx, sp.sympify(ix)) for ix in f.indices
            )
            is_matrix = any(idx_touches_outer) and any(idx_touches_diff)
            if is_matrix:
                if matrix_factor is not None:
                    return None  # two matrix carriers — unsupported
                matrix_factor = f
                continue
        # Not a matrix carrier — treat as a scalar factor
        touches_outer = touches(outer_idx, f)
        touches_diff = touches(diff_idx, f)
        if touches_outer and touches_diff:
            return None  # mixed-axis scalar not supported
        if touches_diff:
            diff_scalars.append(f)
        elif touches_outer:
            outer_scalars.append(f)
        else:
            # Neither outer nor diff — pure constant factor
            coeff = coeff * f

    if matrix_factor is None:
        return None

    if len(outer_scalars) and len(diff_scalars):
        # Would need a 3-arg Mat_Mul(Diag, Matrix, Diag) which the
        # mutable-matrix analyzer can't decompose today.
        return None

    # Locate the matrix's row/col axes.
    m_sol = var_map.get(matrix_factor.base.name)
    if not (isinstance(m_sol, ParamBase) and m_sol.dim == 2):
        return None
    val_shape = m_sol.value.shape if m_sol.value is not None else None
    if val_shape is None or len(val_shape) != 2:
        return None
    idx0, idx1 = matrix_factor.indices
    # Figure out which index is the diff axis vs the row (outer) axis.
    idx0_is_diff = (isinstance(idx0, sp.Idx)
                    and _name_of(idx0) == diff_name)
    idx1_is_diff = (isinstance(idx1, sp.Idx)
                    and _name_of(idx1) == diff_name)
    if idx1_is_diff and not idx0_is_diff:
        row_idx = idx0
        col_idx = idx1
        source_row_count = val_shape[0]
        source_col_count = val_shape[1]
        transposed = False
    elif idx0_is_diff and not idx1_is_diff:
        # Carrier is V[diff, outer] — the transpose — outside the
        # analyzer's supported shape set for this session.
        return None
    else:
        return None
    if source_col_count != n_diff:
        return None

    row_select = _resolve_row_gather(
        row_idx, outer_idx, n_outer, var_map, source_row_count,
    )
    if row_select is None:
        return None
    row_map_v, row_is_identity = row_select

    para_expr = Para(matrix_factor.base.name, dim=2)
    if row_is_identity and source_row_count == n_outer:
        matrix_expr = para_expr
    else:
        select_row = _LoopJacSelectMat(
            sp.Tuple(*[sp.Integer(int(r)) for r in row_map_v]),
            sp.Integer(n_outer),
            sp.Integer(source_row_count),
        )
        matrix_expr = Mat_Mul(select_row, para_expr)

    if diff_scalars:
        scalar_expr = sp.Mul(*diff_scalars) if len(diff_scalars) > 1 else diff_scalars[0]
        vec = _translate_index_scalar_to_vec(
            scalar_expr, diff_idx, var_map, extent=n_diff,
        )
        if vec is None:
            return None
        result = Mat_Mul(matrix_expr, Diag(vec))
    elif outer_scalars:
        scalar_expr = sp.Mul(*outer_scalars) if len(outer_scalars) > 1 else outer_scalars[0]
        vec = _translate_index_scalar_to_vec(
            scalar_expr, outer_idx, var_map, extent=n_outer,
        )
        if vec is None:
            return None
        result = Mat_Mul(Diag(vec), matrix_expr)
    else:
        result = matrix_expr

    if coeff != sp.S.One:
        result = coeff * result
    return result


def _translate_index_scalar_to_vec(
    expr: sp.Expr,
    index_idx: sp.Idx,
    var_map: Dict[str, object],
    *,
    extent: int = 0,
):
    """Translate a scalar sympy expression that depends on ``index_idx``
    into a Solverz 1-D vector expression.

    Supported shapes:

    * ``Indexed(Base, index_idx)`` where ``Base`` resolves to a
      1-D ``Var`` / ``Param`` → full ``iVar(Base)`` /
      ``Para(Base, dim=1)`` reference.
    * ``Indexed(Base, Indexed(gather_param, index_idx))`` — indirect
      gather via a 1-D integer ``Param`` — → ``iVar(Base)[Para(gather)]``
      or ``Para(Base)[Para(gather)]``. Size equals ``len(gather)``.
    * Numeric literals — passthrough.
    * ``Add`` / ``Mul`` / ``Pow`` — recurse element-wise.
    * Unary sympy ``Function`` (``sign``, ``Abs``, ``cos``, ``sin``,
      ``exp``, ``log``, ``sqrt``, ``heaviside``…) applied to a
      translated inner — sympy's NumPy printer maps these to the
      matching element-wise numpy operations.

    Returns ``None`` on unsupported shapes so callers can fall back to
    Phase J3 rather than silently mistranslate.
    """
    from Solverz.equation.param import ParamBase
    from Solverz.sym_algebra.symbols import Para
    from Solverz.variable.ssymbol import Var as SolVar

    idx_name = _name_of(index_idx)

    def walk(node: sp.Expr):
        if isinstance(node, (sp.Integer, sp.Float, sp.Rational, sp.Number)):
            return node
        if isinstance(node, sp.Indexed):
            base_name = node.base.name
            sol_obj = var_map.get(base_name)
            if sol_obj is None:
                return None
            if len(node.indices) != 1:
                return None
            ix = node.indices[0]
            if isinstance(ix, sp.Idx) and _name_of(ix) == idx_name:
                # A vector used as a scale must span exactly this axis.
                if extent and getattr(getattr(sol_obj, 'value', None), 'size', None) != extent:
                    return None
                if isinstance(sol_obj, ParamBase):
                    if sol_obj.dim != 1:
                        return None
                    return Para(sol_obj.name, dim=1)
                if isinstance(sol_obj, SolVar):
                    return sol_obj.symbol
                return None
            if isinstance(ix, sp.Indexed) and len(ix.indices) == 1:
                inner = ix.indices[0]
                if not (isinstance(inner, sp.Idx)
                        and _name_of(inner) == idx_name):
                    return None
                gather_name = ix.base.name
                gather_obj = var_map.get(gather_name)
                if not (isinstance(gather_obj, ParamBase)
                        and gather_obj.dim == 1
                        and gather_obj.v is not None
                        and np.issubdtype(np.asarray(gather_obj.v).dtype, np.integer)):
                    return None
                if extent and gather_obj.v.size != extent:
                    return None
                gather_para = Para(gather_name, dim=1)
                if isinstance(sol_obj, ParamBase) and sol_obj.dim == 1:
                    return Para(sol_obj.name, dim=1)[gather_para]
                if isinstance(sol_obj, SolVar):
                    return sol_obj.symbol[gather_para]
                return None
            return None
        if isinstance(node, sp.Add):
            parts = [walk(a) for a in node.args]
            if any(p is None for p in parts):
                return None
            return sp.Add(*parts)
        if isinstance(node, sp.Mul):
            parts = [walk(a) for a in node.args]
            if any(p is None for p in parts):
                return None
            return sp.Mul(*parts)
        if isinstance(node, sp.Pow):
            b = walk(node.base)
            e = walk(node.exp)
            if b is None or e is None:
                return None
            return sp.Pow(b, e)
        if isinstance(node, sp.Function) and len(node.args) == 1:
            arg = walk(node.args[0])
            if arg is None:
                return None
            return node.func(arg)
        return None

    return walk(expr)


def _indirect_kd_is_identity(
    d: KroneckerDelta,
    outer_idx: sp.Idx,
    diff_idx: sp.Idx,
    n_outer: int,
    var_map: Dict[str, object],
    n_diff: int,
) -> bool:
    """True when ``d`` has the form ``KD(diff, map[outer])`` (or the
    symmetric ``KD(map[outer], diff)``) with ``map`` a 1-D integer
    ``Param`` of length ``n_outer`` whose values are ``[0, 1, …,
    n_outer-1]`` and ``n_outer == n_diff``.

    In that configuration the indirect delta is numerically identical
    to the direct ``KD(outer, diff)``, so any pattern built on the
    direct form (e.g. Phase J2 DiagTerm) applies unchanged.
    """
    from Solverz.equation.param import ParamBase

    outer_name = _name_of(outer_idx)
    diff_name = _name_of(diff_idx)
    a0, a1 = d.args
    for arg_d, arg_m in ((a0, a1), (a1, a0)):
        if not (isinstance(arg_d, sp.Idx) and _name_of(arg_d) == diff_name):
            continue
        if not isinstance(arg_m, sp.Indexed):
            continue
        if len(arg_m.indices) != 1:
            continue
        inner = arg_m.indices[0]
        if not (isinstance(inner, sp.Idx) and _name_of(inner) == outer_name):
            continue
        map_name = arg_m.base.name
        map_obj = var_map.get(map_name)
        if not (isinstance(map_obj, ParamBase) and map_obj.dim == 1):
            continue
        from Solverz.equation.reduce import _as_int_gather
        map_v = _as_int_gather(map_obj.v)
        if map_v is None or len(map_v) != n_outer:
            continue
        if n_diff != n_outer:
            continue
        if np.array_equal(map_v, np.arange(n_outer)):
            return True
    return False


def _resolve_row_gather(
    row_idx: sp.Expr,
    outer_idx: sp.Idx,
    n_outer: int,
    var_map: Dict[str, object],
    source_row_count: int,
):
    """Return ``(row_map_1d, is_identity)`` describing how the outer
    axis gathers rows of the source 2-D Param, or ``None`` when the
    row-index shape isn't recognised.

    Three supported cases:

    1. ``row_idx == outer_idx`` — the LoopEqn's outer iterates rows
       ``0..n_outer-1``. ``row_map = np.arange(n_outer)`` and
       ``is_identity = (n_outer == source_row_count)``.

    2. ``row_idx == Indexed(row_map_param, outer_idx)`` — row axis is
       gathered via a 1-D integer Param of length ``n_outer``; values
       must lie in ``[0, source_row_count)``.

    3. ``row_idx == Integer(k)`` with ``0 <= k < source_row_count`` —
       a constant row slice. Treated as ``row_map = [k] * n_outer``
       (every outer iteration picks the same row). Rare; covered for
       completeness.
    """
    from Solverz.equation.param import ParamBase

    outer_name = _name_of(outer_idx)

    if isinstance(row_idx, sp.Idx) and _name_of(row_idx) == outer_name:
        row_map = np.arange(n_outer, dtype=np.int64)
        is_identity = (n_outer == source_row_count)
        return row_map, is_identity

    if isinstance(row_idx, sp.Indexed):
        if len(row_idx.indices) != 1:
            return None
        inner = row_idx.indices[0]
        if not (isinstance(inner, sp.Idx) and _name_of(inner) == outer_name):
            return None
        map_name = row_idx.base.name
        map_obj = var_map.get(map_name)
        if not (isinstance(map_obj, ParamBase) and map_obj.dim == 1):
            return None
        row_map = np.asarray(map_obj.v, dtype=np.int64).reshape(-1)
        if len(row_map) != n_outer:
            return None
        if int(row_map.min()) < 0 or int(row_map.max()) >= source_row_count:
            return None
        is_identity = np.array_equal(row_map, np.arange(source_row_count))
        return row_map, is_identity

    if isinstance(row_idx, (sp.Integer, int)):
        k = int(row_idx)
        if k < 0 or k >= source_row_count:
            return None
        row_map = np.full(n_outer, k, dtype=np.int64)
        return row_map, False

    return None


def _split_param_var_indexed(indexed_factors,
                              var_map: Dict[str, object],
                              outer_name: str,
                              diff_name: str):
    """Given two ``Indexed`` factors, identify which is the 2-D
    ``Param`` accessed as ``[outer, diff]`` (or ``[diff, outer]``)
    and which is the 1-D ``Var`` / ``Param`` accessed as a single
    index. Returns ``(param_idx, var_idx)`` or ``(None, None)`` if
    neither factor is a clean 2-D Param.
    """
    from Solverz.equation.param import ParamBase
    from Solverz.variable.ssymbol import Var

    if len(indexed_factors) != 2:
        return None, None

    def is_2d_param(idx_node):
        sol = var_map.get(idx_node.base.name)
        return (isinstance(sol, ParamBase)
                and sol.dim == 2
                and len(idx_node.indices) == 2)

    def indices_match_outer_diff(idx_node):
        names = {_name_of(ix) for ix in idx_node.indices}
        return names == {outer_name, diff_name}

    def is_1d_var(idx_node):
        sol = var_map.get(idx_node.base.name)
        return (isinstance(sol, Var)
                and len(idx_node.indices) == 1)

    a, b = indexed_factors
    if (is_2d_param(a) and indices_match_outer_diff(a)
            and is_1d_var(b)):
        return a, b
    if (is_2d_param(b) and indices_match_outer_diff(b)
            and is_1d_var(a)):
        return b, a
    return None, None


def _sum_to_matmul(sum_node: sp.Sum,
                    outer_idx: sp.Idx,
                    var_map: Dict[str, object], *, n_outer: int = None) -> sp.Expr:
    """Recognise ``Sum(Param[outer, dummy] * Var[dummy], (dummy, 0,
    n-1))`` and translate to ``Mat_Mul(Para(param), iVar(var))``.

    This is the matmul-fingerprint used by the DiagTerm classifier.
    The mutable-matrix analyzer downstream will pre-compute the
    ``Mat_Mul`` as a dense vector in the ``J_`` wrapper via
    ``SolCF.csc_matvec`` (if the Param is sparse) and pass it to
    ``inner_J`` as a ``diag_term`` scaling vector.

    Limitations:
    - Exactly one 2-D ``Param`` factor indexed ``[outer, dummy]``
    - Exactly one 1-D ``Var`` factor indexed ``[dummy]``
    - Any other factors must be pure numeric coefficients (which
      get multiplied into the final Mat_Mul)
    """
    from Solverz.equation.param import ParamBase
    from Solverz.sym_algebra.functions import Mat_Mul
    from Solverz.sym_algebra.symbols import iVar
    from Solverz.variable.ssymbol import Var

    if len(sum_node.args) != 2:
        raise NotImplementedError(
            f"_sum_to_matmul: unsupported Sum shape {sum_node}"
        )
    body = sum_node.args[0]
    dummy, _lo, _hi = sum_node.args[1]
    dummy_name = _name_of(dummy)
    outer_name = _name_of(outer_idx)

    if isinstance(body, sp.Mul):
        factors = list(body.args)
    else:
        factors = [body]

    coeff = sp.S.One
    param_node = None
    var_node = None
    for f in factors:
        if isinstance(f, (sp.Integer, sp.Float, sp.Rational, sp.Number)):
            coeff = coeff * f
            continue
        if isinstance(f, sp.Indexed):
            base_name = f.base.name
            sol = var_map.get(base_name)
            if sol is None:
                raise NotImplementedError(
                    f"_sum_to_matmul: Indexed {base_name!r} has no "
                    f"var_map entry"
                )
            if (isinstance(sol, ParamBase) and sol.dim == 2
                    and len(f.indices) == 2):
                if tuple(map(_name_of, f.indices)) != (outer_name, dummy_name):
                    raise NotImplementedError(
                        f"_sum_to_matmul: 2-D Param {base_name!r} "
                        f"indexed {f.indices} — expected "
                        f"[{outer_name}, {dummy_name}]"
                    )
                if param_node is not None:
                    raise NotImplementedError(
                        f"_sum_to_matmul: multiple 2-D Params in "
                        f"Sum body — not supported"
                    )
                param_node = f
                continue
            if (isinstance(sol, Var) and len(f.indices) == 1
                    and _name_of(f.indices[0]) == dummy_name):
                if var_node is not None:
                    raise NotImplementedError(
                        f"_sum_to_matmul: multiple 1-D Vars at "
                        f"dummy — not supported"
                    )
                var_node = f
                continue
            raise NotImplementedError(
                f"_sum_to_matmul: unexpected Indexed factor {f}"
            )
        raise NotImplementedError(
            f"_sum_to_matmul: non-Indexed / non-numeric factor {f} "
            f"in Sum body — reserved for Phase J3"
        )

    if param_node is None or var_node is None:
        raise NotImplementedError(
            f"_sum_to_matmul: expected one 2-D Param and one 1-D "
            f"Var in Sum body, got param={param_node}, var={var_node}"
        )

    var_sol_obj = var_map[var_node.base.name]
    shape = getattr(var_map[param_node.base.name].v, 'shape', None)
    if (shape is None or (n_outer is not None and shape[0] != n_outer)
            or (_lo, _hi) != (0, shape[1] - 1)
            or getattr(var_sol_obj.value, 'size', None) != shape[1]):
        raise NotImplementedError("Sum requires a bounded matrix-vector product")
    return coeff * Mat_Mul(
        Para(param_node.base.name, dim=2),
        var_sol_obj.symbol,
    )
