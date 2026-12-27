"""Numba-compatible LoopEqn body translator, trig hoisting, and freeze policy."""
from __future__ import annotations

from typing import Dict, List

import numpy as np
import sympy as sp
from sympy.functions.special.tensor_functions import KroneckerDelta

from Solverz.equation.reduce import (
    Reduce,
    _as_int_gather,
    lower_reductions,
    zero_preserving_arg,
)


# Numba compiles a global NumPy array into a function as a constant only when
# the array is C or F contiguous and holds at most this many bytes; see
# ``BaseContext.make_constant_array`` in ``numba/core/base.py``. Any other
# global array is embedded by its address, which marks the function as using
# dynamic globals, and Numba then refuses to cache the function. The limit is
# a local variable of that method, so it cannot be imported and is repeated
# here. ``test_numba_freeze_limit_matches_numba`` fails if Numba changes it.
_NUMBA_FREEZE_LIMIT = 10 ** 6


def numba_freezes(arr: np.ndarray) -> bool:
    """Whether Numba compiles a global reference to ``arr`` as a constant.

    The generated LoopEqn functions read an array that Numba freezes as a
    module-level global, which keeps them cacheable and lets LLVM treat the
    data as known. Any other array must reach them as an argument, because a
    global reference to it disables Numba's cache (issues #162 and #170).
    """
    return (arr.nbytes <= _NUMBA_FREEZE_LIMIT
            and (arr.flags.c_contiguous or arr.flags.f_contiguous))


def _zero_when_absent(expr, sparse_entries):
    """Prove a term zero when the given indexed reads are absent.

    This is a structural test on the expression, independent of the current
    state. Unknown operations keep the full domain. Arithmetic is assumed
    finite and defined at all points of the declared sum.
    """
    if expr in sparse_entries or expr == sp.S.Zero:
        return True
    if isinstance(expr, Reduce):
        return _zero_when_absent(expr.body, sparse_entries)
    if isinstance(expr, sp.Mul):
        return any(_zero_when_absent(a, sparse_entries) for a in expr.args)
    if isinstance(expr, sp.Add):
        return all(_zero_when_absent(a, sparse_entries) for a in expr.args)
    child = zero_preserving_arg(expr)
    return child is not None and _zero_when_absent(child, sparse_entries)


def _has_nested_sum(expr):
    """SymPy may flatten directly nested reductions into one multi-limit Sum."""
    return any(len(s.limits) > 1 or s.function.has(sp.Sum)
               for s in expr.atoms(sp.Sum))


def _sum_sparse_reads(reduction, var_map, active_rows):
    """Return exact row reads in deterministic order, including indirect rows."""
    from Solverz.equation.param import ParamBase

    dummy, lo, hi = reduction.limit
    reads = []
    for node in reduction.body.atoms(sp.Indexed):
        obj = var_map.get(node.base.name)
        if not (isinstance(obj, ParamBase) and getattr(obj, 'sparse', False) and obj.dim == 2
                and len(node.indices) == 2 and str(node.indices[1]) == str(dummy)):
            continue
        row = node.indices[0]
        idx = row.indices[0] if isinstance(row, sp.Indexed) and len(row.indices) == 1 else row
        if (isinstance(idx, sp.Idx) and str(idx) in active_rows
                and lo == 0 and hi == obj.v.shape[1] - 1):
            reads.append(node)
    return sorted(reads, key=str)


def _find_sum_sparse_walker(sum_node, var_map, outer_name):
    """Compatibility hook for printers that can walk only one CSR row."""
    if _has_nested_sum(sum_node):
        return None
    reads = _sum_sparse_reads(lower_reductions(sum_node), var_map, (outer_name,))
    if len(reads) == 1 and _zero_when_absent(sum_node.function, set(reads)):
        node = reads[0]
        base = node.base.name
        return base, var_map[base], node.indices[0]
    return None


def _emit_loop_term(body, dummy, state, acc_name, indent, live=(), **bindings):
    """Emit inner initializers and loops *inside* their enclosing iteration."""
    child = dict(state, prelude=[], **bindings)
    child['bound_indices'] = state.get('bound_indices', ()) + (dummy.name,)
    child['loop_locals'] = state.get('loop_locals', ()) + live
    root = 'reduce_helpers' not in state
    if root:
        child['reduce_helpers'] = []
    term = _translate_loop_body_njit(body, child)
    state['acc_counter'] = child['acc_counter']
    lines = state['prelude']
    if root:
        lines.extend(indent + stmt for stmt in child['reduce_helpers'])
    if len(child['bound_indices']) % 8 == 0 and child['prelude']:
        # Python limits statically nested loop blocks in one code object.
        # Split deep loops into sibling helpers with explicit live indices
        # and cursor values. Domain sizes never affect the generated code.
        helper = f"{acc_name}_inner"
        args = ', '.join(child['bound_indices'] + child['loop_locals'])
        helpers = child['reduce_helpers']
        helpers.append(f"def {helper}({args}):")
        helpers.extend('    ' + stmt for stmt in child['prelude'])
        helpers.append(f"    return {term}")
        term = f"{helper}({args})"
    else:
        lines.extend(indent + stmt for stmt in child['prelude'])
    lines.append(f"{indent}{acc_name} += {term}")


def _emit_merged_sum(body, limit, reads, state, acc_name, acc_idx):
    """Merge sorted rows in column order, with no dense row temporary.

    An absent coefficient is zero. Only skip absent *columns* when the
    entire summand is zero there. Otherwise advance the same cursors in
    the declared range, including empty rows. This also handles two
    different row gathers into the same matrix.
    """
    dummy, lo, hi = limit
    column = dummy.name
    lines = state['prelude']
    lines.append(f"{acc_name} = 0.0")
    values = dict(state.get('csr_values', {}))
    cursors = []
    for k, node in enumerate(reads):
        prefix = f"_sz_merge_{acc_idx}_{k}"
        csr = f"_sz_csr_{node.base.name}"
        row = _translate_index_njit(node.indices[0], state)
        pos, end, col = prefix + "_p", prefix + "_end", prefix + "_col"
        lines.append(f"{pos} = {csr}_indptr[{row}]")
        lines.append(f"{end} = {csr}_indptr[{row} + 1]")
        values[node] = prefix + "_value"
        cursors.append((pos, end, col, csr))

    sparse = _zero_when_absent(body, set(reads))
    if sparse:
        active = ' or '.join(f"{p} < {end}" for p, end, _, _ in cursors)
        lines.append(f"while {active}:")
    else:
        lines.append(f"for {column} in range({int(lo)}, {int(hi) + 1}):")
    for pos, end, col, csr in cursors:
        lines.append(f"    {col} = {csr}_indices[{pos}] if {pos} < {end} else {int(hi)+1}")
    if sparse:
        # Generated modules can bind min to numpy.min.
        lines.append(f"    {column} = {cursors[0][2]}")
        for _, _, col, _ in cursors[1:]:
            lines.append(f"    if {col} < {column}:")
            lines.append(f"        {column} = {col}")

    required = []
    for node, (pos, _, col, csr) in zip(reads, cursors):
        value = values[node]
        lines.append(f"    {value} = 0.0")
        lines.append(f"    if {col} == {column}:")
        lines.append(f"        {value} = {csr}_data[{pos}]")
        lines.append(f"        {pos} += 1")
        if sparse and _zero_when_absent(body, {node}):
            required.append(f"{col} == {column}")

    # Multiplicative factors can reduce the union to an intersection.
    indent = '    '
    if required:
        lines.append(f"    if {' and '.join(required)}:")
        indent *= 2
    _emit_loop_term(body, dummy, state, acc_name, indent,
                    live=tuple(values[node] for node in reads), csr_values=values)
    return acc_name


def _csr_point_args(base_name: str, walker_args) -> List[str]:
    """The CSR arrays of the sparse Param ``base_name`` that its point-lookup
    helper ``_sz_csr_<base_name>_point`` takes after ``row`` and ``col``.

    These are the arrays among ``walker_args`` that its caller receives as
    arguments because Numba would not freeze them; the helper reads the
    other ones as module-level globals. The helper's signature and every
    call to it are built from this one list (issues #162 and #170).
    """
    return [f'_sz_csr_{base_name}_{part}' for part in ('data', 'indices', 'indptr')
            if f'_sz_csr_{base_name}_{part}' in walker_args]


def _is_integral_float_gather(expr, state) -> bool:
    """True when expr reads a 1-D floating Param whose entries are exact integers."""
    from Solverz.equation.param import ParamBase, TimeSeriesParam

    var_map = state.get('var_map')
    if var_map is None or not isinstance(expr, sp.Indexed) or len(expr.indices) != 1:
        return False
    name = expr.base.name
    cache = state.setdefault('_float_gather_cache', {})
    if name in cache:
        return cache[name]
    obj = var_map.get(name)
    result = False
    if (isinstance(obj, ParamBase) and not isinstance(obj, TimeSeriesParam)
            and not obj.triggerable and obj.dim == 1 and obj.v is not None):
        arr = np.asarray(obj.v)
        result = bool(np.issubdtype(arr.dtype, np.floating)
                      and _as_int_gather(arr) is not None)
    cache[name] = result
    return result


def _translate_index_njit(expr, state) -> str:
    """Translate an array-subscript expression, casting integral-float gathers to int."""
    prev = state.get('in_index', False)
    state['in_index'] = True
    try:
        return _translate_loop_body_njit(expr, state)
    finally:
        state['in_index'] = prev


def _translate_loop_body_njit(expr, state) -> str:
    """Numba-compatible body translator shared by the inline
    ``_build_num_eqn`` path and the JIT ``print_njit_source`` path.

    Numba's ``@njit`` does not accept generator expressions, and the
    inline path also benefits from the same explicit-accumulator shape
    (consistent code, single translator to maintain). Each ``sympy.Sum``
    in the body is hoisted into an explicit accumulator variable that is
    initialised inside the outer loop and incremented by an explicit
    inner ``for`` loop; the for-loop statements are appended to
    ``state['prelude']`` and the accumulator's name is returned in place
    of the ``Sum`` expression.

    Parameters
    ----------
    expr : sympy.Expr
        Sub-expression to translate.
    state : dict
        Mutable walker state. Must contain:

        - ``acc_counter`` (int — increments per ``Sum`` encountered)
        - ``prelude`` (list[str] — accumulator + for-loop statements)
        - ``var_map`` (dict — IndexedBase-name → Var/Param, for sparse
          walker detection)
        - ``outer_name`` (str — the LoopEqn outer index name, used to
          recognise the walker access pattern ``M[outer, dummy]``)
        - ``sparse_walker_ctx`` (None or dict with ``node`` and
          ``kk_var``; when set, the exact matching indexed read is rewritten to ``_sz_csr_<base>_data[kk_var]``)

    Sparse walker rewrite
    ---------------------
    When the summand vanishes in the absence of a single sparse
    coefficient ``M[outer, dummy]``, the Sum is rewritten from::

        _sz_loop_acc_N = 0.0
        for j in range(0, n_cols):
            _sz_loop_acc_N += <body with M[i, j], ux[j], ...>

    to::

        _sz_loop_acc_N = 0.0
        for _sz_kk_N in range(_sz_csr_M_indptr[i], _sz_csr_M_indptr[i + 1]):
            j = _sz_csr_M_indices[_sz_kk_N]
            _sz_loop_acc_N += <body with M[i,j] → _sz_csr_M_data[_sz_kk_N],
                              ux[j] → ux[j] (j is still in scope)>

    i.e. the outer loop iterates CSR row ``i`` directly, visiting only
    stored non-zeros of ``M``. Co-dummy-accesses like ``ux[j]`` stay
    literal because ``j`` is still a live variable bound to the current
    column index.

    Notes
    -----
    A Reduce owns exactly one domain. Its body may hold further Reduce
    nodes underneath arbitrary arithmetic or a chain of flattened limits.
    """
    if isinstance(expr, sp.Sum):
        expr = lower_reductions(expr)
    if isinstance(expr, Reduce):
        dummy, lo, hi = limit = expr.limit
        active = (state['outer_name'],) + state.get('bound_indices', ())
        if dummy.name in active:
            raise NotImplementedError(
                f"LoopEqn Sum requires distinct active index names, got {dummy}")
        inner_body = expr.body
        reads = _sum_sparse_reads(expr, state['var_map'], active)

        acc_idx = state['acc_counter']
        state['acc_counter'] += 1
        acc_name = f"_sz_loop_acc_{acc_idx}"

        if not reads:
            # Dense path — identical to the original behaviour.
            state['prelude'].append(f"{acc_name} = 0.0")
            state['prelude'].append(
                f"for {dummy.name} in range({int(lo)}, {int(hi) + 1}):"
            )
            _emit_loop_term(inner_body, dummy, state, acc_name, '    ')
            return acc_name

        if len(reads) > 1 or not _zero_when_absent(inner_body, set(reads)):
            return _emit_merged_sum(inner_body, limit, reads, state, acc_name, acc_idx)

        # Retain the direct, branch-free CSR loop for a single coefficient.
        walker_name = reads[0].base.name
        row_expr = reads[0].indices[0]
        kk_name = f"_sz_kk_{acc_idx}"
        row_name = f"_sz_row_{acc_idx}"

        # Decide whether the CSR row is the outer index directly
        # (``row_expr`` is a bare ``sp.Idx`` matching the outer loop
        # variable) or an indirect lookup via a 1-D int ``Param``
        # (``row_expr`` is an ``Indexed`` ``map_param[outer_idx]``).
        # In the indirect case we materialise the row to a local
        # variable once and then reuse it for both ``indptr`` bounds
        # — numba's type inference keeps this as an int64 scalar.
        if isinstance(row_expr, sp.Idx):
            row_code = row_expr.name
            state['prelude'].append(f"{acc_name} = 0.0")
        else:
            row_code = row_name
            state['prelude'].append(
                f"{row_name} = {_translate_index_njit(row_expr, state)}"
            )
            state['prelude'].append(f"{acc_name} = 0.0")
        state['prelude'].append(
            f"for {kk_name} in range("
            f"_sz_csr_{walker_name}_indptr[{row_code}], "
            f"_sz_csr_{walker_name}_indptr[{row_code} + 1]"
            f"):"
        )
        state['prelude'].append(
            f"    {dummy.name} = _sz_csr_{walker_name}_indices[{kk_name}]"
        )
        values = dict(state.get('csr_values', {}))
        values[reads[0]] = f"_sz_csr_{walker_name}_data[{kk_name}]"
        _emit_loop_term(inner_body, dummy, state, acc_name, '    ',
                        live=(kk_name,), csr_values=values)
        return acc_name

    if isinstance(expr, sp.Add):
        parts = [_translate_loop_body_njit(a, state) for a in expr.args]
        return "(" + " + ".join(parts) + ")"
    if isinstance(expr, sp.Mul):
        delta_factors = []
        other_factors = []
        for a in expr.args:
            if isinstance(a, KroneckerDelta):
                delta_factors.append(a)
            else:
                other_factors.append(a)
        if delta_factors and other_factors:
            # The product is zero unless every delta holds, so the Sums
            # among the other factors get a prelude of their own that runs
            # only under the delta condition. Otherwise a sparse Jacobian
            # kernel walks the whole row at every nonzero of the row, to use
            # the result at the one nonzero where the delta holds (issue
            # #179). The expression returned is unchanged, and so are the
            # values it computes.
            outer_prelude, first_acc = state['prelude'], state['acc_counter']
            state['prelude'] = []
            try:
                other_parts = [_translate_loop_body_njit(a, state)
                               for a in other_factors]
            finally:
                guarded, state['prelude'] = state['prelude'], outer_prelude
            other_code = " * ".join(other_parts)
            conds = []
            for d in delta_factors:
                ac = _translate_index_njit(d.args[0], state)
                bc = _translate_index_njit(d.args[1], state)
                conds.append(f"{ac} == {bc}")
            cond_code = " and ".join(conds)
            if guarded:
                outer_prelude.append(f"if {cond_code}:")
                outer_prelude.extend(f"    {stmt}" for stmt in guarded)
                # The expression reads these accumulators only where the
                # condition holds, but Numba needs them bound on both paths.
                accs = [f"_sz_loop_acc_{n}"
                        for n in range(first_acc, state['acc_counter'])]
                if accs:
                    outer_prelude.append("else:")
                    outer_prelude.extend(f"    {acc} = 0.0" for acc in accs)
            return f"(({other_code}) if {cond_code} else 0.0)"
        parts = [_translate_loop_body_njit(a, state) for a in expr.args]
        return "(" + " * ".join(parts) + ")"
    if isinstance(expr, sp.Pow):
        base = _translate_loop_body_njit(expr.args[0], state)
        exp = _translate_loop_body_njit(expr.args[1], state)
        return f"({base} ** {exp})"
    if isinstance(expr, KroneckerDelta):
        # ``KroneckerDelta(a, b)`` appears in J-side canonical
        # expressions when the delta's second argument is NOT the
        # sum dummy (e.g. ``δ(i, k)`` where ``i`` is the outer index
        # and ``k`` is the diff index). Emit a Python conditional —
        # valid both for pure Python (inline path) and ``@njit``
        # (module path). For J-side kernels both operand names are
        # loop variables in scope (``outer_name`` and the diff
        # index name), so the comparison resolves at runtime.
        #
        # Integer (``1`` / ``0``) instead of float (``1.0`` /
        # ``0.0``) so callers can build *integer-valued* index
        # expressions like ``Tsp_all[off + k - 1 + 2 *
        # KroneckerDelta(k, 0)]`` to clamp out-of-range stencil
        # accesses at boundary cells without introducing a float
        # index that numpy refuses. Downstream arithmetic with the
        # float bodies of ``sp.Sum`` / ``sp.Mul`` still promotes to
        # float as needed via Python's own int→float coercion.
        a_code = _translate_index_njit(expr.args[0], state)
        b_code = _translate_index_njit(expr.args[1], state)
        return f"(1 if {a_code} == {b_code} else 0)"
    if isinstance(expr, sp.Indexed):
        base_name = expr.base.name
        ctx = state.get('sparse_walker_ctx')
        if expr in state.get('csr_values', {}):
            return state['csr_values'][expr]
        if ctx is not None and expr == ctx['node']:
            # Rewrite sparse walker access to a CSR data load. Index
            # correctness (must be [outer, dummy]) is guaranteed by
            # ``_collect_sparse_walkers`` at __init__ time.
            return f"_sz_csr_{base_name}_data[{ctx['kk_var']}]"
        # Point access to a sparse 2-D Param *outside* any walker.
        # Common when the canonical Jacobian collapses a ``δ(j, k)``
        # inside ``Sum(..., j)`` into the point ``M[row, k]``. Numba
        # cannot type ``csc_array`` function arguments, so rewrite
        # this to a module-level ``@njit`` scalar-lookup helper and
        # record the walker name so the caller (LoopEqnDiff.__init__
        # or the module_printer) emits the helper definition.
        var_map = state.get('var_map')
        if (var_map is not None and len(expr.indices) == 2):
            from Solverz.equation.param import ParamBase
            sol_obj = var_map.get(base_name)
            if (isinstance(sol_obj, ParamBase)
                    and getattr(sol_obj, 'sparse', False)
                    and sol_obj.dim == 2):
                row_code = _translate_index_njit(
                    expr.indices[0], state)
                col_code = _translate_index_njit(
                    expr.indices[1], state)
                if 'sparse_point_helpers' not in state and state.get('bound_indices'):
                    # In Sum_k Sum_j A[i,j]*B[j,k], row j is unavailable
                    # when k is bound. Read B at the innermost use instead.
                    csr = f"_sz_csr_{base_name}"
                    slot = state['acc_counter']
                    state['acc_counter'] += 1
                    pos, value = f"_sz_pos_read_{slot}", f"_sz_value_read_{slot}"
                    state['prelude'].extend([
                        f"{value} = 0.0",
                        f"for {pos} in range({csr}_indptr[{row_code}], "
                        f"{csr}_indptr[{row_code} + 1]):",
                        f"    if {csr}_indices[{pos}] == {col_code}:",
                        f"        {value} = {csr}_data[{pos}]",
                        "        break",
                    ])
                    return value
                # A sparse Jacobian kernel knows the row and the column of
                # every nonzero it evaluates, so it can read the entry at a
                # position computed when the pattern is built instead of
                # searching the row for it (issue #179). ``point_position``
                # returns None where the entry does not follow from the
                # nonzero alone, and the search helper is used there.
                point_position = state.get('point_position')
                if point_position is not None:
                    code = point_position(base_name, row_code, col_code)
                    if code is not None:
                        return code
                state.setdefault('sparse_point_helpers', set()).add(
                    base_name)
                call_args = [row_code, col_code] + _csr_point_args(
                    base_name, state.get('walker_args', ()))
                return (f"_sz_csr_{base_name}_point("
                        f"{', '.join(call_args)})")
        index_strs = [_translate_index_njit(idx, state)
                      for idx in expr.indices]
        code = f"{base_name}[{', '.join(index_strs)}]"
        if state.get('in_index') and _is_integral_float_gather(expr, state):
            gathers = state.get('float_gathers')
            if gathers is not None:
                gathers.add(base_name)
            else:
                return f"int({code})"
        return code
    if isinstance(expr, sp.Idx):
        return expr.name
    if isinstance(expr, sp.Symbol):
        return expr.name
    if isinstance(expr, sp.Integer):
        # Integer literals must stay int in the generated Python
        # source — numpy 2.x rejects float scalars as array
        # indices, and ``Cp[0]`` / ``indices[_sz_kk]`` show up in
        # both the body (scalar Param element access) and the
        # sparse-walker inner loop.
        return str(int(expr))
    if expr is sp.oo:
        return 'np.inf'
    if expr is -sp.oo:
        return '-np.inf'
    if isinstance(expr, (sp.Float, sp.Rational)):
        return str(float(expr))
    if isinstance(expr, int):
        return str(expr)
    if isinstance(expr, float):
        return str(expr)
    # Sympy / Solverz function nodes — trig, exp / log, abs, sign,
    # heaviside, arctan2, etc. Matches the numpy backends Solverz's
    # own ``_numpycode`` methods emit (see
    # ``Solverz/sym_algebra/functions.py``), so the LoopEqn-generated
    # code uses the same symbols numba already imports at module level.
    if isinstance(expr, sp.Function):
        fname = expr.func.__name__
        mapped = _FUNCTION_NUMPY_MAP.get(fname)
        if mapped is not None:
            # A transcendental function of one entry of a Var reads that
            # entry of a vector which the caller computes once per call,
            # instead of being evaluated wherever the body reads it, which
            # inside a Sum is once per stored entry (issue #183). The vector
            # holds the same numbers, so the result is unchanged.
            hoist = state.get('hoist')
            arg = expr.args[0] if len(expr.args) == 1 else None
            if (hoist is not None and fname in _HOISTED_FUNCTIONS
                    and isinstance(arg, sp.Indexed) and len(arg.indices) == 1):
                vector = hoist(mapped, arg.base.name)
                if vector is not None:
                    index_code = _translate_index_njit(arg.indices[0], state)
                    return f"{vector}[{index_code}]"
            args_code = [_translate_loop_body_njit(a, state)
                         for a in expr.args]
            return f"{mapped}({', '.join(args_code)})"
        # Fallback for Solverz / SolMuseum function nodes that carry
        # their own ``_numpycode`` method (e.g. ``SolPde`` subclasses
        # like ``kt1_ode``, ``kt2_ode``, ``minmod``, ``switch_minmod``
        # from SolMuseum — every instance emits
        # ``SolMF.pde.<classname>(<args>)``). Delegate to that method
        # via a minimal printer whose ``_print`` just recurses back
        # into this body translator so each argument is rewritten
        # with the current ``state`` (Indexed ``[outer, inner]``
        # walker context, ``_sz_loop_dk`` diff index handling, etc.).
        if hasattr(expr, '_numpycode'):
            class _MinimalPrinter:
                def _print(self, arg, **_kwargs):
                    return _translate_loop_body_njit(arg, state)

            try:
                return expr._numpycode(_MinimalPrinter())
            except Exception:
                pass
    raise NotImplementedError(
        f"LoopEqn njit body translator does not yet handle "
        f"{type(expr).__name__}: {expr!r}"
    )


# Map sympy / Solverz ``Function`` node ``.func.__name__`` → the
# numpy (or ``SolCF``) call the LoopEqn translator emits. Names are
# chosen to match what Solverz's existing ``_numpycode`` methods in
# ``Solverz/sym_algebra/functions.py`` already emit so generated
# modules / the inline exec namespace both have the callable in scope.
_FUNCTION_NUMPY_MAP = {
    # sympy standard
    'sin': 'np.sin',
    'cos': 'np.cos',
    'tan': 'np.tan',
    'asin': 'np.arcsin',
    'acos': 'np.arccos',
    'atan': 'np.arctan',
    'exp': 'np.exp',
    'log': 'np.log',
    'sqrt': 'np.sqrt',
    # sympy Abs; Solverz re-exports under the same class name.
    'Abs': 'np.abs',
    # Solverz-specific names (``Solverz.sym_algebra.functions``).
    'ln': 'np.log',
    'Sign': 'np.sign',
    'atan2': 'np.arctan2',
    # Heaviside needs Solverz's numba-friendly custom helper, not
    # ``np.heaviside`` (which takes an explicit second argument).
    'heaviside': 'SolCF.Heaviside',
    'Heaviside': 'SolCF.Heaviside',
}

# The functions whose value at an entry of a Var a LoopEqn kernel reads from a
# vector computed once per call (issue #183): the transcendental ones, which
# cost far more than the load that replaces them.
_HOISTED_FUNCTIONS = frozenset({'sin', 'cos', 'tan', 'asin', 'acos', 'atan', 'exp', 'log', 'ln'})


def _hoisting(var_map, vectors: Dict[str, tuple]):
    """The ``hoist`` callback of :func:`_translate_loop_body_njit`.

    ``hoist(np_func, base_name)`` returns the name of the vector that holds
    ``np_func`` of every entry of the 1-D Var ``base_name`` and records it in
    ``vectors`` as name → ``(np_func, base_name)``, or returns None when
    ``base_name`` is not such a Var. The caller of the generated function
    computes every recorded vector once per evaluation, as
    ``np_func(base_name)``, and passes it on (issue #183).
    """
    from Solverz.variable.ssymbol import Var

    def hoist(np_func, base_name):
        obj = var_map.get(base_name)
        if not isinstance(obj, Var) or np.ndim(obj.value) != 1:
            return None
        name = f"_sz_h_{np_func.rsplit('.', 1)[-1]}_{base_name}"
        vectors.setdefault(name, (np_func, base_name))
        return name
    return hoist


def expand_trig_differences(expr, var_map):
    """Rewrite ``cos(X[p] - X[q])`` as ``cos X[p] cos X[q] + sin X[p] sin X[q]``
    and ``sin(X[p] - X[q])`` as ``sin X[p] cos X[q] - cos X[p] sin X[q]``,
    wherever ``X`` is a Var of ``var_map`` (issue #183).

    The generated code then evaluates the sine and cosine of single entries,
    which it reads from vectors computed once per call, and no trigonometric
    function per stored entry of a ``Sum``. The values change at the level of
    rounding. Any other argument, such as a difference of two Vars or of a Var
    and a Param, is left as it is. Both SymPy's and Solverz's ``sin`` and
    ``cos`` are rewritten, each into functions of its own kind.
    """
    from Solverz.variable.ssymbol import Var
    from Solverz.sym_algebra.functions import cos as sol_cos, sin as sol_sin

    kinds = {sp.sin: (sp.sin, sp.cos), sp.cos: (sp.sin, sp.cos),
             sol_sin: (sol_sin, sol_cos), sol_cos: (sol_sin, sol_cos)}

    def difference(arg):
        if not isinstance(arg, sp.Add) or len(arg.args) != 2:
            return None
        plus = [a for a in arg.args if isinstance(a, sp.Indexed)]
        minus = [a.args[1] for a in arg.args
                 if isinstance(a, sp.Mul) and len(a.args) == 2
                 and a.args[0] == -1 and isinstance(a.args[1], sp.Indexed)]
        if len(plus) != 1 or len(minus) != 1:
            return None
        p, q = plus[0], minus[0]
        if (p.base != q.base or len(p.indices) != 1 or len(q.indices) != 1
                or not isinstance(var_map.get(p.base.name), Var)):
            return None
        return p, q

    def is_difference(e):
        return type(e) in kinds and len(e.args) == 1 and difference(e.args[0]) is not None

    def expand(e):
        s, c = kinds[type(e)]
        p, q = difference(e.args[0])
        if type(e) is c:
            return c(p) * c(q) + s(p) * s(q)
        return s(p) * c(q) - c(p) * s(q)

    return expr.replace(is_difference, expand)
