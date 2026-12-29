"""LoopEqn Phase J3 structural sparsity analysis and sparse kernel codegen."""
from __future__ import annotations

import re
import warnings
from typing import Dict, List, Tuple

import numpy as np
import sympy as sp
from sympy.functions.special.tensor_functions import KroneckerDelta

from Solverz.equation.loop_jac_canon import _index_matches, _name_of, _references_index
from Solverz.equation.loop_jac_classify import resolve_outer_index_values
from Solverz.equation.loop_translator import _has_nested_sum
from Solverz.equation.reduce import reduction_sparsity


def _probe_kron_entries(expr: sp.Expr,
                       outer_idx: sp.Idx,
                       n_outer: int,
                       n_diff: int) -> list | None:
    """Numerically evaluate a KroneckerDelta argument at each outer
    index value.

    Used when the argument contains ``outer_idx`` in a form too
    complex for ``_classify_axis`` — e.g.
    ``off + k - 1 + 2 * KroneckerDelta(k, 0)``.  Substitutes
    ``outer_idx → Integer(i)`` for each ``i`` in ``[0, n_outer)``
    and checks whether the result reduces to a concrete integer
    column index in ``[0, n_diff)``.

    Returns a list of ``(row, col)`` tuples, or ``None`` if any
    evaluation fails to reduce.
    """
    entries: list = []
    for i in range(n_outer):
        try:
            val = expr.subs(outer_idx, sp.Integer(i))
            col = int(val)
        except (TypeError, ValueError):
            return None
        if 0 <= col < n_diff:
            entries.append((i, col))
    return entries


def _csr_row_entries(indptr: np.ndarray, rows: np.ndarray):
    """Positions of the stored entries of the CSR rows ``rows``, in order.

    Returns ``(owner, pos)``: ``pos`` concatenates
    ``range(indptr[r], indptr[r + 1])`` over ``r`` in ``rows``, and
    ``owner[k]`` is the index into ``rows`` that produced ``pos[k]``. This is
    the double loop over rows and their stored entries without a Python
    object per entry (issue #181). ``rows`` is read with NumPy indexing, as
    the loop it replaces read it, and a range whose end precedes its start
    is empty, as Python's ``range`` is.
    """
    starts = indptr[rows].astype(np.int64)
    counts = np.maximum(indptr[rows + 1].astype(np.int64) - starts, 0)
    owner = np.repeat(np.arange(rows.size, dtype=np.int64), counts)
    first = np.cumsum(counts) - counts
    pos = np.repeat(starts - first, counts) + np.arange(owner.size, dtype=np.int64)
    return owner, pos


def _param_support(term, entries, n_outer):
    """Bound one derivative term by its indexed matrix entries, if safe.

    A missing G[i, k] makes sin(G[i, k]) zero, but cos(G[i, k]) is
    then one. A product needs every factor that vanishes independently,
    while a sum may require the union of several matrices' patterns.
    """
    from Solverz.equation.loop_translator import _zero_when_absent

    if not entries:
        return []
    required = [pattern for node, pattern in entries.items()
                if _zero_when_absent(term, {node})]
    if not required:
        if len(entries) > 1 and _zero_when_absent(term, set(entries)):
            return list(entries.values())
        return []
    if len(required) == 1:
        return required
    if any(rows.size == 0 for rows, _ in required):
        empty = np.empty(0, dtype=np.int64)
        return [(empty, empty)]
    # Intersect in column-major order, keeping the work proportional
    # to the stored entries even when the matrices are disjoint. Use a
    # stride strictly above every row across all factors so transposed
    # indirect terms with rows >= n_outer cannot alias adjacent columns.
    stride = max(int(n_outer), max(int(rows.max()) for rows, _ in required) + 1)
    rows, cols = required[0]
    keys = np.asarray(cols, dtype=np.int64) * stride + np.asarray(rows, dtype=np.int64)
    for rows, cols in required[1:]:
        other = np.asarray(cols, dtype=np.int64) * stride + np.asarray(rows, dtype=np.int64)
        keys = np.intersect1d(keys, other)
        if keys.size == 0:
            empty = np.empty(0, dtype=np.int64)
            return [(empty, empty)]
    return [(keys % stride, keys // stride)]


def compute_loop_jac_sparsity(canonical: sp.Expr,
                                outer_idx: sp.Idx,
                                diff_idx: sp.Idx,
                                var_map: Dict[str, object],
                                n_outer: int,
                                n_diff: int) -> Tuple[np.ndarray, np.ndarray]:
    """Compute the **structural** sparsity pattern of a LoopEqn
    Jacobian block from its canonicalized derivative expression.

    Walks the canonical ``Add`` terms and, for each term,
    identifies which ``(row, col)`` positions in the ``n_outer ×
    n_diff`` block can be structurally non-zero:

    - **Diagonal**: a term containing ``KroneckerDelta(outer,
      diff)`` (possibly multiplied by other factors) contributes
      only to the diagonal positions ``(i, i)`` for each ``i``
      where both indices are valid.
    - **Param sparsity**: a term that vanishes in the absence of
      ``Indexed(Param, outer, diff)`` or
      ``Indexed(Param, diff, outer)`` with ``Param`` a 2-D
      ``ParamBase`` contributes at the Param's stored nnz
      positions (from ``param.v.tocoo()``). Transposed indexing
      swaps row/col appropriately. Dense Params contribute the
      full ``n_outer × n_diff`` block.
    - **Dense fallback**: any other term depending on both
      ``outer_idx`` and ``diff_idx`` in a shape the analyzer
      can't classify forces the block back to the full dense
      pattern (conservatively safe).

    The returned ``(row_arr, col_arr)`` is the **sorted union** of
    all term patterns in column-major order, so downstream
    ``JacBlock.ParseSp`` / ``csc_array`` conversion sees a
    deterministic COO layout. Every fragment is kept as a pair of
    ``int64`` arrays and the union is taken once, by one sort of a
    linear index, so no structural nonzero passes through a Python
    object (issue #181).

    Why this matters
    ----------------
    Without proper sparsity parsing, a LoopEqnDiff's Value0 ends
    up as a ``csc_array(dense_ndarray)`` with all ``n_outer ×
    n_diff`` entries marked non-zero — even when the true
    structure is e.g. diagonal (n entries) or follows a sparse
    network-admittance pattern (~5n entries for a power grid).
    The global Jacobian inherits this false density, ``inner_J``
    writes n² entries per iteration, and the Newton step's
    ``scipy.sparse.spsolve`` runs on a ``density = 1.0`` matrix
    — defeating every sparse-code optimization downstream.
    """
    from Solverz.equation.param import ParamBase

    outer_name = _name_of(outer_idx)
    diff_name = _name_of(diff_idx)

    def _classify_axis(expr):
        """Return ``('outer', None)`` if ``expr`` is the outer Idx,
        ``('diff', None)`` if ``expr`` is the diff Idx, or
        ``('indirect_outer', values)`` when ``expr`` is any index
        expression over the outer index that
        :func:`resolve_outer_index_values` can materialise —
        ``map_param[outer]``, ``back[S[outer]]``, ``outer + 1``.
        ``values`` is the resolved ``ndarray`` of length ``n_outer``.

        Otherwise ``(None, None)`` — the axis is not structurally
        classifiable and the term will fall through to the dense
        fallback or the numerical probing path.
        """
        if isinstance(expr, sp.Idx):
            if _name_of(expr) == outer_name:
                return 'outer', None
            if _name_of(expr) == diff_name:
                return 'diff', None
            return None, None
        values = resolve_outer_index_values(
            expr, outer_idx, n_outer, var_map)
        if values is not None and values.size == n_outer:
            return 'indirect_outer', values
        return None, None

    def _map_values(map_ref):
        """Return the materialised 1-D int array for an indirect
        outer row map — either an already-resolved ``ndarray`` from
        ``_classify_axis`` or a ``var_map`` Param name.
        """
        if isinstance(map_ref, np.ndarray):
            return map_ref
        return np.asarray(var_map[map_ref].v, dtype=np.int64).reshape(-1)

    # Each classified term contributes one or more (row, col)
    # pattern fragments as ``int64`` arrays; we accumulate them here
    # and union at the end.
    frag_rows: List[np.ndarray] = []
    frag_cols: List[np.ndarray] = []
    has_dense_fallback = False

    # Collapsing a differentiated Sum can introduce an Add underneath
    # an outer factor, e.g. v[i] * (G[i, k] * f + delta(i,k) * Sum(...)).
    # Its diagonal and its matrix entries have independent supports.
    terms = []
    for term in sp.Add.make_args(canonical):
        if term.is_Mul and sum(f.is_Add for f in term.args) == 1:
            term = sp.expand_mul(term, deep=False)
        terms.extend(sp.Add.make_args(term))

    # A nested derivative is kept in its original scope. Its siblings
    # likewise have not passed through the single-index canonicalizer.
    nested = _has_nested_sum(canonical)
    for term in terms:
        if nested:
            for rows, cols in reduction_sparsity(
                    term, outer_idx, diff_idx, var_map, n_outer, n_diff):
                frag_rows.append(rows)
                frag_cols.append(cols)
            continue
        factors = list(term.args) if isinstance(term, sp.Mul) else [term]

        # Look for a top-level KroneckerDelta factor whose two
        # arguments classify as {outer, diff} or
        # {indirect_outer, diff}. The direct ``δ(outer, diff)``
        # form yields a plain diagonal; the indirect
        # ``δ(row_map[outer], diff)`` form yields entries at
        # ``(i, row_map.v[i])`` — exactly the positions where
        # ``_sz_loop_dk == row_map.v[i]``.
        has_diag_kron = False
        has_indirect_diag_kron = False
        indirect_diag_map = None
        has_probed_kron = False
        probed_kron_entries: list = []
        for f in factors:
            if isinstance(f, KroneckerDelta):
                a0 = f.args[0]
                a1 = f.args[1]
                kind0, map0 = _classify_axis(a0)
                kind1, map1 = _classify_axis(a1)
                kinds = {kind0, kind1}
                if kinds == {'outer', 'diff'}:
                    has_diag_kron = True
                    break
                if kinds == {'indirect_outer', 'diff'}:
                    has_indirect_diag_kron = True
                    indirect_diag_map = map0 if kind0 == 'indirect_outer' else map1
                    break
                diff_side = (0 if kind0 == 'diff'
                             else 1 if kind1 == 'diff'
                             else -1)
                if diff_side >= 0:
                    other = a1 if diff_side == 0 else a0
                    other_kind = kind1 if diff_side == 0 else kind0
                    if (other_kind is None
                            and _references_index(other, outer_idx)):
                        entries = _probe_kron_entries(
                            other, outer_idx, n_outer, n_diff)
                        if entries is not None:
                            has_probed_kron = True
                            probed_kron_entries = entries
                            break

        # Look for ``Indexed(Param, axis0, axis1)`` where
        # ``{axis0_kind, axis1_kind}`` is one of
        # ``{outer, diff}`` or ``{indirect_outer, diff}``. The
        # indirect-outer case uses the row-map to select a SUBSET
        # of the Param's rows and emits entries at
        # ``(i, col)`` for every col where
        # ``Param[row_map.v[i], col]`` is structurally nonzero.
        param_entries = {}
        for idx_node in term.atoms(sp.Indexed):
            base_name = idx_node.base.name
            sol = var_map.get(base_name)
            if not isinstance(sol, ParamBase):
                continue
            if sol.dim != 2 or len(idx_node.indices) != 2:
                continue
            ax0 = idx_node.indices[0]
            ax1 = idx_node.indices[1]
            kind0, map0 = _classify_axis(ax0)
            kind1, map1 = _classify_axis(ax1)
            if kind0 is None or kind1 is None:
                continue
            kinds = {kind0, kind1}
            if kinds == {'outer', 'diff'}:
                val = sol.v
                if hasattr(val, 'tocoo'):
                    coo = val.tocoo()
                    r = np.asarray(coo.row, dtype=np.int64)
                    c = np.asarray(coo.col, dtype=np.int64)
                else:
                    arr = np.asarray(val)
                    r, c = np.nonzero(np.ones_like(arr, dtype=bool))
                    r = r.astype(np.int64)
                    c = c.astype(np.int64)
                # ``[diff, outer]`` transposes row/col.
                if kind0 == 'diff':
                    r, c = c, r
                # The block has ``n_outer`` rows and ``n_diff`` columns.
                # A Param with more rows than the outer range (a plain
                # ``Idx('i', k)`` over a larger matrix, issue #151) or
                # more columns than the diff Var contributes only the
                # entries that fall inside the block.
                keep = (r < n_outer) & (c < n_diff)
                r, c = r[keep], c[keep]
                param_entries[idx_node] = r, c
            elif kinds == {'indirect_outer', 'diff'}:
                # Indirect outer: one axis is a resolved index expression over
                # the outer loop and the other is the diff index. For
                # ``Param[row_map[i], k]`` (``swapped=False``) slice rows of
                # ``val``; for ``Param[k, col_map[i]]`` (``swapped=True``)
                # slice columns of ``val`` (CSC). In both cases the Jacobian
                # coordinates are ``(row = i, col = k)``.
                if kind0 == 'indirect_outer':
                    row_map_ref = map0
                    swapped = False
                else:
                    row_map_ref = map1
                    swapped = True
                row_map = _map_values(row_map_ref)
                val = sol.v
                n_src_axis = int(val.shape[1] if swapped else val.shape[0])
                if (row_map.size
                        and (int(row_map.min()) < 0
                             or int(row_map.max()) >= n_src_axis)):
                    # Index map addresses outside the Param — cannot
                    # derive a pattern; leave the term unclassified so
                    # the conservative dense path takes over.
                    continue
                if hasattr(val, 'tocsr'):
                    mat = val.tocsc() if swapped else val.tocsr()
                    r, pos = _csr_row_entries(mat.indptr, row_map)
                    c = mat.indices[pos].astype(np.int64)
                else:
                    # Dense 2-D Param: every diff-axis entry of each
                    # selected outer slice is a candidate structural nonzero.
                    arr = np.asarray(val)
                    n_diff_axis = arr.shape[0] if swapped else arr.shape[1]
                    r = np.repeat(
                        np.arange(len(row_map), dtype=np.int64), n_diff_axis)
                    c = np.tile(
                        np.arange(n_diff_axis, dtype=np.int64), len(row_map))
                keep = (r < n_outer) & (c < n_diff)
                r, c = r[keep], c[keep]
                param_entries[idx_node] = r, c
            else:
                continue

        if has_diag_kron:
            n = min(n_outer, n_diff)
            diag = np.arange(n, dtype=np.int64)
            frag_rows.append(diag)
            frag_cols.append(diag)

        if has_indirect_diag_kron:
            row_map = _map_values(indirect_diag_map)
            keep = (row_map >= 0) & (row_map < n_diff)
            frag_rows.append(np.arange(row_map.size, dtype=np.int64)[keep])
            frag_cols.append(row_map[keep].astype(np.int64))

        if has_probed_kron:
            entries = np.asarray(probed_kron_entries, dtype=np.int64).reshape(-1, 2)
            frag_rows.append(entries[:, 0])
            frag_cols.append(entries[:, 1])

        param_hits = _param_support(term, param_entries, n_outer)
        for r, c in param_hits:
            frag_rows.append(r)
            frag_cols.append(c)

        # --- Sum-KD pattern: a factor is ``Sum(... * KD(diff,
        # map[dummy]) * Param2D[row_expr, dummy] * ..., (dummy,
        # lo, hi))``.  The KD collapses the sum to specific
        # columns; a 2-D Param further restricts which dummy
        # values contribute per row.
        has_sum_kd = False
        for f in term.atoms(sp.Sum):
            if not isinstance(f, sp.Sum):
                continue
            sum_body = f.args[0]
            sum_lim = f.args[1:]
            if len(sum_lim) != 1:
                continue
            sdummy, slo, shi = sum_lim[0]
            # Find KD(diff_idx, expr_of_dummy) inside the Sum body
            sbody_factors = (list(sum_body.args)
                             if isinstance(sum_body, sp.Mul)
                             else [sum_body])
            col_map_name = None
            direct_column = False
            for sf in sbody_factors:
                if not isinstance(sf, KroneckerDelta):
                    continue
                sa0, sa1 = sf.args
                # One side is the diff_idx. The other can be the dummy
                # itself when its range covers only part of the variable.
                for sarg_d, sarg_m in [(sa0, sa1), (sa1, sa0)]:
                    if not (isinstance(sarg_d, sp.Idx)
                            and _name_of(sarg_d) == diff_name):
                        continue
                    if _index_matches(sarg_m, sdummy):
                        direct_column = True
                        break
                    if not isinstance(sarg_m, sp.Indexed):
                        continue
                    if len(sarg_m.indices) != 1:
                        continue
                    sinner = sarg_m.indices[0]
                    if not _index_matches(sinner, sdummy):
                        continue
                    mname = sarg_m.base.name
                    mobj = var_map.get(mname)
                    if isinstance(mobj, ParamBase) and mobj.dim == 1:
                        col_map_name = mname
                        break
                if direct_column or col_map_name is not None:
                    break
            if not direct_column and col_map_name is None:
                continue
            # We found the column-map param.  Now look for a 2-D
            # Param with axes (outer_expr, dummy) inside the Sum
            # body to restrict which dummy values contribute per
            # row.
            col_map = None if direct_column else _map_values(col_map_name)
            sparse_param = None
            sp_row_map = None
            sp_swapped = False
            for sf in sbody_factors:
                if not isinstance(sf, sp.Indexed):
                    continue
                sbase = sf.base.name
                sobj = var_map.get(sbase)
                if not isinstance(sobj, ParamBase):
                    continue
                if sobj.dim != 2 or len(sf.indices) != 2:
                    continue
                sax0, sax1 = sf.indices
                # One axis must be the Sum dummy, the other the
                # outer index (possibly indirect).
                if _index_matches(sax1, sdummy):
                    kind_row, map_row = _classify_axis(sax0)
                    swapped = False
                elif _index_matches(sax0, sdummy):
                    kind_row, map_row = _classify_axis(sax1)
                    swapped = True
                else:
                    continue
                if kind_row in ('outer', 'indirect_outer'):
                    sparse_param = sobj
                    sp_row_map = map_row  # None for direct
                    sp_swapped = swapped
                    break
            # Build sparsity entries.
            use_sparse_filter = False
            if sparse_param is not None and hasattr(
                    sparse_param.v, 'tocsr'):
                # ``sp_row_map`` is the resolved ndarray for an indirect
                # outer axis and ``None`` for a direct one.
                row_map = (_map_values(sp_row_map)
                           if sp_row_map is not None else
                           np.arange(n_outer, dtype=np.int64))
                n_src_axis = int(
                    sparse_param.v.shape[1] if sp_swapped else sparse_param.v.shape[0]
                )
                if not (row_map.size
                        and (int(row_map.min()) < 0
                             or int(row_map.max()) >= n_src_axis)):
                    mat = sparse_param.v.tocsc() if sp_swapped else sparse_param.v.tocsr()
                    owner, pos = _csr_row_entries(mat.indptr, row_map)
                    cols = mat.indices[pos]
                    mapped = cols if direct_column else col_map[cols]
                    keep = (mapped >= 0) & (mapped < n_diff)
                    frag_rows.append(owner[keep])
                    frag_cols.append(mapped[keep])
                    use_sparse_filter = True
            if not use_sparse_filter:
                # No 2-D Param filter — every dummy value
                # contributes to every row.
                if direct_column:
                    unique_cols = np.arange(max(0, int(slo)), min(n_diff, int(shi) + 1),
                                            dtype=np.int64)
                else:
                    unique_cols = np.unique(col_map[(col_map >= 0) & (col_map < n_diff)])
                frag_rows.append(np.repeat(np.arange(n_outer, dtype=np.int64),
                                           unique_cols.size))
                frag_cols.append(np.tile(unique_cols, n_outer))
            has_sum_kd = True
            # Don't break — union sparsity from all Sum-KD atoms

        if (not has_diag_kron
                and not has_indirect_diag_kron
                and not has_probed_kron
                and not param_hits
                and not has_sum_kd):
            has_dense_fallback = True
            break

    def _dense_fallback():
        # Column-major dense pattern to match ``csc_array.tocoo()``
        # internal ordering (columns first, then rows within each
        # column). The downstream JacBlock extracts CooRow / CooCol
        # from ``Value0.tocoo()``, which scipy returns in this
        # same order; keeping the kernel output in the same order
        # lets the J_ wrapper write ``data[addr_slice] = kernel(...)``
        # with no fancy-indexing reorder.
        cols = np.repeat(np.arange(n_diff, dtype=np.int64), n_outer)
        rows = np.tile(np.arange(n_outer, dtype=np.int64), n_diff)
        return rows, cols

    if has_dense_fallback:
        warnings.warn(
            f"compute_loop_jac_sparsity: dense fallback triggered "
            f"for {n_outer}×{n_diff} block ({n_outer * n_diff} nnz). "
            f"Consider pre-computing index expressions as Params to "
            f"help the sparsity analyzer.",
            stacklevel=3)
        return _dense_fallback()

    rows = np.concatenate(frag_rows) if frag_rows else np.empty(0, dtype=np.int64)
    cols = np.concatenate(frag_cols) if frag_cols else np.empty(0, dtype=np.int64)
    if rows.size == 0:
        # Every term was classified, but its support was empty (for
        # example, a product of two disjoint sparse matrices).
        return rows, cols

    # Sort by (col, row) — column-major, matching csc_array's
    # internal storage so ``csc_array((data, (row, col)), shape)
    # .tocoo()`` returns the indices in the same order we pass
    # to the kernel builder — and drop duplicates. Every fragment is
    # non-negative, so with a stride above the largest row the linear
    # index ``col * stride + row`` orders the positions as ``(col, row)``
    # does. The stride is ``n_outer`` unless a transposed indirect
    # term produced a row beyond the block. A sort and a comparison of
    # neighbours, not ``np.unique``: NumPy 2.3's ``np.unique`` hashes
    # before it sorts, which took 0.44 s of the 0.55 s on the four
    # blocks of the 70 000-bus power flow, where the sort takes 0.04 s.
    rows = rows.astype(np.int64, copy=False)
    cols = cols.astype(np.int64, copy=False)
    stride = max(int(n_outer), int(rows.max()) + 1)
    lin = np.sort(cols * stride + rows)
    first = np.empty(lin.size, dtype=bool)
    first[0] = True
    np.not_equal(lin[1:], lin[:-1], out=first[1:])
    lin = lin[first]
    return lin % stride, lin // stride


def build_loop_jac_kernel_source(func_name: str,
                                   canonical: sp.Expr,
                                   outer_idx: sp.Idx,
                                   diff_idx: sp.Idx,
                                   nnz: int,
                                   symbols_list,
                                   var_map: Dict[str, object],
                                   row_arr_param: str = '_sz_row_arr',
                                   col_arr_param: str = '_sz_col_arr',
                                   walker_names=(),
                                   row_arr=None,
                                   col_arr=None,
                                   csr_arrays=None):
    """Generate Python source for a **sparse** LoopEqn Jacobian
    block kernel.

    The kernel is a single ``for _sz_idx in range(nnz):`` loop that
    reads the current ``(i, k)`` position from pre-computed row /
    column index arrays, evaluates the canonicalized diff expression
    at that position, and writes the result to a flat
    ``data[_sz_idx]``. The output is a 1-D ``ndarray`` of length
    ``nnz`` whose layout matches the order the caller supplied in
    ``row_arr_param`` / ``col_arr_param``. Callers (``LoopEqnDiff``
    and the JIT ``print_J`` wrapper) are responsible for providing
    the row / col arrays in column-major (csc) order so the
    downstream ``Value0.tocoo()`` extraction aligns with the
    kernel's output.

    Per-element ``(i, k)`` values are translated through
    :func:`Solverz.equation.eqn._translate_loop_body_njit`, which
    handles ``sympy.Indexed``, ``sympy.Sum`` (inner for-loop with
    accumulator), ``KroneckerDelta`` (lowered to a Python
    conditional), and the Phase J2 function map
    (``sin``/``cos``/``Abs``/``Sign``/``heaviside``/etc).

    Parameters
    ----------
    func_name : str
        Name of the generated function, e.g. ``"_loop_jac_kernel_0"``.
    canonical : sympy.Expr
        Canonicalized Jacobian expression (output of
        :func:`canonicalize_kronecker`).
    outer_idx : sympy.Idx
        The LoopEqn's outer index — its name is used inside the
        body translator as the row variable (bound to
        ``row_arr_param[_sz_idx]`` at each iteration).
    diff_idx : sympy.Idx
        The fresh diff index — bound to ``col_arr_param[_sz_idx]``
        at each iteration.
    nnz : int
        Number of structurally non-zero positions in the block
        (length of the row / col arrays). Emitted as a literal in
        the ``range(nnz)`` loop.
    symbols_list : list of str
        Sorted Var/Param names that flow in as function arguments
        BEFORE the row / col arrays. The full signature is given
        under Returns.
    var_map : dict
        IndexedBase name → Solverz Var/Param (passed through to
        ``_translate_loop_body_njit`` for the sparse-walker
        context).
    row_arr_param, col_arr_param : str
        Parameter names for the row / col index arrays inside the
        generated function. The caller can pick unique names to
        avoid collision in the module-level scope.
    walker_names : sequence of str
        The ``_sz_csr_<M>_data`` / ``_indices`` / ``_indptr`` arrays of the
        sparse Params the body reads that Numba would not freeze, appended
        to the signature after the row / col arrays and passed to the
        point-lookup helpers, since a global reference to such an array
        disables Numba's cache (issue #162). The kernel and the helpers
        read every other CSR array as a module-level global, which Numba
        compiles to a constant (issue #170).
    row_arr, col_arr : ndarray of int, optional
        The row and the column of each of the ``nnz`` positions, in the
        order in which the kernel receives them. Together with
        ``csr_arrays`` they let the kernel read an entry ``M[row, col]``
        of a sparse 2-D Param, whose row and column follow from the
        position alone, at a position in the CSR data of ``M`` computed
        here, instead of searching row ``row`` of ``M`` at every call
        (issue #179). Without them every such entry is read through the
        search helper ``_sz_csr_<M>_point``.
    csr_arrays : dict, optional
        ``_sz_csr_<M>_data`` / ``_indices`` / ``_indptr`` → the array, for
        the sparse 2-D Params of ``var_map``.

    Returns
    -------
    kernel_source : str
        Full Python source for the kernel function, including the
        ``def`` line and a trailing newline. Ready to ``exec`` (for
        the inline path) or to ``@njit(cache=True)``-decorate and
        paste into a module file (for the JIT path). Its signature is
        ``(<symbols>, <row_arr_param>, <col_arr_param>, <walker_names>,
        _sz_pos_0, _sz_pos_1, ..., <hoisted>)``.
    helper_sources : list of str
        The sources of the ``_sz_csr_<M>_point`` search helpers that the
        kernel calls.
    point_positions : list of ndarray
        One ``int64`` array of length ``nnz`` for each ``_sz_pos_<n>``
        argument: the position of the entry the kernel reads in the CSR
        data of its Param, or -1 where the Param stores no entry, which
        reads as 0.0 as it does through the search helper.
    hoisted : dict
        The vectors the kernel reads, name → ``(np_func, var)``, such as
        ``'_sz_h_cos_Va': ('np.cos', 'Va')``, which close its signature and
        which the caller computes as ``np_func(var)`` once per call, so a
        transcendental function of a Var entry is evaluated once per entry
        and not once per use (issue #183).
    """
    from Solverz.equation.loop_translator import _csr_point_args, _hoisting, _translate_loop_body_njit

    outer_name = _name_of(outer_idx)
    diff_name = _name_of(diff_idx)

    indent = '    '
    body_indent = indent * 2

    # Shared by every state below, so that the search helpers and the
    # position arrays of the per-delta branches reach the kernel as well.
    point_helpers: set = set()
    point_positions: List[np.ndarray] = []
    point_codes: Dict[Tuple[str, str, str], object] = {}
    hoisted: Dict[str, Tuple[str, str]] = {}
    hoist = _hoisting(var_map, hoisted)
    index_values = None
    resolved_index_params: set = set()
    if row_arr is not None and col_arr is not None and csr_arrays:
        # Resolve only Param names actually referenced inside CSR index
        # expressions so large non-index numeric Params are never scanned.
        index_values = {outer_name: np.asarray(row_arr, dtype=np.int64),
                        diff_name: np.asarray(col_arr, dtype=np.int64)}

    def _ensure_index_values(code: str):
        from Solverz.equation.param import ParamBase, TimeSeriesParam
        from Solverz.equation.reduce import _as_int_gather

        for nm in re.findall(r'[A-Za-z_]\w*', code):
            if nm in index_values or nm in resolved_index_params or nm not in var_map:
                continue
            resolved_index_params.add(nm)
            obj = var_map[nm]
            if (isinstance(obj, ParamBase)
                    and not isinstance(obj, TimeSeriesParam)
                    and not getattr(obj, 'triggerable', False)
                    and not getattr(obj, 'sparse', False)
                    and obj.v is not None):
                value = np.asarray(obj.v)
                if np.issubdtype(value.dtype, np.integer):
                    index_values[nm] = value
                elif obj.dim == 1:
                    int_val = _as_int_gather(value)
                    if int_val is not None:
                        index_values[nm] = int_val

    def _point_position(base_name, row_code, col_code):
        key = (base_name, row_code, col_code)
        if key in point_codes:
            return point_codes[key]
        _ensure_index_values(row_code)
        _ensure_index_values(col_code)
        code = None
        rows = _eval_index_code(row_code, index_values, nnz)
        cols = _eval_index_code(col_code, index_values, nnz)
        shape = getattr(getattr(var_map.get(base_name), 'v', None), 'shape', None)
        data_name = f'_sz_csr_{base_name}_data'
        if (rows is not None and cols is not None and shape is not None
                and data_name in csr_arrays):
            pos = csr_point_positions(csr_arrays[f'_sz_csr_{base_name}_indptr'],
                                      csr_arrays[f'_sz_csr_{base_name}_indices'],
                                      shape, rows, cols)
            if pos is not None:
                param = f'_sz_pos_{len(point_positions)}'
                point_positions.append(pos)
                at = f'{data_name}[{param}[_sz_idx]]'
                code = (at if pos.size == 0 or pos.min() >= 0
                        else f'({at} if {param}[_sz_idx] >= 0 else 0.0)')
        point_codes[key] = code
        return code

    def _make_state():
        return {
            'acc_counter': 0,
            'prelude': [],
            'var_map': var_map,
            'outer_name': outer_name,
            'sparse_walker_ctx': None,
            'sparse_point_helpers': point_helpers,
            'point_position': _point_position if index_values is not None else None,
            'hoist': hoist,
            'walker_args': frozenset(walker_names),
        }

    # Try to decompose the canonical Add into per-δ branches so the
    # generated kernel uses an if/elif chain instead of evaluating
    # every term. Each branch computes only the one matching stencil
    # derivative — critical for WENO/kt2 stencils where N terms
    # share the same loop but only 1 fires per (row, col) position.
    # Decompose the canonical Add into per-δ-condition branches.
    # Terms sharing the same KroneckerDelta condition are SUMMED so
    # an if/elif chain correctly accumulates all contributions at
    # each stencil position.
    from collections import OrderedDict
    branch_map: OrderedDict = OrderedDict()  # cond_key → [value_codes]
    fallback_terms: list = []
    has_sum = canonical.has(sp.Sum)
    if isinstance(canonical, sp.Add) and not has_sum:
        for term in canonical.args:
            if isinstance(term, sp.Mul):
                factors = list(term.args)
            else:
                factors = [term]
            deltas = [f for f in factors if isinstance(f, KroneckerDelta)]
            others = [f for f in factors if not isinstance(f, KroneckerDelta)]
            if deltas and others:
                st = _make_state()
                conds = []
                for d in deltas:
                    ac = _translate_loop_body_njit(d.args[0], st)
                    bc = _translate_loop_body_njit(d.args[1], st)
                    conds.append(f"{ac} == {bc}")
                cond_key = " and ".join(sorted(conds))
                val_expr = sp.Mul(*others) if len(others) > 1 else others[0]
                val_code = _translate_loop_body_njit(val_expr, st)
                branch_map.setdefault(cond_key, []).append(val_code)
            else:
                fallback_terms.append(term)
    branches: List[Tuple[str, str]] = [
        (cond, " + ".join(vals)) for cond, vals in branch_map.items()
    ]

    state = _make_state()
    use_branches = len(branches) >= 3 and not fallback_terms

    if not use_branches:
        body_expr = _translate_loop_body_njit(canonical, state)

    helper_sources: List[str] = []
    for walker_name in sorted(point_helpers):
        params = ['row', 'col'] + _csr_point_args(walker_name, walker_names)
        helper_sources.append(
            f"def _sz_csr_{walker_name}_point({', '.join(params)}):\n"
            f"{indent}for _sz_pk in range("
            f"_sz_csr_{walker_name}_indptr[row], "
            f"_sz_csr_{walker_name}_indptr[row + 1]):\n"
            f"{indent * 2}if _sz_csr_{walker_name}_indices[_sz_pk] == col:\n"
            f"{indent * 3}return _sz_csr_{walker_name}_data[_sz_pk]\n"
            f"{indent}return 0.0\n"
        )

    arg_list = (list(symbols_list) + [row_arr_param, col_arr_param] + list(walker_names)
                + [f'_sz_pos_{n}' for n in range(len(point_positions))] + list(hoisted))
    lines = [
        f"def {func_name}({', '.join(arg_list)}):",
        f"{indent}data = np.empty({nnz})",
        f"{indent}for _sz_idx in range({nnz}):",
        f"{body_indent}{outer_name} = {row_arr_param}[_sz_idx]",
        f"{body_indent}{diff_name} = {col_arr_param}[_sz_idx]",
    ]
    for stmt in state['prelude']:
        lines.append(f"{body_indent}{stmt}")

    if use_branches:
        for i, (cond, val) in enumerate(branches):
            kw = "if" if i == 0 else "elif"
            lines.append(f"{body_indent}{kw} {cond}:")
            lines.append(f"{body_indent}{indent}data[_sz_idx] = {val}")
        lines.append(f"{body_indent}else:")
        lines.append(f"{body_indent}{indent}data[_sz_idx] = 0.0")
    else:
        lines.append(f"{body_indent}data[_sz_idx] = {body_expr}")
    lines.append(f"{indent}return data")
    kernel_source = '\n'.join(lines) + '\n'

    return kernel_source, helper_sources, point_positions, hoisted


def _eval_index_code(code: str, values, n: int):
    """The translated index expression ``code`` evaluated at each of the
    ``n`` positions of a sparse kernel, as an ``int64`` array, or None when
    it depends on anything but ``values``, such as a ``Sum`` dummy or a Var,
    or is not an integer."""
    if values is None:
        return None
    env = dict(values)
    env.setdefault('int', lambda x: np.asarray(x, dtype=np.int64))
    try:
        value = np.asarray(eval(code, {'__builtins__': {}}, env))
    except Exception:
        return None
    if not np.issubdtype(value.dtype, np.integer):
        return None
    if value.ndim == 0:
        return np.full(n, int(value), dtype=np.int64)
    return value.astype(np.int64) if value.shape == (n,) else None


def csr_point_positions(indptr, indices, shape, rows, cols):
    """The position, in the CSR arrays ``indptr`` and ``indices`` of a
    matrix of ``shape``, of the entry ``(rows[n], cols[n])`` for each ``n``.

    The position is that of the first stored entry, the one that
    ``_sz_csr_<M>_point`` returns, or -1 where no entry is stored. Returns
    None when a row or a column is out of range.
    """
    n_rows, n_cols = shape
    rows = np.asarray(rows, dtype=np.int64)
    cols = np.asarray(cols, dtype=np.int64)
    if rows.size and (rows.min() < 0 or rows.max() >= n_rows
                      or cols.min() < 0 or cols.max() >= n_cols):
        return None
    stored_rows = np.repeat(np.arange(n_rows, dtype=np.int64), np.diff(indptr))
    keys = stored_rows * n_cols + np.asarray(indices, dtype=np.int64)
    # a stable sort, so ``first`` is the first occurrence in storage order
    uniq, first = np.unique(keys, return_index=True)
    wanted = rows * n_cols + cols
    loc = np.searchsorted(uniq, wanted)
    hit = loc < uniq.size
    hit[hit] = uniq[loc[hit]] == wanted[hit]
    pos = np.full(rows.size, -1, dtype=np.int64)
    pos[hit] = first[loc[hit]]
    return pos
