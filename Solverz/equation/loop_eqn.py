"""LoopEqn, LoopOde, LoopEqnDiff, and LoopEqn symbolic Jacobian markers."""
from __future__ import annotations

from typing import Callable, Dict, List, Union

import numpy as np
import sympy as sp
from sympy import Derivative, Function, Symbol
from sympy.abc import t

from Solverz.equation.eqn import Eqn, EqnDiff, Ode
from Solverz.equation.index_set import (
    IndexSet,
    SetIdx,
    _desugar_set_idx,
    _lookup_index_set,
    _rewrite_solverz_body,
    _target_first_axis_len,
)
from Solverz.equation.loop_translator import (
    _csr_point_args,
    _hoisting,
    _translate_loop_body_njit,
    expand_trig_differences,
    numba_freezes,
)
from Solverz.sym_algebra.intermediate import direct_children
from Solverz.sym_algebra.symbols import IdxVar, Para, iVar
from Solverz.utilities.type_checker import is_zero
from Solverz.variable.ssymbol import Var, sSym2Sym


class LoopEqnDiff(EqnDiff):
    """:class:`EqnDiff` subclass for LoopEqn Jacobian blocks whose
    canonical diff expression does NOT reduce to a pure Solverz
    ``Mat_Mul`` / ``Diag`` / ``Para`` arithmetic (Phase J1 / J2
    classifier fell through).

    Represents the block via a **pre-generated Python kernel
    function** that evaluates the full dense ``(n_outer, n_diff)``
    Jacobian block at runtime via a nested double for-loop. The
    kernel is built by
    :func:`Solverz.equation.loop_jac.build_loop_jac_kernel_source`
    and reuses the F-side
    :func:`_translate_loop_body_njit` translator for the entry
    expression (so ``KroneckerDelta`` lowers to a Python
    conditional, inner ``Sum``s become accumulator for-loops,
    etc.).

    Why a dedicated class
    ---------------------
    Parent ``EqnDiff.__init__`` calls ``Eqn.__init__`` which in
    turn calls ``sympy.lambdify`` on the derivative expression.
    LoopEqn Phase J3 canonical expressions contain
    ``KroneckerDelta`` and ``Sum`` over ``sympy.Idx`` nodes that
    sympy's ``lambdify`` cannot handle. We bypass the parent's
    lambdify entirely and install a custom ``NUM_EQN``.

    The ``RHS`` marker
    ------------------
    ``self.RHS`` is a sympy ``Symbol`` multiplied by the
    ``diff_var`` iVar. Two properties matter:

    1. ``diff_var`` is an ``iVar`` → appears in ``free_symbols`` →
       ``is_constant_matrix_deri`` returns False → JacBlock marks
       the block as *mutable*.
    2. ``FormJac`` short-circuits the mutable-matrix re-evaluation
       path for ``LoopEqnDiff`` instances (``isinstance`` check). It
       builds ``Value0`` from ``_sparsity_row`` / ``_sparsity_col``
       with placeholder data instead of re-lambdifying the marker,
       and it does not run the kernel (issue #180).

    Phase J3 deliberately keeps the block *dense*. Sparsity
    pruning (only the non-zero positions across all classified
    terms) is deferred to a future phase once we have real models
    that benefit.
    """

    def __init__(self,
                 name: str,
                 diff_var,
                 canonical,
                 outer_idx,
                 diff_idx,
                 n_outer: int,
                 n_diff: int,
                 var_map: Dict[str, object],
                 expand_trig: bool = True):
        from Solverz.equation.loop_jac import (
            build_loop_jac_kernel_source,
            compute_loop_jac_sparsity,
        )
        from Solverz.num_api import custom_function as _SolCF
        from Solverz.variable.ssymbol import sSymBasic
        from Solverz.equation.param import ParamBase

        # Deliberately skip ``super().__init__`` — the parent
        # chain (EqnDiff → Eqn) calls ``self.lambdify()`` which
        # cannot handle the sympy ``KroneckerDelta`` /
        # ``Sum`` / ``IndexedBase`` content of ``canonical``. We
        # install a custom NUM_EQN via ``exec`` on a hand-generated
        # kernel source.

        # Discover the Var/Param symbols referenced in the canonical
        # expression. IndexedBase references come from ``m.var[...]``
        # rewrites (covered by ``var_map``); bare iVar/Para nodes can
        # appear for scalar Params. ``atoms(sp.IndexedBase)`` misses
        # bases buried inside ``Sum`` bodies — walk via ``Indexed``
        # nodes instead to reach them.
        #
        # Sparse 2-D Params are excluded from the kernel signature:
        # numba cannot type ``csc_array`` as a function argument, so
        # their contents flow in through the CSR arrays
        # ``_sz_csr_<name>_{data,indices,indptr}``, each either read
        # as a module-level global or passed as a trailing argument,
        # see ``walker_arg_names`` below. Walker Sums and point-lookup
        # helpers both pull from the CSR arrays, so no kernel arg is
        # needed for the sparse Param itself.
        sym_names: set = set()
        sparse_names: set = set()   # sparse 2-D Params, read through their CSR arrays
        for idx_node in canonical.atoms(sp.Indexed):
            base_name = idx_node.base.name
            if base_name not in var_map:
                continue
            sol_obj = var_map[base_name]
            if (isinstance(sol_obj, ParamBase)
                    and getattr(sol_obj, 'sparse', False)
                    and sol_obj.dim == 2):
                sparse_names.add(base_name)
                continue
            sym_names.add(base_name)
        for s in canonical.free_symbols:
            if isinstance(s, (iVar, Para)) and s.name in var_map:
                sol_obj = var_map[s.name]
                if (isinstance(sol_obj, ParamBase)
                        and getattr(sol_obj, 'sparse', False)
                        and sol_obj.dim == 2):
                    continue
                sym_names.add(s.name)
        sorted_symbols = sorted(sym_names)

        # ``name`` is the human-readable EqnDiff label like
        # ``"Diff P_eqn w.r.t. Va"`` — not a valid Python
        # identifier. Sanitize to ``Diff_P_eqn_wrt_Va`` so the
        # generated ``def`` line parses.
        sanitized = (
            name
            .replace('w.r.t.', 'wrt')
            .replace('.', '_')
            .replace(' ', '_')
        )
        # Compute the structural sparsity pattern BEFORE building
        # the kernel — the kernel needs to know ``nnz`` as a
        # compile-time literal for its ``range(nnz)`` loop.
        sparsity_row, sparsity_col = compute_loop_jac_sparsity(
            canonical, outer_idx, diff_idx, var_map, n_outer, n_diff,
        )
        self._sparsity_row = sparsity_row
        self._sparsity_col = sparsity_col
        self._nnz = int(sparsity_row.size)

        kernel_name = f'_sz_loop_jac_kernel_{sanitized}'
        # CSR views of every sparse 2-D Param in ``var_map``, converted as
        # ``LoopEqn._collect_sparse_walkers`` converts them, so they equal
        # the arrays behind the module-level ``_sz_csr_<M>_<part>`` globals.
        csr_arrays: Dict[str, np.ndarray] = {}
        for nm, sol_obj in var_map.items():
            if not (isinstance(sol_obj, ParamBase)
                    and getattr(sol_obj, 'sparse', False)
                    and sol_obj.dim == 2):
                continue
            csc_val = sol_obj.v
            if not hasattr(csc_val, 'tocsr'):
                continue
            csr = csc_val.tocsr()
            csr_arrays[f'_sz_csr_{nm}_data'] = np.ascontiguousarray(
                csr.data, dtype=float)
            csr_arrays[f'_sz_csr_{nm}_indices'] = np.ascontiguousarray(
                csr.indices, dtype=np.int64)
            csr_arrays[f'_sz_csr_{nm}_indptr'] = np.ascontiguousarray(
                csr.indptr, dtype=np.int64)
        walker_names = [f'_sz_csr_{nm}_{part}' for nm in sorted(sparse_names)
                        for part in ('data', 'indices', 'indptr')]
        missing = [w for w in walker_names if w not in csr_arrays]
        if missing:
            raise ValueError(f"LoopEqnDiff {name!r}: the sparse Param behind {missing} has no value")
        # A CSR array that Numba would not freeze follows the row and column
        # arrays in the kernel's signature, since a global reference to it
        # disables Numba's cache (issue #162). The kernel reads every other
        # one as a module-level global, which Numba compiles to a constant
        # and still caches (issue #170).
        self.walker_arg_names = [w for w in walker_names if not numba_freezes(csr_arrays[w])]
        # ``point_pos_arrays`` hold, for each nonzero, the position in the CSR
        # data of a sparse Param of the entry the kernel reads there. They
        # follow the walker arrays in the kernel's signature (issue #179).
        # ``hoisted`` are the vectors, such as ``np.cos(Va)``, that follow
        # them and that the caller computes once per call (issue #183). The
        # kernel evaluates the canonical expression with the sine and cosine
        # of a Var difference expanded unless ``expand_trig`` is False; the
        # pattern above is that of the expression as derived.
        self.expand_trig = bool(expand_trig)
        kernel_canonical = (expand_trig_differences(canonical, var_map)
                            if self.expand_trig else canonical)
        (self.kernel_source, self.helper_sources, self.point_pos_arrays,
         self.hoisted) = build_loop_jac_kernel_source(
            kernel_name, kernel_canonical, outer_idx, diff_idx,
            self._nnz, sorted_symbols, var_map,
            walker_names=self.walker_arg_names,
            row_arr=sparsity_row, col_arr=sparsity_col, csr_arrays=csr_arrays,
        )

        # exec the source into a namespace with the numpy + SolCF
        # helpers our body translator emits. When the canonical
        # expression references sparse 2-D Params through a walker
        # pattern (direct or indirect outer), the translator emits
        # ``_sz_csr_<walker>_{data,indices,indptr}`` lookups that
        # must resolve at exec time — inject the CSR arrays for any
        # referenced sparse 2-D Param. Point-lookup helpers (plain
        # Python defs from ``build_loop_jac_kernel_source``) are
        # exec'd into the same namespace so the kernel body, which
        # may call ``_sz_csr_<walker>_point(row, col)`` for
        # bare-indexed sparse Param accesses outside Sums, resolves
        # them cleanly.
        ns: Dict[str, object] = {'np': np, 'SolCF': _SolCF}
        # Discover num_api plugins via the ``solverz.num_api`` entry
        # point group (same path as ``Solverz.num_api.module_parser``
        # uses for the JIT module's ``dependency.py``). Adds e.g.
        # ``SolMF`` so LoopEqnDiff kernels referencing
        # ``SolMF.pde.kt1_ode`` from SolMuseum PDE helpers resolve
        # at exec time.
        try:
            from importlib.metadata import entry_points as _entry_points
            for _ep in _entry_points(group='solverz.num_api'):
                try:
                    ns[_ep.name] = _ep.load()
                except Exception:
                    pass
        except Exception:
            pass
        ns.update(csr_arrays)
        for helper_src in self.helper_sources:
            exec(helper_src, ns)
        exec(self.kernel_source, ns)
        raw_kernel_func = ns[kernel_name]
        raw_kernel_func._kernel_source = self.kernel_source  # debug

        # Wrap the kernel to inject the sparsity arrays automatically
        # so ``eval_diffs(*args)`` called from ``gy`` doesn't
        # have to thread the extra ``row_arr`` / ``col_arr`` params
        # through ``obtain_eqn_args``. Inline path: closure. JIT
        # module path: the module printer re-generates the wrapper
        # Assignment to pass the module-level row/col constants
        # explicitly in the ``J_`` wrapper.
        _row_arr = self._sparsity_row
        _col_arr = self._sparsity_col

        _walker_arrays = tuple(csr_arrays[nm] for nm in self.walker_arg_names)
        _pos_arrays = tuple(self.point_pos_arrays)
        # each hoisted vector as the NumPy function and the position of its
        # Var among the kernel's arguments
        _hoist = tuple((getattr(np, np_func.rsplit('.', 1)[-1]), sorted_symbols.index(var))
                       for np_func, var in self.hoisted.values())

        def _kernel_wrapper(*args, _raw=raw_kernel_func,
                             _r=_row_arr, _c=_col_arr, _w=_walker_arrays,
                             _p=_pos_arrays, _h=_hoist):
            return _raw(*args, _r, _c, *_w, *_p, *[f(args[k]) for f, k in _h])

        _kernel_wrapper._kernel_source = self.kernel_source
        kernel_func = _kernel_wrapper

        # Build SYMBOLS dict matching the kernel's arg list order.
        # Each entry maps name → Solverz sympy symbol (iVar / Para).
        self.SYMBOLS: Dict[str, sp.Symbol] = {}
        for nm in sorted_symbols:
            sol_obj = var_map[nm]
            if isinstance(sol_obj, sSymBasic):
                self.SYMBOLS[nm] = sol_obj.symbol
            elif isinstance(sol_obj, ParamBase):
                self.SYMBOLS[nm] = Para(sol_obj.name, dim=sol_obj.dim)

        # Attributes the ``Eqn``/``EqnDiff``/``FormJac`` machinery
        # reads. Most mirror what the parent ``__init__`` would set.
        self.name = name
        self.LHS = Derivative(Function('F'), diff_var)

        # Marker RHS is a sympy ``Function`` application of the
        # kernel function. When the inline J printer lambdifies the
        # mutable-matrix block via ``MutableMatJacData``, it emits
        # ``SolCF.mutable_mat_fallback_extract(<kernel_name>(...),
        # rows, cols)`` — the kernel is looked up by name from the
        # lambdify namespace, which ``made_numerical`` populates
        # with ``{<kernel_name>: kernel_func}`` (alongside the F-side
        # ``_sz_loop_<name>`` registration).
        #
        # Two properties matter for downstream classification:
        # 1. The Function application's free symbols include every
        #    Solverz iVar/Para arg, so ``is_constant_matrix_deri``
        #    sees iVars → mutable.
        # 2. ``FormJac`` still short-circuits the mutable
        #    re-lambdify path via ``isinstance(ed, LoopEqnDiff)``
        #    because creating a fresh ``Eqn('_MutMatJb_...', RHS)``
        #    would fail to resolve the kernel at lambdify time
        #    (the custom func dict isn't threaded into that path).
        kernel_call_args = [self.SYMBOLS[nm] for nm in sorted_symbols]
        self.RHS = _LoopJacBlockCall(
            sp.Symbol(kernel_name), *kernel_call_args
        )
        self.mixed_matrix_vector = False
        self.NUM_EQN = kernel_func
        self.derivatives: Dict[str, EqnDiff] = dict()

        # EqnDiff-specific attributes.
        self.diff_var = diff_var
        self.diff_var_name = (
            diff_var.name0 if isinstance(diff_var, IdxVar)
            else diff_var.name
        )
        self.var_idx = None
        self.var_idx_func = None
        self.dim = -1
        self.v_type = ''

        # Phase J3 LoopEqn-specific metadata — module printer reads
        # these to emit the kernel source as a @njit function.
        self.canonical = canonical
        self.outer_idx = outer_idx
        self.diff_idx = diff_idx
        self.n_outer = n_outer
        self.n_diff = n_diff
        self._loop_var_map = dict(var_map)
        self._kernel_func_name = kernel_name


class LoopEqn(Eqn):
    r"""
    Equation declared as a parameterised scalar template that prints to
    a Python ``for``-loop in the generated ``inner_F`` / ``inner_J``.

    The motivation: SolMuseum's network modules (``eps_network``,
    ``heat_network``, ``gas_network``) write per-bus / per-node
    equations using Python for-loops that emit ``2 * n_bus`` (or more)
    scalar :class:`Eqn` objects. Each scalar Eqn becomes its own
    ``inner_F<N>`` sub-function, and on the IES benchmark the resulting
    Numba LLVM compile time dominates the warm-up phase. ``LoopEqn``
    expresses the same thing as a SINGLE Eqn whose body is a scalar
    template parameterised by an outer index ``i``; the printer then
    emits ONE ``inner_F<N>`` containing a ``for i in range(n_outer):``
    loop. One sub-function instead of ``n_outer``.

    Substrate
    ---------
    Internally, the body is rewritten as a sympy expression built from
    :class:`sympy.IndexedBase`, :class:`sympy.Idx`, :class:`sympy.Sum`.
    Solverz's own :class:`IdxVar` / :class:`IdxPara` are opaque to
    sympy's ``subs`` / ``Sum.doit()`` / ``diff``, so we can't use them
    verbatim — LoopEqn walks the body once at construction and rewrites
    any Solverz ``IdxVar`` / ``IdxPara`` into the corresponding
    :class:`sympy.IndexedBase` form. The user is free to write either:

    1. **Native Solverz syntax** (recommended): ``m.G[i, j]`` and
       ``m.ux[j]`` directly inside the body, and pass ``model=m`` so
       LoopEqn can look up each name in the Model to resolve sparsity
       / dim / value info.
    2. **Explicit sympy syntax** (legacy): declare
       ``G_sym = sp.IndexedBase('G')`` etc., build the body out of
       those, and pass a ``var_map={'G': m.G, ...}`` dict mapping each
       IndexedBase name to a Solverz ``Var``/``Param``.

    Both styles produce the same internal representation. Native
    syntax is terser and avoids the bookkeeping trap of forgetting to
    add an entry to ``var_map`` when adding a new reference.

    Parameters
    ----------
    name : str
        Equation name.
    outer_index : sympy.Idx
        The outer loop index. Each row of the residual is the body
        evaluated at one value of ``outer_index``.
    n_outer : int
        Range of the outer loop. The residual block has size
        ``n_outer``.
    body : sympy.Expr
        A scalar sympy expression built either from
        ``sympy.IndexedBase`` (+ ``var_map``) or from Solverz
        ``IdxVar`` / ``IdxPara`` (+ ``model``). May involve the
        ``outer_index``, inner ``sympy.Sum`` over auxiliary ``Idx``
        symbols, and arithmetic.
    model : Model, optional
        When the body uses Solverz ``IdxVar`` / ``IdxPara``, pass the
        containing :class:`Model` so LoopEqn can resolve each
        ``name0`` back to a real ``Var`` / ``Param`` (needed for
        sparsity detection and CSR pre-computation). Mutually
        exclusive with ``var_map``.
    var_map : Dict[str, sSymBasic], optional
        Legacy API. Maps each ``sympy.IndexedBase`` name in ``body``
        to the corresponding Solverz ``Var`` / ``Param`` instance.
        Mutually exclusive with ``model``.
    expand_trig : bool, default True
        Evaluate ``cos(X[p] - X[q])`` and ``sin(X[p] - X[q])`` of a Var
        ``X`` in the generated code as ``cos X[p] cos X[q] + sin X[p]
        sin X[q]`` and ``sin X[p] cos X[q] - cos X[p] sin X[q]``. The
        sine and cosine of each entry are then computed once per call,
        and no trigonometric function is evaluated per stored entry of a
        ``Sum``. The residual and the Jacobian change at the level of
        rounding; pass ``False`` to keep the difference. The symbolic
        body and its derivatives are not rewritten. See issue #183.

    Examples
    --------
    Native Solverz syntax (preferred)::

        m.ux = Var('ux', np.ones(nb))
        m.uy = Var('uy', np.zeros(nb))
        m.G = Param('G', csc_array(G_dense), dim=2, sparse=True)
        m.B = Param('B', csc_array(B_dense), dim=2, sparse=True)
        m.ix_pin = Param('ix_pin', ix_pin)

        i, j = sp.Idx('i'), sp.Idx('j')
        body = (m.ix_pin[i]
                - sp.Sum(m.G[i, j] * m.ux[j], (j, 0, nb - 1))
                + sp.Sum(m.B[i, j] * m.uy[j], (j, 0, nb - 1)))

        m.ix_inj = LoopEqn(
            'ix_inj',
            outer_index=i, n_outer=nb,
            body=body,
            model=m,
        )

    Legacy ``var_map`` API (still supported)::

        ux_sym = sp.IndexedBase('ux')
        G_sym = sp.IndexedBase('G')
        body = sp.Sum(G_sym[i, j] * ux_sym[j], (j, 0, nb - 1))
        m.ix_inj = LoopEqn(
            'ix_inj',
            outer_index=i, n_outer=nb,
            body=body,
            var_map={'ux': m.ux, 'G': m.G},
        )

    The generated ``inner_F`` for either form is a single function
    containing one Python ``for i in range(nb):`` loop, replacing the
    ``2 * nb`` scalar sub-functions the original loop pattern would
    emit.
    """

    def __init__(self,
                 name: str,
                 outer_index=None,
                 body=None,
                 n_outer: int = None,
                 var_map: Dict[str, object] = None,
                 model=None,
                 outer=None,
                 expand_trig: bool = True):
        if not isinstance(name, str):
            raise ValueError("Equation name must be string!")
        # ``outer=IndexSet`` is an optional forward declaration of the set
        # the outer index belongs to. When given, it must be consistent
        # with ``outer_index`` (if that Idx was produced by a Set, the
        # Set must match). When ``outer_index`` is omitted, ``outer=``
        # is a convenience that synthesises one via ``outer.idx(...)``.
        if outer is not None:
            if not isinstance(outer, IndexSet):
                raise TypeError(
                    f"outer= must be an IndexSet, got "
                    f"{type(outer).__name__}"
                )
            if outer_index is None:
                outer_index = outer.idx(f'_outer_{outer.name}')
            else:
                tagged = _lookup_index_set(outer_index)
                if tagged is not None and tagged is not outer:
                    raise ValueError(
                        f"LoopEqn: outer_index was produced by Set "
                        f"{tagged.name!r} but outer= points to a "
                        f"different Set {outer.name!r}."
                    )
            if n_outer is None:
                n_outer = outer.size
            elif n_outer != outer.size:
                raise ValueError(
                    f"LoopEqn: n_outer={n_outer} contradicts "
                    f"outer={outer!r}.size={outer.size}"
                )
        # When ``outer_index`` itself came from an IndexSet and
        # ``outer=`` was not supplied, still auto-infer ``n_outer``
        # from the set's size so the two declaration styles are
        # interchangeable.
        if outer_index is not None and n_outer is None:
            tagged = _lookup_index_set(outer_index)
            if tagged is not None:
                n_outer = tagged.size
        if body is None:
            raise ValueError("LoopEqn: body is required")
        if isinstance(body, sp.Basic) and direct_children(body):
            # the body rewriter finds the indexed variables by walking the
            # tree, which stops at an atom
            raise NotImplementedError(
                f"LoopEqn {name!r}: the body holds the intermediate(s) "
                f"{sorted(n.name for n in direct_children(body))}; an Intermediate "
                f"cannot be used inside a LoopEqn body")
        if not isinstance(outer_index, sp.Idx):
            raise TypeError(
                f"outer_index must be a sympy.Idx, got {type(outer_index).__name__}"
            )
        # Auto-infer n_outer from a bounded outer_index
        # (created via ``Idx('i', n)`` — sympy stores n-1 as upper).
        if n_outer is None:
            upper = getattr(outer_index, 'upper', None)
            lower = getattr(outer_index, 'lower', None)
            if upper is not None and lower is not None:
                n_outer = int(upper) - int(lower) + 1
            else:
                raise ValueError(
                    "LoopEqn: ``n_outer`` is required unless "
                    "``outer_index`` is a bounded Idx (create via "
                    "``Idx('i', n)``) so the range can be auto-"
                    "inferred from ``.lower`` / ``.upper``."
                )
        if not isinstance(n_outer, int) or n_outer < 1:
            raise ValueError(
                f"n_outer must be a positive int, got {n_outer!r}"
            )
        if var_map is not None and model is not None:
            raise ValueError(
                "LoopEqn: pass either ``var_map`` (legacy sympy "
                "IndexedBase style) or ``model`` (native Solverz "
                "IdxVar/IdxPara style), not both."
            )
        if var_map is None and model is None:
            raise ValueError(
                "LoopEqn: one of ``var_map`` or ``model`` is required "
                "so we can resolve each IndexedBase / IdxVar back to "
                "a Solverz Var/Param object."
            )

        # If ``model`` is given, walk the body, rewrite Solverz
        # ``IdxVar``/``IdxPara`` → ``sp.IndexedBase(name0)[index]``, and
        # auto-build the var_map by looking up each referenced name in
        # the model's ``__dict__``. The rewritten body is a pure
        # sympy-IndexedBase expression the rest of LoopEqn already
        # understands.
        if model is not None:
            body, var_map = _rewrite_solverz_body(body, model)

        if not isinstance(var_map, dict) or not var_map:
            raise ValueError("var_map must be a non-empty dict")

        # Bypass the parent ``Eqn.__init__`` because:
        #   * ``sympify(sSym2Sym(body))`` would happily store the body
        #     as RHS, but
        #   * ``self.lambdify()`` calls ``sympy.lambdify(..., body)``
        #     which raises ``PrintMethodNotImplementedError`` on
        #     ``Sum`` over ``Idx`` (sympy's NumPyPrinter cannot print
        #     ``Idx``). We provide a custom ``NUM_EQN`` instead.
        self.name = name
        self.LHS = sp.S.Zero
        self.RHS = body  # store as-is; the printer walks it
        self.outer_index = outer_index
        self.n_outer = n_outer
        self.body = body
        self.var_map = dict(var_map)
        self.source = None  # see Eqn.source; LoopEqn bypasses Eqn.__init__
        # Whether the generated code expands the sine and cosine of a
        # difference of two entries of a Var, see ``expand_trig`` above.
        self.expand_trig = bool(expand_trig)

        # Build SYMBOLS — what the model assembler uses to discover
        # the Var / Param dependencies of this equation. Maps the
        # underlying-symbol-name to the Solverz internal Symbol
        # (iVar / Para). Sorted for determinism (matches what the
        # parent ``obtain_symbols`` does).
        from Solverz.variable.ssymbol import sSymBasic
        from Solverz.equation.param import ParamBase
        symbols_dict = {}
        for indexed_base_name, sol_obj in self.var_map.items():
            if isinstance(sol_obj, sSymBasic):
                symbols_dict[sol_obj.name] = sol_obj.symbol
            elif isinstance(sol_obj, ParamBase):
                # ParamBase exposes its sympy symbol as ``.sym`` (or
                # equivalent). We look up by name from the model.
                para_sym = Para(sol_obj.name, dim=sol_obj.dim)
                para_sym._solverz_dtype = getattr(sol_obj, 'dtype', float)
                symbols_dict[sol_obj.name] = para_sym
            else:
                raise TypeError(
                    f"var_map entry {indexed_base_name!r} must be a "
                    f"Solverz Var or Param, got {type(sol_obj).__name__}"
                )
        self.SYMBOLS = {key: symbols_dict[key]
                        for key in sorted(symbols_dict)}

        # No Mat_Mul in the body — LoopEqn expresses everything via
        # sympy IndexedBase + Sum, NOT via Solverz Mat_Mul.
        self.mixed_matrix_vector = False

        # Pre-scan the body for sparse 2-D ``Param``s used as
        # ``M[outer_index, dummy]`` walkers inside a ``Sum``. For each
        # detected walker, freeze its CSR decomposition — the
        # translator emits code that walks these arrays instead of
        # iterating the full dense column range (which would (a) force
        # the user to densify the sparse Param and (b) iterate zeros
        # in the inner loop).
        self._sparse_csr = self._collect_sparse_walkers()

        # Custom numerical evaluator (bypasses sympy.lambdify).
        self.NUM_EQN = self._build_num_eqn()

        self.derivatives: Dict[str, EqnDiff] = dict()

    def _classify_walker_row(
        self, walker_name: str, row_idx: sp.Expr, outer_name: str
    ) -> sp.Expr:
        """Validate the row-index expression of a sparse walker and
        return a canonical ``row_expr`` to store on the walker info.

        Two forms are accepted:

        1. **Direct outer** — ``row_idx`` is the LoopEqn's outer
           ``sp.Idx`` (``row_expr == row_idx``). Row of the CSR walk is
           the loop counter itself.
        2. **Indirect outer** — ``row_idx`` is an ``Indexed`` whose
           base is a 1-D integer ``Param`` and whose sole index is the
           LoopEqn outer index. Row is looked up as ``P[outer]`` at
           the start of each outer iteration.

        Any other shape raises ``NotImplementedError``.
        """
        from Solverz.equation.param import ParamBase

        if isinstance(row_idx, sp.Idx) and str(row_idx) == outer_name:
            return row_idx

        if isinstance(row_idx, sp.Indexed):
            base = row_idx.base.name
            if base not in self.var_map:
                raise NotImplementedError(
                    f"LoopEqn {self.name!r}: sparse walker row index "
                    f"{row_idx} references unknown Param {base!r} — "
                    f"indirect outer walkers need the row-map Param "
                    f"to be registered in the model."
                )
            map_param = self.var_map[base]
            if not isinstance(map_param, ParamBase):
                raise NotImplementedError(
                    f"LoopEqn {self.name!r}: sparse walker row index "
                    f"{row_idx} must be indexed through a ``Param``, "
                    f"got {type(map_param).__name__}."
                )
            if map_param.dim != 1:
                raise NotImplementedError(
                    f"LoopEqn {self.name!r}: sparse walker row-map "
                    f"Param {base!r} must have dim=1, got dim={map_param.dim}."
                )
            if len(row_idx.indices) != 1:
                raise NotImplementedError(
                    f"LoopEqn {self.name!r}: sparse walker row-map "
                    f"access must be {base}[outer_idx]; got {row_idx}."
                )
            if (not isinstance(row_idx.indices[0], sp.Idx)
                    or str(row_idx.indices[0]) != outer_name):
                raise NotImplementedError(
                    f"LoopEqn {self.name!r}: sparse walker row-map "
                    f"{base!r} must be indexed exactly by the outer "
                    f"index {outer_name!r}; got {row_idx}."
                )
            return row_idx

        raise NotImplementedError(
            f"LoopEqn {self.name!r}: sparse 2-D Param {walker_name!r} "
            f"row index must be either the outer index {outer_name!r} "
            f"or ``<int_param>[{outer_name}]`` for indirect-outer "
            f"walkers; got {row_idx}."
        )

    def _collect_sparse_walkers(self) -> Dict[str, Dict[str, np.ndarray]]:
        """Scan the LoopEqn body for sparse 2-D ``Param``s in
        ``M[outer_index, dummy]`` positions inside a ``Sum``, and
        pre-compute the CSR decomposition for each.

        Returns a dict ``{param_name: {'data', 'indices', 'indptr'}}``
        of contiguous numpy arrays suitable for both Python closure
        capture (inline path) and numba-compatible module globals
        (JIT path).

        Enforces the Phase 1 constraints:

        - A sparse 2-D ``Param`` referenced anywhere in the body must
          be accessed *only* as ``M[outer_index, dummy]`` inside a
          ``Sum``. Any other access pattern raises
          ``NotImplementedError`` (we'd need different CSR plumbing to
          support partial-row / transposed / out-of-Sum accesses).
        - A single ``Sum`` body may contain at most ONE sparse 2-D
          ``Param``. Multiple sparse walkers sharing the same
          skeleton ("Case B") is Phase 2 work. Split into separate
          ``Sum``s, one per sparse walker.
        - The ``Sum``'s ``(dummy, lo, hi)`` range must span the full
          column extent of the walker (``lo == 0`` and
          ``hi == n_cols - 1``). Partial inner ranges with sparse
          walkers are not yet supported because the rewritten loop
          iterates stored non-zeros, not the user's range.
        """
        from Solverz.equation.param import ParamBase

        sparse_names = {
            nm for nm, obj in self.var_map.items()
            if isinstance(obj, ParamBase)
            and getattr(obj, 'sparse', False)
            and obj.dim == 2
        }
        if not sparse_names:
            return {}

        outer_name = self.outer_index.name
        walkers: Dict[str, Dict[str, np.ndarray]] = {}

        # First pass: collect walker assignments from each Sum body.
        # A walker access is either
        #   1. direct:   M[outer_index, dummy]     — row == outer
        #   2. indirect: M[P[outer_index], dummy]  — row == P[outer]
        # where P is a 1-D int Param mapping the LoopEqn's outer
        # position onto a "real" row of M. Case 2 shows up when the
        # LoopEqn only iterates a subset of buses (e.g. PV+PQ in a
        # polar power flow) but still needs to walk the full
        # connectivity of the admittance matrix M.
        seen_in_sum: Dict[str, Dict] = {}
        for sum_node in self.body.atoms(sp.Sum):
            dummy, lo, hi = sum_node.args[1]
            dummy_name = dummy.name
            inner = sum_node.args[0]

            sum_sparse_refs: Dict[str, sp.Expr] = {}
            for idx_node in inner.atoms(sp.Indexed):
                base = idx_node.base.name
                if base not in sparse_names:
                    continue
                indices = idx_node.indices
                if len(indices) != 2:
                    raise NotImplementedError(
                        f"LoopEqn {self.name!r}: sparse 2-D Param "
                        f"{base!r} accessed with {len(indices)} "
                        f"indices — expected exactly 2"
                    )
                row_idx = indices[0]
                col_idx = indices[1]
                if str(col_idx) != dummy_name:
                    raise NotImplementedError(
                        f"LoopEqn {self.name!r}: sparse 2-D Param "
                        f"{base!r} column index inside the ``Sum`` over "
                        f"{dummy_name!r} must be the sum dummy itself, "
                        f"got {col_idx}. Non-walker access to sparse "
                        f"2-D Params is not yet supported."
                    )
                row_expr = self._classify_walker_row(
                    base, row_idx, outer_name)
                sum_sparse_refs[base] = row_expr

            if not sum_sparse_refs:
                continue
            if len(sum_sparse_refs) > 1:
                raise NotImplementedError(
                    f"LoopEqn {self.name!r}: ``Sum`` body contains "
                    f"{sorted(sum_sparse_refs)} — multiple sparse "
                    f"2-D Params sharing the same inner skeleton "
                    f"(\"Case B\") is not yet supported. Split into "
                    f"separate ``Sum``s, one per sparse walker."
                )
            walker_name = next(iter(sum_sparse_refs))
            row_expr = sum_sparse_refs[walker_name]
            param_obj = self.var_map[walker_name]
            n_cols = param_obj.v.shape[1]
            if int(lo) != 0 or int(hi) != n_cols - 1:
                raise NotImplementedError(
                    f"LoopEqn {self.name!r}: ``Sum`` over {dummy_name!r} "
                    f"with range ({int(lo)}, {int(hi)}) does not span "
                    f"the full column extent ({n_cols}) of sparse "
                    f"walker {walker_name!r}. Partial-column sparse "
                    f"walkers are not yet supported."
                )
            seen_in_sum[walker_name] = {
                'param': param_obj,
                'row_expr': row_expr,
            }

        # Second pass: every sparse 2-D Param referenced at all in the
        # body must appear only through the Sum walker pattern. Catch
        # bare/outer-Sum accesses here.
        referenced = set()
        for idx_node in self.body.atoms(sp.Indexed):
            if idx_node.base.name in sparse_names:
                referenced.add(idx_node.base.name)
        missing = referenced - set(seen_in_sum.keys())
        if missing:
            raise NotImplementedError(
                f"LoopEqn {self.name!r}: sparse 2-D Params "
                f"{sorted(missing)} are referenced outside a "
                f"``Sum(..., (dummy, 0, n-1))`` walker, or with a "
                f"non-matching access pattern. Every sparse 2-D "
                f"Param must appear only as the walker of a ``Sum`` "
                f"over its full column range."
            )

        # Materialise CSR arrays.
        for walker_name, info in seen_in_sum.items():
            param_obj = info['param']
            csc = param_obj.v
            if not hasattr(csc, 'tocsr'):
                raise TypeError(
                    f"LoopEqn {self.name!r}: sparse 2-D Param "
                    f"{walker_name!r} has sparse=True but .v is not a "
                    f"scipy sparse object (type={type(csc).__name__})"
                )
            csr = csc.tocsr()
            walkers[walker_name] = {
                'data': np.ascontiguousarray(csr.data, dtype=float),
                'indices': np.ascontiguousarray(csr.indices, dtype=np.int64),
                'indptr': np.ascontiguousarray(csr.indptr, dtype=np.int64),
                'row_expr': info['row_expr'],
            }
        return walkers

    def _build_num_eqn(self) -> Callable:
        """Generate a Python callable that evaluates the LoopEqn body.

        The callable accepts the Var/Param values as positional
        arguments in lex-sorted SYMBOLS order (matching what
        ``Eqn.NUM_EQN`` would expect from ``sympy.lambdify``) and
        returns a 1D numpy array of length ``self.n_outer``.

        Shares the same translator as :meth:`print_njit_source` (the
        explicit-accumulator prelude approach), so sparse CSR walking
        kicks in automatically when the body references a sparse 2-D
        ``Param`` in an inner-``Sum`` ``[outer, dummy]`` position. The
        inline path makes the per-walker CSR arrays available as the
        generated function's module-level globals via the ``exec``
        namespace — no explicit args needed.
        """
        arg_names = sorted(self.SYMBOLS.keys())
        outer_idx_name = self.outer_index.name

        hoisted: Dict[str, tuple] = {}
        state = {
            'acc_counter': 0,
            'prelude': [],
            'var_map': self.var_map,
            'outer_name': outer_idx_name,
            'sparse_walker_ctx': None,
            'hoist': _hoisting(self.var_map, hoisted),
        }
        body_expr = _translate_loop_body_njit(self._kernel_body(), state)
        # the vectors of ``hoisted_vectors``, which this function computes
        # itself, and which ``inner_F`` computes for ``inner_F<N>``
        self._hoisted = hoisted

        indent = '    '
        inner_indent = indent * 2
        lines = [f"def _loop_eqn_func({', '.join(arg_names)}):"]
        lines += [f"{indent}{name} = {np_func}({var})"
                  for name, (np_func, var) in hoisted.items()]
        lines += [
            f"{indent}out = np.empty({self.n_outer})",
            f"{indent}for {outer_idx_name} in range({self.n_outer}):",
        ]
        for stmt in state['prelude']:
            lines.append(f"{inner_indent}{stmt}")
        lines.append(f"{inner_indent}out[{outer_idx_name}] = {body_expr}")
        lines.append(f"{indent}return out")
        source = '\n'.join(lines) + '\n'

        # ``SolCF`` is the Solverz custom-function namespace
        # (``Solverz.num_api.custom_function``) used by Solverz's
        # ``_numpycode`` methods for non-numpy primitives, e.g.
        # ``SolCF.Heaviside`` — the numba-friendly heaviside helper.
        # The inline path here must expose it by the same name so a
        # LoopEqn body that references ``heaviside(...)`` resolves
        # at eval time.
        #
        # Downstream num_api plugins registered via the
        # ``solverz.num_api`` entry-point group (e.g. SolMuseum
        # publishing ``SolMF``) are also injected so LoopEqn bodies
        # can reference ``SolPde`` subclasses like
        # ``SolMF.pde.kt1_ode`` via the SolPde ``_numpycode``
        # fallback in ``_translate_loop_body_njit``. Identical
        # discovery path as ``Solverz/num_api/module_parser.py``.
        from Solverz.num_api import custom_function as _SolCF
        ns: Dict[str, object] = {'np': np, 'SolCF': _SolCF}
        try:
            from importlib.metadata import entry_points as _entry_points
            for _ep in _entry_points(group='solverz.num_api'):
                try:
                    ns[_ep.name] = _ep.load()
                except Exception:
                    pass
        except Exception:
            pass
        # Inject pre-computed CSR arrays as module-level globals so the
        # generated ``for _sz_kk ... in range(_sz_csr_<M>_indptr[i], ...)``
        # loop resolves them at call time. No need to plumb them through
        # the function signature — the generated body looks them up via
        # the exec namespace's ``__globals__``.
        for walker_name, csr in self._sparse_csr.items():
            ns[f'_sz_csr_{walker_name}_data'] = csr['data']
            ns[f'_sz_csr_{walker_name}_indices'] = csr['indices']
            ns[f'_sz_csr_{walker_name}_indptr'] = csr['indptr']
        exec(source, ns)
        func = ns['_loop_eqn_func']
        # Stash the source for debugging
        func._loopeqn_source = source  # type: ignore[attr-defined]
        return func

    def njit_arg_names(self) -> List[str]:
        """Lex-sorted Var/Param names this LoopEqn's ``inner_F<N>``
        actually receives as arguments in the JIT module path.

        Sparse 2-D ``Param``s used as CSR walkers are EXCLUDED — their
        CSR arrays (``_sz_csr_<M>_data`` / ``_sz_csr_<M>_indices`` /
        ``_sz_csr_<M>_indptr``) are loaded once at module import, and
        the ones Numba would not freeze follow these names in the
        signature, see :meth:`walker_arg_names`.

        This matters because scipy ``csc_array`` objects are not
        understood by Numba — the wrapper ``F_`` would have to
        decompose each sparse Param anyway, and we prefer to bind the
        CSR view once at module load time rather than re-unpack on
        every Newton call.
        """
        return [nm for nm in sorted(self.SYMBOLS.keys())
                if nm not in self._sparse_csr]

    def walker_arg_names(self) -> List[str]:
        """The CSR arrays of this LoopEqn's sparse walkers that the generated
        ``inner_F<N>`` receives as arguments, after :meth:`njit_arg_names`:
        ``_sz_csr_<M>_data``, ``_indices`` and ``_indptr`` for each walker
        ``M`` in sorted order, keeping only the arrays Numba would not
        freeze. The Python-level ``F_`` wrapper passes those down, because
        a global reference to such an array disables Numba's cache (issue
        #162). The body reads every other CSR array as a module-level
        global, which Numba compiles to a constant and still caches, so a
        model whose arrays are all small pays nothing for the calling
        convention (issue #170).
        """
        return [f'_sz_csr_{nm}_{part}' for nm in sorted(self._sparse_csr)
                for part in ('data', 'indices', 'indptr')
                if not numba_freezes(self._sparse_csr[nm][part])]

    def _kernel_body(self):
        """The body the generated code evaluates: :attr:`body`, with the sine
        and cosine of a difference of two entries of a Var expanded unless
        ``expand_trig`` is False (issue #183)."""
        if self.expand_trig:
            return expand_trig_differences(self.body, self.var_map)
        return self.body

    def hoisted_vectors(self) -> Dict[str, tuple]:
        """The vectors that this LoopEqn's ``inner_F<N>`` reads, name →
        ``(np_func, var)``, such as ``'_sz_h_cos_Va': ('np.cos', 'Va')``.
        ``inner_F`` computes each one as ``np_func(var)`` once per call and
        passes them after :meth:`walker_arg_names`, so a transcendental
        function of a Var entry is evaluated once per entry and not once per
        use (issue #183)."""
        return dict(self._hoisted)

    def print_njit_source(self, func_name: str) -> str:
        """Return Numba-compatible Python source for an ``inner_F<N>``
        sub-function that evaluates this LoopEqn.

        Used by the module printer (``module_printer(jit=True)`` path).
        Numba's ``@njit`` does not support generator expressions, so
        each ``sympy.Sum`` in the body is hoisted into an explicit
        accumulator variable that is initialised inside the outer loop
        and incremented by an explicit inner ``for`` loop.

        The generated function takes this LoopEqn's
        :meth:`njit_arg_names` (sparse 2-D Params excluded — see that
        method's docstring) and returns a 1-D ndarray of length
        ``n_outer``. The call site in ``print_eqn_assignment`` matches
        this arg list exactly.

        Sparse walker support
        ---------------------
        When ``self._sparse_csr`` is non-empty, the translator emits
        ``_sz_csr_<M>_data``/``_indices``/``_indptr`` references that
        the module printer must make available at module level (via
        ``mut_mat_mappings`` in :mod:`module_generator`). Those
        references resolve to pre-computed CSR arrays of the
        ``Param``'s CSC value, loaded once at module import time: to
        the function's own parameter for the arrays in
        :meth:`walker_arg_names`, and to the module-level global for
        the rest.

        Raises ``NotImplementedError`` for nested ``Sum``s — the inner
        Sum's accumulator would need to reset on each iteration of the
        outer Sum's dummy, which the linear prelude approach does not
        express. SolMuseum's network modules don't (currently) need
        nested Sums; if a real use case appears, the right answer is
        to emit explicit nested ``for`` loops.
        """
        walker_args = self.walker_arg_names()
        outer_name = self.outer_index.name
        n_outer = self.n_outer

        hoisted: Dict[str, tuple] = {}
        state = {
            'acc_counter': 0,
            'prelude': [],
            'var_map': self.var_map,
            'outer_name': outer_name,
            'sparse_walker_ctx': None,
            'walker_args': frozenset(walker_args),
            'hoist': _hoisting(self.var_map, hoisted),
        }
        body_expr = _translate_loop_body_njit(self._kernel_body(), state)
        if list(hoisted) != list(self._hoisted):
            # the call in ``inner_F`` passes ``hoisted_vectors``
            raise RuntimeError(f"LoopEqn {self.name!r}: the module reads the vectors "
                               f"{list(hoisted)}, but inner_F computes {list(self._hoisted)}")
        arg_names = self.njit_arg_names() + walker_args + list(hoisted)

        indent = '    '
        inner_indent = indent * 2
        lines = [
            f"def {func_name}({', '.join(arg_names)}):",
            f"{indent}out = np.empty({n_outer})",
            f"{indent}for {outer_name} in range({n_outer}):",
        ]
        for stmt in state['prelude']:
            lines.append(f"{inner_indent}{stmt}")
        lines.append(f"{inner_indent}out[{outer_name}] = {body_expr}")
        lines.append(f"{indent}return out")
        return '\n'.join(lines) + '\n'

    def derive_derivative(self):
        """Compute per-Var Jacobian blocks symbolically via the
        Phase J1 canonicalize → classify pipeline.

        For each ``var_map`` entry that is a Solverz :class:`Var`
        (Params are skipped — they're constants from the model's POV),
        we differentiate the body w.r.t. ``IndexedBase[k]`` for a fresh
        index ``k``. The raw sympy result is then:

        1. **Canonicalized** (:func:`canonicalize_kronecker`): Sum
           linearity + manual ``KroneckerDelta`` collapse, **never**
           calling ``Sum.doit()``. Collapsing is needed because the
           raw diff result is a ``Sum`` with a ``KroneckerDelta``
           factor inside, and ``.doit()`` fails in two ways:
           - for ``δ(k, j)`` with ``j`` the sum dummy, it does the
             right thing (collapse), but
           - for ``δ(k, i)`` with ``i`` the *outer* index (not the
             dummy), it unrolls the bounded Sum into ``n`` explicit
             terms, destroying the template form we want to preserve.
           The canonicalizer splits summand-by-summand and handles
           both cases correctly.
        2. **Classified** (:func:`loop_jac_to_solverz_expr`):
           translate the canonical form back to a Solverz expression
           that the standard ``JacBlock`` path understands. Phase J1
           recognises only constant shapes:

           - ``KroneckerDelta(outer, k)`` → ``_LoopJacEye(n_outer)``
             (identity block, e.g. ``∂(ix[i])/∂ix[k]``).
           - ``Indexed(Param, outer, k)`` or ``Indexed(Param, k, outer)``
             for a 2-D ``Param`` → ``Para(name, dim=2)``.
           - ``Add`` / ``Mul`` of the above — ``V_in - V_out``,
             ``-G``, ``-V_in + V_out``, …

           Anything else raises ``NotImplementedError`` and is
           reserved for Phase J2 (``DiagTerm`` / ``RowScaleTerm`` /
           ``ColScaleTerm`` / ``BilinearEntry``).
        """
        from Solverz.variable.ssymbol import Var
        from Solverz.equation.loop_jac import (
            UnsoundLoopJacobianError,
            canonicalize_kronecker,
            loop_jac_to_solverz_expr,
        )

        # Fresh derivative index. Use a name unlikely to collide with
        # any Idx the user put in their body.
        k = sp.Idx('_sz_loop_dk')

        for indexed_base_name, sol_obj in self.var_map.items():
            if not isinstance(sol_obj, Var):
                continue  # skip Params

            var_iVar = sol_obj.symbol
            target_base = sp.IndexedBase(indexed_base_name)
            target_slot = target_base[k]

            # Raw sympy diff — deliberately NO ``.doit()``.
            raw_deriv = sp.diff(self.body, target_slot)
            if is_zero(raw_deriv):
                continue

            try:
                canonical = canonicalize_kronecker(
                    raw_deriv, self.outer_index, k
                )
            except UnsoundLoopJacobianError as err:
                # The check runs deep inside the canonicalization, where
                # the equation and the variable are unknown. Name them.
                raise UnsoundLoopJacobianError(
                    err.problems, err.canonical,
                    f'{self.name} w.r.t. {var_iVar.name}') from None
            if is_zero(canonical):
                continue

            n_diff = sol_obj.value.shape[0]
            try:
                sz_expr = loop_jac_to_solverz_expr(
                    canonical, self.outer_index, k,
                    self.n_outer, self.var_map,
                    n_diff=n_diff,
                )
            except NotImplementedError:
                # Phase J3 fallback: the Phase J1/J2 classifier
                # couldn't express this block as a pure Solverz
                # Diag / Mat_Mul / Para combination. Fall back to
                # a dense LoopEqnDiff that evaluates the canonical
                # expression element-by-element via a generated
                # double for-loop kernel. Covers bilinear / trig
                # patterns like polar PF.
                #
                ed = LoopEqnDiff(
                    name=f'Diff {self.name} w.r.t. {var_iVar.name}',
                    diff_var=var_iVar,
                    canonical=canonical,
                    outer_idx=self.outer_index,
                    diff_idx=k,
                    n_outer=self.n_outer,
                    n_diff=n_diff,
                    var_map=self.var_map,
                    expand_trig=self.expand_trig,
                )
                self.derivatives[var_iVar.name] = ed
                continue

            ed = EqnDiff(
                name=f'Diff {self.name} w.r.t. {var_iVar.name}',
                eqn=sz_expr,
                diff_var=var_iVar,
            )
            self.derivatives[var_iVar.name] = ed


class _LoopJacBlockCall(Function):
    """Sympy ``Function`` node that lambdifies to a call into a
    pre-registered LoopEqn Jacobian block kernel.

    First argument is a ``Symbol`` whose name matches the kernel
    function's sanitized identifier (registered in the inline
    ``made_numerical`` custom_func dict, or emitted as a top-level
    ``def`` in the JIT module). Remaining arguments are the Solverz
    ``iVar``/``Para`` symbols the kernel consumes, in the order the
    kernel's ``def`` line expects. Sympy's printer uses the
    ``_numpycode`` method below to emit a plain Python function
    call string — at runtime the call resolves via the lambdify
    namespace (or module-level import in the JIT path).
    """

    @classmethod
    def eval(cls, *args):
        # Don't auto-simplify; keep the application intact so the
        # printer can intercept it.
        return None

    def _numpycode(self, printer, **kwargs):
        kernel_name = str(self.args[0])
        call_args = [printer._print(a) for a in self.args[1:]]
        return f'{kernel_name}({", ".join(call_args)})'

    def _pythoncode(self, printer, **kwargs):
        return self._numpycode(printer, **kwargs)

    def _lambdacode(self, printer, **kwargs):
        return self._numpycode(printer, **kwargs)


class _LoopJacEye(Function):
    """Sympy ``Function`` node that prints to ``np.eye(n)``, or to
    ``np.eye(n_outer, n_diff)`` when called with both sizes.

    Emitted by :func:`Solverz.equation.loop_jac.loop_jac_to_solverz_expr`
    whenever a LoopEqn derivative simplifies to
    ``KroneckerDelta(outer_index, k)``, which happens when a ``Var``
    appears as an outer-indexed term in the body (e.g.
    ``ix[i] - sum_j (G[i, j] * ux[j])`` from the SolMuseum
    ``eps_network.mdl(dyn=True)`` rectangular current balance — the
    block ``∂F[i]/∂ix[k] = δ_{i,k}`` is the identity matrix).

    Has no free symbols, so the standard ``Eqn.lambdify`` /
    ``Eqn.NUM_EQN`` machinery wraps it as ``lambda: np.eye(n)``.
    ``JacBlock``'s ``is_constant_matrix_deri`` check classifies it as
    a constant-matrix block (zero free symbols), so ``inner_J``
    reduces to ``return _data_`` with the identity baked in at
    module-build time.

    The block is **not** square whenever the LoopEqn's outer range is
    shorter than the Var it indexes — ``LoopEqn('c', outer_index=
    Idx('i', 15), body=m.a[i] - 1.0)`` over a 16-entry ``a`` needs a
    ``15x16`` derivative. Pass both sizes in that case; a single
    argument keeps the square form.
    """

    @classmethod
    def eval(cls, n, n_diff=None):
        # Don't auto-simplify; we want a Function application that the
        # printer can intercept.
        return None

    def _numpycode(self, printer, **kwargs):
        sizes = ', '.join(printer._print(a) for a in self.args)
        return f'np.eye({sizes})'

    def _pythoncode(self, printer, **kwargs):
        return self._numpycode(printer, **kwargs)

    def _lambdacode(self, printer, **kwargs):
        return self._numpycode(printer, **kwargs)


class _LoopJacSelectMat(Function):
    """Sympy ``Function`` node that prints to a sparse selection matrix.

    Emitted by :func:`Solverz.equation.loop_jac.loop_jac_to_solverz_expr`
    whenever a LoopEqn derivative produces
    ``KroneckerDelta(diff_idx, map_param[outer_idx])`` — an indirect
    diagonal (a.k.a. selection / permutation operator).  Row *i* of
    the ``(n_outer, n_diff)`` matrix has a single 1 at column
    ``col_map[i]``.

    Arguments: ``_LoopJacSelectMat(col_map_tuple, n_outer, n_diff)``
    where *col_map_tuple* is a sympy ``Tuple`` of integer column
    indices.

    Has no free symbols → classified as constant by
    ``is_constant_matrix_deri`` → baked into ``_data_`` at module-
    build time, zero per-iteration cost.
    """

    @classmethod
    def eval(cls, col_map_tuple, n_outer, n_diff):
        return None

    def _numpycode(self, printer, **kwargs):
        col_map, n_outer, n_diff = self.args
        cols = list(col_map.args)
        n_o = int(n_outer)
        n_d = int(n_diff)
        # Emit inline code that builds a csc_array.
        # COO format: (data, (row, col)) where row[i]=i, col[i]=col_map[i].
        return (
            f'__import__("scipy.sparse", fromlist=["csc_array"])'
            f'.csc_array('
            f'(__import__("numpy").ones({n_o}, dtype=__import__("numpy").float64), '
            f'(__import__("numpy").arange({n_o}, dtype=__import__("numpy").int64), '
            f'__import__("numpy").array({[int(c) for c in cols]}, dtype=__import__("numpy").int64))), '
            f'shape=({n_o}, {n_d}))'
        )

    def _pythoncode(self, printer, **kwargs):
        return self._numpycode(printer, **kwargs)

    def _lambdacode(self, printer, **kwargs):
        return self._numpycode(printer, **kwargs)


class LoopOde(LoopEqn, Ode):
    r"""
    A LoopEqn whose residual is the time derivative of a contiguous
    state-Var slice, i.e. an Ode with a scalar-template body.

    .. math::

         \frac{\mathrm{d}y[i]}{\mathrm{d}t} = f(i,\, y,\, \text{params})
         \quad\text{for}\ i = 0, \ldots, n_{\text{outer}} - 1

    where ``y`` (``diff_var``) is a length-``n_outer`` Var slice and
    the body ``f`` is a scalar sympy expression parameterised by the
    LoopEqn ``outer_index``.

    Compared to :class:`LoopEqn`, ``LoopOde``:

    1. Overrides ``LHS`` to ``sp.Derivative(diff_var, t)`` so the
       rest of Solverz's DAE assembly (``eqn_dict`` partitioning
       into ``f_list`` vs ``g_list``, mass-matrix construction,
       ``eval_lhs``) sees it as an ``Ode`` and routes it to the
       differential-equation side of the state vector.
    2. Participates in the ``LoopEqn`` module-printer dispatch via
       the existing ``isinstance(eqn, LoopEqn)`` branch, so it
       emits exactly ONE ``inner_F<N>`` sub-function with a
       Python ``for`` loop instead of one per state-cell (or per
       per-pipe ``Ode`` as the legacy heat-PDE pattern does). The
       residual vector returned by that sub-function is written to
       ``_F_[diff_var_state_slice]`` through the standard
       ``print_eqn_assignment_with_precompute`` path.

    Multi-inheritance from ``LoopEqn`` *and* ``Ode`` (``Eqn`` is the
    shared base) gives ``isinstance`` checks on both the
    ``LoopEqn``-specific module-printer path and the
    ``Ode``-specific DAE-split path the right answer. MRO puts
    ``LoopEqn`` before ``Ode``, so ``LoopEqn.__init__`` is what
    runs first; we then manually overwrite ``LHS`` and attach
    ``diff_var``.

    Parameters
    ----------
    name : str
        Equation name (same as LoopEqn).
    outer_index : sympy.Idx
        Scalar-template outer loop index.
    body : sympy.Expr
        Scalar body expression (same semantics as LoopEqn).
    diff_var : iVar / IdxVar / Var
        The state-Var slice being differentiated in time. Its
        runtime length must match ``n_outer``.
    model, var_map, n_outer, expand_trig : same as LoopEqn.
    """

    def __init__(self,
                 name: str,
                 outer_index=None,
                 body=None,
                 diff_var: Union[iVar, IdxVar, Var] = None,
                 n_outer: int = None,
                 model=None,
                 var_map=None,
                 outer=None,
                 expand_trig: bool = True):
        # Defer to LoopEqn.__init__ for all the body rewriting,
        # var_map inference, sparse-walker collection, SYMBOLS
        # assembly, and NUM_EQN building. After it returns, ``self``
        # is a fully-functional LoopEqn with ``self.LHS == S.Zero``.
        LoopEqn.__init__(self,
                         name=name,
                         outer_index=outer_index,
                         body=body,
                         n_outer=n_outer,
                         model=model,
                         var_map=var_map,
                         outer=outer,
                         expand_trig=expand_trig)
        # Overwrite ``LHS`` with the time-derivative expression so
        # Solverz treats ``self`` like any other ``Ode`` during DAE
        # partitioning. ``diff_var`` is stashed for ``eval_lhs`` and
        # the mass-matrix builder to pull out the right state-Var
        # slice length.
        diff_var = sSym2Sym(diff_var)
        self.diff_var = diff_var
        self.LHS = Derivative(diff_var, t)
