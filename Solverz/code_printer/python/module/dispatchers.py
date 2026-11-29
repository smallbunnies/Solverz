"""Dispatcher and leaf/chunk kernel printers (``inner_F``, ``inner_J``,
``inner_Hvp``, and their sub-functions / budget-bounded chunks).

Extracted from ``module_printer.py`` and upgraded to:
1. Consume the typed :data:`Solverz.equation.jac.BlockSpec` IR cleanly.
2. Eliminate throwaway ``Eqn('temp'...)`` allocations via
   :func:`extract_expr_symbols`.
3. Route fast-path ``Mat_Mul(A, x)`` placeholders through unified CSR
   ``setting["spm"]`` + ``SolCF.csr_matvec`` (respecting ``numba_freezes``).
4. Automatically switch large symbolic ``F`` / ``J`` models onto independent
   budget-bounded ``@njit(cache=True)`` chunks (see ``chunker.py``), avoiding
   Numba's O(N^2) monolithic LLVM compile cliff while preserving exact golden
   code generation on small models.
"""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np
from sympy import Symbol, pycode, symbols
from sympy.codegen.ast import Assignment, FunctionDefinition, FunctionPrototype, Return, real

from Solverz.code_printer.python.cse import cse_statements, hoist_large_shared_subexprs
from Solverz.code_printer.python.module.chunker import (
    build_var_slice_map,
    emit_chunk_function,
    emit_shared_prepass_functions,
    get_chunk_limits,
    should_chunk,
    split_by_budget,
)
from Solverz.code_printer.python.module.matmul_classifier import (
    _classify_matmul_placeholders,
    _emit_l2_fallback_warnings,
)
from Solverz.code_printer.python.module.mutable_mat_analyzer import (
    analyze_mutable_mat_expr,
    generate_block_function_code,
)
from Solverz.code_printer.python.module.nodes import SharedNodes
from Solverz.code_printer.python.utilities import (
    FunctionCall,
    extract_expr_symbols,
    extract_matmuls,
    print_definitions,
    print_eqn_assignment,
    print_param,
    print_var,
    with_docstring,
)
from Solverz.equation.eqn import Eqn, LoopEqn, numba_freezes
from Solverz.equation.hvp import Hvp
from Solverz.equation.jac import (
    BlockKind,
    Jac,
    KernelBlockSpec,
    LoopBlockSpec,
    MutableMatrixBlockSpec,
)
from Solverz.equation.kernel_eqn import KernelEqn
from Solverz.equation.param import ParamBase, TimeSeriesParam
from Solverz.equation.source import format_source
from Solverz.sym_algebra.intermediate import intermediate_statements
from Solverz.sym_algebra.symbols import Para, iVar
from Solverz.utilities.address import Address


def _spm_array_names(mat_name: str) -> Tuple[str, str, str]:
    return (
        f'_sz_spm_{mat_name}_indptr',
        f'_sz_spm_{mat_name}_indices',
        f'_sz_spm_{mat_name}_data',
    )


def _print_hoisted_vectors(vectors, arg_names, where: str):
    """``<name> = <np_func>(<var>)`` for every hoisted vector read by LoopEqn kernels."""
    missing = sorted({var for _, var in vectors.values()} - set(arg_names))
    if missing:
        raise RuntimeError(f"{where} does not receive {missing}, "
                           f"whose vectors its LoopEqn functions read")
    return [Assignment(iVar(name, internal_use=True),
                       FunctionCall(np_func, [symbols(var, real=True)]))
            for name, (np_func, var) in vectors.items()]


def _state_vec_names(nstep: int = 0) -> List[str]:
    return ['y_'] + [f'y_{k}' for k in range(nstep)]


def _dynamic_param_names(PARAM: Dict[str, ParamBase]) -> List[str]:
    return [
        nm for nm, p_obj in PARAM.items()
        if not getattr(p_obj, 'is_alias', False)
        and (isinstance(p_obj, TimeSeriesParam) or getattr(p_obj, 'triggerable', False))
    ]


def _scalar_static_param_names(PARAM: Dict[str, ParamBase]) -> set:
    """Names of plain static 1-element parameters that can safely be forwarded
    as scalars into ``@njit`` chunks (avoiding per-argument array descriptors)."""
    out = set()
    for nm, p_obj in PARAM.items():
        if getattr(p_obj, 'is_alias', False):
            continue
        if isinstance(p_obj, TimeSeriesParam) or getattr(p_obj, 'triggerable', False):
            continue
        if getattr(p_obj, 'sparse', False) or getattr(p_obj, 'dim', 1) != 1:
            continue
        val = getattr(p_obj, 'v', None)
        if val is not None and np.asarray(val).size == 1:
            out.add(nm)
    return out


def _chunk_call_arg_expr(nm: str, vec_set: set, buf_set: set, local_set: set,
                         scalar_args: set | None = None):
    """Map a chunk argument name to the expression passed by plain-Python
    chunked ``inner_F`` / ``inner_J``."""
    if nm in vec_set or nm in buf_set or nm in local_set:
        return symbols(nm, real=True)
    p_expr = Symbol(f'p_["{nm}"]', real=True)
    if scalar_args and nm in scalar_args:
        return FunctionCall('SolCF.as_scalar', [p_expr])
    return p_expr


def _node_table_call_in_chunked(table, var_slices: Dict[str, Tuple[str, slice]],
                                dyn_set: set):
    """Build call expression for a ``NodeTable`` inside a chunked plain-Python
    dispatcher (passing slices of ``y_`` / ``y_k`` and ``p_["..."]`` directly)."""
    call_args = [table.symbol] + [u.symbol for u in table.upstream]
    for nm in table.args:
        if nm in var_slices:
            vec_name, sl = var_slices[nm]
            call_args.append(iVar(vec_name, internal_use=True)[sl])
        elif nm in dyn_set:
            call_args.append(symbols(nm, real=True))
        else:
            call_args.append(Symbol(f'p_["{nm}"]', real=True))
    return FunctionCall(table.func, call_args)


def _non_1d_param_names(PARAM: Dict[str, ParamBase]) -> set:
    return {
        nm for nm, p_obj in PARAM.items()
        if getattr(p_obj, 'dim', 1) != 1 or getattr(p_obj, 'sparse', False)
    }


def _emit_prepass_calls_into_body(body, call_specs, vec_set, buf_set, local_set):
    """Append dispatcher call statements for cross-chunk hoisted pre-passes
    and register produced ``_sz_xsh_*`` names in ``local_set``."""
    for out_names, fn_name, call_arg_names, scalar_args in call_specs:
        call_exprs = [
            _chunk_call_arg_expr(nm, vec_set, buf_set, local_set, scalar_args)
            for nm in call_arg_names
        ]
        lhs_sym = Symbol(', '.join(out_names), real=True)
        body.append(Assignment(lhs_sym, FunctionCall(fn_name, call_exprs)))
        local_set.update(out_names)


def print_inner_Hvp(var_addr: Address,
                    PARAM: Dict[str, ParamBase],
                    hvp: Hvp,
                    nstep: int = 0,
                    cse=True,
                    sharing: SharedNodes | None = None,
                    allow_chunking: bool = False):
    """Print the ``inner_Hvp`` dispatcher and its kernels (or budget-bounded
    chunks when ``allow_chunking=True`` and the symbolic block budget is
    exceeded)."""
    _, var_list = print_var(var_addr, nstep)
    _, param_list = print_param(PARAM)
    args = [symbols(var.name, real=True) for var in var_list + param_list]
    tables = sharing.hvp_tables if sharing is not None else []

    sym_blocks = []
    addr_by_ele_0 = 0
    for eqn_name, jbs_row in hvp.blocks_sorted.items():
        for var, jb in jbs_row.items():
            addr_by_ele = slice(addr_by_ele_0, addr_by_ele_0 + jb.SpEleSize)
            if not jb.IsDeriNumber:
                sym_blocks.append((eqn_name, var, jb, addr_by_ele))
            addr_by_ele_0 += jb.SpEleSize

    lim_items, lim_chars = get_chunk_limits()
    use_chunked = False
    if allow_chunking and len(sym_blocks) > 1:
        if len(sym_blocks) > lim_items:
            use_chunked = True
        else:
            est_chars = 0
            for eqn_name, var, jb, _ in sym_blocks:
                expr = (sharing.reduced_Hvp[(eqn_name, var)]
                        if (sharing is not None and (eqn_name, var) in sharing.reduced_Hvp)
                        else jb.SpDeriExpr)
                est_chars += len(str(expr)) + 30
                if est_chars > lim_chars:
                    use_chunked = True
                    break
    if allow_chunking and any(getattr(t, 'is_chunked', False) for t in tables):
        use_chunked = True

    if use_chunked:
        return _emit_chunked_inner_Hvp(sym_blocks, var_addr, PARAM, nstep, tables, sharing, cse)

    fp = FunctionPrototype(real, 'inner_Hvp',
                           [symbols('_data_hvp', real=True), symbols('v_', real=True)]
                           + SharedNodes.buffer_symbols(tables) + args)
    body = sharing.prelude('Hvp') if sharing is not None else []

    code_sub_inner_Hvp_blocks = []
    count = 0
    for eqn_name, var, jb, addr_by_ele in sym_blocks:
        rhs = jb.SpDeriExpr
        if sharing is not None and (eqn_name, var) in sharing.reduced_Hvp:
            reduced = sharing.reduced_Hvp[(eqn_name, var)]
            stmts, temps = [], sharing.locals_Hvp[(eqn_name, var)]
            names = SharedNodes.kernel_names(reduced, temps)
            SymbolsInDeri = [symbols(nm, real=True) for nm in names]
            call_args = [sharing.ref(nm, tables) for nm in names]
        else:
            SymbolsInDeri_ = extract_expr_symbols(rhs)
            SymbolsInDeri = [symbols(arg.name, real=True) for arg in SymbolsInDeri_]
            call_args = SymbolsInDeri
            stmts, (rhs_reduced,) = intermediate_statements(
                [rhs], reserved=[s.name for s in SymbolsInDeri])
            temps, reduced = cse_statements(rhs_reduced) if cse else ([], rhs_reduced)
        body.append(Assignment(iVar('_data_hvp', internal_use=True)[addr_by_ele],
                               FunctionCall(f'inner_Hvp{int(count)}', call_args)))
        fp1 = FunctionPrototype(real, f'inner_Hvp{int(count)}', SymbolsInDeri)
        body1 = [*print_definitions(stmts, cse), *temps, Return(reduced)]
        fd1 = FunctionDefinition.from_FunctionPrototype(fp1, body1)
        code_sub_inner_Hvp_blocks.append(pycode(fd1, fully_qualified_modules=False))
        count += 1
    body.append(Return(iVar('_data_hvp', internal_use=True)))
    fd = FunctionDefinition.from_FunctionPrototype(fp, body)
    return {'code_inner_Hvp': pycode(fd, fully_qualified_modules=False),
            'code_sub_inner_Hvp': code_sub_inner_Hvp_blocks,
            'hvp_buffers': tables,
            'chunked': False}


def _emit_chunked_inner_Hvp(sym_blocks, var_addr, PARAM, nstep, tables, sharing, cse):
    lim_items, lim_chars = get_chunk_limits()
    var_slices = build_var_slice_map(var_addr, nstep)
    vec_names = _state_vec_names(nstep)
    dyn_names = _dynamic_param_names(PARAM)
    scalar_params = _scalar_static_param_names(PARAM)
    non_1d_params = _non_1d_param_names(PARAM)
    vec_set = set(vec_names)
    buf_set = {t.buffer for t in tables}
    local_set = {'_data_hvp', 'v_'} | set(dyn_names)

    raw_exprs = [
        (sharing.reduced_Hvp[(eqn_name, var)]
         if (sharing is not None and (eqn_name, var) in sharing.reduced_Hvp)
         else jb.SpDeriExpr)
        for eqn_name, var, jb, _ in sym_blocks
    ]
    hoisted_stmts = []
    if cse and sharing is not None:
        hoisted_stmts, raw_exprs = hoist_large_shared_subexprs(raw_exprs)

    items = [
        (addr_by_ele, expr, True)
        for (_, _, _, addr_by_ele), expr in zip(sym_blocks, raw_exprs)
    ]
    chunks = split_by_budget(
        items, lim_items, lim_chars,
        len_fn=lambda it: len(str(it[1])) + 30,
    )

    body = []
    for t in tables:
        body.append(_node_table_call_in_chunked(t, var_slices, set(dyn_names)))

    pre_srcs, pre_calls, scalar_hoisted = emit_shared_prepass_functions(
        '_sz_Hvp_shared', hoisted_stmts, var_slices, tables=tables,
        cse=cse, scalar_params=scalar_params, non_1d_params=non_1d_params,
    )
    _emit_prepass_calls_into_body(body, pre_calls, vec_set, buf_set, local_set)

    code_sub_inner_Hvp_blocks = list(pre_srcs)
    for ci, ch in enumerate(chunks):
        fn_name = f'_sz_Hvp_chunk_{ci}'
        src, call_arg_names, scalar_args = emit_chunk_function(
            fn_name, '_data_hvp', ch, var_slices, tables=tables,
            cse=cse, shared_intermediates=(sharing is not None),
            doc=f'Hvp chunk {ci} ({len(ch)} blocks)',
            scalar_params=scalar_params,
            scalar_locals=scalar_hoisted,
            non_1d_params=non_1d_params,
        )
        code_sub_inner_Hvp_blocks.append(src)
        call_exprs = [_chunk_call_arg_expr(nm, vec_set, buf_set, local_set, scalar_args)
                      for nm in call_arg_names]
        body.append(FunctionCall(fn_name, call_exprs))

    proto_args = ([symbols('_data_hvp', real=True), symbols('v_', real=True)]
                  + [symbols(v, real=True) for v in vec_names]
                  + [symbols('p_', real=True)]
                  + SharedNodes.buffer_symbols(tables)
                  + [symbols(nm, real=True) for nm in dyn_names])
    body.append(Return(iVar('_data_hvp', internal_use=True)))
    fp = FunctionPrototype(real, 'inner_Hvp', proto_args)
    fd = FunctionDefinition.from_FunctionPrototype(fp, body)
    return {'code_inner_Hvp': pycode(fd, fully_qualified_modules=False),
            'code_sub_inner_Hvp': code_sub_inner_Hvp_blocks,
            'hvp_buffers': tables,
            'chunked': True}


def _classify_jac_block(jb, PARAM):
    """Resolve a JacBlock into its effective codegen kind using ``jb.block_spec``
    (with defense-in-depth for legacy triggerable matrix Para blocks)."""
    spec = getattr(jb, 'block_spec', None)
    if isinstance(spec, KernelBlockSpec):
        return BlockKind.KERNEL, spec.kernel_block
    if isinstance(spec, LoopBlockSpec):
        return BlockKind.LOOP_KERNEL, spec.loop_eqn_diff
    if isinstance(spec, MutableMatrixBlockSpec):
        return BlockKind.MUTABLE_MATRIX, None
    # Legacy fallback if a test hand-constructed JacBlock without setting block_spec
    if jb.DeriType == 'matrix':
        if hasattr(jb, '_kernel_block'):
            return BlockKind.KERNEL, jb._kernel_block
        if hasattr(jb, '_loop_eqn_diff'):
            return BlockKind.LOOP_KERNEL, jb._loop_eqn_diff
        if jb.is_mutable_matrix:
            return BlockKind.MUTABLE_MATRIX, None
        # Check triggerable matrix Para (e.g. dense triggerable A in test_intermediate.py)
        if isinstance(jb.DeriExpr, Para) and jb.DeriExpr.name in PARAM:
            if getattr(PARAM[jb.DeriExpr.name], 'triggerable', False):
                return BlockKind.SYMBOLIC, None
        elif isinstance(-jb.DeriExpr, Para) and (-jb.DeriExpr).name in PARAM:
            if getattr(PARAM[(-jb.DeriExpr).name], 'triggerable', False):
                return BlockKind.SYMBOLIC, None
        return BlockKind.CONSTANT, None
    if jb.IsDeriNumber:
        return BlockKind.CONSTANT, None
    return BlockKind.SYMBOLIC, None


def print_inner_J(var_addr: Address,
                  PARAM: Dict[str, ParamBase],
                  jac: Jac,
                  nstep: int = 0,
                  source_map=None,
                  cse=True,
                  sharing: SharedNodes | None = None,
                  allow_chunking: bool = False):
    """Print the ``inner_J`` dispatcher and its kernels (or budget-bounded
    chunks when ``allow_chunking=True`` and the symbolic block budget is
    exceeded)."""
    source_map = source_map or {}
    _, var_list = print_var(var_addr, nstep)
    _, param_list = print_param(PARAM, include_sparse_in_list=False)
    args = [symbols(var.name, real=True) for var in var_list + param_list]
    tables = sharing.j_tables if sharing is not None else []

    mutable_matrix_blocks = []
    mut_mat_block_funcs = []
    mut_mat_mappings = {}
    constant_slices = []
    sym_blocks = []  # [(eqn_name, var, jb, addr_slice)]

    addr_by_ele_0 = 0
    for eqn_name, jbs_row in jac.blocks_sorted.items():
        for var, jb in jbs_row.items():
            addr_by_ele = slice(addr_by_ele_0, addr_by_ele_0 + jb.SpEleSize)
            kind, payload = _classify_jac_block(jb, PARAM)

            if kind is BlockKind.KERNEL:
                kd = payload
                mutable_matrix_blocks.append({
                    'addr_slice': addr_by_ele,
                    'mode': 'kernel',
                    'block_idx': len(mutable_matrix_blocks),
                    'kernel': kd.kernel,
                    'kernel_name': kd.kernel_name,
                    'kernel_symbols': list(kd.SYMBOLS),
                    'index': kd.index,
                    'nnz': int(jb.SpEleSize),
                    'perm': kd.perm,
                })
            elif kind is BlockKind.LOOP_KERNEL:
                ed = payload
                block_idx = len(mutable_matrix_blocks)
                kernel_fn_name = f'_sz_loop_jac_kernel_{block_idx}'
                for helper_src in getattr(ed, 'helper_sources', []):
                    if helper_src not in mut_mat_block_funcs:
                        mut_mat_block_funcs.append(helper_src)
                block_source = ed.kernel_source.replace(
                    ed._kernel_func_name, kernel_fn_name
                )
                _doc = f"d({eqn_name})/d({var.name}){format_source(source_map.get(eqn_name))}"
                mut_mat_block_funcs.append(with_docstring(block_source, _doc))

                row_key = f'_sz_loop_jac_row_{block_idx}'
                col_key = f'_sz_loop_jac_col_{block_idx}'
                mut_mat_mappings[row_key] = jb.CooRow.astype(np.int64)
                mut_mat_mappings[col_key] = jb.CooCol.astype(np.int64)
                pos_keys = [f'_sz_loop_jac_pos_{block_idx}_{n}'
                            for n in range(len(ed.point_pos_arrays))]
                if pos_keys and not (np.array_equal(jb.CooRow, ed._sparsity_row)
                                     and np.array_equal(jb.CooCol, ed._sparsity_col)):
                    raise RuntimeError(
                        f"The Jacobian block d({eqn_name})/d({var.name}) has another "
                        f"pattern than the one its LoopEqn kernel was built for")
                for key, pos in zip(pos_keys, ed.point_pos_arrays):
                    mut_mat_mappings[key] = pos

                mutable_matrix_blocks.append({
                    'addr_slice': addr_by_ele,
                    'mode': 'loop_eqn',
                    'block_idx': block_idx,
                    'kernel_fn_name': kernel_fn_name,
                    'kernel_symbols': sorted(ed.SYMBOLS.keys()),
                    'row_key': row_key,
                    'col_key': col_key,
                    'walker_args': list(ed.walker_arg_names),
                    'pos_keys': pos_keys,
                    'hoisted': dict(ed.hoisted),
                    'row_col_args': [key for key in (row_key, col_key)
                                     if not numba_freezes(mut_mat_mappings[key])],
                    'pos_args': [key for key in pos_keys
                                 if not numba_freezes(mut_mat_mappings[key])],
                })
            elif kind is BlockKind.MUTABLE_MATRIX:
                block_idx = len(mutable_matrix_blocks)
                eqn_size = jb.EqnAddr.stop - jb.EqnAddr.start
                mapping = analyze_mutable_mat_expr(
                    jb.SpDeriExpr, jb.CooRow, jb.CooCol, PARAM, eqn_size)
                if mapping.has_fallback:
                    _emit_l2_fallback_warnings(eqn_name, var.name, mapping.fallback_pieces)
                block_info = {
                    'addr_slice': addr_by_ele,
                    'expr': jb.SpDeriExpr,
                    'coo_row': jb.CooRow,
                    'coo_col': jb.CooCol,
                    'block_idx': block_idx,
                    'mapping': mapping,
                    'mode': 'vectorized' if not mapping.has_fallback else 'fallback',
                }
                if not mapping.has_fallback:
                    fn_name = f'_mut_block_{block_idx}'
                    diag_arg_names = [f'_sz_mb_{block_idx}_u{ti}'
                                      for ti in range(len(mapping.diag_terms))]
                    rs_arg_names = [f'_sz_mb_{block_idx}_rsv{ti}'
                                    for ti in range(len(mapping.row_scale_terms))]
                    cs_arg_names = [f'_sz_mb_{block_idx}_csv{ti}'
                                    for ti in range(len(mapping.col_scale_terms))]
                    bs_u_arg_names = [f'_sz_mb_{block_idx}_bsu{ti}'
                                      for ti in range(len(mapping.biscale_terms))]
                    bs_v_arg_names = [f'_sz_mb_{block_idx}_bsv{ti}'
                                      for ti in range(len(mapping.biscale_terms))]
                    block_info.update({
                        'fn_name': fn_name,
                        'diag_arg_names': diag_arg_names,
                        'rs_arg_names': rs_arg_names,
                        'cs_arg_names': cs_arg_names,
                        'bs_u_arg_names': bs_u_arg_names,
                        'bs_v_arg_names': bs_v_arg_names,
                    })
                    mut_mat_block_funcs.append(generate_block_function_code(
                        fn_name, mapping,
                        diag_arg_names, rs_arg_names, cs_arg_names,
                        bs_u_arg_names, bs_v_arg_names))
                    for ti, t in enumerate(mapping.diag_terms):
                        mut_mat_mappings[f'_sz_mb_{block_idx}_diag_out_{ti}'] = t['out_pos']
                        mut_mat_mappings[f'_sz_mb_{block_idx}_diag_src_{ti}'] = t['src_idx']
                    for ti, t in enumerate(mapping.row_scale_terms):
                        mut_mat_mappings[f'_sz_mb_{block_idx}_rs_out_{ti}'] = t['out_pos']
                        mut_mat_mappings[f'_sz_mb_{block_idx}_rs_src_{ti}'] = t['src']
                        mut_mat_mappings[f'_sz_mb_{block_idx}_rs_dat_{ti}'] = t['mat_data']
                    for ti, t in enumerate(mapping.col_scale_terms):
                        mut_mat_mappings[f'_sz_mb_{block_idx}_cs_out_{ti}'] = t['out_pos']
                        mut_mat_mappings[f'_sz_mb_{block_idx}_cs_src_{ti}'] = t['src']
                        mut_mat_mappings[f'_sz_mb_{block_idx}_cs_dat_{ti}'] = t['mat_data']
                    for ti, t in enumerate(mapping.biscale_terms):
                        mut_mat_mappings[f'_sz_mb_{block_idx}_bs_out_{ti}'] = t['out_pos']
                        mut_mat_mappings[f'_sz_mb_{block_idx}_bs_row_{ti}'] = t['src_row']
                        mut_mat_mappings[f'_sz_mb_{block_idx}_bs_col_{ti}'] = t['src_col']
                        mut_mat_mappings[f'_sz_mb_{block_idx}_bs_dat_{ti}'] = t['mat_data']
                mutable_matrix_blocks.append(block_info)
            elif kind is BlockKind.CONSTANT:
                constant_slices.append((int(addr_by_ele.start), int(addr_by_ele.stop)))
            else:
                sym_blocks.append((eqn_name, var, jb, addr_by_ele))

            addr_by_ele_0 += jb.SpEleSize

    loop_blocks = [mb for mb in mutable_matrix_blocks if mb.get('mode') == 'loop_eqn']
    extra_names = []
    for mb in loop_blocks:
        for nm in list(mb['row_col_args']) + list(mb['walker_args']) + list(mb['pos_args']):
            if nm not in extra_names:
                extra_names.append(nm)

    # Decide whether to emit chunked J kernels
    lim_items, lim_chars = get_chunk_limits()
    use_chunked = False
    if allow_chunking and len(sym_blocks) > 1:
        # Fast char estimate without running full CSE twice
        if len(sym_blocks) > lim_items:
            use_chunked = True
        else:
            est_chars = 0
            for eqn_name, var, jb, _ in sym_blocks:
                expr = (sharing.reduced_J[(eqn_name, var)]
                        if (sharing is not None and (eqn_name, var) in sharing.reduced_J)
                        else jb.SpDeriExpr)
                est_chars += len(str(expr)) + 30
                if est_chars > lim_chars:
                    use_chunked = True
                    break
    if allow_chunking and any(getattr(t, 'is_chunked', False) for t in tables):
        use_chunked = True

    if use_chunked:
        return _emit_chunked_inner_J(
            sym_blocks, loop_blocks, extra_names, var_addr, PARAM, nstep,
            tables, sharing, cse, mutable_matrix_blocks, mut_mat_block_funcs,
            mut_mat_mappings, constant_slices,
        )

    # Classic small-model path: one inner_J{k} per symbolic block
    body = []
    code_sub_inner_J_blocks = []
    no_njit_indices = set()
    count = 0
    for eqn_name, var, jb, addr_by_ele in sym_blocks:
        rhs = jb.SpDeriExpr
        if sharing is not None and (eqn_name, var) in sharing.reduced_J:
            reduced = sharing.reduced_J[(eqn_name, var)]
            stmts, temps = [], sharing.locals_J[(eqn_name, var)]
            names = SharedNodes.kernel_names(reduced, temps)
            SymbolsInDeri = [symbols(nm, real=True) for nm in names]
            call_args = [sharing.ref(nm, tables) for nm in names]
        else:
            SymbolsInDeri_ = extract_expr_symbols(rhs)
            SymbolsInDeri = [symbols(arg.name, real=True) for arg in SymbolsInDeri_]
            call_args = SymbolsInDeri
            stmts, (rhs_reduced,) = intermediate_statements(
                [rhs], reserved=[s.name for s in SymbolsInDeri])
            temps, reduced = cse_statements(rhs_reduced) if cse else ([], rhs_reduced)
        body.append(Assignment(iVar('_data_', internal_use=True)[addr_by_ele],
                               FunctionCall(f'inner_J{int(count)}', call_args)))
        fp1 = FunctionPrototype(real, f'inner_J{int(count)}', SymbolsInDeri)
        body1 = [*print_definitions(stmts, cse), *temps, Return(reduced)]
        fd1 = FunctionDefinition.from_FunctionPrototype(fp1, body1)
        _doc = f"d({eqn_name})/d({var.name}){format_source(source_map.get(eqn_name))}"
        code_sub_inner_J_blocks.append(
            with_docstring(pycode(fd1, fully_qualified_modules=False), _doc))
        count += 1

    body.extend(_print_hoisted_vectors(
        {name: spec for mb in loop_blocks for name, spec in mb['hoisted'].items()},
        [a.name for a in args], 'inner_J'))
    for mb in loop_blocks:
        kernel_args = [symbols(nm, real=True) for nm in mb['kernel_symbols']]
        walker_syms = [symbols(nm, real=True) for nm in mb['walker_args']]
        pos_syms = [symbols(nm, real=True) for nm in mb['pos_keys']]
        hoist_syms = [symbols(nm, real=True) for nm in mb['hoisted']]
        row_sym = symbols(mb['row_key'], real=True)
        col_sym = symbols(mb['col_key'], real=True)
        body.append(Assignment(
            iVar('_data_', internal_use=True)[mb['addr_slice']],
            FunctionCall(
                mb['kernel_fn_name'],
                kernel_args + [row_sym, col_sym] + walker_syms + pos_syms + hoist_syms,
            ),
        ))

    fp = FunctionPrototype(real, 'inner_J',
                           [symbols('_data_', real=True)] + SharedNodes.buffer_symbols(tables) + args
                           + [symbols(nm, real=True) for nm in extra_names])
    body[0:0] = sharing.prelude('J') if sharing is not None else []
    body.append(Return(iVar('_data_', internal_use=True)))
    fd = FunctionDefinition.from_FunctionPrototype(fp, body)
    return {'code_inner_J': pycode(fd, fully_qualified_modules=False),
            'inner_J_extra_args': extra_names,
            'inner_J_buffers': tables,
            'code_sub_inner_J': code_sub_inner_J_blocks,
            'no_njit_sub_inner_J': no_njit_indices,
            'mutable_matrix_blocks': mutable_matrix_blocks,
            'mut_mat_block_funcs': mut_mat_block_funcs,
            'mut_mat_mappings': mut_mat_mappings,
            'constant_data_slices': constant_slices,
            'chunked': False}


def _emit_chunked_inner_J(
    sym_blocks, loop_blocks, extra_names, var_addr, PARAM, nstep,
    tables, sharing, cse, mutable_matrix_blocks, mut_mat_block_funcs,
    mut_mat_mappings, constant_slices,
):
    lim_items, lim_chars = get_chunk_limits()
    var_slices = build_var_slice_map(var_addr, nstep)
    vec_names = _state_vec_names(nstep)
    dyn_names = _dynamic_param_names(PARAM)
    vec_set = set(vec_names)
    buf_set = {t.buffer for t in tables}
    local_set = {'_data_'} | set(dyn_names) | set(extra_names)

    # Prepare (addr_slice, expr, is_plain) items using reduced_J when available,
    # hoisting large cross-chunk shared subexpressions BEFORE budget splitting
    # so shared multi-term denominators/sums are computed once, not duplicated.
    raw_exprs = [
        (sharing.reduced_J[(eqn_name, var)]
         if (sharing is not None and (eqn_name, var) in sharing.reduced_J)
         else jb.SpDeriExpr)
        for eqn_name, var, jb, _ in sym_blocks
    ]
    hoisted_stmts = []
    if cse and sharing is not None:
        hoisted_stmts, raw_exprs = hoist_large_shared_subexprs(raw_exprs)

    items = [
        (addr_by_ele, expr, jb.DeriType != 'matrix')
        for (_, _, jb, addr_by_ele), expr in zip(sym_blocks, raw_exprs)
    ]

    chunks = split_by_budget(
        items, lim_items, lim_chars,
        len_fn=lambda it: len(str(it[1])) + 30,
    )

    body = []
    # Fill upstream node tables first
    for t in tables:
        body.append(_node_table_call_in_chunked(t, var_slices, set(dyn_names)))

    scalar_params = _scalar_static_param_names(PARAM)
    non_1d_params = _non_1d_param_names(PARAM)
    pre_srcs, pre_calls, scalar_hoisted = emit_shared_prepass_functions(
        '_sz_J_shared', hoisted_stmts, var_slices, tables=tables,
        cse=cse, scalar_params=scalar_params, non_1d_params=non_1d_params,
    )
    _emit_prepass_calls_into_body(body, pre_calls, vec_set, buf_set, local_set)

    code_sub_inner_J_blocks = list(pre_srcs)
    for ci, ch in enumerate(chunks):
        fn_name = f'_sz_J_chunk_{ci}'
        src, call_arg_names, scalar_args = emit_chunk_function(
            fn_name, '_data_', ch, var_slices, tables=tables,
            cse=cse, shared_intermediates=(sharing is not None),
            doc=f'Jacobian chunk {ci} ({len(ch)} blocks)',
            scalar_params=scalar_params,
            scalar_locals=scalar_hoisted,
            non_1d_params=non_1d_params,
        )
        code_sub_inner_J_blocks.append(src)
        call_exprs = [_chunk_call_arg_expr(nm, vec_set, buf_set, local_set, scalar_args)
                      for nm in call_arg_names]
        body.append(FunctionCall(fn_name, call_exprs))

    # Handle any LoopEqn Jacobian kernels beside chunked symbolic blocks
    if loop_blocks:
        hoisted_all = {name: spec for mb in loop_blocks for name, spec in mb['hoisted'].items()}
        for h_name, (np_func, var_nm) in hoisted_all.items():
            if var_nm in var_slices:
                v_vec, v_sl = var_slices[var_nm]
                arg_expr = iVar(v_vec, internal_use=True)[v_sl]
            elif var_nm in dyn_names:
                arg_expr = symbols(var_nm, real=True)
            else:
                arg_expr = Symbol(f'p_["{var_nm}"]', real=True)
            body.append(Assignment(iVar(h_name, internal_use=True),
                                   FunctionCall(np_func, [arg_expr])))
        for mb in loop_blocks:
            k_args = []
            for nm in mb['kernel_symbols']:
                if nm in var_slices:
                    v_vec, v_sl = var_slices[nm]
                    k_args.append(iVar(v_vec, internal_use=True)[v_sl])
                elif nm in dyn_names:
                    k_args.append(symbols(nm, real=True))
                else:
                    k_args.append(Symbol(f'p_["{nm}"]', real=True))
            walker_syms = [symbols(nm, real=True) for nm in mb['walker_args']]
            pos_syms = [symbols(nm, real=True) for nm in mb['pos_keys']]
            hoist_syms = [symbols(nm, real=True) for nm in mb['hoisted']]
            row_sym = symbols(mb['row_key'], real=True)
            col_sym = symbols(mb['col_key'], real=True)
            body.append(Assignment(
                iVar('_data_', internal_use=True)[mb['addr_slice']],
                FunctionCall(
                    mb['kernel_fn_name'],
                    k_args + [row_sym, col_sym] + walker_syms + pos_syms + hoist_syms,
                ),
            ))

    proto_args = ([symbols('_data_', real=True)]
                  + [symbols(v, real=True) for v in vec_names]
                  + [symbols('p_', real=True)]
                  + SharedNodes.buffer_symbols(tables)
                  + [symbols(nm, real=True) for nm in dyn_names]
                  + [symbols(nm, real=True) for nm in extra_names])
    body.append(Return(iVar('_data_', internal_use=True)))
    fp = FunctionPrototype(real, 'inner_J', proto_args)
    fd = FunctionDefinition.from_FunctionPrototype(fp, body)
    return {'code_inner_J': pycode(fd, fully_qualified_modules=False),
            'inner_J_extra_args': extra_names,
            'inner_J_buffers': tables,
            'code_sub_inner_J': code_sub_inner_J_blocks,
            'no_njit_sub_inner_J': set(),
            'mutable_matrix_blocks': mutable_matrix_blocks,
            'mut_mat_block_funcs': mut_mat_block_funcs,
            'mut_mat_mappings': mut_mat_mappings,
            'constant_data_slices': constant_slices,
            'chunked': True}


def collect_fast_spm_info(precompute_info, PARAM):
    """Build CSR arrays for fast-path ``Mat_Mul`` matrices and return
    ``(spm_dict, spm_extra_args)`` where ``spm_extra_args`` lists the CSR
    component names too large for Numba global freezing."""
    import scipy.sparse as sps

    fast_info, _, _ = _classify_matmul_placeholders(precompute_info, PARAM)
    mat_names = sorted({mat_name for mat_name, _ in fast_info.values()})
    spm = {}
    extra_args = []
    for mname in mat_names:
        val = PARAM[mname].v
        csr = sps.csr_array(val)
        if not csr.has_canonical_format:
            csr.sum_duplicates()
            csr.sort_indices()
        nnz = int(csr.data.size)
        idx_dtype = np.int32 if max(nnz, csr.shape[0], csr.shape[1]) < np.iinfo(np.int32).max else np.int64
        indptr = np.ascontiguousarray(csr.indptr, dtype=idx_dtype)
        indices = np.ascontiguousarray(csr.indices, dtype=idx_dtype)
        data_dtype = np.complex128 if np.iscomplexobj(csr.data) else np.float64
        data = np.ascontiguousarray(csr.data, dtype=data_dtype)
        spm[mname] = (indptr, indices, data)
        ip_nm, ix_nm, dt_nm = _spm_array_names(mname)
        for nm, arr in ((ip_nm, indptr), (ix_nm, indices), (dt_nm, data)):
            if not numba_freezes(arr):
                extra_args.append(nm)
    return spm, extra_args


def print_inner_F(EQNs: Dict[str, Eqn],
                  EqnAddr: Address,
                  var_addr: Address,
                  PARAM: Dict[str, ParamBase],
                  nstep: int = 0,
                  precompute_info=None,
                  walker_args=(),
                  sharing: SharedNodes | None = None,
                  spm_extra_args=()):
    """Print the ``inner_F`` dispatcher (classic non-chunked form)."""
    _, var_list = print_var(var_addr, nstep)
    _, param_list = print_param(PARAM, include_sparse_in_list=False)
    args = [symbols(var.name, real=True) for var in var_list + param_list]

    fast_info, fallback_names, _ = _classify_matmul_placeholders(precompute_info, PARAM)

    fast_path_matvec = []
    fallback_placeholders = []
    if precompute_info:
        seen = set()
        for eqn_info in precompute_info:
            for placeholder, _, _ in eqn_info['matmuls']:
                if placeholder.name in seen:
                    continue
                seen.add(placeholder.name)
                if placeholder.name in fast_info:
                    mat_name, operand_arg = fast_info[placeholder.name]
                    fast_path_matvec.append((placeholder, mat_name, operand_arg))
                elif placeholder.name in fallback_names:
                    fallback_placeholders.append(placeholder)

    for placeholder in fallback_placeholders:
        args.append(symbols(placeholder.name, real=True))

    tables = sharing.f_tables if sharing is not None else []
    fp = FunctionPrototype(real, 'inner_F',
                           [symbols('_F_', real=True)] + SharedNodes.buffer_symbols(tables) + args
                           + [symbols(w, real=True) for w in walker_args]
                           + [symbols(s, real=True) for s in spm_extra_args])
    body = sharing.prelude('F') if sharing is not None else []

    for placeholder, mat_name, operand_arg in fast_path_matvec:
        ip_nm, ix_nm, dt_nm = _spm_array_names(mat_name)
        body.append(Assignment(
            iVar(placeholder.name, internal_use=True),
            FunctionCall(
                'SolCF.csr_matvec',
                [symbols(ip_nm, real=True),
                 symbols(ix_nm, real=True),
                 symbols(dt_nm, real=True),
                 operand_arg])))

    body.extend(_print_hoisted_vectors(
        {name: spec for eqn in EQNs.values() if isinstance(eqn, LoopEqn)
         for name, spec in eqn.hoisted_vectors().items()},
        [a.name for a in args], 'inner_F'))

    body.extend(print_eqn_assignment_with_precompute(EQNs, EqnAddr, precompute_info, sharing=sharing))
    body.append(Return(iVar('_F_', internal_use=True)))
    fd = FunctionDefinition.from_FunctionPrototype(fp, body)
    return pycode(fd, fully_qualified_modules=False)


def print_chunked_F(EQNs: Dict[str, Eqn],
                    EqnAddr: Address,
                    var_addr: Address,
                    PARAM: Dict[str, ParamBase],
                    nstep: int = 0,
                    precompute_info=None,
                    walker_args=(),
                    sharing: SharedNodes | None = None,
                    cse: bool = True,
                    spm_extra_args=()):
    """Emit budget-bounded ``@njit`` chunks for symbolic equations plus a plain
    Python ``inner_F`` dispatcher calling each chunk (and any ``LoopEqn``
    kernels) sequentially."""
    lim_items, lim_chars = get_chunk_limits()
    var_slices = build_var_slice_map(var_addr, nstep)
    vec_names = _state_vec_names(nstep)
    dyn_names = _dynamic_param_names(PARAM)
    tables = sharing.f_tables if sharing is not None else []

    fast_info, fallback_names, _ = _classify_matmul_placeholders(precompute_info, PARAM)
    fast_path_matvec = []
    fallback_placeholders = []
    if precompute_info:
        seen = set()
        for eqn_info in precompute_info:
            for placeholder, _, _ in eqn_info['matmuls']:
                if placeholder.name in seen:
                    continue
                seen.add(placeholder.name)
                if placeholder.name in fast_info:
                    mat_name, operand_arg = fast_info[placeholder.name]
                    fast_path_matvec.append((placeholder, mat_name, operand_arg))
                elif placeholder.name in fallback_names:
                    fallback_placeholders.append(placeholder)

    # Separate symbolic equations from LoopEqn and KernelEqn
    sym_items = []
    sym_eqn_names = []
    loop_eqns = []
    for count, (eqn_name, eqn) in enumerate(EQNs.items()):
        if isinstance(eqn, KernelEqn):
            continue
        addr = EqnAddr[eqn_name]
        if isinstance(eqn, LoopEqn):
            loop_eqns.append((count, eqn_name, eqn, addr))
            continue
        sym_eqn_names.append(eqn_name)
        if eqn.mixed_matrix_vector and precompute_info is not None:
            rhs = precompute_info[count]['new_rhs']
            sym_items.append((addr, rhs, False))
        elif sharing is not None and eqn_name in sharing.reduced_F:
            sym_items.append((addr, sharing.reduced_F[eqn_name], True))
        else:
            sym_items.append((addr, eqn.RHS, True))

    # Hoist large cross-chunk shared subexpressions across plain F equations
    # BEFORE budget splitting so multi-equation shared sums/expressions are
    # evaluated once in a dedicated @njit pre-pass instead of duplicated.
    hoisted_stmts = []
    if cse and sharing is not None and sym_items:
        plain_positions = [idx for idx, (_, _, is_p) in enumerate(sym_items) if is_p]
        if len(plain_positions) >= 2:
            hoisted_stmts, red_plain = hoist_large_shared_subexprs(
                [sym_items[idx][1] for idx in plain_positions]
            )
            if hoisted_stmts:
                for pos, new_e in zip(plain_positions, red_plain):
                    addr_p, _, is_p = sym_items[pos]
                    sym_items[pos] = (addr_p, new_e, is_p)

    indexed_items = list(zip(sym_eqn_names, sym_items))
    chunks_indexed = split_by_budget(
        indexed_items, lim_items, lim_chars,
        len_fn=lambda pair: len(str(pair[1][1])) + 30,
    )
    chunks = [[it for _, it in ch] for ch in chunks_indexed]
    eqn_to_chunk = {
        nm: f'_sz_F_chunk_{ci}'
        for ci, ch in enumerate(chunks_indexed)
        for nm, _ in ch
    }

    body = []
    # Fill node buffers first
    for t in tables:
        body.append(_node_table_call_in_chunked(t, var_slices, set(dyn_names)))

    # If any fast-path Mat_Muls exist, unpack variables they read and compute once
    mm_local_names = {ph.name for ph in fallback_placeholders}
    if fast_path_matvec:
        all_mm_names = mm_local_names | {ph.name for ph, _, _ in fast_path_matvec}
        node_lookup = {nm: t for t in tables for nm in t.slices}
        mm_needed_vars = set()
        mm_needed_nodes = set()
        mm_needed_params = set()
        for _, _, op_arg in fast_path_matvec:
            for s in extract_expr_symbols(op_arg):
                if s.name in all_mm_names or s.name in dyn_names:
                    continue
                if s.name in var_slices:
                    mm_needed_vars.add(s.name)
                elif s.name in node_lookup:
                    mm_needed_nodes.add(s.name)
                else:
                    mm_needed_params.add(s.name)
        for v_nm in sorted(mm_needed_vars):
            v_vec, v_sl = var_slices[v_nm]
            body.append(Assignment(iVar(v_nm), iVar(v_vec, internal_use=True)[v_sl]))
        for n_nm in sorted(mm_needed_nodes):
            body.append(Assignment(Symbol(n_nm, real=True), node_lookup[n_nm].ref(n_nm)))
        for p_nm in sorted(mm_needed_params):
            body.append(Assignment(symbols(p_nm, real=True), Symbol(f'p_["{p_nm}"]', real=True)))
        for placeholder, mat_name, operand_arg in fast_path_matvec:
            ip_nm, ix_nm, dt_nm = _spm_array_names(mat_name)
            body.append(Assignment(
                iVar(placeholder.name, internal_use=True),
                FunctionCall(
                    'SolCF.csr_matvec',
                    [symbols(ip_nm, real=True),
                     symbols(ix_nm, real=True),
                     symbols(dt_nm, real=True),
                     operand_arg])))
            mm_local_names.add(placeholder.name)

    vec_set = set(vec_names)
    buf_set = {t.buffer for t in tables}
    local_set = {'_F_'} | set(dyn_names) | mm_local_names | set(walker_args) | set(spm_extra_args)

    scalar_params = _scalar_static_param_names(PARAM)
    non_1d_params = _non_1d_param_names(PARAM)
    pre_srcs, pre_calls, scalar_hoisted = emit_shared_prepass_functions(
        '_sz_F_shared', hoisted_stmts, var_slices, tables=tables,
        cse=cse, scalar_params=scalar_params, non_1d_params=non_1d_params,
    )
    _emit_prepass_calls_into_body(body, pre_calls, vec_set, buf_set, local_set)

    sub_funcs = list(pre_srcs)
    for ci, ch in enumerate(chunks):
        fn_name = f'_sz_F_chunk_{ci}'
        src, call_arg_names, scalar_args = emit_chunk_function(
            fn_name, '_F_', ch, var_slices, tables=tables,
            cse=cse, shared_intermediates=(sharing is not None),
            doc=f'Residual chunk {ci} ({len(ch)} equations)',
            scalar_params=scalar_params,
            scalar_locals=scalar_hoisted,
            non_1d_params=non_1d_params,
        )
        sub_funcs.append(src)
        call_exprs = [_chunk_call_arg_expr(nm, vec_set, buf_set, local_set, scalar_args)
                      for nm in call_arg_names]
        body.append(FunctionCall(fn_name, call_exprs))

    # Also emit LoopEqn sub-functions and call them from plain-Python inner_F
    if loop_eqns:
        hoisted_all = {name: spec for _, _, eq, _ in loop_eqns for name, spec in eq.hoisted_vectors().items()}
        for h_name, (np_func, var_nm) in hoisted_all.items():
            if var_nm in var_slices:
                v_vec, v_sl = var_slices[var_nm]
                arg_expr = iVar(v_vec, internal_use=True)[v_sl]
            elif var_nm in dyn_names:
                arg_expr = symbols(var_nm, real=True)
            else:
                arg_expr = Symbol(f'p_["{var_nm}"]', real=True)
            body.append(Assignment(iVar(h_name, internal_use=True),
                                   FunctionCall(np_func, [arg_expr])))
        for count, eqn_name, eqn, addr in loop_eqns:
            _doc = f"{eqn_name}{format_source(getattr(eqn, 'source', None))}"
            sub_funcs.append(with_docstring(eqn.print_njit_source(f'inner_F{count}'), _doc))
            call_args = []
            for nm in eqn.njit_arg_names():
                if nm in var_slices:
                    v_vec, v_sl = var_slices[nm]
                    call_args.append(iVar(v_vec, internal_use=True)[v_sl])
                elif nm in dyn_names:
                    call_args.append(symbols(nm, real=True))
                else:
                    call_args.append(Symbol(f'p_["{nm}"]', real=True))
            call_args.extend(symbols(w, real=True) for w in eqn.walker_arg_names())
            call_args.extend(symbols(h, real=True) for h in eqn.hoisted_vectors())
            body.append(Assignment(iVar('_F_', internal_use=True)[addr],
                                   FunctionCall(f'inner_F{count}', call_args)))

    proto_args = ([symbols('_F_', real=True)]
                  + [symbols(v, real=True) for v in vec_names]
                  + [symbols('p_', real=True)]
                  + SharedNodes.buffer_symbols(tables)
                  + [symbols(nm, real=True) for nm in dyn_names]
                  + [symbols(ph.name, real=True) for ph in fallback_placeholders]
                  + [symbols(w, real=True) for w in walker_args]
                  + [symbols(s, real=True) for s in spm_extra_args])
    body.append(Return(iVar('_F_', internal_use=True)))
    fp = FunctionPrototype(real, 'inner_F', proto_args)
    fd = FunctionDefinition.from_FunctionPrototype(fp, body)
    return pycode(fd, fully_qualified_modules=False), sub_funcs, eqn_to_chunk


def print_eqn_assignment_with_precompute(EQNs, EqnAddr, precompute_info, sharing=None):
    eqn_declaration = []
    _F_ = iVar('_F_', internal_use=True)
    if precompute_info is None:
        if sharing is not None:
            raise ValueError("the kernels printed with sharing take the arguments of precompute_info, "
                             "which is missing")
        return print_eqn_assignment(EQNs, EqnAddr, True)
    for count, (eqn_name, eqn_info) in enumerate(zip(EQNs.keys(), precompute_info)):
        eqn_address = EqnAddr[eqn_name]
        eqn = EQNs[eqn_name]
        if isinstance(eqn, KernelEqn):
            continue
        if eqn.mixed_matrix_vector:
            sub_args = [symbols(a.name, real=True) for a in eqn_info['args']]
        elif isinstance(eqn, LoopEqn):
            sub_args = ([eqn.SYMBOLS[nm] for nm in eqn.njit_arg_names()]
                        + [symbols(w, real=True) for w in eqn.walker_arg_names()]
                        + [symbols(h, real=True) for h in eqn.hoisted_vectors()])
        elif sharing is not None:
            sub_args = [sharing.ref(a.name, sharing.f_tables) for a in eqn_info['args']]
        else:
            sub_args = list(eqn.SYMBOLS.values())
        eqn_declaration.append(Assignment(_F_[eqn_address],
                                          FunctionCall(f'inner_F{int(count)}', sub_args)))
    return eqn_declaration


def print_sub_inner_F(EQNs: Dict[str, Eqn], cse=True, sharing: SharedNodes | None = None):
    """Generate ``inner_F0, inner_F1, ...`` sub-functions and ``precompute_info``."""
    code_blocks = []
    precompute_info = []
    mm_cache = {}
    global_mm_counter = [0]
    count = 0
    for eqn_name, eqn in EQNs.items():
        if isinstance(eqn, KernelEqn):
            precompute_info.append({
                'eqn_name': eqn_name,
                'new_rhs': eqn.RHS,
                'matmuls': [],
                'args': [symbols(nm, real=True) for nm in eqn.SYMBOLS],
                'matrix_symbols_removed': set(),
            })
            count += 1
            continue

        if isinstance(eqn, LoopEqn):
            arg_names = eqn.njit_arg_names() + eqn.walker_arg_names() + list(eqn.hoisted_vectors())
            args = [symbols(v, real=True) for v in arg_names]
            _doc = f"{eqn_name}{format_source(getattr(eqn, 'source', None))}"
            code_blocks.append(with_docstring(eqn.print_njit_source(f'inner_F{count}'), _doc))
            precompute_info.append({
                'eqn_name': eqn_name,
                'new_rhs': eqn.RHS,
                'matmuls': [],
                'args': args,
                'matrix_symbols_removed': set(eqn._sparse_csr.keys()),
            })
            count += 1
            continue

        if not eqn.mixed_matrix_vector:
            if sharing is not None:
                reduced = sharing.reduced_F[eqn_name]
                stmts, temps = [], sharing.locals_F[eqn_name]
                args = [symbols(v, real=True) for v in SharedNodes.kernel_names(reduced, temps)]
            else:
                args = [symbols(v, real=True) for v in eqn.SYMBOLS.keys()]
                stmts, (rhs,) = intermediate_statements([eqn.RHS], reserved=eqn.SYMBOLS.keys())
                temps, reduced = cse_statements(rhs) if cse else ([], rhs)
            fp = FunctionPrototype(real, f'inner_F{count}', args)
            body = [*print_definitions(stmts, cse), *temps, Return(reduced)]
            fd = FunctionDefinition.from_FunctionPrototype(fp, body)
            _doc = f"{eqn_name}{format_source(getattr(eqn, 'source', None))}"
            code_blocks.append(with_docstring(pycode(fd, fully_qualified_modules=False), _doc))
            precompute_info.append({
                'eqn_name': eqn_name,
                'new_rhs': eqn.RHS,
                'matmuls': [],
                'args': args,
                'matrix_symbols_removed': set(),
            })
            count += 1
            continue

        new_rhs, matmuls = extract_matmuls(eqn.RHS)
        subs_map = {}
        eqn_matmuls = []
        for placeholder_local, mat_arg, op_arg in matmuls:
            if subs_map:
                if hasattr(mat_arg, 'xreplace'):
                    mat_arg = mat_arg.xreplace(subs_map)
                if hasattr(op_arg, 'xreplace'):
                    op_arg = op_arg.xreplace(subs_map)
            key = (mat_arg, op_arg)
            if key in mm_cache:
                global_placeholder = mm_cache[key]
            else:
                new_name = f'_sz_mm_{global_mm_counter[0]}'
                global_mm_counter[0] += 1
                global_placeholder = iVar(new_name, internal_use=True)
                mm_cache[key] = global_placeholder
            subs_map[placeholder_local] = global_placeholder
            eqn_matmuls.append((global_placeholder, mat_arg, op_arg))
        new_rhs = new_rhs.xreplace(subs_map)

        remaining_names = set()
        for s in new_rhs.free_symbols:
            if hasattr(s, 'name0'):
                remaining_names.add(s.name0)
            else:
                remaining_names.add(getattr(s, 'name', str(s)))

        ordered_args = []
        matrix_symbols_removed = set()
        for name in eqn.SYMBOLS.keys():
            if name in remaining_names:
                ordered_args.append(symbols(name, real=True))
            else:
                matrix_symbols_removed.add(name)
        seen_in_eqn = set()
        for ph, _, _ in eqn_matmuls:
            if ph.name not in seen_in_eqn:
                seen_in_eqn.add(ph.name)
                ordered_args.append(symbols(ph.name, real=True))

        fp = FunctionPrototype(real, f'inner_F{count}', ordered_args)
        temps, reduced = cse_statements(new_rhs) if cse else ([], new_rhs)
        body = [*temps, Return(reduced)]
        fd = FunctionDefinition.from_FunctionPrototype(fp, body)
        _doc = f"{eqn_name}{format_source(getattr(eqn, 'source', None))}"
        code_blocks.append(with_docstring(pycode(fd, fully_qualified_modules=False), _doc))

        precompute_info.append({
            'eqn_name': eqn_name,
            'new_rhs': new_rhs,
            'matmuls': eqn_matmuls,
            'args': ordered_args,
            'matrix_symbols_removed': matrix_symbols_removed,
        })
        count += 1
    return code_blocks, precompute_info


def extract_precompute_info_only(EQNs: Dict[str, Eqn]):
    """Lightweight ``Mat_Mul`` extraction for chunked F (skips building
    per-equation ``inner_F{i}`` functions that chunking replaces)."""
    precompute_info = []
    mm_cache = {}
    global_mm_counter = [0]
    for eqn_name, eqn in EQNs.items():
        if isinstance(eqn, (KernelEqn, LoopEqn)) or not eqn.mixed_matrix_vector:
            precompute_info.append({
                'eqn_name': eqn_name,
                'new_rhs': eqn.RHS,
                'matmuls': [],
                'args': [],
                'matrix_symbols_removed': set(),
            })
            continue
        new_rhs, matmuls = extract_matmuls(eqn.RHS)
        subs_map = {}
        eqn_matmuls = []
        for placeholder_local, mat_arg, op_arg in matmuls:
            if subs_map:
                if hasattr(mat_arg, 'xreplace'):
                    mat_arg = mat_arg.xreplace(subs_map)
                if hasattr(op_arg, 'xreplace'):
                    op_arg = op_arg.xreplace(subs_map)
            key = (mat_arg, op_arg)
            if key in mm_cache:
                global_placeholder = mm_cache[key]
            else:
                new_name = f'_sz_mm_{global_mm_counter[0]}'
                global_mm_counter[0] += 1
                global_placeholder = iVar(new_name, internal_use=True)
                mm_cache[key] = global_placeholder
            subs_map[placeholder_local] = global_placeholder
            eqn_matmuls.append((global_placeholder, mat_arg, op_arg))
        new_rhs = new_rhs.xreplace(subs_map)
        precompute_info.append({
            'eqn_name': eqn_name,
            'new_rhs': new_rhs,
            'matmuls': eqn_matmuls,
            'args': [],
            'matrix_symbols_removed': set(),
        })
    return precompute_info
