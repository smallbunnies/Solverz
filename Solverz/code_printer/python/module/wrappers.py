"""Top-level Python wrappers (``F_``, ``J_``, ``J_data_``, ``Hvp_``) for generated
Solverz numerical modules.

Extracted from ``module_printer.py`` to separate wrapper code generation from
dispatcher/chunk emission and Mat_Mul classification.
"""
from __future__ import annotations

from typing import Dict, List, Sequence

from sympy import Symbol, pycode, symbols
from sympy.codegen.ast import Assignment, FunctionDefinition, Return

from Solverz.code_printer.assembly import F_ASSEMBLY, J_ASSEMBLY
from Solverz.code_printer.python.module.matmul_classifier import (
    MutableMatJacDataModule,
    _classify_matmul_placeholders,
)
from Solverz.code_printer.python.module.nodes import SharedNodes
from Solverz.code_printer.python.utilities import (
    FunctionCall,
    PyFunctionDefinition,
    coo_2_csc_fixed,
    coo_2_csc_hvp,
    print_F_J_prototype,
    print_Hvp_prototype,
    print_param,
    print_trigger,
    print_var,
    residual_buffer,
)
from Solverz.equation.kernel_eqn import argument_expression
from Solverz.equation.param import ParamBase, TimeSeriesParam
from Solverz.sym_algebra.functions import Mat_Mul
from Solverz.sym_algebra.symbols import iVar
from Solverz.utilities.address import Address


def _state_vec_symbols(nstep: int = 0) -> List:
    vecs = [FunctionCall('np.asarray', [symbols('y_', real=True)])]
    for k in range(nstep):
        vecs.append(FunctionCall('np.asarray', [symbols(f'y_{k}', real=True)]))
    return vecs


def _print_chunked_dynamic_params(PARAM: Dict[str, ParamBase]):
    """In chunked mode, only TimeSeriesParam and triggerable params need to be
    evaluated eagerly in the wrapper; plain params are read by ``inner_F`` /
    ``inner_J`` directly from ``p_`` only for chunks that need them."""
    assigns = []
    dyn_names = []
    for name, param in PARAM.items():
        if getattr(param, 'is_alias', False):
            continue
        if isinstance(param, TimeSeriesParam):
            assigns.append(Assignment(
                symbols(name, real=True),
                FunctionCall(f'p_["{name}"].get_v_t', [Symbol('t')]),
            ))
            dyn_names.append(name)
        elif getattr(param, 'triggerable', False):
            assigns.append(Assignment(
                symbols(name, real=True),
                FunctionCall(name + '_trigger_func', [symbols(v) for v in param.trigger_var]),
            ))
            dyn_names.append(name)
    return assigns, dyn_names


def _print_var_subset(var_addr: Address, needed: set, nstep: int = 0):
    """Unpack only the variables in ``needed`` (used by chunked wrappers when
    triggers, kernels, or fallback Mat_Muls read specific named variables)."""
    if not needed:
        return []
    var_assignments, _ = print_var(var_addr, nstep)
    return [a for a in var_assignments if a.lhs.name in needed]


def print_Hvp(eqs_type: str,
              eqn_size: int,
              var_addr: Address,
              PARAM: Dict[str, ParamBase],
              nstep: int = 0,
              buffers=(),
              chunked: bool = False):
    """Print the ``Hvp_`` wrapper."""
    if eqn_size != var_addr.total_size:
        raise ValueError(f"Hvp matrix, with size ({eqn_size}*{var_addr.total_size}), not square")
    fp = print_Hvp_prototype(eqs_type, 'Hvp_', nstep=nstep)
    body = []
    body.extend(SharedNodes.allocations(buffers))
    if chunked:
        trigger_vars = set()
        for param in PARAM.values():
            if getattr(param, 'triggerable', False) and param.trigger_var:
                trigger_vars.update(param.trigger_var)
        body.extend(_print_var_subset(var_addr, trigger_vars, nstep))
        dyn_assigns, dyn_names = _print_chunked_dynamic_params(PARAM)
        body.extend(dyn_assigns)
        args = ([FunctionCall('_data_hvp.copy', []),
                 FunctionCall('np.asarray', [symbols('v_', real=True)])]
                + _state_vec_symbols(nstep)
                + [symbols('p_', real=True)]
                + SharedNodes.buffer_symbols(buffers)
                + [symbols(nm, real=True) for nm in dyn_names])
        body.extend([Assignment(iVar('data_hvp', internal_use=True), FunctionCall('inner_Hvp', args))])
    else:
        var_assignments, var_list = print_var(var_addr, nstep)
        body.extend(var_assignments)
        param_assignments, param_list = print_param(PARAM)
        body.extend(param_assignments)
        body.extend(print_trigger(PARAM))
        args = ([symbols('_data_hvp', real=True), symbols('v_', real=True)]
                + SharedNodes.buffer_symbols(buffers) + var_list + param_list)
        body.extend([Assignment(iVar('data_hvp', internal_use=True), FunctionCall('inner_Hvp', args))])
    body.extend([Return(coo_2_csc_hvp(eqn_size, var_addr.total_size))])
    fd = FunctionDefinition.from_FunctionPrototype(fp, body)
    return pycode(fd, fully_qualified_modules=False)


def _append_mutable_matrix_block_evals(body, mutable_matrix_blocks):
    if not mutable_matrix_blocks:
        return
    for mb in mutable_matrix_blocks:
        if mb.get('mode') == 'vectorized':
            mapping = mb['mapping']
            block_idx = mb['block_idx']
            for arg_name, t in zip(mb['diag_arg_names'], mapping.diag_terms):
                body.append(Assignment(iVar(arg_name, internal_use=True), t['inner_expr']))
            for arg_name, t in zip(mb['rs_arg_names'], mapping.row_scale_terms):
                body.append(Assignment(iVar(arg_name, internal_use=True), t['var_expr']))
            for arg_name, t in zip(mb['cs_arg_names'], mapping.col_scale_terms):
                body.append(Assignment(iVar(arg_name, internal_use=True), t['var_expr']))
            for arg_name, t in zip(mb['bs_u_arg_names'], mapping.biscale_terms):
                body.append(Assignment(iVar(arg_name, internal_use=True), t['u_expr']))
            for arg_name, t in zip(mb['bs_v_arg_names'], mapping.biscale_terms):
                body.append(Assignment(iVar(arg_name, internal_use=True), t['v_expr']))
            call_args = []
            for key in ('diag_arg_names', 'rs_arg_names', 'cs_arg_names',
                        'bs_u_arg_names', 'bs_v_arg_names'):
                for arg_name in mb[key]:
                    call_args.append(symbols(arg_name, real=True))
            for ti in range(len(mapping.diag_terms)):
                call_args.append(symbols(f'_sz_mb_{block_idx}_diag_out_{ti}', real=True))
                call_args.append(symbols(f'_sz_mb_{block_idx}_diag_src_{ti}', real=True))
            for ti in range(len(mapping.row_scale_terms)):
                call_args.append(symbols(f'_sz_mb_{block_idx}_rs_out_{ti}', real=True))
                call_args.append(symbols(f'_sz_mb_{block_idx}_rs_src_{ti}', real=True))
                call_args.append(symbols(f'_sz_mb_{block_idx}_rs_dat_{ti}', real=True))
            for ti in range(len(mapping.col_scale_terms)):
                call_args.append(symbols(f'_sz_mb_{block_idx}_cs_out_{ti}', real=True))
                call_args.append(symbols(f'_sz_mb_{block_idx}_cs_src_{ti}', real=True))
                call_args.append(symbols(f'_sz_mb_{block_idx}_cs_dat_{ti}', real=True))
            for ti in range(len(mapping.biscale_terms)):
                call_args.append(symbols(f'_sz_mb_{block_idx}_bs_out_{ti}', real=True))
                call_args.append(symbols(f'_sz_mb_{block_idx}_bs_row_{ti}', real=True))
                call_args.append(symbols(f'_sz_mb_{block_idx}_bs_col_{ti}', real=True))
                call_args.append(symbols(f'_sz_mb_{block_idx}_bs_dat_{ti}', real=True))
            body.append(Assignment(
                iVar('data', internal_use=True)[mb['addr_slice']],
                FunctionCall(mb['fn_name'], call_args)))
        elif mb.get('mode') in ('loop_eqn', 'kernel'):
            pass
        else:
            body.append(Assignment(
                iVar('data', internal_use=True)[mb['addr_slice']],
                MutableMatJacDataModule(mb['expr'], mb['coo_row'], mb['coo_col'])))


def _build_J_wrapper(
    func_name: str,
    eqs_type: str,
    eqn_size: int,
    var_addr: Address,
    PARAM: Dict[str, ParamBase],
    shape: List[int],
    nstep: int = 0,
    mutable_matrix_blocks=None,
    inner_J_extra_args=(),
    buffers=(),
    kernel_args=(),
    chunked: bool = False,
    return_csc: bool = True,
    copy_data: bool = False,
):
    fp = print_F_J_prototype(eqs_type, func_name, nstep)
    body = []
    body.extend(SharedNodes.allocations(buffers))

    has_wrapper_mb = bool(mutable_matrix_blocks and any(
        mb.get('mode') not in ('loop_eqn', 'kernel') for mb in mutable_matrix_blocks
    ))

    if chunked and not has_wrapper_mb and not kernel_args:
        # Lean chunked wrapper: pass y_ (and y_0..), p_, and any dynamic
        # (TimeSeriesParam / triggerable) values directly to inner_J.
        trigger_vars = set()
        for param in PARAM.values():
            if getattr(param, 'triggerable', False) and param.trigger_var:
                trigger_vars.update(param.trigger_var)
        body.extend(_print_var_subset(var_addr, trigger_vars, nstep))
        dyn_assigns, dyn_names = _print_chunked_dynamic_params(PARAM)
        body.extend(dyn_assigns)
        data_init = FunctionCall('_data_.copy', []) if copy_data else symbols('_data_', real=True)
        call_args = ([data_init]
                     + _state_vec_symbols(nstep)
                     + [symbols('p_', real=True)]
                     + SharedNodes.buffer_symbols(buffers)
                     + [symbols(nm, real=True) for nm in dyn_names]
                     + [symbols(nm, real=True) for nm in inner_J_extra_args])
        body.append(Assignment(iVar('data', internal_use=True), FunctionCall('inner_J', call_args)))
    else:
        var_assignments, var_list = print_var(var_addr, nstep)
        body.extend(var_assignments)
        param_assignments, param_list = print_param(PARAM, include_sparse_in_list=False)
        body.extend(param_assignments)
        body.extend(print_trigger(PARAM))
        data_sym = symbols('_data_', real=True)
        if copy_data:
            data_sym = iVar('_sz_data_buf', internal_use=True)
            body.append(Assignment(data_sym, FunctionCall('_data_.copy', [])))
        if kernel_args:
            body.append(FunctionCall(J_ASSEMBLY, [data_sym]
                                     + [argument_expression(nm) for nm in kernel_args]))
        if chunked:
            dyn_names = [
                nm for nm, p_obj in PARAM.items()
                if not getattr(p_obj, 'is_alias', False)
                and (isinstance(p_obj, TimeSeriesParam) or getattr(p_obj, 'triggerable', False))
            ]
            call_args = ([data_sym]
                         + _state_vec_symbols(nstep)
                         + [symbols('p_', real=True)]
                         + SharedNodes.buffer_symbols(buffers)
                         + [symbols(nm, real=True) for nm in dyn_names]
                         + [symbols(nm, real=True) for nm in inner_J_extra_args])
        else:
            call_args = ([data_sym]
                         + SharedNodes.buffer_symbols(buffers)
                         + var_list + param_list
                         + [symbols(nm, real=True) for nm in inner_J_extra_args])
        body.append(Assignment(iVar('data', internal_use=True), FunctionCall('inner_J', call_args)))
        _append_mutable_matrix_block_evals(body, mutable_matrix_blocks)

    if return_csc:
        body.append(Return(coo_2_csc_fixed()))
    else:
        body.append(Return(iVar('data', internal_use=True)))
    fd = FunctionDefinition.from_FunctionPrototype(fp, body)
    return pycode(fd, fully_qualified_modules=False)


def print_J(eqs_type: str,
            eqn_size: int,
            var_addr: Address,
            PARAM: Dict[str, ParamBase],
            shape: List[int],
            nstep: int = 0,
            mutable_matrix_blocks=None,
            inner_J_extra_args=(),
            buffers=(),
            kernel_args=(),
            chunked: bool = False):
    """Print the ``J_`` wrapper returning a canonical CSC Jacobian."""
    return _build_J_wrapper(
        'J_', eqs_type, eqn_size, var_addr, PARAM, shape, nstep=nstep,
        mutable_matrix_blocks=mutable_matrix_blocks,
        inner_J_extra_args=inner_J_extra_args,
        buffers=buffers,
        kernel_args=kernel_args,
        chunked=chunked,
        return_csc=True,
        copy_data=bool(chunked),
    )


def print_J_data(eqs_type: str,
                 eqn_size: int,
                 var_addr: Address,
                 PARAM: Dict[str, ParamBase],
                 shape: List[int],
                 nstep: int = 0,
                 mutable_matrix_blocks=None,
                 inner_J_extra_args=(),
                 buffers=(),
                 kernel_args=(),
                 chunked: bool = False):
    """Print the ``J_data_`` wrapper returning a fresh 1-D COO values array
    aligned with ``setting["row"]`` and ``setting["col"]``."""
    return _build_J_wrapper(
        'J_data_', eqs_type, eqn_size, var_addr, PARAM, shape, nstep=nstep,
        mutable_matrix_blocks=mutable_matrix_blocks,
        inner_J_extra_args=inner_J_extra_args,
        buffers=buffers,
        kernel_args=kernel_args,
        chunked=chunked,
        return_csc=False,
        copy_data=True,
    )


def print_F(eqs_type: str,
            var_addr: Address,
            PARAM: Dict[str, ParamBase],
            nstep: int = 0,
            precompute_info=None,
            walker_args=(),
            buffers=(),
            kernel_args=(),
            spm_extra_args=(),
            chunked: bool = False):
    """Print the ``F_`` wrapper."""
    fp = print_F_J_prototype(eqs_type, 'F_', nstep, out=True)
    body = [residual_buffer(Symbol('_F_size_'))]
    body.extend(SharedNodes.allocations(buffers))

    _, fallback_names, fallback_symbols = _classify_matmul_placeholders(
        precompute_info, PARAM, emit_warnings=True)

    if chunked and not fallback_names and not kernel_args:
        trigger_vars = set()
        for param in PARAM.values():
            if getattr(param, 'triggerable', False) and param.trigger_var:
                trigger_vars.update(param.trigger_var)
        body.extend(_print_var_subset(var_addr, trigger_vars, nstep))
        dyn_assigns, dyn_names = _print_chunked_dynamic_params(PARAM)
        body.extend(dyn_assigns)
        call_args = ([symbols('_F_', real=True)]
                     + _state_vec_symbols(nstep)
                     + [symbols('p_', real=True)]
                     + SharedNodes.buffer_symbols(buffers)
                     + [symbols(nm, real=True) for nm in dyn_names]
                     + [symbols(w, real=True) for w in walker_args]
                     + [symbols(s, real=True) for s in spm_extra_args])
        body.append(Return(FunctionCall('inner_F', call_args)))
        fd = PyFunctionDefinition.from_FunctionPrototype(fp, body)
        return pycode(fd, fully_qualified_modules=False)

    var_assignments, var_list = print_var(var_addr, nstep)
    body.extend(var_assignments)
    param_assignments, param_list = print_param(PARAM, include_sparse_in_list=False)

    param_list_names = set()
    for entry in param_list:
        n = getattr(entry, 'name', None)
        if n is not None:
            param_list_names.add(n)
    filtered_assignments = []
    for assign in param_assignments:
        lhs_name = getattr(assign.lhs, 'name', None)
        if lhs_name and lhs_name in PARAM:
            p_obj = PARAM[lhs_name]
            is_sparse_dim2 = (getattr(p_obj, 'dim', 0) == 2
                              and getattr(p_obj, 'sparse', False))
            if (is_sparse_dim2
                    and lhs_name not in fallback_symbols
                    and lhs_name not in param_list_names):
                continue
        filtered_assignments.append(assign)
    body.extend(filtered_assignments)
    body.extend(print_trigger(PARAM))

    inner_extra_args = []
    if precompute_info:
        seen_placeholders = set()
        for eqn_info in precompute_info:
            for placeholder, matrix_arg, operand_arg in eqn_info['matmuls']:
                if placeholder.name in seen_placeholders:
                    continue
                seen_placeholders.add(placeholder.name)
                if placeholder.name not in fallback_names:
                    continue
                body.append(Assignment(placeholder, Mat_Mul(matrix_arg, operand_arg)))
                inner_extra_args.append(symbols(placeholder.name, real=True))

    if kernel_args:
        body.append(FunctionCall(F_ASSEMBLY, [symbols('_F_', real=True)]
                                 + [argument_expression(nm) for nm in kernel_args]))

    if chunked:
        dyn_names = [
            nm for nm, p_obj in PARAM.items()
            if not getattr(p_obj, 'is_alias', False)
            and (isinstance(p_obj, TimeSeriesParam) or getattr(p_obj, 'triggerable', False))
        ]
        call_args = ([symbols('_F_', real=True)]
                     + _state_vec_symbols(nstep)
                     + [symbols('p_', real=True)]
                     + SharedNodes.buffer_symbols(buffers)
                     + [symbols(nm, real=True) for nm in dyn_names]
                     + inner_extra_args
                     + [symbols(w, real=True) for w in walker_args]
                     + [symbols(s, real=True) for s in spm_extra_args])
    else:
        call_args = ([symbols('_F_', real=True)]
                     + SharedNodes.buffer_symbols(buffers)
                     + var_list + param_list + inner_extra_args
                     + [symbols(w, real=True) for w in walker_args]
                     + [symbols(s, real=True) for s in spm_extra_args])
    body.append(Return(FunctionCall('inner_F', call_args)))
    fd = PyFunctionDefinition.from_FunctionPrototype(fp, body)
    return pycode(fd, fully_qualified_modules=False)
