from __future__ import annotations

import warnings
from typing import Union, List, Dict, Callable
import builtins
from datetime import datetime

import numpy as np
from sympy.codegen.ast import Assignment, AddAugmentedAssignment
from sympy import pycode, symbols, Function, Symbol, Expr, Number as SymNumber
from sympy.codegen.ast import real, FunctionPrototype, FunctionDefinition, Return, FunctionCall as SymFuncCall, \
    Attribute, Variable
from sympy.utilities.lambdify import _import, _module_present, _get_namespace
from scipy.sparse import sparray, csc_array
from numbers import Number

from Solverz.equation.eqn import Eqn, LoopEqn
from Solverz.equation.kernel_eqn import (KernelEqn, gather as kernel_gather,
                                          output_name as kernel_output, argument_expression)
from Solverz.equation.equations import Equations as SymEquations, FDAE as SymFDAE, DAE as SymDAE, AE as SymAE
from Solverz.equation.jac import JacBlock, Jac
from Solverz.equation.hvp import Hvp
from Solverz.equation.param import TimeSeriesParam, ParamBase
from Solverz.sym_algebra.symbols import *
from Solverz.sym_algebra.functions import *
from Solverz.utilities.address import Address
from Solverz.utilities.type_checker import is_number
from Solverz.num_api.num_eqn import nAE, nFDAE, nDAE
from Solverz.code_printer.python.cse import cse_statements, shared_cse_statements
from Solverz.sym_algebra.intermediate import intermediate_statements, symbol_names


# %%

def FunctionCall(name, args):
    if not isinstance(args, list):
        raise TypeError("args should be a list.")
    for i in range(len(args)):
        if isinstance(args[i], str):
            raise ValueError("""
            The `args` parameter passed to sympy.codegen.ast.FunctionCall should not contain str, which may cause sympy parsing error. 
            For example, the sympy.codegen.ast.FunctionCall parses str E in args to math.e! Please use sympy.Symbol objects instead.
            """)
    return SymFuncCall(name, args)


def parse_p(PARAM: Dict[str, ParamBase]):
    p = dict()
    for param_name, param in PARAM.items():
        if isinstance(param, TimeSeriesParam):
            p.update({param_name: param})
        else:
            p.update({param_name: param.v})
    return p


def parse_trigger_func(PARAM: Dict[str, ParamBase]) -> Dict[str, Callable]:
    func = dict()
    for para_name, param in PARAM.items():
        if param.trigger_fun is not None:
            func.update({para_name + '_trigger_func': param.trigger_fun})

    return func


def eqs_has_explicit_t(eqs: SymEquations) -> bool:
    """Return True if any equation, Intermediate, or parameter in ``eqs``
    references the time symbol ``t`` or declares a triggerable parameter.

    Used to stamp generated ``nDAE`` instances with ``_solverz_has_explicit_t``
    so :class:`Solverz.integrator.Integrator` can skip finite-difference
    ``dF/dt`` probes on provably autonomous systems. ``TimeSeriesParam`` and
    custom callable parameters are checked dynamically on ``dae.p`` at
    integration time (and on every ``_modification_protocol``).
    """
    from Solverz.sym_algebra.intermediate import all_intermediates

    for param in eqs.PARAM.values():
        if getattr(param, 'triggerable', False) or getattr(param, 'trigger_fun', None) is not None:
            return True

    _NON_TIME_SYMS = (iVar, IdxVar, Para, IdxPara, iAliasVar, IdxAliasVar)

    def _is_time_symbol(sym) -> bool:
        return isinstance(sym, Symbol) and not isinstance(sym, _NON_TIME_SYMS) and sym.name == 't'

    def _expr_has_t(expr) -> bool:
        if expr is None or not hasattr(expr, 'free_symbols'):
            return False
        for sym in expr.free_symbols:
            if _is_time_symbol(sym):
                return True
        return False

    for eqn in eqs.EQNs.values():
        if isinstance(eqn, KernelEqn):
            if any(_is_time_symbol(s) for s in eqn.SYMBOLS.values()):
                return True
            continue
        rhs = getattr(eqn, 'body', None) if isinstance(eqn, LoopEqn) else getattr(eqn, 'RHS', None)
        if _expr_has_t(rhs):
            return True
        if rhs is not None and hasattr(rhs, 'atoms'):
            for node in all_intermediates((rhs,)):
                if _expr_has_t(node.expr):
                    return True

    for node in getattr(eqs, '_intermediates', {}).values():
        if _expr_has_t(node.expr):
            return True

    return False


def _print_var_parser(var_name, suffix: str, var_addr_slice):
    y = iVar('y_' + suffix, internal_use=True)
    if suffix == '':
        return Assignment(iVar(var_name + suffix), y[var_addr_slice])
    else:
        return Assignment(iVar(var_name + '_tag_' + suffix), y[var_addr_slice])
    pass


def print_var(var_addr: Address, nstep):
    var_declaration = []
    suffix = [''] + [f'{i}' for i in range(nstep)]
    var_list = []
    for i in suffix:
        for var_name in var_addr.v.keys():
            var_addr_slice = var_addr[var_name]
            var_assign = _print_var_parser(var_name, i, var_addr_slice)
            var_declaration.append(var_assign)
            var_list.append(var_assign.lhs)
    return var_declaration, var_list


def print_param(PARAM: Dict[str, ParamBase],
                output_sparse=False,
                include_sparse_in_list=False):
    """
    output_sparse : whether to print the sparse parameter
    include_sparse_in_list : if True, also add sparse dim=2 params to param_list
        (needed when equations use Mat_Mul, so the sparse matrix is passed to inner functions)
    """
    param_declaration = []
    p = SolDict('p_')
    param_list = []
    for param_name, param in PARAM.items():
        if not param.is_alias:
            if isinstance(param, TimeSeriesParam):
                param_assign = Assignment(Para(param_name),
                                          FunctionCall(f'p_["{param_name}"].get_v_t', [Symbol('t')]))
                param_declaration.append(param_assign)
                param_list.append(param_assign.lhs)
            else:
                if not param.sparse or output_sparse or param.triggerable:
                    param_assign = Assignment(Para(param_name),
                                              p[param_name])
                    param_declaration.append(param_assign)
                    param_list.append(param_assign.lhs)
                elif param.sparse and param.dim == 2:
                    # Load sparse matrix param in wrapper for Mat_Mul (A @ x)
                    param_assign = Assignment(Para(param_name),
                                              p[param_name])
                    param_declaration.append(param_assign)
                    if include_sparse_in_list:
                        param_list.append(param_assign.lhs)

    return param_declaration, param_list


def _print_trigger_func(para_name, trigger_var: List[str]):
    return Assignment(Para(para_name),
                      FunctionCall(para_name + '_trigger_func', [symbols(var) for var in trigger_var]))


def print_trigger(PARAM: Dict[str, ParamBase]):
    trigger_declaration = []
    for name, param in PARAM.items():
        if param.triggerable:
            trigger_declaration.append(_print_trigger_func(name,
                                                           param.trigger_var))
    return trigger_declaration


#: Marks a parameter of a :class:`PyFunctionDefinition` that prints with a
#: ``None`` default, so the generated function may be called without it.
optional = Attribute('optional')


class PyFunctionDefinition(FunctionDefinition):
    """A ``FunctionDefinition`` whose ``optional`` parameters print as
    ``name=None``.

    SymPy's Python printer prints every parameter bare, so a keyword with a
    default cannot be expressed through ``Variable.value``; ``none`` there is
    indistinguishable from "no value". The attribute carries the intent
    instead.
    """

    def _pythoncode(self, printer, **kwargs):
        params = []
        for var in self.parameters:
            s = printer._print(var.symbol)
            if optional in var.attrs:
                s += '=None'
            params.append(s)
        body = '\n'.join(printer._print(stmt) for stmt in self.body)
        return "def {name}({parameters}):\n{body}".format(
            name=printer._print(self.name),
            parameters=', '.join(params),
            body=printer._indent_codestring(body))

    def _numpycode(self, printer, **kwargs):
        return self._pythoncode(printer, **kwargs)


class IfNone(Function):
    """``IfNone(x, default)`` prints ``x if x is not None else default``."""

    def _numpycode(self, printer, **kwargs):
        x = printer._print(self.args[0])
        return f'{x} if {x} is not None else {printer._print(self.args[1])}'

    def _pythoncode(self, printer, **kwargs):
        return self._numpycode(printer, **kwargs)


def extract_expr_symbols(expr) -> List:
    """Return ordered list of unique base variable/parameter/alias symbols
    referenced by ``expr``, matching ``Eqn.obtain_symbols`` without
    constructing a throwaway :class:`Eqn`."""
    temp = {}
    if hasattr(expr, 'free_symbols'):
        for s in expr.free_symbols:
            if isinstance(s, (iVar, Para, idx, iAliasVar)):
                temp[s.name] = s
            elif isinstance(s, (IdxVar, IdxPara, IdxAliasVar)):
                temp[s.name0] = s.symbol0
                temp.update(s.SymInIndex)
    return [temp[k] for k in sorted(temp)]


def print_F_J_prototype(eqs_type: str, func_name: str, nstep=0, out=False):
    """The prototype of ``F_``, ``J_``, or ``J_data_``.

    With ``out=True`` the parameter list ends in ``out=None``, the array the
    residual is written into when the caller supplies one: the in-place form
    of SciML's ``f!(du, u, p, t)``, spelled the way NumPy spells it.
    """
    if func_name not in ['F_', 'J_', 'J_data_']:
        raise ValueError(f"Func name {func_name} not supported!")
    t, y_, p_ = symbols('t y_ p_', real=True)
    if eqs_type == 'DAE' or eqs_type == 'FDAE':
        args = [t, y_, p_]
    elif eqs_type == 'AE':
        args = [y_, p_]
    else:
        raise TypeError(f"Unknown equation type {eqs_type}")
    xtra_args = []

    if eqs_type == 'FDAE' and nstep == 0:
        raise ValueError("nstep of FDAE should be greater than 0!")
    elif eqs_type == 'FDAE' and nstep > 0:
        xtra_args.extend(
            [symbols('y_' + f'{i}', real=True) for i in range(nstep)])
    elif eqs_type != 'FDAE' and nstep > 0:
        raise TypeError(
            f"Only FDAE supports the case where nstep > 0! Not {eqs_type}")
    else:  # eqs_type != 'FDAE' and nstep == 0
        pass

    if out:
        xtra_args.append(Variable(symbols('out', real=True), type=real,
                                  attrs=[optional]))
    fp = FunctionPrototype(real, func_name, args + xtra_args)
    return fp


def residual_buffer(size):
    """The first statement of a generated ``F_``: the caller's ``out`` array
    when there is one, else a fresh zero array of ``size`` entries."""
    return Assignment(iVar('_F_', internal_use=True),
                      IfNone(symbols('out', real=True), zeros(size, )))


def print_Hvp_prototype(eqs_type: str, func_name: str = 'Hvp_', nstep=0):
    t, y_, p_, v_ = symbols('t y_ p_ v_', real=True)
    if eqs_type == 'DAE' or eqs_type == 'FDAE':
        args = [t, y_, p_, v_]
    elif eqs_type == 'AE':
        args = [y_, p_, v_]
    else:
        raise TypeError(f"Unknown equation type {eqs_type}")
    xtra_args = []

    if eqs_type == 'FDAE' and nstep == 0:
        raise ValueError("nstep of FDAE should be greater than 0!")
    elif eqs_type == 'FDAE' and nstep > 0:
        xtra_args.extend(
            [symbols('y_' + f'{i}', real=True) for i in range(nstep)])
    elif eqs_type != 'FDAE' and nstep > 0:
        raise TypeError(
            f"Only FDAE supports the case where nstep > 0! Not {eqs_type}")
    else:  # eqs_type != 'FDAE' and nstep == 0
        pass

    fp = FunctionPrototype(real, func_name, args + xtra_args)
    return fp


def extract_matmuls(expr):
    """Extract Mat_Mul nodes from an expression and replace with placeholders.

    Walks the expression tree, finds all Mat_Mul nodes, and replaces them with
    iVar placeholders (_sz_mm_0, _sz_mm_1, ...). Handles nested Mat_Mul correctly —
    inner Mat_Mul is extracted first, then the outer one uses the placeholder.

    Short-circuit: if the expression contains no Mat_Mul, returns
    ``(expr, [])`` unchanged without tree reconstruction, so non-matrix
    equations are untouched.

    Parameters
    ----------
    expr : sympy.Expr
        Input expression that may contain Mat_Mul nodes.

    Returns
    -------
    new_expr : sympy.Expr
        Expression with Mat_Mul nodes replaced by iVar placeholders.
    matmul_list : list of tuple
        List of (placeholder_iVar, matrix_arg, operand_arg) triples. To
        precompute: ``placeholder = matrix_arg @ operand_arg``.
    """
    # Fast path: no Mat_Mul means no transformation at all — preserves
    # original expression and avoids reconstruction side effects.
    if not (hasattr(expr, 'has') and expr.has(Mat_Mul)):
        return expr, []

    matmul_list = []
    counter = [0]

    def walk(e):
        if isinstance(e, Mat_Mul):
            # Recurse into args first (handle nested Mat_Mul)
            new_args = [walk(a) for a in e.args]
            name = f'_sz_mm_{counter[0]}'
            counter[0] += 1
            placeholder = iVar(name, internal_use=True)
            if len(new_args) == 2:
                matrix_arg = new_args[0]
                operand_arg = new_args[1]
            else:
                # Mat_Mul(A, B, C, ...): fold into A @ (B @ C @ ...)
                matrix_arg = new_args[0]
                operand_arg = Mat_Mul(*new_args[1:])
            matmul_list.append((placeholder, matrix_arg, operand_arg))
            return placeholder
        if hasattr(e, 'args') and len(e.args) > 0 and not e.is_Atom:
            new_args = [walk(a) for a in e.args]
            try:
                return e.func(*new_args)
            except Exception:
                return e
        return e

    new_expr = walk(expr)
    return new_expr, matmul_list


def with_docstring(func_src: str, doc: str) -> str:
    """Insert ``doc`` as a one-line docstring immediately after the
    ``def …:`` line of a rendered function-source string.

    ``func_src`` is the text of a single function whose first ``def``
    line ends with ``:``. ``doc`` is sanitised to one physical line
    (collapsed whitespace, no triple quotes). Returns ``func_src``
    unchanged when ``doc`` is empty. Works uniformly for the AST-rendered
    (pycode) F/J functions and the string-rendered LoopEqn / loop-jac
    kernels because all of them start with a ``def`` line.
    """
    if not doc:
        return func_src
    # Collapse to one line, neutralise embedded triple-quotes, and drop a
    # trailing '"' or '\\' that would otherwise escape/extend the closing
    # triple-quote and produce uncompilable source.
    doc = ' '.join(doc.split()).replace('"""', "'''").rstrip('"\\')
    lines = func_src.split('\n')
    for i, ln in enumerate(lines):
        stripped = ln.lstrip()
        if stripped.startswith('def ') and ln.rstrip().endswith(':'):
            indent = ' ' * (len(ln) - len(stripped) + 4)
            lines.insert(i + 1, f'{indent}"""{doc}"""')
            break
    return '\n'.join(lines)


def print_definitions(stmts, cse=True):
    """The assignments of the intermediate definitions ``stmts``, each
    preceded by the temporaries of its own repeated subexpressions when
    ``cse``, named from ``_sz_cse_0`` again for every statement, so that a
    definition prints the same text in every kernel and in both printers
    and is accumulated in the same order."""
    declaration = []
    for st in stmts:
        temps, rhs = cse_statements(st.rhs) if cse else ([], st.rhs)
        declaration.extend(temps)
        declaration.append(Assignment(st.lhs, rhs))
    return declaration


def kernel_call_statement(name: str, arg_names) -> Assignment:
    """``_sz_out_<name> = <name>(<args>)``: the one call of a kernel per
    dispatcher call, whose output the rows or blocks that read it slice, see
    ``kernel_eqn.py``."""
    return Assignment(iVar(kernel_output(name), internal_use=True),
                      FunctionCall(name, [argument_expression(nm) for nm in arg_names]))


def print_eqn_assignment(EQNs: Dict[str, Eqn],
                         EqnAddr: Address,
                         module_printer=False,
                         cse=True):
    _F_ = iVar('_F_', internal_use=True)
    eqn_declaration = []
    count = 0
    reduced = {}
    locals_ = {}
    called = set()
    if not module_printer:
        # the inline F_ is one function: the definitions every equation
        # needs are printed once, ahead of the first residual assignment;
        # a kernel row holds no expression
        plain = [name for name, eqn in EQNs.items() if not isinstance(eqn, (LoopEqn, KernelEqn))]
        reserved = set().union(*[set(EQNs[name].SYMBOLS) for name in plain]) if plain else set()
        stmts, exprs = intermediate_statements([EQNs[name].RHS for name in plain], reserved=reserved)
        reduced = dict(zip(plain, exprs))
        eqn_declaration.extend(print_definitions(stmts, cse))
        # then the subtrees two or more equations repeat, computed once;
        # the equations of the module's kernels, so a Mat_Mul equation,
        # whose kernel holds placeholders, takes no part: a subtree it
        # shares with a plain equation is computed twice, on both backends
        if cse:
            keys = [name for name in plain if not EQNs[name].mixed_matrix_vector]
            shared, locs, red = shared_cse_statements([reduced[name] for name in keys])
            eqn_declaration.extend(shared)
            reduced.update(zip(keys, red))
            locals_ = dict(zip(keys, locs))
    for eqn_name in EQNs.keys():
        eqn_address = EqnAddr[eqn_name]
        eqn = EQNs[eqn_name]
        if module_printer:
            for var in list(eqn.expr.free_symbols):
                if isinstance(var, IdxSymBasic):
                    if isinstance(var.index, (idx, list)):
                        raise ValueError(
                            f"Numba printer does not accept idx or list index {var.index}")
            _F_ = iVar('_F_', internal_use=True)
            # ``LoopEqn`` with sparse walkers prints its ``inner_F<N>``
            # with the sparse Params EXCLUDED from the signature (their
            # CSR arrays ride in as module-level constants, and the ones
            # Numba would not freeze also as trailing arguments). The call
            # site must match the pruned signature exactly — otherwise
            # the inner function receives a positional csc_array that
            # numba cannot handle. For non-LoopEqn equations and dense
            # LoopEqns, this is a no-op (``njit_arg_names`` falls back
            # to all SYMBOLS).
            if isinstance(eqn, KernelEqn):
                # a kernel row prints nothing in the module form, as in
                # ``print_eqn_assignment_with_precompute``: the shared
                # assembly the wrapper calls writes it, see
                # ``Solverz/code_printer/assembly.py``
                count = count + 1
                continue
            if isinstance(eqn, LoopEqn):
                call_args = ([eqn.SYMBOLS[nm] for nm in eqn.njit_arg_names()]
                             + [symbols(w, real=True) for w in eqn.walker_arg_names()]
                             + [symbols(h, real=True) for h in eqn.hoisted_vectors()])
            else:
                call_args = list(eqn.SYMBOLS.values())
            eqn_declaration.append(Assignment(_F_[eqn_address],
                                              FunctionCall(f'inner_F{int(count)}', call_args)))

            count = count + 1
        else:
            if isinstance(eqn, LoopEqn):
                # ``LoopEqn`` bodies use sympy ``Sum`` over ``Idx`` which
                # the standard ``NumPyPrinter`` cannot translate (raises
                # ``PrintMethodNotImplementedError`` on ``Idx``). Route
                # through a registered custom callable instead — the
                # lambdify modules dict is augmented with
                # ``_sz_loop_<eqn_name>`` → ``eqn.NUM_EQN`` over in
                # ``made_numerical``.
                eqn_declaration.append(Assignment(
                    _F_[eqn_address],
                    FunctionCall(f'_sz_loop_{eqn_name}',
                                 list(eqn.SYMBOLS.values()))
                ))
            elif isinstance(eqn, KernelEqn):
                # the kernel is called once, at the first row that reads
                # it, and every row takes its slice of the output; the
                # name resolves through the namespace of ``made_numerical``
                if eqn.kernel_name not in called:
                    eqn_declaration.append(kernel_call_statement(eqn.kernel_name, eqn.SYMBOLS))
                    called.add(eqn.kernel_name)
                eqn_declaration.append(Assignment(_F_[eqn_address],
                                                  kernel_gather(eqn.kernel_name, eqn.index)))
            else:
                # a fresh supply of temporaries per equation, so that each
                # equation prints the text of its module kernel: the printer
                # orders the terms of a sum by name, and a sum accumulated
                # in another order is another number
                rhs = reduced[eqn_name]
                if eqn_name in locals_:
                    temps = locals_[eqn_name]
                else:
                    temps, rhs = cse_statements(rhs) if cse else ([], rhs)
                eqn_declaration.extend(temps)
                eqn_declaration.append(Assignment(_F_[eqn_address], rhs))
    return eqn_declaration




