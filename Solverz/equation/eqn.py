from __future__ import annotations

from functools import cached_property
from typing import Callable, Dict, List, Union

import numpy as np
import sympy as sp
from sympy import Derivative, Expr, Function, Symbol, latex, sympify
from sympy import lambdify as splambdify
from sympy.abc import t, x

from Solverz.num_api.module_parser import modules
from Solverz.sym_algebra.functions import Mat_Mul, Slice
from Solverz.sym_algebra.intermediate import all_intermediates, intermediate_statements
from Solverz.sym_algebra.matrix_calculus import MixedEquationDiff
from Solverz.sym_algebra.symbols import IdxAliasVar, IdxPara, IdxVar, Para, iAliasVar, iVar, idx
from Solverz.utilities.type_checker import is_zero
from Solverz.variable.ssymbol import Var, sSym2Sym


class _ConstCallable:
    """Picklable constant evaluator used by ``Eqn.lambdify`` fast path."""
    __slots__ = ('_val',)

    def __init__(self, val):
        self._val = val

    def __call__(self, *args):
        return self._val


class _IdentityCallable:
    """Picklable single-symbol evaluator ``lambda x: x``."""
    __slots__ = ()

    def __call__(self, x):
        return x


class _ScaleCallable:
    """Picklable ``lambda x: c * x`` evaluator."""
    __slots__ = ('_coeff',)

    def __init__(self, coeff):
        self._coeff = coeff

    def __call__(self, x):
        return -x if self._coeff == -1 else self._coeff * x


class Eqn:
    """
    The Equation object
    """
    #: the ``Intermediate`` nodes of the RHS, each once, in dependency order
    intermediates: tuple = ()

    def __init__(self,
                 name: str,
                 eqn):
        if not isinstance(name, str):
            raise ValueError("Equation name must be string!")
        self.name: str = name
        self.LHS = 0
        self.RHS = sympify(sSym2Sym(eqn))
        self.SYMBOLS: Dict[str, Symbol] = self.obtain_symbols()
        self.intermediates = self.obtain_intermediates()

        # if the eqn has Mat_Mul, then label it as mixed-matrix-vector equation
        if self.expr.has(Mat_Mul):
            self.mixed_matrix_vector = True
        else:
            self.mixed_matrix_vector = False
        if self.mixed_matrix_vector and self.intermediates:
            # the matrix calculus walks the tree and cannot see into an atom
            raise NotImplementedError(
                f"Equation {self.name!r} holds Mat_Mul and the intermediate(s) "
                f"{[n.name for n in self.intermediates]}; an Intermediate cannot be used "
                f"in a matrix-vector equation")

        self.derivatives: Dict[str, EqnDiff] = dict()
        # Optional provenance: None, or a dict
        # {'component': str, 'package': str, 'version': str} set by
        # stamp_source(). Read defensively elsewhere via
        # getattr(eqn, 'source', None) so old pickles keep working.
        self.source = None

    @cached_property
    def NUM_EQN(self) -> Callable:
        """Lazily compiled numerical evaluator for ``self.RHS``."""
        return self.lambdify()

    def obtain_symbols(self) -> Dict[str, Symbol]:
        temp_dict = dict()
        for symbol_ in list((self.LHS - self.RHS).free_symbols):
            if isinstance(symbol_, (iVar, Para, idx, iAliasVar)):
                temp_dict[symbol_.name] = symbol_
            elif isinstance(symbol_, (IdxVar, IdxPara, IdxAliasVar)):
                temp_dict[symbol_.name0] = symbol_.symbol0
                temp_dict.update(symbol_.SymInIndex)

        # to sort in lexicographic order
        sorted_dict = {key: temp_dict[key] for key in sorted(temp_dict)}
        return sorted_dict

    def obtain_intermediates(self) -> tuple:
        """The intermediates of the RHS, each once, in dependency order.

        A name is the local variable of the kernel, so it can name neither a
        symbol of the equation nor two definitions.
        """
        nodes = all_intermediates([self.RHS])
        if not nodes:
            return ()
        by_name = {}
        for node in nodes:
            if node.name in by_name:
                raise ValueError(
                    f"Intermediate {node.name!r} is bound to two definitions in equation "
                    f"{self.name!r}: {by_name[node.name].expr} and {node.expr}")
            by_name[node.name] = node
        clash = sorted(set(by_name) & set(self.SYMBOLS))
        if clash:
            raise ValueError(
                f"Intermediate name(s) {clash} in equation {self.name!r} are also names of "
                f"its variables or parameters")
        return tuple(nodes)

    def lambdify(self) -> Callable:
        if not self.intermediates:
            rhs = self.RHS
            if isinstance(rhs, sp.Integer):
                return _ConstCallable(int(rhs))
            if isinstance(rhs, sp.Number):
                return _ConstCallable(float(rhs))
            if len(self.SYMBOLS) == 1:
                only_sym = next(iter(self.SYMBOLS.values()))
                if rhs == only_sym and isinstance(rhs, (iVar, Para, idx, iAliasVar)):
                    return _IdentityCallable()
                if (isinstance(rhs, sp.Mul) and len(rhs.args) == 2
                        and isinstance(rhs.args[0], sp.Number)
                        and rhs.args[1] == only_sym
                        and isinstance(rhs.args[1], (iVar, Para, idx, iAliasVar))):
                    coeff = int(rhs.args[0]) if isinstance(rhs.args[0], sp.Integer) else float(rhs.args[0])
                    return _ScaleCallable(coeff)
            return splambdify(self.SYMBOLS.values(), rhs, modules)
        # Each definition is printed once ahead of the return, through the
        # ``cse`` hook of ``sympy.lambdify``. Without it lambdify binds the
        # name of every Symbol atom of the expression to the atom itself,
        # and the function returns an object array.
        stmts, (reduced,) = intermediate_statements([self.RHS], reserved=self.SYMBOLS.keys())
        pairs = [(st.lhs, st.rhs) for st in stmts]
        return splambdify(self.SYMBOLS.values(), reduced, modules, cse=lambda e: (pairs, e))

    def eval(self, *args: Union[np.ndarray]) -> np.ndarray:
        return self.NUM_EQN(*args)

    def derive_derivative(self):
        """"""
        for symbol_ in sorted(
            self.RHS.free_symbols,
            key=lambda s: (str(getattr(s, 'name', s)), str(s)),
        ):
            # differentiate only to variables
            if isinstance(symbol_, IdxVar):  # if the equation contains Indexed variables
                idx_ = symbol_.index
                if self.mixed_matrix_vector:
                    diff = MixedEquationDiff(self.RHS, symbol_)
                else:
                    diff = self.RHS.diff(symbol_)
                if not is_zero(diff):
                    self.derivatives[symbol_.name] = EqnDiff(name=f'Diff {self.name} w.r.t. {symbol_.name}',
                                                             eqn=diff,
                                                             diff_var=symbol_,
                                                             var_idx=idx_.name if isinstance(idx_, idx) else idx_)
            elif isinstance(symbol_, iVar):
                if self.mixed_matrix_vector:
                    diff = MixedEquationDiff(self.RHS, symbol_)
                else:
                    diff = self.RHS.diff(symbol_)
                if not is_zero(diff):
                    self.derivatives[symbol_.name] = EqnDiff(name=f'Diff {self.name} w.r.t. {symbol_.name}',
                                                             eqn=diff,
                                                             diff_var=symbol_)

    @property
    def expr(self):
        return self.LHS - self.RHS

    def subs(self, *args, **kwargs):
        return self.RHS.subs(*args, **kwargs)

    def __repr__(self):
        # sympy objects' printing prefers __str__() to __repr__()
        return self.LHS.__str__() + r"=" + self.RHS.__str__()

    def _repr_latex_(self):
        """
        So that jupyter notebook can display latex equation of Eqn object.
        :return:
        """
        return r"$\displaystyle %s$" % (latex(self.LHS) + r"=" + latex(self.RHS))


class EqnDiff(Eqn):
    """
    To store the derivatives of equations W.R.T. variables
    """

    def __init__(self, name: str, eqn: Expr, diff_var: Symbol, var_idx=None):
        super().__init__(name, eqn)
        self.diff_var = diff_var
        self.diff_var_name = diff_var.name0 if isinstance(diff_var, IdxVar) else diff_var.name
        self.var_idx = var_idx  # df/dPi[i] then var_idx=i
        self.var_idx_func = None
        if self.var_idx is not None:
            if isinstance(self.var_idx, slice):
                temp = []
                if var_idx.start is not None:
                    temp.append(var_idx.start)
                if var_idx.stop is not None:
                    temp.append(var_idx.stop)
                if var_idx.step is not None:
                    temp.append(var_idx.step)
                self.var_idx_func = Eqn('To evaluate var_idx of variable' + self.diff_var.name, Slice(*temp))
            elif isinstance(self.var_idx, Expr):
                self.var_idx_func = Eqn('To evaluate var_idx of variable' + self.diff_var.name, self.var_idx)
        self.LHS = Derivative(Function('F'), diff_var)
        self.dim = -1
        self.v_type = ''


class Ode(Eqn):
    r"""
    The class for ODE reading

    .. math::

         \frac{\mathrm{d}y}{\mathrm{d}t}=f(t,y)

    where $y$ is the state vector.

    """

    def __init__(self, name: str,
                 f,
                 diff_var: Union[iVar, IdxVar, Var]):
        super().__init__(name, f)
        diff_var = sSym2Sym(diff_var)
        self.diff_var = diff_var
        self.LHS = Derivative(diff_var, t)


# Re-exports preserving all historical ``Solverz.equation.eqn`` import paths.
from Solverz.equation.index_set import (  # noqa: E402, F401
    Idx,
    IndexSet,
    SetIdx,
    Sum,
    _IDX_SET_TAGS,
    _INDEX_SET_TOKEN_COUNTER,
    _desugar_set_idx,
    _lookup_index_set,
    _rewrite_solverz_body,
    _target_first_axis_len,
)
from Solverz.equation.loop_translator import (  # noqa: E402, F401
    _FUNCTION_NUMPY_MAP,
    _HOISTED_FUNCTIONS,
    _NUMBA_FREEZE_LIMIT,
    _csr_point_args,
    _find_sum_sparse_walker,
    _hoisting,
    _translate_loop_body_njit,
    expand_trig_differences,
    numba_freezes,
)
from Solverz.equation.loop_eqn import (  # noqa: E402, F401
    LoopEqn,
    LoopEqnDiff,
    LoopOde,
    _LoopJacBlockCall,
    _LoopJacEye,
    _LoopJacSelectMat,
)
