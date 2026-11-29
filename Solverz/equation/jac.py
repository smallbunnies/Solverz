from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum
import numpy as np
from typing import Any, Dict, Optional, Union, List
import warnings

from scipy.sparse import csc_array

from sympy import Expr, Function, Integer
from Solverz.sym_algebra.symbols import iVar, IdxVar, Para, iAliasVar, IdxAliasVar
from Solverz.utilities.type_checker import is_vector, is_scalar, is_integer, is_number, PyNumber, is_zero
from Solverz.sym_algebra.functions import Diag, Ones


class BlockKind(str, Enum):
    """Typed classification of a :class:`JacBlock` for code generation."""
    CONSTANT = 'constant'
    SYMBOLIC = 'symbolic'
    MUTABLE_MATRIX = 'mutable_matrix'
    LOOP_KERNEL = 'loop_kernel'
    KERNEL = 'kernel'


@dataclass(frozen=True)
class ConstantBlockSpec:
    """Numeric scalar/vector or constant-matrix block baked into ``_data_``."""
    kind: BlockKind = field(default=BlockKind.CONSTANT, init=False)


@dataclass(frozen=True)
class SymbolicBlockSpec:
    """Elementwise symbolic derivative block evaluated per call."""
    kind: BlockKind = field(default=BlockKind.SYMBOLIC, init=False)


@dataclass(frozen=True)
class MutableMatrixBlockSpec:
    """Mutable matrix derivative block (e.g. ``Diag(x) @ A``) evaluated per call."""
    kind: BlockKind = field(default=BlockKind.MUTABLE_MATRIX, init=False)


@dataclass(frozen=True)
class LoopBlockSpec:
    """Phase J3 ``LoopEqn`` sparse Jacobian kernel block."""
    loop_eqn_diff: Any
    kind: BlockKind = field(default=BlockKind.LOOP_KERNEL, init=False)


@dataclass(frozen=True)
class KernelBlockSpec:
    """User-supplied precompiled ``KernelBlock`` Jacobian block."""
    kernel_block: Any
    kind: BlockKind = field(default=BlockKind.KERNEL, init=False)


BlockSpec = Union[
    ConstantBlockSpec,
    SymbolicBlockSpec,
    MutableMatrixBlockSpec,
    LoopBlockSpec,
    KernelBlockSpec,
]


def is_constant_matrix_deri(deri_expr: Expr, PARAM=None) -> bool:
    """Return True iff a matrix-valued ``DeriExpr`` is constant
    between Newton iterations.

    A Jacobian block is constant if its symbolic expression does NOT
    depend on any state variable (``iVar`` / ``IdxVar`` / ``iAliasVar``
    / ``IdxAliasVar``) AND does NOT contain any ``TimeSeriesParam``
    factor. When this is the case the block's data can be computed
    once at module-build time, baked into ``setting["data"]``, and
    loaded as ``_data_`` at runtime — no per-iteration re-evaluation
    needed. Both ``inner_J`` and the ``J_`` wrapper become trivial
    for such blocks.

    Recognised constant cases:

    1. Bare ``Para`` or ``-Para``  — the original predicate, e.g. the
       direct ``∂(A @ x) / ∂x = A`` block.
    2. Any sympy arithmetic over ``Para``s — e.g. ``V_in - V_out`` from
       a ``LoopEqn`` mass-continuity body, where ``V_in`` and ``V_out``
       are 2-D incidence Params.
    3. Pure constants — e.g. ``_LoopJacEye(n)`` (the LoopEqn identity
       primitive) which has no free symbols at all. Its value is the
       fixed ``np.eye(n)`` matrix.

    Anything that has at least one ``iVar`` / ``IdxVar`` /
    ``iAliasVar`` / ``IdxAliasVar`` in its free symbols is treated as
    mutable. ``iAliasVar`` (FDAE time-step alias) is included because
    although it is constant *within* a single Newton solve, it changes
    between time steps and the Jacobian must be re-evaluated.

    ``TimeSeriesParam`` handling
    ---------------------------
    A ``TimeSeriesParam`` is a runtime-mutable Param whose value comes
    from ``p["name"].get_v_t(t)`` at each F/J evaluation. Its symbolic
    form is a bare ``Para`` (it inherits from ``Param``), so checking
    free-symbol *types* alone would erroneously classify any DeriExpr
    that mixes a plain ``Para`` with a ``TimeSeriesParam``-multiplied
    factor as constant. The Jacobian would then be **baked at module
    build time** with the TimeSeriesParam evaluated at its default
    profile (typically zero) and **never updated at runtime**. F
    would correctly reflect the time-varying parameter via
    ``get_v_t(t)``; J would silently stay frozen — a dangerous
    correctness regression that masks fault Jacobians on any
    short-circuit / leak / step-change simulation. To prevent this,
    pass the ``PARAM`` dict and the predicate walks
    ``deri_expr.free_symbols`` to flag any ``Para`` whose corresponding
    entry in ``PARAM`` is a ``TimeSeriesParam``. Callers that do not
    have PARAM available may omit it; the function is then permissive
    on TimeSeriesParam (preserves the old behaviour for code paths
    that never multiply Vars by TimeSeriesParam factors).
    """
    from Solverz.equation.param import TimeSeriesParam

    if isinstance(deri_expr, Para):
        if PARAM is not None:
            p = PARAM.get(deri_expr.name)
            if isinstance(p, TimeSeriesParam):
                return False
        return True
    if isinstance(-deri_expr, Para):
        neg = -deri_expr
        if PARAM is not None:
            p = PARAM.get(neg.name)
            if isinstance(p, TimeSeriesParam):
                return False
        return True
    for s in deri_expr.free_symbols:
        if isinstance(s, (iVar, IdxVar, iAliasVar, IdxAliasVar)):
            return False
        if PARAM is not None and isinstance(s, Para):
            p = PARAM.get(s.name)
            if isinstance(p, TimeSeriesParam):
                return False
    return True

SolVar = Union[iVar, IdxVar]


class Jac:

    def __init__(self):
        self.blocks: Dict[str, Dict[SolVar, JacBlock]] = dict()
        self.is_sorted = False
        self.__blocks_sorted: Dict[str, Dict[SolVar, JacBlock]] = dict()
        self.shape = np.array([0, 0], dtype=int)
        self.coordinate0 = np.array([0, 0], dtype=int)  # coordinate of the left upper element

    def add_block(self,
                  eqn_name: str,
                  diff_var: SolVar,
                  jb: JacBlock):
        if eqn_name in self.blocks:
            self.blocks[eqn_name][diff_var] = jb
        else:
            self.blocks[eqn_name] = dict()
            self.blocks[eqn_name][diff_var] = jb
        self.is_sorted = False

    def sort_blocks(self):
        sorted_blocks = dict()
        for eqn_name in sorted(self.blocks):
            dict_var_jb = self.blocks[eqn_name]
            # SolVar cannot be directly used in sorted, so translate it to string first, then recover
            dict_varname_var = {var.__repr__(): var for var in dict_var_jb.keys()}
            sorted_blocks[eqn_name] = {dict_varname_var[varname]: dict_var_jb[dict_varname_var[varname]] for varname in
                                       sorted(dict_varname_var)}
        self.__blocks_sorted = sorted_blocks
        self.is_sorted = True

    @property
    def blocks_sorted(self) -> Dict[str, Dict[SolVar, JacBlock]]:
        if self.is_sorted:
            return self.__blocks_sorted
        else:
            self.sort_blocks()
            return self.__blocks_sorted

    @property
    def JacEleNum(self) -> int:
        num = 0
        for jbs_row in self.blocks.values():
            for jb in jbs_row.values():
                if jb.DeriType == 'matrix':
                    # raise NotImplementedError("Matrix derivative type not supported!")
                    num += jb.SpEleSize
                else:
                    num += jb.SpEleSize
        return num

    def parse_row_col_data(self):
        """
        Parse the row, col and data for sparse coo-jac construction.
        """
        if not self.is_sorted:
            self.sort_blocks()
        row = np.zeros(self.JacEleNum, dtype=int)
        col = np.zeros(self.JacEleNum, dtype=int)
        data = np.zeros(self.JacEleNum, dtype=float)
        addr_by_ele_0 = 0
        for eqn_name, jbs_row in self.blocks_sorted.items():
            for var, jb in jbs_row.items():
                addr_by_ele = slice(addr_by_ele_0, addr_by_ele_0 + jb.SpEleSize)
                row[addr_by_ele] = jb.SpEqnAddr.copy()
                col[addr_by_ele] = jb.SpVarAddr.copy()
                if jb.IsDeriNumber:
                    data[addr_by_ele] = jb.DeriExpr
                elif jb.DeriType == 'matrix':
                    data[addr_by_ele] = jb.Value0.tocoo().data
                addr_by_ele_0 += jb.SpEleSize
        return row, col, data


class JacBlock:

    def __init__(self,
                 EqnName: str,
                 EqnAddr: slice,
                 DiffVar,
                 DiffVarValue,
                 VarAddr,
                 DeriExpr: Expr,
                 Value0: np.ndarray | PyNumber,
                 PARAM=None,
                 block_spec: Optional[BlockSpec] = None):
        """
        var_addr is the address of the non-indexed variable. Fox example, if the diff_var is x[0], then the
        var_addr is the address of x. JacBlock will parse the address of x[0]

        jac type:
        0. a column vector
        1. a diagonal matrix
        2. a matrix
        """
        if is_zero(DeriExpr):
            raise ValueError(f"We wont allow {DeriExpr} derivative!")

        self.EqnName = EqnName
        self.EqnAddr: slice = EqnAddr
        self.DiffVar: SolVar = DiffVar
        self.DiffVarValue: np.ndarray = DiffVarValue
        self.VarAddr: slice = VarAddr
        self.DeriExpr = DeriExpr
        self.DeriExprBc = Integer(0)  # Derivative broadcast
        self.Value0 = Value0  # the value of derivative
        self.SpEqnAddr: np.ndarray = np.array([])
        self.SpVarAddr: np.ndarray = np.array([])
        self.SpEleSize = 0
        self.SpDeriExpr: Expr = Integer(0)
        # Local COO indices for mutable matrix blocks (used for fancy indexing)
        self.CooRow: np.ndarray = np.array([], dtype=int)
        self.CooCol: np.ndarray = np.array([], dtype=int)
        self.DenEqnAddr: slice = slice(0)
        self.DenVarAddr: slice | int = slice(0)
        self.DenDeriExpr: Expr = Integer(0)

        EqnSize = self.EqnAddr.stop - self.EqnAddr.start

        # find out jac type
        if DiffVarValue.size > 1:
            DiffVarType = 'vector'
        else:
            DiffVarType = 'scalar'

        self.DiffVarType = DiffVarType

        if not isinstance(self.Value0, np.ndarray):
            if isinstance(self.Value0, PyNumber):
                self.Value0 = np.array(self.Value0)
            elif not isinstance(self.Value0, csc_array):
                raise TypeError(f"Derivative value type {type(self.Value0)} not supported!")

        if self.Value0.ndim == 2:
            # Matrix derivative: Value0 is 2D (either csc_array or dense ndarray).
            # Constant case: DeriExpr is a Para (e.g., A or -A from ∂(A@x)/∂x = A)
            # Mutable case: DeriExpr is a general expression (e.g., diag(e)@G + diag(f)@B)
            if not isinstance(self.Value0, csc_array):
                # Convert dense 2D Value0 to csc_array for uniform sparsity handling
                self.Value0 = csc_array(self.Value0)
            DeriType = 'matrix'
        elif is_vector(self.Value0):
            DeriType = 'vector'
        elif is_scalar(self.Value0):
            DeriType = 'scalar'
        else:
            raise TypeError(f"Cant deduce derivative type of value {self.Value0}")

        self.DeriType = DeriType

        # Issue #140: a length-1 Var is classified 'scalar' purely by
        # size (DiffVarValue.size == 1). But when its derivative is a
        # *matrix* — e.g. a single-element LoopEqn whose identity block
        # is the 1x1 ``_LoopJacEye(1)``, or a selection matrix that
        # collapses several rows onto one DOF — the variable participates
        # as a 1-element vector of DOFs, not a value broadcast across
        # rows. The 'scalar'/'matrix' combination has no meaningful
        # broadcast (it previously raised). Reclassify it as 'vector' so
        # the (EqnSize, 1) / 1x1 block flows through the vector/matrix
        # path and a length-1 block behaves identically to the n>=2 case,
        # which already renders. This is consistent everywhere DiffVarType
        # is consumed: ParseSp/ParseDen gain the matrix handling, and Hvp
        # treats every matrix derivative uniformly as not-implemented
        # regardless of length.
        if DiffVarType == 'scalar' and DeriType == 'matrix':
            DiffVarType = 'vector'
            self.DiffVarType = DiffVarType

        # Determine if the matrix derivative depends on variables (mutable) or is constant.
        # Constant: DeriExpr has no Var/IdxVar/iAliasVar/IdxAliasVar in its free symbols
        #           — data never changes between Newton iterations and can be inlined
        #           into _data_ once at module-build time. Recognised cases include
        #           bare Para / -Para, Para arithmetic (e.g. V_in - V_out from a
        #           LoopEqn mass-continuity body), and pure constants like
        #           _LoopJacEye(n) which has no free symbols.
        # Mutable: DeriExpr depends on at least one state variable (e.g. diag(e) @ G
        #          from a Mat_Mul-with-Var Jacobian) — must re-evaluate each step.
        if DeriType == 'matrix':
            # PARAM is threaded in so the predicate can distinguish
            # plain Para (constant) from TimeSeriesParam (must be
            # re-evaluated each step). Without PARAM the predicate is
            # permissive on TimeSeriesParam — callers should always
            # pass PARAM when one is available.
            self.is_mutable_matrix = not is_constant_matrix_deri(
                self.DeriExpr, PARAM=PARAM
            )
        else:
            self.is_mutable_matrix = False

        # broadcast derivative
        if DiffVarType == 'scalar':
            match DeriType:
                case 'scalar':
                    self.DeriExprBc = self.DeriExpr * Ones(EqnSize)
                case 'vector':
                    if self.Value0.size != EqnSize:
                        raise ValueError(f"Vector derivative size {self.Value0.size} != Equation size {EqnSize}")
                    self.DeriExprBc = self.DeriExpr
                case 'matrix':
                    raise TypeError("Matrix derivative of scalar variables not supported!")
                case _:
                    raise TypeError(f"Derivative with value {self.Value0} of scalar variables not supported!")
        elif DiffVarType == 'vector':
            match DeriType:
                case 'scalar':
                    if self.DiffVarValue.size != EqnSize:
                        raise ValueError(f"Vector variable {self.DiffVar} size {self.DiffVarValue.size} != " +
                                         f"Equation size {EqnSize} in scalar derivative case.")
                    self.DeriExprBc = self.DeriExpr * Ones(EqnSize)
                case 'vector':
                    if self.Value0.size != EqnSize:
                        raise ValueError(f"Vector derivative size {self.Value0.size} != Equation size {EqnSize}")
                    if self.DiffVarValue.size != EqnSize:
                        raise ValueError(f"Vector variable {self.DiffVar} size {self.DiffVarValue.size} != " +
                                         f"Equation size {EqnSize} in vector derivative case.")
                    self.DeriExprBc = self.DeriExpr
                case 'matrix':
                    if self.Value0.shape[0] == EqnSize:
                        try:
                            self.Value0 @ DiffVarValue
                        except ValueError:
                            raise ValueError(f"Incompatible matrix derivative size {self.Value0.shape} " +
                                             f"and vector variable size {DiffVarValue.shape}.")
                    self.DeriExprBc = self.DeriExpr
                case _:
                    raise TypeError(f"Derivative with value {self.Value0} of vector variables not supported!")

        # parse sparse jac blocks, the address and expression
        self.ParseSp()
        # parse dense jac blocks, the address and expression
        self.ParseDen()

        # Typed block classification IR for code generation.
        if block_spec is None:
            if self.DeriType == 'matrix':
                block_spec = MutableMatrixBlockSpec() if self.is_mutable_matrix else ConstantBlockSpec()
            elif self.IsDeriNumber:
                block_spec = ConstantBlockSpec()
            else:
                block_spec = SymbolicBlockSpec()
        self.block_spec: BlockSpec = block_spec

        # Backward-compatible duck-typed side-channel attributes kept during
        # transition for printers and tests that check ``hasattr(jb, ...)``.
        if isinstance(block_spec, KernelBlockSpec):
            self._kernel_block = block_spec.kernel_block
        elif isinstance(block_spec, LoopBlockSpec):
            self._loop_eqn_diff = block_spec.loop_eqn_diff

    def __setstate__(self, state):
        """Restore pre-refactor pickled ``JacBlock`` instances without ``block_spec``."""
        self.__dict__.update(state)
        if 'block_spec' not in self.__dict__:
            if '_kernel_block' in self.__dict__:
                self.block_spec = KernelBlockSpec(self._kernel_block)
            elif '_loop_eqn_diff' in self.__dict__:
                self.block_spec = LoopBlockSpec(self._loop_eqn_diff)
            elif getattr(self, 'DeriType', None) == 'matrix':
                self.block_spec = (
                    MutableMatrixBlockSpec()
                    if getattr(self, 'is_mutable_matrix', False)
                    else ConstantBlockSpec()
                )
            elif self.IsDeriNumber:
                self.block_spec = ConstantBlockSpec()
            else:
                self.block_spec = SymbolicBlockSpec()

    @property
    def block_kind(self) -> BlockKind:
        return self.block_spec.kind

    @property
    def IsDeriNumber(self):
        return is_number(self.DeriExpr)

    def ParseSp(self):
        EqnSize = self.EqnAddr.stop - self.EqnAddr.start
        match self.DiffVarType:
            case 'vector':
                match self.DeriType:
                    case 'matrix':
                        row = self.Value0.tocoo().row
                        col = self.Value0.tocoo().col
                        # Store local COO indices for mutable matrix blocks.
                        # These are used for fancy indexing when re-evaluating
                        # the derivative expression at each Newton step.
                        self.CooRow = row
                        self.CooCol = col
                        self.SpEqnAddr = slice2array(self.EqnAddr)[row]
                        if isinstance(self.DiffVar, iVar):
                            self.SpVarAddr = slice2array(self.VarAddr)[col]
                        else:
                            if isinstance(self.DiffVar.index, slice):
                                VarArange = slice2array(self.VarAddr)[self.DiffVar.index][col]
                                self.SpVarAddr = VarArange
                            elif is_integer(self.DiffVar.index):
                                raise TypeError(f"Index of vector variable cannot be integer!")
                            else:
                                raise TypeError(f"Index type {type(self.DiffVar.index)} not supported!")
                        self.SpDeriExpr = self.DeriExprBc
                        self.SpEleSize = len(row)
                    case 'vector' | 'scalar':
                        self.SpEqnAddr = slice2array(self.EqnAddr)
                        if isinstance(self.DiffVar, iVar):
                            self.SpVarAddr = slice2array(self.VarAddr)
                        else:
                            if isinstance(self.DiffVar.index, slice):
                                VarArange = slice2array(self.VarAddr)[self.DiffVar.index]
                                self.SpVarAddr = VarArange
                            elif is_integer(self.DiffVar.index):
                                raise TypeError(f"Index of vector variable cant be integer!")
                            else:
                                raise TypeError(f"Index type {type(self.DiffVar.index)} not supported!")
                        self.SpDeriExpr = self.DeriExprBc
                        self.SpEleSize = self.SpEqnAddr.size
            case 'scalar':
                match self.DeriType:
                    case 'vector' | 'scalar':
                        self.SpEqnAddr = np.arange(self.EqnAddr.start, self.EqnAddr.stop)
                        if isinstance(self.DiffVar, iVar):
                            idx = self.VarAddr.start
                            self.SpVarAddr = np.array(EqnSize * [idx]).reshape((-1,)).astype(int)
                        else:
                            if isinstance(self.DiffVar.index, slice):
                                VarArange = slice2array(self.VarAddr)[self.DiffVar.index]
                                if VarArange.size > 1:
                                    raise ValueError(f"Length of scalar variable {self.DiffVar} > 1!")
                                else:
                                    idx = VarArange[0]
                                    self.SpVarAddr = np.array(EqnSize * [idx]).reshape((-1,)).astype(int)
                            elif is_integer(self.DiffVar.index):
                                idx = slice2array(self.VarAddr)[self.DiffVar.index]
                                self.SpVarAddr = np.array(EqnSize * [idx]).reshape((-1,)).astype(int)
                            else:
                                raise TypeError(f"Index type {type(self.DiffVar.index)} not supported!")
                        self.SpDeriExpr = self.DeriExprBc
                        self.SpEleSize = self.SpEqnAddr.size
        if self.SpEqnAddr.size != self.SpVarAddr.size:
            raise ValueError(f"Incompatible equation size {self.SpEqnAddr.size} of Equation {self.EqnName} " +
                             f"and variable size {self.SpVarAddr.size} of Variable {self.DiffVar}!")

    def ParseDen(self):
        self.DenEqnAddr = self.EqnAddr
        match self.DiffVarType:
            case 'vector':
                match self.DeriType:
                    case 'matrix':
                        if isinstance(self.DiffVar, iVar):
                            self.DenVarAddr = self.VarAddr
                        else:
                            if isinstance(self.DiffVar.index, slice):
                                VarArange = slice2array(self.VarAddr)[self.DiffVar.index]
                                self.DenVarAddr = slice(VarArange[0], VarArange[-1] + 1)
                            elif is_integer(self.DiffVar.index):
                                raise TypeError(f"Index of vector variable cant be integer!")
                            else:
                                raise TypeError(f"Index type {type(self.DiffVar.index)} not supported!")
                        self.DenDeriExpr = self.DeriExprBc
                    case 'vector' | 'scalar':
                        self.DenEqnAddr = self.EqnAddr
                        if isinstance(self.DiffVar, iVar):
                            self.DenVarAddr = self.VarAddr
                        else:
                            if isinstance(self.DiffVar.index, slice):
                                VarArange = slice2array(self.VarAddr)[self.DiffVar.index]
                                self.DenVarAddr = slice(VarArange[0], VarArange[-1] + 1)
                            elif is_integer(self.DiffVar.index):
                                raise TypeError(f"Index of vector variable cant be integer!")
                            else:
                                raise TypeError(f"Index type {type(self.DiffVar.index)} not supported!")
                        self.DenDeriExpr = Diag(self.DeriExprBc)
            case 'scalar':
                match self.DeriType:
                    case 'vector' | 'scalar':
                        self.DenEqnAddr = self.EqnAddr
                        if isinstance(self.DiffVar, iVar):
                            self.DenVarAddr = self.VarAddr.start
                        else:
                            if isinstance(self.DiffVar.index, slice):
                                VarArange = slice2array(self.VarAddr)[self.DiffVar.index]
                                if VarArange.size > 1:
                                    raise ValueError(f"Length of scalar variable {self.DiffVar} > 1!")
                                else:
                                    self.DenVarAddr = VarArange[0]
                            elif is_integer(self.DiffVar.index):
                                idx = int(slice2array(self.VarAddr)[self.DiffVar.index])
                                self.DenVarAddr = idx
                            else:
                                raise TypeError(f"Index type {type(self.DiffVar.index)} not supported!")
                        self.DenDeriExpr = self.DeriExprBc

    def __repr__(self):
        return f"Jacblock with DeriExpr {self.DeriExpr.__repr__()}"


def slice2array(s: slice) -> np.ndarray:
    return np.arange(s.start, s.stop)
