from __future__ import annotations

import warnings
from numbers import Number
from typing import Union, List, Dict, Tuple, Callable
from copy import copy, deepcopy

import numpy as np
from Solverz.equation.hvp import Hvp
from sympy import Symbol, Integer, Expr, Number as SymNumber
from scipy.sparse import csc_array, coo_array, issparse
# from cvxopt import spmatrix, matrix

from Solverz.equation.eqn import Eqn, Ode, EqnDiff, LoopEqn, LoopEqnDiff
from Solverz.equation.kernel_eqn import KernelEqn, KernelBlockDiff, argument_base
from Solverz.equation.device_block import DeviceBlock, fold_scatter_contribution
from Solverz.equation.param import ParamBase, Param, IdxParam, TimeSeriesParam
from Solverz.sym_algebra.symbols import iVar, idx, IdxVar, Para, iAliasVar
from Solverz.sym_algebra.functions import Slice, Mat_Mul, Diag, SpDiag
from Solverz.sym_algebra.intermediate import Intermediate, all_intermediates
from Solverz.variable.variables import Vars
from Solverz.utilities.address import Address, combine_Address
from Solverz.utilities.type_checker import is_integer
from Solverz.num_api.Array import Array
from Solverz.equation.jac import (
    Jac,
    JacBlock,
    KernelBlockSpec,
    LoopBlockSpec,
    is_constant_matrix_deri,
)
from Solverz.utilities.miscellaneous import rearrange_list


class Equations:

    def __init__(self,
                 eqn: Union[List[Eqn], Eqn],
                 name: str = None,
                 matrix_container='scipy'):
        self.name = name

        self.EQNs: Dict[str, Eqn] = dict()
        self.SYMBOLS: Dict[str, Symbol] = dict()
        self.a = Address()  # equation address
        self.var_address = Address()  # variable address
        self.esize: Dict[str, int] = dict()  # size of each equation
        self.vsize: int = 0  # size of variables
        self.f_list = []
        self.g_list = []
        self.matrix_container = matrix_container
        self.PARAM: Dict[str, ParamBase] = dict()
        self.triggerable_quantity: Dict[str, str] = dict()
        self.jac_element_address = Address()
        self.jac: Jac = Jac()
        self.nstep = 0
        # name -> node, over every equation and every derivative added so far
        self._intermediates: Dict[str, Intermediate] = dict()
        # name -> (kernel, argument names), over every kernel row and
        # kernel block added so far
        self._kernels: Dict[str, Tuple[Callable, Tuple[str, ...]]] = dict()
        # First-class SoA DeviceBlocks (EHN-007b)
        self.device_blocks: Dict[str, DeviceBlock] = dict()
        self._device_block_eqns: Dict[str, Tuple[str, int]] = dict()

        if isinstance(eqn, (Eqn, DeviceBlock)):
            eqn = [eqn]

        for eqn_ in eqn:
            if isinstance(eqn_, DeviceBlock):
                self.add_device_block(eqn_)
            else:
                self.add_eqn(eqn_)

    def __setstate__(self, state):
        """Restore pickled ``Equations`` instances saved before ``_intermediates``, ``_kernels``, or ``device_blocks``."""
        self.__dict__.update(state)
        if '_intermediates' not in self.__dict__:
            self._intermediates = {}
        if '_kernels' not in self.__dict__:
            self._kernels = {}
        if 'device_blocks' not in self.__dict__:
            self.device_blocks = {}
        if '_device_block_eqns' not in self.__dict__:
            self._device_block_eqns = {}

    def add_device_block(self, db: DeviceBlock):
        """Register a first-class SoA :class:`DeviceBlock` without expanding it."""
        if not isinstance(db, DeviceBlock):
            raise TypeError(f"Expected DeviceBlock, got {type(db).__name__}")
        if db.name in self.device_blocks:
            raise ValueError(f"DeviceBlock {db.name!r} already defined!")
        self.device_blocks[db.name] = db

        for e_idx in db.owned_eqn_indices:
            eqn_name = db.eqn_names[e_idx]
            if eqn_name in self.EQNs or eqn_name in self._device_block_eqns:
                raise ValueError(f"Equation {eqn_name} already defined!")
            self._device_block_eqns[eqn_name] = (db.name, e_idx)
            self.a.add(eqn_name, db.n_units)
            self.esize[eqn_name] = db.n_units
            if db.template.ode_mask[e_idx]:
                self.f_list.append(eqn_name)
            else:
                self.g_list.append(eqn_name)

        # Register referenced parent symbols deterministically so param_initializer,
        # is_param_defined, and cross-process cache keys never depend on PYTHONHASHSEED.
        iparam_parents = {parent for parent, _ in db.iparam_bindings.values()}
        for vname in sorted(db.referenced_var_names):
            self.SYMBOLS.setdefault(vname, iVar(vname))
        for pname in sorted(db.referenced_param_names):
            if pname in iparam_parents:
                sym = idx(pname)
                self.SYMBOLS.setdefault(pname, sym)
                self.PARAM.setdefault(pname, IdxParam(pname, None))
            else:
                sym = Para(pname)
                self.SYMBOLS.setdefault(pname, sym)
                self.PARAM.setdefault(pname, Param(pname, None))

    def _eval_all_with_device_blocks(self, t, y: Vars) -> np.ndarray:
        """Evaluate full residual vector in ``self.a`` order when ``device_blocks`` are present."""
        total = int(self.eqn_size)
        F_all = np.zeros(total, dtype=np.float64)
        for eqn_name, eqn in self.EQNs.items():
            args = self.obtain_eqn_args(eqn, y, 0 if t is None else t)
            val = self.eval(eqn_name, *args)
            val = val.toarray() if isinstance(val, csc_array) else val
            F_all[self.a.slice(eqn_name)] = np.asarray(val, dtype=np.float64).reshape(-1)
        for db in self.device_blocks.values():
            db.eval_F_into(t, y, self.PARAM, self.a, F_all)
        return F_all

    def expand_device_blocks(self, y: Vars = None) -> 'Equations':
        """Return a standard symbolic ``Equations`` with all ``DeviceBlock``s expanded.

        Used as a pure-Python/NumPy fallback for backends that do not consume
        ``DeviceBlock`` natively (e.g. standard Numba ``module`` and ``inline``).
        """
        if not self.device_blocks:
            return self

        parent_vars: Dict[str, Any] = {}
        parent_var_lengths: Dict[str, int] = {}
        # Prefer existing canonical SymPy iVar symbols from self.SYMBOLS so
        # folding scatter-add contributions into existing equations never
        # introduces duplicate SymPy symbols with identical names.
        for sname, sym in self.SYMBOLS.items():
            if isinstance(sym, iVar):
                parent_vars[sname] = sym
        if y is not None:
            for vname in y.var_list:
                parent_var_lengths[vname] = int(np.asarray(y[vname]).size)
                if vname not in parent_vars:
                    parent_vars[vname] = iVar(vname)
        elif self.var_address.object_list:
            for vname in self.var_address.object_list:
                sl = self.var_address.slice(vname)
                parent_var_lengths[vname] = int(sl.stop - sl.start)
                if vname not in parent_vars:
                    parent_vars[vname] = iVar(vname)

        expanded_by_db: Dict[str, Dict[str, Eqn]] = {}
        aux_params: Dict[str, ParamBase] = {}
        scatter_by_target: Dict[str, List[Tuple[str, int, np.ndarray, Expr]]] = {}

        for db_name, db in self.device_blocks.items():
            owned, aux_p, scatters = db.expand_to_eqns(
                parent_vars, self.PARAM, parent_var_lengths=parent_var_lengths
            )
            expanded_by_db[db_name] = {eq.name: eq for eq in owned}
            aux_params.update(aux_p)
            for tgt_name, row_idx, rhs_expr in scatters:
                scatter_by_target.setdefault(tgt_name, []).append(
                    (db_name, db.n_units, row_idx, rhs_expr)
                )

        # Assemble equations in exact self.a.object_list order.
        ordered_eqns: List[Eqn] = []
        for eqn_name in self.a.object_list:
            if eqn_name in self.EQNs:
                eq = self.EQNs[eqn_name]
            else:
                db_name, _ = self._device_block_eqns[eqn_name]
                eq = expanded_by_db[db_name][eqn_name]
            ordered_eqns.append(eq)

        # Fold scatter-add contributions into target equations via sparse Mat_Mul.
        if scatter_by_target:
            eqn_map = {eq.name: idx_i for idx_i, eq in enumerate(ordered_eqns)}
            for tgt_name, contribs in scatter_by_target.items():
                if tgt_name not in eqn_map:
                    raise KeyError(
                        f"Scatter-add target equation {tgt_name!r} not found in system equations"
                    )
                pos = eqn_map[tgt_name]
                tgt_len = int(self.esize.get(tgt_name, 0))
                if tgt_len <= 0 and tgt_name in self.a:
                    sl = self.a.slice(tgt_name)
                    tgt_len = int(sl.stop - sl.start)
                if tgt_len <= 0:
                    raise ValueError(
                        f"Cannot determine length of scatter-add target equation {tgt_name!r}; "
                        f"pass y to expand_device_blocks(y) or assign addresses first"
                    )
                cur_eq = ordered_eqns[pos]
                for c_idx, (db_name, n_u, row_idx, rhs_expr) in enumerate(contribs):
                    inc_name = f"_db_inc_{db_name}_{tgt_name}_{c_idx}"
                    cur_eq, extra_p = fold_scatter_contribution(
                        cur_eq, tgt_len, row_idx, rhs_expr, n_u, inc_name
                    )
                    aux_params.update(extra_p)
                ordered_eqns[pos] = cur_eq

        if isinstance(self, FDAE):
            new_eqs: Equations = FDAE(
                ordered_eqns, nstep=self.nstep, name=self.name, matrix_container=self.matrix_container
            )
        elif isinstance(self, DAE):
            new_eqs = DAE(ordered_eqns, name=self.name, matrix_container=self.matrix_container)
        else:
            new_eqs = AE(ordered_eqns, name=self.name, matrix_container=self.matrix_container)

        merged_params: Dict[str, ParamBase] = dict(self.PARAM)
        merged_params.update(aux_params)
        for pname, pobj in list(aux_params.items()):
            if getattr(pobj, 'sparse', False) and getattr(pobj, 'dim', 1) == 2:
                merged_params[pname + '_data'] = Param(pname + '_data', pobj.v.data)
                merged_params[pname + '_indices'] = Param(pname + '_indices', pobj.v.indices, dtype=int)
                merged_params[pname + '_indptr'] = Param(pname + '_indptr', pobj.v.indptr, dtype=int)
                merged_params[pname + '_shape0'] = Param(pname + '_shape0', pobj.v.shape[0], dtype=int)

        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Parameter .* not defined")
            for pname, pobj in merged_params.items():
                if isinstance(pobj, ParamBase):
                    new_eqs.param_initializer(pname, pobj)

        if y is not None:
            new_eqs.assign_eqn_var_address(y)
        return new_eqs

    def add_eqn(self, eqn: Eqn):
        if eqn.name in self.EQNs.keys():
            raise ValueError(f"Equation {eqn.name} already defined!")
        self.EQNs.update({eqn.name: eqn})
        base_symbols = {argument_base(s).name: argument_base(s) for s in eqn.SYMBOLS.values()}
        self.SYMBOLS.update(base_symbols)
        self.a.add(eqn.name)
        if isinstance(eqn, Eqn) and not isinstance(eqn, Ode):
            self.g_list.append(eqn.name)
        elif isinstance(eqn, Ode):
            self.f_list.append(eqn.name)

        for symbol_ in base_symbols.values():
            if isinstance(symbol_, Para):
                # this is not fully initialize of Parameters, please use param_initializer
                self.PARAM[symbol_.name] = Param(symbol_.name,
                                                 value=symbol_.value,
                                                 dim=symbol_.dim,
                                                 dtype=getattr(symbol_, '_solverz_dtype', float))
            elif isinstance(symbol_, iAliasVar):
                self.PARAM[symbol_.name] = Param(symbol_.name,
                                                 value=symbol_.value,
                                                 dim=symbol_.dim,
                                                 is_alias=True)
            elif isinstance(symbol_, idx):
                self.PARAM[symbol_.name] = IdxParam(symbol_.name, value=symbol_.value)

        eqn.derive_derivative()
        if isinstance(eqn, LoopEqn):
            # Snapshot the LoopEqn and its derivatives dict per Equations
            # instance so a later m.create_instance() on the same Model cannot
            # overwrite this Equations' compiled LoopEqnDiff objects.
            eqn_inst = copy(eqn)
            eqn_inst.derivatives = dict(eqn.derivatives)
            self.EQNs[eqn.name] = eqn_inst
        from Solverz.num_api.num_eqn import record_structural_param_digests
        record_structural_param_digests(self, eqn=self.EQNs[eqn.name])
        self._register_intermediates(eqn)
        self._register_kernels(eqn)

    def _register_kernels(self, eqn: Eqn):
        """Record the kernels of a kernel row and of its blocks, see
        ``kernel_eqn.py``.

        A kernel is called by its name from the printed dispatchers, once
        per call with one argument list, so across the system one name is
        bound to one kernel, every row and block that reads it declares the
        same arguments in the same order, and the name is that of no
        variable, parameter or intermediate, also one another equation
        brought in.
        """
        if isinstance(eqn, KernelEqn):
            for name, kernel, args in eqn.declarations():
                known = self._kernels.get(name)
                if known is None:
                    self._kernels[name] = (kernel, args)
                elif known[0] is not kernel:
                    raise ValueError(
                        f"kernel {name!r} of equation {eqn.name!r} is another function than the "
                        f"kernel {name!r} declared earlier")
                elif known[1] != args:
                    raise ValueError(
                        f"kernel {name!r} is declared by equation {eqn.name!r} with the arguments "
                        f"{list(args)} and elsewhere with {list(known[1])}; a dispatcher calls a "
                        f"kernel once, so every declaration names the same arguments in the same "
                        f"order")
        if not self._kernels:
            return
        clash = sorted(set(self._kernels) & (set(self.SYMBOLS) | set(self._intermediates)))
        if clash:
            raise ValueError(
                f"kernel name(s) {clash} are also names of variables, parameters or "
                f"intermediates of the system (equation {eqn.name!r})")

    @property
    def kernels(self) -> Dict[str, Callable]:
        """The kernels of every kernel row and kernel block, by name."""
        return {name: kernel for name, (kernel, _) in self._kernels.items()}

    def _register_intermediates(self, eqn: Eqn):
        """Record the intermediates of the equation and of its derivatives.

        A name is the local variable of a kernel, and the inline ``F_``
        prints every equation into one function, so across the system a name
        can neither be bound to two definitions nor name a variable or
        parameter, also one that only another equation reads.
        """
        nodes = all_intermediates([eqn.RHS] + [d.RHS for d in eqn.derivatives.values()])
        for node in nodes:
            known = self._intermediates.get(node.name)
            if known is not None and known != node:
                raise ValueError(
                    f"Intermediate {node.name!r} of equation {eqn.name!r} is bound to another "
                    f"definition by an earlier equation: {node.expr} against {known.expr}")
            self._intermediates[node.name] = node
        if not self._intermediates:
            return
        clash = sorted(set(self._intermediates) & set(self.SYMBOLS))
        if clash:
            raise ValueError(
                f"Intermediate name(s) {clash} are also names of variables or parameters of "
                f"the system (equation {eqn.name!r})")

    @property
    def intermediates(self) -> List[Intermediate]:
        """The ``Intermediate`` nodes of every equation and every derivative,
        each once, in dependency order."""
        return list(self._intermediates.values())

    def assign_eqn_var_address(self, *args):
        pass

    def Fy(self,
           y,
           eqn_list: List[str] = None,
           var_list: List[str] = None,
           eval_loop_kernels: bool = True,
           eval_mutable_diag: bool = True) -> List[Tuple[str, str, EqnDiff, np.ndarray]]:
        pass

    def _eval_var_symbol(self, var_sym, y: Vars, t=0) -> np.ndarray:
        """Evaluate a variable symbol (``iVar`` or ``IdxVar``) directly from ``y``
        without creating a throwaway ``Eqn`` or calling ``sympy.lambdify``."""
        if isinstance(var_sym, iVar):
            return Array(y[var_sym.name], dim=1)
        if isinstance(var_sym, IdxVar):
            base = y[var_sym.name0]
            var_idx = var_sym.index
            if is_integer(var_idx):
                return Array(base[var_idx], dim=1)
            if isinstance(var_idx, slice):
                if not any(isinstance(a, (idx, Expr)) for a in (var_idx.start, var_idx.stop, var_idx.step)):
                    return Array(base[var_idx], dim=1)
            elif isinstance(var_idx, list):
                if not any(isinstance(a, (idx, Expr)) for a in var_idx):
                    return Array(base[var_idx], dim=1)
            elif isinstance(var_idx, (idx, Para)):
                idx_val = self.PARAM[var_idx.name].get_v_t(t)
                return Array(base[idx_val], dim=1)
            elif isinstance(var_idx, str):
                idx_val = self.PARAM[var_idx].get_v_t(t)
                return Array(base[idx_val], dim=1)
        tmp = Eqn('_var_eval_' + var_sym.name, var_sym)
        return Array(tmp.NUM_EQN(*self.obtain_eqn_args(tmp, y, t)), dim=1)

    def _collect_diffs(
        self,
        y: Vars,
        t,
        eqn_list: List[str],
        var_list: List[str],
        eval_loop_kernels: bool = True,
        eval_mutable_diag: bool = True,
    ) -> List[Tuple[str, str, EqnDiff, np.ndarray]]:
        """Collect and evaluate derivatives in ``O(B)`` time while preserving
        exact ``eqn_list`` then ``var_list`` ordering."""
        var_order = {name: i for i, name in enumerate(var_list)}
        result: List[Tuple[str, str, EqnDiff, np.ndarray]] = []
        for eqn_name in eqn_list:
            if eqn_name not in self.EQNs:
                continue
            eqn_diffs: Dict[str, EqnDiff] = self.EQNs[eqn_name].derivatives
            matched = [
                (var_order[value.diff_var_name], key, value)
                for key, value in eqn_diffs.items()
                if value.diff_var_name in var_order
            ]
            if len(matched) > 1:
                matched.sort(key=lambda item: item[0])
            for _, key, value in matched:
                temp = self._eval_diff(
                    eqn_name, key, y, t, eval_loop_kernels, eval_mutable_diag
                )
                result.append((eqn_name, value.diff_var_name, value, temp))
        return result

    def _eval_diff(self, eqn_name: str, key: str, y: Vars, t, eval_loop_kernels: bool,
                   eval_mutable_diag: bool = True):
        """Evaluate one derivative, or return ``None`` for a ``LoopEqnDiff``
        or a ``KernelBlockDiff`` when ``eval_loop_kernels`` is false, and for
        a derivative that holds a ``Diag`` and depends on a Var when
        ``eval_mutable_diag`` is false.

        ``FormJac`` needs only the sparsity pattern of a ``LoopEqnDiff``
        block, which the block already holds, so it skips the kernel. The
        kernel runs here in plain Python, and on a large model it took most
        of the time of ``render()`` (issue #180). A ``KernelBlockDiff``
        declares its pattern, so ``FormJac`` skips its kernel as well.

        ``Diag`` evaluates as ``np.diagflat``, a dense n-by-n matrix. For a
        derivative that depends on a Var, ``FormJac`` evaluates the block with
        the sparse ``SpDiag`` in any case, so it skips the dense evaluation,
        which cost memory and time in n squared (issue #185).
        """
        diff = self.EQNs[eqn_name].derivatives[key]
        if not eval_loop_kernels and isinstance(diff, (LoopEqnDiff, KernelBlockDiff)):
            return None
        if (not eval_mutable_diag and not isinstance(diff, (LoopEqnDiff, KernelBlockDiff))
                and diff.RHS.has(Diag)
                and not is_constant_matrix_deri(diff.RHS, PARAM=self.PARAM)):
            return None
        return self.eval_diffs(eqn_name, key, *self.obtain_eqn_args(diff, y, t))

    def _check_no_timevar_sparse_matrices(self):
        """Backstop check: reject any time-varying sparse ``dim=2``
        ``Param`` in the equation system.

        The primary defence lives in :class:`ParamBase.__init__` /
        :class:`TimeSeriesParam.__init__`, which reject the offending
        shape at the point of construction. This method re-checks at
        ``FormJac`` time to cover the unusual paths where a Param is
        built via ``__new__`` without going through ``__init__``, or
        where its ``triggerable`` flag is set after construction. A
        wrong model that slips past both defences would silently
        produce incorrect Jacobians because every downstream code
        path (the legacy ``MatVecMul`` CSC decomposition, the 0.8.1
        ``Mat_Mul`` ``SolCF.csc_matvec`` fast path, and the
        mutable-matrix Jacobian scatter-add kernel) caches the sparse
        matrix's ``.data`` / ``.indices`` / ``.indptr`` arrays at
        model-build time.
        """
        for name, p in self.PARAM.items():
            if not (getattr(p, 'dim', 0) == 2
                    and getattr(p, 'sparse', False)):
                continue
            is_ts = isinstance(p, TimeSeriesParam)
            is_trig = getattr(p, 'triggerable', False)
            if not (is_ts or is_trig):
                continue
            kind = 'time-series' if is_ts else 'triggerable'
            raise NotImplementedError(
                f"Parameter {name!r} is a {kind} sparse ``dim=2`` "
                f"parameter. Time-varying sparse matrices are not "
                f"supported by Solverz because the code generator "
                f"caches the matrix's CSC fields at model-build "
                f"time; a runtime {kind} update would silently be "
                f"ignored by every downstream consumer (legacy "
                f"``MatVecMul``, ``Mat_Mul`` fast path, and the "
                f"mutable-matrix Jacobian scatter-add). Rewrite the "
                f"equation in explicit element-wise form (one scalar "
                f"``Eqn`` per row) or use a dense ``dim=2`` "
                f"parameter (``sparse=False``) — the fallback scipy "
                f"path re-evaluates the full expression on every "
                f"call and tolerates updates."
            )

    def _warn_dense_matmul_params(self):
        """Warn when a dense ``dim=2`` parameter is used inside a
        ``Mat_Mul``. Such parameters fall back to the slower
        scipy/ndarray fancy-indexing path and do not benefit from the
        vectorised mutable-matrix Jacobian code. Each offending param is
        warned about exactly once per system.
        """
        warned = set()
        for eqn_name, eqn in self.EQNs.items():
            if not eqn.mixed_matrix_vector:
                continue
            for mm in eqn.RHS.atoms(Mat_Mul):
                for arg in mm.args:
                    free_paras = {s for s in arg.free_symbols if isinstance(s, Para)}
                    for sym in free_paras:
                        if sym.name not in self.PARAM:
                            continue
                        p = self.PARAM[sym.name]
                        if p.dim == 2 and not p.sparse and sym.name not in warned:
                            warnings.warn(
                                f"Parameter {sym.name!r} is a dense 2-D "
                                f"``Param(..., dim=2, sparse=False)`` used "
                                f"inside ``Mat_Mul``. Dense matrices bypass "
                                f"the vectorised mutable-matrix Jacobian "
                                f"fast path and fall back to a slower "
                                f"scipy/ndarray indexing path. Declare "
                                f"{sym.name!r} with ``sparse=True`` for "
                                f"substantially better performance.",
                                UserWarning, stacklevel=3
                            )
                            warned.add(sym.name)

    def FormJac(self,
                y,
                *,
                _verify_structural: bool = True
                ):
        if _verify_structural:
            from Solverz.num_api.num_eqn import verify_structural_param_digests
            verify_structural_param_digests(self)
        self.assign_eqn_var_address(y)

        self._check_no_timevar_sparse_matrices()
        self._warn_dense_matmul_params()

        # ``Fy`` leaves the value of every ``LoopEqnDiff`` block as
        # ``None``, see the LoopEqn branch below, and that of every
        # derivative with ``Diag`` that depends on a Var, see the
        # mutable-matrix branch.
        Fy_list = self.Fy(y, self.a.object_list, self.var_address.object_list,
                          eval_loop_kernels=False, eval_mutable_diag=False)

        for fy in Fy_list:
            EqnName = fy[0]
            EqnAddr = self.a[EqnName]
            VarName = fy[1]
            VarAddr = self.var_address[VarName]
            DiffVar = fy[2].diff_var
            DeriExpr = fy[2].RHS

            DiffVarValue = self._eval_var_symbol(DiffVar, y, 0)

            # A kernel block declares its pattern, see ``kernel_eqn.py``:
            # the block is built from it with placeholder ones, in the
            # column-major order the module stores, and no kernel runs;
            # the generated ``J_`` writes the values at every call. The
            # block's shape is that of the row and the variable.
            if isinstance(fy[2], KernelBlockDiff):
                kd = fy[2]
                n_eqn = EqnAddr.stop - EqnAddr.start
                n_var = VarAddr.stop - VarAddr.start
                outside = np.flatnonzero((kd._sparsity_row >= n_eqn) | (kd._sparsity_col >= n_var))
                if outside.size:
                    k = outside[0]
                    raise ValueError(
                        f"the kernel block d({EqnName})/d({VarName}) declares the position "
                        f"({kd._sparsity_row[k]}, {kd._sparsity_col[k]}) outside the block, "
                        f"which has {n_eqn} rows and {n_var} columns")
                Value0 = csc_array((np.ones(kd._nnz), (kd._sparsity_row, kd._sparsity_col)),
                                   shape=(n_eqn, n_var))
                jb = JacBlock(EqnName,
                              EqnAddr,
                              DiffVar,
                              DiffVarValue,
                              VarAddr,
                              DeriExpr,
                              Value0,
                              PARAM=self.PARAM,
                              block_spec=KernelBlockSpec(kd))
                # both printers write the values in the order of the
                # block's stored pattern, which must be the declared one
                if not (np.array_equal(jb.CooRow, kd._sparsity_row)
                        and np.array_equal(jb.CooCol, kd._sparsity_col)):
                    raise RuntimeError(
                        f"the Jacobian block d({EqnName})/d({VarName}) is stored in another "
                        f"order than the one its kernel block declared")
                self.jac.add_block(EqnName, DiffVar, jb)
                continue

            # LoopEqn Phase J3 fast-path. The mutable-matrix re-lambdify
            # loop below substitutes ``Diag → SpDiag`` and perturbs the
            # vars, which does not apply to LoopEqn's sympy-IndexedBase
            # canonical expression, and the marker ``RHS`` would not
            # lambdify anyway. ``Value0`` of the block is read for its
            # sparsity pattern only, since the generated ``J_`` writes
            # the data of the block at every call. That pattern is the
            # one ``compute_loop_jac_sparsity`` derived from the
            # canonical expression when the ``LoopEqnDiff`` was built,
            # so ``Value0`` holds placeholder ones on it and the kernel
            # is not run. Running it in plain Python, once in ``Fy``
            # and once at a perturbed point here, took most of the time
            # of ``render()`` on a large model (issue #180).
            if isinstance(fy[2], LoopEqnDiff):
                row_arr = fy[2]._sparsity_row
                col_arr = fy[2]._sparsity_col
                if row_arr.size > 0:
                    Value0 = csc_array(
                        (np.ones(row_arr.size), (row_arr, col_arr)),
                        shape=(fy[2].n_outer, fy[2].n_diff),
                    )
                else:
                    Value0 = csc_array((fy[2].n_outer, fy[2].n_diff))

                jb = JacBlock(EqnName,
                              EqnAddr,
                              DiffVar,
                              DiffVarValue,
                              VarAddr,
                              DeriExpr,
                              Value0,
                              PARAM=self.PARAM,
                              block_spec=LoopBlockSpec(fy[2]))
                self.jac.add_block(EqnName, DiffVar, jb)
                continue

            # Mutable-matrix-block detection. This predicate MUST match
            # ``JacBlock.is_mutable_matrix`` exactly — FormJac picks
            # Value0 here and JacBlock picks the downstream codegen path
            # from the *same* flag, so any divergence between the two
            # locations would produce blocks whose Value0 sparsity
            # pattern disagreed with the kernel the code generator then
            # emitted (e.g. a flat-start ``Diag(x)`` Value0 would
            # collapse to empty while the scatter-add loop expected a
            # full diagonal). Both locations call
            # :func:`is_constant_matrix_deri` from ``jac.py`` to keep
            # the predicate single-sourced.
            #
            # Criterion: the derivative is matrix-valued AND its
            # symbolic form depends on at least one state variable. We
            # probe "matrix-valued" from the already-evaluated
            # ``fy[3]`` (either a ``csc_array`` from a sparse
            # expression or an ndarray with ``ndim == 2`` from a dense
            # one).
            fy_value = fy[3]
            sparse_eqn = None
            probed = fy_value is None
            if probed:
                # ``Fy`` skipped this derivative, which holds a ``Diag`` and
                # depends on a Var, because ``np.diagflat`` would build a
                # dense n-by-n matrix (issue #185). Its value with the
                # sparse ``SpDiag`` tells whether the block is a matrix.
                sparse_eqn = Eqn('_MutMatJb_' + EqnName + '_' + DiffVar.name,
                                 DeriExpr.replace(Diag, SpDiag))
                fy_value = sparse_eqn.NUM_EQN(*self.obtain_eqn_args(sparse_eqn, y, 0))
            fy_is_matrix = (
                isinstance(fy_value, csc_array)
                or (isinstance(fy_value, np.ndarray) and fy_value.ndim == 2)
                or (probed and issparse(fy_value))
            )
            is_mutable_matrix_block = (
                fy_is_matrix
                and not is_constant_matrix_deri(DeriExpr, PARAM=self.PARAM)
            )
            # For such blocks we MUST use sps.diags (not np.diagflat) so
            # that Value0's sparsity pattern captures ALL structural
            # non-zeros (union of each term's pattern), independently of
            # the numerical values at y0. This guarantees
            # Value0.tocsc().data order == runtime .tocsc().data order,
            # so the runtime can do O(nnz) direct data copy without any
            # fancy indexing.
            if is_mutable_matrix_block:
                if sparse_eqn is None:
                    sparse_eqn = Eqn('_MutMatJb_' + EqnName + '_' + DiffVar.name,
                                     DeriExpr.replace(Diag, SpDiag))
                sparse_args = self.obtain_eqn_args(sparse_eqn, y, 0)
                # Perturb variable values with distinct non-zero samples so
                # that ``sps.diags(v) @ M`` doesn't collapse to the empty
                # matrix when v happens to be zero at y0 (as in flat start).
                # Value0 is only used for sparsity-pattern tracking — the
                # data is overwritten at the first J_() call — so the
                # perturbation is harmless.
                rng = np.random.default_rng(seed=20260412)
                perturbed_args = []
                for symbol, arg in zip(sparse_eqn.SYMBOLS.values(), sparse_args):
                    if symbol.name in y.a:
                        perturbed_args.append(rng.random(arg.shape) + 1.0)
                    else:
                        perturbed_args.append(arg)
                Value0 = sparse_eqn.NUM_EQN(*perturbed_args)
                if not isinstance(Value0, csc_array):
                    Value0 = csc_array(Value0)
            else:
                # The value of deri can be either matrix, vector, or scalar.
                if isinstance(fy_value, csc_array):
                    Value0 = fy_value
                else:
                    Value0 = np.array(fy_value)

            jb = JacBlock(EqnName,
                          EqnAddr,
                          DiffVar,
                          DiffVarValue,
                          VarAddr,
                          DeriExpr,
                          Value0,
                          PARAM=self.PARAM)
            self.jac.add_block(EqnName, DiffVar, jb)

        self.jac.shape = np.array([self.eqn_size, self.vsize], dtype=int)
        self.jac.coordinate0 = np.ndarray([0, 0], dtype=int)

    def FormPartialJac(self,
                       y,
                       eqn_list: List[str] = None,
                       var_list: List[str] = None):
        _guard_loopeqn_not_supported(self, 'FormPartialJac')
        _guard_kernel_eqn_not_supported(self, 'FormPartialJac')

        def is_sublist(sub, main):
            n = len(sub)
            for i in range(len(main) - n + 1):
                if main[i:i + n] == sub:
                    return True
            return False

        if eqn_list is not None:
            non_existent_eqn = [eqn for eqn in eqn_list if eqn not in self.a.object_list]
            if len(non_existent_eqn) > 0:
                raise ValueError(f"Non-existent equation: {non_existent_eqn}")
            if not is_sublist(eqn_list, self.a.object_list):
                raise ValueError(f"Given equation list is discontinuous, which cannot form sub-Jacobian.")
        else:
            eqn_list = deepcopy(self.a.object_list)

        if var_list is not None:
            non_existent_var = [var for var in var_list if var not in self.var_address.object_list]
            if len(non_existent_var) > 0:
                raise ValueError(f"Non-existent variable: {non_existent_var}")
            if not is_sublist(var_list, self.var_address.object_list):
                raise ValueError(f"Given variable list is discontinuous, which cannot form sub-Jacobian.")
        else:
            var_list = deepcopy(self.var_address.object_list)

        jac = Jac()

        Fy_list = self.Fy(y, eqn_list, var_list)

        for fy in Fy_list:
            EqnName = fy[0]
            EqnAddr = self.a[EqnName]
            VarName = fy[1]
            VarAddr = self.var_address[VarName]
            DiffVar = fy[2].diff_var
            DeriExpr = fy[2].RHS

            DiffVarValue = self._eval_var_symbol(DiffVar, y, 0)

            # The value of deri can be either matrix, vector, or scalar(number). We cannot reshape it.
            if isinstance(fy[3], csc_array):
                Value0 = fy[3]
            else:
                Value0 = np.array(fy[3])

            jb = JacBlock(EqnName,
                          EqnAddr,
                          DiffVar,
                          DiffVarValue,
                          VarAddr,
                          DeriExpr,
                          Value0,
                          PARAM=self.PARAM)
            jac.add_block(EqnName, DiffVar, jb)

        eqn_start = self.a[eqn_list[0]].start
        eqn_end = self.a[eqn_list[-1]].stop
        var_start = self.var_address[var_list[0]].start
        var_end = self.var_address[var_list[-1]].stop

        jac.shape = np.array([eqn_end - eqn_start, var_end - var_start], dtype=int)
        jac.coordinate0 = np.array([eqn_start, var_start], dtype=int)

        return jac

    @property
    def eqn_size(self):
        # total size of all the equations
        return np.sum(np.array(list(self.esize.values())))

    def is_param_defined(self, param: str) -> bool:
        """Return True iff ``param`` is referenced by any equation's
        ``SYMBOLS`` set — i.e. the numerical code generator will
        actually pass its value to some ``NUM_EQN`` call.

        Auto-decomposition fields (``_data``, ``_indices``,
        ``_indptr``, ``_shape0`` created by ``Model.create_instance``
        for every sparse 2-D ``Param`` to feed ``Mat_Mul``'s
        ``csc_matvec`` fast path) are ALSO recognised as defined
        whenever the *base* Param is used — otherwise a LoopEqn
        that walks the Param via its own CSR decomposition (and
        doesn't reference the auto-decomposed flat arrays in any
        ``Mat_Mul``) would trigger a spurious
        "Parameter X_data not defined in equations!" warning, and
        CI runs with ``filterwarnings = error`` would fail. These
        fields are carried for the Mat_Mul fast path; they're
        harmlessly unused by other consumers.
        """
        if param in self.SYMBOLS:
            return True
        for suffix in ('_data', '_indices', '_indptr', '_shape0'):
            if param.endswith(suffix):
                base = param[:-len(suffix)]
                if base in self.SYMBOLS:
                    return True
        return False

    with warnings.catch_warnings():
        warnings.simplefilter("once")

    def param_initializer(self, name, param: ParamBase):
        if not self.is_param_defined(name):
            warnings.warn(f'Parameter {name} not defined in equations!')
        if isinstance(param, ParamBase):
            self.PARAM[name] = param
            if param.triggerable:
                self.triggerable_quantity[param.name] = param.trigger_var
        else:
            raise TypeError(f"Unsupported parameter type {type(param)}")

    def update_param(self, *args):

        if isinstance(args[0], str):
            # Update specified params
            param: str = args[0]
            value: Union[np.ndarray, list, Number] = args[1]
            try:
                if param in self.PARAM:
                    self.PARAM[param].v = value
            except KeyError:
                warnings.warn(f'Equations have no parameter: {param}')
        elif isinstance(args[0], Vars):
            # Update params with Vars. For example, to update x0 in trapezoid rules.
            vars_: Vars = args[0]
            for param_name in self.PARAM.keys():
                if param_name in vars_.var_list:
                    self.PARAM[param_name].v = vars_[param_name]

    def eval(self, eqn_name: str, *args: Union[np.ndarray]) -> np.ndarray:
        """
        Evaluate equations
        :param eqn_name:
        :param args:
        :return:
        """
        return Array(self.EQNs[eqn_name].NUM_EQN(*args), dim=1)

    def trigger_param_updater(self, y):
        # update/initialize triggerable params
        for para_name, trigger_var in self.triggerable_quantity.items():
            trigger_func = self.PARAM[para_name].trigger_fun
            args = []
            for var in trigger_var:
                var_value = None
                if var in self.PARAM:
                    var_value = self.PARAM[var].v
                else:
                    if var in y.var_list:
                        var_value = y[var]
                if var_value is None:
                    raise ValueError(f'Para/iVar {var} not defined')
                else:
                    args.append(var_value)
            temp = trigger_func(*args)
            if self.PARAM[para_name].v is None:
                self.PARAM[para_name].v = temp
            else:
                if type(temp) is not type(self.PARAM[para_name].v):
                    raise TypeError(
                        f"The return types of trigger func for param {para_name} must be {type(self.PARAM[para_name].v)}")

    def obtain_eqn_args(self, eqn: Eqn, y: Vars, t=0) -> List[np.ndarray]:
        """
        Obtain the args of equations
        """
        return self.obtain_args(eqn.SYMBOLS, y, t)

    def obtain_args(self, SYMBOLS: Dict[str, Symbol], y: Vars, t=0) -> List[np.ndarray]:
        """The values of the symbols, keyed by name as ``Eqn.SYMBOLS`` keys
        them, at ``y`` and ``t``: a parameter from ``PARAM`` at ``t``, a
        variable from ``y``."""

        if self.triggerable_quantity:
            self.trigger_param_updater(y)

        args = []
        for declared in SYMBOLS.values():
            symbol = argument_base(declared)
            value_obtained = False
            if symbol.name in self.PARAM:
                temp = self.PARAM[symbol.name].get_v_t(t)
                if temp is None:
                    raise TypeError(f'Parameter {symbol.name} uninitialized')
                args.append(temp)
                value_obtained = True
            elif symbol.name in y.a:
                args.append(y[symbol.name])
                value_obtained = True
            if not value_obtained:
                raise ValueError(f'Cannot find the values of variable {symbol.name}')
            if symbol is not declared:
                index = declared.index
                if index.stop > len(args[-1]):
                    raise ValueError(f'Kernel argument {declared.name} exceeds the length '
                                     f'{len(args[-1])} of {symbol.name}')
                args[-1] = args[-1][index]
        return args

    def eval_diffs(self, eqn_name: str, var_name: str, *args: np.ndarray) -> np.ndarray:
        """
        Evaluate derivative of equations
        :param eqn_name:
        :param var_name:
        :param args:
        :return:
        """
        return self.EQNs[eqn_name].derivatives[var_name].NUM_EQN(*args)

    def evalf(self, *args) -> np.ndarray:
        pass


class AE(Equations):

    def __init__(self,
                 eqn: Union[List[Eqn], Eqn],
                 name: str = None,
                 matrix_container='scipy'):
        super().__init__(eqn, name, matrix_container)

        # Check if some equation in self.eqn is Eqn.
        # If not, raise error
        if len(self.f_list) > 0:
            raise ValueError(f'Ode found. This object should be DAE!')

    def assign_eqn_var_address(self, y: Vars):
        """
        ASSIGN ADDRESSES TO EQUATIONS
        """

        temp = 0
        for eqn_name in self.a.object_list:
            if eqn_name in self._device_block_eqns:
                db_name, _ = self._device_block_eqns[eqn_name]
                eqn_size = self.device_blocks[db_name].n_units
            else:
                args = self.obtain_eqn_args(self.EQNs[eqn_name], y)
                geval = self.eval(eqn_name, *args)
                if isinstance(geval, Number):
                    eqn_size = 1
                else:
                    eqn_size = geval.shape[0]
            self.a.update(eqn_name, eqn_size)
            temp = temp + eqn_size
            self.esize[eqn_name] = eqn_size
        self.var_address = y.a
        self.vsize = y.total_size

    def g(self, y: Vars, eqn: str = None) -> np.ndarray:
        """

        :param y:
        :param eqn:
        :return:
        """
        if self.device_blocks and (eqn is None or eqn in self._device_block_eqns or any(db.has_accumulate for db in self.device_blocks.values())):
            F_all = self._eval_all_with_device_blocks(None, y)
            if not eqn:
                return F_all
            return F_all[self.a.slice(eqn)]
        temp = []
        if not eqn:
            for eqn_name, eqn_ in self.EQNs.items():
                args = self.obtain_eqn_args(eqn_, y)
                g_eqny = self.eval(eqn_name, *args)
                g_eqny = g_eqny.toarray() if isinstance(g_eqny, csc_array) else g_eqny
                temp.append(g_eqny.reshape(-1, ))
            return np.hstack(temp)
        else:
            args = self.obtain_eqn_args(self.EQNs[eqn], y)
            return self.eval(eqn, *args)

    def gy(self,
           y: Vars,
           eqn_list: List[str] = None,
           var_list: List[str] = None,
           eval_loop_kernels: bool = True,
           eval_mutable_diag: bool = True) -> List[Tuple[str, str, EqnDiff, np.ndarray]]:
        """
        generate Jacobian matrices of Eqn object with respect to var object
        :param y:
        :param eqn_list:
        :param var_list:
        :param eval_loop_kernels: if False, the value of a ``LoopEqnDiff`` is None
        :param eval_mutable_diag: if False, the value of a derivative with ``Diag``
            that depends on a Var is None
        :return: List[Tuple[Equation_name, var_name, np.ndarray]]
        """
        if not eqn_list:
            eqn_list = list(self.EQNs.keys())
        if not var_list:
            var_list = list(y.var_list)

        return self._collect_diffs(
            y, 0, eqn_list, var_list, eval_loop_kernels, eval_mutable_diag
        )

    def Fy(self,
           y,
           eqn_list: List[str] = None,
           var_list: List[str] = None,
           eval_loop_kernels: bool = True,
           eval_mutable_diag: bool = True):
        return self.gy(y, eqn_list, var_list, eval_loop_kernels, eval_mutable_diag)

    def evalf(self, expr: Expr, y: Vars) -> np.ndarray:
        eqn = Eqn('Solverz evalf temporal equation', expr)
        args = self.obtain_eqn_args(eqn, y)
        return eqn.NUM_EQN(*args)

    def __repr__(self):
        if not self.eqn_size:
            return f"Algebraic equation {self.name} with addresses uninitialized"
        else:
            return f"Algebraic equation {self.name} ({self.eqn_size}×{self.vsize})"


class FDAE(AE):

    def __init__(self,
                 eqn: Union[List[Eqn], Eqn],
                 nstep: int,
                 name: str = None,
                 matrix_container='scipy'):
        super().__init__(eqn, name, matrix_container)

        self.nstep = nstep

    def __repr__(self):
        if not self.eqn_size:
            return f"FDAE {self.name} with addresses uninitialized"
        else:
            return f"FDAE {self.name} ({self.eqn_size}×{self.vsize})"


class DAE(Equations):

    def __init__(self,
                 eqn: Union[List[Eqn], Eqn],
                 name: str = None,
                 matrix_container='scipy'
                 ):

        super().__init__(eqn, name, matrix_container)

        self.state_num: int = 0  # number of state variables
        self.algebra_num: int = 0  # number of algebraic variables

        # Check if some equation in self.eqn is Ode.
        # If not, raise error
        if len(self.f_list) == 0:
            raise ValueError(f'No ODE found. You should initialise AE instead!')

    def evalf(self, expr: Expr, t, y: Vars) -> np.ndarray:
        eqn = Eqn('Solverz evalf temporary equation', expr)
        args = self.obtain_eqn_args(eqn, y, t)
        return eqn.NUM_EQN(*args)

    def assign_eqn_var_address(self, y: Vars):
        """
        ASSIGN ADDRESSES TO EQUATIONS f and g
        """

        self.state_num = 0
        self.algebra_num = 0
        for eqn_name in self.f_list:
            if eqn_name in self._device_block_eqns:
                db_name, _ = self._device_block_eqns[eqn_name]
                eqn_size = self.device_blocks[db_name].n_units
            else:
                feval = self.f(None, y, eqn=eqn_name)
                lhs_eval = self.eval_lhs(None, y, eqn=eqn_name)
                rhs_size = 1 if isinstance(feval, Number) else feval.shape[0]
                lhs_size = 1 if isinstance(lhs_eval, Number) else lhs_eval.shape[0]
                eqn_size = max(rhs_size, lhs_size)
            self.state_num += eqn_size
            self.a.update(eqn_name, eqn_size)
            self.esize[eqn_name] = eqn_size
        scatter_targets = {
            tgt_name
            for db in self.device_blocks.values()
            for tgt_name, _ in db.eqn_target_maps.values()
            if tgt_name is not None
        }
        for eqn_name in self.g_list:
            if eqn_name in self._device_block_eqns:
                db_name, _ = self._device_block_eqns[eqn_name]
                eqn_size = self.device_blocks[db_name].n_units
            else:
                args = self.obtain_eqn_args(self.EQNs[eqn_name], y, None)
                geval = self.eval(eqn_name, *args)
                if eqn_name not in scatter_targets and np.max(np.abs(geval)) > 1e-5:
                    warnings.warn(
                        f'Inconsistent initial values for algebraic equation: {eqn_name}, with deviation {np.max(np.abs(geval))}!')
                eqn_size = 1 if isinstance(geval, Number) else geval.shape[0]
            self.algebra_num += eqn_size
            self.a.update(eqn_name, eqn_size)
            self.esize[eqn_name] = eqn_size

        self.var_address = y.a
        self.vsize = self.var_address.total_size

    def F(self, t, y) -> np.ndarray:
        """
        Return [f(t,x,y), g(t,x,y)]
        :param t: time
        :param y: Vars
        :return:
        """
        if self.device_blocks:
            F_all = self._eval_all_with_device_blocks(t, y)
            parts = [F_all[self.a.slice(e)] for e in self.f_list]
            if len(self.g_list) > 0:
                parts.extend(F_all[self.a.slice(e)] for e in self.g_list)
            return np.concatenate(parts) if parts else np.zeros(0, dtype=np.float64)
        if len(self.g_list) > 0:
            return np.concatenate([self.f(t, y), self.g(t, y)])
        else:
            return self.f(t, y)

    def f(self, t, y, eqn=None) -> np.ndarray:

        if self.device_blocks and (eqn is None or eqn in self._device_block_eqns):
            F_all = self._eval_all_with_device_blocks(t, y)
            if eqn:
                return F_all[self.a.slice(eqn)]
            return np.hstack([F_all[self.a.slice(e)] for e in self.f_list])
        temp = []
        if eqn:
            if eqn in self.f_list:
                args = self.obtain_eqn_args(self.EQNs[eqn], y, t)
                temp.append(self.eval(eqn, *args).reshape(-1, ))
        else:
            for eqn in self.f_list:
                args = self.obtain_eqn_args(self.EQNs[eqn], y, t)
                temp.append(self.eval(eqn, *args).reshape(-1, ))

        return np.hstack(temp)

    def eval_lhs(self, t, y, eqn=None) -> np.ndarray:

        temp = []
        if eqn:
            if eqn in self.f_list:
                ode = self.EQNs[eqn]
                if isinstance(ode, Ode):
                    temp.append(self._eval_var_symbol(ode.diff_var, y, t))
                else:
                    raise TypeError(f"Equation {ode.name} in f_list is not Ode!")
        else:
            for eqn in self.f_list:
                ode = self.EQNs[eqn]
                if isinstance(ode, Ode):
                    temp.append(self._eval_var_symbol(ode.diff_var, y, t))
                else:
                    raise TypeError(f"Equation {ode.name} in f_list is not Ode!")

        return np.hstack(temp)

    def g(self, t, y, eqn=None) -> np.ndarray:
        """

        `xys` is either:
          - two arguments, e.g. state vars x, and numerical equation y
          - one argument, e.g. state vars y.

        """

        if len(self.g_list) == 0:
            raise ValueError(f'No AE found in {self.name}!')

        if self.device_blocks and (eqn is None or eqn in self._device_block_eqns or any(db.has_accumulate for db in self.device_blocks.values())):
            F_all = self._eval_all_with_device_blocks(t, y)
            if eqn:
                return F_all[self.a.slice(eqn)]
            return np.hstack([F_all[self.a.slice(e)] for e in self.g_list])
        temp = []
        if eqn:
            if eqn in self.g_list:
                args = self.obtain_eqn_args(self.EQNs[eqn], y, t)
                temp.append(self.eval(eqn, *args).reshape(-1, ))
        else:
            for eqn in self.g_list:
                args = self.obtain_eqn_args(self.EQNs[eqn], y, t)
                temp.append(self.eval(eqn, *args).reshape(-1, ))

        return np.hstack(temp)

    def fy(self,
           t,
           y: Vars,
           eqn_list: List[str] = None,
           var_list: List[str] = None,
           eval_loop_kernels: bool = True,
           eval_mutable_diag: bool = True
           ) -> List[Tuple[str, str, EqnDiff, np.ndarray]]:
        """
        generate partial derivatives of f w.r.t. y
        """

        if not eqn_list:
            eqn_list = list(self.f_list)
        else:
            f_set = set(self.f_list)
            eqn_list = [e for e in eqn_list if e in f_set]

        if not var_list:
            var_list = list(y.var_list)

        return self._collect_diffs(
            y, t, eqn_list, var_list, eval_loop_kernels, eval_mutable_diag
        )

    def gy(self,
           t,
           y: Vars,
           eqn_list: List[str] = None,
           var_list: List[str] = None,
           eval_loop_kernels: bool = True,
           eval_mutable_diag: bool = True
           ) -> List[Tuple[str, str, EqnDiff, np.ndarray]]:
        """
        generate partial derivatives of g w.r.t. y
        """

        if len(self.g_list) == 0:
            raise ValueError(f'No AE found in {self.name}!')

        if not eqn_list:
            eqn_list = list(self.g_list)
        else:
            g_set = set(self.g_list)
            eqn_list = [e for e in eqn_list if e in g_set]

        if not var_list:
            var_list = list(y.var_list)

        return self._collect_diffs(
            y, t, eqn_list, var_list, eval_loop_kernels, eval_mutable_diag
        )

    def Fy(self,
           y,
           eqn_list: List[str] = None,
           var_list: List[str] = None,
           eval_loop_kernels: bool = True,
           eval_mutable_diag: bool = True
           ) -> List[Tuple[str, str, EqnDiff, np.ndarray]]:
        fg_xy = self.fy(0, y, eqn_list, var_list, eval_loop_kernels, eval_mutable_diag)
        if len(self.g_list) > 0:
            fg_xy.extend(self.gy(0, y, eqn_list, var_list, eval_loop_kernels, eval_mutable_diag))
        return fg_xy

    @property
    def M(self):
        """
        return the singular mass matrix, M, of dae
        Row of 1 in M corresponds to the differential equation
        Col of 1 in M corresponds to the state variable
        """
        if self.state_num == 0:
            raise ValueError("DAE address uninitialized!")

        row = []
        col = []
        vals = []
        for eqn_name in self.f_list:
            equation_address = self.a.v[eqn_name]
            if eqn_name in self._device_block_eqns:
                db_name, e_idx = self._device_block_eqns[eqn_name]
                db = self.device_blocks[db_name]
                variable_address = db.resolve_diff_var_global_indices(e_idx, self.var_address)
                eqn_address_list = equation_address.tolist()
                var_address_list = variable_address.tolist()
                if len(eqn_address_list) != len(var_address_list):
                    raise ValueError(
                        f"Incompatible eqn address length {len(eqn_address_list)} and variable address length {len(var_address_list)}")
                row.extend(eqn_address_list)
                col.extend(var_address_list)
                vals.extend([float(db.mass_diag[e_idx])] * len(eqn_address_list))
                continue
            eqn = self.EQNs[eqn_name]
            if isinstance(eqn, Ode):
                diff_var = eqn.diff_var
                if isinstance(diff_var, iVar):
                    variable_address = self.var_address.v[diff_var.name]
                elif isinstance(diff_var, IdxVar):
                    var_idx = diff_var.index
                    var_name = diff_var.name0
                    if is_integer(var_idx):
                        variable_address = self.var_address.v[var_name][var_idx: var_idx + 1]
                    elif isinstance(var_idx, str):
                        variable_address = self.var_address.v[var_name][np.ix_(self.PARAM[var_idx].v.reshape((-1,)))]
                    elif isinstance(var_idx, slice):
                        variable_address = self.var_address.v[var_name][var_idx]
                    elif isinstance(var_idx, Expr):
                        raise TypeError(f"Index of {diff_var} cannot be sympy.Expr!")
                    elif isinstance(var_idx, list):
                        variable_address = self.var_address.v[var_name][var_idx]
                    else:
                        raise TypeError(f"Unsupported variable index {var_idx} in equation {eqn_name}")
                else:
                    raise NotImplementedError
                eqn_address_list = equation_address.tolist()
                var_address_list = variable_address.tolist()
                if len(eqn_address_list) != len(var_address_list):
                    raise ValueError(
                        f"Incompatible eqn address length {len(eqn_address_list)} and variable address length {len(var_address_list)}")
                row.extend(eqn_address_list)
                col.extend(var_address_list)
                vals.extend([1.0] * len(eqn_address_list))
            else:
                raise ValueError("Equation in f_list is non-Ode.")

        if self.matrix_container == 'scipy':
            return csc_array((np.asarray(vals, dtype=float), (row, col)), (self.eqn_size, self.vsize))
        elif self.matrix_container == 'cvxopt':
            raise NotImplementedError("Not implemented!")
        else:
            raise ValueError(f"Unsupported matrix container {self.matrix_container}")

    @property
    def alg_eqn_addr(self):
        addr_list = []
        for eqn in self.g_list:
            addr_list.extend(self.a.v[eqn].tolist())

        return addr_list

    def __repr__(self):
        if not self.eqn_size:
            return f"DAE {self.name} with addresses uninitialized"
        else:
            return f"DAE {self.name} ({self.eqn_size}×{self.vsize})"


def _guard_loopeqn_not_supported(eqs, caller: str) -> None:
    """Raise when an equation system that contains any ``LoopEqn`` is fed
    into an inline / partial-Jacobian code path.

    LoopEqn is designed for the numba JIT module_printer: its F/J
    kernels are emitted as explicit Python ``for``-loops that depend on
    Numba for speed, and ``LoopEqnDiff.NUM_EQN`` returns flat 1-D nnz
    data that only the sparse ``FormJac`` path understands. Running
    either the inline printer or ``FormPartialJac`` on a LoopEqn model
    therefore silently produces wrong output or Python-interpreter-speed
    code (issue #132; C2 guard from #128).
    """
    offenders = [n for n, e in eqs.EQNs.items() if isinstance(e, LoopEqn)]
    if offenders:
        raise NotImplementedError(
            f"{caller} does not support LoopEqn. Offending equations: "
            f"{offenders}. LoopEqn is designed for the Numba-JIT module "
            f"printer path; build with made_numerical(..., backend='module') "
            f"or Solverz.module_printer(..., jit=True) instead. "
            f"See issue #132."
        )


def _guard_kernel_eqn_not_supported(eqs, caller: str) -> None:
    """Raise when an equation system with a ``KernelEqn`` is fed into a
    path that reads the Jacobian blocks as dense values: a
    ``KernelBlockDiff.NUM_EQN`` returns the flat data of its block, which
    only the sparse ``FormJac`` path understands."""
    offenders = [n for n, e in eqs.EQNs.items() if isinstance(e, KernelEqn)]
    if offenders:
        raise NotImplementedError(
            f"{caller} does not support KernelEqn. Offending equations: {offenders}. "
            f"A kernel block prints into the sparse Jacobian of made_numerical or "
            f"module_printer only.")
