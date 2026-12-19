"""First-class Structure-of-Arrays (SoA) homogeneous ``DeviceBlock`` primitive (EHN-007b).

A :class:`DeviceBlock` represents ``n_units`` homogeneous instances of a single
symbolic 1-unit :class:`DeviceTemplate` (scalar ``Eqn``/``Ode`` equations over
local variables and parameters), mapped into a parent :class:`Solverz.Model`
via per-unit SoA index tables:

  - ``var_bindings``: maps each local template variable to a parent ``Var``
    (contiguous ``0..n_units-1``, a contiguous ``slice(a, b)``, a broadcast
    scalar index, or an arbitrary ``int32`` gather index array of length
    ``n_units``).
  - ``param_bindings`` / ``iparam_bindings``: maps each local float64/int64
    template parameter to a parent ``Param``/``IdxParam`` (so runtime mutations
    via ``dae.p[name]``, switched-limiter indicators ``zu``/``zl``,
    ``TimeSeriesParam``, and ``triggerable`` params work natively), or to an
    inline per-unit ``const_param_tables`` array.
  - ``eqn_names`` / ``eqn_accumulate`` / ``eqn_target_maps``: each template
    equation either owns ``n_units`` contiguous rows in the parent system
    (``eqn_accumulate[e] == False``) or scatter-adds into existing parent
    equations via an index map (``eqn_accumulate[e] == True``, e.g. bus
    current/power injections).
  - ``mass_diag``: per-equation mass-matrix diagonal weights (default ``1.0``
    for ``Ode``, ``0.0`` for algebraic ``Eqn``) preserving exact CSC ``DAE.M``
    layout for switched limiters (``ModeSwitch`` / ``EventLoop`` / ``DaeIc``).

Lowering and differentiation scale as ``O(N_device_types)`` instead of
``O(N_instances)`` on backends that natively consume ``DeviceBlock`` (such as
``Solarz``). For standard Numba ``module`` and ``inline`` backends without
``Solarz``, :meth:`DeviceBlock.expand_to_eqns` expands the block cleanly back
into standard Solverz ``Eqn``/``Ode`` objects.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import threading
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
from scipy.sparse import coo_array, csc_array
import sympy as sp
from sympy import Expr, Symbol, sympify

from Solverz.equation.eqn import Eqn, Ode
from Solverz.equation.param import IdxParam, Param, ParamBase, TimeSeriesParam
from Solverz.sym_algebra.functions import Mat_Mul
from Solverz.sym_algebra.intermediate import (
    AUTO_PREFIX,
    Intermediate,
    all_intermediates,
    direct_children,
)
from Solverz.sym_algebra.symbols import IdxPara, IdxVar, Para, iVar, idx
from Solverz.variable.ssymbol import Var, sSym2Sym


# Normalized binding entry: (parent_name, selector)
# selector is:
#   - None: contiguous 0..n_units-1 into parent array (or broadcast scalar if parent len == 1)
#   - slice(start, stop): contiguous slice of length n_units into parent array
#   - np.ndarray (1-D int32, shape (n_units,)): explicit per-unit gather index (-1 = unused)
BindingSpec = Tuple[str, Union[None, slice, np.ndarray]]


def _is_int_dtype(dtype_obj: Any) -> bool:
    if dtype_obj is int:
        return True
    try:
        return bool(np.issubdtype(np.dtype(dtype_obj), np.integer))
    except TypeError:
        return False


def _strip_suffix(name: str, suffix: Optional[str]) -> str:
    if suffix and name.endswith(suffix) and len(name) > len(suffix):
        return name[: -len(suffix)]
    return name


def _rewrite_expr_with_intermediates(
    expr: Any,
    sym_rule: Mapping[Any, Any],
    inter_rename: Callable[[str], str],
    inter_memo: Dict[Intermediate, Intermediate],
) -> Expr:
    """Safely rewrite ``expr`` (and all transitive ``Intermediate`` definitions)."""
    expr = sympify(expr)
    if not isinstance(expr, sp.Basic):
        return expr
    nodes = all_intermediates([expr])
    if nodes:
        for node in nodes:
            if node in inter_memo:
                continue
            local_rule: Dict[Any, Any] = dict(sym_rule)
            local_rule.update(inter_memo)
            new_def = node.expr.xreplace(local_rule)
            new_name = inter_rename(node.name)
            inter_memo[node] = Intermediate(
                new_name,
                new_def,
                _auto=new_name.startswith(AUTO_PREFIX),
            )
    full_rule: Dict[Any, Any] = dict(sym_rule)
    full_rule.update(inter_memo)
    return expr.xreplace(full_rule) if full_rule else expr


def _inline_intermediates(expr: Expr) -> Expr:
    """Recursively inline all ``Intermediate`` atoms inside ``expr``."""
    if not isinstance(expr, sp.Basic):
        return expr
    nodes = all_intermediates([expr])
    if not nodes:
        return expr
    expanded: Dict[Intermediate, Expr] = {}
    for node in nodes:
        expanded[node] = node.expr.xreplace(expanded)
    return expr.xreplace(expanded)


def _canonical_expr_text(expr: Any) -> str:
    """Deterministic canonical string of an expression with intermediates reduced."""
    if not isinstance(expr, sp.Basic):
        return repr(expr)
    children = direct_children(expr)
    reduced = expr.xreplace({c: Symbol(c.name, real=True) for c in children}) if children else expr
    if isinstance(reduced, sp.Basic):
        rule = {
            s: Symbol(s.name, real=True)
            for s in sorted(
                reduced.free_symbols,
                key=lambda s: (str(getattr(s, "name", s)), str(s)),
            )
            if isinstance(s, Symbol) and type(s) is not Symbol
        }
        if rule:
            reduced = reduced.xreplace(rule)
    return sp.srepr(reduced)


def _scalar_default(val: Any, fallback: float = 1.0) -> float:
    if val is None:
        return float(fallback)
    arr = np.asarray(val, dtype=np.float64).ravel()
    if arr.size == 0:
        return float(fallback)
    v0 = float(arr[0])
    if np.isfinite(v0):
        return v0
    return float(fallback)


def _int_scalar_default(val: Any, fallback: int = 0) -> int:
    if val is None:
        return int(fallback)
    arr = np.asarray(val, dtype=np.int64).ravel()
    if arr.size == 0:
        return int(fallback)
    return int(arr[0])


# Thread-safe cache of 1-unit (Equations, Vars) systems keyed by template structural_key.
_TEMPLATE_UNIT_CACHE_LOCK = threading.Lock()
_TEMPLATE_UNIT_CACHE: Dict[str, Tuple[Any, Any]] = {}


def clear_template_unit_cache() -> None:
    """Clear the cached 1-unit symbolic template ``(Equations, Vars)`` systems."""
    with _TEMPLATE_UNIT_CACHE_LOCK:
        _TEMPLATE_UNIT_CACHE.clear()


class DeviceTemplate:
    """Reusable single-unit (``n = 1``) symbolic template for a homogeneous device type.

    A ``DeviceTemplate`` defines the scalar equations/ODEs, local variable
    ordering, local float64/int64 parameter ordering, default scatter-add flags,
    and mass-matrix diagonal weights for ONE unit of a device class (e.g.
    ``GENROU``, ``IEEEX1``, ``TGOV1``, ``z_load``, ``heat_pipe``).

    Single-unit differentiation and ``FormJac`` run at most ONCE per
    :attr:`structural_key` across all cases and unit counts.
    """

    def __init__(
        self,
        device_type: str,
        eqns: Sequence[Eqn],
        *,
        var_names: Optional[Sequence[str]] = None,
        param_names: Optional[Sequence[str]] = None,
        iparam_names: Optional[Sequence[str]] = None,
        eqn_accumulate: Optional[Sequence[bool]] = None,
        mass_diag: Optional[Sequence[float]] = None,
        var_defaults: Optional[Mapping[str, float]] = None,
        param_defaults: Optional[Mapping[str, Any]] = None,
        iparam_defaults: Optional[Mapping[str, int]] = None,
        meta: Optional[Mapping[str, Any]] = None,
    ) -> None:
        if not isinstance(device_type, str) or not device_type.strip():
            raise ValueError(f"device_type must be a non-empty string, got {device_type!r}")
        if not eqns:
            raise ValueError(f"DeviceTemplate {device_type!r} requires at least one Eqn/Ode")

        self.device_type: str = str(device_type)
        self.eqns: Tuple[Eqn, ...] = tuple(eqns)
        self.eqn_names: Tuple[str, ...] = tuple(e.name for e in self.eqns)
        if len(set(self.eqn_names)) != len(self.eqn_names):
            raise ValueError(f"Duplicate equation names in DeviceTemplate {device_type!r}: {self.eqn_names}")

        # Collect symbols across all equations and intermediates in deterministic order.
        inferred_vars: List[str] = []
        inferred_params: List[str] = []
        inferred_iparams: List[str] = []
        seen_v: set[str] = set()
        seen_p: set[str] = set()
        seen_ip: set[str] = set()

        for eq in self.eqns:
            if isinstance(eq, Ode):
                dv = eq.diff_var
                if not isinstance(dv, iVar):
                    raise TypeError(
                        f"DeviceTemplate {device_type!r}: Ode {eq.name!r} diff_var must be scalar iVar, "
                        f"got {type(dv).__name__} ({dv!r})"
                    )
                if dv.name not in seen_v:
                    seen_v.add(dv.name)
                    inferred_vars.append(dv.name)
            for sname, sym in sorted(eq.SYMBOLS.items()):
                if isinstance(sym, iVar):
                    if sname not in seen_v:
                        seen_v.add(sname)
                        inferred_vars.append(sname)
                elif isinstance(sym, idx):
                    if sname not in seen_ip:
                        seen_ip.add(sname)
                        inferred_iparams.append(sname)
                elif isinstance(sym, Para):
                    if _is_int_dtype(getattr(sym, "_solverz_dtype", float)):
                        if sname not in seen_ip:
                            seen_ip.add(sname)
                            inferred_iparams.append(sname)
                    else:
                        if sname not in seen_p:
                            seen_p.add(sname)
                            inferred_params.append(sname)
                elif isinstance(sym, (IdxVar, IdxPara)):
                    raise TypeError(
                        f"DeviceTemplate {device_type!r}: equation {eq.name!r} holds indexed symbol "
                        f"{sym!r}; normalize template equations to bare scalar symbols"
                    )

        if var_names is not None:
            vlist = [str(v) for v in var_names]
            missing_v = [v for v in inferred_vars if v not in vlist]
            if missing_v:
                raise ValueError(
                    f"DeviceTemplate {device_type!r}: var_names missing referenced vars {missing_v}"
                )
            self.var_names: Tuple[str, ...] = tuple(vlist)
        else:
            self.var_names = tuple(inferred_vars)

        if param_names is not None:
            plist = [str(p) for p in param_names]
            missing_p = [p for p in inferred_params if p not in plist]
            if missing_p:
                raise ValueError(
                    f"DeviceTemplate {device_type!r}: param_names missing referenced params {missing_p}"
                )
            self.param_names: Tuple[str, ...] = tuple(plist)
        else:
            self.param_names = tuple(inferred_params)

        if iparam_names is not None:
            iplist = [str(p) for p in iparam_names]
            missing_ip = [p for p in inferred_iparams if p not in iplist]
            if missing_ip:
                raise ValueError(
                    f"DeviceTemplate {device_type!r}: iparam_names missing referenced iparams {missing_ip}"
                )
            self.iparam_names: Tuple[str, ...] = tuple(iplist)
        else:
            self.iparam_names = tuple(inferred_iparams)

        self.ode_mask: Tuple[bool, ...] = tuple(isinstance(e, Ode) for e in self.eqns)
        self.ode_diff_vars: Tuple[Optional[str], ...] = tuple(
            e.diff_var.name if isinstance(e, Ode) else None for e in self.eqns
        )

        if eqn_accumulate is None:
            self.eqn_accumulate: Tuple[bool, ...] = tuple(False for _ in self.eqns)
        else:
            acc = tuple(bool(x) for x in eqn_accumulate)
            if len(acc) != len(self.eqns):
                raise ValueError(
                    f"eqn_accumulate length {len(acc)} != n_eqns {len(self.eqns)}"
                )
            for e_idx, (is_ode, is_acc) in enumerate(zip(self.ode_mask, acc)):
                if is_ode and is_acc:
                    raise ValueError(
                        f"Ode equation {self.eqn_names[e_idx]!r} cannot use eqn_accumulate=True"
                    )
            self.eqn_accumulate = acc

        if mass_diag is None:
            self.mass_diag: Tuple[float, ...] = tuple(1.0 if is_ode else 0.0 for is_ode in self.ode_mask)
        else:
            md = tuple(float(x) for x in mass_diag)
            if len(md) != len(self.eqns):
                raise ValueError(f"mass_diag length {len(md)} != n_eqns {len(self.eqns)}")
            self.mass_diag = md

        self.intermediates: Tuple[Intermediate, ...] = tuple(
            all_intermediates([e.RHS for e in self.eqns])
        )
        self.var_defaults: Dict[str, float] = {
            v: _scalar_default((var_defaults or {}).get(v), 1.0) for v in self.var_names
        }
        self.param_defaults: Dict[str, float] = {
            p: _scalar_default((param_defaults or {}).get(p), 1.0) for p in self.param_names
        }
        self.iparam_defaults: Dict[str, int] = {
            p: _int_scalar_default((iparam_defaults or {}).get(p), 0) for p in self.iparam_names
        }
        self.meta: Dict[str, Any] = dict(meta or {})
        self.structural_key: str = self._compute_structural_key()

    @property
    def n_eqns(self) -> int:
        return len(self.eqns)

    @property
    def n_vars(self) -> int:
        return len(self.var_names)

    @property
    def n_params(self) -> int:
        return len(self.param_names)

    @property
    def n_iparams(self) -> int:
        return len(self.iparam_names)

    @property
    def has_odes(self) -> bool:
        return any(self.ode_mask)

    def _compute_structural_key(self) -> str:
        h = hashlib.sha256()
        lines = [
            f"device_type={self.device_type}",
            f"vars={','.join(self.var_names)}",
            f"params={','.join(self.param_names)}",
            f"iparams={','.join(self.iparam_names)}",
        ]
        for e, is_ode, dv, acc, md in zip(
            self.eqns, self.ode_mask, self.ode_diff_vars, self.eqn_accumulate, self.mass_diag
        ):
            kind = "Ode" if is_ode else "Eqn"
            lines.append(
                f"{kind}|{e.name}|{dv or '-'}|acc={int(acc)}|m={md!r}|{_canonical_expr_text(e.RHS)}"
            )
        for inter in self.intermediates:
            lines.append(f"Inter|{inter.name}|{_canonical_expr_text(inter.expr)}")
        h.update("\n".join(lines).encode("utf-8"))
        return h.hexdigest()

    @classmethod
    def from_model(
        cls,
        device_type: str,
        model: Any,
        *,
        strip_suffix: Optional[str] = None,
        eqn_accumulate: Optional[Mapping[str, bool] | Sequence[bool]] = None,
        mass_diag: Optional[Mapping[str, float] | Sequence[float]] = None,
        meta: Optional[Mapping[str, Any]] = None,
    ) -> "DeviceTemplate":
        """Build a canonical 1-unit ``DeviceTemplate`` from a Solverz ``Model``.

        Optionally strips a trailing instance suffix (e.g. ``'_gen'``) from all
        variable, parameter, intermediate, and equation names so the resulting
        template is completely instance-name-independent.
        """
        raw_vars: Dict[str, Var] = {}
        raw_params: Dict[str, ParamBase] = {}
        raw_eqns: List[Eqn] = []

        for _, obj in vars(model).items():
            if isinstance(obj, Var):
                raw_vars[obj.name] = obj
            elif isinstance(obj, ParamBase):
                raw_params[obj.name] = obj
            elif isinstance(obj, Eqn):
                raw_eqns.append(obj)

        if not raw_eqns:
            raise ValueError(f"Model for DeviceTemplate {device_type!r} contains no equations")

        # Build canonical bare scalar symbols for every symbol appearing in raw_eqns.
        sym_rule: Dict[Any, Any] = {}
        var_defaults: Dict[str, float] = {}
        param_defaults: Dict[str, float] = {}
        iparam_defaults: Dict[str, int] = {}
        var_order: List[str] = []
        param_order: List[str] = []
        iparam_order: List[str] = []

        def _reg_var(orig_sym: iVar) -> iVar:
            bare = _strip_suffix(orig_sym.name, strip_suffix)
            if bare not in var_defaults:
                var_order.append(bare)
                vobj = raw_vars.get(orig_sym.name)
                val = vobj.value if vobj is not None else orig_sym.value
                var_defaults[bare] = _scalar_default(val, 1.0)
            fresh = iVar(bare, value=np.array([var_defaults[bare]], dtype=np.float64), dim=1)
            return fresh

        def _reg_param(orig_sym: Union[Para, idx]) -> Union[Para, idx]:
            bare = _strip_suffix(orig_sym.name, strip_suffix)
            pobj = raw_params.get(orig_sym.name)
            is_int = isinstance(orig_sym, idx) or isinstance(pobj, IdxParam) or _is_int_dtype(
                getattr(pobj, "dtype", getattr(orig_sym, "_solverz_dtype", float))
            )
            if is_int:
                if bare not in iparam_defaults:
                    iparam_order.append(bare)
                    val = pobj.get_v_t(0) if isinstance(pobj, ParamBase) else orig_sym.value
                    iparam_defaults[bare] = _int_scalar_default(val, 0)
                if isinstance(orig_sym, idx) or isinstance(pobj, IdxParam):
                    return idx(bare, value=np.array([iparam_defaults[bare]], dtype=np.int64))
                p_sym = Para(bare, value=np.array([iparam_defaults[bare]], dtype=np.int64), dim=1)
                p_sym._solverz_dtype = int
                return p_sym
            if bare not in param_defaults:
                param_order.append(bare)
                val = pobj.get_v_t(0) if isinstance(pobj, ParamBase) else orig_sym.value
                param_defaults[bare] = _scalar_default(val, 1.0)
            return Para(bare, value=np.array([param_defaults[bare]], dtype=np.float64), dim=1)

        # Preserve model Var/Param declaration order for deterministic slot ordering.
        for vname, vobj in raw_vars.items():
            sym_rule[vobj.symbol] = _reg_var(vobj.symbol)
        for pname, pobj in raw_params.items():
            if getattr(pobj, "sparse", False) and getattr(pobj, "dim", 1) == 2:
                continue
            sym_rule[pobj.symbol] = _reg_param(pobj.symbol)

        # Also catch any external symbol referenced by equations (e.g. omega_coi).
        for eq in raw_eqns:
            syms_to_check = [sym for _, sym in sorted(eq.SYMBOLS.items())]
            if isinstance(eq, Ode):
                syms_to_check.append(eq.diff_var)
            for sym in syms_to_check:
                if sym in sym_rule:
                    continue
                if isinstance(sym, iVar):
                    sym_rule[sym] = _reg_var(sym)
                elif isinstance(sym, (Para, idx)):
                    sym_rule[sym] = _reg_param(sym)

        inter_memo: Dict[Intermediate, Intermediate] = {}
        norm_eqns: List[Eqn] = []
        used_vars: set[str] = set()
        used_params: set[str] = set()
        used_iparams: set[str] = set()

        for eq in raw_eqns:
            bare_eq_name = _strip_suffix(eq.name, strip_suffix)
            new_rhs = _rewrite_expr_with_intermediates(
                eq.RHS,
                sym_rule,
                lambda nm: _strip_suffix(nm, strip_suffix),
                inter_memo,
            )
            if isinstance(eq, Ode):
                dv = sym_rule[eq.diff_var]
                new_eq: Eqn = Ode(bare_eq_name, new_rhs, dv)
                used_vars.add(dv.name)
            else:
                new_eq = Eqn(bare_eq_name, new_rhs)
            new_eq.source = getattr(eq, "source", None)
            norm_eqns.append(new_eq)
            for sname, sym in new_eq.SYMBOLS.items():
                if isinstance(sym, iVar):
                    used_vars.add(sname)
                elif isinstance(sym, idx) or (
                    isinstance(sym, Para) and _is_int_dtype(getattr(sym, "_solverz_dtype", float))
                ):
                    used_iparams.add(sname)
                elif isinstance(sym, Para):
                    used_params.add(sname)

        # Filter var/param orders strictly to referenced symbols.
        final_vars = [v for v in var_order if v in used_vars]
        final_params = [p for p in param_order if p in used_params]
        final_iparams = [p for p in iparam_order if p in used_iparams]

        acc_seq: Optional[List[bool]] = None
        if isinstance(eqn_accumulate, Mapping):
            acc_seq = [bool(eqn_accumulate.get(e.name, False)) for e in norm_eqns]
        elif eqn_accumulate is not None:
            acc_seq = [bool(x) for x in eqn_accumulate]

        md_seq: Optional[List[float]] = None
        if isinstance(mass_diag, Mapping):
            md_seq = [
                float(mass_diag.get(e.name, 1.0 if isinstance(e, Ode) else 0.0))
                for e in norm_eqns
            ]
        elif mass_diag is not None:
            md_seq = [float(x) for x in mass_diag]

        return cls(
            device_type=device_type,
            eqns=norm_eqns,
            var_names=final_vars,
            param_names=final_params,
            iparam_names=final_iparams,
            eqn_accumulate=acc_seq,
            mass_diag=md_seq,
            var_defaults=var_defaults,
            param_defaults=param_defaults,
            iparam_defaults=iparam_defaults,
            meta=meta,
        )

    @classmethod
    def from_eqns(
        cls,
        device_type: str,
        eqns: Sequence[Eqn],
        *,
        vars: Optional[Sequence[Union[str, Var, iVar]]] = None,
        params: Optional[Sequence[Union[str, ParamBase, Para]]] = None,
        iparams: Optional[Sequence[Union[str, ParamBase, idx, Para]]] = None,
        eqn_accumulate: Optional[Sequence[bool]] = None,
        mass_diag: Optional[Sequence[float]] = None,
        meta: Optional[Mapping[str, Any]] = None,
    ) -> "DeviceTemplate":
        """Convenience constructor accepting ``Eqn``/``Ode`` objects plus optional ``Var``/``Param``s."""
        var_names: Optional[List[str]] = None
        var_defaults: Dict[str, float] = {}
        if vars is not None:
            var_names = []
            for v in vars:
                if isinstance(v, str):
                    var_names.append(v)
                else:
                    var_names.append(v.name)
                    if getattr(v, "value", None) is not None:
                        var_defaults[v.name] = _scalar_default(v.value, 1.0)

        param_names: Optional[List[str]] = None
        param_defaults: Dict[str, float] = {}
        if params is not None:
            param_names = []
            for p in params:
                if isinstance(p, str):
                    param_names.append(p)
                else:
                    param_names.append(p.name)
                    val = p.get_v_t(0) if isinstance(p, ParamBase) else getattr(p, "value", None)
                    if val is not None:
                        param_defaults[p.name] = _scalar_default(val, 1.0)

        iparam_names: Optional[List[str]] = None
        iparam_defaults: Dict[str, int] = {}
        if iparams is not None:
            iparam_names = []
            for p in iparams:
                if isinstance(p, str):
                    iparam_names.append(p)
                else:
                    iparam_names.append(p.name)
                    val = p.get_v_t(0) if isinstance(p, ParamBase) else getattr(p, "value", None)
                    if val is not None:
                        iparam_defaults[p.name] = _int_scalar_default(val, 0)

        return cls(
            device_type=device_type,
            eqns=eqns,
            var_names=var_names,
            param_names=param_names,
            iparam_names=iparam_names,
            eqn_accumulate=eqn_accumulate,
            mass_diag=mass_diag,
            var_defaults=var_defaults,
            param_defaults=param_defaults,
            iparam_defaults=iparam_defaults,
            meta=meta,
        )

    def build_unit_model(self) -> Any:
        """Construct a fresh 1-unit Solverz ``Model`` for lowering/differentiation."""
        from Solverz.model.basic import Model

        m = Model()
        for vname in self.var_names:
            setattr(m, vname, Var(vname, np.array([self.var_defaults[vname]], dtype=np.float64)))
        for pname in self.param_names:
            setattr(m, pname, Param(pname, np.array([self.param_defaults[pname]], dtype=np.float64)))
        for ipname in self.iparam_names:
            setattr(
                m,
                ipname,
                IdxParam(ipname, np.array([self.iparam_defaults[ipname]], dtype=np.int64)),
            )
        for eq in self.eqns:
            setattr(m, eq.name, eq)
        return m

    def get_unit_system(self) -> Tuple[Any, Any]:
        """Return cached 1-unit ``(Equations, Vars)`` with ``FormJac`` already computed."""
        with _TEMPLATE_UNIT_CACHE_LOCK:
            cached = _TEMPLATE_UNIT_CACHE.get(self.structural_key)
        if cached is not None:
            return cached

        import warnings

        m = self.build_unit_model()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            eqs, y0 = m.create_instance(
                eqn_sequence=list(self.eqn_names),
                var_sequence=list(self.var_names),
            )
            eqs.FormJac(y0)
        with _TEMPLATE_UNIT_CACHE_LOCK:
            _TEMPLATE_UNIT_CACHE[self.structural_key] = (eqs, y0)
        return eqs, y0

    def __repr__(self) -> str:
        return (
            f"DeviceTemplate(device_type={self.device_type!r}, "
            f"n_eqns={self.n_eqns}, n_vars={self.n_vars}, n_params={self.n_params})"
        )


def _normalize_binding(
    binding: Any,
    n_units: int,
    *,
    label: str,
) -> BindingSpec:
    """Normalize a user-supplied variable or parameter binding into ``(parent_name, selector)``."""
    if isinstance(binding, (Var, ParamBase)):
        return (binding.name, None)
    if isinstance(binding, str):
        return (binding, None)
    if isinstance(binding, (IdxVar, IdxPara)):
        idx_obj = binding.index
        if isinstance(idx_obj, slice):
            return (binding.name0, idx_obj)
        if isinstance(idx_obj, (int, np.integer)):
            return (binding.name0, np.full(n_units, int(idx_obj), dtype=np.int32))
        if isinstance(idx_obj, (list, tuple, np.ndarray)):
            arr = np.asarray(idx_obj, dtype=np.int32).ravel()
            if arr.size != n_units:
                raise ValueError(f"{label}: index length {arr.size} != n_units {n_units}")
            return (binding.name0, arr)
        raise TypeError(f"{label}: unsupported indexed binding {binding!r}")
    if isinstance(binding, tuple) and len(binding) == 2:
        raw_parent, sel = binding
        parent_name = raw_parent.name if isinstance(raw_parent, (Var, ParamBase, iVar, Para, idx)) else str(raw_parent)
        if sel is None:
            return (parent_name, None)
        if isinstance(sel, slice):
            return (parent_name, sel)
        if isinstance(sel, (int, np.integer)):
            return (parent_name, np.full(n_units, int(sel), dtype=np.int32))
        arr = np.asarray(sel, dtype=np.int32).ravel()
        if arr.size != n_units:
            raise ValueError(f"{label}: selector length {arr.size} != n_units {n_units}")
        arr_ro = np.ascontiguousarray(arr, dtype=np.int32).copy()
        arr_ro.flags.writeable = False
        return (parent_name, arr_ro)
    raise TypeError(f"{label}: unsupported binding specification {binding!r}")


class DeviceBlock:
    """First-class SoA homogeneous device block representing ``n_units`` instances.

    Parameters
    ----------
    name : str
        Unique identifier of this block inside the parent :class:`Solverz.Model`.
    template : DeviceTemplate or Model
        Single-unit symbolic template describing the device's local equations.
    n_units : int
        Number of homogeneous device instances (``>= 0``).
    var_bindings : Mapping[str, Any]
        Maps each local variable name in ``template.var_names`` to a parent
        ``Var``, parent variable name, ``(parent_name, slice)``, or
        ``(parent_name, int_index_array)``.
    param_bindings : Mapping[str, Any], optional
        Maps each local float64 parameter name in ``template.param_names`` to a
        parent ``Param``/name/``(name, selector)`` (unless supplied via
        ``const_param_tables``).
    iparam_bindings : Mapping[str, Any], optional
        Maps each local int64 parameter name in ``template.iparam_names`` to a
        parent ``IdxParam``/int ``Param``/name/``(name, selector)``.
    const_param_tables : Mapping[str, array_like], optional
        Inline constant per-unit float64 tables (shape ``(n_units,)``) for local
        parameters not bound to a mutable parent ``Param``.
    eqn_names : Sequence[str] or Mapping[str, str], optional
        Parent equation names for each owned (non-accumulating) local equation.
        Defaults to ``f"{local_eqn}_{name}"`` (or bare ``local_eqn`` if unique).
    eqn_accumulate : Sequence[bool] or Mapping[str, bool], optional
        Per-equation scatter-add flags overriding ``template.eqn_accumulate``.
    eqn_target_maps : Mapping[str, tuple[str, array_like]], optional
        For every local equation with ``eqn_accumulate == True``, maps
        ``local_eqn_name -> (target_parent_eqn_name, local_row_indices)`` where
        ``local_row_indices`` has length ``n_units`` (``-1`` to skip a unit).
        Alternatively, raw global equation indices may be passed as
        ``(None, global_row_indices)``.
    mass_diag : Sequence[float] or Mapping[str, float], optional
        Optional override of ``template.mass_diag``.
    source : dict, optional
        Provenance dictionary matching ``Solverz.stamp_source``.
    """

    def __init__(
        self,
        name: str,
        template: DeviceTemplate,
        n_units: int,
        var_bindings: Mapping[str, Any],
        param_bindings: Optional[Mapping[str, Any]] = None,
        *,
        iparam_bindings: Optional[Mapping[str, Any]] = None,
        const_param_tables: Optional[Mapping[str, Any]] = None,
        eqn_names: Optional[Union[Sequence[str], Mapping[str, str]]] = None,
        eqn_accumulate: Optional[Union[Sequence[bool], Mapping[str, bool]]] = None,
        eqn_target_maps: Optional[Mapping[str, Tuple[Optional[str], Any]]] = None,
        mass_diag: Optional[Union[Sequence[float], Mapping[str, float]]] = None,
        source: Optional[Dict[str, Any]] = None,
        meta: Optional[Mapping[str, Any]] = None,
    ) -> None:
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"DeviceBlock name must be a non-empty string, got {name!r}")
        if not isinstance(template, DeviceTemplate):
            raise TypeError(f"template must be a DeviceTemplate, got {type(template).__name__}")
        n = int(n_units)
        if n < 0:
            raise ValueError(f"DeviceBlock {name!r}: n_units must be >= 0, got {n}")

        self.name: str = str(name)
        self.template: DeviceTemplate = template
        self.device_type: str = template.device_type
        self.n_units: int = n
        self.source: Optional[Dict[str, Any]] = dict(source) if isinstance(source, dict) else source
        self.meta: Dict[str, Any] = dict(meta or {})

        # Normalize variable bindings
        self.var_bindings: Dict[str, BindingSpec] = {}
        for vname in template.var_names:
            if vname not in var_bindings:
                raise KeyError(
                    f"DeviceBlock {name!r} ({self.device_type}): missing var binding for {vname!r}"
                )
            self.var_bindings[vname] = _normalize_binding(
                var_bindings[vname], n, label=f"DeviceBlock {name!r} var {vname!r}"
            )

        # Normalize inline constant param tables
        self.const_param_tables: Dict[str, np.ndarray] = {}
        for pname, arr_like in (const_param_tables or {}).items():
            arr = np.asarray(arr_like, dtype=np.float64).ravel()
            if arr.size == 1 and n > 1:
                arr = np.full(n, float(arr[0]), dtype=np.float64)
            elif arr.size != n:
                raise ValueError(
                    f"DeviceBlock {name!r}: const_param_tables[{pname!r}] length {arr.size} != n_units {n}"
                )
            arr_ro = np.ascontiguousarray(arr, dtype=np.float64).copy()
            arr_ro.flags.writeable = False
            self.const_param_tables[str(pname)] = arr_ro

        # Normalize float64 parameter bindings
        pbind = param_bindings or {}
        self.param_bindings: Dict[str, BindingSpec] = {}
        for pname in template.param_names:
            if pname in pbind:
                self.param_bindings[pname] = _normalize_binding(
                    pbind[pname], n, label=f"DeviceBlock {name!r} param {pname!r}"
                )
            elif pname not in self.const_param_tables:
                raise KeyError(
                    f"DeviceBlock {name!r} ({self.device_type}): missing param binding or "
                    f"const_param_tables entry for {pname!r}"
                )

        # Normalize int64 index-parameter bindings
        ipbind = iparam_bindings or {}
        self.iparam_bindings: Dict[str, BindingSpec] = {}
        for ipname in template.iparam_names:
            if ipname not in ipbind:
                raise KeyError(
                    f"DeviceBlock {name!r} ({self.device_type}): missing iparam binding for {ipname!r}"
                )
            self.iparam_bindings[ipname] = _normalize_binding(
                ipbind[ipname], n, label=f"DeviceBlock {name!r} iparam {ipname!r}"
            )

        # Resolve eqn_accumulate
        if eqn_accumulate is None:
            acc = template.eqn_accumulate
        elif isinstance(eqn_accumulate, Mapping):
            acc = tuple(
                bool(eqn_accumulate.get(ename, template.eqn_accumulate[i]))
                for i, ename in enumerate(template.eqn_names)
            )
        else:
            acc = tuple(bool(x) for x in eqn_accumulate)
            if len(acc) != template.n_eqns:
                raise ValueError(
                    f"DeviceBlock {name!r}: eqn_accumulate length {len(acc)} != {template.n_eqns}"
                )
        for e_idx, (is_ode, is_acc) in enumerate(zip(template.ode_mask, acc)):
            if is_ode and is_acc:
                raise ValueError(
                    f"DeviceBlock {name!r}: Ode {template.eqn_names[e_idx]!r} cannot scatter-add"
                )
        self.eqn_accumulate: Tuple[bool, ...] = acc

        # Resolve eqn_target_maps for scatter-add equations
        raw_tmaps = eqn_target_maps or {}
        self.eqn_target_maps: Dict[str, Tuple[Optional[str], np.ndarray]] = {}
        for e_idx, ename in enumerate(template.eqn_names):
            if not self.eqn_accumulate[e_idx]:
                continue
            if ename not in raw_tmaps:
                raise KeyError(
                    f"DeviceBlock {name!r}: scatter-add eqn {ename!r} requires eqn_target_maps entry"
                )
            tgt_name, raw_idx = raw_tmaps[ename]
            if isinstance(tgt_name, Eqn):
                tgt_name = tgt_name.name
            idx_arr = np.asarray(raw_idx, dtype=np.int32).ravel()
            if idx_arr.size != n:
                raise ValueError(
                    f"DeviceBlock {name!r}: eqn_target_maps[{ename!r}] length {idx_arr.size} != n_units {n}"
                )
            idx_ro = np.ascontiguousarray(idx_arr, dtype=np.int32).copy()
            idx_ro.flags.writeable = False
            self.eqn_target_maps[ename] = (None if tgt_name is None else str(tgt_name), idx_ro)

        # Resolve parent equation names for owned rows
        if eqn_names is None:
            resolved_names = tuple(f"{ename}_{self.name}" for ename in template.eqn_names)
        elif isinstance(eqn_names, Mapping):
            resolved_names = tuple(
                str(eqn_names.get(ename, f"{ename}_{self.name}")) for ename in template.eqn_names
            )
        else:
            resolved_names = tuple(str(x) for x in eqn_names)
            if len(resolved_names) != template.n_eqns:
                raise ValueError(
                    f"DeviceBlock {name!r}: eqn_names length {len(resolved_names)} != {template.n_eqns}"
                )
        self.eqn_names: Tuple[str, ...] = resolved_names

        # Resolve mass_diag
        if mass_diag is None:
            self.mass_diag: Tuple[float, ...] = template.mass_diag
        elif isinstance(mass_diag, Mapping):
            self.mass_diag = tuple(
                float(mass_diag.get(ename, template.mass_diag[i]))
                for i, ename in enumerate(template.eqn_names)
            )
        else:
            md = tuple(float(x) for x in mass_diag)
            if len(md) != template.n_eqns:
                raise ValueError(
                    f"DeviceBlock {name!r}: mass_diag length {len(md)} != {template.n_eqns}"
                )
            self.mass_diag = md

        # Cache of parent symbol names referenced by this block
        self._referenced_var_names: Tuple[str, ...] = tuple(
            dict.fromkeys(parent for parent, _ in self.var_bindings.values())
        )
        self._referenced_param_names: Tuple[str, ...] = tuple(
            dict.fromkeys(
                [parent for parent, _ in self.param_bindings.values()]
                + [parent for parent, _ in self.iparam_bindings.values()]
            )
        )

    @property
    def has_odes(self) -> bool:
        return any(
            is_ode and not is_acc
            for is_ode, is_acc in zip(self.template.ode_mask, self.eqn_accumulate)
        )

    @property
    def has_accumulate(self) -> bool:
        return any(self.eqn_accumulate)

    @property
    def owned_eqn_indices(self) -> Tuple[int, ...]:
        return tuple(i for i, acc in enumerate(self.eqn_accumulate) if not acc)

    @property
    def owned_eqn_names(self) -> Tuple[str, ...]:
        return tuple(self.eqn_names[i] for i in self.owned_eqn_indices)

    @property
    def referenced_var_names(self) -> Tuple[str, ...]:
        return self._referenced_var_names

    @property
    def referenced_param_names(self) -> Tuple[str, ...]:
        return self._referenced_param_names

    # ------------------------------------------------------------------ #
    # SoA index resolution into parent Addresses / ParamSpecs
    # ------------------------------------------------------------------ #
    def _resolve_selector(
        self,
        sel: Union[None, slice, np.ndarray],
        parent_len: int,
        *,
        base_offset: int = 0,
        allow_broadcast_scalar: bool = True,
        label: str = "",
    ) -> np.ndarray:
        n = self.n_units
        if n == 0:
            return np.zeros(0, dtype=np.int32)
        if sel is None:
            if parent_len == n:
                return np.arange(base_offset, base_offset + n, dtype=np.int32)
            if allow_broadcast_scalar and parent_len == 1:
                return np.full(n, base_offset, dtype=np.int32)
            raise ValueError(
                f"{label}: parent length {parent_len} does not match n_units={n}"
                + (" (or broadcast scalar 1)" if allow_broadcast_scalar else "")
            )
        if isinstance(sel, slice):
            start, stop, step = sel.indices(parent_len)
            arr = np.arange(start, stop, step, dtype=np.int32)
            if arr.size != n:
                raise ValueError(
                    f"{label}: slice {sel!r} on length {parent_len} yields {arr.size} != n_units={n}"
                )
            return arr + np.int32(base_offset)
        idx_arr = np.asarray(sel, dtype=np.int32).ravel()
        if idx_arr.size != n:
            raise ValueError(f"{label}: index array length {idx_arr.size} != n_units={n}")
        valid = idx_arr >= 0
        if np.any(valid):
            if int(idx_arr[valid].max()) >= parent_len:
                raise ValueError(
                    f"{label}: gather index {int(idx_arr[valid].max())} >= parent length {parent_len}"
                )
        out = np.where(valid, idx_arr + np.int32(base_offset), np.int32(-1)).astype(np.int32)
        return out

    def resolve_var_offsets(self, var_address: Any) -> np.ndarray:
        """Compute ``(n_local_vars, n_units)`` int32 global variable index table."""
        n = self.n_units
        out = np.empty((self.template.n_vars, n), dtype=np.int32)
        for v_idx, vname in enumerate(self.template.var_names):
            parent_name, sel = self.var_bindings[vname]
            sl = var_address.slice(parent_name) if hasattr(var_address, "slice") else var_address[parent_name]
            start, stop = int(sl.start), int(sl.stop)
            out[v_idx, :] = self._resolve_selector(
                sel,
                stop - start,
                base_offset=start,
                allow_broadcast_scalar=True,
                label=f"DeviceBlock {self.name!r} var {vname!r} -> {parent_name!r}",
            )
        return np.ascontiguousarray(out, dtype=np.int32)

    def resolve_diff_var_global_indices(self, local_eqn_idx: int, var_address: Any) -> np.ndarray:
        """Return length-``n_units`` global column indices for the ``diff_var`` of local ODE."""
        dv_name = self.template.ode_diff_vars[local_eqn_idx]
        if dv_name is None:
            raise ValueError(f"Local equation {local_eqn_idx} in {self.name!r} is not an Ode")
        parent_name, sel = self.var_bindings[dv_name]
        sl = var_address.slice(parent_name) if hasattr(var_address, "slice") else var_address[parent_name]
        start, stop = int(sl.start), int(sl.stop)
        return self._resolve_selector(
            sel,
            stop - start,
            base_offset=start,
            allow_broadcast_scalar=False,
            label=f"DeviceBlock {self.name!r} diff_var {dv_name!r} -> {parent_name!r}",
        )

    def resolve_param_offsets(
        self,
        param_lengths: Mapping[str, int],
    ) -> Tuple[np.ndarray, Tuple[Optional[str], ...]]:
        """Compute ``(n_local_params, n_units)`` int32 local-to-parent param offset table.

        Returns ``(offsets, parent_names)`` where ``parent_names[p] is None``
        when parameter ``p`` is supplied via :attr:`const_param_tables`.
        """
        n = self.n_units
        out = np.full((self.template.n_params, n), -1, dtype=np.int32)
        pnames: List[Optional[str]] = []
        for p_idx, pname in enumerate(self.template.param_names):
            if pname in self.param_bindings:
                parent_name, sel = self.param_bindings[pname]
                pnames.append(parent_name)
                plen = int(param_lengths[parent_name])
                out[p_idx, :] = self._resolve_selector(
                    sel,
                    plen,
                    base_offset=0,
                    allow_broadcast_scalar=True,
                    label=f"DeviceBlock {self.name!r} param {pname!r} -> {parent_name!r}",
                )
            else:
                pnames.append(None)
                out[p_idx, :] = np.arange(n, dtype=np.int32)
        return np.ascontiguousarray(out, dtype=np.int32), tuple(pnames)

    def resolve_iparam_offsets(
        self,
        iparam_lengths: Mapping[str, int],
    ) -> Tuple[np.ndarray, Tuple[str, ...]]:
        """Compute ``(n_local_iparams, n_units)`` int32 local-to-parent iparam offset table."""
        n = self.n_units
        out = np.full((self.template.n_iparams, n), -1, dtype=np.int32)
        ipnames: List[str] = []
        for p_idx, ipname in enumerate(self.template.iparam_names):
            parent_name, sel = self.iparam_bindings[ipname]
            ipnames.append(parent_name)
            plen = int(iparam_lengths[parent_name])
            out[p_idx, :] = self._resolve_selector(
                sel,
                plen,
                base_offset=0,
                allow_broadcast_scalar=True,
                label=f"DeviceBlock {self.name!r} iparam {ipname!r} -> {parent_name!r}",
            )
        return np.ascontiguousarray(out, dtype=np.int32), tuple(ipnames)

    def resolve_eqn_offsets(self, eqn_address: Any) -> np.ndarray:
        """Compute ``(n_local_eqns, n_units)`` int32 global equation index table."""
        n = self.n_units
        out = np.full((self.template.n_eqns, n), -1, dtype=np.int32)
        for e_idx, local_name in enumerate(self.template.eqn_names):
            if not self.eqn_accumulate[e_idx]:
                parent_eq_name = self.eqn_names[e_idx]
                sl = (
                    eqn_address.slice(parent_eq_name)
                    if hasattr(eqn_address, "slice")
                    else eqn_address[parent_eq_name]
                )
                start, stop = int(sl.start), int(sl.stop)
                if stop - start != n:
                    raise ValueError(
                        f"DeviceBlock {self.name!r}: equation {parent_eq_name!r} length "
                        f"{stop - start} != n_units={n}"
                    )
                out[e_idx, :] = np.arange(start, stop, dtype=np.int32)
            else:
                tgt_name, raw_idx = self.eqn_target_maps[local_name]
                if tgt_name is None:
                    out[e_idx, :] = raw_idx
                else:
                    sl = (
                        eqn_address.slice(tgt_name)
                        if hasattr(eqn_address, "slice")
                        else eqn_address[tgt_name]
                    )
                    start, stop = int(sl.start), int(sl.stop)
                    out[e_idx, :] = self._resolve_selector(
                        raw_idx,
                        stop - start,
                        base_offset=start,
                        allow_broadcast_scalar=False,
                        label=f"DeviceBlock {self.name!r} scatter eqn {local_name!r} -> {tgt_name!r}",
                    )
        return np.ascontiguousarray(out, dtype=np.int32)

    # ------------------------------------------------------------------ #
    # Vectorized pure-Python/NumPy evaluation (for Equations.F / testing)
    # ------------------------------------------------------------------ #
    def eval_F_into(
        self,
        t: Any,
        y: Any,
        param_map: Mapping[str, ParamBase],
        eqn_address: Any,
        F_out: np.ndarray,
    ) -> None:
        """Evaluate all ``n_units`` residuals using vectorized NumPy into ``F_out``."""
        if self.n_units == 0:
            return
        y_arr = np.asarray(y.array if hasattr(y, "array") else y, dtype=np.float64)
        var_offsets = self.resolve_var_offsets(y.a)
        eqn_offsets = self.resolve_eqn_offsets(eqn_address)

        local_vals: Dict[str, np.ndarray] = {}
        for v_idx, vname in enumerate(self.template.var_names):
            offs = var_offsets[v_idx]
            local_vals[vname] = np.where(offs >= 0, y_arr[np.maximum(offs, 0)], 0.0)

        p_lens: Dict[str, int] = {}
        p_arrays: Dict[str, np.ndarray] = {}
        for pname in self.referenced_param_names:
            pobj = param_map[pname]
            val = pobj.get_v_t(t) if t is not None else pobj.get_v_t(0)
            arr = np.asarray(val).ravel()
            p_lens[pname] = int(arr.size)
            p_arrays[pname] = arr

        p_offsets, p_parents = self.resolve_param_offsets(p_lens)
        for p_idx, pname in enumerate(self.template.param_names):
            parent = p_parents[p_idx]
            if parent is None:
                local_vals[pname] = self.const_param_tables[pname]
            else:
                offs = p_offsets[p_idx]
                arr = p_arrays[parent].astype(np.float64, copy=False)
                local_vals[pname] = arr[offs]

        ip_offsets, ip_parents = self.resolve_iparam_offsets(p_lens)
        for ip_idx, ipname in enumerate(self.template.iparam_names):
            parent = ip_parents[ip_idx]
            offs = ip_offsets[ip_idx]
            arr = p_arrays[parent].astype(np.int64, copy=False)
            local_vals[ipname] = arr[offs]

        for e_idx, eq in enumerate(self.template.eqns):
            args = []
            for sname in eq.SYMBOLS.keys():
                if sname == "t":
                    args.append(0.0 if t is None else float(t))
                else:
                    args.append(local_vals[sname])
            res = np.asarray(eq.NUM_EQN(*args), dtype=np.float64)
            if res.ndim == 0 or res.size == 1:
                res = np.full(self.n_units, float(res.reshape(-1)[0]), dtype=np.float64)
            else:
                res = res.reshape(-1)
            rows = eqn_offsets[e_idx]
            if self.eqn_accumulate[e_idx]:
                valid = rows >= 0
                if np.any(valid):
                    np.add.at(F_out, rows[valid], res[valid])
            else:
                F_out[rows] = res

    # ------------------------------------------------------------------ #
    # Pure-Python / NumPy fallback expansion for standard Numba / inline
    # ------------------------------------------------------------------ #
    def expand_to_eqns(
        self,
        parent_vars: Optional[Mapping[str, Any]] = None,
        parent_params: Optional[Mapping[str, ParamBase]] = None,
        parent_var_lengths: Optional[Mapping[str, int]] = None,
    ) -> Tuple[List[Eqn], Dict[str, ParamBase], List[Tuple[str, np.ndarray, Expr]]]:
        """Expand this ``DeviceBlock`` into standard Solverz ``Eqn``/``Ode`` objects.

        Returns
        -------
        owned_eqns : list[Eqn]
            Standard Solverz ``Eqn``/``Ode`` objects for every owned (non-accumulating)
            template equation, preserving exact equation names and order.
        aux_params : dict[str, ParamBase]
            Any auxiliary ``Param`` / ``IdxParam`` objects synthesized for inline
            ``const_param_tables`` or non-contiguous gather index maps.
        scatter_contribs : list[tuple[str, np.ndarray, Expr]]
            For each ``eqn_accumulate == True`` template equation, a triple
            ``(target_eqn_name, target_row_indices, rhs_expr_over_n_units)`` so
            :meth:`Equations.expand_device_blocks` can fold scatter-add
            contributions into their target equations cleanly.
        """
        n = self.n_units
        pvars = parent_vars or {}
        pparams = parent_params or {}
        pvlen = parent_var_lengths or {}
        aux_params: Dict[str, ParamBase] = {}

        fallback = self.meta.get("fallback_eqns")
        if fallback is not None and not any(self.eqn_accumulate):
            return list(fallback), aux_params, []

        sym_rule: Dict[Any, Any] = {}

        def _var_len(pname: str) -> Optional[int]:
            if pname in pvlen:
                return int(pvlen[pname])
            pobj = pvars.get(pname)
            if isinstance(pobj, (Var, iVar)) and getattr(pobj, "value", None) is not None:
                return int(np.asarray(pobj.value).size)
            return None

        def _parent_var_sym(pname: str) -> iVar:
            v = pvars.get(pname)
            if isinstance(v, Var):
                return v.symbol
            if isinstance(v, iVar):
                return v
            return iVar(pname)

        def _parent_param_sym(pname: str, is_int: bool = False) -> Union[Para, idx]:
            p = pparams.get(pname)
            if isinstance(p, ParamBase):
                return p.symbol
            if is_int:
                return idx(pname)
            return Para(pname)

        def _make_gather_matmul(local_name: str, base: iVar, parent_name: str, arr: np.ndarray) -> Any:
            plen = _var_len(parent_name)
            if plen is None:
                plen = int(arr.max()) + 1 if arr.size > 0 and arr.max() >= 0 else 1
            valid = arr >= 0
            rows = np.flatnonzero(valid).astype(np.int64)
            cols = arr[valid].astype(np.int64)
            g_mat = csc_array(
                (np.ones(rows.size, dtype=np.float64), (rows, cols)),
                shape=(int(n), int(plen)),
            )
            g_name = f"_db_gath_{self.name}_{local_name}"
            g_p = Param(g_name, g_mat, dim=2, sparse=True)
            aux_params[g_name] = g_p
            return Mat_Mul(g_p.symbol, base)

        def _param_len(pname: str) -> Optional[int]:
            pobj = pparams.get(pname)
            if isinstance(pobj, ParamBase) and getattr(pobj, "v", None) is not None:
                return int(np.asarray(pobj.v).size)
            return None

        def _bind_symbol(
            local_sym: Any,
            parent_name: str,
            sel: Union[None, slice, np.ndarray],
            *,
            is_var: bool,
            is_int: bool = False,
            force_broadcast_matmul: bool = False,
        ) -> Any:
            base = _parent_var_sym(parent_name) if is_var else _parent_param_sym(parent_name, is_int)
            # Indexing ``idx(name)[sel]`` produces ``Idxidx``, which ``Eqn.obtain_symbols``
            # and Solverz's code printers do not recognize. Use ``Para(parent_name)`` as
            # the indexing base so indexed integer parameters remain ``IdxPara`` while
            # unindexed/full-length references keep ``idx(parent_name)``.
            index_base = Para(parent_name) if (not is_var and isinstance(base, idx)) else base
            if sel is None:
                if is_var and force_broadcast_matmul and n > 1 and _var_len(parent_name) == 1:
                    return _make_gather_matmul(
                        local_sym.name, base, parent_name, np.zeros(n, dtype=np.int64)
                    )
                return base
            if isinstance(sel, slice):
                if not is_var:
                    plen = _param_len(parent_name)
                    if plen is not None and sel.indices(plen) == (0, plen, 1):
                        return base
                return index_base[sel]
            arr = np.asarray(sel, dtype=np.int64).ravel()
            if arr.size == 0:
                return base
            if np.all(arr == arr[0]):
                if is_var and force_broadcast_matmul and n > 1:
                    return _make_gather_matmul(local_sym.name, base, parent_name, arr)
                # Constant scalar broadcast (e.g. omega_coi[0])
                plen = _var_len(parent_name) if is_var else _param_len(parent_name)
                if plen == 1 and int(arr[0]) == 0:
                    return base
                return index_base[int(arr[0])]
            # Check if contiguous slice a:b
            diffs = np.diff(arr)
            if arr.size > 1 and np.all(diffs == 1):
                a0, a1 = int(arr[0]), int(arr[-1]) + 1
                if not is_var:
                    plen = _param_len(parent_name)
                    if plen is not None and a0 == 0 and a1 == plen:
                        return base
                return index_base[slice(a0, a1)]
            # General gather for Var -> sparse 0-1 gather matrix Mat_Mul(P_gather, base)
            # so Solverz FormJac / inline / module backends differentiate cleanly.
            if is_var:
                return _make_gather_matmul(local_sym.name, base, parent_name, arr)
            # General gather for Param / IdxParam via IdxParam selector
            aux_name = f"_db_idx_{self.name}_{local_sym.name}"
            aux_p = IdxParam(aux_name, arr.copy())
            aux_params[aux_name] = aux_p
            return index_base[aux_p.symbol]

        # Determine per-equation whether sparse Mat_Mul gather/scatter is used.
        # Only equations that actually contain a Mat_Mul need length-1 broadcast
        # Vars lifted to (n, 1) Mat_Mul(ones, v) for Solverz's MixedEquationDiff.
        def _needs_gather_matmul(sel: Union[None, slice, np.ndarray]) -> bool:
            if sel is None or isinstance(sel, slice):
                return False
            arr = np.asarray(sel, dtype=np.int64).ravel()
            if arr.size <= 1 or np.all(arr == arr[0]):
                return False
            return not bool(np.all(np.diff(arr) == 1))

        gather_var_names = {
            vname
            for vname, (_, sel) in self.var_bindings.items()
            if _needs_gather_matmul(sel)
        }

        # Build replacement rules: elementwise (no broadcast Mat_Mul) and matmul-mode.
        template_syms: Dict[str, Any] = {}
        for eq in self.template.eqns:
            for sname, sym in sorted(eq.SYMBOLS.items()):
                template_syms[sname] = sym
            if isinstance(eq, Ode):
                template_syms[eq.diff_var.name] = eq.diff_var

        sym_rule_plain: Dict[Any, Any] = {}
        sym_rule_matmul: Dict[Any, Any] = {}
        for vname in self.template.var_names:
            lsym = template_syms.get(vname)
            if lsym is None:
                continue
            parent_name, sel = self.var_bindings[vname]
            sym_rule_plain[lsym] = _bind_symbol(
                lsym, parent_name, sel, is_var=True, force_broadcast_matmul=False
            )
            sym_rule_matmul[lsym] = _bind_symbol(
                lsym, parent_name, sel, is_var=True, force_broadcast_matmul=True
            )

        for pname in self.template.param_names:
            lsym = template_syms.get(pname)
            if lsym is None:
                continue
            if pname in self.param_bindings:
                parent_name, sel = self.param_bindings[pname]
                bound_p = _bind_symbol(lsym, parent_name, sel, is_var=False, is_int=False)
            else:
                aux_name = f"_db_const_{self.name}_{pname}"
                aux_p = Param(aux_name, self.const_param_tables[pname].copy())
                aux_params[aux_name] = aux_p
                bound_p = aux_p.symbol
            sym_rule_plain[lsym] = bound_p
            sym_rule_matmul[lsym] = bound_p

        for ipname in self.template.iparam_names:
            lsym = template_syms.get(ipname)
            if lsym is None:
                continue
            parent_name, sel = self.iparam_bindings[ipname]
            bound_ip = _bind_symbol(lsym, parent_name, sel, is_var=False, is_int=True)
            sym_rule_plain[lsym] = bound_ip
            sym_rule_matmul[lsym] = bound_ip

        inter_memo: Dict[Intermediate, Intermediate] = {}
        inter_suffix = f"_{self.name}"

        def _rename_inter(iname: str) -> str:
            return f"{iname}{inter_suffix}"

        owned_eqns: List[Eqn] = []
        scatter_contribs: List[Tuple[str, np.ndarray, Expr]] = []

        for e_idx, eq in enumerate(self.template.eqns):
            eq_has_gather = bool(gather_var_names & set(eq.SYMBOLS.keys()))
            if not self.eqn_accumulate[e_idx]:
                if eq_has_gather:
                    new_rhs = _inline_intermediates(eq.RHS).xreplace(sym_rule_matmul)
                else:
                    new_rhs = _rewrite_expr_with_intermediates(
                        eq.RHS, sym_rule_plain, _rename_inter, inter_memo
                    )
                parent_eq_name = self.eqn_names[e_idx]
                if isinstance(eq, Ode):
                    new_dv = sym_rule_plain[eq.diff_var]
                    expanded: Eqn = Ode(parent_eq_name, new_rhs, new_dv)
                else:
                    expanded = Eqn(parent_eq_name, new_rhs)
                expanded.source = dict(self.source) if isinstance(self.source, dict) else self.source
                owned_eqns.append(expanded)
            else:
                # Scatter-add row: inline intermediates so Mat_Mul incidence folding is legal.
                tgt_name, row_indices = self.eqn_target_maps[eq.name]
                if tgt_name is None:
                    raise ValueError(
                        f"DeviceBlock {self.name!r}: scatter-add eqn {eq.name!r} with raw global "
                        f"indices (target_eqn=None) requires a named target equation for symbolic expansion"
                    )
                inlined = _inline_intermediates(eq.RHS)
                new_rhs = inlined.xreplace(sym_rule_matmul)
                scatter_contribs.append((tgt_name, row_indices, new_rhs))

        return owned_eqns, aux_params, scatter_contribs

    def __repr__(self) -> str:
        return (
            f"DeviceBlock(name={self.name!r}, device_type={self.device_type!r}, "
            f"n_units={self.n_units}, n_local_eqns={self.template.n_eqns})"
        )


def fold_scatter_contribution(
    target_eqn: Eqn,
    target_len: int,
    row_indices: np.ndarray,
    contrib_rhs: Expr,
    n_units: int,
    inc_param_name: str,
    ones_param_name: Optional[str] = None,
) -> Tuple[Eqn, Dict[str, ParamBase]]:
    """Fold a length-``n_units`` scatter-add contribution into ``target_eqn`` via sparse ``Mat_Mul``."""
    extra_params: Dict[str, ParamBase] = {}
    valid = row_indices >= 0
    rows = row_indices[valid].astype(np.int64)
    cols = np.flatnonzero(valid).astype(np.int64)
    inc_mat = csc_array(
        (np.ones(rows.size, dtype=np.float64), (rows, cols)),
        shape=(int(target_len), int(n_units)),
    )
    inc_p = Param(inc_param_name, inc_mat, dim=2, sparse=True)
    extra_params[inc_param_name] = inc_p

    # Ensure operand has length n_units even if contrib_rhs is a scalar constant.
    operand = contrib_rhs
    if isinstance(operand, sp.Basic) and not operand.free_symbols and n_units > 1:
        oname = ones_param_name or f"{inc_param_name}_ones"
        ones_p = Param(oname, np.ones(n_units, dtype=np.float64))
        extra_params[oname] = ones_p
        operand = operand * ones_p.symbol

    # Wrap base RHS in sparse identity Mat_Mul when it has no Mat_Mul yet so
    # MixedEquationDiff differentiates linear terms (e.g. 2*u) as sparse 2*I
    # instead of a raw scalar 2.0 added to a sparse Jacobian matrix.
    base_rhs = _inline_intermediates(target_eqn.RHS)
    if not base_rhs.has(Mat_Mul):
        eye_name = f"{inc_param_name}_eye"
        idx_t = np.arange(int(target_len), dtype=np.int64)
        eye_mat = csc_array(
            (np.ones(int(target_len), dtype=np.float64), (idx_t, idx_t)),
            shape=(int(target_len), int(target_len)),
        )
        eye_p = Param(eye_name, eye_mat, dim=2, sparse=True)
        extra_params[eye_name] = eye_p
        base_rhs = Mat_Mul(eye_p.symbol, base_rhs)

    folded_rhs = base_rhs + Mat_Mul(inc_p.symbol, operand)
    if isinstance(target_eqn, Ode):
        new_eq: Eqn = Ode(target_eqn.name, folded_rhs, target_eqn.diff_var)
    else:
        new_eq = Eqn(target_eqn.name, folded_rhs)
    new_eq.source = getattr(target_eqn, "source", None)
    return new_eq, extra_params


__all__ = [
    "BindingSpec",
    "DeviceTemplate",
    "DeviceBlock",
    "clear_template_unit_cache",
    "fold_scatter_contribution",
]
