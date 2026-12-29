"""The numerical equation objects the solvers integrate.

Their residual ``F`` always accepts an ``out`` keyword, the array the
residual is written into: the in-place form of SciML's ``f!(du, u, p, t)``
in NumPy's ``out=`` spelling. A solver that owns its work arrays therefore
allocates nothing per residual evaluation, and a caller that passes no
``out`` receives a fresh array, so two residuals are never the same object.
The functions of ``made_numerical`` and of a rendered module accept ``out``
themselves; any other callable, such as a user's lambda or a module rendered
by an older Solverz, is given the keyword here by copying.
"""
from collections.abc import Mapping
import functools
import hashlib
import inspect
from typing import Callable, Dict, Optional, Tuple
import weakref

import numpy as np
from scipy.sparse import issparse


def _resolve_j_data(J: Callable, J_data: Optional[Callable]) -> Callable:
    """Return a callable returning the flat 1-D COO Jacobian data array.

    Prefers an explicit ``J_data`` callable or the ``_solverz_j_data`` fast
    path attached by Solverz's module and inline builders (which skips CSC
    assembly and returns a fresh float64 vector aligned with ``jac_pattern``).
    Falls back to calling ``J(*args).tocoo().data`` for hand-built sparse
    models.
    """
    fn = J_data if J_data is not None else getattr(J, '_solverz_j_data', None)
    if fn is not None:
        return fn

    def _fallback_j_data(*args):
        mat = J(*args)
        if issparse(mat):
            return np.asarray(mat.tocoo().data, dtype=float)
        raise NotImplementedError(
            "J_data requires a sparse Jacobian or a Solverz-generated J_data callable"
        )

    return _fallback_j_data


def _resolve_jac_pattern(J: Callable, jac_pattern) -> Optional[Tuple[np.ndarray, np.ndarray, Tuple[int, int]]]:
    return jac_pattern if jac_pattern is not None else getattr(J, '_solverz_jac_pattern', None)


def _accepts_out(F: Callable) -> bool:
    """Whether ``F`` takes the residual array as a parameter named ``out``.

    A ``**kwargs`` catch-all does not count: it would accept the keyword and
    silently ignore it.
    """
    try:
        params = inspect.signature(getattr(F, 'py_func', F)).parameters
    except (TypeError, ValueError):
        return False
    return 'out' in params


def _with_out(F: Callable) -> Callable:
    """``F`` itself when it accepts ``out``; otherwise a wrapper that copies
    the out-of-place result into ``out`` when one is given."""
    if _accepts_out(F):
        return F

    @functools.wraps(F)
    def F_(*args, out=None):
        r = F(*args)
        if out is None:
            return r
        out[...] = r
        return out

    return F_


class nAE:

    def __init__(self,
                 F: Callable,
                 J: Callable,
                 p: Dict,
                 *,
                 J_data: Optional[Callable] = None,
                 jac_pattern=None):
        self.F = _with_out(F)
        self.J = J
        self.p = p
        self.J_data = _resolve_j_data(J, J_data)
        self.jac_pattern = _resolve_jac_pattern(J, jac_pattern)


class nFDAE:

    def __init__(self,
                 F: callable,
                 J: callable,
                 p: dict,
                 nstep: int = 0,
                 *,
                 J_data: Optional[Callable] = None,
                 jac_pattern=None):
        self.F = _with_out(F)
        self.J = J
        self.p = p
        self.nstep = nstep
        self.J_data = _resolve_j_data(J, J_data)
        self.jac_pattern = _resolve_jac_pattern(J, jac_pattern)


class nDAE:

    def __init__(self,
                 M,
                 F: Callable,
                 J: Callable,
                 p: Dict,
                 *,
                 J_data: Optional[Callable] = None,
                 jac_pattern=None):
        self.M = M
        self.F = _with_out(F)
        self.J = J
        self.p = p
        self.J_data = _resolve_j_data(J, J_data)
        self.jac_pattern = _resolve_jac_pattern(J, jac_pattern)


def _reject_structural_param(key):
    raise ValueError(
        f"Structural index parameter {key!r} determines compiled Jacobian "
        f"sparsity and cannot be mutated at runtime; rebuild the numerical "
        f"model after changing it."
    )


class _GuardedParamDict(dict):
    """Parameter dict blocking O(1) replacement or removal of structural index Params."""

    def __init__(self, mapping, frozen_arrays, frozen_id):
        super().__init__(mapping)
        self._frozen = frozen_arrays
        self._frozen_id = frozen_id

    def _reject(self, key):
        _reject_structural_param(key)

    def __setitem__(self, key, value):
        if key in self._frozen and value is not self._frozen[key]:
            self._reject(key)
        super().__setitem__(key, value)

    def __delitem__(self, key):
        if key in self._frozen:
            self._reject(key)
        super().__delitem__(key)

    def pop(self, key, *args):
        if key in self._frozen:
            self._reject(key)
        return super().pop(key, *args)

    def popitem(self):
        if self._frozen and len(self) > 0:
            last_key = next(reversed(self))
            if last_key in self._frozen:
                self._reject(last_key)
        return super().popitem()

    def clear(self):
        if self._frozen:
            self._reject(next(iter(self._frozen)))
        super().clear()

    def update(self, other=(), **kwargs):
        items = None
        if other:
            if isinstance(other, Mapping):
                items = other.items()
            elif hasattr(other, 'keys'):
                items = [(k, other[k]) for k in other.keys()]
            else:
                items = list(other)
            for k, v in items:
                if k in self._frozen and v is not self._frozen[k]:
                    self._reject(k)
        for k, v in kwargs.items():
            if k in self._frozen and v is not self._frozen[k]:
                self._reject(k)
        if items is not None:
            super().update(items, **kwargs)
        elif kwargs:
            super().update(**kwargs)

    def setdefault(self, key, default=None):
        if key in self._frozen:
            return self[key]
        return super().setdefault(key, default)

    def __ior__(self, other):
        self.update(other)
        return self


def _structural_index_params_for_eqn(eqn) -> set:
    """Return names of static 1-D Params used as structural indices in one LoopEqn."""
    import sympy as sp
    from sympy.functions.special.tensor_functions import KroneckerDelta
    from Solverz.equation.loop_eqn import LoopEqn
    from Solverz.equation.param import ParamBase, TimeSeriesParam

    if not isinstance(eqn, LoopEqn):
        return set()
    names = set()
    var_map = eqn.var_map

    def _collect_from(sub_expr):
        for inner in sub_expr.atoms(sp.Indexed):
            nm = inner.base.name
            obj = var_map.get(nm)
            if (isinstance(obj, ParamBase)
                    and not isinstance(obj, TimeSeriesParam)
                    and not getattr(obj, 'triggerable', False)
                    and obj.dim == 1):
                names.add(nm)

    def _scan(expr):
        if expr is None or not hasattr(expr, 'atoms'):
            return
        for idx_node in expr.atoms(sp.Indexed):
            for sub in idx_node.indices:
                _collect_from(sub)
        for kd in expr.atoms(KroneckerDelta):
            for side in kd.args[:2]:
                _collect_from(side)

    _scan(eqn.body)
    for diff in getattr(eqn, 'derivatives', {}).values():
        _scan(getattr(diff, 'canonical', None))
    return names


def structural_index_params(eqs) -> set:
    """Return names of static 1-D Params used as structural indices in LoopEqns."""
    names = set()
    for eqn in getattr(eqs, 'EQNs', {}).values():
        names.update(_structural_index_params_for_eqn(eqn))
    return names


def _structural_value_digest(val) -> bytes:
    """Compute a compact 16-byte blake2b digest for one structural index value."""
    h = hashlib.blake2b(digest_size=16)
    if isinstance(val, np.ndarray):
        arr = np.ascontiguousarray(val)
        h.update(repr((arr.shape, str(arr.dtype))).encode('utf-8'))
        h.update(b'\0')
        h.update(memoryview(arr).cast('B'))
    else:
        h.update(repr(val).encode('utf-8'))
    return h.digest()


def _structural_content_digest(mapping, present, precomputed=None) -> bytes:
    """Compute a build-time content digest of structural index arrays."""
    h = hashlib.blake2b(digest_size=16)
    for nm in present:
        h.update(nm.encode('utf-8'))
        h.update(b'\0')
        val = mapping[nm]
        cached = precomputed.get(nm) if precomputed is not None else None
        if cached is not None and cached[0] == id(val):
            h.update(cached[1])
        else:
            h.update(_structural_value_digest(val))
        h.update(b'\0')
    return h.digest()


def structural_param_digests_for_eqn(eqn, eqs_param=None) -> Dict[str, bytes]:
    """Compute lightweight 16-byte blake2b digests for one LoopEqn's structural Params."""
    names = _structural_index_params_for_eqn(eqn)
    if not names:
        return {}
    digests = {}
    var_map = getattr(eqn, 'var_map', {})
    for nm in names:
        obj = var_map.get(nm)
        if obj is None and eqs_param is not None:
            obj = eqs_param.get(nm)
        val = getattr(obj, 'v', None) if obj is not None else None
        if val is not None:
            digests[nm] = _structural_value_digest(val)
    return digests


def record_structural_param_digests(eqs, eqn=None) -> None:
    """Record lightweight blake2b digests for structural index Params on ``eqs``."""
    from Solverz.equation.loop_eqn import LoopEqn

    if eqn is not None:
        if not isinstance(eqn, LoopEqn):
            return
        targets = [eqn]
    else:
        targets = [e for e in getattr(eqs, 'EQNs', {}).values() if isinstance(e, LoopEqn)]
    if not targets:
        return
    digests = getattr(eqs, '_structural_param_digests', None)
    if digests is None:
        digests = {}
        eqs._structural_param_digests = digests
    eqs_param = getattr(eqs, 'PARAM', {})
    for target in targets:
        pre = getattr(target, '_structural_param_digests', None)
        eqn_digests = pre if pre is not None else structural_param_digests_for_eqn(target, eqs_param)
        for nm, d in eqn_digests.items():
            if nm in digests and digests[nm] != d:
                raise ValueError(
                    f"Structural index parameter {nm!r} changed during model "
                    f"instantiation; recreate with m.create_instance()."
                )
            digests[nm] = d


def verify_structural_param_digests(eqs) -> Dict[str, Tuple[int, bytes]]:
    """Verify structural index Params on ``eqs`` and its derivatives have not mutated.

    Reads expected digests from each ``LoopEqn`` and its derived blocks in
    ``eqs.EQNs`` (the single source of truth, so an external backend that
    replaces ``eqs.EQNs`` with freshly derived copies stays consistent), falling
    back to ``eqs._structural_param_digests`` only when no per-equation digests
    are attached. Returns ``{param_name: (id(val), digest_bytes)}`` for the
    verified current values so downstream build steps reuse the single blake2b
    scan.
    """
    expected: Dict[str, bytes] = {}
    eqns = tuple(getattr(eqs, 'EQNs', {}).values())
    has_eqn_digests = False
    for eqn in eqns:
        ed = getattr(eqn, '_structural_param_digests', None)
        if ed:
            has_eqn_digests = True
            for nm, d in ed.items():
                if nm in expected and expected[nm] != d:
                    raise ValueError(
                        f"Structural index parameter {nm!r} on equation "
                        f"{getattr(eqn, 'name', '')!r} does not match model "
                        f"instantiation; recreate with m.create_instance() "
                        f"before rebuilding."
                    )
                expected[nm] = d
        for diff in getattr(eqn, 'derivatives', {}).values():
            dd = getattr(diff, '_structural_param_digests', None)
            if not dd:
                continue
            has_eqn_digests = True
            for nm, d in dd.items():
                if nm in expected and expected[nm] != d:
                    raise ValueError(
                        f"Structural index parameter {nm!r} on derivative "
                        f"{getattr(diff, 'name', '')!r} does not match model "
                        f"instantiation; recreate with m.create_instance() "
                        f"before rebuilding."
                    )
                expected[nm] = d
    if not has_eqn_digests:
        eqs_digests = getattr(eqs, '_structural_param_digests', None)
        if eqs_digests:
            expected.update(eqs_digests)
    if not expected:
        return {}
    eqs_param = getattr(eqs, 'PARAM', {})
    current: Dict[str, Tuple[int, bytes]] = {}
    for nm, exp_digest in expected.items():
        vals = []
        seen_ids = set()
        obj = eqs_param.get(nm)
        val = getattr(obj, 'v', None) if obj is not None else None
        if val is not None:
            vals.append(val)
            seen_ids.add(id(val))
        for eqn in eqns:
            vm = getattr(eqn, 'var_map', None)
            if vm is not None and nm in vm:
                v2 = getattr(vm[nm], 'v', None)
                if v2 is not None and id(v2) not in seen_ids:
                    vals.append(v2)
                    seen_ids.add(id(v2))
        if not vals:
            raise ValueError(
                f"Structural index parameter {nm!r} changed after model "
                f"instantiation/FormJac; recreate with m.create_instance() "
                f"before rebuilding."
            )
        for idx_v, v in enumerate(vals):
            d = _structural_value_digest(v)
            if d != exp_digest:
                raise ValueError(
                    f"Structural index parameter {nm!r} changed after model "
                    f"instantiation/FormJac; recreate with m.create_instance() "
                    f"before rebuilding."
                )
            if idx_v == 0:
                current[nm] = (id(v), d)
    return current


class _GuardCacheEntry:
    """Weakly-cacheable holder for module-level structural guard wrappers.

    Retains only the detached frozen structural index arrays and guarded
    callables — never references ``num.p`` or any non-structural numeric Param.
    """

    __slots__ = ('__weakref__', 'frozen', 'frozen_id', 'F', 'J', 'J_data', 'HVP')

    def __init__(self, frozen, frozen_id, F, J, J_data, HVP=None):
        self.frozen = frozen
        self.frozen_id = frozen_id
        self.F = F
        self.J = J
        self.J_data = J_data
        self.HVP = HVP


def guard_structural_params(num, eqs, *, structural_digests=None) -> None:
    """Attach an O(1) mutation guard for structural index Params on ``num``.

    Copies each structural index array once at build time into a detached
    read-only snapshot (so pre-existing NumPy views cannot mutate it), wraps
    ``num.p`` in ``_GuardedParamDict`` to reject key replacement, and checks
    external parameter mappings by pointer identity only — zero per-call
    array scanning, and zero wrapper overhead when no structural index Params
    exist. Cached module callables live in a ``WeakValueDictionary`` keyed by
    both module and structural content digest so identical warm cache hits
    preserve callable identity (``m2.F is m1.F``) while distinct values never
    collide and deleted models release all memory on GC.
    """
    names = structural_index_params(eqs)
    if not names or not isinstance(num.p, dict):
        return
    present = tuple(nm for nm in sorted(names) if nm in num.p)
    if not present:
        return

    mod = getattr(num, 'module', None)
    digest = _structural_content_digest(num.p, present, precomputed=structural_digests)
    cache_key = (present, isinstance(num, nAE), hasattr(num, 'HVP'), digest)
    guards = getattr(mod, '_sz_structural_guards', None) if mod is not None else None
    cached = guards.get(cache_key) if guards is not None else None
    if cached is not None:
        frozen = cached.frozen
        for nm in present:
            num.p[nm] = frozen[nm]
        num.p = _GuardedParamDict(num.p, frozen, cached.frozen_id)
        num._structural_guard_entry = cached
        num.F = cached.F
        num.J = cached.J
        num.J_data = cached.J_data
        if cached.HVP is not None:
            num.HVP = cached.HVP
        return

    frozen = {}
    for nm in present:
        arr = num.p[nm]
        if isinstance(arr, np.ndarray):
            frozen_arr = np.array(arr, copy=True)
            frozen_arr.setflags(write=False)
        else:
            frozen_arr = arr
        frozen[nm] = frozen_arr
        num.p[nm] = frozen_arr

    frozen_id = object()
    num.p = _GuardedParamDict(num.p, frozen, frozen_id)
    frozen_items = tuple(frozen.items())
    p_idx = 1 if isinstance(num, nAE) else 2

    def _verify_p(args, kwargs):
        p_arg = args[p_idx] if len(args) > p_idx else kwargs.get('p_')
        if getattr(p_arg, '_frozen_id', None) is frozen_id:
            return
        if not isinstance(p_arg, Mapping):
            return
        for nm, expected in frozen_items:
            if p_arg.get(nm) is not expected:
                _reject_structural_param(nm)

    def _wrap(fn):
        @functools.wraps(fn)
        def wrapped(*args, **kwargs):
            _verify_p(args, kwargs)
            return fn(*args, **kwargs)
        return wrapped

    orig_J = num.J
    num.F = _wrap(num.F)
    num.J = _wrap(orig_J)
    num.J_data = _wrap(num.J_data)
    if hasattr(orig_J, '_solverz_j_data'):
        num.J._solverz_j_data = num.J_data
    if hasattr(orig_J, '_solverz_jac_pattern'):
        num.J._solverz_jac_pattern = orig_J._solverz_jac_pattern
    wrapped_hvp = None
    if hasattr(num, 'HVP'):
        wrapped_hvp = _wrap(num.HVP)
        num.HVP = wrapped_hvp
    entry = _GuardCacheEntry(frozen, frozen_id, num.F, num.J, num.J_data, wrapped_hvp)
    num._structural_guard_entry = entry
    if mod is not None:
        if guards is None:
            guards = weakref.WeakValueDictionary()
            mod._sz_structural_guards = guards
        guards[cache_key] = entry
