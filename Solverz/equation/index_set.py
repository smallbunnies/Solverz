"""Named index sets, set-tagged indices, and LoopEqn body rewriting."""
from __future__ import annotations

from typing import Dict
import weakref

import numpy as np
import sympy as sp

from Solverz.sym_algebra.symbols import (
    IdxAliasVar,
    IdxPara,
    IdxVar,
    Para,
    iAliasVar,
    iVar,
    idx,
)


def Idx(name: str, n: int = None):
    """Create a sympy :class:`sympy.Idx` for :class:`LoopEqn` body
    construction — a thin shortcut so users don't need to
    ``import sympy as sp`` just to grab one index symbol.

    Parameters
    ----------
    name : str
        The index label.
    n : int, optional
        If given, the index is bounded to ``[0, n - 1]`` (sympy stores
        this as ``.lower`` / ``.upper``). :func:`Sum` and
        :class:`LoopEqn` can then pick up the range automatically:

        >>> i = Idx('i', 3)
        >>> Sum(m.G[i, j] * m.ux[j], j)  # no explicit range
        >>> m.eqn = LoopEqn('eqn', outer_index=i, body=body, model=m)
        # n_outer auto-inferred from i.upper - i.lower + 1 = 3

        Without ``n`` the result is an unbounded ``sp.Idx`` and
        :func:`Sum` / :class:`LoopEqn` require explicit range / n_outer.
    """
    if n is None:
        return sp.Idx(name)
    return sp.Idx(name, int(n))


def Sum(expr, dummy, n: int = None):
    """Range-aware shortcut for :class:`sympy.Sum` used by
    :class:`LoopEqn` bodies. Three call forms:

    1. ``Sum(expr, j, n)`` → ``sp.Sum(expr, (j, 0, n - 1))`` — the
       most common case. ``n`` is an int.
    2. ``Sum(expr, j)`` where ``j = Idx('j', n)`` is a bounded
       ``sp.Idx`` → ``sp.Sum(expr, (j, j.lower, j.upper))``.
    3. ``Sum(expr, (j, lo, hi))`` → passthrough to ``sp.Sum`` (legacy
       sympy tuple form).

    Raises ``ValueError`` if neither ``n`` nor a bounded ``Idx`` is
    available.
    """
    if isinstance(dummy, tuple):
        return sp.Sum(expr, dummy)
    if n is not None:
        return sp.Sum(expr, (dummy, 0, int(n) - 1))
    # Bounded Idx case — sympy exposes .lower / .upper on Idx nodes
    # whose second __new__ argument was an int.
    lower = getattr(dummy, 'lower', None)
    upper = getattr(dummy, 'upper', None)
    if lower is not None and upper is not None:
        return sp.Sum(expr, (dummy, lower, upper))
    raise ValueError(
        f"Sum(expr, {dummy!r}): need an explicit ``n`` (for the "
        f"shortcut form ``Sum(expr, j, n)``) or a bounded Idx "
        f"(created via ``Idx('j', n)`` so the range is carried on "
        f"the index itself)."
    )


# Module-level counter of ``IndexSet`` tokens. Every set takes the next
# value at construction and stamps it on each index it produces, so two
# sets can never share a token (issue #161).
_INDEX_SET_TOKEN_COUNTER = [0]


class IndexSet:
    """Named set of integer indices used as the outer iteration range
    of a :class:`LoopEqn` / :class:`LoopOde`.

    Pyomo's ``Set`` primitive inspired the API. Two construction forms:

    * Identity range — ``Set('Nodes', n)`` where ``n`` is a positive
      ``int``. The set is the full range ``[0, n)``. The translator
      emits a plain ``for i in range(n):`` loop; no auxiliary Param is
      stored.
    * Explicit subset — ``Set('PVPQ', values)`` where ``values`` is a
      1-D integer sequence (``np.ndarray``, ``list``, ``tuple``, or
      ``range`` — anything ``np.asarray(..., dtype=int)`` can eat).
      The values must be non-negative and duplicate-free. An internal
      ``Param`` named after the set is created lazily when the set is
      registered on a :class:`Model` so the generated kernel can read
      ``for _i in range(len(values)): i = set_param[_i]``.

    The set exposes four attributes the LoopEqn machinery consumes:

    * :attr:`size` — length of the set.
    * :attr:`is_identity` — True when values are ``[0, len)`` so the
      direct-outer (no Param) fast path can be used.
    * :attr:`param` — the auxiliary 1-D int ``Param`` for a non-identity
      set; ``None`` for an identity set. Lazily created when
      :meth:`_register` is called by ``Model.__setattr__``.
    * :attr:`values` — the underlying ``np.ndarray`` of indices.

    Examples
    --------
    Identity range (equivalent to ``Idx('i', n)`` + explicit ``n_outer``)::

        m.Bus = Set('Bus', nb)
        i = m.Bus.idx('i')
        m.eqn = LoopEqn('eqn', outer=m.Bus, body=body, model=m)

    Explicit subset (replaces the ``Param + Idx + indirect-access``
    pattern)::

        m.PVPQ = Set('PVPQ', pv_pq_array)
        i = m.PVPQ.idx('i')
        m.eqn = LoopEqn('eqn', outer=m.PVPQ, body=m.Vm[i], model=m)
    """

    def __init__(self, name: str, values):
        if not isinstance(name, str) or not name:
            raise ValueError("IndexSet name must be a non-empty string")
        self.name = name
        _INDEX_SET_TOKEN_COUNTER[0] += 1
        self._token = _INDEX_SET_TOKEN_COUNTER[0]

        # Identity range: Set('X', n) where n is an int.
        if isinstance(values, int):
            if values <= 0:
                raise ValueError(
                    f"IndexSet({name!r}, {values}): size must be positive"
                )
            self._values = np.arange(values, dtype=np.int64)
            self._is_identity = True
        else:
            arr = np.asarray(values).reshape(-1)
            if arr.size == 0:
                raise ValueError(
                    f"IndexSet({name!r}): empty value sequence"
                )
            if not np.issubdtype(arr.dtype, np.integer):
                # Accept float arrays whose entries happen to be
                # integral, as long as the round-trip is exact. Users
                # often build index arrays via ``np.concatenate`` which
                # upcasts to float when any input was floating.
                if not np.all(arr == np.floor(arr)):
                    raise TypeError(
                        f"IndexSet({name!r}): values must be integers"
                    )
                arr = arr.astype(np.int64)
            else:
                arr = arr.astype(np.int64, copy=False)
            if (arr < 0).any():
                raise ValueError(
                    f"IndexSet({name!r}): negative values not allowed"
                )
            if len(np.unique(arr)) != arr.size:
                raise ValueError(
                    f"IndexSet({name!r}): duplicate values not allowed "
                    f"(the set must be injective into the target "
                    f"variable's index space)."
                )
            self._values = arr
            # Identity iff values == [0, len).
            self._is_identity = bool(
                np.array_equal(arr, np.arange(arr.size, dtype=np.int64))
            )
        self._param = None  # populated lazily for non-identity sets

    @property
    def size(self) -> int:
        return int(self._values.size)

    @property
    def is_identity(self) -> bool:
        return self._is_identity

    @property
    def values(self) -> np.ndarray:
        return self._values

    @property
    def param(self):
        """The auxiliary 1-D int :class:`Param` that stores the set's
        values at runtime. Materialised lazily on first access so body
        rewriters can reference it without waiting for ``Model.add``.

        Identity full-range sets (``values == arange(size)``) still
        receive a Param — at the API layer ``is_identity`` only tells
        the translator "no gather needed when the target is the same
        size", but small-identity sets used as subsets of a larger
        target (e.g. ``Ref = Set('Ref', [0])`` indexing a 30-bus
        Var) still need the Param at runtime to emit the gather.
        """
        if self._param is None:
            from Solverz.equation.param import Param
            self._param = Param(self.name, self._values, dtype=int)
        return self._param

    def idx(self, name: str) -> sp.Idx:
        """Produce a bounded index sized to this set.

        Body authors use the returned index exactly as they would a
        bare ``Idx(name, n)`` — the body rewriter detects that it came
        from a non-identity set and transparently wraps every ``Var`` /
        ``Param`` access with the set's gather Param. The index is a
        :class:`SetIdx` that carries this set's token, so the link
        survives SymPy rebuilds and a plain ``Idx`` of the same name and
        size is never mistaken for it (issue #161).
        """
        if not isinstance(name, str) or not name:
            raise ValueError("IndexSet.idx requires a non-empty name")
        _IDX_SET_TAGS[self._token] = self
        return SetIdx(name, self.size, self._token)

    def __repr__(self) -> str:
        kind = 'range' if self._is_identity else 'subset'
        return f"IndexSet({self.name!r}, {kind}, size={self.size})"


class SetIdx(sp.Idx):
    """A bounded ``sympy.Idx`` produced by :meth:`IndexSet.idx`.

    The token of the producing set is the third argument, so the link
    survives every SymPy rebuild through ``func(*args)``, two indices of
    the same name and size from different sets compare unequal, and a
    plain ``sp.Idx`` of the same name and size is never mistaken for a
    set index (issue #161). The token is an integer, which every reader
    of an index's bounds already tolerates in ``args``, and the index
    prints as its label like a plain ``Idx``.
    """

    def __new__(cls, label, range=None, token=None):
        if token is None:
            raise TypeError("SetIdx needs the token of the IndexSet that produces it")
        base = sp.Idx.__new__(sp.Idx, label, range)
        obj = sp.Expr.__new__(cls, *base.args, sp.Integer(int(token)))
        obj._assumptions["finite"] = True
        obj._assumptions["real"] = True
        return obj

    @property
    def token(self) -> int:
        return int(self.args[2])


# Registry mapping the token of an ``IndexSet`` to the set, filled by
# :meth:`IndexSet.idx` and consulted by :func:`_rewrite_solverz_body` to
# detect non-identity sets and wrap their accesses with the set's gather
# Param. Tokens are unique per set, so no two sets and no plain ``Idx``
# can share an entry.
_IDX_SET_TAGS: weakref.WeakValueDictionary[int, 'IndexSet'] = weakref.WeakValueDictionary()


def _lookup_index_set(idx_expr: sp.Expr):
    """Return the :class:`IndexSet` that produced ``idx_expr`` via
    :meth:`IndexSet.idx`, or ``None`` when ``idx_expr`` is not a
    :class:`SetIdx`, e.g. a plain ``sp.Idx``.
    """
    if not isinstance(idx_expr, SetIdx):
        return None
    return _IDX_SET_TAGS.get(idx_expr.token)


def _desugar_set_idx(index_expr, var_map, model, target_len=None):
    """When ``index_expr`` is a bounded ``sp.Idx`` produced by
    :meth:`IndexSet.idx` for a *non-identity* set, wrap it as
    ``sp.IndexedBase(set_name)[index_expr]`` so the rest of the
    LoopEqn pipeline sees the familiar indirect-outer shape
    (``m.V[map[i]]``). Identity sets and plain Idxs pass through
    unchanged.

    ``target_len`` is the size of the array being indexed (the first
    axis of a 2-D Param, or the length of a 1-D Var/Param). When the
    target is subset-aligned (``target_len == iset.size``) we leave the
    index bare — the user allocated storage directly over the subset
    and doesn't want a gather.

    Side-effect: records the set's auxiliary Param in ``var_map`` so
    the generated kernel signature receives it. The Param is also
    pulled out of its parent :class:`IndexSet` by
    :meth:`Model.create_instance` which recognises IndexSet attributes
    and registers their ``.param`` in ``param_dict`` automatically.
    """
    # Only single-atom Idx is interesting; Indexed/Add/Mul index
    # expressions pass through (they're already the user's explicit
    # indirect form).
    if not isinstance(index_expr, sp.Idx):
        return index_expr
    iset = _lookup_index_set(index_expr)
    if iset is None:
        return index_expr
    # Subset-aligned target: user already stored exactly ``iset.size``
    # values (e.g. ``Vm_pinned`` of length 6 indexed by a 6-element
    # pin set). Use the bare Idx — indirection would read out of bounds.
    if target_len is not None and target_len == iset.size:
        return index_expr
    # Identity sets only wrap when the target is strictly larger than
    # the set (e.g. a ``Ref = Set('Ref', [0])`` of size 1 indexing a
    # 30-bus Var — the set is "identity in its own value space" but
    # still a *subset* of the target). Identity sets whose ``param``
    # is None must first materialise one for the gather to have a
    # runtime operand.
    if iset.is_identity and (target_len is None
                              or target_len == iset.size):
        return index_expr
    if iset.name not in var_map:
        var_map[iset.name] = iset.param
    return sp.IndexedBase(iset.name)[index_expr]


def _target_first_axis_len(sol_obj):
    """Return ``sol_obj.value.shape[0]`` (or ``.v.shape[0]`` for
    Params / Vars that expose the array under ``.v``). Used by the
    body rewriter to decide whether a set-tagged Idx should be
    gathered through the set's Param or passed through bare."""
    if sol_obj is None:
        return None
    arr = None
    for attr in ('value', 'v'):
        val = getattr(sol_obj, attr, None)
        if val is not None:
            arr = val
            break
    if arr is None:
        return None
    # A sparse 2-D Param stores a scipy sparse matrix; ``np.asarray`` wraps
    # it in a 0-d object array and hides its shape (issue #151), so read
    # ``.shape`` from any object that carries one before falling back.
    shape = getattr(arr, 'shape', None)
    if shape is None:
        try:
            shape = np.asarray(arr).shape
        except Exception:
            return None
    if len(shape) == 0:
        return None
    try:
        return int(shape[0])
    except (TypeError, ValueError):
        return None


def _rewrite_solverz_body(body, model):
    """Rewrite Solverz ``IdxVar``/``IdxPara`` nodes inside a LoopEqn
    body to their ``sympy.IndexedBase`` equivalents, and return the
    rewritten body together with an auto-built ``var_map``.

    The user-facing motivation is that writing

        body = m.ix_pin[i] - sp.Sum(m.G[i, j] * m.ux[j], (j, 0, n-1))

    is much nicer than

        ux_sym = sp.IndexedBase('ux')
        G_sym  = sp.IndexedBase('G')
        ...
        body = ix_pin_sym[i] - sp.Sum(G_sym[i, j] * ux_sym[j], (j, 0, n-1))

    plus a ``var_map`` dict mapping each string back to a Solverz
    symbol. Both of the above should produce identical downstream code.
    The second form is what the LoopEqn translator actually understands
    (because Solverz ``IdxVar``/``IdxPara`` don't interoperate with
    ``sp.Sum.doit()`` / ``.subs()`` / ``.diff()``), so we convert the
    first form to the second at construction time.

    Parameters
    ----------
    body : sympy.Expr
        The user's body, possibly containing Solverz ``IdxVar``/
        ``IdxPara`` references created via ``m.ux[j]`` / ``m.G[i, j]``.
        Already-sympy ``IndexedBase`` accesses pass through unchanged.
    model : Model
        The containing :class:`Model`, used to look up each referenced
        name via ``getattr(model, name)``. The returned object must be
        a Solverz ``Var`` or ``ParamBase``.

    Returns
    -------
    new_body : sympy.Expr
        The body with every Solverz ``IdxVar``/``IdxPara`` replaced by
        ``sp.IndexedBase(name0)[index_or_indices]``.
    var_map : Dict[str, object]
        Maps each referenced ``name0`` → Solverz ``Var``/``Param``
        object pulled from ``model``.
    """
    from Solverz.sym_algebra.symbols import IdxVar, IdxPara, iVar, Para
    from Solverz.variable.ssymbol import Var
    from Solverz.equation.param import ParamBase

    var_map: Dict[str, object] = {}

    def _resolve(name: str):
        """Look up a name in the model and validate its type.

        Caches into ``var_map`` so a given name resolves once.
        """
        if name in var_map:
            return var_map[name]
        sol_obj = getattr(model, name, None)
        if sol_obj is None:
            raise ValueError(
                f"LoopEqn body references symbol {name!r} but "
                f"``model`` has no attribute by that name. Make "
                f"sure you set ``m.{name} = Var/Param(...)`` "
                f"before constructing the LoopEqn."
            )
        if not isinstance(sol_obj, (Var, ParamBase)):
            raise TypeError(
                f"LoopEqn body references {name!r} which resolves "
                f"to a {type(sol_obj).__name__} on the model — "
                f"expected a Solverz ``Var`` or ``Param``."
            )
        var_map[name] = sol_obj
        return sol_obj

    def walk(expr):
        # Solverz ``IdxVar`` / ``IdxPara`` may hand us a plain Python
        # ``int`` / ``float`` as the index (e.g. ``m.Ts_slack[0]``).
        # Coerce those to sympy scalars up-front so the rest of the
        # walker can uniformly assume sympy ``Basic`` objects.
        if isinstance(expr, (int, float)):
            return sp.sympify(expr)
        if isinstance(expr, (IdxVar, IdxPara)):
            name = expr.name0
            target_obj = _resolve(name)  # populate var_map and validate
            target_len = _target_first_axis_len(target_obj)
            # ``IdxSymBasic.index`` is either a single sympy Expr / Idx
            # (1-D access) or a tuple (2-D access). Recurse so any
            # inner Solverz ``IdxVar`` / ``IdxPara`` used as part of
            # the index (e.g. ``m.ux[m.node_idx[i]]`` for a subset-of-
            # nodes LoopEqn) also gets rewritten to ``IndexedBase``.
            raw_idx = expr.index
            if isinstance(raw_idx, tuple):
                new_idx = tuple(
                    _desugar_set_idx(walk(x), var_map, model,
                                     target_len if k == 0 else None)
                    for k, x in enumerate(raw_idx)
                )
            else:
                new_idx = _desugar_set_idx(walk(raw_idx), var_map,
                                            model, target_len)
            return sp.IndexedBase(name)[new_idx]

        # Bare Solverz ``iVar`` / ``Para`` (non-indexed) — e.g. a
        # scalar parameter like ``m.Cp`` referenced without
        # ``[i]``. The underlying symbol is still a sympy ``Symbol``
        # subclass, so we leave it in the tree as-is, but we MUST
        # register it in ``var_map`` so it flows into ``SYMBOLS`` and
        # the generated function receives it as a positional arg.
        # Without this, the body would reference an undefined local.
        #
        # **Scalar Param handling**: Solverz's ``Param(name, 4182.0)``
        # stores ``.v`` as a shape-(1,) ``numpy.ndarray`` (via
        # ``Array(scalar_value, dim=1)``). If we emit a bare ``Cp``
        # reference and the body is ``Cp / 1e6 * np.abs(min[i])``,
        # the multiplication broadcasts to shape (1,), and then
        # ``out[i] = <shape (1,) array>`` raises
        # ``ValueError: setting an array element with a sequence``
        # under numpy ≥ 1.25 / hard-error under 2.x. Detect
        # length-1 Params at rewrite time and substitute with
        # ``IndexedBase(name)[0]`` so the translator emits
        # ``Cp[0]`` — a numpy scalar. Downstream arithmetic stays
        # scalar and the assignment works.
        if isinstance(expr, (iVar, Para)):
            name = expr.name
            sol_obj = _resolve(name)
            if (isinstance(sol_obj, ParamBase)
                    and sol_obj.v is not None):
                v_arr = np.asarray(sol_obj.v)
                if v_arr.ndim >= 1 and v_arr.size == 1:
                    return sp.IndexedBase(name)[0]
            return expr

        # NOTE: sympy marks ``Indexed`` nodes as ``is_Atom == True``
        # even though they have sub-expressions (the base and the
        # index expression). Check ``isinstance(expr, sp.Indexed)``
        # BEFORE the ``is_Atom`` short-circuit so native
        # ``sp.IndexedBase('Tsp_all')[off + k]`` references in a
        # LoopEqn body still get their base name registered in
        # ``var_map`` — otherwise the generated kernel omits
        # ``Tsp_all`` from its argument list and the call fails
        # with ``NameError: 'Tsp_all' is not defined`` at runtime.
        if isinstance(expr, sp.Indexed):
            # Already a native sympy IndexedBase access; the user may
            # have mixed native and Solverz styles. Register the base
            # name in var_map if the model has a matching attribute.
            name = expr.base.name
            target_len = None
            if hasattr(model, name):
                if name not in var_map:
                    _resolve(name)
                target_len = _target_first_axis_len(var_map.get(name))
            # Recurse into the indices too — the user might build a
            # native-sympy outer with a Solverz-indexed inner (weird
            # but legal) and we want the same uniform rewrite.
            new_indices = tuple(
                _desugar_set_idx(walk(ix), var_map, model,
                                 target_len if k == 0 else None)
                for k, ix in enumerate(expr.indices)
            )
            return expr.base[new_indices if len(new_indices) > 1
                             else new_indices[0]]

        if expr.is_Atom:
            return expr

        if isinstance(expr, sp.Sum):
            # Recurse into the summand; leave the (dummy, lo, hi) tuple
            # alone. sympy's Sum constructor accepts the walked body
            # plus the original limits.
            walked_body = walk(expr.args[0])
            return sp.Sum(walked_body, *expr.args[1:])

        # Generic tree walk for Add / Mul / Pow / Function / ...
        new_args = [walk(arg) for arg in expr.args]
        return expr.func(*new_args)

    new_body = walk(body)
    if not var_map:
        raise ValueError(
            "LoopEqn: could not find any Solverz IdxVar / IdxPara / "
            "sympy IndexedBase references in the body — at least one "
            "Var / Param reference is required. If you meant to use "
            "the legacy sympy IndexedBase style, pass ``var_map`` "
            "instead of ``model``."
        )
    return new_body, var_map
