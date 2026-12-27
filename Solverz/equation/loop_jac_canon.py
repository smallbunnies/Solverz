"""LoopEqn Jacobian canonicalization and structural invariant checks."""
from __future__ import annotations

from typing import Dict, List

import sympy as sp
from sympy.functions.special.tensor_functions import KroneckerDelta

from Solverz.equation.loop_translator import _has_nested_sum
from Solverz.utilities.type_checker import is_zero


def _index_matches(expr, idx) -> bool:
    """True when ``expr`` is the index ``idx``, compared by label.

    Every other structural test in this module compares indices through
    :func:`_name_of`, that is, by label. These few sites used raw SymPy
    equality instead, and the two policies agreed only for as long as
    ``Set.idx`` returned a plain ``sp.Idx``, which SymPy interns, so two
    indices of one label were one object. ``Set.idx`` now returns a
    ``SetIdx`` carrying its set's token as a third argument, so a
    ``SetIdx`` and an ``sp.Idx`` of the same label and bounds compare
    unequal by design (issue #161) and the two policies can disagree.
    Where they disagree the analyzer produces a WRONG Jacobian rather
    than a slow one, because a ``KroneckerDelta`` on a ``Sum`` dummy
    that fails to match is lifted out of its ``Sum`` and left naming a
    bound variable.

    Comparing labels is safe here and does not reopen issue #161. This
    module only ever compares indices WITHIN one equation body, where
    two indices of one label are the same index; a body that carries two
    is malformed and :func:`check_canonical_invariants` reports it. What
    issue #161 fixed is a different question, whether an index belongs
    to a given ``Set``, and ``_lookup_index_set`` still answers that from
    the token.
    """
    return isinstance(expr, sp.Idx) and _name_of(expr) == _name_of(idx)


def _references_index(expr, idx) -> bool:
    """True when the index ``idx`` occurs anywhere in ``expr``, compared
    by label. See :func:`_index_matches` for why the comparison is by
    label rather than by SymPy equality.
    """
    name = _name_of(idx)
    return any(isinstance(sym, sp.Idx) and _name_of(sym) == name
               for sym in expr.free_symbols)


class UnsoundLoopJacobianError(RuntimeError):
    """A canonical ``LoopEqn`` Jacobian is in a state that
    :func:`canonical_problems` reports. ``problems`` lists the states and
    ``canonical`` is the expression that carries them.

    It derives from ``RuntimeError`` because both states are defects
    inside Solverz, not bad input, so an ``except ValueError`` written for
    bad input does not swallow it (issue #177).
    """

    def __init__(self, problems: List[str], canonical: sp.Expr, where: str = ''):
        self.problems = list(problems)
        self.canonical = canonical
        # Only the escaped dummy makes the Jacobian wrong. Say which this
        # is, so an error about the milder state does not claim that the
        # result would have been wrong.
        wrong = any('outside every Sum' in x for x in self.problems)
        severity = (
            "The generated Jacobian would be wrong, not merely over-reserved."
            if wrong else
            "The Jacobian would be assembled by label, which is correct only "
            "if the indices sharing a label denote the same thing, and that "
            "is not checked here."
        )
        super().__init__(
            "LoopEqn canonical Jacobian is structurally unsound"
            + (f" for {where}" if where else "")
            + f". {severity} "
            + "; ".join(self.problems)
            + f". Canonical: {canonical}")


def canonical_problems(canonical: sp.Expr) -> List[str]:
    """Describe the states of a canonical Jacobian expression that mean a
    defect upstream, or return an empty list when the expression is sound.
    :func:`check_canonical_invariants` raises on any of them.

    1. **Two free symbols share a printed name.** Every structural test
       in this module compares indices by label, so it reads the two as
       one index. That is right when they denote the same thing and
       wrong when they do not, and nothing here can tell which. Two
       ``SetIdx`` with different tokens come from two different ``Set``
       objects, that is, from two model constructions whose symbols have
       met; if those sets hold different members, the gather is silently
       taken through the wrong one. The state is always a defect
       upstream, but it does not by itself make the Jacobian wrong.

    2. **A ``Sum`` dummy also occurs outside every ``Sum``.** A factor
       naming a bound dummy was lifted out of the ``Sum`` it belongs to,
       and the generated kernel then reads whatever value the loop
       variable last held. This one does make the Jacobian wrong, and
       finitely so, which is why nothing downstream notices.
    """
    problems: List[str] = []

    by_label: Dict[str, list] = {}
    for sym in canonical.free_symbols:
        by_label.setdefault(str(sym), []).append(sym)
    for label, objs in sorted(by_label.items()):
        if len(objs) > 1:
            detail = " vs ".join(
                f"{type(o).__name__}{tuple(o.args)}" for o in objs)
            problems.append(
                f"index label {label!r} is carried by "
                f"{len(objs)} unequal objects: {detail}")

    # Blank every Sum out of the expression, then ask whether a dummy
    # label still occurs. What remains is what sits OUTSIDE every Sum, so
    # a hit is a factor that was lifted out of the Sum it belongs to and
    # left naming a bound variable. Compare by label, not by SymPy
    # equality, for the reason given in :func:`_index_matches`: an index
    # inside the body and the one in the limit may be two objects, and it
    # is precisely then that this check has to work.
    sums = canonical.atoms(sp.Sum)
    if sums:
        blanked = canonical.xreplace(
            {node: sp.Symbol('_sz_blanked_sum') for node in sums})
        outside = {_name_of(sym) for sym in blanked.free_symbols
                   if isinstance(sym, sp.Idx)}
        for node in sums:
            for dummy in node.variables:
                if _name_of(dummy) in outside:
                    problems.append(
                        f"Sum dummy {_name_of(dummy)!r} "
                        f"({type(dummy).__name__}{tuple(dummy.args)}) also "
                        f"occurs outside every Sum, so a factor naming it "
                        f"was lifted out of "
                        f"Sum(..., {tuple(node.limits[0])})")

    return problems


def check_canonical_invariants(canonical: sp.Expr,
                                eqn_name: str = '',
                                var_name: str = '') -> List[str]:
    """Raise :class:`UnsoundLoopJacobianError` when
    :func:`canonical_problems` finds either state, and return the empty
    list otherwise.

    It warned until 0.11.1, so that a model in either state still ran and
    could be compared with a finite-difference Jacobian. Either state was
    reachable then, because one model's symbols could reach another's
    (issues #168 and #175). With both fixed nothing reaches it, and a
    model that does now fails where the defect is instead of running on a
    wrong Jacobian (issue #177).
    """
    problems = canonical_problems(canonical)
    if problems:
        where = ' '.join(x for x in (eqn_name, var_name) if x)
        raise UnsoundLoopJacobianError(problems, canonical, where)
    return problems


def canonicalize_kronecker(expr: sp.Expr,
                            outer_idx: sp.Idx,
                            diff_idx: sp.Idx,
                            _expanded: bool = False, *,
                            n_diff: int | None = None) -> sp.Expr:
    """Canonicalize a raw ``sp.diff`` output so each single-level ``Sum`` is
    either collapsed (``KroneckerDelta`` on the sum dummy dropped
    along with the Sum) or has its ``KroneckerDelta`` factors pulled
    out in front.

    **Never** calls ``sympy.Sum.doit()`` — that would unroll a
    bounded ``(dummy, 0, n - 1)`` Sum into ``n`` explicit terms
    whenever the Sum contains a ``KroneckerDelta(diff_idx, outer)``
    factor (the ``outer`` argument doesn't match the dummy so the
    Sum cannot collapse via the delta; ``.doit()`` then falls back
    to expanding the range). That's exactly the case we need to
    keep as a template: the Sum stays symbolic, and the classifier
    downstream interprets the structure.

    Strategy (per Sum):

    1. Preserve nested reductions with their deltas in scope. The
       support planner projects their bound axes before code generation.
    2. Distribute ``Sum(a + b, dummy)`` → ``Sum(a, dummy) +
       Sum(b, dummy)`` so each summand can be classified
       independently.
    3. In each ``Mul`` summand, split factors into
       ``KroneckerDelta``s and "other":

       - If any delta's second argument equals the Sum dummy
         → collapse: substitute ``dummy := other_arg`` in the
         remaining factors, drop the Sum and the delta.
       - If all deltas' arguments are non-dummy → pull them out in
         front of the Sum: ``Sum(δ * rest, dummy) = δ * Sum(rest,
         dummy)``.

    When the differentiated variable has entries outside a Sum's
    bounds, retain the delta in that Sum to enforce those bounds.
    """
    if not _expanded:
        if _has_nested_sum(expr):
            check_canonical_invariants(expr)
            return expr
        # Push multiplication inside addition at the top level so
        # ``(δ(k,i) - δ(k,j)) * rest`` becomes
        # ``δ(k,i)*rest - δ(k,j)*rest`` BEFORE we try to classify
        # factors. Without this expansion, the per-summand
        # KroneckerDelta detection inside ``_canonicalize_sum``
        # never sees a standalone delta factor — the delta is
        # hidden inside an ``Add`` subexpression and never gets
        # collapsed. This arises naturally from ``sp.diff`` on
        # trig/exponential bodies (probe 6 of the investigation)
        # where the chain rule produces ``d(f(a-b))/dx =
        # f'(a-b) * (∂a/∂x - ∂b/∂x)`` with both partial derivatives
        # being ``KroneckerDelta``s.
        expr = sp.expand_mul(expr)
        out = canonicalize_kronecker(expr, outer_idx, diff_idx,
                                     _expanded=True, n_diff=n_diff)
        check_canonical_invariants(out)
        return out
    if isinstance(expr, sp.Add):
        return sp.Add(*(
            canonicalize_kronecker(a, outer_idx, diff_idx,
                                   _expanded=True, n_diff=n_diff)
            for a in expr.args
        ))
    if isinstance(expr, sp.Mul):
        return sp.Mul(*(
            canonicalize_kronecker(a, outer_idx, diff_idx,
                                   _expanded=True, n_diff=n_diff)
            for a in expr.args
        ))
    if isinstance(expr, sp.Sum):
        return _canonicalize_sum(expr, outer_idx, diff_idx, n_diff=n_diff)
    # Piecewise can appear if the upstream caller did ``.doit()``;
    # for Phase J1 we defensively unwrap the first non-zero branch.
    if isinstance(expr, sp.Piecewise):
        for branch_expr, _cond in expr.args:
            if not is_zero(branch_expr):
                return canonicalize_kronecker(branch_expr,
                                              outer_idx, diff_idx,
                                              _expanded=True, n_diff=n_diff)
        return sp.S.Zero
    return expr


def _canonicalize_sum(sum_node: sp.Sum,
                      outer_idx: sp.Idx,
                      diff_idx: sp.Idx, *,
                      n_diff: int | None = None) -> sp.Expr:
    """Canonicalize a single ``Sum`` node. See
    :func:`canonicalize_kronecker` for the high-level strategy.
    """
    body = sum_node.args[0]
    limits = sum_node.args[1:]
    if len(limits) != 1:
        raise NotImplementedError(
            f"canonicalize_kronecker: multi-dummy Sum {sum_node} "
            f"— not supported in Phase J1"
        )
    dummy, lo, hi = limits[0]

    # Recurse into the body first so nested Sums are already
    # canonicalized by the time we inspect the top-level factors.
    body = canonicalize_kronecker(body, outer_idx, diff_idx, n_diff=n_diff)

    # Sum over Add → Add of Sums (linearity).
    if isinstance(body, sp.Add):
        return sp.Add(*(
            _canonicalize_sum(sp.Sum(term, (dummy, lo, hi)),
                              outer_idx, diff_idx, n_diff=n_diff)
            for term in body.args
        ))

    # Body is now a single Mul (or atom). Pull out KroneckerDeltas.
    if isinstance(body, sp.Mul):
        factors = list(body.args)
    else:
        factors = [body]

    dummy_collapse = None   # (dummy_sym, substitute_to) if a delta matches dummy
    pulled_deltas = []      # deltas whose second arg is NOT dummy
    other_factors = []
    for f in factors:
        if isinstance(f, KroneckerDelta):
            a, b = f.args
            # KroneckerDelta is symmetric: δ(a,b) = δ(b,a). Either
            # side may be the dummy.
            if _index_matches(a, dummy) or _index_matches(b, dummy):
                if dummy_collapse is not None:
                    # Two deltas on the same dummy in one Mul —
                    # unusual; would imply the other args must be
                    # equal for the term to be non-zero. Leave as a
                    # NotImplementedError for now.
                    raise NotImplementedError(
                        f"canonicalize_kronecker: multiple "
                        f"KroneckerDelta factors on sum dummy "
                        f"{dummy!r} in {body}"
                    )
                other_side = b if _index_matches(a, dummy) else a
                if (_index_matches(other_side, diff_idx) and n_diff is not None
                        and (int(lo) > 0 or int(hi) < n_diff - 1)):
                    # Substituting dummy := k outside [lo, hi] would turn
                    # the zero derivative there into an unrelated entry.
                    other_factors.append(f)
                    continue
                dummy_collapse = (dummy, other_side)
            else:
                # Only pull the delta out if it doesn't reference the
                # Sum dummy at all.  A delta like
                # ``δ(k, map_param[p_p])`` *contains* the dummy ``p_p``
                # inside the ``Indexed`` argument but doesn't *equal*
                # it, so the exact-equality check above misses it.
                # Pulling such a delta out of the Sum creates a stale
                # reference to ``p_p`` that incorrectly evaluates to
                # the last loop-iteration value in generated code.
                if _references_index(f, dummy):
                    other_factors.append(f)
                else:
                    pulled_deltas.append(f)
        else:
            other_factors.append(f)

    remaining_body = (sp.Mul(*other_factors)
                      if other_factors else sp.S.One)

    if dummy_collapse is not None:
        # Dummy → other_side in the remaining body, drop the Sum +
        # the matched delta.
        dummy_sym, replacement = dummy_collapse
        # ``subs`` compares by SymPy equality, so it would miss an
        # occurrence of the dummy that is a different object carrying the
        # same label — the same asymmetry :func:`_index_matches` exists
        # for. Build the replacement map from the objects the body
        # actually holds, so every occurrence goes whatever its identity.
        targets = {sym: replacement for sym in remaining_body.free_symbols
                   if _index_matches(sym, dummy_sym)}
        collapsed = (remaining_body.xreplace(targets) if targets
                     else remaining_body)
        # Re-multiply any other (pulled) deltas.
        for d in pulled_deltas:
            collapsed = collapsed * d
        return collapsed

    # No delta matched the dummy: pull out any non-dummy deltas and
    # keep the Sum alive around the remaining body.
    inner = remaining_body
    result: sp.Expr = sp.Sum(inner, (dummy, lo, hi))
    for d in pulled_deltas:
        result = d * result
    return result


def _name_of(x) -> str:
    """Extract a comparable name from an Idx / Symbol / bare int.

    Used by the classifier to compare arguments of ``KroneckerDelta``
    against the LoopEqn's ``outer_index`` and the fresh diff index.
    Plain ``str(x)`` would work for ``Idx`` but fails for integer
    literals — we coerce everything to a string for robust set
    comparisons.
    """
    if hasattr(x, 'name'):
        return x.name
    return str(x)
