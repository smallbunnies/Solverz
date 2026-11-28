"""Common subexpression elimination of the printed expressions.

A kernel printed as one expression spells every subtree it repeats. The
Jacobian of a model whose intermediate quantities are substituted into
several equations repeats them at every chain-rule path, so a kernel of a
few hundred operations can print as tens of kilobytes. ``sympy.cse`` names
each subtree that occurs more than once, and the printers emit those names
as temporaries ahead of the statement that uses them.

``cse_statements`` treats one expression. ``shared_cse_statements`` treats
every kernel of one dispatcher together: a subtree that two or more
kernels read is computed once per call ahead of them, as ``_sz_shared_<n>``,
and a subtree one kernel repeats stays that kernel's own ``_sz_cse_<n>``.
The inline backend prints the same temporaries ahead of its rows and
blocks, so the two backends print the same statements.

The operations are the same, so the values agree with the plain printing
to rounding, but not always to the bit: ``cse`` rewrites ``a/b`` as
``a*(1/b)`` and the reduced expression prints its terms in a fresh order,
so a sum may be accumulated in another order. A comparison of the two
printings is therefore made to about 1e-14 of the largest entry.

The temporaries are named ``_sz_cse_<n>``, a prefix reserved by
``Solverz_internal_prefixes`` so that no variable or parameter of a model
can carry such a name. Expressions holding a matrix-valued node are
returned untouched, since the placeholder machinery of the printers must
see those whole.
"""
from __future__ import annotations

import sympy
from sympy import Derivative, Expr, numbered_symbols
from sympy.codegen.ast import Assignment

from Solverz.sym_algebra.functions import MatrixFunction

#: prefix of the temporaries of one kernel, reserved in ``Solverz_internal_prefixes``
CSE_PREFIX = '_sz_cse_'
#: prefix of the temporaries the kernels of a dispatcher share, reserved too
SHARED_PREFIX = '_sz_shared_'
#: the seam a benchmark wraps to time the analysis
_cse = sympy.cse


def cse_symbols():
    """A supply of temporaries ``_sz_cse_0, _sz_cse_1, ...``, real like the
    arguments of a kernel."""
    return numbered_symbols(CSE_PREFIX, real=True)


def cse_statements(expr, symbols=None):
    """``(assignments, reduced)``: one ``Assignment`` per subtree of ``expr``
    that occurs more than once, and ``expr`` with each of them replaced by
    its temporary.

    ``symbols`` is the supply of temporaries; one supply per printed
    function keeps the names distinct when several expressions are printed
    into one function. ``expr`` comes back untouched when it is not an
    ``Expr`` or holds a matrix node or an unevaluated ``Derivative``.
    """
    if not isinstance(expr, Expr) or expr.has(MatrixFunction, Derivative):
        return [], expr
    replacements, (reduced,) = _cse([expr],
                                    symbols=symbols if symbols is not None else cse_symbols(),
                                    optimizations=None, order='canonical')
    return [Assignment(sym, sub) for sym, sub in replacements], reduced


def _takes_part(expr) -> bool:
    return isinstance(expr, Expr) and not expr.has(MatrixFunction, Derivative)


def shared_cse_statements(exprs):
    """``(shared, locals, reduced)`` for the kernels of one dispatcher.

    One ``sympy.cse`` over every expression finds each subtree that occurs
    more than once, within one expression or across several. A temporary
    that two or more expressions read, directly or through other
    temporaries, is shared: it is computed once per call ahead of the
    kernels, named ``_sz_shared_<n>`` in dependency order. A temporary that
    one expression reads is local to its kernel, named ``_sz_cse_<n>`` from
    zero again for every kernel, as ``cse_statements`` names them.
    ``shared`` and each entry of ``locals`` are lists of ``Assignment`` in
    dependency order; ``reduced`` holds the expressions with their
    temporaries substituted. An entry that is not an ``Expr`` or holds a
    matrix node or an unevaluated ``Derivative`` takes no part and comes
    back as it is, with no locals; a number takes part and yields nothing.

    The cost: one ``sympy.cse`` over every kernel grows faster than the
    per-kernel one (measured 1.5, 3.8 and 10.2 s at 2 880, 5 760 and
    11 520 blocks against 1.2, 2.5 and 5.5 s), and every shared temporary
    is one statement of the dispatcher, a single compilation unit, which
    on a model of thousands of scalar rows can outweigh the kernels it
    shrinks; see the E1 record of the data-centre project.
    """
    exprs = list(exprs)
    take = [i for i, e in enumerate(exprs) if _takes_part(e)]
    locals_ = [[] for _ in exprs]
    out = list(exprs)
    if not take:
        return [], locals_, out
    reps, red = _cse([exprs[i] for i in take], symbols=numbered_symbols('_sz_tmp_', real=True),
                     optimizations=None, order='canonical')
    for i, r in zip(take, red):
        out[i] = r
    if not reps:
        return [], locals_, out
    # the expressions each temporary reaches, through the temporaries that
    # read it: a later temporary reads earlier ones, so the closure is taken
    # backwards
    defs = dict(reps)
    reads = {sym: {s for s in ex.free_symbols if s in defs} for sym, ex in reps}
    users = {sym: set() for sym in defs}
    for i, r in zip(take, red):
        for s in r.free_symbols:
            if s in defs:
                users[s].add(i)
    for sym, _ in reversed(reps):
        for s in reads[sym]:
            users[s] |= users[sym]
    shared_names = numbered_symbols(SHARED_PREFIX, real=True)
    local_names = {i: cse_symbols() for i in take}
    rename = {}
    shared = []
    for sym, ex in reps:
        who = users[sym]
        assert who, f"the temporary {sym} of sympy.cse is read by no expression"
        if len(who) >= 2:
            new = next(shared_names)
            shared.append(Assignment(new, ex.xreplace(rename)))
        else:
            (i,) = who
            new = next(local_names[i])
            locals_[i].append(Assignment(new, ex.xreplace(rename)))
        rename[sym] = new
    for i in take:
        out[i] = out[i].xreplace(rename)
    return shared, locals_, out
