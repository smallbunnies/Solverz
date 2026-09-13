"""Common subexpression elimination of one printed expression.

A kernel printed as one expression spells every subtree it repeats. The
Jacobian of a model whose intermediate quantities are substituted into
several equations repeats them at every chain-rule path, so a kernel of a
few hundred operations can print as tens of kilobytes. ``sympy.cse`` names
each subtree that occurs more than once, and the printers emit those names
as temporaries ahead of the statement that uses them.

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

#: prefix of the temporaries, reserved in ``Solverz_internal_prefixes``
CSE_PREFIX = '_sz_cse_'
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
