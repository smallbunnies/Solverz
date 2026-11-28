"""A named elementwise sub-expression that Solverz keeps as one node.

An intermediate quantity that a model writes as a Python local and uses in
several equations is substituted into each of them. SymPy holds a tree, not
a graph, so the chain rule copies the substituted expression along every
path of every derivative, and the Jacobian kernels of a model with a few
chained intermediates print tens of kilobytes each. Print-time ``cse``
(``Solverz/code_printer/python/cse.py``) recovers the copies inside one
kernel, after the differentiation has paid for them.

``Intermediate(name, expr)`` keeps ``expr`` as ONE node through
construction, differentiation and printing. The residual and every Jacobian
block are expressed in terms of the named intermediates and of their
derivatives, which are themselves named intermediates, and a kernel prints
the definitions it needs once, in dependency order, ahead of its
``return``. This is forward-mode differentiation on the expression graph.
The DAE gains no unknown, no row and no initial value, and its sparsity
pattern is the true dependency pattern.

The node is a ``Symbol`` subclass, an atom, with the definition as
metadata. A ``Function`` node with ``(name, expr)`` as arguments works too,
but SymPy walks the arguments of every ``Function`` in ``has``, ``atoms``,
``xreplace``, ``sort_key`` and, above all, in the ``replace`` epilogue of
``Derivative.__new__``, which runs after every ``diff``; a chain of six
such nodes then differentiated in 1.3 s and one of eight more slowly than
the inlined tree it replaces. Nothing descends into an atom: with the
SymPy caches cleared, a chain of 8 differentiates in 25 ms, one of 32 in
101 ms and one of 128 in 401 ms, linear in the depth.

Three consequences of being an atom are guarded here. ``free_symbols``
returns the free symbols of the definition, never the name, so that
``Eqn.SYMBOLS`` and ``derive_derivative`` see the true variables. A
substitution into the definition, by ``subs`` or ``xreplace``, raises
``NotImplementedError`` instead of leaving a stale definition in silence.
A definition may hold no matrix or indexed node, because ``has(Mat_Mul)``
and the ``LoopEqn`` body rewriter cannot look inside an atom.

A model that names nothing can have its nodes extracted: ``extract_intermediates``
runs one ``sympy.cse`` over the right-hand sides before differentiation and
wraps each subtree that occurs more than once as a node ``_ai_<n>``, so
that the chain rule copies nothing and the printers share the node like a
hand-named one; ``Model.create_instance(auto_intermediates=True)`` does
this for every plain equation of a model.
"""
from __future__ import annotations

import keyword
import re
from typing import Dict, Iterable, List, Sequence, Tuple

from sympy import (Basic, Derivative, Expr, Idx, Indexed, IndexedBase, Mul, Pow, S, Sum, Symbol, cse,
                   numbered_symbols, sympify)
from sympy.codegen.ast import Assignment
from sympy.core.relational import Relational
from sympy.logic.boolalg import BooleanAtom, BooleanFunction
from sympy.core.cache import cacheit
from sympy.core.sorting import default_sort_key
from sympy.printing.numpy import _known_constants_numpy, _known_functions_numpy
from sympy.printing.pycode import _known_constants_math, _known_functions, _known_functions_math

from Solverz.sym_algebra.functions import MatrixFunction, MatVecMul
from Solverz.sym_algebra.symbols import (IdxAliasVar, IdxPara, IdxVar, IndexPrinter, Para,
                                         Solverz_internal_name, Solverz_internal_prefixes,
                                         iAliasVar, iVar)
from Solverz.variable.ssymbol import sSym2Sym

#: the symbols a derivative may depend on and still be a Jacobian kernel
VARIABLES = (iVar, IdxVar, iAliasVar, IdxAliasVar)

#: node types a definition may not hold: an atom hides them from
#: ``has(Mat_Mul)``, ``has(Diag)`` and the ``LoopEqn`` body rewriter
FORBIDDEN_IN_DEFINITION = (MatrixFunction, MatVecMul, Indexed, IndexedBase, Sum, Idx, Derivative)

#: names the generated kernels assign or receive besides ``Solverz_internal_name``
_KERNEL_LOCALS = frozenset(Solverz_internal_name) | frozenset({'t', 'out', '_F_size_'})
#: names the generated kernels call: the module aliases of the printed code
#: and the functions and constants the SymPy printers emit bare, ``cos``,
#: ``sqrt``, ``pi``; a definition of that name would shadow them
_PRINTED_NAMES = (frozenset({'np', 'sps', 'SolCF', 'numpy', 'scipy', 'math', 'builtins', 'range', 'numba'})
                  | frozenset(_known_functions_numpy.values()) | frozenset(_known_constants_numpy.values())
                  | frozenset(_known_functions_math.values()) | frozenset(_known_constants_math.values())
                  | frozenset(_known_functions.values()))
#: the stage arguments ``y_0, y_1, ...`` of an FDAE kernel
_FDAE_STAGE = re.compile(r'^y_\d+$')
#: every helper the code generator emits starts with this
_RESERVED_PREFIX = '_sz_'
#: the prefix of the nodes ``extract_intermediates`` names; reserved to it in
#: ``Solverz_internal_prefixes``, so that no variable, parameter or hand-named
#: intermediate can carry it
AUTO_PREFIX = '_ai_'


def check_name(name, auto: bool = False) -> str:
    """The name, if it can be the local variable of a generated kernel;
    ``auto`` admits the prefix of ``extract_intermediates``."""
    if isinstance(name, Symbol):
        name = name.name
    if not isinstance(name, str) or not name.isidentifier() or keyword.iskeyword(name):
        raise ValueError(f"Intermediate name {name!r} is not a Python identifier")
    if name in _KERNEL_LOCALS or _FDAE_STAGE.match(name):
        raise ValueError(f"Intermediate name {name!r} is a local of the generated kernels")
    if name in _PRINTED_NAMES:
        raise ValueError(f"Intermediate name {name!r} is a module or function the generated kernels call")
    if name.startswith(AUTO_PREFIX):
        if auto:
            return name
        raise ValueError(f"Intermediate name {name!r} starts with the prefix {AUTO_PREFIX!r}, "
                         f"which is reserved to the nodes of extract_intermediates")
    if name.startswith(_RESERVED_PREFIX) or any(name.startswith(p) for p in Solverz_internal_prefixes):
        raise ValueError(f"Intermediate name {name!r} starts with the prefix {_RESERVED_PREFIX!r}, "
                         f"which the code generator reserves for its helpers")
    return name


def check_definition(name: str, expr) -> Expr:
    """The definition, if it is an elementwise expression."""
    if not isinstance(expr, Expr):
        raise TypeError(f"the definition of Intermediate {name!r} must be an expression, "
                        f"not {type(expr).__name__}")
    kinds = sorted({type(n).__name__ for n in expr.atoms(*FORBIDDEN_IN_DEFINITION)})
    if kinds:
        raise ValueError(f"the definition of Intermediate {name!r} holds {', '.join(kinds)}; "
                         f"an intermediate is elementwise, and an atom hides such a node from the "
                         f"matrix calculus and the LoopEqn rewriter")
    for s in expr.free_symbols:
        if isinstance(s, (Para, IdxPara)) and s.dim == 2:
            raise ValueError(f"the definition of Intermediate {name!r} holds the matrix parameter "
                             f"{getattr(s, 'name0', s.name)!r}; an intermediate is elementwise")
    return expr


def sanitize_var(s) -> str:
    """The part of a derivative's name that says what it is a derivative by.

    ``x`` gives ``x``; an indexed variable keeps its index, ``x[0]`` gives
    ``x_i0``, ``x[1:3]`` gives ``x_s1_3``, ``x[:3]`` gives ``x_s_3`` and
    ``x[-1]`` gives ``x_im1``, so that the derivatives by two slices of one
    variable are two names.
    """
    if isinstance(s, (IdxVar, IdxAliasVar)):
        index = s.index
        if isinstance(index, slice):
            tag = 's' + '_'.join('' if v is None else str(v)
                                 for v in (index.start, index.stop, index.step)).rstrip('_')
        else:
            tag = 'i' + IndexPrinter(index)
        return f"{s.name0}_{re.sub(r'[^0-9A-Za-z_]', '_', tag.replace('-', 'm'))}"
    return str(getattr(s, 'name', s))


class Intermediate(Symbol):
    """``Intermediate(name, expr)``: a named elementwise sub-expression.

    The node is an atom to SymPy and carries ``expr``, its definition, as
    metadata. Two constructions with an equal name and definition return the
    same object, so a copied or pickled node equals the original and
    ``atoms`` and ``==`` see one node.

    ``free_symbols`` is that of the definition. ``diff`` applies the chain
    rule to the definition and returns a new node ``<name>_d_<var>``, or the
    plain derivative when it holds neither a variable nor an intermediate,
    so that a parameter-only or numeric derivative stays a constant slice of
    the Jacobian, or zero. ``subs`` and ``xreplace`` into the definition
    raise. The printers emit the name only, since each kernel prints the
    definition once ahead of its use.
    """
    is_real = True
    _iterable = False  # sp.lambdify gets into an infinite loop otherwise
    _diff_wrt = False  # nothing is differentiated by an intermediate

    def __new__(cls, name, expr, _auto: bool = False):
        # ``_auto`` is the extractor's: it admits the prefix reserved to it
        name = check_name(name, auto=_auto)
        expr = check_definition(name, sympify(sSym2Sym(expr)))
        return cls._make(name, expr)

    @staticmethod
    @cacheit
    def _make(name: str, expr: Expr):
        # Not through Symbol.__new__, whose cache is keyed on the name alone;
        # cacheit on (name, expr) returns one object for equal arguments.
        obj = Symbol.__xnew__(Intermediate, name)
        obj.expr = expr
        obj._free = frozenset(expr.free_symbols)
        obj._deriv = {}
        return obj

    def _hashable_content(self):
        return super()._hashable_content() + (self.expr,)

    def __getnewargs_ex__(self):
        return (self.name, self.expr), {'_auto': self.name.startswith(AUTO_PREFIX)}

    @property
    def free_symbols(self):
        return set(self._free)

    def _eval_derivative_n_times(self, s, n):
        # AtomicExpr's version returns Piecewise((self, Eq(n, 0)), (0, True))
        # without ever calling _eval_derivative
        return Basic._eval_derivative_n_times(self, s, n)

    def _eval_derivative(self, s):
        if s in self._deriv:
            return self._deriv[s]
        # The derivative of a definition reaches every intermediate it reads,
        # so the descendants are differentiated first, deepest first: the
        # recursion below then stops at the memo of each child, and the
        # Python stack does not grow with the depth of a chain. With the
        # SymPy caches cleared, a chain of 32 overflowed the stack.
        for node in all_intermediates([self.expr]):
            if s not in node._deriv:
                node._deriv[s] = node._derivative(s)
        r = self._derivative(s)
        self._deriv[s] = r
        return r

    def _derivative(self, s):
        d = self.expr.diff(s)
        if d == 0:
            return S.Zero
        if not (any(isinstance(f, VARIABLES) for f in d.free_symbols) or direct_children(d)):
            return d  # a parameter-only or numeric derivative stays a constant slice
        # the derivative of an extracted node carries its prefix
        return Intermediate(f'{self.name}_d_{sanitize_var(s)}', d, _auto=self.name.startswith(AUTO_PREFIX))

    def _touches(self, old) -> bool:
        return bool(self.expr.has(old)) or bool(getattr(old, 'free_symbols', set()) & self._free)

    def _eval_subs(self, old, new):
        if self._touches(old):
            raise NotImplementedError(
                f"cannot substitute {old} into the definition of Intermediate {self.name!r}; "
                f"build the intermediate from the substituted expression instead")
        return None

    def _xreplace(self, rule):
        if self in rule:
            return rule[self], True
        # a rule with keys is checked against the definition; a rule that
        # only answers ``in``, such as the ``Transform`` that ``simplify``
        # and ``solve`` pass, cannot be, and nothing descends into an atom
        for old in (rule.keys() if hasattr(rule, 'keys') else ()):
            if isinstance(old, Basic) and self._touches(old):
                raise NotImplementedError(
                    f"cannot replace {old} inside the definition of Intermediate {self.name!r}; "
                    f"build the intermediate from the replaced expression instead")
        return self, False

    def _sympyrepr(self, printer, **kwargs):
        return f"Intermediate({self.name!r}, {printer._print(self.expr)})"

    def _numpycode(self, printer, **kwargs):
        return self.name

    def _pythoncode(self, printer, **kwargs):
        return self.name

    def _lambdacode(self, printer, **kwargs):
        return self.name


def direct_children(expr) -> set:
    """The intermediates ``expr`` holds directly; an atom is never descended
    into, so these are exactly the direct children."""
    return expr.atoms(Intermediate) if isinstance(expr, Basic) else set()


def _by_name(node: Intermediate):
    return node.name, default_sort_key(node.expr)


def all_intermediates(exprs: Iterable) -> List[Intermediate]:
    """Every intermediate the expressions need, transitively, each once, in
    dependency order: a definition comes after the definitions it reads.
    Children are visited in name order, so the order is the same in every
    process."""
    roots = set()
    for e in exprs:
        roots |= direct_children(e)
    order, done, active = [], set(), set()
    stack = [(node, False) for node in sorted(roots, key=_by_name, reverse=True)]
    while stack:
        node, expanded = stack.pop()
        if node in done:
            continue
        if expanded:
            done.add(node)
            active.discard(node)
            order.append(node)
            continue
        if node in active:
            continue
        active.add(node)
        stack.append((node, True))
        for child in sorted(direct_children(node.expr), key=_by_name, reverse=True):
            if child not in done:
                stack.append((child, False))
    return order


def intermediate_statements(exprs: Sequence, reserved: Iterable[str] = ()) -> Tuple[List[Assignment], list]:
    """``(assignments, reduced)``: one ``Assignment`` per intermediate the
    expressions need, in dependency order and each once, and the expressions
    with their intermediates replaced by plain symbols of the same names.

    Raises ``ValueError`` when two distinct nodes carry one name, since the
    name is the local variable of the kernel, and when a name is among
    ``reserved``, the symbols of the kernel. An expression without
    intermediates is returned as it is.
    """
    order = all_intermediates(exprs)
    by_name: Dict[str, List[Intermediate]] = {}
    for node in order:
        by_name.setdefault(node.name, []).append(node)
    dup = sorted(k for k, v in by_name.items() if len(v) > 1)
    if dup:
        raise ValueError(f"Intermediate name(s) {dup} are bound to more than one definition in one kernel")
    clash = sorted(set(by_name) & set(reserved))
    if clash:
        raise ValueError(f"Intermediate name(s) {clash} collide with a variable or parameter of the kernel")
    return definitions_of(order), [_reduce(e) for e in exprs]


def definitions_of(nodes: Sequence[Intermediate]) -> List[Assignment]:
    """One ``Assignment`` per node, in the given order, each definition
    with its direct children reduced to plain symbols of their names. The
    closure is not taken: a node the definitions read and the sequence does
    not hold stays a name, which the caller binds."""
    return [Assignment(Symbol(node.name, real=True), _reduce(node.expr)) for node in nodes]


def _reduce(expr):
    children = direct_children(expr)
    if not children:
        return expr
    return expr.xreplace({c: Symbol(c.name, real=True) for c in children})


#: the boolean nodes a definition cannot hold: ``cse`` lifts a condition of
#: a ``Piecewise`` out on its own, and an intermediate is an expression
_BOOLEAN = (Relational, BooleanFunction, BooleanAtom)


def can_be_extracted(expr) -> bool:
    """Whether ``extract_intermediates`` may take a subtree of ``expr`` as a
    definition: an elementwise expression with no matrix, indexed,
    unevaluated or boolean node and no matrix parameter, the rule of
    ``check_definition`` (which sees the atoms of a subtree; a condition of
    a ``Piecewise`` is a subtree too)."""
    if not isinstance(expr, Expr) or expr.has(*FORBIDDEN_IN_DEFINITION, *_BOOLEAN):
        return False
    return not any(isinstance(s, (Para, IdxPara)) and s.dim == 2 for s in expr.free_symbols)


def _trivial(expr) -> bool:
    """A definition of one cheap operation on an atom, a negation or a
    scalar multiple or an integer power of it: not worth a node, whose
    store and loads cost more than the operation."""
    if isinstance(expr, Mul) and len(expr.args) == 2 and expr.args[0].is_Number and expr.args[1].is_Atom:
        return True
    return isinstance(expr, Pow) and expr.base.is_Atom and expr.exp.is_Integer


def extract_intermediates(exprs: Sequence, prefix: str = AUTO_PREFIX, start: int = 0
                          ) -> Tuple[List[Intermediate], list]:
    """``(nodes, reduced)``: one ``Intermediate`` per subtree that occurs more
    than once in the expressions, within one or across several, named
    ``<prefix><n>`` from ``start`` in dependency order, and the expressions
    with each subtree replaced by its node. The nodes the expressions
    already hold are atoms to the search and stay as they are. An
    expression that :func:`can_be_extracted` refuses takes no part and
    comes back as it is; a subtree of one cheap operation on an atom, a
    negation, a scalar multiple, an integer power, is put back where it
    occurs rather than made a node.

    One ``sympy.cse`` over the right-hand sides before differentiation
    costs milliseconds; the same repeats found after differentiation, by
    print-time cse, have been copied along every path of the chain rule
    first, see the module docstring. The reduced expressions evaluate to
    the originals to rounding: ``cse`` may factor a common part of a sum,
    which changes the order of an accumulation.
    """
    exprs = list(exprs)
    take = [i for i, e in enumerate(exprs) if can_be_extracted(e)]
    if not take:
        return [], exprs
    reps, red = cse([exprs[i] for i in take], symbols=numbered_symbols('_sz_ai_tmp_', real=True),
                    optimizations=None, order='canonical')
    if not reps:
        return [], exprs
    # a temporary maps to its node, or to its expression when it is not
    # worth a node; a later definition reads earlier temporaries
    node_of: Dict[Symbol, Expr] = {}
    nodes: List[Intermediate] = []
    for sym, ex in reps:
        ex = ex.xreplace(node_of)
        if _trivial(ex):
            node_of[sym] = ex
            continue
        node = Intermediate(f'{prefix}{start + len(nodes)}', ex, _auto=True)
        node_of[sym] = node
        nodes.append(node)
    for i, r in zip(take, red):
        exprs[i] = r.xreplace(node_of)
    return nodes, exprs


def symbol_names(exprs: Iterable) -> set:
    """The names of the variables and parameters the expressions read, as
    ``Eqn.SYMBOLS`` keys them: an indexed symbol by its base name."""
    names = set()
    for e in exprs:
        if not isinstance(e, Basic):
            continue
        for s in e.free_symbols:
            if isinstance(s, (IdxVar, IdxPara, IdxAliasVar)):
                names.add(s.name0)
                names.update(s.SymInIndex)
            elif isinstance(s, Symbol):
                names.add(s.name)
    return names
