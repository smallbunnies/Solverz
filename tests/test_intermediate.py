"""``Intermediate(name, expr)``, a named elementwise sub-expression kept as one node.

The node is a ``Symbol`` subclass, an atom, with its definition as metadata;
``free_symbols`` is the definition's, ``diff`` applies the chain rule to the
definition and returns a named node ``<name>_d_<var>``, or the plain
derivative when it holds neither a variable nor an intermediate, and the
printers emit the definitions a kernel needs once, in dependency order,
ahead of the expression that reads them. The module backend computes each
definition once per call, in a node function whose buffer the kernels read
slices of, so that a definition several kernels read is printed, compiled
and evaluated once.
"""
import copy
import os
import pickle
import re
import subprocess
import sys
import textwrap

import numpy as np
import pytest
import sympy as sp
from sympy import Symbol, pycode

from Solverz import (Intermediate, Var, Param, Eqn, Ode, Model, LoopEqn, Idx, Mat_Mul, Saturation, sin, exp,
                     AliasVar, made_numerical, module_printer)
from Solverz.equation.equations import AE, DAE, FDAE
from Solverz.code_printer.python.module.module_generator import generate_modules, module_sources
from Solverz.num_api.module_parser import modules as _num_modules
from Solverz.sym_algebra.intermediate import (all_intermediates, definitions_of, direct_children,
                                              intermediate_statements, sanitize_var, symbol_names)
from Solverz.sym_algebra.symbols import Solverz_internal_name


# ----------------------------------------------------------------------
# fixtures
# ----------------------------------------------------------------------

def three_unit_nodes():
    """The two chained intermediates of the three-unit DAE of the design."""
    x1, x2 = Var('x1', [0.1, 0.2, 0.3]), Var('x2', [1.0, 2.0, 3.0])
    k, a = Param('k', [0.5, 0.7, 0.9]), Param('a', [0.5, 1.0, 1.5])
    h1 = Intermediate('h1', sin(x1) * x2 + a * x1)
    h2 = Intermediate('h2', h1 ** 2 / (1 + h1 ** 2) + Saturation(h1, 0, 1))
    return x1, x2, k, a, h1, h2


# ----------------------------------------------------------------------
# the node
# ----------------------------------------------------------------------

def test_an_equal_construction_is_the_same_object():
    x1, x2, k, a, h1, h2 = three_unit_nodes()
    again = Intermediate('h1', sin(x1) * x2 + a * x1)
    assert again is h1 and again == h1 and hash(again) == hash(h1)
    other = Intermediate('h1', sin(x1) * x2)
    assert other != h1 and other is not h1, 'one name, another definition: another node'
    assert h1 != Symbol('h1'), 'a plain symbol of the name is not the node'
    assert Intermediate(Symbol('h3'), x1).name == 'h3', 'a Symbol is accepted for the name'
    assert Intermediate('v', x1).expr == x1.symbol, 'a bare Var unwraps to its symbol'


def test_free_symbols_are_those_of_the_definition_never_the_name():
    x1, x2, k, a, h1, h2 = three_unit_nodes()
    assert {s.name for s in h1.free_symbols} == {'a', 'x1', 'x2'}
    assert {s.name for s in h2.free_symbols} == {'a', 'x1', 'x2'}, 'transitively through h1'
    assert h2.atoms(Intermediate) == {h2}, 'an atom is never descended into'
    assert direct_children(h2.expr) == {h1} and direct_children(h1.expr) == set()
    assert direct_children(2.0) == set()
    assert symbol_names([h2 * k, x1[0:2]]) == {'a', 'x1', 'x2', 'k'}


def test_a_copied_or_pickled_node_is_the_original():
    x1, x2, k, a, h1, h2 = three_unit_nodes()
    assert copy.deepcopy(h2) is h2
    back = pickle.loads(pickle.dumps(h2))
    assert back == h2 and back.expr == h2.expr and back.free_symbols == h2.free_symbols


def test_the_derivative_is_a_named_node_of_the_chain_rule():
    x1, x2, k, a, h1, h2 = three_unit_nodes()
    d1 = h1.diff(x1.symbol)
    assert isinstance(d1, Intermediate) and d1.name == 'h1_d_x1'
    assert d1.expr == (sin(x1) * x2 + a * x1).diff(x1.symbol)
    assert h1.diff(x1.symbol) is d1, 'memoized per node'
    d2 = h2.diff(x1.symbol)
    assert d2.name == 'h2_d_x1' and direct_children(d2.expr) == {h1, d1}
    assert str(d2.expr).count('Saturation') == 0 and 'h1_d_x1' in str(d2.expr)
    assert (-k * h2 + 0.3).diff(x1.symbol) == -k.symbol * d2
    assert (h1 * x2 - x1).diff(x2.symbol) == h1 + h1.diff(x2.symbol) * x2.symbol
    assert h2.diff(x1.symbol, 2).name == 'h2_d_x1_d_x1', 'second order names both variables'
    assert h1.diff(Var('z', 1).symbol) == 0


def test_a_parameter_only_or_numeric_derivative_stays_a_plain_expression():
    """The constant-slice rule: a block that depends on no variable is not
    made a kernel, so a Param-only derivative is the Param and a numeric one
    the number."""
    x = Var('x', [1.0, 2.0])
    k = Param('k', [2.0, 3.0])
    assert (Intermediate('g', k * x) - x).diff(x.symbol) == k.symbol - 1
    assert (Intermediate('c2', 0 * x + 3) - x).diff(x.symbol) == -1
    c = Intermediate('c', 2 * k)
    dg = Intermediate('g2', c * x).diff(x.symbol)
    assert isinstance(dg, Intermediate) and dg.expr == c, \
        'a derivative that reads an intermediate is named, so its definition is printed'


def test_a_substitution_into_the_definition_raises():
    x1, x2, k, a, h1, h2 = three_unit_nodes()
    with pytest.raises(NotImplementedError, match='definition of Intermediate'):
        h1.subs(x1.symbol, 2)
    with pytest.raises(NotImplementedError, match='definition of Intermediate'):
        (h2 * k).subs(sin(x1), x1.symbol)
    with pytest.raises(NotImplementedError, match='definition of Intermediate'):
        (h2 + 1).xreplace({x2.symbol: x1.symbol})
    with pytest.raises(NotImplementedError, match='definition of Intermediate'):
        h2.subs(h1, x1.symbol)  # a child inside the definition
    z = Var('z', 1)
    assert (h1 + z).subs(z.symbol, 2) == h1 + 2, 'a symbol the definition does not read'
    assert (h1 * 2).xreplace({h1: Symbol('h1')}) == 2 * Symbol('h1'), 'the node itself is replaceable'
    with pytest.raises(ValueError):
        (x1 * 2).diff(h1)


@pytest.mark.parametrize('name', ['1h', 'h-1', 'class', 'None', '', 't', 'out', '_F_size_', 'y_0', 'y_12',
                                  '_sz_cse_0', '_sz_mm_1', '_sz_anything'] + Solverz_internal_name)
def test_a_name_the_kernel_cannot_bind_is_refused(name):
    with pytest.raises(ValueError, match='Intermediate name'):
        Intermediate(name, Var('x', 1) * 2)


def test_a_matrix_or_indexed_definition_is_refused():
    x = Var('x', [1.0, 2.0])
    A = Param('A', [[1.0, 2.0], [3.0, 4.0]], dim=2, sparse=True)
    with pytest.raises(ValueError, match='Mat_Mul'):
        Intermediate('m', Mat_Mul(A, x))
    with pytest.raises(ValueError, match='matrix parameter'):
        Intermediate('m', 2 * A)
    i = sp.Idx('i', 2)
    xs = sp.IndexedBase('x')
    with pytest.raises(ValueError, match='Indexed'):
        Intermediate('m', xs[i] * 2)
    with pytest.raises(ValueError, match='Sum'):
        Intermediate('m', sp.Sum(xs[i], (i, 0, 1)))
    with pytest.raises(TypeError):
        Intermediate('m', 'x + 1')


def test_derivative_names_keep_the_index():
    x = Var('x', [1.0, 2.0, 3.0])
    assert sanitize_var(x.symbol) == 'x'
    assert sanitize_var(x[0]) == 'x_i0' and sanitize_var(x[-1]) == 'x_im1'
    assert sanitize_var(x[1:3]) == 'x_s1_3' and sanitize_var(x[:3]) == 'x_s_3' and sanitize_var(x[0:4:2]) == 'x_s0_4_2'
    h = Intermediate('h', x[0:2] * x[2] + x[1:3])
    assert h.diff(x[0:2]).name == 'h_d_x_s0_2' and h.diff(x[2]).name == 'h_d_x_i2'
    assert h.diff(x[1:3]) == 1


def test_statements_come_once_each_in_dependency_order():
    x1, x2, k, a, h1, h2 = three_unit_nodes()
    exprs = [-k * h2 + 0.3, h1 * x2 - x1, h2.diff(x1.symbol) * k]
    # roots in name order, each after its children: h1, h2, then h2_d_x1 pulls h1_d_x1 in
    assert [n.name for n in all_intermediates(exprs)] == ['h1', 'h2', 'h1_d_x1', 'h2_d_x1']
    stmts, reduced = intermediate_statements(exprs, reserved=['x1', 'x2', 'k', 'a'])
    assert [str(s.lhs) for s in stmts] == ['h1', 'h2', 'h1_d_x1', 'h2_d_x1']
    assert pycode(stmts[0]) == 'h1 = a*x1 + x2*np.sin(x1)'
    # the definitions of a given sequence only, the closure not taken
    own = definitions_of([h2, h2.diff(x1.symbol)])
    assert [str(s.lhs) for s in own] == ['h2', 'h2_d_x1'] and own[0] == stmts[1] and own[1] == stmts[3]
    assert all(not direct_children(s.rhs) for s in stmts) and all(not direct_children(r) for r in reduced)
    assert reduced[0] == -k.symbol * Symbol('h2', real=True) + 0.3
    assert intermediate_statements([x1 * 2, 3.0]) == ([], [x1.symbol * 2, 3.0]), 'no intermediate, nothing changes'
    assert all_intermediates([h2]) == [h1, h2] and all_intermediates([h1, h2]) == [h1, h2]


def test_a_deep_chain_differentiates_without_growing_the_stack():
    """The derivative of a definition reaches every intermediate it reads,
    so the descendants are differentiated first, deepest first, and the
    recursion stops at the memo of each child. With the SymPy caches
    cleared, so that no memo is warm, a chain of 32 overflowed the stack
    before this order was imposed; 128 is well past that."""
    sp.core.cache.clear_cache()
    x = Var('x', [0.3])
    h = x
    for i in range(1, 129):
        h = Intermediate(f'h{i}', sin(h) * h + h ** 2 / (1 + h ** 2))
    d = h.diff(x.symbol)
    assert d.name == 'h128_d_x'
    stmts, (reduced,) = intermediate_statements([d])
    assert len(stmts) == 2 * 128 - 1 and str(reduced) == 'h128_d_x'


def test_two_definitions_of_one_name_or_a_reserved_name_raise_at_print_time():
    x1, x2, k, a, h1, h2 = three_unit_nodes()
    other = Intermediate('h1', sin(x1) * x2)
    with pytest.raises(ValueError, match=r"\['h1'\].*more than one definition"):
        intermediate_statements([h2 + other])
    with pytest.raises(ValueError, match=r"\['h1'\].*collide"):
        intermediate_statements([h2], reserved={'h1'})


# ----------------------------------------------------------------------
# the equation, the system and the model
# ----------------------------------------------------------------------

def three_unit_dae(use_inter):
    """The three-unit DAE of the design, written with two chained
    intermediates or with the expressions substituted."""
    m = Model()
    m.x1 = Var('x1', [0.1, 0.2, 0.3])
    m.x2 = Var('x2', [1.0, 2.0, 3.0])
    m.k = Param('k', [0.5, 0.7, 0.9])
    m.a = Param('a', [0.5, 1.0, 1.5])
    m.u = Param('u', 0.3)
    h1 = sin(m.x1) * m.x2 + m.a * m.x1
    if use_inter:
        h1 = Intermediate('h1', h1)
        m.h1 = h1
    h2 = h1 ** 2 / (1 + h1 ** 2) + Saturation(h1, 0, 1)
    if use_inter:
        h2 = Intermediate('h2', h2)
    x1v, x2v, av = np.array([0.1, 0.2, 0.3]), np.array([1.0, 2.0, 3.0]), np.array([0.5, 1.0, 1.5])
    h1v = np.sin(x1v) * x2v + av * x1v
    m.y = Var('y', h1v ** 2 / (1 + h1v ** 2) + np.clip(h1v, 0, 1))
    m.f1 = Ode('f1', -m.k * h2 + m.u, m.x1)
    m.f2 = Ode('f2', h1 * m.x2 - m.x1, m.x2)
    m.g = Eqn('g', m.y - h2)
    return m.create_instance()


def _args(eqs, eqn_name, y):
    values = {name: p.v for name, p in eqs.PARAM.items()}
    values.update({name: y[name] for name in y.var_list})
    return [values[name] for name in eqs.EQNs[eqn_name].SYMBOLS]


def test_the_equation_lists_its_intermediates_and_evaluates_through_them():
    eqs, y0 = three_unit_dae(True)
    plain, _ = three_unit_dae(False)
    f1 = eqs.EQNs['f1']
    assert [n.name for n in f1.intermediates] == ['h1', 'h2']
    assert list(f1.SYMBOLS) == ['a', 'k', 'u', 'x1', 'x2'], 'the true variables, never a name'
    assert [n.name for n in eqs.EQNs['g'].intermediates] == ['h1', 'h2']
    assert plain.EQNs['f1'].intermediates == ()
    # the lambdified equation prints each definition once ahead of its return
    np.testing.assert_allclose(f1.NUM_EQN(*_args(eqs, 'f1', y0)),
                               plain.EQNs['f1'].NUM_EQN(*_args(plain, 'f1', y0)), rtol=0, atol=1e-15)
    np.testing.assert_allclose(eqs.F(0, y0), plain.F(0, y0), rtol=0, atol=1e-15)
    # the system lists every node of every equation and derivative, each once
    assert [n.name for n in eqs.intermediates] == ['h1', 'h2', 'h1_d_x1', 'h2_d_x1', 'h1_d_x2', 'h2_d_x2']
    assert plain.intermediates == []


def test_the_model_keeps_the_intermediates_it_was_given():
    m = Model()
    m.x = Var('x', [1.0, 2.0])
    m.k = Param('k', 2.0)
    m.h = Intermediate('h', m.k * m.x ** 2)
    m.e = Eqn('e', m.h - 1)
    eqs, y0 = m.create_instance()
    assert list(m.inter_dict) == ['h'] and m.inter_dict['h'] is m.h
    assert [n.name for n in eqs.intermediates] == ['h', 'h_d_x']
    other = Model()
    other.add(m.h)
    assert other.h is m.h


def test_a_jacobian_block_is_a_named_derivative_or_a_constant_slice():
    eqs, y0 = three_unit_dae(True)
    eqs.FormJac(y0)
    blocks = {(e, v.name): jb for e, row in eqs.jac.blocks_sorted.items() for v, jb in row.items()}
    assert str(blocks['f1', 'x1'].SpDeriExpr) == '-h2_d_x1*k'
    assert str(blocks['f2', 'x2'].SpDeriExpr) == 'h1 + h1_d_x2*x2'
    assert all(jb.DiffVarType == 'vector' and jb.SpEleSize == 3 for jb in blocks.values())
    assert all(jb.DeriType == 'vector' and not jb.IsDeriNumber
               for key, jb in blocks.items() if key != ('g', 'y'))
    assert blocks['g', 'y'].IsDeriNumber and blocks['g', 'y'].DeriType == 'scalar'
    x = Var('x', [1.0, 2.0])
    k = Param('k', [2.0, 3.0])
    for rhs, text, is_number in ((Intermediate('g', k * x) - x, 'k - 1', False),
                                 (Intermediate('c2', 0 * x + 3) - x, '-1', True)):
        m = Model()
        m.x, m.k = x, k
        m.e = Eqn('e', rhs)
        eqs, y0 = m.create_instance()
        eqs.FormJac(y0)
        jb = eqs.jac.blocks_sorted['e'][x.symbol]
        assert str(jb.DeriExpr) == text and jb.IsDeriNumber is is_number


def test_a_name_that_is_also_a_symbol_is_refused_at_every_level():
    x = Var('x', [1.0, 2.0])
    k = Param('k', 1.0)
    with pytest.raises(ValueError, match=r"\['x'\].*equation 'e'"):
        Eqn('e', Intermediate('x', k * x) + x)
    h = Var('h', [1.0, 2.0])
    with pytest.raises(ValueError, match=r"\['h'\].*of the system"):
        AE([Eqn('e1', Intermediate('h', k * x) - x), Eqn('e2', h - 1)])
    m = Model()
    m.x, m.k = x, k
    m.unused = Var('h', [1.0, 2.0])  # no equation reads it, so only the model can tell
    m.e = Eqn('e', Intermediate('h', k * x) - x)
    with pytest.raises(ValueError, match=r"\['h'\].*of the model"):
        m.create_instance()


def test_two_definitions_of_one_name_are_refused():
    x = Var('x', [1.0, 2.0])
    k = Param('k', 1.0)
    with pytest.raises(ValueError, match="'h' is bound to two definitions in equation 'e'"):
        Eqn('e', Intermediate('h', k * x) + Intermediate('h', 2 * x))
    with pytest.raises(ValueError, match="'h' of equation 'e2' is bound to another definition"):
        AE([Eqn('e1', Intermediate('h', k * x) - x), Eqn('e2', Intermediate('h', 2 * x) - x)])
    same = AE([Eqn('e1', Intermediate('h', k * x ** 2) - x), Eqn('e2', Intermediate('h', k * x ** 2) - 2 * x)])
    assert [n.name for n in same.intermediates] == ['h', 'h_d_x'], 'one definition in two equations is one node'


def test_matrix_and_loop_equations_refuse_an_intermediate():
    x = Var('x', [1.0, 2.0])
    k = Param('k', 1.0)
    A = Param('A', [[1.0, 2.0], [3.0, 4.0]], dim=2, sparse=True)
    with pytest.raises(NotImplementedError, match='Mat_Mul'):
        Eqn('e', Mat_Mul(A, x) + Intermediate('h', k * x))
    i = Idx('i')
    xs = sp.IndexedBase('x')
    with pytest.raises(NotImplementedError, match='LoopEqn'):
        LoopEqn('f', outer_index=i, n_outer=2, body=xs[i] * Intermediate('h', 2 * k), var_map={'x': x})


# ----------------------------------------------------------------------
# the printers and the numerical form
# ----------------------------------------------------------------------
# What the printers and the numerical form do with an ``Intermediate``.
#
# The equation, the system and the model are tested above. This part tests the
# two printers. The inline printer prints the definitions a function needs
# once, in dependency order, ahead of the expression that reads them, and
# prints no other; the module printer computes them once per call in node
# functions and hands the kernels the slices they read, see the last section;
# and the values agree with the same model written with the definitions
# substituted inline, which is the reference every gate compares against.
#
# The gate is 1e-14 of the largest entry rather than the bit, as in
# ``tests/test_cse.py``: the named model divides and multiplies in another
# order than the inlined one, and print-time ``cse`` rewrites ``a/b`` as
# ``a*(1/b)``. The count of bit-identical entries is printed.

# ----------------------------------------------------------------------
# fixtures
# ----------------------------------------------------------------------

def cancel_model(use_inter):
    """``v * ((3w + 1)/v)``: SymPy cancels the factor once the definition is
    substituted, so the inlined model has no ``e1``/``v`` block at all. ``v``
    is a power of two, so that cancellation is exact in floating point."""
    m = Model()
    m.v = Var('v', [1.0, 2.0])
    m.w = Var('w', [0.5, 1.5])
    md = (3 * m.w + 1) / m.v
    if use_inter:
        md = Intermediate('md', md)
    m.e1 = Eqn('e1', m.v * md - 2)
    m.e2 = Eqn('e2', m.w ** 2 + m.v - 3)
    return m.create_instance()


def chain(depth, named):
    """``h_i = sin(h_{i-1})*h_{i-1} + h_{i-1}**2/(1 + h_{i-1}**2)`` from
    ``h_0 = x``. Each level reads its argument three times."""
    x = Var('x', [0.3])
    h = x
    for i in range(1, depth + 1):
        e = sin(h) * h + h ** 2 / (1 + h ** 2)
        h = Intermediate(f'h{i}', e) if named else e
    return Eqn('e', h), x


def fdae_model(use_inter):
    """A definition that reads the alias variable ``x_tag_0`` of the previous
    step. The square makes the Jacobian a kernel rather than a constant, so
    the derivative node is printed too."""
    m = Model()
    m.x = Var('x', [1.0, 2.0])
    m.x0 = AliasVar('x', init=m.x)
    h = 0.5 * (m.x + m.x0) ** 2
    if use_inter:
        h = Intermediate('h', h)
    m.e = Eqn('e', m.x - m.x0 - 0.1 * h)
    return m.create_instance()


def sliced_model(use_inter):
    """Two slices of one variable in one definition. They are two symbols, so
    the definition has the two derivatives ``h_d_x_s0_2`` and ``h_d_x_i2``."""
    m = Model()
    m.x = Var('x', [1.0, 2.0, 3.0])
    m.a = Param('a', [0.1, 0.2])
    h = m.x[0:2] * m.x[2] + m.a
    if use_inter:
        h = Intermediate('h', h)
    m.e1 = Eqn('e1', h - 1)
    m.e2 = Eqn('e2', m.x[2] ** 2 - 4)
    return m.create_instance()


def const_slice_model():
    """The two sides of the constant-slice rule in one model: ``d(f)/dx`` is
    the parameter expression ``k - 1`` and ``d(c)/dz`` the literal ``-1``."""
    m = Model()
    m.x = Var('x', [1.0, 2.0])
    m.z = Var('z', [0.5, 1.5])
    m.k = Param('k', [2.0, 3.0])
    m.f = Eqn('f', Intermediate('g', m.k * m.x) - m.x)
    m.c = Eqn('c', Intermediate('c2', 0 * m.z + 3) - m.z)
    return m.create_instance()


# ----------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------

def _F(num, eqs, y):
    if isinstance(eqs, FDAE):
        return np.asarray(num.F(0.0, y, num.p, y), dtype=float)
    if isinstance(eqs, DAE):
        return np.asarray(num.F(0.0, y, num.p), dtype=float)
    return np.asarray(num.F(y, num.p), dtype=float)


def _J(num, eqs, y, dense=True):
    if isinstance(eqs, FDAE):
        J = num.J(0.0, y, num.p, y)
    elif isinstance(eqs, DAE):
        J = num.J(0.0, y, num.p)
    else:
        J = num.J(y, num.p)
    return J.toarray() if dense else J


def agree(a, b, label, tol=1e-14):
    """``b`` equals ``a`` to ``tol`` of the largest entry of ``a``; the count
    of bit-identical entries is printed."""
    a, b = np.asarray(a, dtype=float).ravel(), np.asarray(b, dtype=float).ravel()
    same = int(np.sum(a == b))
    scale = max(float(np.abs(a).max()), np.finfo(float).tiny)
    rel = float(np.abs(a - b).max()) / scale
    print(f'{label}: bit-identical {same}/{a.size}, max relative difference {rel:.3e}')
    assert rel <= tol, (label, rel)


def points(y0, seed=0):
    y = np.asarray(y0.array, dtype=float)
    rng = np.random.default_rng(seed)
    r = rng.standard_normal(y.size)
    return y, y * (1 + 1e-3 * r) + 1e-3 * r


def defines(code, name):
    """The line numbers of ``code`` that assign the definition of ``name``;
    a line that reads the value back from a node buffer is not one."""
    return [i for i, line in enumerate(code.splitlines())
            if re.match(rf'\s*{re.escape(name)} = (?!_(?:H|DH|D2H)_\[)', line)]


def module_text(eqs, y0, **kw):
    """The ``num_func.py`` of the module backend, printed without writing
    or compiling it."""
    gen = generate_modules(eqs, y0, numba=False, **kw)
    return module_sources('m', gen['code_dict'], gen['eqn_type'], gen['eqn_parameter'],
                          _num_modules, False)[1]


def function(code, name):
    """The text of the function ``name`` in ``code``, which defines it once."""
    parts = code.split(f'def {name}(')
    assert len(parts) == 2, f'{name} is defined {len(parts) - 1} times'
    return 'def ' + name + '(' + re.split(r'\n\r?\n', parts[1])[0]


def first(code, pattern):
    """The line number of the first line matching ``pattern``."""
    for i, line in enumerate(code.splitlines()):
        if re.search(pattern, line):
            return i
    raise AssertionError(f'{pattern!r} is nowhere in the code')


def kernel(code, prefix, doc):
    """The body, up to its ``return``, of the module kernel of that prefix
    whose provenance docstring is ``doc``. The numbering of the kernels is
    not part of the contract, the docstring is."""
    for part in code.split(f'def {prefix}')[1:]:
        if f'"""{doc}"""' in part.split('return')[0]:
            return part.split('return')[0]
    raise AssertionError(f'no {prefix} kernel carries the docstring {doc!r}')


def defines_what_it_reads(code, names, label=''):
    """Every intermediate the code mentions is assigned once in it and ahead
    of every line that reads it. A name the code does not mention is no
    failure, since a kernel prints only the definitions it needs."""
    lines = code.splitlines()
    for name in names:
        at = defines(code, name)
        reads = [i for i, line in enumerate(lines)
                 if re.search(rf'\b{name}\b', line) and i not in at]
        if not at and not reads:
            continue
        assert len(at) == 1, f'{label}: {name} is assigned {len(at)} times, not once'
        assert not reads or at[0] < reads[0], f'{label}: {name} is read before it is defined'


# ----------------------------------------------------------------------
# the printed code
# ----------------------------------------------------------------------

def test_the_inline_kernels_define_what_they_read_once_and_ahead_of_it():
    """Each inline function defines the intermediates it reads and only
    those. ``F_`` reads the residual, so it defines no derivative. ``J_``
    reads the chain rule, which expresses ``d(h2)/d(x1)`` in ``h1`` and
    ``d(h1)/d(x1)`` and never in ``h2``, so it defines no ``h2``."""
    eqs, y0 = three_unit_dae(True)
    names = [n.name for n in eqs.intermediates]
    _, code = made_numerical(eqs, y0, backend='inline', make_hvp=True, output_code=True)
    for key in ('F', 'J', 'HVP'):
        defines_what_it_reads(code[key], names, key)
    for name in ('h1', 'h2'):
        assert first(code['F'], r'k = p_\["k"\]') < defines(code['F'], name)[0], \
            'the definitions come after the parameter loads, which they may read'
        assert defines(code['F'], name)[0] < first(code['F'], r'_F_\[')
    assert not defines(code['F'], 'h2_d_x1'), 'F_ needs no derivative'
    for name in ('h1', 'h1_d_x1', 'h2_d_x1'):
        assert defines(code['J'], name)[0] < first(code['J'], r'row\.extend'), \
            'the definitions come before the first Jacobian block'
    assert not defines(code['J'], 'h2'), 'a kernel defines only what it reads'
    assert defines(code['HVP'], 'h2_d_x1_d_x1')[0] < first(code['HVP'], r'row\.extend')
    # the block of f1: x1' = -k*h2 + u is the named derivative, not its tree
    assert str(eqs.jac.blocks_sorted['f1'][eqs.EQNs['f1'].diff_var].SpDeriExpr) == '-h2_d_x1*k'
    # pycode orders the factors of a Mul by its own rule, the reverse of str
    assert '-k*h2_d_x1' in code['J']


def test_the_module_kernels_carry_their_own_definitions_when_sharing_is_off(tmp_path):
    """The form before the node functions, kept behind
    ``shared_intermediates=False``: a module kernel is a function of its
    own, so it defines what it reads ahead of its ``return``, and no kernel
    defines what it does not read. No node function and no buffer exist."""
    eqs, y0 = three_unit_dae(True)
    names = [n.name for n in eqs.intermediates]
    _, code = made_numerical(eqs, y0, backend='module', directory=str(tmp_path), make_hvp=True,
                             jit=False, output_code=True, shared_intermediates=False)
    for prefix, text in (('inner_F', code['F']), ('inner_J', code['J']),
                         ('inner_Hvp', code['module'])):
        for part in text.split(f'def {prefix}')[1:]:
            defines_what_it_reads(part.split('return')[0], names, prefix)
    f1, f2 = kernel(code['F'], 'inner_F', 'f1'), kernel(code['F'], 'inner_F', 'f2')
    assert defines(f1, 'h1') and defines(f1, 'h2')
    assert defines(f2, 'h1') and 'h2' not in f2, 'f2 reads h1 only, so its kernel defines h1 only'
    dj = kernel(code['J'], 'inner_J', 'd(f1)/d(x1)')
    assert defines(dj, 'h1')[0] < defines(dj, 'h1_d_x1')[0] < defines(dj, 'h2_d_x1')[0], \
        'dependency order: a definition comes after the ones it reads'
    hvp = code['module'].split('def inner_Hvp0')[1].split('return')[0]
    assert defines(hvp, 'h1') and defines(hvp, 'h2_d_x1_d_x1')
    assert 'inner_H(' not in code['module'] and '_H_' not in code['module']
    assert code['module'].count('h1 = a*x1 + x2*np.sin(x1)') == 12, \
        'every kernel that reads h1 or a node that reads it copies the definition'


def test_print_time_cse_still_applies_and_restarts_at_every_statement():
    """A definition is one statement like any other, so ``cse`` names the
    subtrees it repeats and the supply of temporary names starts again from
    zero at the next statement."""
    eqs, y0 = three_unit_dae(True)
    _, on = made_numerical(eqs, y0, backend='inline', output_code=True, cse=True)
    _, off = made_numerical(eqs, y0, backend='inline', output_code=True, cse=False)
    assert on['J'].count('_sz_cse_0 = ') >= 2, 'the names restart at every statement'
    assert '_sz_cse_' not in off['F'] and '_sz_cse_' not in off['J']
    for code in (on, off):
        for name in ('h1', 'h2'):
            assert len(defines(code['F'], name)) == 1
    a = made_numerical(eqs, y0, backend='inline', cse=True)
    b = made_numerical(eqs, y0, backend='inline', cse=False)
    for label, y in zip(('y0', 'perturbed'), points(y0)):
        agree(_F(b, eqs, y), _F(a, eqs, y), f'cse F at {label}')
        agree(_J(b, eqs, y), _J(a, eqs, y), f'cse J at {label}')


def test_the_named_derivative_text_grows_linearly_with_the_depth():
    """Each level of the chain reads its argument three times, so the inlined
    derivative grows by roughly a factor of five per level while the named
    one grows by two statements. The depth stops at 7: depth 8 costs about
    8 s on the inlined side and adds nothing to the reading."""
    for depth in range(1, 8):
        e_named, x = chain(depth, True)
        stmts, (reduced,) = intermediate_statements([e_named.RHS.diff(x.symbol)])
        named = sum(len(pycode(s.rhs)) for s in stmts) + len(pycode(reduced))
        e_inl, x_inl = chain(depth, False)
        inlined = len(pycode(e_inl.RHS.diff(x_inl.symbol)))
        print(f'depth {depth}: named {named} characters in {len(stmts)} statements, '
              f'inlined {inlined}')
        assert named <= 150 * depth
        if depth >= 2:
            assert inlined > named


# ----------------------------------------------------------------------
# the values
# ----------------------------------------------------------------------

def test_the_named_model_agrees_with_the_inlined_one():
    """The whole point: naming a sub-expression changes the text, not the
    model. The Hessian-vector product is built too, so the second derivatives
    go through the same path."""
    eqs_i, y0_i = three_unit_dae(True)
    eqs_p, y0_p = three_unit_dae(False)
    num_i = made_numerical(eqs_i, y0_i, backend='inline', make_hvp=True)
    num_p = made_numerical(eqs_p, y0_p, backend='inline', make_hvp=True)
    np.testing.assert_array_equal(y0_i.array, y0_p.array)
    v = np.random.default_rng(1).standard_normal(y0_i.array.size)
    for label, y in zip(('y0', 'perturbed'), points(y0_i)):
        agree(_F(num_p, eqs_p, y), _F(num_i, eqs_i, y), f'three-unit F at {label}')
        Jp, Ji = _J(num_p, eqs_p, y), _J(num_i, eqs_i, y)
        agree(Jp, Ji, f'three-unit J at {label}')
        assert [a.tolist() for a in np.nonzero(Jp)] == [a.tolist() for a in np.nonzero(Ji)], \
            'the sparsity pattern is the true dependency pattern of the model'
        agree(num_p.HVP(0.0, y, num_p.p, v).toarray(), num_i.HVP(0.0, y, num_i.p, v).toarray(),
              f'three-unit Hvp at {label}')


def test_the_jacobian_agrees_with_central_differences():
    """The chain rule on the expression graph is checked against the model
    itself, not only against the inlined printing. 1e-6 is the accuracy of a
    central difference of relative step 1e-6 on this residual."""
    eqs, y0 = three_unit_dae(True)
    num = made_numerical(eqs, y0, backend='inline')
    y = points(y0)[1]
    J = _J(num, eqs, y)
    fd = np.zeros_like(J)
    for i in range(y.size):
        step = 1e-6 * max(abs(y[i]), 1.0)
        yp, ym = y.copy(), y.copy()
        yp[i] += step
        ym[i] -= step
        fd[:, i] = (_F(num, eqs, yp) - _F(num, eqs, ym)) / (2 * step)
    rel = float(np.abs(J - fd).max()) / float(np.abs(J).max())
    print(f'three-unit J against central differences: max relative difference {rel:.3e}')
    assert rel <= 1e-6, rel


def test_the_module_backend_agrees_with_the_inline_backend(tmp_path):
    """Both printers reduce one expression at a time, in the same order, and
    name the temporaries from zero, so the text of an inline block is the text
    of its module kernel and the two evaluate to the bit. Should Numba's own
    power or elementary functions ever cost an ulp here, relax this to
    ``assert_allclose`` at a few ulps, never to a tolerance."""
    eqs, y0 = three_unit_dae(True)
    a = made_numerical(eqs, y0, backend='inline')
    b = made_numerical(eqs, y0, backend='module', directory=str(tmp_path))
    for y in points(y0):
        np.testing.assert_array_equal(_F(a, eqs, y), _F(b, eqs, y))
        np.testing.assert_array_equal(_J(a, eqs, y), _J(b, eqs, y))


def test_a_cancelled_factor_is_a_zero_block_the_inlined_model_never_has():
    """``v*md`` keeps the division of the definition, which SymPy cancels once
    that definition is substituted. The named model therefore carries an
    ``e1``/``v`` block the inlined one has not, and the block is zero. The two
    Jacobians are the same matrix and the named one stores more entries, which
    is the price of the true dependency pattern."""
    eqs_n, y0_n = cancel_model(True)
    eqs_p, y0_p = cancel_model(False)
    assert str(eqs_n.EQNs['e1'].RHS) == 'md*v - 2'
    assert str(eqs_p.EQNs['e1'].RHS) == '3*w - 1', 'the factor is gone, and with it the block'
    num_n = made_numerical(eqs_n, y0_n, backend='inline')
    num_p = made_numerical(eqs_p, y0_p, backend='inline')
    y = np.asarray(y0_n.array, dtype=float)
    Jn, Jp = _J(num_n, eqs_n, y, dense=False), _J(num_p, eqs_p, y, dense=False)
    jb = eqs_n.jac.blocks_sorted['e1'][eqs_n.SYMBOLS['v']]
    assert str(jb.SpDeriExpr) == 'md + md_d_v*v'
    assert eqs_n.SYMBOLS['v'] not in eqs_p.jac.blocks_sorted['e1']
    assert Jn.nnz == Jp.nnz + jb.SpEleSize, 'the stored pattern is larger by exactly that block'
    agree(_F(num_p, eqs_p, y), _F(num_n, eqs_n, y), 'cancel F at y0')
    agree(Jp.toarray(), Jn.toarray(), 'cancel J at y0')
    assert np.count_nonzero(Jn.toarray()) == np.count_nonzero(Jp.toarray())
    # at y0 only, where v is a power of two and the cancellation is exact
    assert np.all(Jn.toarray()[eqs_n.a['e1'], y0_n.a['v']] == 0.0)


def test_a_numeric_derivative_is_baked_into_the_module(tmp_path):
    """The constant-slice rule, end to end. ``d(c)/dz`` is a number, so the
    generated ``J_`` never writes those entries and their values belong to the
    module rather than to the instance. ``d(f)/dx = k - 1`` reads a parameter,
    so it stays a kernel the module evaluates once per call."""
    eqs, y0 = const_slice_model()
    made_numerical(eqs, y0, backend='inline')  # FormJac, for the block objects
    jf = eqs.jac.blocks_sorted['f'][eqs.SYMBOLS['x']]
    assert jf.SpDeriExpr == eqs.SYMBOLS['k'] - 1 and not jf.SpDeriExpr.atoms(Intermediate)
    assert jf.IsDeriNumber is False
    jc = eqs.jac.blocks_sorted['c'][eqs.SYMBOLS['z']]
    assert jc.DeriExpr == -1 and jc.IsDeriNumber is True
    # the data slice of a block is its place in the running total over the
    # sorted blocks, which is how print_inner_J itself addresses ``_data_``.
    # generate_modules prints the module without writing it and returns the
    # slices; made_numerical hands them to the fingerprint and keeps neither
    start, want = 0, None
    for row in eqs.jac.blocks_sorted.values():
        for jb in row.values():
            if jb is jc:
                want = (start, start + jb.SpEleSize)
            start += jb.SpEleSize
    assert generate_modules(eqs, y0, numba=False)['constant_data_slices'] == [want], \
        'k - 1 is evaluated, not baked'


def test_an_alias_variable_inside_a_definition(tmp_path):
    """An FDAE reads the previous step through ``x_tag_0``, which is a
    parameter of the kernel like any other, so a definition may read it."""
    eqs_n, y0_n = fdae_model(True)
    eqs_p, y0_p = fdae_model(False)
    assert isinstance(eqs_n, FDAE) and 'x_tag_0' in eqs_n.SYMBOLS
    assert [n.name for n in eqs_n.intermediates] == ['h', 'h_d_x']
    num_n, code = made_numerical(eqs_n, y0_n, backend='inline', output_code=True)
    num_p = made_numerical(eqs_p, y0_p, backend='inline')
    assert len(defines(code['F'], 'h')) == 1 and 'x_tag_0' in code['F']
    for label, y in zip(('y0', 'perturbed'), points(y0_n)):
        agree(_F(num_p, eqs_p, y), _F(num_n, eqs_n, y), f'fdae F at {label}')
        agree(_J(num_p, eqs_p, y), _J(num_n, eqs_n, y), f'fdae J at {label}')
    # on the module backend the node function reads the alias like a variable
    mod, code = made_numerical(eqs_n, y0_n, backend='module', directory=str(tmp_path), jit=False, output_code=True)
    assert 'inner_H(_H_, x, x_tag_0)' in code['F'] and 'inner_DH(_DH_, x, x_tag_0)' in code['J']
    for y in points(y0_n):
        np.testing.assert_array_equal(_F(num_n, eqs_n, y), _F(mod, eqs_n, y))
        np.testing.assert_array_equal(_J(num_n, eqs_n, y), _J(mod, eqs_n, y))


def test_a_definition_of_two_slices_of_one_variable():
    """The two derivatives of the definition are two named nodes, and the
    Jacobian keeps them apart."""
    eqs_n, y0_n = sliced_model(True)
    eqs_p, y0_p = sliced_model(False)
    num_n, code = made_numerical(eqs_n, y0_n, backend='inline', output_code=True)
    num_p = made_numerical(eqs_p, y0_p, backend='inline')
    for name in ('h_d_x_s0_2', 'h_d_x_i2'):
        assert len(defines(code['J'], name)) == 1, f'{name} is defined once in J_'
    for label, y in zip(('y0', 'perturbed'), points(y0_n)):
        agree(_F(num_p, eqs_p, y), _F(num_n, eqs_n, y), f'sliced F at {label}')
        agree(_J(num_p, eqs_p, y), _J(num_n, eqs_n, y), f'sliced J at {label}')


# ----------------------------------------------------------------------
# determinism
# ----------------------------------------------------------------------

def test_rendering_a_named_model_is_byte_stable(tmp_path):
    texts = []
    for k in range(2):
        eqs, y0 = three_unit_dae(True)
        module_printer(eqs, y0, 'three_unit_k', directory=str(tmp_path / f'r{k}'), jit=False).render()
        with open(tmp_path / f'r{k}' / 'three_unit_k' / 'num_func.py') as f:
            texts.append(f.read())
    assert texts[0] == texts[1] and 'h2_d_x1' in texts[0]


def test_named_rendering_is_byte_stable_across_hash_seeds():
    """The order of the definitions is the dependency order and, among
    siblings, the name order, neither of which is a set iteration order. A
    text that varied per process would defeat the fingerprint cache and
    recompile at every import."""
    script = textwrap.dedent('''
        import hashlib
        from tests.test_intermediate import three_unit_dae, module_text, auto_model
        from Solverz import made_numerical
        eqs, y0 = three_unit_dae(True)
        _, code = made_numerical(eqs, y0, backend='inline', output_code=True)
        text = code['F'] + code['J'] + module_text(eqs, y0, make_hvp=True)
        eqs, y0 = auto_model().create_instance(auto_intermediates=True)
        text += module_text(eqs, y0)
        print('SHA', hashlib.sha256(text.encode()).hexdigest())
    ''')
    digests = []
    for seed in ('1', '2'):
        env = dict(os.environ, PYTHONHASHSEED=seed, SOLVERZ_BACKEND='inline')
        env.pop('SOLVERZ_CSE', None)
        r = subprocess.run([sys.executable, '-c', script], env=env, capture_output=True,
                           text=True, check=True, cwd=os.path.dirname(os.path.dirname(__file__)))
        digests.append(r.stdout.split('SHA ')[1].split()[0])
    assert digests[0] == digests[1]


# ----------------------------------------------------------------------
# after the review of the branch
# ----------------------------------------------------------------------

def test_a_rule_without_keys_leaves_the_node_alone():
    """``simplify``, ``solve`` and ``nfloat`` pass a ``Transform`` to
    ``xreplace``, a mapping that answers ``in`` but has no keys. Iterating it
    called its filter on the integer 0 and raised from inside SymPy."""
    x1, x2, k, a, h1, h2 = three_unit_nodes()
    assert sp.simplify(2 * h1 + h1) == 3 * h1
    assert sp.nfloat(h1 + 1) == h1 + 1.0
    with pytest.raises(NotImplementedError, match='definition of Intermediate'):
        (h1 + 1).xreplace({x1.symbol: 2})


@pytest.mark.parametrize('name', ['cos', 'sin', 'sqrt', 'abs', 'pi', 'np', 'sps', 'SolCF', 'range', 'numpy'])
def test_a_name_the_kernel_calls_is_refused(name):
    """A definition named ``cos`` shadowed the ``cos`` a Jacobian kernel
    calls, ``TypeError: 'numpy.ndarray' object is not callable``; one named
    ``np`` made the kernel's ``np.sin`` an unbound local."""
    with pytest.raises(ValueError, match='the generated kernels call'):
        Intermediate(name, Var('x', 1) * 2)


def test_srepr_carries_the_definition():
    from Solverz.sym_algebra.symbols import iVar, Para
    x1, x2, k, a, h1, h2 = three_unit_nodes()
    text = sp.srepr(h2)
    assert text.startswith("Intermediate('h2', ") and "Intermediate('h1', " in text
    namespace = dict(vars(sp))
    namespace.update({'Intermediate': Intermediate, 'iVar': iVar, 'Para': Para, 'sin': sin,
                      'Saturation': Saturation})
    assert eval(text, namespace) is h2


def test_the_compiled_module_carries_the_definitions_of_its_hvp_kernels(tmp_path):
    """The module backend with Numba on and ``make_hvp=True``: the
    ``inner_Hvp<n>`` kernels re-assign ``_sz_cse_0`` and compile, F and J
    agree with the inline build bit for bit, and the Hvp to 1e-14, which is
    also where the two backends stand on the substituted model."""
    eqs, y0 = three_unit_dae(True)
    inline = made_numerical(eqs, y0, backend='inline', make_hvp=True)
    module = made_numerical(eqs, y0, backend='module', directory=str(tmp_path), make_hvp=True)
    v = np.random.default_rng(1).standard_normal(y0.array.size)
    for y in points(y0):
        np.testing.assert_array_equal(_F(inline, eqs, y), _F(module, eqs, y))
        np.testing.assert_array_equal(_J(inline, eqs, y), _J(module, eqs, y))
        agree(inline.HVP(0.0, y, inline.p, v).toarray(), module.HVP(0.0, y, module.p, v).toarray(),
              'compiled Hvp against inline')


def timed_model(use_inter):
    """A time-varying and a triggered parameter read inside a definition:
    the definition must print after the parameter load and the trigger."""
    from Solverz import TimeSeriesParam
    m = Model()
    m.x = Var('x', [0.5, 1.5])
    m.pl = TimeSeriesParam('pl', v_series=[1.0, 3.0], time_series=[0.0, 10.0])
    m.g = Param('g', [1.0, 2.0], triggerable=True, trigger_var=['x'], trigger_fun=lambda x: 2 * x)
    h = m.pl * m.x ** 2 + m.g * m.x
    if use_inter:
        h = Intermediate('h', h)
    m.f = Ode('f', -h + 1, m.x)
    return m.create_instance()


@pytest.mark.parametrize('backend', ['inline', 'module'])
def test_a_time_varying_or_triggered_parameter_inside_a_definition(backend, tmp_path):
    (eqs, y0), (plain, _) = timed_model(True), timed_model(False)
    kw = {'backend': 'inline'} if backend == 'inline' else {'backend': 'module', 'directory': str(tmp_path), 'jit': False}
    named = made_numerical(eqs, y0, output_code=True, **kw)[0]
    ref = made_numerical(plain, y0, **kw)
    y = np.asarray(y0.array, dtype=float)
    for t in (0.0, 5.0):
        agree(np.asarray(ref.F(t, y, ref.p)), np.asarray(named.F(t, y, named.p)), f'{backend} F at t={t}')
        agree(ref.J(t, y, ref.p).toarray(), named.J(t, y, named.p).toarray(), f'{backend} J at t={t}')
    assert not np.array_equal(named.J(0.0, y, named.p).toarray(), named.J(5.0, y, named.p).toarray()), \
        'the time-varying parameter reaches the Jacobian through the definition'


def test_a_definition_inside_an_initial_value():
    m = Model()
    m.x = Var('x', [1.0, 2.0])
    m.k = Param('k', 3.0)
    h = Intermediate('h', m.k * m.x ** 2)
    m.y = Var('y', init=h + 1)
    m.e = Eqn('e', m.y - h - 1)
    eqs, y0 = m.create_instance()
    np.testing.assert_allclose(y0['y'], 3.0 * np.array([1.0, 4.0]) + 1)
    num = made_numerical(eqs, y0, backend='inline')
    np.testing.assert_allclose(np.asarray(num.F(np.asarray(y0.array, dtype=float), num.p)), 0, atol=1e-15)


def test_a_loop_equation_beside_an_intermediate_equation(tmp_path):
    """The inline residual printer skips a ``LoopEqn`` when it collects the
    definitions; only the module backend builds one, so the filter is
    exercised there."""
    m = Model()
    m.x = Var('x', [1.0, 2.0])
    m.z = Var('z', [0.0, 0.0])
    i = Idx('i')
    xs = sp.IndexedBase('x')
    m.f = LoopEqn('f', outer_index=i, n_outer=2, body=2 * xs[i] * xs[i] - xs[i], var_map={'x': m.x})
    h = Intermediate('h', sin(m.x) + 1)
    m.g = Eqn('g', m.z - h)
    eqs, y0 = m.create_instance()
    num, code = made_numerical(eqs, y0, backend='module', directory=str(tmp_path), jit=False, output_code=True)
    assert 'for ' in code['F'] and len(defines(code['F'], 'h')) == 1, 'defined once, in inner_H'
    assert not defines(kernel(code['F'], 'inner_F', 'g'), 'h') and 'inner_F1(_H_[0:2], z)' in code['F']
    y = np.array([1.0, 2.0, 0.0, 0.0])
    np.testing.assert_allclose(np.asarray(num.F(y, num.p)), np.r_[2 * y[:2] ** 2 - y[:2], -np.sin(y[:2]) - 1])


def test_cse_off_on_the_module_backend(tmp_path):
    eqs, y0 = three_unit_dae(True)
    fast = made_numerical(eqs, y0, backend='module', directory=str(tmp_path / 'on'), jit=False, output_code=True)
    plain, code = made_numerical(eqs, y0, backend='module', directory=str(tmp_path / 'off'), jit=False, cse=False, output_code=True)
    assert '_sz_cse_' not in code['F'] and '_sz_cse_' not in code['J']
    assert len(defines(code['J'], 'h2_d_x1')) == 1, 'defined once, in inner_DH'
    assert not defines(kernel(code['J'], 'inner_J', 'd(f1)/d(x1)'), 'h2_d_x1')
    for y in points(y0):
        agree(_F(fast[0], eqs, y), _F(plain, eqs, y), 'module F, cse on against off')
        agree(_J(fast[0], eqs, y), _J(plain, eqs, y), 'module J, cse on against off')


# ----------------------------------------------------------------------
# the node functions of the module backend
# ----------------------------------------------------------------------
# The module backend computes each intermediate once per call. ``inner_H``
# fills ``_H_`` with the nodes the residual reads, ``inner_DH`` fills ``_DH_``
# with the ones the Jacobian adds and ``inner_D2H`` fills ``_D2H_`` with the
# ones the Hessian-vector product adds; each buffer has the static addresses
# of ``_F_`` and ``_data_``, and its length is a module-level constant. A
# kernel that reads a node receives the slice and keeps its own expression;
# a kernel that reads none is printed as it was. The statements are the ones
# the inline backend prints, so the two backends still agree to the bit.


def test_the_module_computes_each_definition_once_in_a_node_function(tmp_path):
    eqs, y0 = three_unit_dae(True)
    names = [n.name for n in eqs.intermediates]
    num, code = made_numerical(eqs, y0, backend='module', directory=str(tmp_path), make_hvp=True, jit=False, output_code=True)
    module = code['module']
    for name in names + ['h1_d_x1_d_x1', 'h2_d_x2_d_x2']:
        assert len(defines(module, name)) == 1, f'{name} is defined once in the module'
    assert module.count('h1 = a*x1 + x2*np.sin(x1)') == 1
    # the levels: the residual's nodes, then what the Jacobian adds, then
    # what the Hessian-vector product adds, each read from the level below
    H, DH, D2H = function(module, 'inner_H'), function(module, 'inner_DH'), function(module, 'inner_D2H')
    assert H.startswith('def inner_H(_H_, a, x1, x2):'), 'the variables and parameters the definitions read'
    assert defines(H, 'h1')[0] < first(H, r'_H_\[0:3\] = h1') < defines(H, 'h2')[0] < first(H, r'_H_\[3:6\] = h2')
    assert DH.startswith('def inner_DH(_DH_, _H_, a, x1, x2):')
    assert first(DH, r'h1 = _H_\[0:3\]') < defines(DH, 'h1_d_x1')[0] < defines(DH, 'h2_d_x1')[0]
    assert {n for n in names if defines(DH, n)} == {'h1_d_x1', 'h1_d_x2', 'h2_d_x1', 'h2_d_x2'}
    assert D2H.startswith('def inner_D2H(_D2H_, _H_, _DH_, x1, x2):')
    assert first(D2H, r'h1_d_x2 = _DH_\[3:6\]') < defines(D2H, 'h2_d_x1_d_x1')[0]
    assert '_H_size_ = 6' in module and '_DH_size_ = 12' in module and '_D2H_size_ = 21' in module
    # the dispatchers fill the buffers ahead of the kernels
    F, J, Hvp = function(module, 'inner_F'), function(module, 'inner_J'), function(module, 'inner_Hvp')
    assert first(F, r'inner_H\(_H_, a, x1, x2\)') < first(F, r'_F_\[')
    assert first(J, r'inner_H\(_H_, a, x1, x2\)') < first(J, r'inner_DH\(_DH_, _H_, a, x1, x2\)') < first(J, r'_data_\[')
    assert first(Hvp, r'inner_DH\(') < first(Hvp, r'inner_D2H\(_D2H_, _H_, _DH_, x1, x2\)') < first(Hvp, r'_data_hvp\[')
    # a kernel receives the slices of the nodes it reads and defines nothing
    assert '_F_[0:3] = inner_F0(_H_[3:6], k, u)' in F and 'def inner_F0(h2, k, u):' in module
    assert '_data_[9:12] = inner_J3(_H_[0:3], _DH_[3:6], x2)' in J and 'def inner_J3(h1, h1_d_x2, x2):' in module
    for prefix in ('inner_F', 'inner_J', 'inner_Hvp'):
        for part in re.split(rf'def {prefix}\d+\(', module)[1:]:
            body = re.split(r'\n\r?\n', part)[0]
            assert not any(defines(body, n) for n in names), f'a {prefix} kernel defines a node'
    # the wrappers allocate the buffers per call
    assert '_H_ = np.zeros((_H_size_, ))' in function(module, 'F_')
    assert '_DH_ = np.zeros((_DH_size_, ))' in function(module, 'J_')
    inline = made_numerical(eqs, y0, backend='inline', make_hvp=True)
    v = np.random.default_rng(1).standard_normal(y0.array.size)
    for y in points(y0):
        np.testing.assert_array_equal(_F(inline, eqs, y), _F(num, eqs, y))
        np.testing.assert_array_equal(_J(inline, eqs, y), _J(num, eqs, y))
        np.testing.assert_array_equal(inline.HVP(0.0, y, inline.p, v).toarray(), num.HVP(0.0, y, num.p, v).toarray())


def test_a_kernel_that_reads_no_node_is_printed_as_before(tmp_path):
    """The constant-slice model: the residual reads two nodes and the
    Jacobian none, so ``inner_J`` receives no buffer and ``J_`` allocates
    none; and in the cancel model the equation without a node keeps the
    argument list of its symbols."""
    eqs, y0 = const_slice_model()
    _, code = made_numerical(eqs, y0, backend='module', directory=str(tmp_path / 'c'), jit=False, output_code=True)
    # ``0*z + 3`` is the number 3, one entry, and reads no variable
    assert 'inner_H(_H_, k, x)' in code['F'] and '_H_size_ = 3' in code['module']
    assert '_H_' not in code['J'] and 'inner_DH' not in code['module'] and '_DH_' not in code['module']
    eqs, y0 = cancel_model(True)
    num, code = made_numerical(eqs, y0, backend='module', directory=str(tmp_path / 'm'), jit=False, output_code=True)
    assert 'def inner_F0(md, v):' in code['F'] and '_F_[0:2] = inner_F0(_H_[0:2], v)' in code['F']
    assert 'def inner_F1(v, w):' in code['F'] and '_F_[2:4] = inner_F1(v, w)' in code['F']
    ref = made_numerical(eqs, y0, backend='inline')
    y = np.asarray(y0.array, dtype=float)
    np.testing.assert_array_equal(_F(ref, eqs, y), _F(num, eqs, y))
    np.testing.assert_array_equal(_J(ref, eqs, y), _J(num, eqs, y))


def test_the_length_of_a_node_is_that_of_its_value(tmp_path):
    """A definition of scalar parameters fills one entry of ``_H_``, and the
    kernel broadcasts the slice as it broadcast the array of one entry; a
    definition of two slices of one variable has a derivative of one entry
    and one of two. Compiled, since Numba broadcasts the slices too."""
    m = Model()
    m.x = Var('x', [1.0, 2.0, 3.0])
    m.y = Var('y', [0.5, 1.5, 2.5])
    m.k = Param('k', 2.0)
    m.c = Param('c', 0.5)
    s = Intermediate('s', m.k * m.c + 1)
    m.e = Eqn('e', m.x * s - 1)
    m.f = Eqn('f', m.y - s * m.x ** 2)
    eqs, y0 = m.create_instance()
    num, code = made_numerical(eqs, y0, backend='module', directory=str(tmp_path / 's'), output_code=True)
    assert '_H_size_ = 1' in code['module'] and '_F_[0:3] = inner_F0(_H_[0:1], x)' in code['F']
    assert 'inner_DH' not in code['module'], 'd(s)/dx is zero and d(f)/dx reads s, a node of the residual'
    ref = made_numerical(eqs, y0, backend='inline')
    for y in points(y0):
        np.testing.assert_array_equal(_F(ref, eqs, y), _F(num, eqs, y))
        np.testing.assert_array_equal(_J(ref, eqs, y), _J(num, eqs, y))
    eqs_n, y0_n = sliced_model(True)
    num_n, code = made_numerical(eqs_n, y0_n, backend='module', directory=str(tmp_path / 'n'), output_code=True)
    assert '_H_size_ = 2' in code['module'] and '_DH_size_ = 3' in code['module'], \
        'h has two entries, h_d_x_s0_2 = x[2] one and h_d_x_i2 = x[0:2] two'
    ref = made_numerical(eqs_n, y0_n, backend='inline')
    for y in points(y0_n):
        np.testing.assert_array_equal(_F(ref, eqs_n, y), _F(num_n, eqs_n, y))
        np.testing.assert_array_equal(_J(ref, eqs_n, y), _J(num_n, eqs_n, y))


def test_a_chain_of_32_prints_each_definition_once_in_the_module():
    """The text of the module grows with the depth of a chain and not with
    the number of kernels that read it; the Jacobian kernel is one line."""
    e, x = chain(32, True)
    m = Model()
    m.x = x
    m.e = Eqn('e', e.RHS)
    eqs, y0 = m.create_instance()
    text = module_text(eqs, y0)
    for i in range(1, 33):
        assert len(defines(text, f'h{i}')) == 1 and len(defines(text, f'h{i}_d_x')) == 1
    assert 'return h32_d_x' in function(text, 'inner_J0') and '_DH_size_ = 32' in text
    assert len(text) < 40_000, len(text)


def test_a_matrix_block_with_a_triggerable_parameter_prints_as_before():
    """A matrix block whose derivative is a triggerable dense ``Para`` is
    a kernel that the node tables skip; the sharing branch must not claim
    it. The module prints as it did for that block, the parameter its one
    argument. Only the printing is checked: a dense triggerable matrix
    block does not run on the module backend, with or without sharing,
    since its kernel returns the matrix where the data slice expects its
    entries."""
    m = Model()
    m.x = Var('x', [1.0, 2.0])
    m.z = Var('z', [0.5, 1.5])
    m.A = Param('A', [[1.0, 3.0], [-1.0, 2.0]], dim=2, sparse=False, triggerable=True, trigger_var=['z'],
                trigger_fun=lambda z: np.diag(z))
    m.h = Intermediate('h', m.z ** 2)
    m.e1 = Eqn('e1', Mat_Mul(m.A, m.x) - 1)
    m.e2 = Eqn('e2', m.h - m.x)
    eqs, y0 = m.create_instance()
    cd = generate_modules(eqs, y0, numba=False)['code_dict']
    assert 'inner_H(_H_, z)' in cd['inner_F'] and 'inner_DH(_DH_, z)' in cd['inner_J']
    assert any('inner_J0(A)' in line for line in cd['inner_J'].splitlines()), cd['inner_J']
    assert 'def inner_J0(A):' in cd['sub_inner_J'][0]


# ----------------------------------------------------------------------
# automatic extraction
# ----------------------------------------------------------------------
# A model that names nothing can have its repeated subtrees named by one
# cse over its right-hand sides, before differentiation, as ``_ai_<n>``
# nodes; the derivatives are then taken on the graph and the module shares
# the nodes like hand-named ones.


def auto_model():
    """The three-unit DAE written with nothing named, extracted."""
    m = Model()
    m.x1 = Var('x1', [0.1, 0.2, 0.3])
    m.x2 = Var('x2', [1.0, 2.0, 3.0])
    m.k = Param('k', [0.5, 0.7, 0.9])
    m.a = Param('a', [0.5, 1.0, 1.5])
    m.u = Param('u', 0.3)
    h1 = sin(m.x1) * m.x2 + m.a * m.x1
    h2 = h1 ** 2 / (1 + h1 ** 2) + Saturation(h1, 0, 1)
    x1v, x2v, av = np.array([0.1, 0.2, 0.3]), np.array([1.0, 2.0, 3.0]), np.array([0.5, 1.0, 1.5])
    h1v = np.sin(x1v) * x2v + av * x1v
    m.y = Var('y', h1v ** 2 / (1 + h1v ** 2) + np.clip(h1v, 0, 1))
    m.f1 = Ode('f1', -m.k * h2 + m.u, m.x1)
    m.f2 = Ode('f2', h1 * m.x2 - m.x1, m.x2)
    m.g = Eqn('g', m.y - h2)
    return m


def test_extract_intermediates_names_the_repeated_subtrees():
    from Solverz.sym_algebra.intermediate import extract_intermediates, can_be_extracted
    x1, x2, k, a, h1, h2 = three_unit_nodes()
    e_h1 = sin(x1) * x2 + a * x1
    e_h2 = e_h1 ** 2 / (1 + e_h1 ** 2) + Saturation(e_h1, 0, 1)
    nodes, reduced = extract_intermediates([-k * e_h2 + 0.3, e_h1 * x2 - x1, 2.0, None])
    # e_h1 is read by both expressions, so it is the node; e_h1**2, twice
    # inside e_h2, is an integer power of the node, one multiplication, and
    # is put back; e_h2 itself occurs once
    assert [n.name for n in nodes] == ['_ai_0']
    assert nodes[0].expr == e_h1 and reduced[2] == 2.0 and reduced[3] is None
    assert reduced[1] == nodes[0] * x2.symbol - x1.symbol
    assert str(reduced[0]).count('_ai_0**2') == 2
    # a hand-named node is an atom to the search and stays
    nodes2, reduced2 = extract_intermediates([-k * h2 + 0.3, h2 * x2, h1 * 2])
    assert [n.name for n in nodes2] == [] and reduced2[0] == -k.symbol * h2 + 0.3
    assert not can_be_extracted(Mat_Mul(Param('A', [[1.0, 2.0], [3.0, 4.0]], dim=2, sparse=True), x1))
    # numbering continues from ``start``, and the prefix is free
    nodes3, _ = extract_intermediates([-k * e_h2 + 0.3, e_h1 * x2], prefix='_ai_dc_', start=4)
    assert [n.name for n in nodes3] == ['_ai_dc_4']
    # a negation or a scalar multiple of an atom is not worth a node
    y = Var('y', [1.0, 2.0, 3.0])
    nodes4, reduced4 = extract_intermediates([y - (sin(x1) * k + sin(x1) ** 2), sin(x1) * k * 3 - y, 2 * x2 - 2 * x2 * y])
    assert [(n.name, str(n.expr)) for n in nodes4] == [('_ai_0', 'sin(x1)'), ('_ai_1', '_ai_0*k')], \
        'sin(x1) and sin(x1)*k are nodes; -y, 2*x2 and sin(x1)**2 are put back'
    assert str(reduced4[1]) == '3*_ai_1 - y' and str(reduced4[2]) == '-2*x2*y + 2*x2'
    # a condition of a Piecewise is a subtree cse would lift out; such an
    # expression takes no part
    cond = sp.And(x1.symbol > 0, x2.symbol > 0)
    pw = sp.Piecewise((sin(x1) * x2, cond), (0, True))
    assert not can_be_extracted(pw)
    nodes5, reduced5 = extract_intermediates([pw, sp.Piecewise((sin(x1), cond), (1, True))])
    assert nodes5 == [] and reduced5[0] is pw


def test_the_extracted_model_is_the_named_one(tmp_path):
    """The extracted three-unit DAE agrees with the hand-named and with the
    substituted one to rounding on both backends, its nodes are the two
    hand-named quantities under other names, and its Jacobian is the
    named form's, the true dependency pattern included."""
    eqs_a, y0_a = auto_model().create_instance(auto_intermediates=True)
    eqs_n, y0_n = three_unit_dae(True)
    eqs_p, y0_p = three_unit_dae(False)
    assert [n.name for n in eqs_a.intermediates][:2] == ['_ai_0', '_ai_1'], 'h1 and h2 under other names'
    assert eqs_a.EQNs['f1'].RHS.atoms(Intermediate) and not eqs_p.EQNs['f1'].RHS.atoms(Intermediate)
    assert eqs_a.EQNs['f1'].source is None
    names = lambda e: {(row, v.name) for row, blocks in e.jac.blocks_sorted.items() for v in blocks}  # noqa: E731
    for e, y in ((eqs_a, y0_a), (eqs_n, y0_n)):
        e.FormJac(y)
    assert names(eqs_a) == names(eqs_n)
    num_a = made_numerical(eqs_a, y0_a, backend='inline')
    num_n = made_numerical(eqs_n, y0_n, backend='inline')
    num_p = made_numerical(eqs_p, y0_p, backend='inline')
    mod_a, code = made_numerical(eqs_a, y0_a, backend='module', directory=str(tmp_path), jit=False, output_code=True)
    assert 'inner_H(_H_, a, x1, x2)' in code['F'] and '_ai_0 = a*x1 + x2*np.sin(x1)' in code['F']
    for label, y in zip(('y0', 'perturbed'), points(y0_a)):
        agree(_F(num_n, eqs_n, y), _F(num_a, eqs_a, y), f'auto against named F at {label}')
        agree(_J(num_n, eqs_n, y), _J(num_a, eqs_a, y), f'auto against named J at {label}')
        agree(_F(num_p, eqs_p, y), _F(num_a, eqs_a, y), f'auto against substituted F at {label}')
        agree(_J(num_p, eqs_p, y), _J(num_a, eqs_a, y), f'auto against substituted J at {label}')
        np.testing.assert_array_equal(_F(num_a, eqs_a, y), _F(mod_a, eqs_a, y))
        np.testing.assert_array_equal(_J(num_a, eqs_a, y), _J(mod_a, eqs_a, y))


def test_extraction_is_deterministic_and_idempotent():
    m1, m2 = auto_model(), auto_model()
    n1, n2 = m1.extract_intermediates(), m2.extract_intermediates()
    assert [(n.name, n.expr) for n in n1] == [(n.name, n.expr) for n in n2]
    assert m1.extract_intermediates() == [], 'nothing left to name'
    assert m1.f1.RHS == m2.f1.RHS
    # a second extraction after an edit numbers from the last node
    m1.h = Eqn('h', sin(m1.x1) * m1.x2 * 2 + sin(m1.x1) * m1.x2 * m1.k)
    more = m1.extract_intermediates()
    assert [n.name for n in more] == ['_ai_2']
    eqs, y0 = m1.create_instance()
    assert len(eqs.intermediates) >= 3


def test_extraction_leaves_the_named_nodes_and_the_matrix_equations_alone():
    m = Model()
    m.x = Var('x', [1.0, 2.0])
    m.y = Var('y', [0.5, 1.5])
    m.k = Param('k', 2.0)
    m.A = Param('A', [[1.0, 3.0], [-1.0, 2.0]], dim=2, sparse=True)
    m.h = Intermediate('h', m.k * m.x ** 2)
    m.e1 = Eqn('e1', exp(m.h) * m.y - 1)
    m.e2 = Eqn('e2', exp(m.h) + m.x * m.y ** 2 + m.x * m.y ** 2 * m.k)
    m.e3 = Eqn('e3', Mat_Mul(m.A, m.x) * 2 + Mat_Mul(m.A, m.x) - m.y)
    m.e4 = Eqn('e4', m.x - Mat_Mul(m.A, m.y))
    plain = Model()
    for key, value in vars(m).items():
        setattr(plain, key, value)
    eqs_p, y0_p = plain.create_instance()
    nodes = m.extract_intermediates()
    assert [n.name for n in nodes] == ['_ai_0', '_ai_1'] and m.h is nodes[0].expr.atoms(Intermediate).pop()
    assert m.e3.mixed_matrix_vector and m.e3.RHS.has(Mat_Mul) and not m.e3.RHS.atoms(Intermediate)
    eqs, y0 = m.create_instance()
    assert {n.name for n in eqs.intermediates} >= {'h', '_ai_0', '_ai_1'}
    num, num_p = made_numerical(eqs, y0, backend='inline'), made_numerical(eqs_p, y0_p, backend='inline')
    for label, y in zip(('y0', 'perturbed'), points(y0)):
        agree(_F(num_p, eqs_p, y), _F(num, eqs, y), f'extraction beside names F at {label}')
        agree(_J(num_p, eqs_p, y), _J(num, eqs, y), f'extraction beside names J at {label}')


def test_the_extraction_prefix_is_reserved_to_the_nodes():
    """No variable, parameter or hand-named intermediate may carry it, so
    an extracted node can shadow nothing; an extracted node copies and
    pickles to itself like any other."""
    with pytest.raises(ValueError, match='_ai_'):
        Var('_ai_0', 1)
    with pytest.raises(ValueError, match='_ai_'):
        Param('_ai_1', 1.0)
    with pytest.raises(ValueError, match='reserved to the nodes of extract_intermediates'):
        Intermediate('_ai_x', Var('x', 1) * 2)
    from Solverz.sym_algebra.intermediate import extract_intermediates
    x = Var('x', [1.0, 2.0])
    (node,), _ = extract_intermediates([sin(x) * 2 + sin(x) ** 3])
    assert node.name == '_ai_0' and pickle.loads(pickle.dumps(node)) is node and copy.deepcopy(node) is node


def test_extraction_keeps_what_the_printers_and_the_devices_need(tmp_path):
    """The provenance of a rebuilt equation, a ``LoopEqn`` and a sliced
    variable beside the extraction, and the compiled module."""
    from Solverz import TimeSeriesParam
    m = Model()
    m.x = Var('x', [1.0, 2.0])
    m.z = Var('z', [0.0, 0.0])
    m.w = Var('w', [0.5, 1.5])
    m.pl = TimeSeriesParam('pl', v_series=[1.0, 3.0], time_series=[0.0, 10.0])
    i = Idx('i')
    xs = sp.IndexedBase('x')
    m.f = LoopEqn('f', outer_index=i, n_outer=2, body=2 * xs[i] * xs[i] - xs[i], var_map={'x': m.x})
    u = sin(m.x) * m.pl + m.x[0:2] * m.w
    m.g = Ode('g', m.z - u ** 2, m.z)
    m.h = Eqn('h', exp(u) - m.w)
    m.g.source = {'component': 'unit', 'package': 'pkg', 'version': '1'}
    plain = Model()
    for key, value in vars(m).items():
        setattr(plain, key, value)
    eqs_p, y0_p = plain.create_instance()
    nodes = m.extract_intermediates()
    assert [n.name for n in nodes] == ['_ai_0'] and m.f is plain.f and m.g is not plain.g
    assert m.g.source == {'component': 'unit', 'package': 'pkg', 'version': '1'} and m.g.source is not plain.g.source
    eqs, y0 = m.create_instance()
    assert eqs.EQNs['g'].source['component'] == 'unit'
    num_p = made_numerical(eqs_p, y0_p, backend='module', directory=str(tmp_path / 'p'), jit=False)
    num, code = made_numerical(eqs, y0, backend='module', directory=str(tmp_path / 'a'), jit=False, output_code=True)
    assert 'inner_H(_H_, pl, w, x)' in code['F'] and 'for ' in code['F']
    y = np.array([1.0, 2.0, 0.0, 0.0, 0.5, 1.5])
    for t in (0.0, 5.0):
        agree(np.asarray(num_p.F(t, y, num_p.p)), np.asarray(num.F(t, y, num.p)), f'extraction beside a loop, F at t={t}')
        agree(num_p.J(t, y, num_p.p).toarray(), num.J(t, y, num.p).toarray(), f'extraction beside a loop, J at t={t}')
    # compiled, the extracted three-unit DAE against the inline named one
    eqs_a, y0_a = auto_model().create_instance(auto_intermediates=True)
    eqs_n, y0_n = three_unit_dae(True)
    inline = made_numerical(eqs_n, y0_n, backend='inline')
    compiled = made_numerical(eqs_a, y0_a, backend='module', directory=str(tmp_path / 'c'))
    for label, y in zip(('y0', 'perturbed'), points(y0_a)):
        agree(_F(inline, eqs_n, y), _F(compiled, eqs_a, y), f'compiled extracted F at {label}')
        agree(_J(inline, eqs_n, y), _J(compiled, eqs_a, y), f'compiled extracted J at {label}')


def test_the_buffer_and_node_function_names_are_reserved():
    """A variable named ``inner_H`` would enter ``inner_F`` as an argument
    and shadow the node function it calls."""
    for name in ('_H_', '_DH_', '_D2H_', '_H_size_', 'inner_H', 'inner_DH', 'inner_D2H'):
        with pytest.raises(ValueError):
            Var(name, 1)
        with pytest.raises(ValueError):
            Param(name, 1.0)


def test_the_hvp_dispatcher_receives_the_buffers_its_node_functions_read(tmp_path):
    """The Hessian-vector product of this model reads a Jacobian node whose
    definition reads a residual node, and no residual node itself; the
    dispatcher must still receive ``_H_``, since ``inner_DH`` reads it. The
    build raised ``NameError: _H_`` before the tables a dispatcher needs
    were closed under the ones they read."""
    from Solverz.code_printer.python.module.nodes import SharedNodes
    m = Model()
    m.z = Var('z', [0.3, 0.7])
    m.w = Var('w', [1.5, 2.5])
    h = Intermediate('h', sin(m.z))
    g = Intermediate('g', h * m.w)
    m.f = Eqn('f', g - 1)
    m.f2 = Eqn('f2', m.w - 2)
    eqs, y0 = m.create_instance()
    num, code = made_numerical(eqs, y0, backend='module', directory=str(tmp_path), make_hvp=True, jit=False, output_code=True)
    module = code['module']
    assert 'inner_DH(_DH_, _H_, w, z)' in function(module, 'inner_Hvp')
    assert '_H_ = np.zeros((_H_size_, ))' in function(module, 'Hvp_')
    inline = made_numerical(eqs, y0, backend='inline', make_hvp=True)
    v = np.random.default_rng(2).standard_normal(y0.array.size)
    for y in points(y0):
        np.testing.assert_array_equal(inline.HVP(y, inline.p, v).toarray(), num.HVP(y, num.p, v).toarray())
    # a node read by a dispatcher without its buffer is an error at print time
    eqs.FormJac(y0)
    sharing = SharedNodes(eqs, y0)
    with pytest.raises(RuntimeError, match='does not receive its buffer'):
        sharing.ref('h', [])
    assert str(sharing.ref('w', [])) == 'w'
