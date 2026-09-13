"""``Intermediate(name, expr)``, a named elementwise sub-expression kept as one node.

The node is a ``Symbol`` subclass, an atom, with its definition as metadata;
``free_symbols`` is the definition's, ``diff`` applies the chain rule to the
definition and returns a named node ``<name>_d_<var>``, or the plain
derivative when it holds neither a variable nor an intermediate, and the
printers emit the definitions a kernel needs once, in dependency order,
ahead of the expression that reads them.
"""
import copy
import pickle

import numpy as np
import pytest
import sympy as sp
from sympy import Symbol, pycode

from Solverz import Intermediate, Var, Param, Eqn, Ode, Model, LoopEqn, Idx, Mat_Mul, Saturation, sin
from Solverz.equation.equations import AE
from Solverz.sym_algebra.intermediate import (all_intermediates, direct_children,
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
