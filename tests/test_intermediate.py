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

from Solverz import Intermediate, Var, Param, Eqn, Mat_Mul, Saturation, sin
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


def test_two_definitions_of_one_name_or_a_reserved_name_raise_at_print_time():
    x1, x2, k, a, h1, h2 = three_unit_nodes()
    other = Intermediate('h1', sin(x1) * x2)
    with pytest.raises(ValueError, match=r"\['h1'\].*more than one definition"):
        intermediate_statements([h2 + other])
    with pytest.raises(ValueError, match=r"\['h1'\].*collide"):
        intermediate_statements([h2], reserved={'h1'})
