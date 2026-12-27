"""The Jacobian of a bounded Sum includes contributions from missing entries."""
import numpy as np
import pytest
from scipy.sparse import csc_array

from Solverz import Idx, LoopEqn, Model, Param, Sum, Var, cos, made_numerical, sin
from Solverz.equation.eqn import LoopEqnDiff


# G has an empty row. B has both shared and B-only entries.
G = np.array([[2., 0., -1.], [0., 4., 0.], [0., 0., 0.]])
B = np.array([[0., 3., 0.], [1., -2., 0.], [0., -1., 5.]])


@pytest.mark.parametrize('case', [
    'constant', 'additive_state', 'shift', 'cosine', 'sine', 'row_sum',
    'union', 'product', 'disjoint',
])
def test_declared_sum_derivative(case, tmp_path):
    m = Model()
    x = np.array([1.2, -0.4, 0.7])
    m.x = Var('x', x)
    m.G = Param('G', csc_array(G), dim=2, sparse=True)
    i, j = Idx('i', 3), Idx('j', 3)
    g = m.G[i, j]
    if case == 'constant':
        term = g * m.x[j] + 1
        jac, residual = G, G @ x + 3
    elif case == 'additive_state':
        term = g + m.x[j]
        jac, residual = np.ones_like(G), G.sum(axis=1) + x.sum()
    elif case == 'shift':
        term, jac = (g + 1) * m.x[j], G + 1
    elif case == 'cosine':
        term, jac = cos(g) * m.x[j], np.cos(G)
    elif case == 'sine':
        term, jac = sin(g) * m.x[j], np.sin(G)
    elif case == 'row_sum':
        # The derivative still contains a Sum over j.
        term, jac = cos(g) * m.x[i], np.diag(np.cos(G).sum(axis=1))
    else:
        b = np.where(G == 0, B, 0.) if case == 'disjoint' else B
        m.B = Param('B', csc_array(b), dim=2, sparse=True)
        if case == 'union':
            term, jac = (g + m.B[i, j]) * m.x[j], G + b
        else:
            term, jac = g * m.B[i, j] * m.x[j], G * b
    if case not in ('constant', 'additive_state'):
        residual = jac @ x

    m.f = LoopEqn('f', outer_index=i, body=Sum(term, j), model=m)
    eqs, y = m.create_instance()
    np.testing.assert_allclose(eqs.g(y), residual, atol=1e-14)
    (_, _, ed, data), = eqs.gy(y)
    if isinstance(ed, LoopEqnDiff):
        data = csc_array((data, (ed._sparsity_row, ed._sparsity_col)), shape=jac.shape)
    np.testing.assert_allclose(data.toarray(), jac, atol=1e-14)

    num = made_numerical(eqs, y, backend='module', directory=str(tmp_path),
                         jit=case == 'row_sum')
    np.testing.assert_allclose(num.F(y.array, num.p), residual, atol=1e-14)
    actual = num.J(y.array, num.p)
    np.testing.assert_allclose(actual.toarray(), jac, atol=1e-14)
    # A numerical cancellation at G[0, 2] + 1 leaves its structural slot.
    assert actual.nnz == (G.size if case == 'shift' else np.count_nonzero(jac))


@pytest.mark.parametrize('case', ['linear', 'cosine', 'additive_state'])
def test_sum_covers_matrix_columns_but_only_part_of_the_state(case, tmp_path):
    """The fourth state is not read, even where omitted coefficients matter."""
    g = np.vstack([G, [1., 0., -0.5]])
    m = Model()
    m.x = Var('x', [0.1, 0.2, 0.3, 0.4])
    m.G = Param('G', csc_array(g), dim=2, sparse=True)
    i, j = Idx('i', 4), Idx('j', 3)
    if case == 'linear':
        term, block = m.G[i, j] * m.x[j], g
    elif case == 'cosine':
        term, block = cos(m.G[i, j]) * m.x[j], np.cos(g)
    else:
        term, block = m.G[i, j] + m.x[j], np.ones_like(g)
    m.f = LoopEqn('f', outer_index=i, body=Sum(term, j), model=m)
    eqs, y = m.create_instance()
    num = made_numerical(eqs, y, backend='module', directory=str(tmp_path), jit=False)
    actual = num.J(y.array, num.p)
    np.testing.assert_allclose(actual.toarray(), np.column_stack((block, np.zeros(4))))
    assert actual.nnz == np.count_nonzero(block)


def test_polar_power_and_jacobian_with_different_patterns(tmp_path):
    """One Sum per power component, including buses with only susceptance."""
    m = Model()
    m.v = Var('v', [1.0, 0.95, 1.02])
    m.a = Var('a', [0., 0.13, -0.2])
    m.G = Param('G', csc_array(G), dim=2, sparse=True)
    m.B = Param('B', csc_array(B), dim=2, sparse=True)
    i, j = Idx('i', 3), Idx('j', 3)
    d = m.a[i] - m.a[j]
    p = m.G[i, j] * cos(d) + m.B[i, j] * sin(d)
    q = m.G[i, j] * sin(d) - m.B[i, j] * cos(d)
    m.p = LoopEqn('p', outer_index=i, body=m.v[i] * Sum(m.v[j] * p, j), model=m)
    m.q = LoopEqn('q', outer_index=i, body=m.v[i] * Sum(m.v[j] * q, j), model=m)
    eqs, y = m.create_instance()
    num = made_numerical(eqs, y, backend='module', directory=str(tmp_path), jit=True)
    for state in (y.array, np.array([1.05, 1., 0.96, -0.05, 0., 0.11])):
        v, a = np.split(state, 2)
        angle = a[:, None] - a
        c = G * np.cos(angle) + B * np.sin(angle)
        s = G * np.sin(angle) - B * np.cos(angle)
        p, q = v * (c @ v), v * (s @ v)
        vv = v[:, None] * v
        jac = np.block([[np.diag(c @ v) + v[:, None] * c, vv * s - np.diag(q)],
                        [np.diag(s @ v) + v[:, None] * s, np.diag(p) - vv * c]])
        np.testing.assert_allclose(num.F(state, num.p), np.r_[p, q], atol=1e-13)
        actual = num.J(state, num.p)
        np.testing.assert_allclose(actual.toarray(), jac, atol=1e-13)
        assert actual.nnz == 4 * np.count_nonzero((G != 0) | (B != 0) | np.eye(3, dtype=bool))
