"""Bounded reductions and row prefixes retain their mathematical domains."""
import numpy as np
import pytest
from scipy.sparse import csc_array, issparse

from Solverz import Idx, LoopEqn, Model, Param, Sum, Var, made_numerical
from Solverz.equation.eqn import LoopEqnDiff


def _check(m, reference, tmp_path, jit=False):
    eqs, y = m.create_instance()
    num = made_numerical(eqs, y, backend='module', directory=str(tmp_path), jit=jit)
    for x in (np.zeros_like(y.array), np.arange(1., y.array.size + 1) / 4):
        y['x'] = x
        f, jac = reference(x)
        np.testing.assert_allclose(eqs.g(y), f)
        (_, _, ed, value), = eqs.gy(y)
        if isinstance(ed, LoopEqnDiff):
            value = csc_array((value, (ed._sparsity_row, ed._sparsity_col)), shape=jac.shape)
        np.testing.assert_allclose(value.toarray() if issparse(value) else value, jac)
        np.testing.assert_allclose(num.F(x, num.p), f)
        actual = num.J(x, num.p)
        np.testing.assert_allclose(actual.toarray(), jac)
        assert actual.shape == jac.shape
        # The same slots must be available at a flat start.
        coo = actual.tocoo()
        slots = set(zip(coo.row, coo.col))
        assert set(zip(*np.nonzero(reference(np.ones_like(x))[1]))) <= slots


@pytest.mark.parametrize('order, lo, hi, rows', [
    ([0, 1], 1, 1, 1), ([0, 1], 1, 1, 2), ([0], 0, -1, 1),
    ([1, 0], 0, 0, 2), ([1, 0], 0, 1, 2), ([0, 0], 0, 1, 1),
])
def test_gather_limit(order, lo, hi, rows, tmp_path):
    # A full-length indirection array does not imply a full-length sum.
    n = len(order)
    a = np.arange(1., n*n + 1).reshape(n, n)
    if rows == 1 and lo == 1:
        # Only the excluded column is nonzero in the reduced example.
        a = np.array([[-.625, 0.], [0., 0.]])
    m = Model()
    m.x = Var('x', np.zeros(n))
    m.A = Param('A', a, dim=2)
    m.order = Param('order', np.array(order), dtype=int)
    i, j = Idx('i', rows), Idx('j')
    body = Sum(m.A[i, j] * m.x[m.order[j]], (j, lo, hi))
    m.f = LoopEqn('f', outer_index=i, body=body, model=m)
    jac = np.zeros((rows, n))
    for k in range(lo, hi + 1):
        jac[:, order[k]] += a[:rows, k]
    _check(m, lambda x: (jac @ x, jac), tmp_path, jit=lo == 1 and rows == 1)


@pytest.mark.parametrize('case, zero', [
    ('row', True), ('column', True),  # reduced dimension failures
    ('row', False), ('column', False), ('column_plus_identity', False),
])
def test_scaled_matrix_row_prefix(case, zero, tmp_path):
    row_scale = case == 'row'
    n, rows = (4, 2) if row_scale else (3, 1)
    a = np.arange(1., n*n + 1).reshape(n, n)
    a[0, 1] = 0.
    if zero:
        a.fill(0.)
    p = np.eye(n)[:rows]
    r = a[:rows]
    m = Model()
    m.x = Var('x', np.zeros(n))
    m.A = Param('A', a if row_scale else csc_array(a), dim=2, sparse=not row_scale)
    i, j = Idx('i', rows), Idx('j', n)
    if row_scale:
        body = m.x[i] + Sum(m.A[i, j] * m.x[i] * m.x[j], j)

        def reference(x):
            u = r @ x
            return x[:rows] * (1 + u), (1 + u[:, None]) * p + x[:rows, None] * r
    else:
        body = Sum(m.A[i, j] * m.x[j] * m.x[j], j)
        if case == 'column_plus_identity':
            body = body + m.x[i]
        else:
            p = np.zeros_like(p)

        def reference(x):
            return p @ x + r @ (x*x), p + 2 * r * x

    m.f = LoopEqn('f', outer_index=i, body=body, model=m)
    _check(m, reference, tmp_path, jit=case == 'column' and not zero)


@pytest.mark.parametrize('rows', [1, 2])
def test_transposed_read_preserves_axis_order(rows, tmp_path):
    # A square coefficient matrix can hide a swapped axis in a shape check.
    a = np.array([[-.625, .75], [-.375, .5]])
    m = Model()
    m.x = Var('x', np.zeros(2))
    m.A = Param('A', a, dim=2)
    i, j = Idx('i', rows), Idx('j', 2)
    body = m.x[i] + Sum(m.A[j, i] * m.x[j], j)
    m.f = LoopEqn('f', outer_index=i, body=body, model=m)
    jac = (np.eye(2) + a.T)[:rows]
    _check(m, lambda x: (jac @ x, jac), tmp_path)


def test_row_prefix_keeps_stored_zero(tmp_path):
    # Multiplying by a sparse row selector would drop the (0, 3) slot.
    m = Model()
    m.x = Var('x', np.zeros(4))
    a = csc_array(([0., 2.], ([0, 1], [3, 2])), shape=(4, 4))
    m.A = Param('A', a, dim=2, sparse=True)
    i, j = Idx('i', 1), Idx('j', 4)
    body = m.x[i] + Sum(m.A[i, j] * m.x[j], j)
    m.f = LoopEqn('f', outer_index=i, body=body, model=m)
    eqs, y = m.create_instance()
    num = made_numerical(eqs, y, backend='module', directory=str(tmp_path), jit=False)
    jac = num.J(y.array, num.p).tocoo()
    assert set(zip(jac.row, jac.col)) == {(0, 0), (0, 3)}
    np.testing.assert_array_equal(jac.toarray(), [[1., 0., 0., 0.]])
