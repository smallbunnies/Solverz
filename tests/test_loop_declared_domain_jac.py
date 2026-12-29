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


def test_param_support_stride_avoids_aliasing_for_rows_ge_n_outer():
    """Intersecting multiple sparse factors with rows >= n_outer must not alias."""
    import sympy as sp
    from Solverz.equation.loop_jac_kernel import _param_support

    i, k = Idx('i', 3), Idx('k')
    row_map = sp.IndexedBase('row_map')
    g_node = sp.IndexedBase('G')[k, row_map[i]]
    b_node = sp.IndexedBase('B')[k, row_map[i]]
    term = g_node * b_node

    # With n_outer = 3, (row=2, col=1) and (row=5, col=0) both produced key 5
    # when linearized as cols * n_outer + rows.
    entries_disjoint = {
        g_node: (np.array([2], dtype=np.int64), np.array([1], dtype=np.int64)),
        b_node: (np.array([5], dtype=np.int64), np.array([0], dtype=np.int64)),
    }
    res_disjoint = _param_support(term, entries_disjoint, n_outer=3)
    assert len(res_disjoint) == 1
    assert res_disjoint[0][0].size == 0
    assert res_disjoint[0][1].size == 0

    # Shared coordinate (row=5, col=0) with rows.max() >= n_outer must decode
    # back to (5, 0) rather than aliasing to (2, 1).
    entries_shared = {
        g_node: (np.array([2, 5], dtype=np.int64), np.array([1, 0], dtype=np.int64)),
        b_node: (np.array([5, 4], dtype=np.int64), np.array([0, 2], dtype=np.int64)),
    }
    res_shared = _param_support(term, entries_shared, n_outer=3)
    assert len(res_shared) == 1
    np.testing.assert_array_equal(res_shared[0][0], np.array([5], dtype=np.int64))
    np.testing.assert_array_equal(res_shared[0][1], np.array([0], dtype=np.int64))

    # Empty factor arrays must be handled safely without triggering dense fallback.
    empty = np.empty(0, dtype=np.int64)
    entries_empty = {
        g_node: (empty, empty),
        b_node: (np.array([5], dtype=np.int64), np.array([0], dtype=np.int64)),
    }
    res_empty = _param_support(term, entries_empty, n_outer=3)
    assert len(res_empty) == 1
    assert res_empty[0][0].size == 0
    assert res_empty[0][1].size == 0


def test_transposed_indirect_outer_sparsity_and_jacobian(tmp_path):
    """Transposed indirect_outer terms ``G[k, q[i]]`` slice columns ``q[i]`` and emit ``(i, k)``."""
    import sympy as sp
    from Solverz.equation.loop_jac_kernel import compute_loop_jac_sparsity

    i, k = Idx('i', 3), Idx('k')
    q_sym = sp.IndexedBase('q')
    g_node = sp.IndexedBase('G')[k, q_sym[i]]
    b_node = sp.IndexedBase('B')[k, q_sym[i]]
    term = g_node * b_node

    # Sparse (6, 4) matrices: q selects columns [0, 1, 2], k ranges over rows [0..5].
    # Entry (5, 0) in both G and B maps to Jacobian coordinate (row=0, col=5).
    q_vals = np.array([0, 1, 2], dtype=np.int64)
    g_mat = csc_array(([1.5, 2.0], ([2, 5], [1, 0])), shape=(6, 4))
    b_mat = csc_array(([3.0, 4.0], ([5, 4], [0, 2])), shape=(6, 4))
    var_map = {
        'q': Param('q', q_vals, dtype=int),
        'G': Param('G', g_mat, dim=2, sparse=True),
        'B': Param('B', b_mat, dim=2, sparse=True),
    }
    r, c = compute_loop_jac_sparsity(term, i, k, var_map, n_outer=3, n_diff=6)
    np.testing.assert_array_equal(r, np.array([0], dtype=np.int64))
    np.testing.assert_array_equal(c, np.array([5], dtype=np.int64))

    # Evaluate the LoopEqnDiff kernel directly and compare against the exact matrix.
    x_var = Var('x', np.arange(1.0, 7.0))
    ed = LoopEqnDiff(
        name='Diff swapped w.r.t. x',
        diff_var=x_var.symbol,
        canonical=term,
        outer_idx=i,
        diff_idx=k,
        n_outer=3,
        n_diff=6,
        var_map=var_map,
    )
    data = ed.NUM_EQN(q_vals)
    jac = csc_array((data, (ed._sparsity_row, ed._sparsity_col)), shape=(3, 6))
    expected = (g_mat.toarray() * b_mat.toarray())[:, q_vals].T
    np.testing.assert_allclose(jac.toarray(), expected, atol=1e-14)
    assert ed._nnz == 1

    # Disjoint entries at (2, 1) and (5, 0) yield empty support.
    g_only = csc_array(([1.5], ([2], [1])), shape=(6, 4))
    b_only = csc_array(([3.0], ([5], [0])), shape=(6, 4))
    r0, c0 = compute_loop_jac_sparsity(
        term, i, k,
        {'q': Param('q', q_vals, dtype=int),
         'G': Param('G', g_only, dim=2, sparse=True),
         'B': Param('B', b_only, dim=2, sparse=True)},
        n_outer=3, n_diff=6,
    )
    assert r0.size == 0 and c0.size == 0

    # Entry at (0, 5) in (4, 6) matrices: unselected when q=[0, 1, 2], maps to
    # (row=0, col=0) when q=[5, 1, 2].
    g_wide = csc_array(([2.0], ([0], [5])), shape=(4, 6))
    b_wide = csc_array(([3.0], ([0], [5])), shape=(4, 6))
    r_none, c_none = compute_loop_jac_sparsity(
        term, i, k,
        {'q': Param('q', [0, 1, 2], dtype=int),
         'G': Param('G', g_wide, dim=2, sparse=True),
         'B': Param('B', b_wide, dim=2, sparse=True)},
        n_outer=3, n_diff=4,
    )
    assert r_none.size == 0 and c_none.size == 0
    r_hit, c_hit = compute_loop_jac_sparsity(
        term, i, k,
        {'q': Param('q', [5, 1, 2], dtype=int),
         'G': Param('G', g_wide, dim=2, sparse=True),
         'B': Param('B', b_wide, dim=2, sparse=True)},
        n_outer=3, n_diff=4,
    )
    np.testing.assert_array_equal(r_hit, np.array([0], dtype=np.int64))
    np.testing.assert_array_equal(c_hit, np.array([0], dtype=np.int64))

    # End-to-end LoopEqn with dense transposed indirect-outer product verified
    # against analytic Jacobian and central finite differences under jit=True.
    m = Model()
    x0 = np.array([0.2, -0.3, 0.5, -0.1, 0.4, 0.7])
    g_dense = g_mat.toarray()
    b_dense = b_mat.toarray()
    m.x = Var('x', x0)
    m.q = Param('q', [3, 0, 1], dtype=int)
    m.G = Param('G', g_dense, dim=2, sparse=False)
    m.B = Param('B', b_dense, dim=2, sparse=False)
    ii, jj = Idx('i', 3), Idx('j', 6)
    m.f = LoopEqn('f', outer_index=ii,
                  body=Sum(m.G[jj, m.q[ii]] * m.B[jj, m.q[ii]] * sin(m.x[jj]), jj),
                  model=m)
    eqs, y = m.create_instance()
    num = made_numerical(eqs, y, backend='module', directory=str(tmp_path), jit=True)
    f_ref = (g_dense * b_dense)[:, m.q.v].T @ np.sin(x0)
    j_ref = (g_dense * b_dense)[:, m.q.v].T * np.cos(x0)[None, :]
    np.testing.assert_allclose(num.F(x0, num.p), f_ref, atol=1e-14)
    np.testing.assert_allclose(num.J(x0, num.p).toarray(), j_ref, atol=1e-14)
    eps = 1e-7
    j_fd = np.zeros_like(j_ref)
    for col in range(x0.size):
        xp, xm = x0.copy(), x0.copy()
        xp[col] += eps
        xm[col] -= eps
        j_fd[:, col] = (num.F(xp, num.p) - num.F(xm, num.p)) / (2 * eps)
    np.testing.assert_allclose(num.J(x0, num.p).toarray(), j_fd, atol=1e-8)

    # P2-3: Transposed Sum-KD ``Sum(G[j, q[i]] * KD(k, r[j]), j)`` slices CSC
    # columns of G rather than CSR rows.
    r_map = np.array([5, 4, 3, 2, 1, 0], dtype=np.int64)
    j_sum = Idx('j', 6)
    sum_kd = sp.Sum(
        sp.IndexedBase('G')[j_sum, q_sym[i]] * sp.KroneckerDelta(k, sp.IndexedBase('r')[j_sum]),
        (j_sum, 0, 5),
    )
    vm_kd = {
        'G': Param('G', g_mat, dim=2, sparse=True),
        'q': Param('q', q_vals, dtype=int),
        'r': Param('r', r_map, dtype=int),
    }
    rk, ck = compute_loop_jac_sparsity(sum_kd, i, k, vm_kd, n_outer=3, n_diff=6)
    # g_mat stores (2, 1) and (5, 0); q=[0, 1, 2] -> i=0 hits j=5 (col r[5]=0),
    # i=1 hits j=2 (col r[2]=3).
    assert set(zip(rk.tolist(), ck.tolist())) == {(0, 0), (1, 3)}
