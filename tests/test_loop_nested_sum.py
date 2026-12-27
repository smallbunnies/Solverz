"""Every declared reduction binds its own index, even if absent in the body."""
import numpy as np
import pytest
import sympy as sp
from scipy.sparse import csc_array

from Solverz import Idx, LoopEqn, Model, Param, Set, Sum, Var, made_numerical


def test_unused_outer_sum_repeats_parameter_offset(tmp_path):
    # The missing +6 cannot be detected by differentiating the residual.
    m = Model()
    m.Bus, m.K = Set("Bus", 3), Set("K", 2)
    i, j, k = m.Bus.idx("i"), m.Bus.idx("j"), m.K.idx("k")
    m.a = Param("a", [1., 2., 3.])
    m.x = Var("x", np.zeros(3))
    m.f = LoopEqn("f", outer_index=i,
                  body=m.x[i] + Sum(Sum(m.a[j], j), k), model=m)
    eqs, y = m.create_instance()
    np.testing.assert_array_equal(eqs.g(y), [12., 12., 12.])
    num = made_numerical(eqs, y, backend="module", directory=str(tmp_path), jit=True)
    for x in (y.array, np.array([.25, -.5, 1.5])):
        np.testing.assert_array_equal(num.F(x, num.p), x + 12.)
        np.testing.assert_array_equal(num.J(x, num.p).toarray(), np.eye(3))


@pytest.mark.parametrize("case", ["flat", "nested", "sparse", "three", "two_walks"])
def test_inner_scope_and_jacobian(case, tmp_path):
    m = Model()
    x = np.array([1., -2., .75])
    m.x = Var("x", x)
    i, j, k = Idx("i", 3), Idx("j", 3), Idx("k", 2)
    g = np.array([[1., 0., 2.], [0., 0., 0.], [0., -1., 4.]])
    if case in ("sparse", "two_walks"):
        m.G = Param("G", csc_array(g), dim=2, sparse=True)
        inner = m.G[i, j] * m.x[j]
        mat = g
    else:
        inner = m.x[j]
        mat = np.ones((3, 3))
    if case == "two_walks":
        b = np.array([[1., 2.], [3., 0.], [0., -1.]])
        m.B = Param("B", csc_array(b), dim=2, sparse=True)
        body = Sum(Sum(inner * m.B[i, k], j), k)
        jac = np.eye(3) + b.sum(axis=1)[:, None] * mat
        expected = jac @ x
    elif case == "three":
        h = Idx("h")
        body = Sum(Sum(Sum(inner, j), k), (h, 1, 3))
        jac = np.eye(3) + 6 * mat
        expected = jac @ x
    else:
        # Both forms need x[k] and x[j]. Only the first is flattened by SymPy.
        body = (Sum(Sum(inner * m.x[k], j), k) if case == "flat"
                else Sum(m.x[k] * Sum(inner, j), k))
        expected = x + x[:2].sum() * (mat @ x)
        jac = np.eye(3) + x[:2].sum() * mat + np.outer(mat @ x, [1., 1., 0.])
    m.f = LoopEqn("f", outer_index=i, body=m.x[i] + body, model=m)
    eqs, y = m.create_instance()
    np.testing.assert_allclose(eqs.g(y), expected)
    num = made_numerical(eqs, y, backend="module", directory=str(tmp_path),
                         jit=case in ("nested", "two_walks"))
    np.testing.assert_allclose(num.F(x, num.p), expected)
    np.testing.assert_allclose(num.J(x, num.p).toarray(), jac)


@pytest.mark.parametrize("case", ["shadow", "dynamic", "reversed"])
def test_unsupported_limits_do_not_silently_disappear(case):
    m = Model()
    m.x = Var("x", np.zeros(3))
    i, j = Idx("i", 3), Idx("j", 3)
    k = Idx("j" if case == "shadow" else "k", 2)
    hi = {"shadow": 1, "dynamic": sp.Symbol("n", integer=True), "reversed": -2}[case]
    term = Sum(Sum(m.x[j], j), (k, 0, hi))
    with pytest.raises(NotImplementedError, match="distinct active|static integer|reversed"):
        LoopEqn("f", outer_index=i, body=m.x[i] + term, model=m)


def test_reduction_preserves_structural_diagonal_without_dense_candidate():
    """The derivative is zero initially, yet each row can depend on x[i]."""
    from Solverz.equation.reduce import Reduce

    n = 10_000
    m = Model()
    m.x = Var("x", np.zeros(n))
    m.a = Param("a", [1., 2., 3.])
    i, j, k = Idx("i", n), Idx("j", 3), Idx("k", 2)
    m.f = LoopEqn("f", outer_index=i,
                  body=Sum(Sum(m.x[i] ** 2 * m.a[j], j), k), model=m)
    assert isinstance(m.f.reduce_body, Reduce)
    assert m.f.reduce_body.limit == (k, 0, 1)
    assert m.f.reduce_body.body.limit == (j, 0, 2)
    eqs, y = m.create_instance()
    (ed,) = m.f.derivatives.values()
    assert ed._nnz == n
    np.testing.assert_array_equal(ed._sparsity_row, np.arange(n))
    np.testing.assert_array_equal(ed._sparsity_col, np.arange(n))
    y["x"] = np.linspace(0., 1., n)
    (_, _, _, data), = eqs.gy(y)
    np.testing.assert_allclose(data, 24 * y["x"])


@pytest.mark.parametrize("case", ["chain", "reversed", "nonlinear", "gather"])
def test_bus_injections_from_branch_differences(case, tmp_path):
    """A four-bus network with parallel branches and an isolated bus."""
    from Solverz import sin

    # Two parallel lossless branches have opposite coefficients. Their
    # off-diagonal contributions cancel even though both are structural.
    # The last branch has a stored zero coefficient at one end.
    incidence = np.array([[1., -1., 0., 0.],
                          [1., -1., 0., 0.],
                          [0., 1., -1., 0.]])
    injection = csc_array(([2., -2., -2., 2., 0., -5.],
                           ([0, 1, 0, 1, 1, 2], [0, 0, 1, 1, 2, 2])),
                          shape=(4, 3))
    m = Model()
    m.angle = Var("angle", np.zeros(4))
    m.inc = Param("inc", csc_array(incidence), sparse=True, dim=2)
    m.flow = Param("flow", injection, sparse=True, dim=2)
    bus, line, end = Idx("bus", 4), Idx("line", 3), Idx("end", 4)
    order = np.array([3, 0, 3, 1]) if case == "gather" else np.arange(4)
    if case == "gather":
        m.order = Param("order", order, dtype=int)
        theta = m.angle[m.order[end]]
    else:
        theta = m.angle[end]
    voltage = m.inc[line, end] * theta
    if case == "reversed":
        power = Sum(Sum(m.flow[bus, line] * voltage, line), end)
    else:
        drop = Sum(voltage, end)
        branch = sin(drop) if case == "nonlinear" else drop
        power = Sum(m.flow[bus, line] * branch, line)
    m.balance = LoopEqn("balance", outer_index=bus, body=power, model=m)
    eqs, y = m.create_instance()
    num = made_numerical(eqs, y, backend="module", directory=str(tmp_path),
                         jit=case in ("chain", "reversed"))
    # Build the structural reference directly from physical endpoints.
    expected = {(row, order[col]) for endpoints in ((0, 1), (0, 1), (1, 2))
                for row in endpoints for col in endpoints}
    for state in (np.zeros(4), np.array([.2, -.3, .1, .4])):
        y["angle"] = state
        d = incidence @ state[order]
        values = injection @ (np.sin(d) if case == "nonlinear" else d)
        slope = np.cos(d) if case == "nonlinear" else np.ones(3)
        derivative = injection @ (slope[:, None] * incidence) @ np.eye(4)[order]
        np.testing.assert_allclose(eqs.g(y), values, atol=1e-14)
        np.testing.assert_allclose(num.F(state, num.p), values, atol=1e-14)
        actual = num.J(state, num.p).tocoo()
        np.testing.assert_allclose(actual.toarray(), derivative, atol=1e-14)
        assert set(zip(actual.row, actual.col)) == expected
        assert actual.nnz == len(expected)


@pytest.mark.parametrize("case", ["gather", "shift", "empty"])
def test_reduction_index_support(case):
    m = Model()
    m.x = Var("x", np.arange(5.))
    i, j, k = Idx("i", 4), Idx("j", 3), Idx("k", 2)
    if case == "gather":
        m.order = Param("order", [2, 1, 4, 0], dtype=int)
        term = m.x[m.order[i]]
        expected = 6 * np.eye(5)[m.order.v]
    elif case == "shift":
        term = m.x[i + k]
        expected = 3 * (np.eye(5)[:-1] + np.eye(5)[1:])
    else:
        term = m.x[i]
        expected = np.zeros((4, 5))
    inner = Sum(term, j, 0) if case == "empty" else Sum(term, j)
    m.f = LoopEqn("f", outer_index=i, body=Sum(inner, k), model=m)
    eqs, y = m.create_instance()
    (_, _, ed, data), = eqs.gy(y)
    assert ed._nnz == np.count_nonzero(expected)
    jac = csc_array((data, (ed._sparsity_row, ed._sparsity_col)), shape=(4, 5))
    np.testing.assert_array_equal(jac.toarray(), expected)
    np.testing.assert_array_equal(eqs.g(y), expected @ y["x"])


def test_deep_and_long_reductions_stay_runtime_loops(tmp_path):
    # Beyond Python's usual nested-block limit and much larger than a
    # reasonable expression expansion. Neither limit affects the language.
    m = Model()
    m.x = Var("x", [1., -.25])
    m.a = Param("a", np.ones(5003))
    i, j = Idx("i", 2), Idx("j", 5003)
    body = Sum(m.a[j] * m.x[i], j)
    for depth in range(24):
        body = Sum(body, Idx(f"j{depth}", 1))
    m.f = LoopEqn("f", outer_index=i, body=body, model=m)
    eqs, y = m.create_instance()
    assert m.f.print_njit_source("residual").count("a[j]") == 1
    num = made_numerical(eqs, y, backend="module", directory=str(tmp_path), jit=True)
    np.testing.assert_array_equal(num.F(y.array, num.p), 5003 * y.array)
    jac = num.J(y.array, num.p)
    assert jac.nnz == 2
    np.testing.assert_array_equal(jac.toarray(), 5003 * np.eye(2))


def test_nested_sparse_selection_is_restricted_to_its_declared_members(tmp_path):
    m = Model()
    m.x = Var("x", np.arange(1., 5.))
    m.cols = Set("cols", [3, 0])
    m.A = Param("A", csc_array(np.eye(4)), dim=2, sparse=True)
    i, j, k = Idx("i", 4), m.cols.idx("j"), Idx("k", 2)
    term = Sum(Sum(m.A[i, j] * m.x[j], j), k)
    m.f = LoopEqn("f", outer_index=i, body=term, model=m)
    eqs, y = m.create_instance()
    num = made_numerical(eqs, y, backend="module", directory=str(tmp_path), jit=False)
    np.testing.assert_array_equal(num.F(y.array, num.p), [2., 0., 0., 8.])
    jac = num.J(y.array, num.p)
    assert jac.nnz == 2
    np.testing.assert_array_equal(jac.toarray(), np.diag([2., 0., 0., 2.]))


def test_nested_sparse_bounds_are_checked_before_skipping():
    m = Model()
    m.x = Var("x", np.arange(3.))
    m.A = Param("A", csc_array(np.eye(3)), dim=2, sparse=True)
    i, j, k = Idx("i", 3), Idx("j", 3), Idx("k", 4)
    with pytest.raises(IndexError, match="outside axis"):
        LoopEqn("f", outer_index=i,
                body=Sum(Sum(m.A[k, j] * m.x[j], j), k), model=m)
