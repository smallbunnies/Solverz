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


@pytest.mark.parametrize("offset", [-1, 3])
def test_gather_offset_bounds_rejected_in_sparse_read_and_reduction_sparsity(offset):
    from Solverz.equation.reduce import reduction_sparsity

    m = Model()
    m.x = Var("x", np.arange(3.))
    m.order = Param("order", [2, 0, 1], dtype=int)
    m.A = Param("A", csc_array(np.eye(3)), dim=2, sparse=True)
    i, j, k = Idx("i", 3), Idx("j", 3), Idx("k", 3)

    # LoopEqn construction / check_sparse_read must reject both negative
    # wraparound (k - 1) and overflow (k + 3) offsets into order.
    with pytest.raises(IndexError, match="outside axis"):
        LoopEqn("f_sparse", outer_index=i,
                body=Sum(Sum(m.A[m.order[k + offset], j] * m.x[j], j), k),
                model=m)

    # LoopEqn construction on a gathered Var must also reject out-of-bounds
    # gather offsets before either residual or Jacobian evaluation can wrap.
    m_var = Model()
    m_var.x = Var("x", np.arange(3.))
    m_var.order = Param("order", [2, 0, 1], dtype=int)
    with pytest.raises(IndexError, match="outside axis"):
        LoopEqn("f_var", outer_index=i,
                body=Sum(Sum(m_var.x[m_var.order[k + offset]], j), k),
                model=m_var)

    # Direct reduction_sparsity call on both a gathered delta and a negative
    # sparse matrix index must raise IndexError instead of wrapping.
    dk = sp.Idx("_sz_loop_dk")
    order_b = sp.IndexedBase("order")
    A_b = sp.IndexedBase("A")
    var_map = {"order": m.order, "A": m.A}
    expr = sp.Sum(sp.KroneckerDelta(order_b[k + offset], dk), (k, 0, 2))
    with pytest.raises(IndexError, match="outside axis"):
        list(reduction_sparsity(expr, i, dk, var_map, 3, 3))
    if offset < 0:
        bad_sparse = sp.Sum(A_b[k + offset, dk], (k, 0, 2))
        with pytest.raises(IndexError, match="outside pattern shape"):
            list(reduction_sparsity(bad_sparse, i, dk, var_map, 3, 3))


@pytest.mark.parametrize("bad_order", [[2, 0, -1], [2, 0, 3]])
def test_nested_var_and_param_gather_target_bounds_rejected(bad_order):
    """Gathered indices that land outside target Var/Param bounds must fail at build time."""
    m = Model()
    m.x = Var("x", np.array([1., 2., 3.]))
    m.a = Param("a", np.array([10., 20., 30.]))
    m.order = Param("order", bad_order, dtype=int)
    i, j, k = Idx("i", 3), Idx("j", 3), Idx("k", 3)

    with pytest.raises(IndexError, match="outside axis"):
        LoopEqn("f_var", outer_index=i,
                body=Sum(Sum(m.x[m.order[k]], j), k), model=m)
    with pytest.raises(IndexError, match="outside axis"):
        LoopEqn("f_param", outer_index=i,
                body=Sum(Sum(m.x[i] + m.a[m.order[k]], j), k), model=m)
    with pytest.raises(IndexError, match="outside axis"):
        LoopEqn("f_affine", outer_index=i,
                body=Sum(Sum(m.x[m.order[k] + i], j), k), model=m)


def test_nested_direct_negative_var_index_rejected():
    m = Model()
    m.x = Var("x", np.array([1., 2., 3.]))
    i, j, k = Idx("i", 3), Idx("j", 2), Idx("k", 3)
    with pytest.raises(IndexError, match="outside axis"):
        LoopEqn("f_neg", outer_index=i, body=Sum(Sum(m.x[k - 1], j), k), model=m)


def test_gather_valid_shifted_and_empty_domains_remain_accepted():
    m = Model()
    m.x = Var("x", np.array([1., 2., 3.]))
    m.order = Param("order", [2, 0, 1], dtype=int)
    m.A = Param("A", csc_array(np.eye(3)), dim=2, sparse=True)
    i, j, k = Idx("i", 3), Idx("j", 3), Idx("k")

    # k in [1, 3] shifts k - 1 into [0, 2], which is completely in bounds.
    m.f_ok = LoopEqn("f_ok", outer_index=i,
                     body=Sum(Sum(m.A[m.order[k - 1], j] * m.x[j], j), (k, 1, 3)),
                     model=m)
    # Empty k range [0, -1] never indexes order[k - 1].
    m.f_empty = LoopEqn("f_empty", outer_index=i,
                        body=Sum(Sum(m.A[m.order[k - 1], j] * m.x[j], j), (k, 0, -1)),
                        model=m)
    eqs, y = m.create_instance()
    np.testing.assert_allclose(eqs.g(y), np.r_[np.full(3, 6.), np.zeros(3)])


def test_empty_nested_scope_skips_unreachable_oob_reads(tmp_path):
    """Empty inner/outer scopes must skip unreachable out-of-range gathers."""
    from Solverz.equation.reduce import check_sparse_read

    m = Model()
    m.x = Var("x", np.array([1., 2., 3.]))
    m.order = Param("order", [2, 0, 1], dtype=int)
    m.order_neg = Param("order_neg", [2, 0, -1], dtype=int)
    m.A = Param("A", csc_array(np.eye(3)), dim=2, sparse=True)
    i, j, k = Idx("i", 3), Idx("j"), Idx("k", 3)

    # Empty inner sum (j, 0, -1) makes all inner reads unreachable.
    m.f_var = LoopEqn("f_var", outer_index=i,
                      body=Sum(Sum(m.x[m.order[k - 1]], (j, 0, -1)), k), model=m)
    m.f_neg = LoopEqn("f_neg", outer_index=i,
                      body=Sum(Sum(m.x[m.order_neg[k]], (j, 0, -1)), k), model=m)
    m.f_sp = LoopEqn("f_sp", outer_index=i,
                     body=Sum(Sum(m.A[m.order[k - 1], j] * m.x[j], (j, 0, -1)), k),
                     model=m)
    eqs, y = m.create_instance()
    np.testing.assert_array_equal(eqs.g(y), np.zeros(9))

    num = made_numerical(eqs, y, backend="module", directory=str(tmp_path), jit=True)
    np.testing.assert_array_equal(num.F(y.array, num.p), np.zeros(9))
    jac = num.J(y.array, num.p)
    assert jac.shape == (9, 3)
    assert jac.nnz == 0

    # Direct check_sparse_read skips empty bounds and n_outer == 0.
    A_b, order_b = sp.IndexedBase("A"), sp.IndexedBase("order")
    check_sparse_read(A_b[order_b[k - 1], j], {"j": (0, -1), "k": (0, 2)},
                      "i", 3, {"order": m.order, "A": m.A}, (3, 3))
    check_sparse_read(A_b[order_b[k - 1], j], {"j": (0, 2), "k": (0, 2)},
                      "i", 0, {"order": m.order, "A": m.A}, (3, 3))

    # A reachable out-of-bounds read outside the empty inner sum is still rejected.
    with pytest.raises(IndexError, match="outside axis"):
        LoopEqn("f_sibling", outer_index=i,
                body=Sum(m.x[m.order[k - 1]] + Sum(m.x[i], (j, 0, -1)), k),
                model=m)


def test_gather_integral_float_accepted_and_non_integral_rejected():
    from Solverz.equation.reduce import _index, check_sparse_read, reduction_sparsity

    order_vals = [2.0, 0.0, 1.0]
    iset = Set("order_set", order_vals)
    p_int = Param("order", [2, 0, 1], dtype=int)
    p_float = Param("order", order_vals)  # default Param dtype is float64
    p_frac = Param("order", [0.5, 1.0, 2.0])
    p_nan = Param("order", [np.nan, 1.0, 2.0])
    p_inf = Param("order", [np.inf, 1.0, 2.0])
    A = Param("A", csc_array(np.eye(3)), dim=2, sparse=True)

    i, j, k, dk = Idx("i", 3), Idx("j", 3), Idx("k", 3), sp.Idx("_sz_loop_dk")
    order_b, A_b = sp.IndexedBase("order"), sp.IndexedBase("A")
    domains = {"i": (0, 0, 3), "k": (3, 0, 3)}

    # Exact integral float array matches integer gather and IndexSet values.
    axis_int, vals_int = _index(order_b[k], domains, {"order": p_int})
    axis_flt, vals_flt = _index(order_b[k], domains, {"order": p_float})
    assert axis_flt == axis_int
    assert vals_flt.dtype == np.int64
    np.testing.assert_array_equal(vals_flt, vals_int)
    np.testing.assert_array_equal(vals_flt, iset.values)

    # check_sparse_read accepts exact integral float gathers and still rejects
    # out-of-bounds negative/overflow offsets on them.
    check_sparse_read(A_b[order_b[k], j], {"j": (0, 2), "k": (0, 2)},
                      "i", 3, {"order": p_float, "A": A}, (3, 3))
    with pytest.raises(IndexError, match="outside axis"):
        check_sparse_read(A_b[order_b[k - 1], j], {"j": (0, 2), "k": (0, 2)},
                          "i", 3, {"order": p_float, "A": A}, (3, 3))

    # reduction_sparsity yields identical sparse support for integral float.
    expr = sp.Sum(A_b[i, k] * sp.KroneckerDelta(order_b[k], dk), (k, 0, 2))
    coords_int = [(r.tolist(), c.tolist())
                  for r, c in reduction_sparsity(expr, i, dk, {"order": p_int, "A": A}, 3, 3)]
    coords_flt = [(r.tolist(), c.tolist())
                  for r, c in reduction_sparsity(expr, i, dk, {"order": p_float, "A": A}, 3, 3)]
    assert coords_flt == coords_int
    assert sum(len(r) for r, _ in coords_flt) == 3

    # Fractional, NaN, and Inf float arrays are rejected as static gathers.
    for bad in (p_frac, p_nan, p_inf):
        assert _index(order_b[k], domains, {"order": bad}) is None
        with pytest.raises(NotImplementedError, match="static axis map"):
            check_sparse_read(A_b[order_b[k], j], {"j": (0, 2), "k": (0, 2)},
                              "i", 3, {"order": bad, "A": A}, (3, 3))


@pytest.mark.parametrize("case", ["nested_var", "nested_sparse", "merged_sparse", "composed"])
def test_integral_float_gather_runtime_and_jit(case, tmp_path):
    """Exact integral float gather Params execute cleanly in eqs.g and jit=True modules."""
    x0 = np.array([1.2, -0.5, 2.4])
    order = np.array([2, 0, 1], dtype=int)
    p2 = np.array([1, 2, 0], dtype=int)
    g = np.array([[2., 0., -1.], [0., 3., 0.], [1., 0., 4.]])
    b = np.array([[0., 1., 0.], [-2., 0., 5.], [0., 2., 0.]])

    m = Model()
    m.x = Var("x", x0)
    m.order = Param("order", order.astype(float))  # float64 exact integers
    i, j, k = Idx("i", 3), Idx("j", 3), Idx("k", 2)
    if case == "nested_var":
        m.f = LoopEqn("f", outer_index=i,
                      body=Sum(Sum(m.x[m.order[k]], j), k), model=m)
        jac_ref = np.tile(np.array([3., 0., 3.]), (3, 1))
    elif case == "nested_sparse":
        m.A = Param("A", csc_array(g), dim=2, sparse=True)
        m.f = LoopEqn("f", outer_index=i,
                      body=Sum(Sum(m.A[m.order[k], j] * m.x[j], j), k), model=m)
        jac_ref = np.tile(g[order[:2]].sum(axis=0), (3, 1))
    elif case == "merged_sparse":
        m.G = Param("G", csc_array(g), dim=2, sparse=True)
        m.B = Param("B", csc_array(b), dim=2, sparse=True)
        m.f = LoopEqn("f", outer_index=i,
                      body=Sum((m.G[m.order[i], j] + m.B[m.order[i], j]) * m.x[j], j),
                      model=m)
        jac_ref = (g + b)[order]
    else:
        m.p2 = Param("p2", p2.astype(float))
        m.f = LoopEqn("f", outer_index=i,
                      body=Sum(Sum(m.x[m.p2[m.order[k]]], j), k), model=m)
        row = np.zeros(3)
        for kk in range(2):
            row[p2[order[kk]]] += 3.0
        jac_ref = np.tile(row, (3, 1))

    f_ref = jac_ref @ x0
    eqs, y = m.create_instance()
    # Scalar int(...) cast only at subscript reads; never copy the full array.
    f_src = m.f.print_njit_source("f_test")
    assert ".astype(np.int64)" not in f_src
    assert "int(order[" in f_src
    for ed in m.f.derivatives.values():
        ksrc = getattr(ed, "kernel_source", "")
        assert ".astype(np.int64)" not in ksrc
        if case == "nested_var":
            # KroneckerDelta comparison must not cast or copy the float array.
            assert "int(order[" not in ksrc
    np.testing.assert_allclose(eqs.g(y), f_ref, atol=1e-14)
    num = made_numerical(eqs, y, backend="module", directory=str(tmp_path), jit=True)
    for x in (x0, np.array([-0.3, 1.7, 0.8])):
        np.testing.assert_allclose(num.F(x, num.p), jac_ref @ x, atol=1e-14)
        np.testing.assert_allclose(num.J(x, num.p).toarray(), jac_ref, atol=1e-14)


def test_integer_gather_emits_no_cast_and_no_array_copy():
    m = Model()
    m.x = Var("x", np.array([1.0, 2.0, 3.0]))
    m.order = Param("order", [2, 0, 1], dtype=int)
    i, j, k = Idx("i", 3), Idx("j", 2), Idx("k", 2)
    m.f = LoopEqn("f", outer_index=i, body=Sum(Sum(m.x[m.order[k]], j), k), model=m)
    src = m.f.print_njit_source("f_int")
    assert "x[order[k]]" in src
    assert "int(order[" not in src
    assert ".astype(np.int64)" not in src


def test_compound_and_non_nested_gather_bounds_rejected():
    """Compound gathers q[j + k] and non-nested gathers x[q[i]] reject OOB indices."""
    from Solverz.equation.reduce import reduction_sparsity

    # Compound gather x[q[j + k]] with negative target value in q.
    m = Model()
    m.x = Var("x", np.array([10.0, 20.0, 30.0]))
    m.q = Param("q", [2.0, 0.0, -1.0])
    i, j, k = Idx("i", 1), Idx("j", 2), Idx("k", 2)
    with pytest.raises(IndexError, match="outside axis"):
        LoopEqn("f_compound_neg", outer_index=i,
                body=Sum(Sum(m.x[m.q[j + k]], j), k), model=m)

    # Compound gather with out-of-bounds offset into q itself.
    m2 = Model()
    m2.x = Var("x", np.array([10.0, 20.0, 30.0]))
    m2.q = Param("q", [2.0, 0.0, 1.0])
    with pytest.raises(IndexError, match="outside axis"):
        LoopEqn("f_compound_off_neg", outer_index=i,
                body=Sum(Sum(m2.x[m2.q[j + k - 1]], j), k), model=m2)
    with pytest.raises(IndexError, match="outside axis"):
        LoopEqn("f_compound_off_hi", outer_index=i,
                body=Sum(Sum(m2.x[m2.q[j + k + 1]], j), k), model=m2)

    # Valid compound gather succeeds with exact F and J.
    m2.f = LoopEqn("f_ok", outer_index=i,
                   body=Sum(Sum(m2.x[m2.q[j + k]], j), k), model=m2)
    eqs, y = m2.create_instance()
    # (j+k) takes 0, 1, 1, 2 -> q gives 2, 0, 0, 1 -> 30 + 10 + 10 + 20 = 70.
    np.testing.assert_allclose(eqs.g(y), [70.0])

    # Non-nested gather x[q[i]] rejects negative and overflow targets and bad offsets.
    i3 = Idx("i", 3)
    for bad_q in ([2.0, 0.0, -1.0], [2.0, 0.0, 3.0]):
        mn = Model()
        mn.x = Var("x", np.array([10.0, 20.0, 30.0]))
        mn.q = Param("q", bad_q)
        with pytest.raises(IndexError, match="outside axis"):
            LoopEqn("f_single_bad", outer_index=i3, body=mn.x[mn.q[i3]], model=mn)

    mn_ok = Model()
    mn_ok.x = Var("x", np.array([10.0, 20.0, 30.0]))
    mn_ok.q = Param("q", [2.0, 0.0, 1.0])
    with pytest.raises(IndexError, match="outside axis"):
        LoopEqn("f_single_off", outer_index=i3, body=mn_ok.x[mn_ok.q[i3 - 1]], model=mn_ok)
    # Empty non-nested Sum skips unreachable out-of-range gather.
    j_e = Idx("j")
    mn_ok.f_empty = LoopEqn("f_empty", outer_index=i3,
                            body=Sum(mn_ok.x[mn_ok.q[j_e - 1]], (j_e, 0, -1)),
                            model=mn_ok)
    eqs_e, y_e = mn_ok.create_instance()
    np.testing.assert_array_equal(eqs_e.g(y_e), np.zeros(3))

    # P2-4: reduction_sparsity short-circuits when n_outer == 0.
    dk = sp.Idx("_sz_loop_dk")
    k3 = Idx("k", 3)
    q_b = sp.IndexedBase("q")
    expr = sp.Sum(sp.KroneckerDelta(q_b[k3 - 1], dk), (k3, 0, 2))
    assert list(reduction_sparsity(expr, i3, dk, {"q": mn_ok.q}, 0, 3)) == []


def test_multi_axis_mul_and_reachable_offset_fallback():
    """Multi-axis Mul (q[j*k]) catches OOB while strided/sparse reachable offsets pass."""
    # P1-4: q[j * k] visits offset 1 -> q[1] == -1 must be rejected.
    m_mul = Model()
    m_mul.x = Var("x", np.array([10.0, 20.0, 30.0]))
    m_mul.q = Param("q", [2, -1, 1], dtype=int)
    i, j, k = Idx("i", 1), Idx("j", 2), Idx("k", 2)
    with pytest.raises(IndexError, match="outside axis"):
        LoopEqn("f_mul_bad", outer_index=i,
                body=Sum(Sum(m_mul.x[m_mul.q[j * k]], j), k), model=m_mul)

    # P2-1: q[2*j + 2*k] only visits even offsets {0, 2, 4} -> values {2, 0, 1}.
    m_stride = Model()
    m_stride.x = Var("x", np.array([10.0, 20.0, 30.0]))
    m_stride.q = Param("q", [2, -1, 0, -1, 1], dtype=int)
    m_stride.f = LoopEqn("f_stride", outer_index=i,
                         body=Sum(Sum(m_stride.x[m_stride.q[2 * j + 2 * k]], j), k),
                         model=m_stride)
    eqs, y = m_stride.create_instance()
    # (j, k) -> offsets (0, 2, 2, 4) -> q=(2, 0, 0, 1) -> 30 + 10 + 10 + 20 = 70.
    np.testing.assert_allclose(eqs.g(y), [70.0])

    # Large-domain GCD stride (> 4096 pairs) still passes without Cartesian blowup.
    m_big = Model()
    m_big.x = Var("x", np.ones(3))
    q_big = np.full(401, -1, dtype=int)
    q_big[::2] = np.arange(201) % 3
    m_big.q = Param("q", q_big, dtype=int)
    jb, kb = Idx("j", 100), Idx("k", 100)
    m_big.f = LoopEqn("f_big_stride", outer_index=i,
                      body=Sum(Sum(m_big.x[m_big.q[2 * jb + 2 * kb]], jb), kb),
                      model=m_big)
    eqs_b, y_b = m_big.create_instance()
    np.testing.assert_allclose(eqs_b.g(y_b), [10_000.0])

    # Small-domain nonlinear expression j * (1 - j) only visits offset 0 -> q[0]=2.
    m_nl = Model()
    m_nl.x = Var("x", np.array([10.0, 20.0, 30.0]))
    m_nl.q = Param("q", [2, -1, 0], dtype=int)
    m_nl.f = LoopEqn("f_nl", outer_index=i,
                     body=Sum(Sum(m_nl.x[m_nl.q[j * (1 - j)]], j), k),
                     model=m_nl)
    eqs_nl, y_nl = m_nl.create_instance()
    np.testing.assert_allclose(eqs_nl.g(y_nl), [120.0])


def test_structural_index_param_mutation_guard_allows_numeric_hot_update(tmp_path):
    """Mutating a structural index Param fails in O(1); numeric Params stay hot-mutable."""
    from collections import UserDict
    from types import MappingProxyType

    cache_dir = str(tmp_path)
    x0 = np.array([1.0, 2.5, -0.4])

    def _build(q_vals, gain_vals):
        m = Model()
        m.x = Var("x", x0)
        m.q = Param("q", q_vals)
        m.gain = Param("gain", gain_vals)
        i, j, k = Idx("i", 3), Idx("j", 2), Idx("k", 2)
        m.f = LoopEqn("f", outer_index=i,
                      body=m.gain[i] * Sum(Sum(m.x[m.q[i]], j), k), model=m)
        eqs, y = m.create_instance()
        # Capture an external view BEFORE build (P1-3).
        q_view = m.q.v.view()
        num = made_numerical(eqs, y, backend="module", directory=cache_dir, jit=True)
        return m, eqs, y, num, q_view

    _, _, y, num, q_view = _build([2.0, 0.0, 1.0], [1.0, 2.0, 3.0])
    q_idx = np.array([2, 0, 1])
    gain0 = np.array([1.0, 2.0, 3.0])
    j0 = 4.0 * gain0[:, None] * np.eye(3)[q_idx]
    np.testing.assert_allclose(num.F(x0, num.p), j0 @ x0, atol=1e-14)
    np.testing.assert_allclose(num.J(x0, num.p).toarray(), j0, atol=1e-14)

    # P1-3: mutating a pre-existing NumPy view cannot alter the detached frozen snapshot.
    q_view[:] = [1.0, 2.0, 0.0]
    np.testing.assert_array_equal(num.p["q"], [2.0, 0.0, 1.0])
    np.testing.assert_allclose(num.F(x0, num.p), j0 @ x0, atol=1e-14)
    np.testing.assert_allclose(num.J(x0, num.p).toarray(), j0, atol=1e-14)

    # All runtime mutation vectors on structural index Param q must raise ValueError.
    with pytest.raises(ValueError, match="read-only"):
        num.p["q"][:] = [1.0, 2.0, 0.0]
    with pytest.raises(ValueError, match="Structural index parameter"):
        num.p["q"] = np.array([1.0, 2.0, 0.0])
    with pytest.raises(ValueError, match="Structural index parameter"):
        num.p.update({"q": np.array([1.0, 2.0, 0.0])})
    with pytest.raises(ValueError, match="Structural index parameter"):
        num.p.update((k, v) for k, v in [("q", np.array([1.0, 2.0, 0.0]))])
    with pytest.raises(ValueError, match="Structural index parameter"):
        num.p |= {"q": np.array([1.0, 2.0, 0.0])}
    for bad_map in (
        dict(num.p, q=np.array([1.0, 2.0, 0.0])),
        UserDict({**num.p, "q": np.array([1.0, 2.0, 0.0])}),
        MappingProxyType({**num.p, "q": np.array([1.0, 2.0, 0.0])}),
    ):
        with pytest.raises(ValueError, match="Structural index parameter"):
            num.F(x0, bad_map)
        with pytest.raises(ValueError, match="Structural index parameter"):
            num.J(x0, bad_map)
        with pytest.raises(ValueError, match="Structural index parameter"):
            num.J_data(x0, bad_map)

    # Ordinary numeric Param gain remains freely hot-mutable (including via generator update).
    num.p["gain"][:] = [4.0, 5.0, 6.0]
    j1 = 4.0 * np.array([4.0, 5.0, 6.0])[:, None] * np.eye(3)[q_idx]
    np.testing.assert_allclose(num.F(x0, num.p), j1 @ x0, atol=1e-14)
    np.testing.assert_allclose(num.J(x0, num.p).toarray(), j1, atol=1e-14)

    num.p.update((k, v) for k, v in [("gain", np.array([3.0, 4.0, 5.0]))])
    j_gen = 4.0 * np.array([3.0, 4.0, 5.0])[:, None] * np.eye(3)[q_idx]
    np.testing.assert_allclose(num.F(x0, num.p), j_gen @ x0, atol=1e-14)
    np.testing.assert_allclose(num.J(x0, num.p).toarray(), j_gen, atol=1e-14)

    num.p["gain"] = np.array([0.5, -1.5, 2.0])
    j2 = 4.0 * np.array([0.5, -1.5, 2.0])[:, None] * np.eye(3)[q_idx]
    np.testing.assert_allclose(num.F(x0, num.p), j2 @ x0, atol=1e-14)
    np.testing.assert_allclose(num.J(x0, num.p).toarray(), j2, atol=1e-14)

    p_gain_copy = dict(num.p)
    p_gain_copy["gain"] = np.array([2.0, 1.0, 0.5])
    j3 = 4.0 * np.array([2.0, 1.0, 0.5])[:, None] * np.eye(3)[q_idx]
    np.testing.assert_allclose(num.F(x0, p_gain_copy), j3 @ x0, atol=1e-14)
    np.testing.assert_allclose(num.J(x0, p_gain_copy).toarray(), j3, atol=1e-14)

    # Rebuilding with a new structural q in the same cache directory works cleanly.
    _, _, _, num2, _ = _build([1.0, 2.0, 0.0], [1.0, 2.0, 3.0])
    j_rebuilt = 4.0 * gain0[:, None] * np.eye(3)[[1, 2, 0]]
    np.testing.assert_allclose(num2.F(x0, num2.p), j_rebuilt @ x0, atol=1e-14)
    np.testing.assert_allclose(num2.J(x0, num2.p).toarray(), j_rebuilt, atol=1e-14)


def test_guard_cache_distinguishes_different_q_sharing_same_module(tmp_path):
    """P1-2: two models sharing one module with different q values must not collide."""
    cache_dir = str(tmp_path)
    x0 = np.array([10.0, 20.0, 30.0])
    gain0 = np.array([1.0, 2.0, 3.0])

    def _build_gain_q(q_vals):
        m = Model()
        m.x = Var("x", x0)
        m.gain = Param("gain", gain0)
        m.q = Param("q", q_vals, dtype=int)
        i = Idx("i", 3)
        m.f = LoopEqn("f", outer_index=i, body=m.x[i] + m.gain[m.q[i]], model=m)
        eqs, y = m.create_instance()
        return made_numerical(eqs, y, backend="module", directory=cache_dir, jit=False)

    num1 = _build_gain_q([2, 0, 1])
    num2 = _build_gain_q([1, 2, 0])
    num3 = _build_gain_q([2, 0, 1])

    assert num1.module is num2.module
    assert num3.F is num1.F
    assert num3.J is num1.J
    np.testing.assert_allclose(num1.F(x0, num1.p), [13.0, 21.0, 32.0])
    np.testing.assert_allclose(num2.F(x0, num2.p), [12.0, 23.0, 31.0])
    np.testing.assert_allclose(num3.F(x0, num3.p), [13.0, 21.0, 32.0])


def test_nonlinear_sin_with_integral_float_gather_jit(tmp_path):
    """sin(x[q[i]]) with float64 q routes cleanly to LoopEqnDiff while int q stays vectorized."""
    from Solverz import sin
    from Solverz.equation.eqn import LoopEqnDiff

    x0 = np.array([0.3, -0.7, 1.1])
    q_int = np.array([2, 0, 1], dtype=int)

    m_flt = Model()
    m_flt.x = Var("x", x0)
    m_flt.q = Param("q", q_int.astype(float))
    i = Idx("i", 3)
    m_flt.f = LoopEqn("f", outer_index=i, body=sin(m_flt.x[m_flt.q[i]]), model=m_flt)
    eqs, y = m_flt.create_instance()
    assert isinstance(m_flt.f.derivatives["x"], LoopEqnDiff)

    f_ref = np.sin(x0[q_int])
    j_ref = np.diag(np.cos(x0[q_int])) @ np.eye(3)[q_int]
    np.testing.assert_allclose(eqs.g(y), f_ref, atol=1e-14)
    num = made_numerical(eqs, y, backend="module", directory=str(tmp_path / "flt"), jit=True)
    np.testing.assert_allclose(num.F(x0, num.p), f_ref, atol=1e-14)
    jac = num.J(x0, num.p)
    assert jac.nnz == 3
    np.testing.assert_allclose(jac.toarray(), j_ref, atol=1e-14)

    eps = 1e-7
    j_fd = np.zeros((3, 3))
    for col in range(3):
        xp, xm = x0.copy(), x0.copy()
        xp[col] += eps
        xm[col] -= eps
        j_fd[:, col] = (num.F(xp, num.p) - num.F(xm, num.p)) / (2 * eps)
    np.testing.assert_allclose(jac.toarray(), j_fd, atol=1e-8)

    # Integer-dtype q retains the vectorized Phase J2 EqnDiff path.
    m_int = Model()
    m_int.x = Var("x", x0)
    m_int.q = Param("q", q_int, dtype=int)
    m_int.f = LoopEqn("f", outer_index=i, body=sin(m_int.x[m_int.q[i]]), model=m_int)
    eqs_i, y_i = m_int.create_instance()
    assert not isinstance(m_int.f.derivatives["x"], LoopEqnDiff)
    num_i = made_numerical(eqs_i, y_i, backend="module", directory=str(tmp_path / "int"), jit=True)
    np.testing.assert_allclose(num_i.J(x0, num_i.p).toarray(), j_ref, atol=1e-14)


@pytest.mark.parametrize("case", ["linear", "nonlinear", "sparse"])
def test_empty_nested_reduction_jit_module_loop_eqn_diff(case, tmp_path):
    from Solverz.equation.eqn import LoopEqnDiff

    m = Model()
    m.x = Var("x", np.array([1.0, -2.0, 0.5, 3.0]))
    i, j, k = Idx("i", 4), Idx("j"), Idx("k", 2)
    if case == "linear":
        inner = Sum(m.x[i], (j, 0, -1))
    elif case == "nonlinear":
        inner = Sum(m.x[i] ** 2, (j, 0, -1))
    else:
        m.A = Param("A", csc_array(np.eye(4)), dim=2, sparse=True)
        inner = Sum(m.A[i, j] * m.x[j], (j, 0, -1))
    m.f = LoopEqn("f", outer_index=i, body=Sum(inner, k), model=m)
    eqs, y = m.create_instance()
    (ed,) = m.f.derivatives.values()
    assert isinstance(ed, LoopEqnDiff)
    assert ed._nnz == 0

    num = made_numerical(eqs, y, backend="module", directory=str(tmp_path), jit=True)
    for x in (y.array, np.array([0.2, -0.4, 1.1, -0.8])):
        np.testing.assert_array_equal(num.F(x, num.p), np.zeros(4))
        jac = num.J(x, num.p)
        assert jac.shape == (4, 4)
        assert jac.nnz == 0
        np.testing.assert_array_equal(jac.toarray(), np.zeros((4, 4)))


def test_structural_guard_cache_releases_memory_on_gc(tmp_path):
    """Module-level structural guard cache holds weak refs and never pins num.p or gain."""
    import gc
    import weakref

    n_eq = 4
    table_n = 200_000
    cache_dir = str(tmp_path / "shared_mod")
    x0 = np.ones(n_eq, dtype=float)

    def _build(shift):
        m = Model()
        m.x = Var("x", x0)
        m.gain = Param("gain", np.arange(table_n, dtype=float) + shift)
        m.q = Param("q", (np.arange(table_n, dtype=int) + shift) % table_n, dtype=int)
        i = Idx("i", n_eq)
        m.f = LoopEqn("f", outer_index=i, body=m.x[i] + m.gain[m.q[i]], model=m)
        eqs, y = m.create_instance()
        return made_numerical(eqs, y, backend="module", directory=cache_dir, jit=False)

    models = [_build(s) for s in range(6)]
    mod = models[0].module
    assert all(num.module is mod for num in models)
    assert len(mod._sz_structural_guards) == 6

    # Warm hit with identical structural q shares guarded callables without growing cache,
    # and deleting models[0] frees models[0].p while keeping the shared guard entry alive.
    num_dup = _build(0)
    assert num_dup.module is mod
    assert num_dup.F is models[0].F
    assert num_dup.J is models[0].J
    assert len(mod._sz_structural_guards) == 6

    p0_ref = weakref.ref(models[0].p)
    entry0_ref = weakref.ref(models[0]._structural_guard_entry)
    models[0] = None
    gc.collect()
    assert p0_ref() is None
    assert entry0_ref() is not None
    assert len(mod._sz_structural_guards) == 6

    all_models = models[1:] + [num_dup]
    num_refs = [weakref.ref(m_) for m_ in all_models]
    p_refs = [weakref.ref(m_.p) for m_ in all_models]
    entry_refs = [weakref.ref(m_._structural_guard_entry) for m_ in all_models]
    fn_refs = [weakref.ref(m_.F) for m_ in all_models]

    del all_models, models, num_dup
    gc.collect()

    assert len(mod._sz_structural_guards) == 0
    assert all(r() is None for r in num_refs)
    assert all(r() is None for r in p_refs)
    assert all(r() is None for r in entry_refs)
    assert all(r() is None for r in fn_refs)


def test_stale_eqs_reuse_after_view_mutation_rejected(tmp_path):
    """Mutating a structural Param via a pre-existing view invalidates stale eqs reuse."""
    x0 = np.array([1.0, 2.0, 3.0])
    gain0 = np.array([1.0, 2.0, 3.0])
    q0 = np.array([0.0, 1.0, 2.0])

    m = Model()
    m.x = Var("x", x0)
    m.gain = Param("gain", gain0)
    m.q = Param("q", q0)
    q_view = m.q.v.view()
    i, j, k = Idx("i", 3), Idx("j", 2), Idx("k", 2)
    m.f = LoopEqn(
        "f",
        outer_index=i,
        body=m.gain[i] * Sum(Sum(m.x[m.q[i]], j), k),
        model=m,
    )
    eqs, y = m.create_instance()

    c1 = str(tmp_path / "c1")
    c2 = str(tmp_path / "c2")
    num1 = made_numerical(eqs, y, backend="module", directory=c1, jit=True)
    j1_ref = np.diag(4.0 * gain0)
    np.testing.assert_allclose(num1.F(x0, num1.p), 4.0 * gain0 * x0[[0, 1, 2]])
    np.testing.assert_allclose(num1.J(x0, num1.p).toarray(), j1_ref)

    # Mutate backing buffer through pre-captured view.
    q_view[:] = [1.0, 2.0, 0.0]

    # num1 remains isolated on its detached read-only snapshot.
    np.testing.assert_allclose(num1.F(x0, num1.p), 4.0 * gain0 * x0[[0, 1, 2]])
    np.testing.assert_allclose(num1.J(x0, num1.p).toarray(), j1_ref)

    # Reusing the stale eqs must fail on warm cache, cold cache, and direct FormJac.
    with pytest.raises(ValueError, match="Structural index parameter"):
        made_numerical(eqs, y, backend="module", directory=c1, jit=True)
    with pytest.raises(ValueError, match="Structural index parameter"):
        made_numerical(eqs, y, backend="module", directory=c2, jit=True)
    with pytest.raises(ValueError, match="Structural index parameter"):
        eqs.FormJac(y)

    # Re-instantiating from m picks up the mutated q and matches finite differences.
    eqs2, y2 = m.create_instance()
    num2 = made_numerical(eqs2, y2, backend="module", directory=c1, jit=True)
    q_new = np.array([1, 2, 0], dtype=int)
    f2_ref = 4.0 * gain0 * x0[q_new]
    j2_ref = np.diag(4.0 * gain0) @ np.eye(3)[q_new]
    np.testing.assert_allclose(num2.F(x0, num2.p), f2_ref, atol=1e-13)
    jac2 = num2.J(x0, num2.p).toarray()
    np.testing.assert_allclose(jac2, j2_ref, atol=1e-13)

    eps = 1e-7
    j_fd = np.zeros((3, 3))
    for col in range(3):
        xp, xm = x0.copy(), x0.copy()
        xp[col] += eps
        xm[col] -= eps
        j_fd[:, col] = (num2.F(xp, num2.p) - num2.F(xm, num2.p)) / (2 * eps)
    np.testing.assert_allclose(jac2, j_fd, atol=1e-8)

    # Mutating q to an out-of-bounds value is caught on re-instantiation.
    q_view[:] = [0.0, 1.0, 9.0]
    with pytest.raises(IndexError, match="outside axis"):
        m.create_instance()


def test_large_nonlinear_gather_domain_avoids_false_rejection():
    """Large (>4096) nonlinear index expressions must not falsely reject unreachable gaps."""
    n = 65  # 65 * 65 = 4225 > 4096
    i = Idx("i", 1)
    j = Idx("j", n)
    k = Idx("k", n)

    # 67 is prime > 64 and not a perfect square, so neither j*k nor (j-k)**2 reaches 67.
    q_gap = np.zeros(4097, dtype=int)
    q_gap[67] = -1

    for expr_kind in ("prod", "sqdiff"):
        m = Model()
        m.x = Var("x", np.array([2.5]))
        m.q = Param("q", q_gap.copy(), dtype=int)
        idx_expr = j * k if expr_kind == "prod" else (j - k) ** 2
        m.f = LoopEqn("f", outer_index=i, body=Sum(Sum(m.x[m.q[idx_expr]], j), k), model=m)
        eqs, y = m.create_instance()
        np.testing.assert_allclose(eqs.g(y), [4225 * 2.5], atol=1e-12)

    # Reachable hits — both corner-neighbor (q[1]=-1) and interior (q[4]=-1) — must raise IndexError.
    for bad_slot in (1, 4):
        q_hit = np.zeros(4097, dtype=int)
        q_hit[bad_slot] = -1
        for expr_kind in ("prod", "sqdiff"):
            m = Model()
            m.x = Var("x", np.array([2.5, -1.0]))
            m.q = Param("q", q_hit.copy(), dtype=int)
            idx_expr = j * k if expr_kind == "prod" else (j - k) ** 2
            with pytest.raises(IndexError, match="outside axis"):
                LoopEqn("f", outer_index=i, body=Sum(Sum(m.x[m.q[idx_expr]], j), k), model=m)

    # Chunked vectorized reachability (> 65536 combinations): 300*300 = 90_000.
    # 89989 is prime > 299, unreachable by j * k for j, k in 0..299.
    j300, k300 = Idx("j", 300), Idx("k", 300)
    q_chunk_ok = np.zeros(300 * 300, dtype=int)
    q_chunk_ok[89989] = -1
    m_chunk_ok = Model()
    m_chunk_ok.x = Var("x", np.array([2.5]))
    m_chunk_ok.q = Param("q", q_chunk_ok, dtype=int)
    LoopEqn("f", outer_index=i, body=Sum(Sum(m_chunk_ok.x[m_chunk_ok.q[j300 * k300]], j300), k300), model=m_chunk_ok)

    q_chunk_bad = np.zeros(300 * 300, dtype=int)
    q_chunk_bad[4] = -1
    m_chunk_bad = Model()
    m_chunk_bad.x = Var("x", np.array([2.5]))
    m_chunk_bad.q = Param("q", q_chunk_bad, dtype=int)
    with pytest.raises(IndexError, match="outside axis"):
        LoopEqn("f", outer_index=i, body=Sum(Sum(m_chunk_bad.x[m_chunk_bad.q[j300 * k300]], j300), k300), model=m_chunk_bad)

    # Oversized domain (> 1_000_000 combinations): valid q stays O(len(q)) fast path,
    # while invalid interval entries conservatively raise IndexError.
    j_big, k_big = Idx("j", 1001), Idx("k", 1001)
    q_big = np.zeros(1001 * 1001, dtype=int)
    m_big_ok = Model()
    m_big_ok.x = Var("x", np.array([2.5]))
    m_big_ok.q = Param("q", q_big, dtype=int)
    LoopEqn("f", outer_index=i, body=Sum(Sum(m_big_ok.x[m_big_ok.q[j_big * k_big]], j_big), k_big), model=m_big_ok)

    q_big_bad = q_big.copy()
    q_big_bad[4] = -1
    m_big_bad = Model()
    m_big_bad.x = Var("x", np.array([2.5]))
    m_big_bad.q = Param("q", q_big_bad, dtype=int)
    with pytest.raises(IndexError, match="outside axis"):
        LoopEqn("f", outer_index=i, body=Sum(Sum(m_big_bad.x[m_big_bad.q[j_big * k_big]], j_big), k_big), model=m_big_bad)

    # Genuine gather overflow (4096 >= 4000 attained at j=64, k=64) still raises IndexError.
    m_short = Model()
    m_short.x = Var("x", np.array([2.5, -1.0]))
    m_short.q = Param("q", np.zeros(4000, dtype=int), dtype=int)
    with pytest.raises(IndexError, match="outside axis"):
        LoopEqn("f", outer_index=i, body=Sum(Sum(m_short.x[m_short.q[j * k]], j), k), model=m_short)

    # Disjoint-axis gather sum with interior OOB peak (not at corners) still raises IndexError.
    m_disjoint = Model()
    m_disjoint.x = Var("x", np.ones(40))
    a_arr = np.zeros(n, dtype=int)
    a_arr[32] = 50
    m_disjoint.a = Param("a", a_arr, dtype=int)
    m_disjoint.b = Param("b", np.zeros(n, dtype=int), dtype=int)
    with pytest.raises(IndexError, match="outside axis"):
        LoopEqn("f", outer_index=i, body=Sum(Sum(m_disjoint.x[m_disjoint.a[j] + m_disjoint.b[k]], j), k), model=m_disjoint)

    # Small domain (<= 4096) exact evaluation distinguishes reachable vs unreachable entries.
    j2, k2 = Idx("j", 2), Idx("k", 2)
    m_ok = Model()
    m_ok.x = Var("x", np.array([1.0, 2.0]))
    m_ok.q = Param("q", np.array([0, 1, -1, 0], dtype=int), dtype=int)
    m_ok.f = LoopEqn("f", outer_index=i, body=Sum(Sum(m_ok.x[m_ok.q[j2 * k2]], j2), k2), model=m_ok)
    eqs_ok, y_ok = m_ok.create_instance()
    np.testing.assert_allclose(eqs_ok.g(y_ok), [5.0])

    m_bad = Model()
    m_bad.x = Var("x", np.array([1.0, 2.0]))
    m_bad.q = Param("q", np.array([0, -1, 0, 0], dtype=int), dtype=int)
    with pytest.raises(IndexError, match="outside axis"):
        LoopEqn("f", outer_index=i, body=Sum(Sum(m_bad.x[m_bad.q[j2 * k2]], j2), k2), model=m_bad)


def test_multiple_instances_shared_model_isolated_derivatives_and_restore(tmp_path):
    """Creating instance B after mutating q must not corrupt instance A's LoopEqnDiff."""
    x0 = np.array([1.0, 2.0, 3.0])
    gain0 = np.array([1.0, 2.0, 3.0])

    m = Model()
    m.x = Var("x", x0)
    m.gain = Param("gain", gain0)
    m.q = Param("q", np.array([2.0, 0.0, 1.0]))
    q_view = m.q.v.view()
    i, j, k = Idx("i", 3), Idx("j", 2), Idx("k", 2)
    m.f = LoopEqn(
        "f",
        outer_index=i,
        body=m.gain[i] * Sum(Sum(m.x[m.q[i]], j), k),
        model=m,
    )

    eqs_a, y_a = m.create_instance()
    q_view[:] = [1.0, 2.0, 0.0]
    eqs_b, y_b = m.create_instance()

    shared_dir = str(tmp_path / "shared")
    cold_dir = str(tmp_path / "cold")
    num_b = made_numerical(eqs_b, y_b, backend="module", directory=shared_dir, jit=True)
    q_b = np.array([1, 2, 0], dtype=int)
    np.testing.assert_allclose(num_b.F(x0, num_b.p), 4.0 * gain0 * x0[q_b], atol=1e-13)
    np.testing.assert_allclose(
        num_b.J(x0, num_b.p).toarray(), np.diag(4.0 * gain0) @ np.eye(3)[q_b], atol=1e-13
    )

    # Restore q back to [2, 0, 1]; A must still have its own [2, 0, 1] LoopEqnDiff.
    q_view[:] = [2.0, 0.0, 1.0]
    q_a = np.array([2, 0, 1], dtype=int)
    f_a_ref = 4.0 * gain0 * x0[q_a]
    j_a_ref = np.diag(4.0 * gain0) @ np.eye(3)[q_a]

    for cache_dir in (cold_dir, shared_dir, shared_dir):
        num_a = made_numerical(eqs_a, y_a, backend="module", directory=cache_dir, jit=True)
        np.testing.assert_allclose(num_a.F(x0, num_a.p), f_a_ref, atol=1e-13)
        jac_a = num_a.J(x0, num_a.p).toarray()
        np.testing.assert_allclose(jac_a, j_a_ref, atol=1e-13)
        eps = 1e-7
        j_fd = np.zeros((3, 3))
        for col in range(3):
            xp, xm = x0.copy(), x0.copy()
            xp[col] += eps
            xm[col] -= eps
            j_fd[:, col] = (num_a.F(xp, num_a.p) - num_a.F(xm, num_a.p)) / (2 * eps)
        np.testing.assert_allclose(jac_a, j_fd, atol=1e-8)

    # B is now stale while q is [2, 0, 1]; num_b remains isolated on its snapshot.
    with pytest.raises(ValueError, match="Structural index parameter"):
        made_numerical(eqs_b, y_b, backend="module", directory=shared_dir, jit=True)
    np.testing.assert_allclose(
        num_b.J(x0, num_b.p).toarray(), np.diag(4.0 * gain0) @ np.eye(3)[q_b], atol=1e-13
    )

    # Even if someone manually re-derives A.EQNs["f"] under mutated q and then restores q,
    # the per-derivative digest check catches the mismatch.
    q_view[:] = [1.0, 2.0, 0.0]
    eqs_a.EQNs["f"].derive_derivative()
    q_view[:] = [2.0, 0.0, 1.0]
    with pytest.raises(ValueError, match="Structural index parameter"):
        made_numerical(eqs_a, y_a, backend="module", directory=cold_dir, jit=True)


def test_structural_digest_single_scan_per_build(tmp_path, monkeypatch):
    """made_numerical scans structural index Params at most once on cold and warm builds."""
    import Solverz.num_api.num_eqn as num_eqn_mod

    m = Model()
    m.x = Var("x", np.array([1.0, 2.0, 3.0]))
    m.gain = Param("gain", np.array([10.0, 20.0, 30.0]))
    m.q = Param("q", np.array([2, 0, 1], dtype=int), dtype=int)
    i = Idx("i", 3)
    m.f = LoopEqn("f", outer_index=i, body=m.x[i] + m.gain[m.q[i]], model=m)
    eqs, y = m.create_instance()

    calls = [0]
    orig_digest = num_eqn_mod._structural_value_digest

    def _counting_digest(val):
        calls[0] += 1
        return orig_digest(val)

    monkeypatch.setattr(num_eqn_mod, "_structural_value_digest", _counting_digest)

    cache_dir = str(tmp_path / "single_scan")
    made_numerical(eqs, y, backend="module", directory=cache_dir, jit=False)
    assert calls[0] == 1

    calls[0] = 0
    made_numerical(eqs, y, backend="module", directory=cache_dir, jit=False)
    assert calls[0] == 1


def test_kronecker_delta_boundary_guards_allow_guarded_shifts_and_reject_unguarded(tmp_path):
    """KroneckerDelta boundary guards narrow sibling read domains while keeping OOB reads rejected."""
    from sympy.functions.special.tensor_functions import KroneckerDelta
    from Solverz.equation.loop_eqn import LoopOde

    n = 4
    x0 = np.array([2.0, 3.0, 5.0, 7.0])
    i = Idx("i", n)

    # Guarded lower shift (1 - KD(i, 0)) * x[i - 1] in LoopOde
    m_lo = Model()
    m_lo.x = Var("x", x0)
    m_lo.e = LoopOde(
        "e",
        outer_index=i,
        body=(1 - KroneckerDelta(i, 0)) * m_lo.x[i - 1],
        diff_var=m_lo.x,
        model=m_lo,
    )
    eqs_lo, y_lo = m_lo.create_instance()
    num_lo = made_numerical(eqs_lo, y_lo, backend="module", directory=str(tmp_path / "lo"), jit=True)
    np.testing.assert_allclose(num_lo.F(0.0, x0, num_lo.p), [0.0, 2.0, 3.0, 5.0])
    np.testing.assert_allclose(
        num_lo.J(0.0, x0, num_lo.p).toarray(),
        [[0, 0, 0, 0], [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]],
    )

    # Guarded upper shift (1 - KD(i, n - 1)) * x[i + 1] and both-end guard pass
    # check_loop_reads during LoopEqn construction and derive_derivative().
    m_hi = Model()
    m_hi.x = Var("x", x0)
    m_hi.f = LoopEqn(
        "f",
        outer_index=i,
        body=(1 - KroneckerDelta(i, n - 1)) * m_hi.x[i + 1],
        model=m_hi,
    )
    m_hi.f.derive_derivative()

    m_both = Model()
    m_both.x = Var("x", x0)
    m_both.f = LoopEqn(
        "f",
        outer_index=i,
        body=(1 - KroneckerDelta(i, 0)) * (1 - KroneckerDelta(i, n - 1)) * (m_both.x[i - 1] + m_both.x[i + 1]),
        model=m_both,
    )
    m_both.f.derive_derivative()

    # Single-point equality guard KD(i, 1) * x[i - 1] evaluates cleanly end-to-end.
    m_eq = Model()
    m_eq.x = Var("x", x0)
    m_eq.f = LoopEqn(
        "f",
        outer_index=i,
        body=KroneckerDelta(i, 1) * m_eq.x[i - 1],
        model=m_eq,
    )
    eqs_eq, y_eq = m_eq.create_instance()
    np.testing.assert_allclose(eqs_eq.g(y_eq), [0.0, 2.0, 0.0, 0.0])

    # Unguarded, insufficiently guarded, wrong-side guarded, and active bad gather stay rejected.
    for bad_body in (
        lambda m: m.x[i - 1],
        lambda m: (1 - KroneckerDelta(i, 0)) * m.x[i - 2],
        lambda m: KroneckerDelta(i, 0) * m.x[i - 1],
        lambda m: (1 - KroneckerDelta(i, 0)) * m.x[m.q[i]],
    ):
        m_bad = Model()
        m_bad.x = Var("x", x0)
        m_bad.q = Param("q", np.array([0, -1, 2, 3], dtype=int), dtype=int)
        with pytest.raises(IndexError, match="outside axis"):
            LoopEqn("f", outer_index=i, body=bad_body(m_bad), model=m_bad)


def test_chunked_reachability_converts_gather_once(monkeypatch):
    """Chunked vectorized reachability converts each gather Param at most once across chunks."""
    import sympy as sp
    import Solverz.equation.reduce as reduce_mod

    n = 300  # 90_000 combinations -> multiple chunks at chunk_target=65536
    j, k = Idx("j", n), Idx("k", n)
    q_arr = np.zeros(n * n, dtype=float)
    q_arr[89989] = -1.0  # prime > 299, unreachable by j * k
    m = Model()
    m.q = Param("q", q_arr)

    calls = [0]
    orig = reduce_mod._as_int_gather

    def _counting_gather(v):
        calls[0] += 1
        return orig(v)

    monkeypatch.setattr(reduce_mod, "_as_int_gather", _counting_gather)
    ok = reduce_mod._check_exact_reachable_bounds(
        sp.IndexedBase("q")[j * k],
        {"j": (1, 0, n), "k": (2, 0, n)},
        {"q": m.q},
        extent=2,
    )
    assert ok is True
    assert calls[0] == 1
