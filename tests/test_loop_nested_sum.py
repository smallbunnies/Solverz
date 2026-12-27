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
