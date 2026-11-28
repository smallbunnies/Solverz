"""Tests for ``Solverz.solvers.block_lu.BlockTriangularSolver`` and ``nr_method`` hook."""
import numpy as np
import pytest
import scipy.sparse as sps

from Solverz import Opt, nr_method
from Solverz.num_api.num_eqn import nAE
from Solverz.solvers.block_lu import BlockTriangularSolver


def _build_block_lower(n2=40, n3=20, seed=0):
    """Build a permuted block-lower-triangular sparse system where the ``n2``
    constant rows decouple cleanly from the ``n3`` varying rows."""
    rng = np.random.default_rng(seed)
    n = n2 + n3
    W22 = (sps.random(n2, n2, density=0.15, format="csc", random_state=rng) + sps.eye(n2) * 5.0).tocsc()
    W32 = sps.random(n3, n2, density=0.1, format="csc", random_state=rng).tocsc()
    W33 = (sps.random(n3, n3, density=0.2, format="csc", random_state=rng) + sps.eye(n3) * 5.0).tocsc()
    zero = sps.csc_array((n2, n3))
    A_blk = sps.bmat([[W22, zero], [W32, W33]], format="csc")
    # Scramble row and column order to verify automatic SCC discovery
    pr = rng.permutation(n)
    pc = rng.permutation(n)
    P = sps.csc_array((np.ones(n), (pr, np.arange(n))), shape=(n, n))
    Q = sps.csc_array((np.ones(n), (np.arange(n), pc)), shape=(n, n))
    A = (P @ A_blk @ Q).tocsc()
    const_mask = np.zeros(n, dtype=bool)
    const_mask[pr[:n2]] = True
    return A, const_mask, P, Q, W22, W32, W33, rng


def test_block_mode_discovers_partition_and_updates_only_w33():
    A, const_mask, P, Q, W22, W32, W33, rng = _build_block_lower(40, 20, seed=1)
    bts = BlockTriangularSolver(A, const_row_mask=const_mask, min_split=16)
    assert bts.mode == "block"
    assert bts.n_const_rows == 40
    lu22_orig = bts.lu22

    b = rng.standard_normal(60)
    x = bts.solve(b)
    assert np.allclose(A @ x, b, atol=1e-10)

    # Modify W32 and W33 values on the exact same pattern; W22 stays untouched
    W32_new = W32.copy()
    W32_new.data *= 1.3
    W33_new = W33.copy()
    W33_new.data *= rng.uniform(0.7, 1.4, size=W33.nnz)
    A_new = (P @ sps.bmat([[W22, sps.csc_array((40, 20))], [W32_new, W33_new]], format="csc") @ Q).tocsc()

    n_lu = bts.update(A_new)
    assert n_lu == 1
    assert bts.lu22 is lu22_orig
    x2 = bts.solve(b)
    assert np.allclose(A_new @ x2, b, atol=1e-10)


def test_const_mode_performs_zero_updates():
    rng = np.random.default_rng(2)
    A = (sps.random(50, 50, density=0.1, format="csc", random_state=rng) + sps.eye(50) * 6.0).tocsc()
    bts = BlockTriangularSolver(A, tier1_row_mask=np.ones(50, dtype=bool))
    assert bts.mode == "const"
    assert bts.n_const_rows == 50
    assert bts.update(A) == 0
    b = rng.standard_normal(50)
    assert np.allclose(A @ bts.solve(b), b, atol=1e-10)


def test_full_mode_fallback_when_coupled_or_small():
    rng = np.random.default_rng(3)
    # Strongly connected matrix -> no decoupled constant block
    A = (sps.random(60, 60, density=0.25, format="csc", random_state=rng) + sps.eye(60) * 6.0).tocsc()
    mask = np.zeros(60, dtype=bool)
    mask[:35] = True
    bts = BlockTriangularSolver(A, const_row_mask=mask, min_split=16)
    assert bts.mode == "full"
    b = rng.standard_normal(60)
    assert np.allclose(A @ bts.solve(b), b, atol=1e-10)
    assert bts.update(A) == 1


def test_pattern_change_degrades_safely_to_full():
    A, const_mask, _, _, _, _, _, rng = _build_block_lower(40, 20, seed=4)
    bts = BlockTriangularSolver(A, const_row_mask=const_mask, min_split=16)
    assert bts.mode == "block"
    # Pick a guaranteed structural zero entry so the sparsity pattern actually changes
    r_z, c_z = int(bts.R2[0]), int(bts.C3[0])
    assert A[r_z, c_z] == 0.0
    A_diff = (A + sps.csc_array(([0.123], ([r_z], [c_z])), shape=A.shape)).tocsc()
    assert bts.update(A_diff) == 1
    assert bts.mode == "full"
    b = rng.standard_normal(60)
    assert np.allclose(A_diff @ bts.solve(b), b, atol=1e-10)


def test_nr_method_constant_jac_rows_hook():
    """Newton-Raphson with ``eqn.constant_jac_rows`` matches standard NR and
    skips re-factorizing constant rows (including 0 extra LUs for linear systems)."""
    rng = np.random.default_rng(5)
    n2, n3 = 36, 12
    n = n2 + n3
    W22 = (sps.random(n2, n2, density=0.15, format="csc", random_state=rng) + sps.eye(n2) * 5.0).tocsc()
    W32 = sps.random(n3, n2, density=0.1, format="csc", random_state=rng).tocsc()
    rhs2 = rng.standard_normal(n2)
    rhs3 = rng.standard_normal(n3)

    def F(y, p):
        y2, y3 = y[:n2], y[n2:]
        return np.concatenate([W22 @ y2 - rhs2, W32 @ y2 + 3.0 * y3 + 0.5 * y3 ** 3 - rhs3])

    def J(y, p):
        y3 = y[n2:]
        W33 = sps.diags(3.0 + 1.5 * y3 ** 2, format="csc")
        return sps.bmat([[W22, sps.csc_array((n2, n3))], [W32, W33]], format="csc")

    ae_ref = nAE(F, J, {})
    ae_blk = nAE(F, J, {})
    mask = np.zeros(n, dtype=bool)
    mask[:n2] = True
    ae_blk.constant_jac_rows = mask

    y0 = np.zeros(n)
    sol_ref = nr_method(ae_ref, y0.copy(), Opt(ite_tol=1e-10))
    sol_blk = nr_method(ae_blk, y0.copy(), Opt(ite_tol=1e-10))
    assert sol_ref.stats.succeed and sol_blk.stats.succeed
    assert np.allclose(sol_blk.y, sol_ref.y, atol=1e-10)

    # All-constant linear system: only 1 factorization across iterations
    A_lin = (sps.random(40, 40, density=0.1, format="csc", random_state=rng) + sps.eye(40) * 5.0).tocsc()
    b_lin = rng.standard_normal(40)
    ae_lin = nAE(lambda y, p: A_lin @ y - b_lin, lambda y, p: A_lin, {})
    ae_lin.constant_jac_rows = np.ones(40, dtype=bool)
    sol_lin = nr_method(ae_lin, np.zeros(40), Opt(ite_tol=1e-10))
    assert sol_lin.stats.succeed and sol_lin.stats.ndecomp == 1
    assert np.allclose(A_lin @ sol_lin.y, b_lin, atol=1e-9)
