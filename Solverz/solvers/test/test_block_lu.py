"""Tests for ``Solverz.solvers.block_lu.BlockTriangularSolver`` and ``nr_method`` hook."""
import warnings

import numpy as np
import pytest
import scipy.sparse as sps

from Solverz import Opt, nr_method
from Solverz.num_api.num_eqn import nAE
from Solverz.solvers.block_lu import BlockTriangularSolver
from Solverz.solvers.klu_backend import KLU_AVAILABLE

_BACKENDS = [
    "superlu",
    pytest.param("klu", marks=pytest.mark.skipif(not KLU_AVAILABLE, reason="libklu not available")),
]


def _build_block_lower(n2=40, n3=20, seed=0, *, is_complex=False, zero_w32=False):
    """Build a permuted block-lower-triangular sparse system where the ``n2``
    constant rows decouple cleanly from the ``n3`` varying rows."""
    rng = np.random.default_rng(seed)
    n = n2 + n3
    W22 = (sps.random(n2, n2, density=0.15, format="csc", random_state=rng) + sps.eye(n2) * 5.0).tocsc()
    W32 = (
        sps.csc_array((n3, n2))
        if zero_w32
        else sps.random(n3, n2, density=0.1, format="csc", random_state=rng).tocsc()
    )
    W33 = (sps.random(n3, n3, density=0.2, format="csc", random_state=rng) + sps.eye(n3) * 5.0).tocsc()
    if is_complex:
        W22 = W22.astype(np.complex128)
        W22.data += 1j * rng.uniform(0.2, 1.0, W22.nnz)
        W32 = W32.astype(np.complex128)
        if W32.nnz:
            W32.data += 1j * rng.uniform(0.2, 1.0, W32.nnz)
        W33 = W33.astype(np.complex128)
        W33.data += 1j * rng.uniform(0.2, 1.0, W33.nnz)
    zero = sps.csc_array((n2, n3), dtype=W22.dtype)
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


def _make_solvers_all_modes(A, const_mask, backend):
    n = A.shape[0]
    solvers = {
        "full": BlockTriangularSolver(A, const_row_mask=const_mask, backend=backend, min_split=n + 1),
        "const": BlockTriangularSolver(A, const_row_mask=np.ones(n, dtype=bool), backend=backend),
        "block": BlockTriangularSolver(A, const_row_mask=const_mask, backend=backend, min_split=16),
    }
    for mode, solver in solvers.items():
        assert solver.mode == mode
    return solvers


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


@pytest.mark.parametrize("backend", _BACKENDS)
def test_complex_block_modes_update_and_nr_method(backend):
    """Complex matrices preserve complex dtype across full/const/block modes,
    updates, and ``nr_method`` without truncation or ComplexWarning."""
    A, const_mask, P, Q, W22, W32, W33, rng = _build_block_lower(36, 20, seed=10, is_complex=True)
    n = A.shape[0]
    b_complex = rng.standard_normal(n) + 1j * rng.standard_normal(n)
    b_real = rng.standard_normal(n)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        solvers = _make_solvers_all_modes(A, const_mask, backend)
        for rhs in (b_complex, b_real):
            xs = {mode: s.solve(rhs) for mode, s in solvers.items()}
            for mode, x in xs.items():
                assert x.shape == (n,)
                assert x.dtype == np.complex128
                assert np.linalg.norm(A @ x - rhs, np.inf) < 1e-10
                assert np.allclose(x, xs["full"], atol=1e-10)

        # Complex update preserves lu22 and solves updated A_new accurately
        lu22_orig = solvers["block"].lu22
        W32_new = W32.copy()
        W32_new.data *= 1.2 - 0.3j
        W33_new = W33.copy()
        W33_new.data *= rng.uniform(0.7, 1.3, W33.nnz) + 1j * rng.uniform(-0.3, 0.3, W33.nnz)
        A_new = (
            P @ sps.bmat([[W22, sps.csc_array((36, 20), dtype=np.complex128)], [W32_new, W33_new]], format="csc") @ Q
        ).tocsc()
        assert solvers["block"].update(A_new) == 1
        assert solvers["block"].lu22 is lu22_orig
        x_new = solvers["block"].solve(b_complex)
        assert x_new.dtype == np.complex128
        assert np.linalg.norm(A_new @ x_new - b_complex, np.inf) < 1e-10

        # Public nr_method hook on complex linear system with default min_split=32
        ae_ref = nAE(lambda y, p: A @ y - b_complex, lambda y, p: A, {})
        ae_blk = nAE(lambda y, p: A @ y - b_complex, lambda y, p: A, {})
        ae_blk.constant_jac_rows = const_mask
        y0 = np.zeros(n, dtype=np.complex128)
        sol_ref = nr_method(ae_ref, y0.copy(), Opt(linsolver=backend, ite_tol=1e-10, max_it=3))
        sol_blk = nr_method(ae_blk, y0.copy(), Opt(linsolver=backend, ite_tol=1e-10, max_it=3))
        assert sol_ref.stats.succeed and sol_blk.stats.succeed
        assert sol_blk.stats.nstep == 1
        assert np.linalg.norm(A @ sol_blk.y - b_complex, np.inf) < 1e-10
        assert np.allclose(sol_blk.y, sol_ref.y, atol=1e-10)

    # Real matrix rejects complex RHS consistently across full/const/block modes
    A_real, mask_real, *_ = _build_block_lower(36, 20, seed=11, is_complex=False)
    for solver in _make_solvers_all_modes(A_real, mask_real, backend).values():
        with pytest.raises(TypeError):
            solver.solve(b_complex)


@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize("is_complex", [False, True], ids=["real", "complex"])
@pytest.mark.parametrize("zero_w32", [False, True], ids=["coupled", "decoupled"])
def test_multi_rhs_modes_and_layouts(backend, is_complex, zero_w32):
    """1D and 2D RHS (C/F order, single/zero columns, strided views) agree across
    full, const, and block modes and match raw residuals on ``A, B``."""
    A, const_mask, *_, rng = _build_block_lower(
        36, 20, seed=20 + int(is_complex), is_complex=is_complex, zero_w32=zero_w32
    )
    n = A.shape[0]
    expected_dtype = np.complex128 if is_complex else np.float64

    def _rand(shape):
        arr = rng.standard_normal(shape)
        return arr + 1j * rng.standard_normal(shape) if is_complex else arr

    B_c = np.ascontiguousarray(_rand((n, 3)))
    B_f = np.asfortranarray(B_c)
    B_1 = np.ascontiguousarray(_rand((n, 1)))
    B_slice = _rand((n, 6))[:, ::2]
    B_0c = np.empty((n, 0), dtype=expected_dtype, order="C")
    B_0f = np.empty((n, 0), dtype=expected_dtype, order="F")
    rhs_cases = [_rand((n,)), B_c, B_f, B_1, B_slice, B_0c, B_0f]
    if is_complex:
        rhs_cases.extend([
            np.ascontiguousarray(rng.standard_normal((n, 3))),
            np.empty((n, 0), dtype=np.float64),
        ])

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        solvers = _make_solvers_all_modes(A, const_mask, backend)
        tol = 1e-11 if backend == "superlu" else 1e-8
        for B in rhs_cases:
            xs = {mode: s.solve(B) for mode, s in solvers.items()}
            for x in xs.values():
                assert x.shape == B.shape
                assert x.dtype == expected_dtype
                if x.size:
                    assert np.linalg.norm(A @ x - B, np.inf) < tol
                    assert np.allclose(x, xs["full"], atol=tol)

    # Invalid RHS shapes raise ValueError consistently across all three modes
    for bad_rhs in (np.array(1.0), np.zeros(n - 1), np.zeros((n + 1, 2)), np.zeros((n, 2, 2))):
        for solver in solvers.values():
            with pytest.raises(ValueError):
                solver.solve(bad_rhs)
