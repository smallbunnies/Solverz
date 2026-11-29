"""Tests for the optional SuiteSparse KLU backend.

Skipped entirely when libklu is not installed, so the default scipy-only
install is unaffected.
"""
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu
import pytest

from Solverz.solvers.klu_backend import (
    KLU_AVAILABLE,
    KLU_Z_AVAILABLE,
    klu_decomposition,
    klu_z_decomposition,
    KLUCache,
)
from Solverz.solvers.laesolver import (
    lu_decomposition, sp_decomposition, solve as lae_solve,
    set_linsolver, get_linsolver, linsolver, resolve_backend,
)

pytestmark = pytest.mark.skipif(not KLU_AVAILABLE, reason="libklu not installed")


def _spd_like(n, seed):
    rng = np.random.default_rng(seed)
    return (sp.random(n, n, density=0.05, format="csc", random_state=rng)
            + sp.eye(n) * 5).tocsc(), rng


def test_klu_matches_superlu():
    A, rng = _spd_like(400, 0)
    b = rng.standard_normal(A.shape[0])
    x_klu = klu_decomposition(A).solve(b)
    x_su = splu(A).solve(b)
    assert np.allclose(x_klu, x_su, atol=1e-10)


def test_symbolic_reuse_same_pattern():
    A, rng = _spd_like(300, 1)
    d1 = klu_decomposition(A)
    A2 = A.copy()
    A2.data *= rng.uniform(0.5, 1.5, size=A.data.shape)  # same pattern, new values
    d2 = klu_decomposition(A2, symbolic=d1.symbolic)
    assert d2.symbolic is d1.symbolic                    # ordering reused, not recomputed
    b = rng.standard_normal(A.shape[0])
    assert np.allclose(d2.solve(b), splu(A2).solve(b), atol=1e-10)


def test_lu_decomposition_dispatch_and_cache():
    A, rng = _spd_like(250, 2)
    b = rng.standard_normal(A.shape[0])
    cache = KLUCache()
    x_klu = lu_decomposition(A, backend="klu", cache=cache).solve(b)
    x_su = lu_decomposition(A, backend="superlu").solve(b)
    assert cache.symbolic is not None
    assert np.allclose(x_klu, x_su, atol=1e-10)
    # second call on a fresh same-pattern matrix reuses the cached symbolic
    A2 = A.copy(); A2.data *= 1.1
    sym0 = cache.symbolic
    lu_decomposition(A2, backend="klu", cache=cache)
    assert cache.symbolic is sym0


def test_complex_falls_back_to_superlu():
    A, rng = _spd_like(120, 3)
    Ac = A.astype(complex)
    Ac.data += 1j * 0.1
    b = rng.standard_normal(A.shape[0]).astype(complex)
    # backend='klu' on a complex matrix must not raise; it routes to scipy
    x = lu_decomposition(Ac, backend="klu").solve(b)
    assert np.allclose(Ac @ x, b, atol=1e-9)


def test_global_selection_and_context_manager():
    prev = get_linsolver()
    try:
        set_linsolver("superlu")
        assert get_linsolver() == "superlu"
        assert resolve_backend(None) == "superlu"
        with linsolver("klu"):                       # scoped override
            assert resolve_backend(None) == "klu"
        assert resolve_backend(None) == "superlu"    # restored after the block
        assert resolve_backend("klu") == "klu"       # explicit arg wins over global

        A, rng = _spd_like(150, 7)
        assert isinstance(lu_decomposition(A), sp_decomposition)   # global superlu
        with linsolver("klu"):
            assert isinstance(lu_decomposition(A), klu_decomposition)
    finally:
        set_linsolver(prev)


# --------------------------------------------------------------------------- #
# maximum-product row matching before the KLU analysis
# --------------------------------------------------------------------------- #
def _empty_diagonal_case(n, seed):
    """A diagonally dominant matrix with its rows scrambled, so the structural
    diagonal is empty, as for a LoopEqn Jacobian."""
    rng = np.random.default_rng(seed)
    B = (sp.random(n, n, density=0.03, format="csc", random_state=rng) + sp.eye(n) * 8).tocsc()
    p = rng.permutation(n)
    return sp.csc_array(B[p]), rng


def test_matching_solves_scrambled_system_like_superlu():
    from Solverz.solvers.klu_backend import klu_matching_enabled
    assert klu_matching_enabled()
    A, rng = _empty_diagonal_case(1500, 7)
    b = rng.standard_normal(A.shape[0])
    dec = klu_decomposition(A)
    assert dec.symbolic.perm is not None
    assert np.count_nonzero(np.abs(sp.csc_array(A[dec.symbolic.perm]).diagonal()) >= 8) == A.shape[0]
    assert np.allclose(dec.solve(b), splu(A).solve(b), atol=1e-10)
    B = rng.standard_normal((A.shape[0], 3))
    assert np.allclose(dec.solve(B), splu(A).solve(B), atol=1e-10)


def test_matching_reused_with_the_symbolic():
    A, rng = _empty_diagonal_case(1200, 8)
    d1 = klu_decomposition(A)
    A2 = A.copy()
    A2.data *= rng.uniform(0.5, 1.5, size=A.data.shape)
    d2 = klu_decomposition(A2, symbolic=d1.symbolic)
    assert d2.symbolic is d1.symbolic
    b = rng.standard_normal(A.shape[0])
    assert np.allclose(d2.solve(b), splu(A2).solve(b), atol=1e-10)
    cache = KLUCache()
    x = lu_decomposition(A2, backend="klu", cache=cache).solve(b)
    assert cache.symbolic.perm is not None
    assert np.allclose(x, splu(A2).solve(b), atol=1e-10)


def test_matching_skipped_below_the_size_threshold():
    from Solverz.solvers import klu_backend as kb
    A, rng = _empty_diagonal_case(300, 11)
    b = rng.standard_normal(A.shape[0])
    assert A.shape[0] < kb.MATCHING_MIN_N
    dec = klu_decomposition(A)                  # default: below the threshold, no matching
    assert dec.symbolic.perm is None
    assert np.allclose(dec.solve(b), splu(A).solve(b), atol=1e-10)
    dec2 = klu_decomposition(A, matching=True)  # explicit request overrides the threshold
    assert dec2.symbolic.perm is not None
    assert np.allclose(dec2.solve(b), splu(A).solve(b), atol=1e-10)


def test_matching_can_be_disabled():
    from Solverz.solvers.klu_backend import set_klu_matching, klu_matching_enabled
    A, rng = _empty_diagonal_case(1200, 9)
    b = rng.standard_normal(A.shape[0])
    set_klu_matching(False)
    try:
        assert not klu_matching_enabled()
        dec = klu_decomposition(A)
        assert dec.symbolic.perm is None
        assert np.allclose(dec.solve(b), splu(A).solve(b), atol=1e-10)
        dec2 = klu_decomposition(A, matching=True)
        assert dec2.symbolic.perm is not None
    finally:
        set_klu_matching(True)
    assert klu_matching_enabled()


def test_matching_reaches_klu_and_removes_off_diagonal_pivots():
    """The permutation must reach KLU: with the dominant entries matched onto
    the diagonal, the numeric factorization never pivots off it, while KLU's
    own transversal of the scrambled matrix leaves it no such guarantee."""
    A, _ = _empty_diagonal_case(2000, 10)
    d_on = klu_decomposition(A, matching=True)
    assert d_on.symbolic.perm is not None
    assert d_on._common.btf == 0
    assert d_on._common.noffdiag == 0
    d_off = klu_decomposition(A, matching=False)
    assert d_off.symbolic.perm is None
    assert d_off._common.btf == 1


def test_symbolic_not_reused_for_other_row_indices():
    """A matrix with the shape, nnz and indptr of the cached pattern but other
    row indices gets a symbolic analysis of its own. Above ``MATCHING_MIN_N``
    the matching arrays of the cached pattern would gather its values into
    that pattern, and KLU would solve another matrix without an error
    (issue #184)."""
    from Solverz.solvers import klu_backend as kb
    n = 1200
    assert n >= kb.MATCHING_MIN_N
    A1 = sp.csc_array(sp.random(n, n, density=4 / n, random_state=0, format="csc") + 5 * sp.eye(n, format="csc"))
    A1.sum_duplicates()
    A1.sort_indices()
    # A2: one off-diagonal entry of one column moved to a row the column lacks
    A2 = A1.copy()
    col = next(c for c in range(n) if (A2.indices[A2.indptr[c]:A2.indptr[c + 1]] != c).any())
    s, e = A2.indptr[col], A2.indptr[col + 1]
    p = s + int(np.flatnonzero(A2.indices[s:e] != col)[0])
    A2.indices[p] = next(r for r in range(n) if r not in set(A2.indices[s:e].tolist()))
    A2.has_sorted_indices = False
    A2.sort_indices()
    assert np.array_equal(A1.indptr, A2.indptr) and not np.array_equal(A1.indices, A2.indices)

    b = np.random.default_rng(1).standard_normal(n)
    d1 = klu_decomposition(A1)
    assert d1.symbolic.perm is not None
    d2 = klu_decomposition(A2, symbolic=d1.symbolic)
    assert d2.symbolic is not d1.symbolic
    assert np.allclose(d2.solve(b), splu(sp.csc_matrix(A2)).solve(b), atol=1e-10)
    # the same pattern with new values still reuses the analysis
    A3 = A2.copy()
    A3.data *= 1.1
    assert klu_decomposition(A3, symbolic=d2.symbolic).symbolic is d2.symbolic
    cache = KLUCache()
    lu_decomposition(A1, backend="klu", cache=cache)
    x = lu_decomposition(A2, backend="klu", cache=cache).solve(b)
    assert np.allclose(A2 @ x, b, atol=1e-10)


@pytest.mark.skipif(not KLU_Z_AVAILABLE, reason="libklu complex (klu_z_*) not available")
def test_klu_z_matches_superlu_and_shares_symbolic_with_real():
    A, rng = _spd_like(250, 20)
    Ac = A.astype(np.complex128)
    Ac.data += 1j * rng.uniform(-0.5, 0.5, size=Ac.nnz)
    b = rng.standard_normal(250) + 1j * rng.standard_normal(250)
    B = rng.standard_normal((250, 3)) + 1j * rng.standard_normal((250, 3))

    cache = KLUCache()
    dec_r = lu_decomposition(A, backend="klu", cache=cache)
    sym = cache.symbolic
    assert isinstance(dec_r, klu_decomposition) and sym is not None

    dec_c = lu_decomposition(Ac, backend="klu", cache=cache)
    assert isinstance(dec_c, klu_z_decomposition)
    assert dec_c.symbolic is sym
    assert cache.symbolic is sym

    ref = splu(Ac)
    assert np.allclose(dec_c.solve(b), ref.solve(b), atol=1e-10)
    assert np.allclose(dec_c.solve(B), ref.solve(B), atol=1e-10)

    # solve_into parity
    out = np.empty(250, dtype=np.complex128)
    assert dec_c.solve_into(b, out) is out
    assert np.allclose(out, ref.solve(b), atol=1e-10)

    # solve() dispatcher
    assert np.allclose(lae_solve(Ac, b, backend="klu", cache=cache), ref.solve(b), atol=1e-10)


@pytest.mark.skipif(not KLU_Z_AVAILABLE, reason="libklu complex (klu_z_*) not available")
def test_klu_z_row_matching_and_superlu_fallback(monkeypatch):
    A, rng = _empty_diagonal_case(1200, 21)
    Ac = A.astype(np.complex128)
    Ac.data += 1j * 0.25
    b = rng.standard_normal(1200) + 1j * rng.standard_normal(1200)

    dec = klu_z_decomposition(Ac)
    assert dec.symbolic.perm is not None
    assert np.allclose(dec.solve(b), splu(Ac).solve(b), atol=1e-10)
    out = np.empty(1200, dtype=np.complex128)
    assert np.allclose(dec.solve_into(b, out), splu(Ac).solve(b), atol=1e-10)

    # When KLU_Z_AVAILABLE is False, lu_decomposition falls back cleanly to SuperLU
    import Solverz.solvers.laesolver as laesolver_mod
    monkeypatch.setattr(laesolver_mod, "KLU_Z_AVAILABLE", False)
    dec_fb = lu_decomposition(Ac, backend="klu")
    assert isinstance(dec_fb, sp_decomposition)
    assert np.allclose(Ac @ dec_fb.solve(b), b, atol=1e-9)
