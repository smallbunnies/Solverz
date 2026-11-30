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


# --------------------------------------------------------------------------- #
# Issue #195: in-place klu_refactor / klu_z_refactor, guards, ownership,
# CSC buffer safety, multi-RHS, and ablation
# --------------------------------------------------------------------------- #
from Solverz.solvers.klu_backend import (
    KLU_REFACTOR_AVAILABLE,
    KLU_Z_REFACTOR_AVAILABLE,
    set_klu_refactor,
    klu_refactor_enabled,
    klu_refactor,
)


@pytest.mark.skipif(not KLU_REFACTOR_AVAILABLE, reason="klu_refactor not exported by libklu")
@pytest.mark.parametrize("with_matching", [False, True], ids=["plain", "matching"])
def test_klu_refactor_real_parity_and_hit_rate(with_matching):
    A0, rng = _empty_diagonal_case(1200, 30) if with_matching else _spd_like(250, 31)
    b = rng.standard_normal(A0.shape[0])
    cache = KLUCache()

    # First call: full klu_factor
    A0.sum_duplicates()
    A0.sort_indices()
    dec = lu_decomposition(A0, backend="klu", cache=cache)
    assert (dec.symbolic.perm is not None) == with_matching
    assert np.allclose(dec.solve(b), splu(A0).solve(b), atol=1e-10)
    assert cache.stats.n_factor_real == 1 and cache.stats.n_refactor_real == 0
    sym0 = cache.symbolic

    # Subsequent same-pattern calls (release previous dec before refactoring)
    for k in range(6):
        A_k = A0.copy()
        A_k.data *= rng.uniform(0.7, 1.4, size=A_k.nnz)
        dec = None
        dec = lu_decomposition(A_k, backend="klu", cache=cache)
        ref = klu_decomposition(A_k, symbolic=sym0).solve(b)
        assert np.allclose(dec.solve(b), ref, atol=1e-11)
        assert np.allclose(dec.solve(b), splu(A_k).solve(b), atol=1e-10)

    assert cache.symbolic is sym0
    assert cache.stats.n_analyze == 1
    assert cache.stats.n_factor_real == 1
    assert cache.stats.n_refactor_real == 6
    assert cache.stats.n_fallback == 0
    assert cache.stats.hit_rate == pytest.approx(6 / 7)


@pytest.mark.skipif(not KLU_REFACTOR_AVAILABLE, reason="klu_refactor not exported by libklu")
def test_laesolver_solve_reuses_klu_refactor():
    A0, rng = _spd_like(180, 32)
    b = rng.standard_normal(A0.shape[0])
    cache = KLUCache()
    for k in range(5):
        A_k = A0.copy()
        A_k.data *= 1.0 + 0.05 * k
        x = lae_solve(A_k, b, backend="klu", cache=cache)
        assert np.allclose(A_k @ x, b, atol=1e-10)
    assert cache.stats.n_factor_real == 1
    assert cache.stats.n_refactor_real == 4
    assert cache.stats.n_fallback == 0


@pytest.mark.skipif(
    not (KLU_Z_AVAILABLE and KLU_Z_REFACTOR_AVAILABLE),
    reason="klu_z_refactor not exported by libklu",
)
def test_klu_z_refactor_complex_parity_and_shared_symbolic():
    A0, rng = _spd_like(200, 33)
    Ac0 = A0.astype(np.complex128)
    Ac0.data += 1j * rng.uniform(-0.3, 0.3, size=Ac0.nnz)
    br = rng.standard_normal(A0.shape[0])
    bc = rng.standard_normal(A0.shape[0]) + 1j * rng.standard_normal(A0.shape[0])
    cache = KLUCache()

    # Interleave real and complex solves on one cache: separate numeric pools, shared symbolic
    xr0 = lae_solve(A0, br, backend="klu", cache=cache)
    xc0 = lae_solve(Ac0, bc, backend="klu", cache=cache)
    assert np.allclose(A0 @ xr0, br, atol=1e-10)
    assert np.allclose(Ac0 @ xc0, bc, atol=1e-10)
    sym0 = cache.symbolic
    assert cache.stats.n_analyze == 1
    assert cache.stats.n_factor_real == 1 and cache.stats.n_factor_complex == 1

    for k in range(4):
        Ar = A0.copy()
        Ar.data *= 1.0 + 0.08 * (k + 1)
        Ac = Ac0.copy()
        Ac.data *= (1.0 + 0.05 * (k + 1)) + 1j * 0.03 * (k + 1)
        xr = lae_solve(Ar, br, backend="klu", cache=cache)
        xc = lae_solve(Ac, bc, backend="klu", cache=cache)
        assert np.allclose(xr, splu(Ar).solve(br), atol=1e-10)
        assert np.allclose(xc, splu(Ac).solve(bc), atol=1e-10)

    assert cache.symbolic is sym0
    assert cache.stats.n_analyze == 1
    assert cache.stats.n_factor_real == 1 and cache.stats.n_factor_complex == 1
    assert cache.stats.n_refactor_real == 4 and cache.stats.n_refactor_complex == 4
    assert cache.stats.n_fallback == 0


@pytest.mark.skipif(not KLU_REFACTOR_AVAILABLE, reason="klu_refactor not exported by libklu")
def test_klu_refactor_fallback_on_zero_pivot_real_and_complex():
    # A0 has diagonal pivots; A1 has exact zero at (0, 0) on the same CSC pattern,
    # forcing KLU_SINGULAR in klu_refactor and transparent re-pivoting via klu_factor.
    indptr = np.array([0, 2, 4], dtype=np.int32)
    indices = np.array([0, 1, 0, 1], dtype=np.int32)
    A0 = sp.csc_array((np.array([2.0, 1.0, 1.0, 2.0]), indices.copy(), indptr.copy()), shape=(2, 2))
    A1 = sp.csc_array((np.array([0.0, 3.0, 2.0, 4.0]), indices.copy(), indptr.copy()), shape=(2, 2))
    A2 = sp.csc_array((np.array([0.0, 3.5, 2.5, 5.0]), indices.copy(), indptr.copy()), shape=(2, 2))
    b = np.array([1.0, 2.0])

    cache = KLUCache(use_refactor=True)
    dec = lu_decomposition(A0, backend="klu", cache=cache)
    assert np.allclose(dec.solve(b), np.linalg.solve(A0.toarray(), b), atol=1e-13)
    dec = None

    dec = lu_decomposition(A1, backend="klu", cache=cache)
    assert np.allclose(dec.solve(b), np.linalg.solve(A1.toarray(), b), atol=1e-13)
    assert cache.stats.n_fallback_status == 1
    assert cache.stats.n_factor_real == 2
    dec = None

    # After re-pivoting on A1, A2 (with the same zero at (0,0)) now hits klu_refactor!
    dec = lu_decomposition(A2, backend="klu", cache=cache)
    assert np.allclose(dec.solve(b), np.linalg.solve(A2.toarray(), b), atol=1e-13)
    assert cache.stats.n_refactor_real == 1

    if KLU_Z_AVAILABLE and KLU_Z_REFACTOR_AVAILABLE:
        Ac0 = sp.csc_array((np.array([2.0 + 1j, 1.0, 1.0, 2.0 - 1j]), indices.copy(), indptr.copy()), shape=(2, 2))
        Ac1 = sp.csc_array((np.array([0.0 + 0j, 3.0 + 1j, 2.0 - 1j, 4.0]), indices.copy(), indptr.copy()), shape=(2, 2))
        bc = np.array([1.0 + 2j, 3.0 - 1j])
        ccache = KLUCache(use_refactor=True)
        assert np.allclose(lae_solve(Ac0, bc, backend="klu", cache=ccache), np.linalg.solve(Ac0.toarray(), bc), atol=1e-13)
        assert np.allclose(lae_solve(Ac1, bc, backend="klu", cache=ccache), np.linalg.solve(Ac1.toarray(), bc), atol=1e-13)
        assert ccache.stats.n_fallback_status == 1
        assert ccache.stats.n_factor_complex == 2


@pytest.mark.skipif(not KLU_REFACTOR_AVAILABLE, reason="klu_refactor not exported by libklu")
def test_klu_refactor_fallback_on_rcond_and_rgrowth():
    # Well-conditioned 3x3 pattern: A0 pivots on diagonal; A1 makes (0,0)=eps while
    # staying well-conditioned (cond ~ 3), so old pivots produce rcond=eps^2, rgrowth=eps.
    def _tri3(a00):
        A = sp.csc_array(np.array([[a00, 1.0, 0.0], [1.0, 1.0, 1.0], [0.0, 1.0, 1.0]], dtype=np.float64))
        A.sum_duplicates()
        A.sort_indices()
        return A

    A0 = sp.csc_array(np.array([[5.0, 1.0, 0.0], [1.0, 5.0, 1.0], [0.0, 1.0, 5.0]], dtype=np.float64))
    A0.sum_duplicates()
    A0.sort_indices()
    b = np.array([1.0, 2.0, 3.0])

    # 1. Isolate rcond fallback (rgrowth disabled)
    A_rc = _tri3(1e-10)
    c_rc = KLUCache(use_refactor=True, rcond_tol=1e-12, rgrowth_tol=0.0)
    lae_solve(A0, b, backend="klu", cache=c_rc)
    x_rc = lae_solve(A_rc, b, backend="klu", cache=c_rc)
    assert c_rc.stats.n_fallback_rcond == 1
    assert c_rc.stats.n_factor_real == 2
    assert np.allclose(x_rc, np.linalg.solve(A_rc.toarray(), b), atol=1e-13)

    # 2. Pivot-growth fallback when rcond STILL passes (rcond = 1e-10 >= 1e-12, rgrowth = 1e-5 < 1e-4)
    A_rg = _tri3(1e-5)
    c_rg = KLUCache(use_refactor=True, rcond_tol=1e-12, rgrowth_tol=1e-4)
    lae_solve(A0, b, backend="klu", cache=c_rg)
    x_rg = lae_solve(A_rg, b, backend="klu", cache=c_rg)
    assert c_rg.stats.n_fallback_rcond == 0
    assert c_rg.stats.n_fallback_rgrowth == 1
    assert c_rg.stats.n_factor_real == 2
    assert np.allclose(x_rg, np.linalg.solve(A_rg.toarray(), b), atol=1e-13)

    # 3. Periodic check + force_check=True forces check on refactor #1
    c_per = KLUCache(use_refactor=True, rcond_tol=1e-12, rgrowth_tol=1e-8, rcond_check_every=16, rgrowth_check_every=16)
    lae_solve(A0, b, backend="klu", cache=c_per)
    x_fc = lae_solve(A_rc, b, backend="klu", cache=c_per, force_check=True)
    assert c_per.stats.n_fallback >= 1
    assert np.allclose(x_fc, np.linalg.solve(A_rc.toarray(), b), atol=1e-13)

    # 4. Complex rcond + rgrowth fallback
    if KLU_Z_AVAILABLE and KLU_Z_REFACTOR_AVAILABLE:
        A0c = A0.astype(np.complex128)
        A0c.data += 0.2j
        A_rcc = A_rc.astype(np.complex128)
        bc = b + 1j * np.array([0.5, -1.0, 2.0])
        c_zc = KLUCache(use_refactor=True, rcond_tol=1e-12, rgrowth_tol=1e-8)
        lae_solve(A0c, bc, backend="klu", cache=c_zc)
        xz = lae_solve(A_rcc, bc, backend="klu", cache=c_zc)
        assert c_zc.stats.n_fallback >= 1
        assert np.allclose(xz, np.linalg.solve(A_rcc.toarray(), bc), atol=1e-13)


@pytest.mark.skipif(not KLU_REFACTOR_AVAILABLE, reason="klu_refactor not exported by libklu")
@pytest.mark.parametrize("bad_val", [np.nan, np.inf, -np.inf], ids=["nan", "inf", "ninf"])
def test_klu_refactor_guards_nonfinite_data_without_poisoning_cache(bad_val):
    A0 = sp.csc_array(np.array([[4.0, 1.0], [1.0, 3.0]], dtype=np.float64))
    A_bad = A0.copy()
    A_bad.data[0] = bad_val
    A_ok = A0.copy()
    A_ok.data *= 1.25
    b = np.array([1.0, 2.0])

    cache = KLUCache(use_refactor=True)
    assert np.allclose(lae_solve(A0, b, backend="klu", cache=cache), np.linalg.solve(A0.toarray(), b), atol=1e-13)
    # Non-finite input bypasses klu_refactor (recording nonfinite fallback) without corrupting idle handle
    _ = lae_solve(A_bad, b, backend="klu", cache=cache)
    assert cache.stats.n_fallback_nonfinite == 1
    # Next finite matrix still solves accurately and reuses the healthy pooled handle!
    x_ok = lae_solve(A_ok, b, backend="klu", cache=cache)
    assert np.allclose(x_ok, np.linalg.solve(A_ok.toarray(), b), atol=1e-13)
    assert cache.stats.n_refactor_real == 1

    if KLU_Z_AVAILABLE and KLU_Z_REFACTOR_AVAILABLE:
        Ac0 = A0.astype(np.complex128)
        Ac0.data += 0.5j
        Ac_bad = Ac0.copy()
        Ac_bad.data[0] = 1.0 + bad_val * 1j
        Ac_ok = Ac0.copy()
        Ac_ok.data *= 1.1
        bc = b + 1j * np.array([0.5, -0.5])
        ccache = KLUCache(use_refactor=True)
        assert np.allclose(lae_solve(Ac0, bc, backend="klu", cache=ccache), np.linalg.solve(Ac0.toarray(), bc), atol=1e-13)
        _ = lae_solve(Ac_bad, bc, backend="klu", cache=ccache)
        assert ccache.stats.n_fallback_nonfinite == 1
        assert np.allclose(lae_solve(Ac_ok, bc, backend="klu", cache=ccache), np.linalg.solve(Ac_ok.toarray(), bc), atol=1e-13)
        assert ccache.stats.n_refactor_complex == 1


@pytest.mark.skipif(not KLU_REFACTOR_AVAILABLE, reason="klu_refactor not exported by libklu")
def test_klu_refactor_no_thrash_on_intrinsically_ill_conditioned_and_singular_raises():
    # Intrinsically ill-conditioned even after KLU's row-max scaling (both rows have max ~ 1,
    # U has diagonal [1, 1e-14] -> rcond ~ 1e-14 < 1e-12): handle is marked non-cacheable so
    # subsequent calls go straight to klu_factor without thrashing.
    A_ill = sp.csc_array(np.array([[1.0, 1.0], [1.0, 1.0 + 1e-14]], dtype=np.float64))
    b = np.array([2.0, 2.0 + 1e-14])
    cache = KLUCache(use_refactor=True, rcond_tol=1e-12)
    for _ in range(4):
        x = lae_solve(A_ill, b, backend="klu", cache=cache)
        assert np.allclose(A_ill @ x, b, atol=1e-12)
    assert cache.stats.n_factor_real == 4
    assert cache.stats.n_refactor_real == 0
    assert cache.stats.n_fallback == 0

    # Truly singular matrix after a valid factor falls back to klu_factor and then raises via SuperLU
    A_ok = sp.csc_array(np.array([[2.0, 1.0], [1.0, 2.0]]))
    A_sing = sp.csc_array(np.array([[1.0, 1.0], [1.0, 1.0]]))
    cs = KLUCache(use_refactor=True)
    dec = lu_decomposition(A_ok, backend="klu", cache=cs)
    dec = None
    with pytest.raises(RuntimeError):
        lu_decomposition(A_sing, backend="klu", cache=cs)
    assert cs.stats.n_fallback_status == 1


@pytest.mark.skipif(not KLU_REFACTOR_AVAILABLE, reason="klu_refactor not exported by libklu")
def test_klu_refactor_resets_on_pattern_change():
    A1, rng = _spd_like(120, 40)
    A2, _ = _spd_like(120, 41)
    b = rng.standard_normal(120)
    cache = KLUCache()

    assert np.allclose(lae_solve(A1, b, backend="klu", cache=cache), splu(A1).solve(b), atol=1e-10)
    A1b = A1.copy()
    A1b.data *= 1.1
    assert np.allclose(lae_solve(A1b, b, backend="klu", cache=cache), splu(A1b).solve(b), atol=1e-10)
    assert cache.stats.n_refactor_real == 1

    # Different sparsity pattern resets numeric pool and runs fresh klu_analyze + klu_factor
    assert np.allclose(lae_solve(A2, b, backend="klu", cache=cache), splu(A2).solve(b), atol=1e-10)
    assert cache.stats.n_pattern_reset == 1
    assert cache.stats.n_analyze == 2
    assert cache.stats.n_factor_real == 2

    # Same new pattern now hits klu_refactor cleanly
    A2b = A2.copy()
    A2b.data *= 0.9
    assert np.allclose(lae_solve(A2b, b, backend="klu", cache=cache), splu(A2b).solve(b), atol=1e-10)
    assert cache.stats.n_refactor_real == 2


@pytest.mark.skipif(not KLU_REFACTOR_AVAILABLE, reason="klu_refactor not exported by libklu")
def test_csc_buffer_mutation_aliasing_and_dill_readonly_views():
    # 1. In-place mutation of caller's indptr/indices/data must not corrupt live factor or cache
    indptr = np.array([0, 2, 4, 6], dtype=np.int32)
    indices = np.array([0, 1, 0, 1, 1, 2], dtype=np.int32)
    data = np.array([4.0, 1.0, 1.0, 4.0, 0.5, 3.0], dtype=np.float64)
    A = sp.csc_array((data, indices, indptr), shape=(3, 3))
    A_orig = A.toarray().copy()
    b = np.array([1.0, -2.0, 3.0])

    cache = KLUCache()
    dec1 = lu_decomposition(A, backend="klu", cache=cache)
    x_orig = np.linalg.solve(A_orig, b)

    # Mutate A.data and A.indices in place (same memory pointer!)
    A.data[:] = [5.0, 0.5, 0.5, 6.0, 0.8, 4.0]
    A.indices[4] = 0  # change entry (1, 2) -> (0, 2), same nnz & indptr & memory address!
    A.has_sorted_indices = False
    A_mut = A.toarray().copy()

    # Live dec1 must still solve the ORIGINAL unmutated A
    assert np.allclose(dec1.solve(b), x_orig, atol=1e-13)
    dec1 = None

    # Cache must detect the in-place index mutation (NOT fooled by pointer equality)
    dec2 = lu_decomposition(A, backend="klu", cache=cache)
    assert cache.stats.n_pattern_reset == 1
    assert np.allclose(dec2.solve(b), np.linalg.solve(A_mut, b), atol=1e-13)

    # 2. dill-like read-only views backed by `bytes` + int64 indices
    ro_indptr = np.frombuffer(indptr.tobytes(), dtype=np.int32)
    ro_indices = np.frombuffer(indices.tobytes(), dtype=np.int32)
    assert not ro_indptr.flags.writeable and isinstance(ro_indptr.base, bytes)
    A_ro1 = sp.csc_array((np.array([4.0, 1.0, 1.0, 4.0, 0.5, 3.0]), ro_indices, ro_indptr), shape=(3, 3))
    A_ro2 = sp.csc_array((np.array([5.0, 1.2, 0.8, 4.5, 0.7, 3.5]), ro_indices, ro_indptr), shape=(3, 3))
    c_ro = KLUCache(use_refactor=True)
    assert np.allclose(lae_solve(A_ro1, b, backend="klu", cache=c_ro), np.linalg.solve(A_ro1.toarray(), b), atol=1e-13)
    assert np.allclose(lae_solve(A_ro2, b, backend="klu", cache=c_ro), np.linalg.solve(A_ro2.toarray(), b), atol=1e-13)
    assert c_ro.stats.n_refactor_real == 1

    # 3. int64 indptr/indices work transparently
    A_i64 = sp.csc_array((data.copy(), indices.astype(np.int64), indptr.astype(np.int64)), shape=(3, 3))
    assert np.allclose(lae_solve(A_i64, b, backend="klu", cache=KLUCache()), np.linalg.solve(A_i64.toarray(), b), atol=1e-13)

    # 4. Read-only view of a writeable base array must NOT trigger the O(1) immutable fast path
    base_indptr = np.array([0, 2, 4, 6], dtype=np.int32)
    base_indices = np.array([0, 1, 0, 1, 1, 2], dtype=np.int32)
    v_indptr = base_indptr.view()
    v_indices = base_indices.view()
    v_indptr.flags.writeable = False
    v_indices.flags.writeable = False
    v_nested = v_indices[:]
    assert not v_nested.flags.writeable
    A_view = sp.csc_array((np.array([4.0, 1.0, 1.0, 4.0, 0.5, 3.0]), v_nested, v_indptr), shape=(3, 3))
    c_view = KLUCache()
    assert np.allclose(lae_solve(A_view, b, backend="klu", cache=c_view), np.linalg.solve(A_view.toarray(), b), atol=1e-13)
    assert c_view.symbolic._ro_indptr is None and c_view.symbolic._ro_indices is None
    # Mutate underlying writeable base in place: view reflects mutation while pointer stays identical
    assert base_indices[4] == 1
    base_indices[4] = 0
    A_view.has_sorted_indices = False
    x_mut = lae_solve(A_view, b, backend="klu", cache=c_view)
    assert c_view.stats.n_pattern_reset == 1
    assert np.allclose(x_mut, np.linalg.solve(A_view.toarray(), b), atol=1e-13)

    # Read-only view over a mutable bytearray must also be rejected from the O(1) fast path
    ba_indices = bytearray(np.array([0, 1, 0, 1, 1, 2], dtype=np.int32).tobytes())
    v_ba = np.frombuffer(ba_indices, dtype=np.int32)
    v_ba.flags.writeable = False
    A_ba = sp.csc_array((np.array([4.0, 1.0, 1.0, 4.0, 0.5, 3.0]), v_ba, ro_indptr), shape=(3, 3))
    c_ba = KLUCache()
    lae_solve(A_ba, b, backend="klu", cache=c_ba)
    assert c_ba.symbolic._ro_indices is None

    # 5. Pre-existing writeable view created BEFORE freezing owner must NOT bypass value check
    owner_p = np.array([0, 2, 4, 6], dtype=np.int32)
    owner_i = np.array([0, 1, 0, 1, 1, 2], dtype=np.int32)
    pre_view_i = owner_i.view()  # created while owner_i is still writeable -> stays writeable!
    owner_p.flags.writeable = False
    owner_i.flags.writeable = False
    assert pre_view_i.flags.writeable and pre_view_i.base is owner_i
    A_owner = sp.csc_array((np.array([4.0, 1.0, 1.0, 4.0, 0.5, 3.0]), owner_i, owner_p), shape=(3, 3))
    c_pre = KLUCache(use_refactor=True)
    x_pre0 = lae_solve(A_owner, b, backend="klu", cache=c_pre)
    assert np.allclose(x_pre0, np.linalg.solve(A_owner.toarray(), b), atol=1e-13)
    # Mutate through the pre-existing writeable view and pass it in a new CSC matrix
    pre_view_i[4] = 0
    A_mut_view = sp.csc_array((np.array([4.0, 1.0, 1.0, 4.0, 0.5, 3.0]), pre_view_i, owner_p), shape=(3, 3))
    x_pre1 = lae_solve(A_mut_view, b, backend="klu", cache=c_pre)
    assert c_pre.stats.n_pattern_reset == 1
    assert np.allclose(x_pre1, np.linalg.solve(A_mut_view.toarray(), b), atol=1e-13)

    # 6. bytes subclass backing a read-only buffer works safely across repeated O(1) matches
    class _MyBytes(bytes):
        pass

    sub_p = np.frombuffer(_MyBytes(indptr.tobytes()), dtype=np.int32)
    sub_i = np.frombuffer(_MyBytes(indices.tobytes()), dtype=np.int32)
    A_sub1 = sp.csc_array((np.array([4.0, 1.0, 1.0, 4.0, 0.5, 3.0]), sub_i, sub_p), shape=(3, 3))
    A_sub2 = sp.csc_array((np.array([5.0, 1.2, 0.8, 4.5, 0.7, 3.5]), sub_i, sub_p), shape=(3, 3))
    c_sub = KLUCache(use_refactor=True)
    assert np.allclose(lae_solve(A_sub1, b, backend="klu", cache=c_sub), np.linalg.solve(A_sub1.toarray(), b), atol=1e-13)
    assert np.allclose(lae_solve(A_sub2, b, backend="klu", cache=c_sub), np.linalg.solve(A_sub2.toarray(), b), atol=1e-13)
    assert c_sub.stats.n_refactor_real == 1


def test_malformed_csc_rejected_before_c_call():
    from types import SimpleNamespace

    class _FakeCSC:
        def __init__(self, shape, indptr, indices, data):
            self.shape = shape
            self.indptr = indptr
            self.indices = indices
            self.data = data

        def tocsc(self):
            return self

    valid_p = np.array([0, 1, 2], dtype=np.int32)
    valid_i = np.array([0, 1], dtype=np.int32)
    valid_d = np.array([2.0, 3.0], dtype=np.float64)
    bad_cases = [
        _FakeCSC((2, 2), np.array([0, 2], dtype=np.int32), valid_i, valid_d),            # short indptr
        _FakeCSC((2, 2), np.array([0, 1, -1], dtype=np.int32), valid_i, valid_d),        # negative nnz
        _FakeCSC((2, 2), np.array([0, 1, 5], dtype=np.int32), valid_i, valid_d),         # short indices
        _FakeCSC((2, 2), valid_p, valid_i, np.array([2.0], dtype=np.float64)),           # short data
        _FakeCSC((2, 3), np.array([0, 1, 2, 2], dtype=np.int32), valid_i, valid_d),      # non-square
    ]
    for bad in bad_cases:
        with pytest.raises(ValueError):
            klu_decomposition(bad)
        if KLU_Z_AVAILABLE:
            bad_z = _FakeCSC(bad.shape, bad.indptr, bad.indices, bad.data.astype(np.complex128))
            with pytest.raises(ValueError):
                klu_z_decomposition(bad_z)


@pytest.mark.skipif(not KLU_REFACTOR_AVAILABLE, reason="klu_refactor not exported by libklu")
def test_guard_c_error_status_classified_as_status_fallback(monkeypatch):
    import Solverz.solvers.klu_backend as kb

    A0 = sp.csc_array(np.array([[4.0, 1.0], [1.0, 3.0]], dtype=np.float64))
    A1 = A0.copy()
    A1.data *= 1.1
    b = np.array([1.0, 2.0])

    # Simulated C-level error (ok=0, status=-3 KLU_INVALID, sentinel rcond=-1.0) in _check_rcond
    c1 = KLUCache(use_refactor=True)
    lae_solve(A0, b, backend="klu", cache=c1)
    prev_rc = c1.stats.last_rcond
    orig_check_rcond = kb._check_rcond
    called = {"n": 0}

    def _fail_rcond_once(sym, num_ptr, common, is_complex):
        if called["n"] == 0:
            called["n"] += 1
            return 0, -3, -1.0
        return orig_check_rcond(sym, num_ptr, common, is_complex)

    monkeypatch.setattr(kb, "_check_rcond", _fail_rcond_once)
    x1 = lae_solve(A1, b, backend="klu", cache=c1)
    assert np.allclose(x1, np.linalg.solve(A1.toarray(), b), atol=1e-13)
    assert c1.stats.n_fallback_status == 1
    assert c1.stats.n_fallback_rcond == 0
    assert prev_rc is not None and c1.stats.last_rcond > 0.0

    # Same for _check_rgrowth C-level error
    c2 = KLUCache(use_refactor=True)
    lae_solve(A0, b, backend="klu", cache=c2)
    orig_check_rgrowth = kb._check_rgrowth
    called2 = {"n": 0}

    def _fail_rgrowth_once(sym, num_ptr, ax_ptr, common, is_complex):
        if called2["n"] == 0:
            called2["n"] += 1
            return 0, -3, -1.0
        return orig_check_rgrowth(sym, num_ptr, ax_ptr, common, is_complex)

    monkeypatch.setattr(kb, "_check_rgrowth", _fail_rgrowth_once)
    x2 = lae_solve(A1, b, backend="klu", cache=c2)
    assert np.allclose(x2, np.linalg.solve(A1.toarray(), b), atol=1e-13)
    assert c2.stats.n_fallback_status == 1
    assert c2.stats.n_fallback_rgrowth == 0


@pytest.mark.skipif(not KLU_REFACTOR_AVAILABLE, reason="klu_refactor not exported by libklu")
def test_per_call_use_refactor_true_override_and_top_level_exports():
    import Solverz

    for sym_name in (
        "set_klu_refactor",
        "klu_refactor_enabled",
        "klu_refactor",
        "KLU_REFACTOR_AVAILABLE",
        "KLU_Z_REFACTOR_AVAILABLE",
    ):
        assert sym_name in Solverz.__all__
        assert hasattr(Solverz, sym_name)

    A0, rng = _spd_like(100, 75)
    b = rng.standard_normal(100)

    # Cache disabled by default, overridden per-call with use_refactor=True
    c_off = KLUCache(use_refactor=False)
    for k in range(4):
        A_k = A0.copy()
        A_k.data *= 1.0 + 0.04 * k
        x = lae_solve(A_k, b, backend="klu", cache=c_off, use_refactor=True)
        assert np.allclose(x, splu(A_k).solve(b), atol=1e-10)
    assert c_off.stats.n_factor_real == 1
    assert c_off.stats.n_refactor_real == 3

    # Global klu_refactor(False), overridden per-call with use_refactor=True
    c_dyn = KLUCache()
    with klu_refactor(False):
        for k in range(4):
            A_k = A0.copy()
            A_k.data *= 1.0 + 0.04 * k
            x = lae_solve(A_k, b, backend="klu", cache=c_dyn, use_refactor=True)
            assert np.allclose(x, splu(A_k).solve(b), atol=1e-10)
    assert c_dyn.stats.n_factor_real == 1
    assert c_dyn.stats.n_refactor_real == 3


@pytest.mark.skipif(not KLU_REFACTOR_AVAILABLE, reason="klu_refactor not exported by libklu")
def test_live_handle_ownership_and_arbitrary_deletion_order():
    import gc

    A1, rng = _spd_like(120, 50)
    A2 = A1.copy()
    A2.data *= rng.uniform(0.5, 2.0, size=A2.nnz)
    A3 = A1.copy()
    A3.data *= rng.uniform(0.5, 2.0, size=A3.nnz)
    b = rng.standard_normal(120)
    x1_ref = splu(A1).solve(b)
    x2_ref = splu(A2).solve(b)
    x3_ref = splu(A3).solve(b)

    # Holding d1 alive while factoring d2 must never overwrite d1's numeric handle
    cache = KLUCache()
    d1 = lu_decomposition(A1, backend="klu", cache=cache)
    d2 = lu_decomposition(A2, backend="klu", cache=cache)
    assert d1._num != d2._num
    assert np.allclose(d1.solve(b), x1_ref, atol=1e-10)
    assert np.allclose(d2.solve(b), x2_ref, atol=1e-10)

    # Clear cache while d1 and d2 are still alive: both remain valid!
    cache.clear_numeric()
    assert np.allclose(d1.solve(b), x1_ref, atol=1e-10)
    assert np.allclose(d2.solve(b), x2_ref, atol=1e-10)

    # Delete cache BEFORE d1 and d2: no use-after-free or double-free
    del cache
    gc.collect()
    assert np.allclose(d1.solve(b), x1_ref, atol=1e-10)
    assert np.allclose(d2.solve(b), x2_ref, atol=1e-10)
    del d2
    assert np.allclose(d1.solve(b), x1_ref, atol=1e-10)
    del d1
    gc.collect()

    # Stress-test 300 cycles of reuse, fallbacks, pattern resets, and GC
    c_stress = KLUCache(max_pool=2)
    for k in range(300):
        A_cur = A1 if (k % 50 != 25) else A3
        A_k = A_cur.copy()
        A_k.data *= 1.0 + 1e-3 * (k % 17)
        x = lae_solve(A_k, b, backend="klu", cache=c_stress)
        if k % 50 == 0:
            assert np.allclose(A_k @ x, b, atol=1e-10)
    assert len(c_stress._real_pool) <= 2
    assert c_stress.stats.n_refactor_real >= 290
    del c_stress
    gc.collect()


@pytest.mark.parametrize("with_matching", [False, True], ids=["plain", "matching"])
def test_multi_rhs_2d_real_and_complex_c_and_f_order(with_matching):
    A, rng = _empty_diagonal_case(1200, 60) if with_matching else _spd_like(120, 61)
    n = A.shape[0]
    dec = klu_decomposition(A, matching=with_matching)
    ref = splu(A)

    B_c = np.ascontiguousarray(rng.standard_normal((n, 4)))
    B_f = np.asfortranarray(B_c)
    B_1 = np.ascontiguousarray(rng.standard_normal((n, 1)))
    B_0 = np.empty((n, 0), dtype=np.float64)
    X_ref = ref.solve(B_c)

    assert B_c.flags.c_contiguous and B_f.flags.f_contiguous
    assert np.allclose(dec.solve(B_c), X_ref, atol=1e-10)
    assert np.allclose(dec.solve(B_f), X_ref, atol=1e-10)
    assert np.allclose(dec.solve(B_1), ref.solve(B_1), atol=1e-10)
    X_0 = dec.solve(B_0)
    assert X_0.shape == (n, 0) and X_0.dtype == np.float64

    # 2D solve_into (requires F-contiguous out)
    out_f = np.empty((n, 4), dtype=np.float64, order="F")
    assert dec.solve_into(B_c, out_f) is out_f
    assert np.allclose(out_f, X_ref, atol=1e-10)
    with pytest.raises(ValueError):
        dec.solve_into(B_c, np.empty((n, 4), dtype=np.float64, order="C"))
    with pytest.raises(ValueError):
        dec.solve(np.zeros((n + 1, 2)))
    with pytest.raises(ValueError):
        dec.solve(np.zeros((n, 2, 2)))
    with pytest.raises(TypeError):
        dec.solve(B_c + 1j * B_c)
    if with_matching:
        with pytest.raises(ValueError):
            dec.solve_into(out_f, out_f)

    if KLU_Z_AVAILABLE:
        Ac = A.astype(np.complex128)
        Ac.data += 1j * 0.2
        dec_z = klu_z_decomposition(Ac, matching=with_matching)
        ref_z = splu(Ac)
        Bc_c = np.ascontiguousarray(rng.standard_normal((n, 4)) + 1j * rng.standard_normal((n, 4)))
        Bc_f = np.asfortranarray(Bc_c)
        Xc_ref = ref_z.solve(Bc_c)
        assert np.allclose(dec_z.solve(Bc_c), Xc_ref, atol=1e-10)
        assert np.allclose(dec_z.solve(Bc_f), Xc_ref, atol=1e-10)
        assert np.allclose(dec_z.solve(B_c), ref_z.solve(B_c.astype(np.complex128)), atol=1e-10)
        assert dec_z.solve(np.empty((n, 0), dtype=np.complex128)).shape == (n, 0)
        out_zf = np.empty((n, 4), dtype=np.complex128, order="F")
        assert dec_z.solve_into(Bc_c, out_zf) is out_zf
        assert np.allclose(out_zf, Xc_ref, atol=1e-10)
        with pytest.raises(ValueError):
            dec_z.solve_into(Bc_c, np.empty((n, 4), dtype=np.complex128, order="C"))


@pytest.mark.skipif(not KLU_REFACTOR_AVAILABLE, reason="klu_refactor not exported by libklu")
def test_use_refactor_ablation_and_tol_separation():
    A0, rng = _spd_like(120, 70)
    b = rng.standard_normal(120)

    # 1. Explicit KLUCache(use_refactor=False) never calls klu_refactor
    c_off = KLUCache(use_refactor=False)
    for k in range(4):
        A_k = A0.copy()
        A_k.data *= 1.0 + 0.05 * k
        assert np.allclose(lae_solve(A_k, b, backend="klu", cache=c_off), splu(A_k).solve(b), atol=1e-10)
    assert c_off.stats.n_analyze == 1
    assert c_off.stats.n_factor_real == 4
    assert c_off.stats.n_refactor_real == 0

    # 2. Context manager klu_refactor(False) overrides default KLUCache dynamically
    c_dyn = KLUCache()
    lae_solve(A0, b, backend="klu", cache=c_dyn)
    lae_solve(A0, b, backend="klu", cache=c_dyn)
    assert c_dyn.stats.n_refactor_real == 1
    with klu_refactor(False):
        assert not klu_refactor_enabled()
        assert not c_dyn.use_refactor
        lae_solve(A0, b, backend="klu", cache=c_dyn)
        assert c_dyn.stats.n_refactor_real == 1
        assert c_dyn.stats.n_factor_real == 2
    assert klu_refactor_enabled()
    lae_solve(A0, b, backend="klu", cache=c_dyn)
    assert c_dyn.stats.n_refactor_real == 2

    # 3. set_klu_refactor toggle restores cleanly
    prev = klu_refactor_enabled()
    try:
        set_klu_refactor(False)
        assert not klu_refactor_enabled()
    finally:
        set_klu_refactor(prev)
    assert klu_refactor_enabled() == prev

    # 4. Different pivot tol does not silently reuse a handle factored with another tol
    c_tol = KLUCache()
    d_def = klu_decomposition(A0, tol=0.001, cache=c_tol)
    d_def = None
    d_piv = klu_decomposition(A0, tol=1.0, cache=c_tol)
    assert c_tol.stats.n_factor_real == 2 and c_tol.stats.n_refactor_real == 0
    assert d_piv._common.tol == 1.0
    d_piv = None
    d_piv2 = klu_decomposition(A0, tol=1.0, cache=c_tol)
    assert c_tol.stats.n_refactor_real == 1
    assert np.allclose(d_piv2.solve(b), splu(A0).solve(b), atol=1e-11)


@pytest.mark.skipif(not KLU_REFACTOR_AVAILABLE, reason="klu_refactor not exported by libklu")
def test_refactor_min_n_threshold_and_explicit_overrides():
    import Solverz.solvers.klu_backend as kb

    n_small = 30
    assert n_small < kb.REFACTOR_MIN_N
    A_s, rng = _spd_like(n_small, 80)
    b_s = rng.standard_normal(n_small)

    # 1. Default KLUCache skips klu_refactor below REFACTOR_MIN_N (direct klu_factor, empty pool)
    c_def = KLUCache()
    for k in range(4):
        A_k = A_s.copy()
        A_k.data *= 1.0 + 0.03 * k
        x = lae_solve(A_k, b_s, backend="klu", cache=c_def)
        assert np.allclose(x, splu(A_k).solve(b_s), atol=1e-10)
    assert c_def.stats.n_analyze == 1
    assert c_def.stats.n_factor_real == 4
    assert c_def.stats.n_refactor_real == 0
    assert len(c_def._real_pool) == 0

    # 2. Explicit KLUCache(use_refactor=True) opts in even below REFACTOR_MIN_N
    c_opt = KLUCache(use_refactor=True)
    for k in range(4):
        A_k = A_s.copy()
        A_k.data *= 1.0 + 0.03 * k
        assert np.allclose(lae_solve(A_k, b_s, backend="klu", cache=c_opt), splu(A_k).solve(b_s), atol=1e-10)
    assert c_opt.stats.n_factor_real == 1
    assert c_opt.stats.n_refactor_real == 3

    # 3. Explicit per-call use_refactor=True on lu_decomposition / lae_solve opts in below REFACTOR_MIN_N
    c_call = KLUCache()
    for k in range(4):
        A_k = A_s.copy()
        A_k.data *= 1.0 + 0.03 * k
        dec = lu_decomposition(A_k, backend="klu", cache=c_call, use_refactor=True)
        assert np.allclose(dec.solve(b_s), splu(A_k).solve(b_s), atol=1e-10)
        dec = None
    assert c_call.stats.n_factor_real == 1
    assert c_call.stats.n_refactor_real == 3

    # 4. Per-cache refactor_min_n lowers/raises threshold without overriding klu_refactor(False)
    c_low = KLUCache(refactor_min_n=0)
    assert c_low.refactor_min_n == 0
    lae_solve(A_s, b_s, backend="klu", cache=c_low)
    lae_solve(A_s, b_s, backend="klu", cache=c_low)
    assert c_low.stats.n_refactor_real == 1
    with klu_refactor(False):
        lae_solve(A_s, b_s, backend="klu", cache=c_low)
        assert c_low.stats.n_refactor_real == 1
        assert c_low.stats.n_factor_real == 2

    # 5. Context manager min_n is thread-isolated & re-entrant; set_klu_refactor updates global default
    import threading
    orig_min_n = kb.REFACTOR_MIN_N
    orig_en = klu_refactor_enabled()
    try:
        cm = klu_refactor(True, min_n=10)
        entered = threading.Event()
        release = threading.Event()
        other_res = {}

        def _worker():
            entered.wait(timeout=5.0)
            other_res["min_n"] = kb.klu_refactor_min_n()
            c_other = KLUCache()
            lae_solve(A_s, b_s, backend="klu", cache=c_other)
            lae_solve(A_s, b_s, backend="klu", cache=c_other)
            other_res["n_refactor"] = c_other.stats.n_refactor_real
            release.set()

        t = threading.Thread(target=_worker)
        t.start()
        with cm:
            # Re-entering the same context manager instance must restore cleanly
            with cm:
                assert kb.klu_refactor_min_n() == 10
                assert kb.REFACTOR_MIN_N == orig_min_n
                entered.set()
                c_ctx = KLUCache()
                lae_solve(A_s, b_s, backend="klu", cache=c_ctx)
                lae_solve(A_s, b_s, backend="klu", cache=c_ctx)
                assert c_ctx.stats.n_refactor_real == 1
                release.wait(timeout=5.0)
            assert kb.klu_refactor_min_n() == 10
        t.join(timeout=5.0)
        assert kb.klu_refactor_min_n() == orig_min_n
        assert other_res["min_n"] == orig_min_n
        assert other_res["n_refactor"] == 0

        set_klu_refactor(True, min_n=500)
        assert kb.REFACTOR_MIN_N == 500 and kb.klu_refactor_min_n() == 500
        A_mid, rng_m = _spd_like(120, 81)
        b_mid = rng_m.standard_normal(120)
        c_hi = KLUCache()
        lae_solve(A_mid, b_mid, backend="klu", cache=c_hi)
        lae_solve(A_mid, b_mid, backend="klu", cache=c_hi)
        assert c_hi.stats.n_refactor_real == 0 and c_hi.stats.n_factor_real == 2
    finally:
        set_klu_refactor(orig_en, min_n=orig_min_n)
    assert kb.REFACTOR_MIN_N == orig_min_n and kb.klu_refactor_min_n() == orig_min_n


@pytest.mark.skipif(not KLU_REFACTOR_AVAILABLE, reason="klu_refactor not exported by libklu")
def test_rgrowth_fallback_checks_fresh_factor_to_prevent_thrashing(monkeypatch):
    import Solverz.solvers.klu_backend as kb

    A0, rng = _spd_like(120, 82)
    b = rng.standard_normal(120)
    cache = KLUCache(rcond_tol=1e-12, rgrowth_tol=1e-4)

    # First factor succeeds and is pooled without running rgrowth on cold start
    lae_solve(A0, b, backend="klu", cache=cache)
    assert cache.stats.n_factor_real == 1
    assert cache.stats.last_rgrowth is None

    # Simulate a matrix where even fresh klu_factor yields low rgrowth:
    # next call fails rgrowth on refactor, re-checks rgrowth on fresh klu_factor,
    # marks handle non-cacheable, so subsequent calls do not thrash.
    orig_check_rgrowth = kb._check_rgrowth
    monkeypatch.setattr(kb, "_check_rgrowth", lambda sym, num_ptr, ax, common, is_c: (1, 0, 1e-10))
    for _ in range(3):
        x = lae_solve(A0, b, backend="klu", cache=cache)
        assert np.allclose(A0 @ x, b, atol=1e-10)
    assert cache.stats.n_fallback_rgrowth == 1
    assert cache.stats.n_factor_real == 4
    assert cache.stats.n_refactor_real == 0

    # Once fresh klu_factor passes rgrowth again, the cache resumes pooling & refactoring.
    monkeypatch.setattr(kb, "_check_rgrowth", orig_check_rgrowth)
    lae_solve(A0, b, backend="klu", cache=cache)
    lae_solve(A0, b, backend="klu", cache=cache)
    assert cache.stats.n_factor_real == 5
    assert cache.stats.n_refactor_real == 1

    # Same anti-thrashing and recovery behavior for complex _complex_verify_rgrowth
    if KLU_Z_AVAILABLE and KLU_Z_REFACTOR_AVAILABLE:
        Ac = A0.astype(np.complex128)
        Ac.data += 1j * 0.25
        bc = b + 1j * rng.standard_normal(120)
        ccache = KLUCache(rcond_tol=1e-12, rgrowth_tol=1e-4)
        lae_solve(Ac, bc, backend="klu", cache=ccache)
        assert ccache.stats.n_factor_complex == 1 and ccache.stats.last_rgrowth is None
        monkeypatch.setattr(kb, "_check_rgrowth", lambda sym, num_ptr, ax, common, is_c: (1, 0, 1e-10))
        for _ in range(3):
            xc = lae_solve(Ac, bc, backend="klu", cache=ccache)
            assert np.allclose(Ac @ xc, bc, atol=1e-10)
        assert ccache.stats.n_fallback_rgrowth == 1
        assert ccache.stats.n_factor_complex == 4
        assert ccache.stats.n_refactor_complex == 0
        monkeypatch.setattr(kb, "_check_rgrowth", orig_check_rgrowth)
        lae_solve(Ac, bc, backend="klu", cache=ccache)
        lae_solve(Ac, bc, backend="klu", cache=ccache)
        assert ccache.stats.n_factor_complex == 5
        assert ccache.stats.n_refactor_complex == 1

