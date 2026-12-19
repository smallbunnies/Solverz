"""Tests for ``Solverz.solvers.pencil.PencilCache`` and Radau pencil/symbolic reuse."""
import numpy as np
import pytest
import scipy.sparse as sps

from Solverz import Eqn, Ode, Var, Opt, Radau, Rodas, Model, made_numerical
from Solverz.solvers.klu_backend import (
    KLU_AVAILABLE,
    KLU_Z_AVAILABLE,
    KLUCache,
    klu_decomposition,
    klu_z_decomposition,
)
from Solverz.solvers.laesolver import model_cache, sp_decomposition
from Solverz.solvers.linalg_backend import InPlaceLinearFactor
from Solverz.solvers.pencil import PencilCache


def _sample_pair(n=80, seed=0):
    rng = np.random.default_rng(seed)
    M = sps.diags(rng.choice([0.0, 1.0], size=n, p=[0.3, 0.7]), format="csc")
    J = (sps.random(n, n, density=0.06, format="csc", random_state=rng) + sps.eye(n, format="csc") * 4.0).tocsc()
    return M, J, rng


def test_pencil_real_and_complex_match_scipy_and_share_pattern():
    M, J, rng = _sample_pair(80, seed=1)
    pc = PencilCache(backend="superlu")
    Wr = pc.build_real(M, J, alpha=-2.5, beta=1.0)
    Wc = pc.build_complex(M, J, alpha=-(1.2 + 3.4j), beta=1.0)
    assert Wr.has_canonical_format and Wc.has_canonical_format
    assert Wr.indptr is Wc.indptr and Wr.indices.base is Wc.indices.base
    assert not Wr.indptr.flags.writeable and not Wr.indices.flags.writeable
    assert not np.shares_memory(Wr.data, Wc.data)

    ref_r = (-2.5 * M + J).tocsc()
    ref_c = (-(1.2 + 3.4j) * M.astype(np.complex128) + J.astype(np.complex128)).tocsc()
    assert np.allclose(Wr.toarray(), ref_r.toarray())
    assert np.allclose(Wc.toarray(), ref_c.toarray())


def test_pencil_handles_duplicates_in_M_and_J():
    # Non-canonical CSC with duplicate (0, 0) entries in both M and J
    M = sps.csc_array(
        (np.array([0.4, 0.6, 1.0]), np.array([0, 0, 1], dtype=np.int32), np.array([0, 2, 3], dtype=np.int32)),
        shape=(2, 2),
    )
    J = sps.csc_array(
        (np.array([1.5, -0.5, 2.0, 3.0]), np.array([0, 0, 1, 1], dtype=np.int32), np.array([0, 3, 4], dtype=np.int32)),
        shape=(2, 2),
    )
    pc = PencilCache()
    Wr = pc.build_real(M, J, alpha=-3.0, beta=2.0)
    Wc = pc.build_complex(M, J, alpha=-(1.0 + 2.0j), beta=0.5)
    assert np.allclose(Wr.toarray(), (-3.0 * M + 2.0 * J).toarray())
    assert np.allclose(Wc.toarray(), (-(1.0 + 2.0j) * M.astype(complex) + 0.5 * J.astype(complex)).toarray())


@pytest.mark.skipif(not (KLU_AVAILABLE and KLU_Z_AVAILABLE), reason="libklu complex not available")
def test_pencil_shares_klu_symbolic_between_real_and_complex():
    M, J, rng = _sample_pair(100, seed=2)
    pc = PencilCache(backend="klu")
    lu_r = pc.factor_real(M, J, alpha=-2.0, beta=1.0)
    assert isinstance(lu_r, InPlaceLinearFactor) and not isinstance(lu_r, sp_decomposition)
    sym = pc.cache.symbolic
    assert sym is not None

    lu_c = pc.factor_complex(M, J, alpha=-(1.0 + 2.5j), beta=1.0)
    assert isinstance(lu_c, InPlaceLinearFactor) and not isinstance(lu_c, sp_decomposition)
    assert lu_c.symbolic is sym
    assert pc.cache.symbolic is sym

    b_r = rng.standard_normal(100)
    b_c = rng.standard_normal(100) + 1j * rng.standard_normal(100)
    xr = lu_r.solve(b_r)
    xc = lu_c.solve(b_c)
    assert np.allclose((-2.0 * M + J) @ xr, b_r, atol=1e-10)
    assert np.allclose((-(1.0 + 2.5j) * M + J) @ xc, b_c, atol=1e-10)


def test_pencil_shares_superlu_ordering_and_handles_pattern_change():
    M, J, rng = _sample_pair(80, seed=3)
    pc = PencilCache(backend="superlu")
    lu_r = pc.factor_real(M, J, alpha=-1.5, beta=1.0)
    assert isinstance(lu_r, sp_decomposition)
    ord0 = pc.cache.superlu
    assert ord0 is not None
    lu_c = pc.factor_complex(M, J, alpha=-(0.5 + 1.0j), beta=1.0)
    assert isinstance(lu_c, sp_decomposition)
    assert pc.cache.superlu is ord0

    # Pattern change rebuilds the union cleanly
    J2 = J.copy()
    J2 = (J2 + sps.csc_array(([0.25], ([79], [0])), shape=J.shape)).tocsc()
    pat0 = pc._pattern
    lu_r2 = pc.factor_real(M, J2, alpha=-1.5, beta=1.0)
    assert pc._pattern is not pat0
    b = rng.standard_normal(80)
    assert np.allclose((-1.5 * M + J2) @ lu_r2.solve(b), b, atol=1e-10)

    pc.reset()
    assert pc._pattern.m.indptr is None and pc._pattern.j.indptr is None


def test_pencil_dense_and_csr_fallback():
    M = np.diag([1.0, 0.0, 1.0])
    J = np.array([[2.0, -1.0, 0.0], [1.0, 3.0, -0.5], [0.0, 0.5, 2.0]])
    pc = PencilCache()
    Wr = pc.build_real(M, J, alpha=-2.0, beta=1.0)
    Wc = pc.build_complex(M, J, alpha=-(1.0 + 1.0j), beta=1.0)
    assert pc._pattern is None
    assert np.allclose(Wr, -2.0 * M + J)
    assert np.allclose(Wc, -(1.0 + 1.0j) * M + J)

    # CSR fallback
    Wr_csr = pc.build_real(sps.csr_array(M), sps.csr_array(J), alpha=-2.0, beta=1.0)
    assert Wr_csr.format == "csc"
    assert np.allclose(Wr_csr.toarray(), -2.0 * M + J)


@pytest.mark.skipif(not (KLU_AVAILABLE and KLU_Z_AVAILABLE), reason="libklu complex not available")
def test_radau_uses_shared_klu_symbolic_and_respects_linsolver():
    m = Model()
    m.x = Var('x', 1.0)
    m.y = Var('y', 1.0)
    m.f = Ode('f', -m.x ** 3 + 0.5 * m.y ** 2, m.x)
    m.g = Eqn('g', m.x ** 2 + m.y ** 2 - 2.0)
    dae, y0 = m.create_instance()
    ndae = made_numerical(dae, y0, sparse=True)

    sol_klu = Radau(ndae, [0.0, 10.0], y0, Opt(rtol=1e-6, atol=1e-9, hinit=0.1, linsolver="klu"))
    assert model_cache(ndae).symbolic is not None
    sol_slu = Radau(ndae, [0.0, 10.0], y0, Opt(rtol=1e-6, atol=1e-9, hinit=0.1, linsolver="superlu"))
    assert model_cache(ndae).superlu is not None
    np.testing.assert_allclose(sol_klu.Y[-1], sol_slu.Y[-1], rtol=1e-5, atol=1e-7)


@pytest.mark.skipif(not (KLU_AVAILABLE and KLU_Z_AVAILABLE), reason="libklu complex not available")
def test_pencil_refactor_real_and_complex_reuse_and_ablation():
    from Solverz.solvers.klu_backend import KLU_REFACTOR_AVAILABLE, KLU_Z_REFACTOR_AVAILABLE, klu_refactor

    if not (KLU_REFACTOR_AVAILABLE and KLU_Z_REFACTOR_AVAILABLE):
        pytest.skip("klu_refactor / klu_z_refactor not available")

    M, J, rng = _sample_pair(120, seed=10)
    b_r = rng.standard_normal(120)
    b_c = rng.standard_normal(120) + 1j * rng.standard_normal(120)

    pc_on = PencilCache(backend="klu", use_refactor=True)
    pc_off = PencilCache(backend="klu", use_refactor=False)

    lu_r = lu_c = None
    for k, (ar, ac) in enumerate([(-2.0, -(1.0 + 2.0j)), (-1.8, -(0.9 + 1.9j)), (-2.2, -(1.1 + 2.1j)), (-1.5, -(0.8 + 1.7j))]):
        J_k = J.copy()
        J_k.data *= 1.0 + 0.03 * k
        lu_r = lu_c = None
        lu_r = pc_on.factor_real(M, J_k, alpha=ar, beta=1.0)
        lu_c = pc_on.factor_complex(M, J_k, alpha=ac, beta=1.0)
        ref_r = pc_off.factor_real(M, J_k, alpha=ar, beta=1.0)
        ref_c = pc_off.factor_complex(M, J_k, alpha=ac, beta=1.0)
        np.testing.assert_allclose(lu_r.solve(b_r), ref_r.solve(b_r), rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(lu_c.solve(b_c), ref_c.solve(b_c), rtol=1e-11, atol=1e-11)

    assert pc_on.stats.n_analyze == 1
    assert pc_on.stats.n_factor_real == 1 and pc_on.stats.n_factor_complex == 1
    assert pc_on.stats.n_refactor_real == 3 and pc_on.stats.n_refactor_complex == 3
    assert pc_off.stats.n_refactor == 0 and pc_off.stats.n_factor == 8

    # Multiple live real factors from the same PencilCache do not alias
    lu_r = lu_c = None
    f1 = pc_on.factor_real(M, J, alpha=-1.0, beta=1.0)
    f2 = pc_on.factor_real(M, J, alpha=-5.0, beta=1.0)
    assert f1._num != f2._num
    np.testing.assert_allclose((-1.0 * M + J) @ f1.solve(b_r), b_r, atol=1e-10)
    np.testing.assert_allclose((-5.0 * M + J) @ f2.solve(b_r), b_r, atol=1e-10)
    f1 = f2 = None

    # reset() clears pooled numeric handles
    pc_on.reset()
    f3 = pc_on.factor_real(M, J, alpha=-2.0, beta=1.0)
    assert pc_on.stats.n_factor_real >= 3
    np.testing.assert_allclose((-2.0 * M + J) @ f3.solve(b_r), b_r, atol=1e-10)

    # Large alpha ratio jump (> 5x) triggers force_check even when check_every=16
    M3 = sps.csc_array(np.diag([1.0, 0.0, 0.0]))
    J3_0 = sps.csc_array(np.array([[5.0, 1.0, 0.0], [1.0, 5.0, 1.0], [0.0, 1.0, 5.0]]))
    J3_bad = sps.csc_array(np.array([[1e-10, 1.0, 0.0], [1.0, 1.0, 1.0], [0.0, 1.0, 1.0]]))
    pc_jump = PencilCache(backend="klu", use_refactor=True, rcond_check_every=16, rgrowth_check_every=16)
    f_init = pc_jump.factor_real(M3, J3_0, alpha=1.0, beta=1.0)
    f_init = None
    f_jump = pc_jump.factor_real(M3, J3_bad, alpha=1e-11, beta=1.0)  # ratio << 0.2 forces check
    assert pc_jump.stats.n_fallback >= 1
    b3 = np.array([1.0, 2.0, 3.0])
    np.testing.assert_allclose((1e-11 * M3 + J3_bad) @ f_jump.solve(b3), b3, atol=1e-12)

    # Default PencilCache skips klu_refactor below REFACTOR_MIN_N; explicit use_refactor=True opts in
    pc_tiny_def = PencilCache(backend="klu")
    f_t1 = pc_tiny_def.factor_real(M3, J3_0, alpha=1.0, beta=1.0)
    f_t1 = None
    f_t2 = pc_tiny_def.factor_real(M3, J3_0, alpha=1.1, beta=1.0)
    f_t2 = None
    assert pc_tiny_def.stats.n_factor_real == 2 and pc_tiny_def.stats.n_refactor_real == 0

    pc_tiny_opt = PencilCache(backend="klu", use_refactor=True)
    f_o1 = pc_tiny_opt.factor_real(M3, J3_0, alpha=1.0, beta=1.0)
    f_o1 = None
    f_o2 = pc_tiny_opt.factor_real(M3, J3_0, alpha=1.1, beta=1.0)
    f_o2 = None
    assert pc_tiny_opt.stats.n_factor_real == 1 and pc_tiny_opt.stats.n_refactor_real == 1

    # Radau end-to-end refactor hits (with min_n=0 for 2-var model) and default threshold behavior
    m = Model()
    m.x = Var('x', 1.0)
    m.y = Var('y', 1.0)
    m.f = Ode('f', -m.x ** 3 + 0.5 * m.y ** 2, m.x)
    m.g = Eqn('g', m.x ** 2 + m.y ** 2 - 2.0)
    dae, y0 = m.create_instance()
    ndae = made_numerical(dae, y0, sparse=True)

    # Default REFACTOR_MIN_N bypasses refactor on n=2
    sol_def = Radau(ndae, [0.0, 10.0], y0, Opt(rtol=1e-6, atol=1e-9, hinit=0.1, linsolver="klu"))
    assert model_cache(ndae).stats.n_refactor == 0 and model_cache(ndae).stats.n_factor >= 10

    # Lowering min_n=0 engages both real and complex refactorization with exact parity
    model_cache(ndae).reset_stats()
    with klu_refactor(True, min_n=0):
        sol_on = Radau(ndae, [0.0, 10.0], y0, Opt(rtol=1e-6, atol=1e-9, hinit=0.1, linsolver="klu"))
    st_on = model_cache(ndae).stats.as_dict()
    assert st_on["n_refactor_real"] >= 5 and st_on["n_refactor_complex"] >= 5

    with klu_refactor(False):
        sol_off = Radau(ndae, [0.0, 10.0], y0, Opt(rtol=1e-6, atol=1e-9, hinit=0.1, linsolver="klu"))
    np.testing.assert_allclose(sol_on.Y[-1], sol_off.Y[-1], rtol=1e-7, atol=1e-9)
    np.testing.assert_allclose(sol_def.Y[-1], sol_off.Y[-1], rtol=1e-7, atol=1e-9)

    # Toggling PencilCache.use_refactor dynamically works identically with or without external cache
    pc_tog = PencilCache(backend="klu", use_refactor=False)
    assert not pc_tog.use_refactor
    f_a = pc_tog.factor_real(M, J, alpha=-1.0, beta=1.0)
    f_a = None
    assert pc_tog.stats.n_factor_real == 1 and pc_tog.stats.n_refactor_real == 0
    pc_tog.use_refactor = True
    assert pc_tog.use_refactor
    f_b = pc_tog.factor_real(M, J, alpha=-1.2, beta=1.0)
    f_b = None
    f_c = pc_tog.factor_real(M, J, alpha=-1.4, beta=1.0)
    f_c = None
    assert pc_tog.stats.n_refactor_real == 1
    # Setting use_refactor=None restores deferral to klu_refactor_enabled()
    pc_tog.use_refactor = None
    assert pc_tog.use_refactor is True
    with klu_refactor(False):
        assert pc_tog.use_refactor is False

    # Passing guard kwargs together with an external cache raises ValueError
    with pytest.raises(ValueError, match="external cache"):
        PencilCache(backend="klu", cache=KLUCache(), rcond_tol=1e-6)


@pytest.mark.parametrize("backend", ["superlu", "klu"])
def test_pencil_and_iteration_matrix_catch_inplace_csc_mutations(backend):
    from types import SimpleNamespace
    from Solverz.integrator.linalg import IterationMatrix
    from Solverz.solvers.stats import Stats

    if backend == "klu" and not KLU_AVAILABLE:
        pytest.skip("libklu not available")

    # 1. In-place J.indices mutation on PencilCache (real + complex build & factor)
    M = sps.csc_array(np.eye(2))
    J = sps.csc_array(np.array([[2.0, 0.0], [0.0, 3.0]]))
    b_r = np.array([1.0, -2.0])
    b_c = np.array([1.0 + 0.5j, -2.0 + 1.0j])

    pc = PencilCache(backend=backend)
    pc.factor_real(M, J, alpha=1.0, beta=1.0)
    pc.factor_complex(M, J, alpha=1.0 + 0.5j, beta=1.0)

    J.indices[:] = [1, 0]
    W_r = pc.build_real(M, J, alpha=1.0, beta=1.0)
    W_c = pc.build_complex(M, J, alpha=1.0 + 0.5j, beta=1.0)
    np.testing.assert_allclose(W_r.toarray(), (M + J).toarray(), atol=1e-13)
    np.testing.assert_allclose(W_c.toarray(), ((1.0 + 0.5j) * M + J).toarray(), atol=1e-13)

    x_r = pc.factor_real(M, J, alpha=1.0, beta=1.0).solve(b_r)
    x_c = pc.factor_complex(M, J, alpha=1.0 + 0.5j, beta=1.0).solve(b_c)
    assert np.linalg.norm((M + J) @ x_r - b_r, np.inf) < 1e-12
    assert np.linalg.norm(((1.0 + 0.5j) * M + J) @ x_c - b_c, np.inf) < 1e-12

    # 2. In-place J.indptr + J.indices mutation and M.indices + M.indptr mutation (3x3)
    M3 = sps.csc_array(
        (np.array([1.0, 1.0, 1.0]), np.array([0, 1, 2], dtype=np.int32), np.array([0, 1, 2, 3], dtype=np.int32)),
        shape=(3, 3),
    )
    J3 = sps.csc_array(
        (
            np.array([2.0, 0.5, 3.0, 4.0]),
            np.array([0, 1, 1, 2], dtype=np.int32),
            np.array([0, 2, 3, 4], dtype=np.int32),
        ),
        shape=(3, 3),
    )
    b3 = np.array([1.0, 2.0, -1.5])
    pc3 = PencilCache(backend=backend)
    pc3.factor_real(M3, J3, alpha=1.0, beta=-0.2)

    # Mutate J3.indptr and J3.indices in place (move 2nd entry from col 0 to col 1)
    J3.indptr[:] = [0, 1, 3, 4]
    J3.indices[:] = [0, 0, 1, 2]
    x3 = pc3.factor_real(M3, J3, alpha=1.0, beta=-0.2).solve(b3)
    assert np.linalg.norm((M3 - 0.2 * J3) @ x3 - b3, np.inf) < 1e-12

    # Mutate M3.indptr and M3.indices in place
    M3.indptr[:] = [0, 2, 2, 3]
    M3.indices[:] = [0, 1, 2]
    x3_m = pc3.factor_real(M3, J3, alpha=1.0, beta=-0.2).solve(b3)
    assert np.linalg.norm((M3 - 0.2 * J3) @ x3_m - b3, np.inf) < 1e-12

    # 3. IterationMatrix solve path catches in-place J.indices and J.indptr mutation
    M_im = sps.csc_array(np.eye(3))
    J_im = sps.csc_array(
        (
            np.array([2.0, 0.5, 3.0, 4.0]),
            np.array([0, 1, 1, 2], dtype=np.int32),
            np.array([0, 2, 3, 4], dtype=np.int32),
        ),
        shape=(3, 3),
    )
    integ = SimpleNamespace(
        opts=SimpleNamespace(linsolver=backend, legacy_compat=False),
        dae=SimpleNamespace(),
        n=3,
        stats=Stats("pencil_test"),
    )
    im = IterationMatrix(integ)
    im.factorize(M_im, J_im, 0.1, 1.0)
    J_im.indices[:] = [1, 0, 2, 1]
    J_im.indptr[:] = [0, 1, 3, 4]
    x_im = im.factorize(M_im, J_im, 0.1, 1.0).solve(b3)
    assert np.linalg.norm((M_im - 0.1 * J_im) @ x_im - b3, np.inf) < 1e-12

    # 4. Read-only view of a writeable ndarray or bytearray must NOT take the O(1) fast path
    base_i = np.array([0, 1], dtype=np.int32)
    ro_p = np.array([0, 1, 2], dtype=np.int32)
    ro_p.flags.writeable = False
    view_i = base_i.view()
    view_i.flags.writeable = False
    J_view = sps.csc_array((np.array([2.0, 3.0]), view_i, ro_p), shape=(2, 2))
    pc_v = PencilCache(backend=backend)
    pc_v.factor_real(M, J_view, alpha=1.0, beta=1.0)
    assert pc_v._pattern.j.indptr is None
    base_i[:] = [1, 0]
    x_v = pc_v.factor_real(M, J_view, alpha=1.0, beta=1.0).solve(b_r)
    assert np.linalg.norm((M + J_view) @ x_v - b_r, np.inf) < 1e-12

    ba = bytearray(np.array([0, 1], dtype=np.int32).tobytes())
    ba_i = np.frombuffer(ba, dtype=np.int32)
    ba_i.flags.writeable = False
    J_ba = sps.csc_array((np.array([2.0, 3.0]), ba_i, ro_p), shape=(2, 2))
    pc_ba = PencilCache(backend=backend)
    pc_ba.factor_real(M, J_ba, alpha=1.0, beta=1.0)
    assert pc_ba._pattern.j.indptr is None
    ba[:] = np.array([1, 0], dtype=np.int32).tobytes()
    x_ba = pc_ba.factor_real(M, J_ba, alpha=1.0, beta=1.0).solve(b_r)
    assert np.linalg.norm((M + J_ba) @ x_ba - b_r, np.inf) < 1e-12


def test_pencil_readonly_buffers_keep_o1_fast_path(monkeypatch):
    import Solverz.solvers.pencil as pencil_mod

    orig_eq = pencil_mod._equal_pattern
    calls = []

    def counted(A, indptr, indices):
        calls.append(A)
        return orig_eq(A, indptr, indices)

    monkeypatch.setattr(pencil_mod, "_equal_pattern", counted)

    # 1. Truly read-only owning arrays (and SciPy full-span views) take O(1) path
    m_p = np.array([0, 1, 2], dtype=np.int32)
    m_i = np.array([0, 1], dtype=np.int32)
    j_p = np.array([0, 1, 2], dtype=np.int32)
    j_i = np.array([0, 1], dtype=np.int32)
    for arr in (m_p, m_i, j_p, j_i):
        arr.flags.writeable = False

    M = sps.csc_array((np.array([1.0, 1.0]), m_i, m_p), shape=(2, 2))
    J1 = sps.csc_array((np.array([2.0, 3.0]), j_i, j_p), shape=(2, 2))
    J2 = sps.csc_array((np.array([4.0, 5.0]), j_i[:], j_p), shape=(2, 2))
    assert J2.indices is not J1.indices and J2.indices.base is j_i

    pc = PencilCache(backend="superlu")
    pc.build_real(M, J1)
    assert pc._pattern.m.indptr is not None and pc._pattern.j.indptr is not None
    W = pc.build_real(M, J2)
    assert calls == []
    np.testing.assert_allclose(W.toarray(), (M + J2).toarray(), atol=1e-13)

    # 2. bytes-backed read-only views (as from dill) also take O(1) path
    b_p = np.frombuffer(j_p.tobytes(), dtype=np.int32)
    b_i = np.frombuffer(j_i.tobytes(), dtype=np.int32)
    J_b1 = sps.csc_array((np.array([2.0, 3.0]), b_i, b_p), shape=(2, 2))
    J_b2 = sps.csc_array((np.array([6.0, 7.0]), b_i[:], b_p), shape=(2, 2))
    pc_b = PencilCache(backend="superlu")
    pc_b.build_real(M, J_b1)
    W_b = pc_b.build_real(M, J_b2)
    assert calls == []
    np.testing.assert_allclose(W_b.toarray(), (M + J_b2).toarray(), atol=1e-13)

    # 3. Distinct slices of one read-only buffer do NOT falsely match
    buf = np.array([0, 1, 1, 0], dtype=np.int32)
    buf.flags.writeable = False
    J_s1 = sps.csc_array((np.array([2.0, 3.0]), buf[:2], j_p), shape=(2, 2))
    J_s2 = sps.csc_array((np.array([2.0, 3.0]), buf[2:], j_p), shape=(2, 2))
    pc_s = PencilCache(backend="superlu")
    pc_s.build_real(M, J_s1)
    pat_s1 = pc_s._pattern
    W_s2 = pc_s.build_real(M, J_s2)
    assert pc_s._pattern is not pat_s1 and calls == [J_s2]
    np.testing.assert_allclose(W_s2.toarray(), (M + J_s2).toarray(), atol=1e-13)

    # 4. Re-enabling writeable on a previously frozen buffer drops out of O(1) and catches mutation
    j_i.flags.writeable = True
    j_i[:] = [1, 0]
    W_mut = pc.build_real(M, J1)
    np.testing.assert_allclose(W_mut.toarray(), (M + J1).toarray(), atol=1e-13)


