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
    assert isinstance(lu_r, klu_decomposition)
    sym = pc.cache.symbolic
    assert sym is not None

    lu_c = pc.factor_complex(M, J, alpha=-(1.0 + 2.5j), beta=1.0)
    assert isinstance(lu_c, klu_z_decomposition)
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
