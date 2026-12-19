"""Tests for the pluggable linear-solver backend registry, shared CSC pattern
invariants (fingerprint, MC64 row matching, static CSC->CSR map), and
backend-agnostic :class:`LinearSolverCache` (issue #204)."""
from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp
from scipy.sparse.linalg import splu

import Solverz
from Solverz import (
    Eqn,
    LinearFactor,
    LinearSolverBackend,
    LinearSolverCache,
    Model,
    Ode,
    Opt,
    Radau,
    Rodas4,
    Var,
    available_linsolvers,
    get_linsolver,
    get_linsolver_backend,
    linsolver,
    made_numerical,
    nr_method,
    register_linsolver,
    set_linsolver,
    unregister_linsolver,
)
from Solverz.integrator import init as init_integrator
from Solverz.integrator.options import IntegratorOptions
from Solverz.num_api.num_eqn import nAE
from Solverz.solvers.klu_backend import KLU_AVAILABLE, KLUCache, KLUCacheStats, klu_decomposition
from Solverz.solvers.linalg_backend import InPlaceLinearFactor
from Solverz.solvers.laesolver import (
    CSCPattern,
    CscToCsrMap,
    LinearSolverCacheStats,
    RowMatching,
    compute_row_matching,
    lu_decomposition,
    model_cache,
    prepare_matrix,
    resolve_backend,
    solve as lae_solve,
    sp_decomposition,
)
from Solverz.solvers.pencil import PencilCache


# --------------------------------------------------------------------------- #
# Helpers & mock backends (CSC with solve_into + CSR consuming CscToCsrMap)
# --------------------------------------------------------------------------- #
def _sample_csc(n: int = 40, seed: int = 0, readonly: bool = True):
    rng = np.random.default_rng(seed)
    A = (sp.random(n, n, density=0.12, format="csc", random_state=rng) + sp.eye(n, format="csc") * 6.0).tocsc()
    A.sum_duplicates()
    A.sort_indices()
    if readonly:
        indptr = np.array(A.indptr, dtype=np.int32, copy=True)
        indices = np.array(A.indices, dtype=np.int32, copy=True)
        indptr.flags.writeable = False
        indices.flags.writeable = False
        A = sp.csc_array((A.data.copy(), indices, indptr), shape=(n, n))
        A.has_canonical_format = True
    return A, rng


def _sample_dae():
    m = Model()
    m.x = Var("x", 1.0)
    m.y = Var("y", 1.0)
    m.f = Ode("f", -m.x ** 3 + 0.5 * m.y ** 2, m.x)
    m.g = Eqn("g", m.x ** 2 + m.y ** 2 - 2.0)
    dae, y0 = m.create_instance()
    return made_numerical(dae, y0, sparse=True), y0


def _sample_ae(n: int = 30, seed: int = 11):
    A, rng = _sample_csc(n, seed=seed, readonly=True)
    rhs = rng.standard_normal(n)
    diag = np.flatnonzero(A.indices == np.repeat(np.arange(n, dtype=np.int32), np.diff(A.indptr)))
    base = A.data.copy()

    def F(y, p):
        return A @ y + 0.05 * y ** 3 - rhs

    def J(y, p):
        d = base.copy()
        d[diag] += 0.15 * y ** 2
        Jm = sp.csc_array((d, A.indices, A.indptr), shape=(n, n))
        Jm.has_canonical_format = True
        return Jm

    return nAE(F, J, {}), np.zeros(n, dtype=np.float64)


class _MockCSCState:
    def __init__(self):
        self.pattern: CSCPattern | None = None
        self.symbolic_id: int = 0
        self.numeric_cleared: int = 0
        self.reset_calls: int = 0

    def clear_numeric(self):
        self.numeric_cleared += 1

    def reset(self, *, keep_unmatched_symbolic: bool = False):
        self.clear_numeric()
        self.reset_calls += 1
        if not keep_unmatched_symbolic:
            self.pattern = None


class _MockCSCFactor:
    def __init__(self, A_csc, counter: dict, symbolic_id: int):
        self._lu = splu(A_csc)
        self._counter = counter
        self.symbolic_id = symbolic_id
        self.is_complex = A_csc.data.dtype.kind == "c"

    def solve(self, b):
        self._counter["solve"] += 1
        return self._lu.solve(b)

    def solve_into(self, b, out):
        self._counter["solve_into"] += 1
        x = self._lu.solve(b)
        np.copyto(out, x)
        return out


class _MockCSCBackend:
    """Custom CSC backend implementing LinearSolverBackend + solve_into + shared symbolic hooks."""

    preferred_format = "csc"
    supports_refactor = True

    def __init__(self, name: str = "mock_csc", *, available: bool = True, supports_complex: bool = True):
        self.name = name
        self._available = available
        self.supports_complex = supports_complex
        self.counts = {
            "factor": 0,
            "refactor": 0,
            "analyze": 0,
            "solve": 0,
            "solve_into": 0,
            "seed_hits": 0,
            "publish_hits": 0,
            "rgrowth_seen": [],
        }
        self._next_sym = 1

    def is_available(self) -> bool:
        return self._available

    def create_cache(self, **opts) -> LinearSolverCache:
        return LinearSolverCache(**opts)

    def seed_cache(self, target_cache: LinearSolverCache, shared_cache: LinearSolverCache, n: int) -> None:
        sh_st = shared_cache.get_state(self.name)
        if sh_st is not None and sh_st.pattern is not None:
            tgt = target_cache.get_or_create_state(self.name, _MockCSCState)
            tgt.pattern = sh_st.pattern
            tgt.symbolic_id = sh_st.symbolic_id
            self.counts["seed_hits"] += 1

    def publish_cache(self, source_cache: LinearSolverCache, shared_cache: LinearSolverCache, factor) -> None:
        if isinstance(factor, _MockCSCFactor):
            src_st = source_cache.get_state(self.name)
            if src_st is not None and src_st.pattern is not None:
                sh_st = shared_cache.get_or_create_state(self.name, _MockCSCState)
                sh_st.pattern = src_st.pattern
                sh_st.symbolic_id = src_st.symbolic_id
                self.counts["publish_hits"] += 1

    def factor(self, A, cache: LinearSolverCache = None, *, use_refactor=None, force_check: bool = False):
        A_csc = prepare_matrix(A, self.preferred_format, cache)
        is_complex = A_csc.data.dtype.kind == "c"
        if is_complex and not self.supports_complex:
            raise NotImplementedError("mock_csc real-only")
        sym_id = 0
        if cache is not None:
            self.counts["rgrowth_seen"].append(cache.rgrowth_check_every)
            st = cache.get_or_create_state(self.name, _MockCSCState)
            pat, _ = cache.ensure_pattern(A_csc)
            if st.pattern is None or not st.pattern.matches_matrix(A_csc):
                if st.pattern is not None:
                    cache.stats.n_pattern_reset += 1
                st.pattern = pat
                st.symbolic_id = self._next_sym
                self._next_sym += 1
                cache.stats.n_analyze += 1
                self.counts["analyze"] += 1
                if is_complex:
                    cache.stats.n_factor_complex += 1
                else:
                    cache.stats.n_factor_real += 1
                self.counts["factor"] += 1
            else:
                eff_ref = cache.use_refactor if use_refactor is None else bool(use_refactor)
                if eff_ref:
                    if is_complex:
                        cache.stats.n_refactor_complex += 1
                    else:
                        cache.stats.n_refactor_real += 1
                    self.counts["refactor"] += 1
                else:
                    if is_complex:
                        cache.stats.n_factor_complex += 1
                    else:
                        cache.stats.n_factor_real += 1
                    self.counts["factor"] += 1
            sym_id = st.symbolic_id
        else:
            self.counts["factor"] += 1
        return _MockCSCFactor(A_csc, self.counts, sym_id)


class _MockCSRState:
    def __init__(self):
        self.csr_map: CscToCsrMap | None = None
        self.real_buf: np.ndarray | None = None
        self.complex_buf: np.ndarray | None = None
        self.n_map_builds: int = 0

    def reset(self, *, keep_unmatched_symbolic: bool = False):
        self.real_buf = None
        self.complex_buf = None
        if not keep_unmatched_symbolic:
            self.csr_map = None


class _MockCSRFactor:
    """CSR-backed factor intentionally exposing ONLY .solve(b) (no .solve_into)."""

    def __init__(self, A_csr: sp.csr_array, counter: dict):
        # Solve via dense LU / transpose-splu directly from CSR arrays to verify CSR exactness
        self._csr = A_csr
        self._lu = splu(A_csr.tocsc())
        self._counter = counter

    def solve(self, b):
        self._counter["solve"] += 1
        return self._lu.solve(b)


class _MockCSRBackend:
    """Custom CSR-preferred backend consuming cache.get_csr_map() with zero A.tocsr() calls."""

    preferred_format = "csr"
    supports_complex = True
    supports_refactor = True

    def __init__(self, name: str = "mock_csr"):
        self.name = name
        self.counts = {"factor": 0, "map_builds": 0, "map_reuses": 0, "solve": 0}

    def is_available(self) -> bool:
        return True

    def create_cache(self, **opts) -> LinearSolverCache:
        return LinearSolverCache(**opts)

    def factor(self, A, cache: LinearSolverCache = None, *, use_refactor=None, force_check: bool = False):
        self.counts["factor"] += 1
        if getattr(A, "format", None) == "csr":
            A_csr = A
        elif cache is not None:
            st = cache.get_or_create_state(self.name, _MockCSRState)
            csr_map, changed = cache.get_csr_map(A)
            if st.csr_map is not csr_map:
                st.csr_map = csr_map
                st.n_map_builds += 1
                self.counts["map_builds"] += 1
                cache.stats.n_analyze += 1
            else:
                self.counts["map_reuses"] += 1
            is_complex = A.data.dtype.kind == "c"
            if is_complex:
                if st.complex_buf is None or st.complex_buf.shape[0] != csr_map.nnz:
                    st.complex_buf = np.empty(csr_map.nnz, dtype=np.complex128)
                vals = csr_map.values(A.data, out=st.complex_buf).copy()
                cache.stats.n_factor_complex += 1
            else:
                if st.real_buf is None or st.real_buf.shape[0] != csr_map.nnz:
                    st.real_buf = np.empty(csr_map.nnz, dtype=np.float64)
                vals = csr_map.values(A.data, out=st.real_buf).copy()
                cache.stats.n_factor_real += 1
            A_csr = sp.csr_array((vals, csr_map.indices, csr_map.indptr), shape=csr_map.shape)
            A_csr.has_canonical_format = True
        else:
            A_csr = prepare_matrix(A, "csr", cache=None)
        return _MockCSRFactor(A_csr, self.counts)


class _FailingBackend:
    preferred_format = "csc"
    supports_complex = True
    supports_refactor = False

    def __init__(self, name: str, exc):
        self.name = name
        self._exc = exc
        self.calls = 0

    def is_available(self) -> bool:
        return True

    def create_cache(self, **opts) -> LinearSolverCache:
        return LinearSolverCache(**opts)

    def factor(self, A, cache=None, *, use_refactor=None, force_check=False):
        self.calls += 1
        raise self._exc


@pytest.fixture
def temp_backend():
    registered = []

    def _register(be, *, overwrite: bool = False):
        register_linsolver(be, overwrite=overwrite)
        registered.append(be.name.strip().lower())
        return be

    try:
        yield _register
    finally:
        for name in reversed(registered):
            try:
                unregister_linsolver(name)
            except KeyError:
                pass


# --------------------------------------------------------------------------- #
# 1. Registry, capabilities, top-level exports, and Opt(linsolver=...)
# --------------------------------------------------------------------------- #
def test_registry_defaults_validation_and_exports(temp_backend):
    for name in (
        "register_linsolver",
        "unregister_linsolver",
        "available_linsolvers",
        "get_linsolver_backend",
        "LinearSolverBackend",
        "LinearFactor",
        "LinearSolverCache",
    ):
        assert name in Solverz.__all__
        assert hasattr(Solverz, name)

    avail = available_linsolvers()
    all_reg = available_linsolvers(include_unavailable=True)
    assert "superlu" in avail
    assert "klu" in all_reg
    assert ("klu" in avail) == KLU_AVAILABLE

    slu = get_linsolver_backend("superlu")
    klu = get_linsolver_backend("klu")
    assert isinstance(slu, LinearSolverBackend)
    assert isinstance(klu, LinearSolverBackend)
    assert slu.preferred_format == "csc" and slu.supports_complex and not slu.supports_refactor
    assert klu.preferred_format == "csc" and klu.is_available() == KLU_AVAILABLE

    # Invalid backend registrations rejected
    with pytest.raises(TypeError, match="missing required attribute"):
        register_linsolver(object())

    bad_fmt = _MockCSCBackend("bad_fmt")
    bad_fmt.preferred_format = "coo"
    with pytest.raises(ValueError, match="preferred_format"):
        register_linsolver(bad_fmt)

    be = temp_backend(_MockCSCBackend("Custom_Mock"))
    assert get_linsolver_backend("custom_mock") is be
    assert get_linsolver_backend("CUSTOM_MOCK") is be
    assert "custom_mock" in available_linsolvers()

    # Duplicate rejected unless overwrite=True
    with pytest.raises(ValueError, match="already registered"):
        register_linsolver(_MockCSCBackend("custom_mock"))
    be2 = _MockCSCBackend("custom_mock")
    register_linsolver(be2, overwrite=True)
    assert get_linsolver_backend("custom_mock") is be2

    # Built-in 'superlu' cannot be unregistered; unknown raises KeyError / ValueError
    with pytest.raises(ValueError, match="cannot unregister"):
        unregister_linsolver("superlu")
    with pytest.raises(KeyError):
        unregister_linsolver("does_not_exist")
    with pytest.raises(ValueError):
        get_linsolver_backend("does_not_exist")
    with pytest.raises(ValueError):
        resolve_backend("does_not_exist")

    # Context manager + IntegratorOptions honor custom registered backend
    prev = get_linsolver()
    try:
        with linsolver("custom_mock"):
            assert get_linsolver() == "custom_mock"
            assert resolve_backend() == "custom_mock"
            o = IntegratorOptions.from_opt(Opt(), Rodas4(), [0.0, 1.0])
            assert o.linsolver == "custom_mock"
        assert get_linsolver() == prev
        o2 = IntegratorOptions.from_opt(Opt(linsolver="custom_mock"), Rodas4(), [0.0, 1.0])
        assert o2.linsolver == "custom_mock"
    finally:
        set_linsolver(prev)

    # Unregister removes backend cleanly
    removed = unregister_linsolver("custom_mock")
    assert removed is be2
    assert "custom_mock" not in available_linsolvers(include_unavailable=True)


# --------------------------------------------------------------------------- #
# 2. Ordered degradation & runtime fallback (requested -> klu -> superlu)
# --------------------------------------------------------------------------- #
def test_unavailability_degradation_and_failure_fallback(temp_backend, monkeypatch):
    import Solverz.solvers.laesolver as lae_mod

    A, rng = _sample_csc(35, seed=3)
    b = rng.standard_normal(35)
    Ac = A.astype(np.complex128)
    Ac.data += 1j * 0.25
    bc = b + 1j * rng.standard_normal(35)

    # 1. Unavailable custom backend degrades: requested -> klu (if avail) -> superlu
    temp_backend(_MockCSCBackend("unavail_be", available=False))
    assert "unavail_be" not in available_linsolvers()
    assert "unavail_be" in available_linsolvers(include_unavailable=True)
    expected = "klu" if KLU_AVAILABLE else "superlu"
    assert resolve_backend("unavail_be") == expected
    dec = lu_decomposition(A, backend="unavail_be")
    if KLU_AVAILABLE:
        assert isinstance(dec, InPlaceLinearFactor) and not isinstance(dec, sp_decomposition)
    else:
        assert isinstance(dec, sp_decomposition)
    np.testing.assert_allclose(A @ dec.solve(b), b, atol=1e-11)

    # With KLU also unavailable, degrades all the way to superlu
    monkeypatch.setattr(lae_mod, "KLU_AVAILABLE", False)
    klu_be = get_linsolver_backend("klu")
    monkeypatch.setattr(klu_be, "is_available", lambda: False)
    assert resolve_backend("unavail_be") == "superlu"
    dec_slu = lu_decomposition(A, backend="unavail_be")
    assert isinstance(dec_slu, sp_decomposition)
    np.testing.assert_allclose(A @ dec_slu.solve(b), b, atol=1e-11)
    monkeypatch.undo()

    # 2. Failure fallback on NotImplementedError, OverflowError, RuntimeError
    for idx, exc in enumerate((
        NotImplementedError("unsupported"),
        OverflowError("too large"),
        RuntimeError("device failure"),
    )):
        fbe = temp_backend(_FailingBackend(f"fail_{idx}", exc))
        cache = LinearSolverCache()
        dec_fb = lu_decomposition(A, backend=fbe.name, cache=cache)
        assert fbe.calls == 1
        if KLU_AVAILABLE:
            assert isinstance(dec_fb, InPlaceLinearFactor) and not isinstance(dec_fb, sp_decomposition)
        else:
            assert isinstance(dec_fb, sp_decomposition)
        np.testing.assert_allclose(A @ dec_fb.solve(b), b, atol=1e-11)

        x_fb = lae_solve(A, b, backend=fbe.name, cache=cache)
        assert fbe.calls == 2
        np.testing.assert_allclose(A @ x_fb, b, atol=1e-11)

    # 3. Real-only custom backend serves real matrices and degrades complex cleanly
    real_only = temp_backend(_MockCSCBackend("real_only", supports_complex=False))
    dec_r = lu_decomposition(A, backend="real_only")
    assert isinstance(dec_r, _MockCSCFactor)
    assert real_only.counts["factor"] == 1
    dec_c = lu_decomposition(Ac, backend="real_only")
    assert not isinstance(dec_c, _MockCSCFactor)
    np.testing.assert_allclose(Ac @ dec_c.solve(bc), bc, atol=1e-11)

    # 4. Real A with complex RHS in solve() still succeeds cleanly
    x_rc = lae_solve(A, bc, backend="real_only")
    np.testing.assert_allclose(A @ x_rc, bc, atol=1e-11)

    # 5. Truly singular matrix propagates RuntimeError from final superlu fallback
    A_sing = sp.csc_array(np.array([[1.0, 1.0], [1.0, 1.0]]))
    with pytest.raises(RuntimeError):
        lu_decomposition(A_sing, backend="superlu")
    with pytest.raises(RuntimeError):
        lu_decomposition(A_sing, backend="fail_2")


# --------------------------------------------------------------------------- #
# 3. Shared CSCPattern, RowMatching (MC64), and static CscToCsrMap
# --------------------------------------------------------------------------- #
def test_csc_pattern_o1_fast_path_and_mutation_detection(monkeypatch):
    A, rng = _sample_csc(25, seed=4, readonly=True)
    pat = CSCPattern.from_csc(A)
    assert pat.matches_matrix(A)
    assert not pat.indptr.flags.writeable and not pat.indices.flags.writeable

    # O(1) read-only fast path must NOT call np.array_equal
    eq_calls = []
    orig_eq = np.array_equal

    def _spy_eq(a, b):
        eq_calls.append((a, b))
        return orig_eq(a, b)

    monkeypatch.setattr(np, "array_equal", _spy_eq)
    A_view = sp.csc_array((A.data * 2.0, A.indices[:], A.indptr[:]), shape=A.shape)
    assert pat.matches_matrix(A_view)
    assert eq_calls == []

    # bytes-backed read-only views (dill-style) also take O(1) fast path
    bp = np.frombuffer(A.indptr.tobytes(), dtype=np.int32)
    bi = np.frombuffer(A.indices.tobytes(), dtype=np.int32)
    A_bytes1 = sp.csc_array((A.data.copy(), bi, bp), shape=A.shape)
    A_bytes2 = sp.csc_array((A.data.copy(), bi[:], bp[:]), shape=A.shape)
    pat_b = CSCPattern.from_csc(A_bytes1)
    assert pat_b.matches_matrix(A_bytes2)
    assert eq_calls == []

    # forget_ro forces value check once, then re-caches O(1)
    pat.forget_ro()
    assert pat.matches_matrix(A_view)
    assert len(eq_calls) == 2
    eq_calls.clear()
    assert pat.matches_matrix(A_view)
    assert eq_calls == []
    monkeypatch.undo()

    # Read-only view of writeable base rejected from O(1) and catches mutation
    base_i = np.array([0, 1, 0, 1], dtype=np.int32)
    ro_p = np.array([0, 2, 4], dtype=np.int32)
    ro_p.flags.writeable = False
    v_i = base_i.view()
    v_i.flags.writeable = False
    M_v = sp.csc_array((np.array([2.0, 1.0, 1.0, 3.0]), v_i, ro_p), shape=(2, 2))
    pat_v = CSCPattern.from_csc(M_v)
    assert pat_v._ro_indptr is None and pat_v._ro_indices is None
    assert pat_v.matches_matrix(M_v)
    base_i[1] = 0
    assert not pat_v.matches_matrix(M_v)


def test_shared_row_matching_helper_and_cache():
    # 1. Non-identity scrambled matrix
    A_base, rng = _sample_csc(60, seed=5, readonly=True)
    perm_true = rng.permutation(60)
    A_scr = sp.csc_array(A_base[perm_true])
    A_scr.sum_duplicates()
    A_scr.sort_indices()

    m = compute_row_matching(60, A_scr.indptr, A_scr.indices, A_scr.data)
    assert isinstance(m, RowMatching)
    assert not m.is_identity and m.disable_btf
    assert m.perm is not None and m.indices_p is not None and m.gather is not None
    assert not m.indices_p.flags.writeable and not m.gather.flags.writeable

    # Reconstructed permuted matrix A_p * x = b[perm] matches exact solve
    data_p = m.apply_values(A_scr.data)
    A_p = sp.csc_array((data_p, m.indices_p, A_scr.indptr), shape=A_scr.shape)
    b = rng.standard_normal(60)
    B = np.asfortranarray(rng.standard_normal((60, 3)))
    x = splu(A_p).solve(m.apply_rhs(b))
    X = splu(A_p).solve(m.apply_rhs(B))
    np.testing.assert_allclose(A_scr @ x, b, atol=1e-11)
    np.testing.assert_allclose(A_scr @ X, B, atol=1e-11)

    # 2. Identity short-circuit on sorted vs unsorted diagonally dominant CSC
    m_id = compute_row_matching(60, A_base.indptr, A_base.indices, A_base.data)
    assert m_id.is_identity and m_id.perm is None and m_id.gather is None
    assert m_id.strictly_sorted and not m_id.disable_btf

    # Reverse row order in a column with >=2 entries -> unsorted -> disable_btf=True
    A_uns = A_base.copy()
    for j in range(60):
        lo, hi = int(A_uns.indptr[j]), int(A_uns.indptr[j + 1])
        if hi - lo >= 2:
            A_uns.indices[lo:hi] = A_uns.indices[lo:hi][::-1]
            A_uns.data[lo:hi] = A_uns.data[lo:hi][::-1]
    A_uns.has_sorted_indices = False
    m_uns = compute_row_matching(60, A_uns.indptr, A_uns.indices, A_uns.data)
    assert m_uns.is_identity and not m_uns.strictly_sorted and m_uns.disable_btf

    # 3. Complex data + cache reuse & invalidation on reset
    Ac = A_scr.astype(np.complex128)
    Ac.data += 1j * 0.2
    cache = LinearSolverCache()
    mc1 = cache.get_row_matching(Ac)
    mc2 = cache.get_row_matching(Ac)
    assert mc1 is mc2 and mc1.perm is not None
    cache.reset(keep_unmatched_symbolic=True)
    assert cache._matching is None


def test_static_csc_to_csr_map_exact_parity_across_updates_and_edge_cases():
    # 1. Canonical square CSC across multiple real & complex numeric updates
    A0, rng = _sample_csc(50, seed=6, readonly=True)
    pat = CSCPattern.from_csc(A0)
    cmap = pat.csr_map
    assert pat.csr_map is cmap  # lazy-cached once
    assert not cmap.has_duplicates
    assert not cmap.indptr.flags.writeable and not cmap.indices.flags.writeable

    out_real = np.empty(cmap.nnz, dtype=np.float64)
    out_cplx = np.empty(cmap.nnz, dtype=np.complex128)
    for k in range(4):
        A_k = sp.csc_array((A0.data * (1.0 + 0.1 * k) + rng.normal(0, 0.01, A0.nnz), A0.indices, A0.indptr), shape=A0.shape)
        ref = A_k.tocsr()
        ref.sum_duplicates()
        ref.sort_indices()
        got = cmap.to_csr(A_k, out=out_real)
        assert got.has_canonical_format
        assert got.indptr is cmap.indptr and got.indices.base is cmap.indices
        assert not got.indptr.flags.writeable and not got.indices.flags.writeable
        assert np.array_equal(got.indptr, ref.indptr)
        assert np.array_equal(got.indices, ref.indices)
        assert np.array_equal(got.data, ref.data)

        Ac_k = sp.csc_array((A_k.data + 1j * (0.2 * k + 0.1), A0.indices, A0.indptr), shape=A0.shape)
        ref_c = Ac_k.tocsr()
        ref_c.sum_duplicates()
        ref_c.sort_indices()
        got_c = cmap.to_csr(Ac_k, out=out_cplx)
        assert np.array_equal(got_c.indptr, ref_c.indptr)
        assert np.array_equal(got_c.indices, ref_c.indices)
        assert np.array_equal(got_c.data, ref_c.data)

    # Aliasing and unsafe cast rejected
    with pytest.raises(ValueError, match="share memory"):
        cmap.values(A0.data, out=A0.data)
    with pytest.raises(TypeError, match="safely cast"):
        cmap.values(A0.data.astype(np.complex128), out=out_real)

    # 2. Unsorted CSC columns still emit canonical ascending-column CSR
    A_uns = sp.csc_array(
        (np.array([1.0, 2.0, 3.0, 4.0, 5.0]),
         np.array([2, 0, 1, 2, 0], dtype=np.int32),
         np.array([0, 2, 4, 5], dtype=np.int32)),
        shape=(3, 3),
    )
    cmap_uns = CscToCsrMap(A_uns.shape, A_uns.indptr, A_uns.indices)
    got_uns = cmap_uns.to_csr(A_uns)
    ref_uns = A_uns.tocsr()
    ref_uns.sort_indices()
    assert np.array_equal(got_uns.indptr, ref_uns.indptr)
    assert np.array_equal(got_uns.indices, ref_uns.indices)
    assert np.array_equal(got_uns.data, ref_uns.data)

    # 3. Duplicate (row, col) entries summed identically to SciPy
    A_dup = sp.csc_array(
        (np.array([1.5, 2.5, -0.5, 4.0]),
         np.array([0, 0, 1, 1], dtype=np.int32),
         np.array([0, 3, 4], dtype=np.int32)),
        shape=(2, 2),
    )
    cmap_dup = CscToCsrMap(A_dup.shape, A_dup.indptr, A_dup.indices)
    assert cmap_dup.has_duplicates and cmap_dup.nnz == 3
    got_dup = cmap_dup.to_csr(A_dup)
    ref_dup = A_dup.tocsr()
    ref_dup.sum_duplicates()
    ref_dup.sort_indices()
    assert np.array_equal(got_dup.indptr, ref_dup.indptr)
    assert np.array_equal(got_dup.indices, ref_dup.indices)
    np.testing.assert_allclose(got_dup.data, ref_dup.data, atol=0)

    # 4. Rectangular and empty sparse matrices
    A_rect = sp.random(12, 7, density=0.3, format="csc", random_state=rng)
    cmap_rect = CscToCsrMap(A_rect.shape, A_rect.indptr, A_rect.indices)
    ref_rect = A_rect.tocsr()
    ref_rect.sum_duplicates()
    ref_rect.sort_indices()
    got_rect = cmap_rect.to_csr(A_rect)
    assert np.array_equal(got_rect.indptr, ref_rect.indptr)
    assert np.array_equal(got_rect.indices, ref_rect.indices)
    assert np.array_equal(got_rect.data, ref_rect.data)

    A_empty = sp.csc_array((5, 5), dtype=np.float64)
    cmap_empty = CscToCsrMap(A_empty.shape, A_empty.indptr, A_empty.indices)
    assert cmap_empty.nnz == 0 and cmap_empty.to_csr(A_empty).nnz == 0


# --------------------------------------------------------------------------- #
# 4. End-to-end mock CSC & CSR custom backends across all Solverz solvers
# --------------------------------------------------------------------------- #
def test_mock_csc_backend_end_to_end_across_solvers(temp_backend):
    be = temp_backend(_MockCSCBackend("mock_csc"))

    # A. Direct solve & lu_decomposition (real + complex + multi-RHS + LinearFactor protocol)
    A, rng = _sample_csc(30, seed=20)
    b = rng.standard_normal(30)
    B = np.asfortranarray(rng.standard_normal((30, 3)))
    Ac = A.astype(np.complex128)
    Ac.data += 1j * 0.15
    bc = b + 1j * rng.standard_normal(30)

    cache = LinearSolverCache(use_refactor=True)
    f_r = lu_decomposition(A, backend="mock_csc", cache=cache)
    f_c = lu_decomposition(Ac, backend="mock_csc", cache=cache)
    assert isinstance(f_r, LinearFactor) and isinstance(f_c, LinearFactor)
    assert f_r.symbolic_id == f_c.symbolic_id  # shared pattern/symbolic across real & complex
    assert cache.stats.n_analyze == 1
    assert cache.stats.n_factor_real == 1 and cache.stats.n_refactor_complex == 1
    np.testing.assert_allclose(A @ f_r.solve(b), b, atol=1e-11)
    np.testing.assert_allclose(A @ f_r.solve(B), B, atol=1e-11)
    np.testing.assert_allclose(Ac @ f_c.solve(bc), bc, atol=1e-11)
    np.testing.assert_allclose(A @ lae_solve(A, b, backend="mock_csc", cache=cache), b, atol=1e-11)

    # B. PencilCache (real & complex share one symbolic + reset)
    M = sp.diags(np.ones(30), format="csc")
    pc = PencilCache(backend="mock_csc", use_refactor=True)
    pr = pc.factor_real(M, A, alpha=-2.0, beta=1.0)
    pcx = pc.factor_complex(M, A, alpha=-(1.0 + 2.0j), beta=1.0)
    assert pr.symbolic_id == pcx.symbolic_id
    assert pc.stats.n_analyze == 1
    np.testing.assert_allclose((-2.0 * M + A) @ pr.solve(b), b, atol=1e-11)
    np.testing.assert_allclose((-(1.0 + 2.0j) * M + A) @ pcx.solve(bc), bc, atol=1e-11)
    pc.reset()
    assert pc.cache.get_state("mock_csc").reset_calls == 1

    # C. nr_method
    ae, x0 = _sample_ae(30, seed=21)
    sol_nr_mock = nr_method(ae, x0.copy(), Opt(ite_tol=1e-10, linsolver="mock_csc"))
    sol_nr_ref = nr_method(ae, x0.copy(), Opt(ite_tol=1e-10, linsolver="superlu"))
    assert sol_nr_mock.stats.succeed
    np.testing.assert_allclose(sol_nr_mock.y, sol_nr_ref.y, rtol=1e-10, atol=1e-10)
    assert model_cache(ae).get_state("mock_csc") is not None

    # D. Rodas4 (IterationMatrix + Factorization.solve_into protocol + seed/publish cache sharing)
    ndae, y0 = _sample_dae()
    be.counts["solve"] = 0
    be.counts["solve_into"] = 0
    be.counts["seed_hits"] = 0
    be.counts["publish_hits"] = 0
    sol_rodas_1 = Rodas4()(ndae, [0.0, 5.0], y0, Opt(rtol=1e-6, atol=1e-9, linsolver="mock_csc"))
    sol_rodas_ref = Rodas4()(ndae, [0.0, 5.0], y0, Opt(rtol=1e-6, atol=1e-9, linsolver="superlu"))
    assert be.counts["solve_into"] > 0 and be.counts["solve"] == 0  # protocol detected solve_into!
    assert be.counts["publish_hits"] > 0
    np.testing.assert_allclose(sol_rodas_1.Y[-1], sol_rodas_ref.Y[-1], rtol=1e-6, atol=1e-8)

    # Second Rodas4 call seeds symbolic state from model_cache(ndae) via backend hook
    integ2 = init_integrator(ndae, [0.0, 5.0], y0, opt=Opt(rtol=1e-6, atol=1e-9, linsolver="mock_csc"))
    assert be.counts["seed_hits"] == 1
    assert integ2.linalg.cache.get_state("mock_csc").symbolic_id == model_cache(ndae).get_state("mock_csc").symbolic_id
    sol_rodas_2 = integ2.solve()
    np.testing.assert_allclose(sol_rodas_2.Y[-1], sol_rodas_1.Y[-1], atol=1e-13)

    # E. Radau (real + complex pencils + scoped rgrowth_check_every=5 restored to 1)
    ndae_r, y0_r = _sample_dae()
    pre = model_cache(ndae_r)
    assert pre.rgrowth_check_every == 1
    be.counts["rgrowth_seen"].clear()
    sol_radau_mock = Radau(ndae_r, [0.0, 5.0], y0_r, Opt(rtol=1e-6, atol=1e-9, hinit=0.1, linsolver="mock_csc"))
    sol_radau_ref = Radau(ndae_r, [0.0, 5.0], y0_r, Opt(rtol=1e-6, atol=1e-9, hinit=0.1, linsolver="superlu"))
    assert be.counts["rgrowth_seen"] and all(v == 5 for v in be.counts["rgrowth_seen"])
    assert model_cache(ndae_r) is pre and pre.rgrowth_check_every == 1
    np.testing.assert_allclose(sol_radau_mock.Y[-1], sol_radau_ref.Y[-1], rtol=1e-5, atol=1e-7)


def test_mock_csr_backend_end_to_end_reuses_static_csr_map(temp_backend, monkeypatch):
    be = temp_backend(_MockCSRBackend("mock_csr"))

    # A. Direct solve & lu_decomposition + PencilCache with real & complex sharing ONE CscToCsrMap
    A, rng = _sample_csc(35, seed=30)
    b = rng.standard_normal(35)
    bc = b + 1j * rng.standard_normal(35)
    M = sp.diags(np.ones(35), format="csc")

    pc = PencilCache(backend="mock_csr")
    for k in range(3):
        fr = pc.factor_real(M, A, alpha=-(2.0 + 0.1 * k), beta=1.0)
        fc = pc.factor_complex(M, A, alpha=-(1.0 + 0.1 * k + 2.0j), beta=1.0)
        np.testing.assert_allclose((-(2.0 + 0.1 * k) * M + A) @ fr.solve(b), b, atol=1e-11)
        np.testing.assert_allclose((-(1.0 + 0.1 * k + 2.0j) * M + A) @ fc.solve(bc), bc, atol=1e-11)
    # 6 factorizations (3 real + 3 complex) -> CscToCsrMap built ONCE, reused 5 times!
    assert be.counts["map_builds"] == 1
    assert be.counts["map_reuses"] == 5

    # Verify prepare_matrix uses cache.as_csr() without calling A.tocsr()
    cache = LinearSolverCache()
    _ = prepare_matrix(A, "csr", cache=cache)

    def _forbid_tocsr(self, *args, **kwargs):
        raise AssertionError("A.tocsr() must not be called when CscToCsrMap is cached")

    monkeypatch.setattr(sp.csc_array, "tocsr", _forbid_tocsr)
    A2 = sp.csc_array((A.data * 1.25, A.indices, A.indptr), shape=A.shape)
    A2.has_canonical_format = True
    csr2 = prepare_matrix(A2, "csr", cache=cache)
    monkeypatch.undo()
    ref2 = A2.tocsr()
    ref2.sort_indices()
    assert np.array_equal(csr2.indptr, ref2.indptr)
    assert np.array_equal(csr2.indices, ref2.indices)
    assert np.array_equal(csr2.data, ref2.data)

    # B. nr_method
    ae, x0 = _sample_ae(35, seed=31)
    builds_before = be.counts["map_builds"]
    sol_nr_csr = nr_method(ae, x0.copy(), Opt(ite_tol=1e-10, linsolver="mock_csr"))
    sol_nr_ref = nr_method(ae, x0.copy(), Opt(ite_tol=1e-10, linsolver="superlu"))
    assert sol_nr_csr.stats.succeed
    assert be.counts["map_builds"] == builds_before + 1  # single map build across all Newton iters
    np.testing.assert_allclose(sol_nr_csr.y, sol_nr_ref.y, rtol=1e-10, atol=1e-10)

    # C. Rodas4 (tests Factorization fallback to .solve when .solve_into is absent)
    ndae, y0 = _sample_dae()
    builds_before = be.counts["map_builds"]
    sol_rodas_csr = Rodas4()(ndae, [0.0, 5.0], y0, Opt(rtol=1e-6, atol=1e-9, linsolver="mock_csr"))
    sol_rodas_ref = Rodas4()(ndae, [0.0, 5.0], y0, Opt(rtol=1e-6, atol=1e-9, linsolver="superlu"))
    assert be.counts["map_builds"] == builds_before + 1
    np.testing.assert_allclose(sol_rodas_csr.Y[-1], sol_rodas_ref.Y[-1], rtol=1e-6, atol=1e-8)

    # D. Radau (real + complex CSR pencils sharing one CscToCsrMap)
    ndae_r, y0_r = _sample_dae()
    builds_before = be.counts["map_builds"]
    sol_radau_csr = Radau(ndae_r, [0.0, 5.0], y0_r, Opt(rtol=1e-6, atol=1e-9, hinit=0.1, linsolver="mock_csr"))
    sol_radau_ref = Radau(ndae_r, [0.0, 5.0], y0_r, Opt(rtol=1e-6, atol=1e-9, hinit=0.1, linsolver="superlu"))
    assert be.counts["map_builds"] == builds_before + 1
    assert model_cache(ndae_r).rgrowth_check_every == 1
    np.testing.assert_allclose(sol_radau_csr.Y[-1], sol_radau_ref.Y[-1], rtol=1e-5, atol=1e-7)


# --------------------------------------------------------------------------- #
# 5. Multi-backend cache coexistence & KLUCache backward compatibility
# --------------------------------------------------------------------------- #
def test_multi_backend_cache_coexistence_and_klucache_compat(temp_backend):
    be_csc = temp_backend(_MockCSCBackend("coex_csc"))
    be_csr = temp_backend(_MockCSRBackend("coex_csr"))

    assert KLUCache is LinearSolverCache
    assert KLUCacheStats is LinearSolverCacheStats

    class _DummyModel:
        pass

    mdl = _DummyModel()
    cache = model_cache(mdl)
    assert isinstance(cache, LinearSolverCache) and isinstance(cache, KLUCache)
    assert mdl._klu_cache is cache

    A, rng = _sample_csc(30, seed=40)
    b = rng.standard_normal(30)

    # All backends share one LinearSolverCache and one CSCPattern cleanly
    for name in ("superlu", "coex_csc", "coex_csr") + (("klu",) if KLU_AVAILABLE else ()):
        x = lae_solve(A, b, backend=name, cache=cache)
        np.testing.assert_allclose(A @ x, b, atol=1e-11)

    assert cache.superlu is not None
    assert cache.get_state("coex_csc") is not None
    assert cache.get_state("coex_csr") is not None
    if KLU_AVAILABLE:
        assert cache.symbolic is not None
        assert cache.symbolic.pattern is cache.pattern
    assert cache.superlu.pattern is cache.pattern
    assert cache.get_state("coex_csr").csr_map is cache.pattern.csr_map

    # reset(keep_unmatched_symbolic=True) drops superlu & clears numeric while keeping unmatched KLU/mock symbolic
    sym_before = cache.symbolic
    cache.reset(keep_unmatched_symbolic=True)
    assert cache.superlu is None
    assert cache.get_state("coex_csc").reset_calls == 1
    if KLU_AVAILABLE:
        assert cache.symbolic is sym_before

    # Full reset() drops all symbolic state
    cache.reset(keep_unmatched_symbolic=False)
    assert cache.symbolic is None
    assert cache.superlu is None
    assert cache.pattern is None


def test_edge_cases_solve_failure_fallback_real_only_radau_and_validation(temp_backend):
    # 1. Backend whose .factor() succeeds but .solve(b) raises RuntimeError falls back in lae_solve
    class _BadSolveFactor:
        def solve(self, b):
            raise RuntimeError("solve exploded")

    class _BadSolveBackend:
        name = "bad_solve"
        preferred_format = "csc"
        supports_complex = True
        supports_refactor = False

        def is_available(self):
            return True

        def create_cache(self, **opts):
            return LinearSolverCache(**opts)

        def factor(self, A, cache=None, *, use_refactor=None, force_check=False):
            return _BadSolveFactor()

    temp_backend(_BadSolveBackend())
    A, rng = _sample_csc(20, seed=50)
    b = rng.standard_normal(20)
    x = lae_solve(A, b, backend="bad_solve")
    np.testing.assert_allclose(A @ x, b, atol=1e-11)

    # 2. Radau with a real-only custom backend uses custom for real pencil and degrades complex cleanly
    real_only = temp_backend(_MockCSCBackend("radau_real_only", supports_complex=False))
    ndae, y0 = _sample_dae()
    sol_ro = Radau(ndae, [0.0, 2.0], y0, Opt(rtol=1e-5, atol=1e-8, hinit=0.1, linsolver="radau_real_only"))
    sol_ref = Radau(ndae, [0.0, 2.0], y0, Opt(rtol=1e-5, atol=1e-8, hinit=0.1, linsolver="superlu"))
    assert real_only.counts["factor"] + real_only.counts["refactor"] >= 1
    assert model_cache(ndae).rgrowth_check_every == 1
    np.testing.assert_allclose(sol_ro.Y[-1], sol_ref.Y[-1], rtol=1e-5, atol=1e-7)

    # 3. PencilCache forwards guard kwargs to custom backend create_cache and rejects external cache + guards
    be = temp_backend(_MockCSCBackend("guard_be"))
    pc = PencilCache(backend="guard_be", rcond_tol=1e-9, rgrowth_check_every=7, refactor_min_n=12)
    assert pc.cache.rcond_tol == 1e-9 and pc.cache.rgrowth_check_every == 7 and pc.cache.refactor_min_n == 12
    with pytest.raises(ValueError, match="external cache"):
        PencilCache(backend="guard_be", cache=LinearSolverCache(), rgrowth_check_every=3)

    # 4. LinearSolverCache.factor() routes through custom backend and KLU-specific kwargs
    c = LinearSolverCache()
    fac = c.factor(A, backend="guard_be")
    assert isinstance(fac, _MockCSCFactor)
    np.testing.assert_allclose(A @ fac.solve(b), b, atol=1e-11)
    if KLU_AVAILABLE:
        fac_klu = c.factor(A, tol=0.5, matching=False)
        assert isinstance(fac_klu, InPlaceLinearFactor) and not isinstance(fac_klu, sp_decomposition)
        np.testing.assert_allclose(A @ fac_klu.solve(b), b, atol=1e-11)

    # 5. Malformed CSC rejected by CscToCsrMap and CSCPattern
    with pytest.raises(ValueError):
        CscToCsrMap((2, 2), np.array([0, 1], dtype=np.int32), np.array([0], dtype=np.int32))
    with pytest.raises(ValueError):
        CscToCsrMap((2, 2), np.array([0, 1, 1], dtype=np.int32), np.array([5], dtype=np.int32))
    with pytest.raises(ValueError, match="indptr\\[0\\]"):
        CscToCsrMap((2, 1), np.array([1, 3], dtype=np.int32), np.array([0, 1, 0], dtype=np.int32))
    with pytest.raises(ValueError, match="non-decreasing"):
        CscToCsrMap((2, 2), np.array([0, 2, 1], dtype=np.int32), np.array([0, 1], dtype=np.int32))
    with pytest.raises(ValueError):
        CSCPattern((2, 2), -1, np.array([0, 0, 0], dtype=np.int32), np.array([], dtype=np.int32))
    cmap = CscToCsrMap(A.shape, A.indptr, A.indices)
    with pytest.raises(ValueError):
        cmap.values(np.zeros(1))


def test_audit_regressions_refactor_sync_matching_bounds_cache_state_and_pencil(temp_backend):
    import Solverz.solvers.klu_backend as kb
    from Solverz.solvers.linalg_backend import refactor_enabled, refactor_min_n, set_default_refactor

    # 1. Single KLUBackend registration (ctypes backend registered under 'klu_ctypes',
    #    and under 'klu' unless an external plugin such as Solarz_klu overrides 'klu')
    assert get_linsolver_backend("klu_ctypes") is kb._KLU_CTYPES_BACKEND
    if "solarz_klu" not in available_linsolvers(include_unavailable=True):
        assert get_linsolver_backend("klu") is kb._KLU_BACKEND

    # 2. set_default_refactor(True, min_n=17) keeps _factor_with_cache in sync with refactor_min_n()
    if KLU_AVAILABLE and kb.KLU_REFACTOR_AVAILABLE:
        orig_en = refactor_enabled()
        orig_min = refactor_min_n()
        try:
            set_default_refactor(True, min_n=17)
            c_sync = LinearSolverCache()
            assert c_sync.refactor_min_n == 17 and kb.klu_refactor_min_n() == 17
            A30, rng = _sample_csc(30, seed=60)
            b30 = rng.standard_normal(30)
            lae_solve(A30, b30, backend="klu", cache=c_sync)
            lae_solve(A30, b30, backend="klu", cache=c_sync)
            assert c_sync.stats.n_factor_real == 1 and c_sync.stats.n_refactor_real == 1
        finally:
            kb.set_klu_refactor(orig_en, min_n=orig_min)

    # 3. RowMatching.apply_values & apply_rhs validate aliasing, shapes, writeability, and dtypes
    A3 = sp.csc_array(
        np.array([[1.0, 10.0, 0.0], [10.0, 1.0, 0.0], [0.0, 1.0, 10.0]], dtype=np.float64)
    )
    A3.sum_duplicates()
    A3.sort_indices()
    m3 = compute_row_matching(3, A3.indptr, A3.indices, A3.data)
    assert m3.perm is not None and m3.gather is not None

    # Aliasing (exact & overlapping view), wrong length, read-only, unsafe cast in apply_values
    d_work = A3.data.copy()
    with pytest.raises(ValueError, match="share memory"):
        m3.apply_values(d_work, out=d_work)
    big = np.concatenate([d_work, np.zeros(2)])
    with pytest.raises(ValueError, match="share memory"):
        m3.apply_values(big[:d_work.size], out=big[:d_work.size])
    with pytest.raises(ValueError):
        m3.apply_values(d_work[:2])
    with pytest.raises(ValueError):
        m3.apply_values(d_work, out=np.empty(d_work.size + 2))
    ro_vals = np.empty_like(d_work)
    ro_vals.flags.writeable = False
    with pytest.raises(ValueError):
        m3.apply_values(d_work, out=ro_vals)
    with pytest.raises(TypeError, match="safely cast"):
        m3.apply_values(d_work.astype(np.complex128), out=np.empty(d_work.size, dtype=np.float64))

    # Aliasing, wrong length/shape, read-only, unsafe cast in apply_rhs (1D and 2D)
    b3 = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    with pytest.raises(ValueError, match="share memory"):
        m3.apply_rhs(b3, out=b3)
    with pytest.raises(ValueError, match="leading dimension"):
        m3.apply_rhs(np.ones(2))
    with pytest.raises(ValueError):
        m3.apply_rhs(b3, out=np.empty(5))
    ro_b = np.empty(3, dtype=np.float64)
    ro_b.flags.writeable = False
    with pytest.raises(ValueError):
        m3.apply_rhs(b3, out=ro_b)
    with pytest.raises(TypeError, match="safely cast"):
        m3.apply_rhs(b3.astype(np.complex128), out=np.empty(3, dtype=np.float64))
    B32 = np.asfortranarray(np.ones((3, 2), dtype=np.float64))
    with pytest.raises(ValueError):
        m3.apply_rhs(B32, out=np.empty((4, 2), dtype=np.float64, order="F"))
    ro_B = np.empty((3, 2), dtype=np.float64, order="F")
    ro_B.flags.writeable = False
    with pytest.raises(ValueError):
        m3.apply_rhs(B32, out=ro_B)

    # Identity/no-op matching still validates out shape and writeability
    m_empty = RowMatching()
    assert m_empty.apply_values(d_work, out=d_work) is d_work
    with pytest.raises(ValueError):
        m_empty.apply_values(d_work, out=ro_vals)
    with pytest.raises(ValueError):
        m_empty.apply_rhs(b3, out=ro_b)

    # 4. LinearSolverCache.factor(A, tol=..., backend="klu"/"klu_ctypes") preserves tol and rejects non-KLU tol/matching
    if KLU_AVAILABLE:
        c_tol = LinearSolverCache()
        dec_tol = c_tol.factor(A3, tol=0.25, backend="klu_ctypes")
        assert dec_tol._common.tol == 0.25
        dec_tol_up = c_tol.factor(A3, tol=0.5, backend="KLU_CTYPES")
        assert dec_tol_up._common.tol == 0.5
        dec_tol_active = LinearSolverCache().factor(A3, tol=0.25, backend="klu")
        np.testing.assert_allclose(A3 @ dec_tol_active.solve(b3), b3, atol=1e-11)
    with pytest.raises(TypeError, match="KLU-specific"):
        LinearSolverCache().factor(A3, tol=0.25, backend="superlu")
    with pytest.raises(TypeError, match="KLU-specific"):
        LinearSolverCache().factor(A3, matching=False, backend="superlu")

    # 5. cache.symbolic setter updates cache.pattern & clears stale matching; set_state clears replaced state
    if KLU_AVAILABLE:
        A_p1 = sp.csc_array(np.diag([2.0, 3.0]))
        A_p2 = sp.csc_array(np.array([[2.0, 1.0], [1.0, 3.0]]))
        c_sym = LinearSolverCache()
        d1 = klu_decomposition(A_p1)
        d2 = klu_decomposition(A_p2)
        c_sym.symbolic = d1.symbolic
        c_sym.get_row_matching(A_p1)
        assert c_sym.pattern is d1.symbolic.pattern and c_sym.pattern.nnz == 2
        assert c_sym._matching is not None
        c_sym.symbolic = d2.symbolic
        assert c_sym.pattern is d2.symbolic.pattern and c_sym.pattern.nnz == 4
        assert c_sym._matching is None

    c_st = LinearSolverCache()
    st1 = _MockCSCState()
    st2 = _MockCSCState()
    c_st.set_state("slot", st1)
    c_st.set_state("slot", st1)  # same object -> no redundant clear
    assert st1.numeric_cleared == 0
    c_st.set_state("slot", st2)  # replacing with new object clears old numeric handles
    assert st1.numeric_cleared == 1 and c_st.get_state("slot") is st2

    # 6. PencilCache(backend=None) invokes active backend's create_cache() under with linsolver(...)
    created = []

    class _TrackingCacheBackend(_MockCSCBackend):
        def create_cache(self, **opts):
            c = super().create_cache(**opts)
            created.append((opts, c))
            return c

    temp_backend(_TrackingCacheBackend("track_be"))
    with linsolver("track_be"):
        pc = PencilCache()
    assert len(created) == 1
    assert created[0][1] is pc.cache
    assert created[0][0]["rgrowth_check_every"] == 5


