"""Tests for the EHN-000 PR-1 plugin entry-point seams:

1. ``solverz.build_backend`` (registry, pre-FormJac interception, case-insensitive
   ``'Solarz'``/``'solarz'`` resolution, ``module_printer(..., backend=...)``).
2. ``solverz.linsolver_backend`` (lazy discovery, ``'klu_ctypes'`` preservation,
   ``'klu'`` override, and ``Solarz_klu -> klu_ctypes -> superlu`` fallback).
3. ``solverz.sparse_ops`` (15 named primitive slots, built-in fallbacks,
   entry-point & programmatic overrides, and circular-import / re-entrancy safety).
"""
from __future__ import annotations

import importlib
import importlib.metadata
import os
import subprocess
import sys
import textwrap
from types import SimpleNamespace

import numpy as np
import pytest
import scipy.sparse as sp

import Solverz
from Solverz import (
    BuildBackend,
    Model,
    Ode,
    Param,
    Var,
    available_backends,
    backend,
    get_backend,
    get_build_backend,
    made_numerical,
    module_printer,
    register_build_backend,
    set_backend,
    sin,
    unregister_build_backend,
)
build_be_mod = importlib.import_module("Solverz.code_printer.backend")
from Solverz.code_printer.backend import (
    _reset_build_backend_discovery,
    resolve_backend as resolve_build_backend,
)
from Solverz.num_api.num_eqn import nDAE
import Solverz.solvers.klu_backend as kb
import Solverz.solvers.laesolver as lae_mod
import Solverz.solvers.linalg_backend as linalg_be_mod
from Solverz.solvers.klu_backend import KLU_AVAILABLE, klu_decomposition
from Solverz.solvers.laesolver import (
    LinearSolverCache,
    available_linsolvers,
    get_linsolver,
    get_linsolver_backend,
    linsolver,
    lu_decomposition,
    register_linsolver,
    resolve_backend as resolve_linsolver_backend,
    set_linsolver,
    solve as lae_solve,
    sp_decomposition,
    unregister_linsolver,
)
import Solverz.solvers.sparse_ops as sparse_ops


# --------------------------------------------------------------------------- #
# Test helpers & isolation fixtures
# --------------------------------------------------------------------------- #
class _FakeEntryPoint:
    def __init__(self, name: str, loader):
        self.name = name
        self._loader = loader

    def load(self):
        return self._loader()


def _make_entry_points_patch(group_map: dict[str, list[_FakeEntryPoint]]):
    real_eps = importlib.metadata.entry_points

    def _fake_entry_points(*, group=None):
        if group in group_map:
            return tuple(group_map[group])
        return real_eps(group=group) if group is not None else real_eps()

    return _fake_entry_points


def _decay_dae(k: float = 0.5, x0=(1.0, 2.0)):
    m = Model()
    m.x = Var("x", list(x0))
    m.k = Param("k", k)
    m.f = Ode("f", f=-m.k * m.x + sin(m.x), diff_var=m.x)
    return m.create_instance()


def _spd_csc(n: int = 24, seed: int = 7):
    rng = np.random.default_rng(seed)
    A = (sp.random(n, n, density=0.15, format="csc", random_state=rng) + 6.0 * sp.eye(n, format="csc")).tocsc()
    A.sum_duplicates()
    A.sort_indices()
    return A, rng


@pytest.fixture
def clean_build_registry(monkeypatch):
    prev_backend = get_backend()
    orig_backends = dict(build_be_mod._BACKENDS)
    for k in list(build_be_mod._BACKENDS.keys()):
        if k not in ("inline", "module"):
            build_be_mod._BACKENDS.pop(k, None)
    monkeypatch.setattr(
        importlib.metadata,
        "entry_points",
        _make_entry_points_patch({"solverz.build_backend": []}),
    )
    _reset_build_backend_discovery()
    try:
        yield
    finally:
        build_be_mod._BACKENDS.clear()
        build_be_mod._BACKENDS.update(orig_backends)
        _reset_build_backend_discovery()
        set_backend(prev_backend)


@pytest.fixture
def clean_linsolver_registry(monkeypatch):
    prev_sel = get_linsolver()
    orig_backends = dict(linalg_be_mod._BACKENDS)
    for k in list(linalg_be_mod._BACKENDS.keys()):
        if k not in ("superlu", "klu", "klu_ctypes"):
            linalg_be_mod._BACKENDS.pop(k, None)
    linalg_be_mod._BACKENDS["klu"] = kb._KLU_BACKEND
    linalg_be_mod._BACKENDS["klu_ctypes"] = kb._KLU_CTYPES_BACKEND
    monkeypatch.setattr(
        importlib.metadata,
        "entry_points",
        _make_entry_points_patch({"solverz.linsolver_backend": []}),
    )
    linalg_be_mod._reset_linsolver_discovery()
    try:
        yield
    finally:
        linalg_be_mod._BACKENDS.clear()
        linalg_be_mod._BACKENDS.update(orig_backends)
        linalg_be_mod._reset_linsolver_discovery()
        set_linsolver(prev_sel)


@pytest.fixture
def clean_sparse_ops(monkeypatch):
    monkeypatch.setattr(
        importlib.metadata,
        "entry_points",
        _make_entry_points_patch({"solverz.sparse_ops": []}),
    )
    sparse_ops.reset_sparse_ops()
    try:
        yield
    finally:
        sparse_ops.reset_sparse_ops()


class _MockSolarzBuildBackend:
    """Minimal external build backend honoring the pre-FormJac contract."""

    def __init__(self, name: str = "Solarz", *, available: bool = True, with_render: bool = True):
        self.name = name
        self._available = available
        self.build_calls: list[dict] = []
        self.render_calls: list[dict] = []
        if not with_render:
            self.render_module = None

    def is_available(self) -> bool:
        return self._available

    def build(
        self,
        eqs,
        y,
        *,
        sparse=True,
        output_code=False,
        make_hvp=False,
        name=None,
        directory=None,
        jit=True,
        cse=True,
        shared_intermediates=True,
    ):
        # Verify the pre-FormJac contract directly inside build():
        # eqs.a, eqs.var_address, eqs.EQNs, eqs.PARAM, and eqs.M (DAE property)
        # are ready while eqs.FormJac(y) has NOT yet run (eqs.jac.blocks is empty).
        assert len(eqs.jac.blocks) == 0
        assert eqs.a is not None
        assert eqs.var_address is not None
        assert len(eqs.EQNs) > 0
        assert eqs.PARAM is not None
        M = eqs.M
        self.build_calls.append(
            dict(
                eqs=eqs,
                y=y,
                sparse=sparse,
                output_code=output_code,
                make_hvp=make_hvp,
                name=name,
                directory=directory,
                jit=jit,
                cse=cse,
                shared_intermediates=shared_intermediates,
                M_shape=M.shape,
            )
        )
        p = {k: np.atleast_1d(np.asarray(v.v, dtype=float)) for k, v in eqs.PARAM.items()}

        def F_(t, y_, p_, out=None):
            val = -p_["k"][0] * y_ + np.sin(y_)
            if out is None:
                return val
            np.copyto(out, val)
            return out

        def J_(t, y_, p_):
            return sp.diags(-p_["k"][0] + np.cos(y_), format="csc")

        num = nDAE(M, F_, J_, p)
        if output_code:
            return num, {"F": "# mock Solarz F", "J": "# mock Solarz J"}
        return num

    def render_module(
        self,
        mdl,
        variables,
        name,
        *,
        directory=None,
        jit=True,
        make_hvp=False,
        cse=True,
        shared_intermediates=True,
    ):
        self.render_calls.append(
            dict(
                mdl=mdl,
                variables=variables,
                name=name,
                directory=directory,
                jit=jit,
                make_hvp=make_hvp,
                cse=cse,
                shared_intermediates=shared_intermediates,
            )
        )
        return f"rendered:{name}"


class _MockSolarzKLUFactor:
    def __init__(self, A_csc, counter):
        self._lu = sp.linalg.splu(A_csc.tocsc())
        self._counter = counter

    def solve(self, b):
        self._counter["solve"] += 1
        return self._lu.solve(b)


class _MockSolarzKLUBackend:
    preferred_format = "csc"
    supports_refactor = True

    def __init__(
        self,
        name: str = "Solarz_klu",
        *,
        available: bool = True,
        supports_complex: bool = True,
        fail_with: Exception | None = None,
    ):
        self.name = name
        self._available = available
        self.supports_complex = supports_complex
        self._fail_with = fail_with
        self.counts = {"factor": 0, "solve": 0}

    def is_available(self) -> bool:
        return self._available

    def create_cache(self, **opts) -> LinearSolverCache:
        return LinearSolverCache(**opts)

    def factor(self, A, cache=None, *, use_refactor=None, force_check=False):
        self.counts["factor"] += 1
        if self._fail_with is not None:
            raise self._fail_with
        return _MockSolarzKLUFactor(A, self.counts)


# --------------------------------------------------------------------------- #
# 1. solverz.build_backend seam
# --------------------------------------------------------------------------- #
def test_build_backend_exports_builtins_and_validation(clean_build_registry):
    for sym in (
        "BuildBackend",
        "register_build_backend",
        "unregister_build_backend",
        "available_backends",
        "get_build_backend",
        "set_backend",
        "get_backend",
        "backend",
    ):
        assert sym in Solverz.__all__
        assert hasattr(Solverz, sym)

    avail = available_backends()
    assert "inline" in avail and "module" in avail
    assert isinstance(get_build_backend("inline"), BuildBackend)
    assert isinstance(get_build_backend("module"), BuildBackend)

    with pytest.raises(ValueError, match="cannot unregister"):
        unregister_build_backend("inline")
    with pytest.raises(ValueError, match="cannot unregister"):
        unregister_build_backend("MODULE")
    with pytest.raises(KeyError):
        unregister_build_backend("does_not_exist")
    with pytest.raises(TypeError, match="build"):
        register_build_backend("bad", object())
    with pytest.raises(ValueError, match="non-empty"):
        register_build_backend("   ", _MockSolarzBuildBackend())

    mock = _MockSolarzBuildBackend("Solarz")
    register_build_backend("Solarz", mock)
    with pytest.raises(ValueError, match="already registered"):
        register_build_backend("solarz", mock)

    mock2 = _MockSolarzBuildBackend("Solarz")
    register_build_backend(mock2, overwrite=True)
    assert get_build_backend("Solarz") is mock2
    assert get_build_backend("solarz") is mock2
    assert unregister_build_backend("SOLARZ") is mock2
    assert "solarz" not in available_backends(include_unavailable=True)


def test_build_backend_pre_formjac_interception_and_case_insensitive_resolution(
    clean_build_registry, monkeypatch, tmp_path
):
    mock = _MockSolarzBuildBackend("Solarz")
    ep = _FakeEntryPoint("Solarz", lambda: (lambda: mock))
    _reset_build_backend_discovery()
    monkeypatch.setattr(
        importlib.metadata,
        "entry_points",
        _make_entry_points_patch({"solverz.build_backend": [ep]}),
    )

    # Case-insensitive discovery & lookup for 'Solarz' and 'solarz'
    assert resolve_build_backend("Solarz") == "solarz"
    assert resolve_build_backend("solarz") == "solarz"
    assert get_build_backend("Solarz") is mock
    assert get_build_backend("solarz") is mock
    assert "solarz" in available_backends()

    # Pre-FormJac contract: eqs.FormJac MUST NOT run before BuildBackend.build
    sdae, y0 = _decay_dae(0.5)
    assert len(sdae.jac.blocks) == 0

    def _forbid_formjac(*args, **kwargs):
        raise AssertionError("FormJac must not be called before BuildBackend.build")

    monkeypatch.setattr(sdae, "FormJac", _forbid_formjac)

    dae = made_numerical(
        sdae,
        y0,
        backend="Solarz",
        sparse=True,
        output_code=False,
        make_hvp=False,
        name="demo_model",
        directory=str(tmp_path),
        jit=False,
        cse=False,
        shared_intermediates=False,
    )
    assert len(sdae.jac.blocks) == 0
    assert len(mock.build_calls) == 1
    call = mock.build_calls[0]
    assert call["eqs"] is sdae and call["y"] is y0
    assert call["name"] == "demo_model" and call["directory"] == str(tmp_path)
    assert call["jit"] is False and call["cse"] is False and call["shared_intermediates"] is False
    y = np.array([1.0, 2.0])
    np.testing.assert_allclose(dae.F(0.0, y, dae.p), -0.5 * y + np.sin(y))

    # Context manager + set_backend + lowercase alias + output_code
    with backend("solarz"):
        assert get_backend() == "solarz"
        dae2, code = made_numerical(sdae, y0, output_code=True)
    assert get_backend() == "inline"
    assert len(mock.build_calls) == 2
    assert code["F"] == "# mock Solarz F"
    np.testing.assert_allclose(dae2.F(0.0, y, dae2.p), -0.5 * y + np.sin(y))

    set_backend("Solarz")
    assert get_backend() == "solarz"
    assert resolve_build_backend(None) == "solarz"


def test_build_backend_unavailable_and_broken_entry_point(clean_build_registry, monkeypatch):
    unavail = _MockSolarzBuildBackend("off_be", available=False)

    def _broken_loader():
        raise RuntimeError("boom plugin")

    eps = [
        _FakeEntryPoint("broken_be", _broken_loader),
        _FakeEntryPoint("off_be", lambda: unavail),
    ]
    _reset_build_backend_discovery()
    monkeypatch.setattr(
        importlib.metadata,
        "entry_points",
        _make_entry_points_patch({"solverz.build_backend": eps}),
    )

    with pytest.warns(UserWarning, match="Failed to load build_backend plugin 'broken_be'"):
        avail = available_backends()
    assert "inline" in avail and "module" in avail
    assert "off_be" not in avail
    assert "off_be" in available_backends(include_unavailable=True)

    sdae, y0 = _decay_dae(0.5)
    with pytest.raises(RuntimeError, match="not available"):
        made_numerical(sdae, y0, backend="off_be")


def test_build_backend_reentrancy_and_circular_import_safety(clean_build_registry, monkeypatch):
    discovery_count = {"n": 0}
    mock = _MockSolarzBuildBackend("reent_be")

    def _self_registering_factory():
        # Simulate a plugin factory that imports Solverz.code_printer.backend
        # and inspects/registers on the registry during discovery.
        mod = importlib.import_module("Solverz.code_printer.backend")

        discovery_count["n"] += 1
        mod.register_build_backend("reent_be", mock)
        _ = mod.available_backends()
        return None

    ep = _FakeEntryPoint("reent_be", lambda: _self_registering_factory)
    _reset_build_backend_discovery()
    monkeypatch.setattr(
        importlib.metadata,
        "entry_points",
        _make_entry_points_patch({"solverz.build_backend": [ep]}),
    )

    assert get_build_backend("REENT_BE") is mock
    assert discovery_count["n"] == 1
    assert "reent_be" in available_backends()
    assert discovery_count["n"] == 1


def test_module_printer_backend_delegation_and_builtin_compat(
    clean_build_registry, monkeypatch, tmp_path
):
    mock = _MockSolarzBuildBackend("Solarz")
    register_build_backend("Solarz", mock)
    sdae, y0 = _decay_dae(0.5)

    # Explicit backend='Solarz' and 'solarz' delegate to render_module
    mp1 = module_printer(
        sdae, y0, "mdl_a", directory=str(tmp_path), jit=False, cse=False, backend="Solarz"
    )
    assert mp1.backend == "solarz"
    assert mp1.render() == "rendered:mdl_a"
    assert len(mock.render_calls) == 1
    assert mock.render_calls[0]["name"] == "mdl_a"
    assert mock.render_calls[0]["variables"] == [y0]
    assert mock.render_calls[0]["jit"] is False and mock.render_calls[0]["cse"] is False

    # Global backend context manager makes legacy module_printer(sdae, y0, name) delegate
    with backend("solarz"):
        mp2 = module_printer(sdae, y0, "mdl_b", directory=str(tmp_path))
        assert mp2.backend == "solarz"
        assert mp2.render() == "rendered:mdl_b"
    assert len(mock.render_calls) == 2

    # Built-in default ('inline') preserves py_module_renderer path
    seen_builtin = []

    def _fake_py_renderer(mdl, *variables, **kwargs):
        seen_builtin.append((mdl, variables, kwargs))

    import Solverz.code_printer.make_module as mm_mod

    monkeypatch.setattr(mm_mod, "py_module_renderer", _fake_py_renderer)
    mp_default = module_printer(sdae, y0, "mdl_builtin", directory=str(tmp_path), jit=False)
    assert mp_default.backend == "inline"
    mp_default.render()
    assert len(seen_builtin) == 1 and seen_builtin[0][2]["name"] == "mdl_builtin"

    # External backend without render_module falls back cleanly to py_module_renderer
    no_render = _MockSolarzBuildBackend("build_only", with_render=False)
    register_build_backend("build_only", no_render)
    mp_fb = module_printer(sdae, y0, "mdl_fb", backend="build_only")
    mp_fb.render()
    assert len(seen_builtin) == 2 and seen_builtin[1][2]["name"] == "mdl_fb"

    with pytest.raises(ValueError):
        module_printer(sdae, y0, "bad", backend="nonexistent_be")

    # output_code=True is accepted by module_printer, forwarded only when
    # render_module declares it, and omitted otherwise (no TypeError).
    mp_no_oc = module_printer(
        sdae, y0, "mdl_no_oc", directory=str(tmp_path), backend="Solarz", output_code=True
    )
    assert mp_no_oc.output_code is True
    assert mp_no_oc.render() == "rendered:mdl_no_oc"

    class _OutputCodeAndFallbackBackend(_MockSolarzBuildBackend):
        supports_fallback = True

        def render_module(
            self,
            mdl,
            variables,
            name,
            *,
            directory=None,
            jit=True,
            make_hvp=False,
            cse=True,
            shared_intermediates=True,
            output_code=False,
        ):
            self.render_calls.append(dict(name=name, output_code=output_code))
            return f"rendered_oc:{name}:{output_code}"

    fb_be = _OutputCodeAndFallbackBackend("fb_solarz", available=False)
    register_build_backend("fb_solarz", fb_be)
    assert "fb_solarz" not in available_backends()
    assert "fb_solarz" in available_backends(include_unavailable=True)

    # supports_fallback=True bypasses pre-dispatch RuntimeError in both APIs
    dae_fb = made_numerical(sdae, y0, backend="fb_solarz")
    assert len(fb_be.build_calls) == 1
    assert dae_fb is not None

    mp_oc = module_printer(
        sdae, y0, "mdl_oc", directory=str(tmp_path), backend="fb_solarz", output_code=True
    )
    assert mp_oc.render() == "rendered_oc:mdl_oc:True"
    assert fb_be.render_calls[-1] == {"name": "mdl_oc", "output_code": True}

    # supports_fallback=False still raises RuntimeError in both APIs
    fb_be.supports_fallback = False
    with pytest.raises(RuntimeError, match="not available"):
        made_numerical(sdae, y0, backend="fb_solarz")
    with pytest.raises(RuntimeError, match="not available"):
        module_printer(sdae, y0, "mdl_strict", backend="fb_solarz").render()


def test_solarz_env_var_default_backend_normalization():
    """SOLVERZ_BACKEND=Solarz normalizes to 'solarz' at import time and resolves cleanly."""
    script = textwrap.dedent(
        """
        import importlib.metadata
        from Solverz.code_printer.backend import get_backend, resolve_backend

        assert get_backend() == 'solarz', get_backend()

        class _Stub:
            name = 'Solarz'
            def build(self, eqs, y, **kwargs):
                return ('stub', eqs, y)

        class _EP:
            name = 'Solarz'
            def load(self):
                return _Stub()

        real_eps = importlib.metadata.entry_points
        def _fake_eps(*, group=None):
            if group == 'solverz.build_backend':
                return (_EP(),)
            return real_eps(group=group) if group is not None else real_eps()

        importlib.metadata.entry_points = _fake_eps
        assert resolve_backend() == 'solarz'
        print('OK')
        """
    )
    env = dict(os.environ, SOLVERZ_BACKEND="Solarz")
    r = subprocess.run(
        [sys.executable, "-c", script], env=env, capture_output=True, text=True, check=True
    )
    assert r.stdout.strip().splitlines()[-1] == "OK"


# --------------------------------------------------------------------------- #
# 2. solverz.linsolver_backend seam, 'klu_ctypes', and fallback chain
# --------------------------------------------------------------------------- #
def test_klu_ctypes_registered_and_tracks_klu_availability(clean_linsolver_registry, monkeypatch):
    all_reg = available_linsolvers(include_unavailable=True)
    assert "klu" in all_reg
    assert "klu_ctypes" in all_reg
    assert "superlu" in all_reg
    assert get_linsolver_backend("klu_ctypes") is kb._KLU_CTYPES_BACKEND
    assert ("klu_ctypes" in available_linsolvers()) == KLU_AVAILABLE

    A, rng = _spd_csc(24, seed=1)
    b = rng.standard_normal(24)
    if KLU_AVAILABLE:
        dec = lu_decomposition(A, backend="klu_ctypes")
        assert isinstance(dec, klu_decomposition)
        np.testing.assert_allclose(A @ dec.solve(b), b, atol=1e-11)

    monkeypatch.setattr(lae_mod, "KLU_AVAILABLE", False)
    assert not get_linsolver_backend("klu").is_available()
    assert not get_linsolver_backend("klu_ctypes").is_available()
    assert resolve_linsolver_backend("klu_ctypes") == "superlu"


def test_linsolver_entry_point_klu_override_and_fallback_chain(
    clean_linsolver_registry, monkeypatch
):
    solarz_klu = _MockSolarzKLUBackend("Solarz_klu")

    def _register_solarz_linsolver():
        register_linsolver(solarz_klu, overwrite=True)
        if solarz_klu.is_available():
            register_linsolver(solarz_klu, name="klu", overwrite=True)
        return None

    ep = _FakeEntryPoint("Solarz_klu", lambda: _register_solarz_linsolver)
    linalg_be_mod._reset_linsolver_discovery()
    monkeypatch.setattr(
        importlib.metadata,
        "entry_points",
        _make_entry_points_patch({"solverz.linsolver_backend": [ep]}),
    )

    A, rng = _spd_csc(28, seed=2)
    b = rng.standard_normal(28)

    # First default solve lazily discovers Solarz_klu overriding 'klu'
    set_linsolver("klu")
    assert get_linsolver_backend("klu") is solarz_klu
    assert get_linsolver_backend("Solarz_klu") is solarz_klu
    assert get_linsolver_backend("solarz_klu") is solarz_klu
    assert get_linsolver_backend("klu_ctypes") is kb._KLU_CTYPES_BACKEND

    x = lae_solve(A, b)
    assert solarz_klu.counts["factor"] == 1 and solarz_klu.counts["solve"] == 1
    np.testing.assert_allclose(A @ x, b, atol=1e-11)

    # Explicit 'klu_ctypes' and 'superlu' remain directly selectable
    with linsolver("superlu"):
        dec_su = lu_decomposition(A)
        assert isinstance(dec_su, sp_decomposition)
    if KLU_AVAILABLE:
        with linsolver("klu_ctypes"):
            dec_ct = lu_decomposition(A)
            assert isinstance(dec_ct, klu_decomposition)
        # Setting cache.symbolic works even when 'klu' is overridden by a plugin
        # that has no internal init_cache_state() method
        c = LinearSolverCache()
        c.symbolic = dec_ct.symbolic
        assert c.symbolic is dec_ct.symbolic

    # Unavailability degradation: Solarz_klu (unavailable) -> klu_ctypes -> superlu
    solarz_klu._available = False
    expected_fb = "klu_ctypes" if KLU_AVAILABLE else "superlu"
    assert resolve_linsolver_backend("klu") == expected_fb
    assert resolve_linsolver_backend("Solarz_klu") == expected_fb
    monkeypatch.setattr(lae_mod, "KLU_AVAILABLE", False)
    assert resolve_linsolver_backend("klu") == "superlu"
    monkeypatch.undo()

    # Runtime failure fallback: Solarz_klu raises -> klu_ctypes -> superlu, with no duplicate call
    solarz_klu._available = True
    solarz_klu._fail_with = RuntimeError("native klu failure")
    solarz_klu.counts["factor"] = 0
    dec_fb = lu_decomposition(A, backend="Solarz_klu")
    assert solarz_klu.counts["factor"] == 1  # not retried via 'klu' alias!
    assert isinstance(dec_fb, klu_decomposition if KLU_AVAILABLE else sp_decomposition)
    np.testing.assert_allclose(A @ dec_fb.solve(b), b, atol=1e-11)

    x_fb = lae_solve(A, b, backend="klu")
    assert solarz_klu.counts["factor"] == 2
    np.testing.assert_allclose(A @ x_fb, b, atol=1e-11)

    # When klu_ctypes is also unavailable, falls back all the way to superlu
    monkeypatch.setattr(lae_mod, "KLU_AVAILABLE", False)
    dec_su_fb = lu_decomposition(A, backend="klu")
    assert isinstance(dec_su_fb, sp_decomposition)
    np.testing.assert_allclose(A @ dec_su_fb.solve(b), b, atol=1e-11)


def test_linsolver_entry_point_reentrancy_and_broken_plugin(
    clean_linsolver_registry, monkeypatch
):
    calls = {"n": 0}
    be = _MockSolarzKLUBackend("reent_lin")

    def _reentrant_factory():
        import Solverz.solvers.laesolver as lae

        calls["n"] += 1
        lae.register_linsolver(be)
        _ = lae.available_linsolvers()
        return None

    def _broken_loader():
        raise ImportError("missing shared lib")

    eps = [
        _FakeEntryPoint("broken_lin", _broken_loader),
        _FakeEntryPoint("reent_lin", lambda: _reentrant_factory),
    ]
    linalg_be_mod._reset_linsolver_discovery()
    monkeypatch.setattr(
        importlib.metadata,
        "entry_points",
        _make_entry_points_patch({"solverz.linsolver_backend": eps}),
    )

    with pytest.warns(UserWarning, match="Failed to load linsolver_backend plugin 'broken_lin'"):
        avail = available_linsolvers()
    assert "reent_lin" in avail and "superlu" in avail
    assert calls["n"] == 1
    assert get_linsolver_backend("REENT_LIN") is be
    assert calls["n"] == 1


def test_linsolver_cache_factor_forwards_tol_matching_to_custom_klu_plugin(
    clean_linsolver_registry,
):
    seen_kwargs = []

    class _SolarzKLUWithOpts(_MockSolarzKLUBackend):
        def factor(
            self, A, cache=None, *, use_refactor=None, force_check=False, tol=None, matching=None
        ):
            seen_kwargs.append((tol, matching))
            return super().factor(A, cache=cache, use_refactor=use_refactor, force_check=force_check)

    solarz_be = _SolarzKLUWithOpts("Solarz_klu")
    register_linsolver(solarz_be, overwrite=True)

    A, rng = _spd_csc(16, seed=13)
    b = rng.standard_normal(16)
    cache = LinearSolverCache()

    # Custom KLU plugin accepting tol/matching succeeds (case-insensitive name)
    fac = cache.factor(A, tol=0.01, matching=False, backend="Solarz_klu")
    assert seen_kwargs == [(0.01, False)]
    np.testing.assert_allclose(A @ fac.solve(b), b, atol=1e-11)

    fac2 = cache.factor(A, tol=0.05, backend="solarz_klu")
    assert seen_kwargs == [(0.01, False), (0.05, None)]
    np.testing.assert_allclose(A @ fac2.solve(b), b, atol=1e-11)

    # Built-in SuperLU and plugins without tol/matching continue to reject them
    with pytest.raises(TypeError, match="KLU-specific"):
        cache.factor(A, tol=0.01, backend="superlu")
    with pytest.raises(TypeError, match="KLU-specific"):
        cache.factor(A, matching=False, backend="superlu")

    plain_be = _MockSolarzKLUBackend("plain_no_klu_opts")
    register_linsolver(plain_be, overwrite=True)
    with pytest.raises(TypeError, match="KLU-specific"):
        cache.factor(A, tol=0.01, backend="plain_no_klu_opts")


# --------------------------------------------------------------------------- #
# 3. solverz.sparse_ops seam (all 15 slots + fallbacks + entry_points)
# --------------------------------------------------------------------------- #
_EXPECTED_15_SLOTS = (
    "assemble_w",
    "assemble_adams_bdf",
    "assemble_pencil_real",
    "assemble_pencil_complex",
    "max_product_matching",
    "gather_1d",
    "gather_2d_f",
    "is_strictly_sorted_csc",
    "submatrix_extractor",
    "spmv",
    "spmv_add",
    "ntrp1_into",
    "ntrp2_into",
    "error_norm_into",
    "rosenbrock_stage_prep",
)


def test_sparse_ops_module_has_zero_eager_numba_or_circular_imports():
    """Loading sparse_ops.py in isolation pulls in zero Solverz/Numba dependencies."""
    sparse_ops_path = sparse_ops.__file__
    script = textwrap.dedent(
        f"""
        import importlib.util, sys
        spec = importlib.util.spec_from_file_location('_isolated_sparse_ops', {sparse_ops_path!r})
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        assert len(mod.SPARSE_OP_SLOTS) == 15
        for heavy in (
            'Solverz',
            'Solverz.solvers.pencil',
            'Solverz.solvers.matching',
            'Solverz.solvers.block_lu',
            'numba',
        ):
            assert heavy not in sys.modules, f'unexpected eager import: {{heavy}}'
        print('CLEAN')
        """
    )
    r = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=True)
    assert r.stdout.strip().splitlines()[-1] == "CLEAN"


def test_sparse_ops_all_15_slots_and_builtin_fallbacks(clean_sparse_ops):
    assert sparse_ops.SPARSE_OP_SLOTS == _EXPECTED_15_SLOTS
    assert sparse_ops.active_overrides() == ()
    status = sparse_ops.available_sparse_ops()
    assert set(status.keys()) == set(_EXPECTED_15_SLOTS)
    assert not any(status.values())

    # 1-4: pencil assembly fallbacks
    m_slot = np.array([0, 3], dtype=np.int64)
    m_val = np.array([1.0, 2.0], dtype=np.float64)
    j_slot = np.array([0, 1, 2, 3], dtype=np.int64)
    j_val = np.array([4.0, -1.0, 2.0, 5.0], dtype=np.float64)
    indices = np.array([0, 1, 0, 1], dtype=np.int32)
    j_sum = np.zeros(4, dtype=np.float64)
    w = np.zeros(4, dtype=np.float64)
    rscale = np.zeros(2, dtype=np.float64)

    sparse_ops.get_op("assemble_w")(m_slot, m_val, j_slot, j_val, 0.5, indices, False, j_sum, w, rscale)
    # Row 0: [1 - 2 = -1, -1] -> max 1, rscale=1 -> [-1, -1]; Row 1: [0.5, 2 - 2.5 = -0.5] -> max 0.5, rscale=2 -> [1, -1]
    np.testing.assert_allclose(rscale, [1.0, 2.0])
    np.testing.assert_allclose(w, [-1.0, 1.0, -1.0, -1.0])

    w_bdf = np.zeros(4, dtype=np.float64)
    rs_bdf = np.zeros(2, dtype=np.float64)
    diff_eqn = np.array([True, False], dtype=np.bool_)
    sparse_ops.get_op("assemble_adams_bdf")(
        m_slot, m_val, j_slot, j_val, 0.2, 1.0, diff_eqn, indices, w_bdf, rs_bdf
    )
    assert np.all(np.isfinite(w_bdf)) and np.all(rs_bdf > 0)

    w_real = np.zeros(4, dtype=np.float64)
    sparse_ops.get_op("assemble_pencil_real")(m_slot, m_val, j_slot, j_val, 2.0, -0.5, w_real)
    np.testing.assert_allclose(w_real, [2.0 - 2.0, 0.5, -1.0, 4.0 - 2.5])

    w_cplx = np.zeros(4, dtype=np.complex128)
    sparse_ops.get_op("assemble_pencil_complex")(
        m_slot, m_val, j_slot, j_val, 1.0 + 2.0j, -1.0, w_cplx
    )
    np.testing.assert_allclose(w_cplx, [1.0 + 2.0j - 4.0, 1.0, -2.0, 2.0 + 4.0j - 5.0])

    # 5-8: matching & gather fallbacks
    A_scr = sp.csc_array(np.array([[0.0, 5.0, 0.0], [4.0, 0.0, 0.0], [0.0, 0.0, 3.0]]))
    A_scr.sum_duplicates()
    A_scr.sort_indices()
    perm = sparse_ops.get_op("max_product_matching")(
        A_scr.indptr, A_scr.indices, A_scr.data, 3
    )
    np.testing.assert_array_equal(perm, [1, 0, 2])

    dst1 = np.empty(3, dtype=np.float64)
    sparse_ops.get_op("gather_1d")(np.array([10.0, 20.0, 30.0]), perm, dst1)
    np.testing.assert_array_equal(dst1, [20.0, 10.0, 30.0])

    src2 = np.asfortranarray(np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]))
    dst2 = np.empty((3, 2), dtype=np.float64, order="F")
    sparse_ops.get_op("gather_2d_f")(src2, perm, dst2)
    np.testing.assert_array_equal(dst2, src2[perm])

    assert sparse_ops.get_op("is_strictly_sorted_csc")(3, A_scr.indptr, A_scr.indices) is True

    # 9: submatrix_extractor
    A, rng = _spd_csc(10, seed=9)
    rows = np.array([1, 4, 7], dtype=np.int32)
    cols = np.array([0, 4, 9], dtype=np.int32)
    sub_p, sub_i, gather, shape = sparse_ops.get_op("submatrix_extractor")(A, rows, cols)
    sub = sp.csc_array((A.data[gather], sub_i, sub_p), shape=shape)
    np.testing.assert_allclose(sub.toarray(), A.toarray()[np.ix_(rows, cols)])

    # 10-11: spmv & spmv_add (including in-place aliasing out is y)
    x = rng.standard_normal(10)
    y = rng.standard_normal(10)
    out = np.empty(10)
    assert sparse_ops.get_op("spmv")(A, x, out=out) is out
    np.testing.assert_allclose(out, A @ x, atol=1e-13)
    np.testing.assert_allclose(sparse_ops.get_op("spmv")(A, x), A @ x, atol=1e-13)

    for alpha, beta in ((1.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (2.5, -0.75), (1.0, 0.0)):
        y_alias = y.copy()
        res = sparse_ops.get_op("spmv_add")(A, x, y_alias, alpha=alpha, beta=beta, out=y_alias)
        assert res is y_alias
        np.testing.assert_allclose(res, alpha * (A @ x) + beta * y, atol=1e-13)

    # 12-13: ntrp1_into & ntrp2_into
    y0 = rng.standard_normal(6)
    y1 = rng.standard_normal(6)
    F0 = rng.standard_normal(6)
    F1 = rng.standard_normal(6)
    K = rng.standard_normal((6, 4))
    b_c, c_c, d_c, e_c = [rng.standard_normal(4) for _ in range(4)]
    tau, dt = 0.37, 0.05
    ref_ntrp1 = y0 + tau * dt * (K @ (b_c + (tau - 1.0) * (c_c + tau * (d_c + tau * e_c))))
    out_n1 = np.empty(6)
    sparse_ops.get_op("ntrp1_into")(y0, tau, dt, K, b_c, c_c, d_c, e_c, out_n1)
    np.testing.assert_allclose(out_n1, ref_ntrp1, atol=1e-14)
    # Aliasing safety: out is y0
    y0_alias = y0.copy()
    sparse_ops.get_op("ntrp1_into")(y0_alias, tau, dt, K, b_c, c_c, d_c, e_c, y0_alias)
    np.testing.assert_allclose(y0_alias, ref_ntrp1, atol=1e-14)

    ref_ntrp2 = (
        (1.0 - tau) * y0
        + tau * y1
        + tau * (tau - 1.0) * ((1.0 - 2.0 * tau) * (y1 - y0) + (tau - 1.0) * dt * F0 + tau * dt * F1)
    )
    out_n2 = np.empty(6)
    sparse_ops.get_op("ntrp2_into")(y0, y1, F0, F1, tau, dt, out_n2)
    np.testing.assert_allclose(out_n2, ref_ntrp2, atol=1e-14)

    # 14: error_norm_into (max, rms, legacy, non-finite legacy)
    err_v = np.array([1e-4, -2e-4, 5e-5])
    u = np.array([1.0, -2.0, 0.5])
    uprev = np.array([0.8, -1.5, 1.0])
    w_buf = np.empty(3)
    w2_buf = np.empty(3)
    scale = 1e-6 + 1e-3 * np.maximum(np.abs(u), np.abs(uprev))
    assert sparse_ops.get_op("error_norm_into")(err_v, u, uprev, 1e-3, 1e-6, w_buf, w2_buf, norm="max") == pytest.approx(
        np.max(np.abs(err_v / scale))
    )
    assert sparse_ops.get_op("error_norm_into")(err_v, u, uprev, 1e-3, 1e-6, w_buf, w2_buf, norm="rms") == pytest.approx(
        np.sqrt(np.mean((err_v / scale) ** 2))
    )
    scale_leg = 1e-6 + 1e-3 * np.abs(u)
    assert sparse_ops.get_op("error_norm_into")(err_v, u, uprev, 1e-3, 1e-6, w_buf, norm="legacy") == pytest.approx(
        np.max(np.abs(err_v / scale_leg))
    )
    u_bad = np.array([1.0, np.nan, 0.5])
    assert sparse_ops.get_op("error_norm_into")(err_v, u_bad, uprev, 1e-3, 1e-6, w_buf, norm="legacy") == 1.0e6

    # 15: rosenbrock_stage_prep
    alpha_j = rng.standard_normal(4)
    gt_j = rng.standard_normal(4)
    sum1, sum2, y1_out = np.empty(6), np.empty(6), np.empty(6)
    sparse_ops.get_op("rosenbrock_stage_prep")(K, alpha_j, gt_j, y0, dt, sum1, sum2, y1_out)
    np.testing.assert_allclose(sum1, K @ alpha_j, atol=1e-14)
    np.testing.assert_allclose(sum2, K @ gt_j, atol=1e-14)
    np.testing.assert_allclose(y1_out, y0 + dt * (K @ alpha_j), atol=1e-14)


def test_sparse_ops_entry_point_override_fallback_and_reentrancy(clean_sparse_ops, monkeypatch):
    calls = {"spmv": 0, "factory": 0}

    def _custom_spmv(A, x, out=None):
        calls["spmv"] += 1
        res = (A @ x) * 1.0
        if out is not None:
            np.copyto(out, res)
            return out
        return res

    def _custom_gather(src, idx, dst):
        dst[:] = src[idx]

    def _reentrant_factory():
        import Solverz.solvers.sparse_ops as so

        calls["factory"] += 1
        so.register_sparse_op("spmv", _custom_spmv)
        # Re-entrant inspection must not recurse
        _ = so.available_sparse_ops()
        return {"gather_1d": _custom_gather}

    def _broken_loader():
        raise RuntimeError("broken sparse_ops")

    ns_plugin = SimpleNamespace(is_strictly_sorted_csc=lambda n, indptr, indices: True)
    eps = [
        _FakeEntryPoint("broken_ops", _broken_loader),
        _FakeEntryPoint("Solarz", lambda: _reentrant_factory),
        _FakeEntryPoint("ns_plugin", lambda: ns_plugin),
    ]
    monkeypatch.setattr(
        importlib.metadata,
        "entry_points",
        _make_entry_points_patch({"solverz.sparse_ops": eps}),
    )

    with pytest.warns(UserWarning, match="Failed to load sparse_ops plugin 'broken_ops'"):
        fn = sparse_ops.get_op("spmv")
    assert fn is _custom_spmv
    assert calls["factory"] == 1
    assert sparse_ops.has_override("spmv")
    assert sparse_ops.has_override("gather_1d")
    assert sparse_ops.has_override("is_strictly_sorted_csc")
    assert not sparse_ops.has_override("assemble_w")
    assert set(sparse_ops.active_overrides()) == {"spmv", "gather_1d", "is_strictly_sorted_csc"}

    A, rng = _spd_csc(8, seed=11)
    x = rng.standard_normal(8)
    np.testing.assert_allclose(sparse_ops.get_op("spmv")(A, x), A @ x, atol=1e-13)
    assert calls["spmv"] == 1

    # Unregister restores built-in fallback
    removed = sparse_ops.unregister_sparse_op("spmv")
    assert removed is _custom_spmv
    assert not sparse_ops.has_override("spmv")
    assert sparse_ops.get_op("spmv") is sparse_ops.get_fallback_op("spmv")
    assert calls["factory"] == 1

    # Validation checks
    with pytest.raises(ValueError, match="unknown sparse_ops slot"):
        sparse_ops.get_op("not_a_slot")
    with pytest.raises(ValueError, match="unknown sparse_ops slot"):
        sparse_ops.register_sparse_op("not_a_slot", lambda: None)
    with pytest.raises(TypeError, match="callable"):
        sparse_ops.register_sparse_op("spmv", 123)
    with pytest.raises(ValueError, match="already has an override"):
        sparse_ops.register_sparse_op("gather_1d", _custom_gather, overwrite=False)
