"""Tests for Opt(solver_backend=...) C++ passthrough hooks and standalone fallback (EHN-006)."""
from __future__ import annotations

import sys
import warnings

import numpy as np
import pytest
from scipy.sparse import csc_array

from Solverz import (
    Eqn,
    Model,
    Ode,
    Opt,
    Param,
    Radau,
    Rodas,
    Var,
    backward_euler,
    implicit_trapezoid,
    made_numerical,
    nr_method,
    ode15s,
)
from Solverz.integrator import (
    Algorithm,
    ImplicitEuler,
    Rodas4,
    Rodas5P,
    Trapezoid,
    solve as integ_solve,
)
from Solverz.solvers import _solver_backend
from Solverz.solvers.laesolver import LinearSolverCache, lu_decomposition


def _build_ae(backend_name: str, tmp_path=None):
    m = Model()
    m.x = Var("x", [1.2, 0.8])
    m.a = Param("a", [2.0, 3.0])
    m.f1 = Eqn("f1", m.x[0] ** 2 + m.x[1] - m.a[0])
    m.f2 = Eqn("f2", m.x[0] + m.x[1] ** 2 - m.a[1])
    ae, y0 = m.create_instance()
    kw = {"directory": str(tmp_path)} if tmp_path is not None and backend_name == "Solarz" else {}
    num = made_numerical(ae, y0, sparse=True, backend=backend_name, **kw)
    return num, y0


def _build_dae(backend_name: str, tmp_path=None):
    m = Model()
    m.x = Var("x", [1.0])
    m.z = Var("z", [0.5])
    m.k = Param("k", [1.5])
    m.eq_x = Ode("eq_x", -m.k[0] * m.x[0], diff_var=m.x)
    m.eq_z = Eqn("eq_z", m.z[0] - 0.5 * m.x[0])
    dae, y0 = m.create_instance()
    kw = {"directory": str(tmp_path)} if tmp_path is not None and backend_name == "Solarz" else {}
    num = made_numerical(dae, y0, sparse=True, backend=backend_name, **kw)
    return num, y0


def test_opt_solver_backend_validation():
    assert Opt().solver_backend == "auto"
    assert Opt(solver_backend="auto").solver_backend == "auto"
    assert Opt(solver_backend="cpp").solver_backend == "cpp"
    assert Opt(solver_backend="python").solver_backend == "python"
    assert Opt(solver_backend="AUTO").solver_backend == "auto"
    assert Opt(solver_backend="CPP").solver_backend == "cpp"
    assert Opt(solver_backend="Python").solver_backend == "python"
    assert Opt(solver_backend="CpP").solver_backend == "cpp"
    for bad in (None, True, False, 1, 0, "yes", "true", "c++", "", "native"):
        with pytest.raises(ValueError, match="solver_backend"):
            Opt(solver_backend=bad)


def test_python_backend_skips_solarz_import(monkeypatch):
    """When solver_backend='python', Solarz.solvers.native_loops must never be imported."""

    def _forbid_import():
        raise AssertionError("Solarz.solvers.native_loops must not be imported under solver_backend='python'")

    monkeypatch.setattr(_solver_backend, "_import_native_loops", _forbid_import)

    ae, y0_ae = _build_ae("inline")
    sol_ae = nr_method(ae, y0_ae, Opt(solver_backend="python"))
    assert sol_ae.stats.succeed

    dae, y0_dae = _build_dae("inline")
    tspan = np.linspace(0.0, 0.2, 5)
    assert Rodas4()(dae, tspan, y0_dae, Opt(solver_backend="python")).stats.ret != "failed"
    assert integ_solve(dae, tspan, y0_dae, alg=Rodas4(), opt=Opt(solver_backend="PYTHON")).stats.ret != "failed"
    assert Radau(dae, tspan, y0_dae, Opt(solver_backend="python")).stats.ret != "failed"
    assert ode15s(dae, tspan, y0_dae, Opt(solver_backend="python")).stats.ret != "failed"
    assert len(implicit_trapezoid(dae, [0.0, 0.2], y0_dae, Opt(step_size=0.05, solver_backend="python")).T) >= 2
    assert len(backward_euler(dae, [0.0, 0.2], y0_dae, Opt(step_size=0.05, solver_backend="python")).T) >= 2
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        assert Rodas(dae, tspan, y0_dae, Opt(solver_backend="python")).stats.ret != "failed"


def test_standalone_without_solarz(monkeypatch):
    """Solverz must run cleanly with zero Solarz installed when solver_backend is 'auto' or 'python'."""
    monkeypatch.setitem(sys.modules, "Solarz.solvers.native_loops", None)

    ae, y0_ae = _build_ae("inline")
    sol_auto = nr_method(ae, y0_ae, Opt(solver_backend="auto"))
    sol_py = nr_method(ae, y0_ae, Opt(solver_backend="python"))
    assert sol_auto.stats.succeed and sol_py.stats.succeed
    np.testing.assert_allclose(sol_auto.y.array, sol_py.y.array, rtol=1e-14, atol=1e-14)
    with pytest.raises(RuntimeError, match="solver_backend='cpp'"):
        nr_method(ae, y0_ae, Opt(solver_backend="cpp"))

    dae, y0_dae = _build_dae("inline")
    tspan = np.linspace(0.0, 0.5, 6)
    s_rodas = Rodas4()(dae, tspan, y0_dae, Opt(solver_backend="auto"))
    assert s_rodas.stats.ret != "failed"
    s_radau = Radau(dae, tspan, y0_dae, Opt(solver_backend="auto"))
    assert s_radau.stats.ret != "failed"
    s_bdf = ode15s(dae, tspan, y0_dae, Opt(solver_backend="auto"))
    assert s_bdf.stats.ret != "failed"
    s_trap = implicit_trapezoid(dae, [0.0, 0.2], y0_dae, Opt(step_size=0.05, solver_backend="auto"))
    assert len(s_trap.T) >= 2
    s_be = backward_euler(dae, [0.0, 0.2], y0_dae, Opt(step_size=0.05, solver_backend="auto"))
    assert len(s_be.T) >= 2

    with pytest.raises(RuntimeError, match="solver_backend='cpp'"):
        Rodas4()(dae, tspan, y0_dae, Opt(solver_backend="cpp"))
    with pytest.raises(RuntimeError, match="solver_backend='cpp'"):
        integ_solve(dae, tspan, y0_dae, alg=Rodas4(), opt=Opt(solver_backend="cpp"))
    with pytest.raises(RuntimeError, match="solver_backend='cpp'"):
        Radau(dae, tspan, y0_dae, Opt(solver_backend="cpp"))
    with pytest.raises(RuntimeError, match="solver_backend='cpp'"):
        ode15s(dae, tspan, y0_dae, Opt(solver_backend="cpp"))
    with pytest.raises(RuntimeError, match="solver_backend='cpp'"):
        implicit_trapezoid(dae, [0.0, 0.2], y0_dae, Opt(step_size=0.05, solver_backend="cpp"))
    with pytest.raises(RuntimeError, match="solver_backend='cpp'"):
        backward_euler(dae, [0.0, 0.2], y0_dae, Opt(step_size=0.05, solver_backend="cpp"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        with pytest.raises(RuntimeError, match="solver_backend='cpp'"):
            Rodas(dae, tspan, y0_dae, Opt(solver_backend="cpp"))


def test_solarz_solver_backend_dispatch_and_parity(tmp_path, monkeypatch):
    pytest.importorskip("Solarz")
    import Solarz.solvers.native_loops as nl

    calls: list[tuple[str, str | None]] = []
    orig_nr = nl.solve_nr
    orig_dae = nl.solve_dae

    def _spy_nr(*args, **kwargs):
        calls.append(("nr", kwargs.get("solver_backend")))
        return orig_nr(*args, **kwargs)

    def _spy_dae(*args, **kwargs):
        calls.append((f"dae:{kwargs.get('method', args[3] if len(args) > 3 else '')}", kwargs.get("solver_backend")))
        return orig_dae(*args, **kwargs)

    monkeypatch.setattr(nl, "solve_nr", _spy_nr)
    monkeypatch.setattr(nl, "solve_dae", _spy_dae)

    # 1. AE nr_method: auto/cpp -> C++, python -> Python
    ae, y0_ae = _build_ae("Solarz", tmp_path / "ae")
    sol_auto = nr_method(ae, y0_ae, Opt(solver_backend="auto", ite_tol=1e-10))
    assert calls == [("nr", "cpp")]
    sol_cpp = nr_method(ae, y0_ae, Opt(solver_backend="cpp", ite_tol=1e-10))
    assert calls == [("nr", "cpp"), ("nr", "cpp")]
    sol_py = nr_method(ae, y0_ae, Opt(solver_backend="python", ite_tol=1e-10))
    assert len(calls) == 2  # Python backend did not call native_loops
    assert sol_auto.stats.succeed and sol_cpp.stats.succeed and sol_py.stats.succeed
    np.testing.assert_allclose(sol_auto.y.array, sol_py.y.array, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(sol_cpp.y.array, sol_py.y.array, rtol=1e-10, atol=1e-10)

    # 2. DAE solvers: Rodas4, Rodas5P, Trapezoid, ImplicitEuler, Radau, ode15s, legacy Rodas
    dae, y0_dae = _build_dae("Solarz", tmp_path / "dae")
    tspan = np.linspace(0.0, 1.0, 11)
    exact_x = np.exp(-1.5 * tspan)

    for label, fn, tol in [
        ("Rodas4", lambda sb: Rodas4()(dae, tspan, y0_dae, Opt(rtol=1e-7, atol=1e-9, solver_backend=sb)), 1e-4),
        ("solve_Rodas5P", lambda sb: integ_solve(dae, tspan, y0_dae, alg=Rodas5P(), opt=Opt(rtol=1e-7, atol=1e-9, solver_backend=sb)), 1e-4),
        ("Trapezoid", lambda sb: Trapezoid()(dae, tspan, y0_dae, Opt(rtol=1e-5, atol=1e-7, solver_backend=sb)), 1e-3),
        ("ImplicitEuler", lambda sb: ImplicitEuler()(dae, tspan, y0_dae, Opt(rtol=1e-5, atol=1e-7, solver_backend=sb)), 5e-3),
        ("Radau", lambda sb: Radau(dae, tspan, y0_dae, Opt(rtol=1e-7, atol=1e-9, solver_backend=sb)), 1e-4),
        ("ode15s", lambda sb: ode15s(dae, tspan, y0_dae, Opt(rtol=1e-7, atol=1e-9, solver_backend=sb)), 1e-4),
    ]:
        before = len(calls)
        s_auto = fn("auto")
        assert len(calls) == before + 1, f"{label} did not dispatch to C++ under solver_backend='auto'"
        assert calls[-1][1] == "cpp"
        s_cpp = fn("cpp")
        assert len(calls) == before + 2, f"{label} did not dispatch to C++ under solver_backend='cpp'"
        assert calls[-1][1] == "cpp"
        s_py = fn("python")
        assert len(calls) == before + 2, f"{label} unexpectedly entered C++ under solver_backend='python'"
        np.testing.assert_allclose(s_auto.Y["x"][:, 0], exact_x, rtol=tol, atol=tol)
        np.testing.assert_allclose(s_cpp.Y["x"][:, 0], exact_x, rtol=tol, atol=tol)
        np.testing.assert_allclose(s_auto.Y["x"], s_py.Y["x"], rtol=tol, atol=tol)

    # Fixed-step implicit_trapezoid & backward_euler
    before = len(calls)
    s_it_auto = implicit_trapezoid(dae, [0.0, 0.2], y0_dae, Opt(step_size=0.02, solver_backend="auto"))
    assert len(calls) == before + 1 and calls[-1][1] == "cpp"
    s_it_py = implicit_trapezoid(dae, [0.0, 0.2], y0_dae, Opt(step_size=0.02, solver_backend="python"))
    assert len(calls) == before + 1
    np.testing.assert_allclose(s_it_auto.Y["x"][-1], s_it_py.Y["x"][-1], rtol=1e-4, atol=1e-4)

    before = len(calls)
    s_be_auto = backward_euler(dae, [0.0, 0.2], y0_dae, Opt(step_size=0.02, solver_backend="auto"))
    assert len(calls) == before + 1 and calls[-1][1] == "cpp"
    s_be_py = backward_euler(dae, [0.0, 0.2], y0_dae, Opt(step_size=0.02, solver_backend="python"))
    assert len(calls) == before + 1
    np.testing.assert_allclose(s_be_auto.Y["x"][-1], s_be_py.Y["x"][-1], rtol=1e-4, atol=1e-4)

    # Legacy deprecated Rodas still emits DeprecationWarning and dispatches cleanly
    before = len(calls)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        s_leg = Rodas(dae, tspan, y0_dae, Opt(rtol=1e-6, atol=1e-8, solver_backend="auto"))
    assert any(issubclass(w.category, DeprecationWarning) for w in rec)
    assert len(calls) == before + 1 and calls[-1][1] == "cpp"
    np.testing.assert_allclose(s_leg.Y["x"][:, 0], exact_x, rtol=1e-4, atol=1e-4)


def test_solarz_solver_backend_fallback_for_custom_algorithm_legacy_and_non_solarz(tmp_path):
    pytest.importorskip("Solarz")

    class CustomImplicitEuler(Algorithm):
        scheme = "custom_ie"
        order = 1
        adaptive = False

        def perform_step(self, s):
            return s.implicit(s.t + s.h, 1.0, s.M @ s.y0)

    dae_sz, y0_sz = _build_dae("Solarz", tmp_path / "dae_fb")
    tspan = [0.0, 0.2]

    # Custom Python Algorithm silently falls back under 'auto', raises under 'cpp'
    sol_custom = CustomImplicitEuler()(dae_sz, tspan, y0_sz, Opt(hinit=0.05, solver_backend="auto"))
    assert sol_custom.stats.ret != "failed"
    sol_custom_py = CustomImplicitEuler()(dae_sz, tspan, y0_sz, Opt(hinit=0.05, solver_backend="python"))
    assert sol_custom_py.stats.ret != "failed"
    with pytest.raises(RuntimeError, match="solver_backend='cpp'"):
        CustomImplicitEuler()(dae_sz, tspan, y0_sz, Opt(hinit=0.05, solver_backend="cpp"))

    # legacy_compat=True silently falls back under 'auto', raises under 'cpp'
    sol_lc = Rodas4(legacy_compat=True)(dae_sz, tspan, y0_sz, Opt(solver_backend="auto"))
    assert sol_lc.stats.ret != "failed"
    with pytest.raises(RuntimeError, match="solver_backend='cpp'"):
        Rodas4(legacy_compat=True)(dae_sz, tspan, y0_sz, Opt(solver_backend="cpp"))

    # Non-Solarz inline model silently falls back under 'auto', raises under 'cpp'
    dae_in, y0_in = _build_dae("inline")
    sol_in = Rodas4()(dae_in, tspan, y0_in, Opt(solver_backend="auto"))
    assert sol_in.stats.ret != "failed"
    with pytest.raises(RuntimeError, match="solver_backend='cpp'"):
        Rodas4()(dae_in, tspan, y0_in, Opt(solver_backend="cpp"))


def test_klu_singular_fallback_no_attribute_error_with_shared_cache():
    """Regression test: singular matrix on 'klu' falling back to 'klu_ctypes' with shared cache
    must raise RuntimeError (never AttributeError on foreign cache state)."""
    A_good = csc_array(np.array([[2.0, 0.0], [0.0, 3.0]]))
    A_sing = csc_array(np.array([[1.0, 0.0], [0.0, 0.0]]))
    cache = LinearSolverCache(use_refactor=True)
    lu_decomposition(A_good, backend="klu", cache=cache)
    with pytest.raises(RuntimeError):
        lu_decomposition(A_sing, backend="klu", cache=cache)
