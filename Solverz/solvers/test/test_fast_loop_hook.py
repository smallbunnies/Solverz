"""Tests for Opt(fast_loop=...) Mode-2 passthrough hooks and standalone fallback (EHN-006)."""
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
    Rosenbrock,
    RosenbrockTableau,
    Trapezoid,
    solve as integ_solve,
)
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


def test_opt_fast_loop_validation():
    assert Opt().fast_loop == "auto"
    assert Opt(fast_loop="auto").fast_loop == "auto"
    assert Opt(fast_loop=True).fast_loop is True
    assert Opt(fast_loop=False).fast_loop is False
    for bad in (None, 1, 0, "yes", "true"):
        with pytest.raises(ValueError, match="fast_loop"):
            Opt(fast_loop=bad)


def test_standalone_without_solarz(monkeypatch):
    """Solverz must run cleanly with zero Solarz installed when fast_loop is 'auto' or False."""
    monkeypatch.setitem(sys.modules, "Solarz.solvers.native_loops", None)

    ae, y0_ae = _build_ae("inline")
    sol_auto = nr_method(ae, y0_ae, Opt(fast_loop="auto"))
    sol_off = nr_method(ae, y0_ae, Opt(fast_loop=False))
    assert sol_auto.stats.succeed and sol_off.stats.succeed
    np.testing.assert_allclose(sol_auto.y.array, sol_off.y.array, rtol=1e-14, atol=1e-14)
    with pytest.raises(RuntimeError, match="fast_loop=True"):
        nr_method(ae, y0_ae, Opt(fast_loop=True))

    dae, y0_dae = _build_dae("inline")
    tspan = np.linspace(0.0, 0.5, 6)
    s_rodas = Rodas4()(dae, tspan, y0_dae, Opt(fast_loop="auto"))
    assert s_rodas.stats.ret != "failed"
    s_radau = Radau(dae, tspan, y0_dae, Opt(fast_loop="auto"))
    assert s_radau.stats.ret != "failed"
    s_bdf = ode15s(dae, tspan, y0_dae, Opt(fast_loop="auto"))
    assert s_bdf.stats.ret != "failed"
    s_trap = implicit_trapezoid(dae, [0.0, 0.2], y0_dae, Opt(step_size=0.05, fast_loop="auto"))
    assert len(s_trap.T) >= 2
    s_be = backward_euler(dae, [0.0, 0.2], y0_dae, Opt(step_size=0.05, fast_loop="auto"))
    assert len(s_be.T) >= 2

    with pytest.raises(RuntimeError, match="fast_loop=True"):
        Rodas4()(dae, tspan, y0_dae, Opt(fast_loop=True))
    with pytest.raises(RuntimeError, match="fast_loop=True"):
        integ_solve(dae, tspan, y0_dae, alg=Rodas4(), opt=Opt(fast_loop=True))
    with pytest.raises(RuntimeError, match="fast_loop=True"):
        Radau(dae, tspan, y0_dae, Opt(fast_loop=True))
    with pytest.raises(RuntimeError, match="fast_loop=True"):
        ode15s(dae, tspan, y0_dae, Opt(fast_loop=True))


def test_solarz_fast_loop_dispatch_and_parity(tmp_path, monkeypatch):
    pytest.importorskip("Solarz")
    import Solarz.solvers.native_loops as nl

    calls: list[str] = []
    orig_nr = nl.solve_nr
    orig_dae = nl.solve_dae

    def _spy_nr(*args, **kwargs):
        calls.append("nr")
        return orig_nr(*args, **kwargs)

    def _spy_dae(*args, **kwargs):
        calls.append(f"dae:{kwargs.get('method', args[3] if len(args) > 3 else '')}")
        return orig_dae(*args, **kwargs)

    monkeypatch.setattr(nl, "solve_nr", _spy_nr)
    monkeypatch.setattr(nl, "solve_dae", _spy_dae)

    # 1. AE nr_method: auto/True -> Mode-2, False -> Mode-1
    ae, y0_ae = _build_ae("Solarz", tmp_path / "ae")
    sol_m2 = nr_method(ae, y0_ae, Opt(fast_loop="auto", ite_tol=1e-10))
    assert calls == ["nr"]
    sol_m1 = nr_method(ae, y0_ae, Opt(fast_loop=False, ite_tol=1e-10))
    assert calls == ["nr"]  # Mode-1 did not call native_loops
    assert sol_m2.stats.succeed and sol_m1.stats.succeed
    np.testing.assert_allclose(sol_m2.y.array, sol_m1.y.array, rtol=1e-10, atol=1e-10)

    # 2. DAE solvers: Rodas4, Rodas5P, Trapezoid, ImplicitEuler, Radau, ode15s, legacy Rodas
    dae, y0_dae = _build_dae("Solarz", tmp_path / "dae")
    tspan = np.linspace(0.0, 1.0, 11)
    exact_x = np.exp(-1.5 * tspan)

    for label, fn, tol in [
        ("Rodas4", lambda fl: Rodas4()(dae, tspan, y0_dae, Opt(rtol=1e-7, atol=1e-9, fast_loop=fl)), 1e-4),
        ("solve_Rodas5P", lambda fl: integ_solve(dae, tspan, y0_dae, alg=Rodas5P(), opt=Opt(rtol=1e-7, atol=1e-9, fast_loop=fl)), 1e-4),
        ("Trapezoid", lambda fl: Trapezoid()(dae, tspan, y0_dae, Opt(rtol=1e-5, atol=1e-7, fast_loop=fl)), 1e-3),
        ("ImplicitEuler", lambda fl: ImplicitEuler()(dae, tspan, y0_dae, Opt(rtol=1e-5, atol=1e-7, fast_loop=fl)), 5e-3),
        ("Radau", lambda fl: Radau(dae, tspan, y0_dae, Opt(rtol=1e-7, atol=1e-9, fast_loop=fl)), 1e-4),
        ("ode15s", lambda fl: ode15s(dae, tspan, y0_dae, Opt(rtol=1e-7, atol=1e-9, fast_loop=fl)), 1e-4),
    ]:
        before = len(calls)
        s_auto = fn("auto")
        assert len(calls) == before + 1, f"{label} did not dispatch to Mode-2 under fast_loop='auto'"
        s_off = fn(False)
        assert len(calls) == before + 1, f"{label} unexpectedly entered Mode-2 under fast_loop=False"
        np.testing.assert_allclose(s_auto.Y["x"][:, 0], exact_x, rtol=tol, atol=tol)
        np.testing.assert_allclose(s_auto.Y["x"], s_off.Y["x"], rtol=tol, atol=tol)

    # Fixed-step implicit_trapezoid & backward_euler
    before = len(calls)
    s_it_auto = implicit_trapezoid(dae, [0.0, 0.2], y0_dae, Opt(step_size=0.02, fast_loop="auto"))
    assert len(calls) == before + 1
    s_it_off = implicit_trapezoid(dae, [0.0, 0.2], y0_dae, Opt(step_size=0.02, fast_loop=False))
    assert len(calls) == before + 1
    np.testing.assert_allclose(s_it_auto.Y["x"][-1], s_it_off.Y["x"][-1], rtol=1e-4, atol=1e-4)

    before = len(calls)
    s_be_auto = backward_euler(dae, [0.0, 0.2], y0_dae, Opt(step_size=0.02, fast_loop="auto"))
    assert len(calls) == before + 1
    s_be_off = backward_euler(dae, [0.0, 0.2], y0_dae, Opt(step_size=0.02, fast_loop=False))
    assert len(calls) == before + 1
    np.testing.assert_allclose(s_be_auto.Y["x"][-1], s_be_off.Y["x"][-1], rtol=1e-4, atol=1e-4)

    # Legacy deprecated Rodas still emits DeprecationWarning and dispatches cleanly
    before = len(calls)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        s_leg = Rodas(dae, tspan, y0_dae, Opt(rtol=1e-6, atol=1e-8, fast_loop="auto"))
    assert any(issubclass(w.category, DeprecationWarning) for w in rec)
    assert len(calls) == before + 1
    np.testing.assert_allclose(s_leg.Y["x"][:, 0], exact_x, rtol=1e-4, atol=1e-4)


def test_solarz_fast_loop_fallback_for_custom_algorithm_legacy_and_non_solarz(tmp_path):
    pytest.importorskip("Solarz")

    class CustomImplicitEuler(Algorithm):
        scheme = "custom_ie"
        order = 1
        adaptive = False

        def perform_step(self, s):
            return s.implicit(s.t + s.h, 1.0, s.M @ s.y0)

    dae_sz, y0_sz = _build_dae("Solarz", tmp_path / "dae_fb")
    tspan = [0.0, 0.2]

    # Custom Python Algorithm silently falls back under 'auto', raises under True
    sol_custom = CustomImplicitEuler()(dae_sz, tspan, y0_sz, Opt(hinit=0.05, fast_loop="auto"))
    assert sol_custom.stats.ret != "failed"
    with pytest.raises(RuntimeError, match="fast_loop=True"):
        CustomImplicitEuler()(dae_sz, tspan, y0_sz, Opt(hinit=0.05, fast_loop=True))

    # legacy_compat=True silently falls back under 'auto', raises under True
    sol_lc = Rodas4(legacy_compat=True)(dae_sz, tspan, y0_sz, Opt(fast_loop="auto"))
    assert sol_lc.stats.ret != "failed"
    with pytest.raises(RuntimeError, match="fast_loop=True"):
        Rodas4(legacy_compat=True)(dae_sz, tspan, y0_sz, Opt(fast_loop=True))

    # Non-Solarz inline model silently falls back under 'auto', raises under True
    dae_in, y0_in = _build_dae("inline")
    sol_in = Rodas4()(dae_in, tspan, y0_in, Opt(fast_loop="auto"))
    assert sol_in.stats.ret != "failed"
    with pytest.raises(RuntimeError, match="fast_loop=True"):
        Rodas4()(dae_in, tspan, y0_in, Opt(fast_loop=True))


def test_klu_singular_fallback_no_attribute_error_with_shared_cache():
    """Regression test: singular matrix on 'klu' falling back to 'klu_ctypes' with shared cache
    must raise RuntimeError (never AttributeError on foreign cache state)."""
    A_good = csc_array(np.array([[2.0, 0.0], [0.0, 3.0]]))
    A_sing = csc_array(np.array([[1.0, 0.0], [0.0, 0.0]]))
    cache = LinearSolverCache(use_refactor=True)
    lu_decomposition(A_good, backend="klu", cache=cache)
    with pytest.raises(RuntimeError):
        lu_decomposition(A_sing, backend="klu", cache=cache)
