"""Focused unit & regression tests for EHN-000 PR-2 Phase 0 optimizations:

1. ``build.py`` pre-``FormJac`` structural index + conservative safety red lines
   (``c * A``, triggerable ``Param``, dense 2-D ``Param``, unknown ops, ``IndexSet``).
2. ``ode15s`` preallocated work buffers, ``out=`` residual reuse, and ``solve_into``.
3. Autonomous ``dFdt`` skip (``_solverz_has_explicit_t`` + runtime ``dae.p`` checks
   on ``__init__`` and ``_modification_protocol``, preserving ``legacy_compat``).
4. In-place ``M @ v`` via ``sparse_ops.spmv_add`` in ``rosenbrock``/``nlsolve``
   (preserving ``legacy_compat`` ``-0.0`` bit parity) and ``out=`` reuse in ``nr``/``radau``.
5. Cached ``DaeIc`` submatrix extractor + ``LinearSolverCache`` across ``ModeSwitch``
   flips and factored Jacobian reuse inside line-search probes.
"""
from __future__ import annotations

import importlib
import sys
import tracemalloc
from types import SimpleNamespace

import numpy as np
import pytest
import scipy.sparse as sp
import sympy as sp_sym
from sympy.abc import t as sym_t

from Solverz import (
    AE,
    DAE,
    Eqn,
    Idx,
    Intermediate,
    KernelBlock,
    KernelEqn,
    LoopEqn,
    Mat_Mul,
    Model,
    Ode,
    Opt,
    Param,
    Radau,
    Rodas4,
    Set,
    Sum,
    TimeSeriesParam,
    Var,
    made_numerical,
    nr_method,
    ode15s,
    sin,
)
from Solverz.equation.index_set import IndexSet
import Solverz.code_printer.build as build_mod
from Solverz.integrator import ImplicitEuler, Trapezoid, init, solve as integ_solve
from Solverz.integrator.callbacks import preset_time_callback
from Solverz.num_api.num_eqn import nAE, nDAE
from Solverz.solvers import sparse_ops
from Solverz.solvers.daesolver.daeic import DaeIc, get_daeic_cache
from Solverz.solvers.klu_backend import KLU_AVAILABLE


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _decay_model(k: float = 0.5, x0=(1.0, 2.0)):
    m = Model()
    m.x = Var("x", list(x0))
    m.k = Param("k", k)
    m.f = Ode("f", -m.k * m.x + sin(m.x), m.x)
    return m.create_instance()


def _nonlinear_dae_model(k: float = 1.0, x0: float = 1.0, z0: float = 1.0):
    """Autonomous index-1 DAE: x' = -k*x + z - 1, 0 = z**2 + x**2 - 2."""
    m = Model()
    m.x = Var("x", x0)
    m.z = Var("z", z0)
    m.k = Param("k", k)
    m.fx = Ode("fx", -m.k * m.x + m.z - 1.0, m.x)
    m.gz = Eqn("gz", m.z**2 + m.x**2 - 2.0)
    return m.create_instance()


def _loopeqn_set_model(indices_arr, G_data, x0):
    n = 4
    G = sp.csc_array(
        (np.asarray(G_data, dtype=float), [0, 1, 2, 3], [0, 1, 2, 3, 4]),
        shape=(n, n),
    )
    m = Model()
    m.x = Var("x", list(x0))
    m.G = Param("G", G, dim=2, sparse=True)
    m.sub = Set("sub", indices_arr)
    i = m.sub.idx("i")
    j = Idx("j", n)
    m.f = LoopEqn("f", outer_index=i, outer=m.sub, body=m.x[i] - Sum(m.G[i, j] * m.x[j], j), model=m)
    # Complement equation on remaining indices so square
    rem = sorted(set(range(n)) - set(indices_arr))
    if rem:
        m.rem = Set("rem", rem)
        r = m.rem.idx("r")
        m.fr = LoopEqn("fr", outer_index=r, outer=m.rem, body=m.x[r] - 1.0, model=m)
    return m.create_instance()


# --------------------------------------------------------------------------- #
# 1. build.py pre-FormJac structural index + strict safety red lines
# --------------------------------------------------------------------------- #
def test_pre_formjac_warm_hit_skips_formjac_and_rebinds_M_and_p(tmp_path, monkeypatch):
    root = str(tmp_path)
    sdae1, y1 = _decay_model(0.5, x0=(1.0, 2.0))
    a = made_numerical(sdae1, y1, backend="module", jit=False, directory=root)
    assert a._solverz_has_explicit_t is False

    # Warm hit with different scalar parameter, different y0, and mutated M.data
    sdae2, y2 = _decay_model(0.8, x0=(3.0, 4.0))
    M_fresh = sp.diags([2.0, 3.0], format="csc")
    monkeypatch.setattr(type(sdae2), "M", property(lambda self: M_fresh))

    def _forbid(*args, **kwargs):
        raise AssertionError("warm pre-FormJac hit must not call FormJac or generate_modules")

    monkeypatch.setattr(sdae2, "FormJac", _forbid)
    monkeypatch.setattr(build_mod, "generate_modules", _forbid)

    b = made_numerical(sdae2, y2, backend="module", jit=False, directory=root)
    assert b.F is a.F and b.J is a.J
    assert b.p is not a.p
    assert b.M is M_fresh
    assert b._solverz_has_explicit_t is False
    y = np.array([1.2, -0.7])
    np.testing.assert_allclose(b.F(0.0, y, b.p), -0.8 * y + np.sin(y))
    np.testing.assert_allclose(b.J(0.0, y, b.p).toarray(), np.diag(-0.8 + np.cos(y)))
    # Verify a's parameters stayed completely isolated
    np.testing.assert_allclose(a.F(0.0, y, a.p), -0.5 * y + np.sin(y))


def test_pre_formjac_loopeqn_indexset_warm_hit_and_invalidation(tmp_path, monkeypatch):
    root = str(tmp_path)
    s1, y1 = _loopeqn_set_model([0, 2, 3], [2.0, 3.0, 4.0, 5.0], [1.0, 1.0, 1.0, 1.0])
    m1 = made_numerical(s1, y1, backend="module", jit=False, directory=root)

    # Identical IndexSet values & sparse G (new SetIdx runtime token!) -> warm hit (0 FormJac)
    s2, y2 = _loopeqn_set_model([0, 2, 3], [2.0, 3.0, 4.0, 5.0], [2.0, 3.0, 4.0, 5.0])
    monkeypatch.setattr(
        s2, "FormJac", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("FormJac called!"))
    )
    m2 = made_numerical(s2, y2, backend="module", jit=False, directory=root)
    assert m2.F is m1.F

    # Different IndexSet values -> MUST miss and build distinct module
    s3, y3 = _loopeqn_set_model([0, 1, 3], [2.0, 3.0, 4.0, 5.0], [1.0, 1.0, 1.0, 1.0])
    m3 = made_numerical(s3, y3, backend="module", jit=False, directory=root)
    assert m3.module is not m1.module

    # Different sparse 2-D Param data -> MUST miss and build distinct module
    s4, y4 = _loopeqn_set_model([0, 2, 3], [9.0, 3.0, 4.0, 5.0], [1.0, 1.0, 1.0, 1.0])
    m4 = made_numerical(s4, y4, backend="module", jit=False, directory=root)
    assert m4.module is not m1.module
    xv = np.array([1.0, 1.0, 1.0, 1.0])
    np.testing.assert_allclose(m1.F(xv, m1.p)[0], -1.0)
    np.testing.assert_allclose(m4.F(xv, m4.p)[0], -8.0)


def test_pre_formjac_safety_red_lines_bypass_pre_index(tmp_path):
    A = sp.csc_array(np.array([[1.0, 2.0], [0.0, 3.0]]))

    # 1. c * A inside Mat_Mul(c * A, x)
    m_ca = Model()
    m_ca.x = Var("x", [1.0, 1.0])
    m_ca.c = Param("c", 2.0)
    m_ca.A = Param("A", A, dim=2, sparse=True)
    m_ca.f = Eqn("f", Mat_Mul(m_ca.c * m_ca.A, m_ca.x))
    s_ca, y_ca = m_ca.create_instance()
    assert build_mod._pre_formjac_key(
        s_ca, y_ca, base_name="m", jit=False, make_hvp=False, cse=True, shared_intermediates=True
    ) is None

    # 2. c * Mat_Mul(A, x) — changing c must rebuild J accurately, never hit stale cache
    def _build_c_matmul(c_val):
        m = Model()
        m.x = Var("x", [1.0, 1.0])
        m.c = Param("c", [c_val, c_val])
        m.A = Param("A", A, dim=2, sparse=True)
        m.f = Eqn("f", m.c * Mat_Mul(m.A, m.x))
        return m.create_instance()

    s_cm1, y_cm1 = _build_c_matmul(2.0)
    s_cm2, y_cm2 = _build_c_matmul(5.0)
    assert build_mod._pre_formjac_key(
        s_cm1, y_cm1, base_name="m", jit=False, make_hvp=False, cse=True, shared_intermediates=True
    ) is None
    root = str(tmp_path)
    n1 = made_numerical(s_cm1, y_cm1, backend="module", jit=False, directory=root)
    n2 = made_numerical(s_cm2, y_cm2, backend="module", jit=False, directory=root)
    yv = np.array([1.0, 1.0])
    np.testing.assert_allclose(n1.J(yv, n1.p).toarray(), 2.0 * A.toarray())
    np.testing.assert_allclose(n2.J(yv, n2.p).toarray(), 5.0 * A.toarray())

    # 3. Triggerable Param
    m_tr = Model()
    m_tr.x = Var("x", [1.0])
    m_tr.k = Param("k", [1.0], triggerable=True, trigger_var=["x"], trigger_fun=lambda x: x * 2.0)
    m_tr.f = Eqn("f", m_tr.k * m_tr.x - 1.0)
    s_tr, y_tr = m_tr.create_instance()
    assert build_mod._pre_formjac_key(
        s_tr, y_tr, base_name="m", jit=False, make_hvp=False, cse=True, shared_intermediates=True
    ) is None

    # 4. Dense 2-D Param
    m_dn = Model()
    m_dn.x = Var("x", [1.0, 1.0])
    m_dn.A = Param("A", A.toarray(), dim=2, sparse=False)
    m_dn.f = Eqn("f", Mat_Mul(m_dn.A, m_dn.x))
    s_dn, y_dn = m_dn.create_instance()
    assert build_mod._pre_formjac_key(
        s_dn, y_dn, base_name="m", jit=False, make_hvp=False, cse=True, shared_intermediates=True
    ) is None

    # 5. Unknown custom SymPy Function outside sympy.*/Solverz.*
    class _ExternalOp(sp_sym.Function):
        pass

    m_op = Model()
    m_op.x = Var("x", [1.0])
    m_op.f = Eqn("f", _ExternalOp(m_op.x.symbol))
    s_op = AE([m_op.f])
    s_op.a.update("f", 1)
    s_op.var_address.add("x", 1)
    assert s_op.a.total_size == 1 and s_op.var_address.total_size == 1
    assert build_mod._pre_formjac_key(
        s_op, None, base_name="m", jit=False, make_hvp=False, cse=True, shared_intermediates=True
    ) is None


def test_pre_formjac_kernel_block_symbols_distinguished(tmp_path, monkeypatch):
    mod_name = "_sz_test_kb_symbols_mod"
    mod_file = tmp_path / f"{mod_name}.py"
    mod_file.write_text(
        "import numpy as np\n"
        "def k_r(x, p1, p2):\n"
        "    return np.array([p1[0] * x[0] + p2[0]])\n"
        "def k_j(x, p):\n"
        "    return np.array([p[0]])\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    sys.modules.pop(mod_name, None)
    km = importlib.import_module(mod_name)
    try:
        def _make(use_p2, p1_val=2.0, p2_val=9.0):
            m = Model()
            m.x = Var("x", [1.0])
            m.p1 = Param("p1", [p1_val])
            m.p2 = Param("p2", [p2_val])
            blk = KernelBlock(
                m.x, km.k_j, [0], [0], symbols=(m.x, m.p2 if use_p2 else m.p1)
            )
            m.r = KernelEqn("r", (m.x, m.p1, m.p2), km.k_r, blocks=(blk,))
            return m.create_instance()

        s1, y1 = _make(False)
        s2, y2 = _make(True)
        k1 = build_mod._pre_formjac_key(
            s1, y1, base_name="kb", jit=False, make_hvp=False, cse=True, shared_intermediates=True
        )
        k2 = build_mod._pre_formjac_key(
            s2, y2, base_name="kb", jit=False, make_hvp=False, cse=True, shared_intermediates=True
        )
        assert k1 is not None and k2 is not None and k1 != k2

        cache_dir = str(tmp_path / "cache")
        n1 = made_numerical(s1, y1, backend="module", jit=False, directory=cache_dir)
        n2 = made_numerical(s2, y2, backend="module", jit=False, directory=cache_dir)
        yv = np.array([1.0])
        np.testing.assert_allclose(n1.J(yv, n1.p).toarray(), [[2.0]])
        np.testing.assert_allclose(n2.J(yv, n2.p).toarray(), [[9.0]])

        # Identical KernelBlock.symbols with updated param value hits warm cache accurately
        s3, y3 = _make(True, p1_val=3.0, p2_val=15.0)
        monkeypatch.setattr(
            s3, "FormJac", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("FormJac called!"))
        )
        n3 = made_numerical(s3, y3, backend="module", jit=False, directory=cache_dir)
        assert n3.J is n2.J
        np.testing.assert_allclose(n3.J(yv, n3.p).toarray(), [[15.0]])
    finally:
        sys.modules.pop(mod_name, None)


def test_pre_formjac_baked_constant_matrix_blocks_bypass_pre_index(tmp_path, monkeypatch):
    A = sp.csc_array(np.array([[1.0, 2.0], [0.0, 3.0]]))
    yv = np.array([1.0, 1.0])

    # Shape A: Mat_Mul(A, c * x) -> diff.RHS = A @ diag(c) baked into ConstantBlockSpec
    def _make_matmul_vec_param(c_vals):
        m = Model()
        m.x = Var("x", [1.0, 1.0])
        m.A = Param("A", A, dim=2, sparse=True)
        m.c = Param("c", list(c_vals))
        m.f = Eqn("f", Mat_Mul(m.A, m.c * m.x))
        return m.create_instance()

    sa1, ya1 = _make_matmul_vec_param([2.0, 3.0])
    sa2, ya2 = _make_matmul_vec_param([7.0, 11.0])
    assert build_mod._pre_formjac_key(
        sa1, ya1, base_name="m", jit=False, make_hvp=False, cse=True, shared_intermediates=True
    ) is None
    cache_a = str(tmp_path / "cache_a")
    na1 = made_numerical(sa1, ya1, backend="module", jit=False, directory=cache_a)
    na2 = made_numerical(sa2, ya2, backend="module", jit=False, directory=cache_a)
    np.testing.assert_allclose(na1.J(yv, na1.p).toarray(), [[2.0, 6.0], [0.0, 9.0]])
    np.testing.assert_allclose(na2.J(yv, na2.p).toarray(), [[7.0, 22.0], [0.0, 33.0]])

    # Shape A (IdxPara slice): Mat_Mul(A, c[0:2] * x)
    m_sl = Model()
    m_sl.x = Var("x", [1.0, 1.0])
    m_sl.A = Param("A", A, dim=2, sparse=True)
    m_sl.c = Param("c", [2.0, 3.0, 5.0])
    m_sl.f = Eqn("f", Mat_Mul(m_sl.A, m_sl.c[0:2] * m_sl.x))
    ssl, ysl = m_sl.create_instance()
    assert build_mod._pre_formjac_key(
        ssl, ysl, base_name="m", jit=False, make_hvp=False, cse=True, shared_intermediates=True
    ) is None

    # Shape B: LoopEqn Phase J2 c[i] * x[i] - 1.0 (zero 2-D sparse matrices)
    def _make_loopeqn_diag_param(c_vals):
        m = Model()
        m.x = Var("x", [1.0, 1.0])
        m.c = Param("c", list(c_vals))
        I = IndexSet("I_diag", [0, 1])
        i = I.idx("i")
        m.e = LoopEqn("e", outer_index=i, body=m.c[i] * m.x[i] - 1.0, model=m)
        return m.create_instance()

    sb1, yb1 = _make_loopeqn_diag_param([2.0, 3.0])
    sb2, yb2 = _make_loopeqn_diag_param([7.0, 11.0])
    assert build_mod._pre_formjac_key(
        sb1, yb1, base_name="m", jit=False, make_hvp=False, cse=True, shared_intermediates=True
    ) is None
    cache_b = str(tmp_path / "cache_b")
    nb1 = made_numerical(sb1, yb1, backend="module", jit=False, directory=cache_b)
    nb2 = made_numerical(sb2, yb2, backend="module", jit=False, directory=cache_b)
    np.testing.assert_allclose(nb1.J(yv, nb1.p).toarray(), np.diag([2.0, 3.0]))
    np.testing.assert_allclose(nb2.J(yv, nb2.p).toarray(), np.diag([7.0, 11.0]))

    # Contrast: dynamic LoopEqn (J3 nonlinear kernel + SelectMat pin) STILL hits warm cache!
    def _make_loopeqn_dynamic(c_vals):
        m = Model()
        m.x = Var("x", [1.0, 2.0])
        m.c = Param("c", list(c_vals))
        m.s_dyn = Set("s_dyn", [0])
        m.s_pin = Set("s_pin", [1])
        i = m.s_dyn.idx("i")
        p = m.s_pin.idx("p")
        m.e_dyn = LoopEqn("e_dyn", outer_index=i, outer=m.s_dyn, body=m.c[i] * m.x[i] ** 2 - 1.0, model=m)
        m.e_pin = LoopEqn("e_pin", outer_index=p, outer=m.s_pin, body=m.x[p] - m.c[p], model=m)
        return m.create_instance()

    sd1, yd1 = _make_loopeqn_dynamic([2.0, 3.0])
    sd2, yd2 = _make_loopeqn_dynamic([7.0, 11.0])
    kd1 = build_mod._pre_formjac_key(
        sd1, yd1, base_name="m", jit=False, make_hvp=False, cse=True, shared_intermediates=True
    )
    kd2 = build_mod._pre_formjac_key(
        sd2, yd2, base_name="m", jit=False, make_hvp=False, cse=True, shared_intermediates=True
    )
    assert kd1 is not None and kd1 == kd2
    cache_d = str(tmp_path / "cache_d")
    nd1 = made_numerical(sd1, yd1, backend="module", jit=False, directory=cache_d)
    monkeypatch.setattr(
        sd2, "FormJac", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("FormJac called!"))
    )
    nd2 = made_numerical(sd2, yd2, backend="module", jit=False, directory=cache_d)
    assert nd2.J is nd1.J
    np.testing.assert_allclose(nd1.J(yv, nd1.p).toarray(), np.diag([4.0, 1.0]))
    np.testing.assert_allclose(nd2.J(yv, nd2.p).toarray(), np.diag([14.0, 1.0]))


# --------------------------------------------------------------------------- #
# 2. ode15s work buffer preallocation, out=, and solve_into
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("normcontrol", [False, True])
def test_ode15s_preallocated_buffers_out_and_parity(normcontrol):
    sdae, y0 = _nonlinear_dae_model(k=1.5, x0=1.0, z0=1.0)
    dae = made_numerical(sdae, y0, sparse=True)

    out_ids = set()
    orig_F = dae.F

    def spy_F(t, y, p, out=None):
        if out is not None:
            out_ids.add(id(out))
        return orig_F(t, y, p, out=out)

    dae_spy = nDAE(dae.M, spy_F, dae.J, dae.p)
    y0_arr = y0.array.copy()
    opt_ode = Opt(rtol=1e-6, atol=1e-9, normcontrol=normcontrol, hinit=0.05 if normcontrol else None)
    sol = ode15s(dae_spy, [0.0, 3.0], y0_arr, opt_ode)
    ref = Rodas4()(dae, [0.0, 3.0], y0, Opt(rtol=1e-8, atol=1e-11))

    # Caller y0 was not overwritten
    np.testing.assert_array_equal(y0_arr, y0.array)
    # Single preallocated F_buf reused across all Newton iterations
    assert len(out_ids) == 1
    assert sol.stats.nstep > 5
    np.testing.assert_allclose(sol.Y[-1], ref.Y[-1], rtol=1e-4, atol=1e-5)

    # Also verify a residual without out= parameter still works cleanly
    duck = SimpleNamespace(M=dae.M, F=lambda t, y, p: orig_F(t, y, p), J=dae.J, p=dae.p)
    sol_no_out = ode15s(duck, [0.0, 3.0], y0.array.copy(), opt_ode)
    np.testing.assert_allclose(sol_no_out.Y[-1], sol.Y[-1], rtol=1e-12, atol=1e-12)


# --------------------------------------------------------------------------- #
# 3. Autonomous dFdt skip + safety guards
# --------------------------------------------------------------------------- #
def test_autonomous_dfdt_skip_saves_one_f_per_step_inline_and_module(tmp_path):
    for be in ("inline", "module"):
        sdae, y0 = _nonlinear_dae_model(k=1.2, x0=1.0, z0=1.0)
        dae = made_numerical(sdae, y0, sparse=True, backend=be, jit=False, directory=str(tmp_path))
        assert dae._solverz_has_explicit_t is False

        sol_default = Rodas4()(dae, [0.0, 2.0], y0, Opt(rtol=1e-6, atol=1e-9))
        sol_compat = Rodas4(legacy_compat=True)(dae, [0.0, 2.0], y0, Opt(rtol=1e-6, atol=1e-9))

        s = Rodas4.tableau.s
        # Default skips dFdt: 1 (DaeIc) + nstep * s + nreject * (s - 1)
        expected_auto = 1 + sol_default.stats.nstep * s + sol_default.stats.nreject * (s - 1)
        # Legacy computes dFdt every step: 1 (DaeIc) + nstep * (s + 1) + nreject * (s - 1)
        expected_leg = 1 + sol_compat.stats.nstep * (s + 1) + sol_compat.stats.nreject * (s - 1)
        assert sol_default.stats.nfeval == expected_auto
        assert sol_compat.stats.nfeval == expected_leg
        assert sol_default.stats.nstep > 5
        np.testing.assert_allclose(sol_default.Y[-1], sol_compat.Y[-1], rtol=1e-6, atol=1e-8)

        # Cached read-only zero vector returned by dFdt()
        integ = init(dae, [0.0, 2.0], y0, alg=Rodas4(), opt=Opt(rtol=1e-6, atol=1e-9))
        assert integ._autonomous is True
        ft = integ.dFdt()
        assert not ft.flags.writeable and not ft.any() and integ.dFdt() is ft
        buf = np.ones(2)
        assert integ.dFdt(out=buf) is buf and not buf.any()


def test_non_autonomous_models_and_runtime_mutations_compute_real_dfdt():
    from Solverz.code_printer.python.utilities import eqs_has_explicit_t

    exact_x1 = 0.5 * (np.sin(1.0) - np.cos(1.0) + np.exp(-1.0))

    # 1. Explicit sympy.abc.t in equation or hidden inside an Intermediate
    x_var = Var("x", 0.0)
    dae_sym_t = DAE([Ode("f", -x_var + sin(sym_t), x_var)])
    assert eqs_has_explicit_t(dae_sym_t) is True

    u_t = Intermediate("u_t", sin(sym_t))
    dae_sym_int = DAE([Ode("f", -x_var + u_t, x_var)])
    assert eqs_has_explicit_t(dae_sym_int) is True

    # Triggerable Param conservatively flags _solverz_has_explicit_t = True
    m_tr = Model()
    m_tr.x = Var("x", [1.0])
    m_tr.k = Param("k", [1.0], triggerable=True, trigger_var=["x"], trigger_fun=lambda x: x * 0.5)
    m_tr.f = Ode("f", -m_tr.k * m_tr.x, m_tr.x)
    dae_tr = made_numerical(*m_tr.create_instance(), sparse=True)
    assert dae_tr._solverz_has_explicit_t is True
    assert init(dae_tr, [0.0, 1.0], np.array([1.0]), alg=Rodas4(), opt=Opt())._autonomous is False

    # 2. TimeSeriesParam in dae.p
    m_ts = Model()
    m_ts.x = Var("x", 0.0)
    m_ts.u = TimeSeriesParam("u", [0.0, 1.0], [0.0, 1.0])
    m_ts.f = Ode("f", -m_ts.x + m_ts.u, m_ts.x)
    dae_ts = made_numerical(*m_ts.create_instance(), sparse=True)
    integ_ts = init(dae_ts, [0.0, 1.0], np.array([0.0]), alg=Rodas4(), opt=Opt(rtol=1e-6, atol=1e-9))
    assert integ_ts._autonomous is False

    # 3. Hand-written nDAE without _solverz_has_explicit_t flag
    M = sp.csc_array(np.eye(1))
    hand_dae = nDAE(
        M,
        lambda t, y, p: np.array([-y[0] + np.sin(t)]),
        lambda t, y, p: sp.csc_array(np.array([[-1.0]])),
        {},
    )
    integ_hand = init(hand_dae, [0.0, 1.0], np.array([0.0]), alg=Rodas4(), opt=Opt(rtol=1e-6, atol=1e-9))
    assert integ_hand._autonomous is False
    sol_hand = integ_hand.solve()
    assert abs(sol_hand.Y[-1, 0] - exact_x1) < 1e-6

    # 4. Autonomous model whose dae.p gains a callable in a callback -> autonomy revoked!
    sdae_auto, y0_auto = _decay_model(0.5, x0=(1.0, 2.0))
    dae_auto = made_numerical(sdae_auto, y0_auto, sparse=True)
    seen_auto = []

    def _inject_callable(integ):
        seen_auto.append(("before", integ._autonomous))
        integ.dae.p["extra_fn"] = lambda t: t

    cb = preset_time_callback([0.5], _inject_callable)
    integ_cb = init(dae_auto, [0.0, 1.0], y0_auto, alg=Rodas4(), opt=Opt(rtol=1e-5, atol=1e-8), callbacks=[cb])
    assert integ_cb._autonomous is True
    integ_cb.solve()
    assert seen_auto == [("before", True)]
    assert integ_cb._autonomous is False


# --------------------------------------------------------------------------- #
# 4. In-place M @ v (sparse_ops.spmv_add) & out= reuse in nr / radau
# --------------------------------------------------------------------------- #
def test_spmv_zero_alloc_and_rosenbrock_nlsolve_dispatch():
    # Zero-allocation C++ sparsetools spmv + exact bit parity with M @ x
    n = 20000
    M = sp.diags(np.linspace(1.0, 2.0, n), format="csc")
    x = np.linspace(0.5, 1.5, n)
    y = np.linspace(-1.0, 1.0, n)
    out = np.empty(n, dtype=np.float64)
    spmv = sparse_ops.get_op("spmv")
    spmv_add = sparse_ops.get_op("spmv_add")
    ref_mv = M @ x
    spmv(M, x, out=out)
    assert np.array_equal(out.view(np.uint64), ref_mv.view(np.uint64))

    ref_add = ref_mv + y
    spmv_add(M, x, y, 1.0, 1.0, out=out)
    assert np.array_equal(out.view(np.uint64), ref_add.view(np.uint64))

    tracemalloc.start()
    try:
        before = tracemalloc.get_traced_memory()[0]
        tracemalloc.reset_peak()
        spmv_add(M, x, y, 1.0, 1.0, out=out)
        peak = tracemalloc.get_traced_memory()[1] - before
    finally:
        tracemalloc.stop()
    assert peak < (8 * n) // 4

    # Verify non-legacy Rodas4 & ImplicitEuler route through sparse_ops.spmv_add,
    # whereas legacy_compat=True bypasses sparse_ops completely.
    calls = {"n": 0}
    orig_add = sparse_ops.get_fallback_op("spmv_add")

    def _spy_add(A, x_, y_, alpha=1.0, beta=1.0, out=None):
        calls["n"] += 1
        return orig_add(A, x_, y_, alpha=alpha, beta=beta, out=out)

    sdae, y0 = _nonlinear_dae_model()
    dae = made_numerical(sdae, y0, sparse=True)
    sparse_ops.register_sparse_op("spmv_add", _spy_add, overwrite=True)
    try:
        calls["n"] = 0
        Rodas4(legacy_compat=True)(dae, [0.0, 1.0], y0, Opt(rtol=1e-5, atol=1e-8))
        assert calls["n"] == 0

        calls["n"] = 0
        sol_r = Rodas4()(dae, [0.0, 1.0], y0, Opt(rtol=1e-5, atol=1e-8))
        assert calls["n"] > 0

        calls["n"] = 0
        sol_ie = integ_solve(dae, [0.0, 1.0], y0, alg=ImplicitEuler(), opt=Opt(rtol=1e-4, atol=1e-7))
        assert calls["n"] > 0
        np.testing.assert_allclose(sol_ie.Y[-1], sol_r.Y[-1], rtol=1e-2, atol=1e-2)
    finally:
        sparse_ops.unregister_sparse_op("spmv_add")


def test_nr_method_and_radau_reuse_out_buffers():
    # nr_method: single preallocated df buffer reused across all Newton iterations
    m = Model()
    m.x = Var("x", [2.0, 3.0])
    m.c = Param("c", [3.5, 9.5])
    m.f = Eqn("f", m.x**2 - m.c)
    sae, y0 = m.create_instance()
    nae = made_numerical(sae, y0, sparse=True)

    nr_out_ids = []
    orig_F_ae = nae.F

    def spy_F_ae(y, p, out=None):
        if out is not None:
            nr_out_ids.append(id(out))
        return orig_F_ae(y, p, out=out)

    nae_spy = nAE(spy_F_ae, nae.J, nae.p)
    sol_nr = nr_method(nae_spy, y0.array.copy(), Opt(ite_tol=1e-10))
    assert sol_nr.stats.succeed
    assert len(nr_out_ids) == sol_nr.stats.nstep and len(set(nr_out_ids)) == 1
    np.testing.assert_allclose(sol_nr.y**2, [3.5, 9.5], atol=1e-10)

    # Duck-typed AE without out= parameter still works cleanly
    duck_ae = SimpleNamespace(F=lambda y, p: orig_F_ae(y, p), J=nae.J, p=nae.p)
    sol_nr_duck = nr_method(duck_ae, y0.array.copy(), Opt(ite_tol=1e-10))
    assert sol_nr_duck.stats.succeed
    np.testing.assert_allclose(sol_nr_duck.y, sol_nr.y, atol=1e-12)

    # Radau: fixed set of preallocated F buffers reused across steps & stages
    sdae, y0_d = _nonlinear_dae_model()
    dae = made_numerical(sdae, y0_d, sparse=True)
    rad_out_ids = set()
    orig_F_dae = dae.F

    def spy_F_dae(t, y, p, out=None):
        if out is not None:
            rad_out_ids.add(id(out))
        return orig_F_dae(t, y, p, out=out)

    dae_spy = nDAE(dae.M, spy_F_dae, dae.J, dae.p)
    sol_rad = Radau(dae_spy, [0.0, 2.0], y0_d, Opt(rtol=1e-6, atol=1e-9))
    ref_rad = Rodas4()(dae, [0.0, 2.0], y0_d, Opt(rtol=1e-8, atol=1e-11))
    assert 1 <= len(rad_out_ids) <= 5
    np.testing.assert_allclose(sol_rad.Y[-1], ref_rad.Y[-1], rtol=1e-4, atol=1e-5)

    # Duck-typed DAE without out= parameter still works in Radau
    duck_dae = SimpleNamespace(M=dae.M, F=lambda t, y, p: orig_F_dae(t, y, p), J=dae.J, p=dae.p)
    sol_rad_duck = Radau(duck_dae, [0.0, 2.0], y0_d.array.copy(), Opt(rtol=1e-6, atol=1e-9))
    np.testing.assert_allclose(sol_rad_duck.Y[-1], sol_rad.Y[-1], rtol=1e-12, atol=1e-12)


# --------------------------------------------------------------------------- #
# 5. Cached DaeIc submatrix extractor & LinearSolverCache across ModeSwitch
# --------------------------------------------------------------------------- #
def test_cached_daeic_reuses_extractor_and_handles_modeswitch_flips():
    # 4-variable DAE where row 1 can flip between differential (M[1,1]=1) and
    # algebraic (M[1,1]=0) in place, keeping identical M.indptr/M.indices!
    # Mode A (M.data = [1, 1, 0, 0]): diff=(0,1), alg=(2,3)
    #   F2 = y2^2 + y0 - 5 = 0, F3 = y3 - 2*y2 + y1 = 0
    # Mode B (M.data = [1, 0, 0, 0]): diff=(0,), alg=(1,2,3)
    #   F1 = y1 - 3.0 = 0, F2 = y2^2 + y0 - 5 = 0, F3 = y3 - 2*y2 + y1 = 0
    M = sp.csc_array(
        (np.array([1.0, 1.0, 0.0, 0.0]), np.array([0, 1, 2, 3], dtype=np.int32), np.array([0, 1, 2, 3, 4], dtype=np.int32)),
        shape=(4, 4),
    )
    j_calls = {"n": 0}
    mode_flag = {"B": False}

    def F(t, y, p, out=None):
        res = np.array(
            [
                -y[0],
                (y[1] - 3.0) if mode_flag["B"] else (-0.5 * y[1]),
                y[2] ** 2 + y[0] - 5.0,
                y[3] - 2.0 * y[2] + y[1],
            ],
            dtype=np.float64,
        )
        if out is None:
            return res
        np.copyto(out, res)
        return out

    # Fixed read-only CSC pattern for J across all evaluations
    j_indptr = np.array([0, 2, 4, 6, 7], dtype=np.int32)
    j_indices = np.array([0, 2, 1, 3, 2, 3, 3], dtype=np.int32)
    j_indptr.flags.writeable = False
    j_indices.flags.writeable = False

    def J(t, y, p):
        j_calls["n"] += 1
        d11 = 1.0 if mode_flag["B"] else -0.5
        data = np.array([-1.0, 1.0, d11, 1.0, 2.0 * y[2], -2.0, 1.0], dtype=np.float64)
        mat = sp.csc_array((data, j_indices, j_indptr), shape=(4, 4))
        mat.has_canonical_format = True
        return mat

    dae = nDAE(M, F, J, {})

    ext_calls = {"n": 0}
    orig_ext = sparse_ops.get_fallback_op("submatrix_extractor")

    def _spy_ext(A_csc, rows, cols):
        ext_calls["n"] += 1
        return orig_ext(A_csc, rows, cols)

    sparse_ops.register_sparse_op("submatrix_extractor", _spy_ext, overwrite=True)
    try:
        # Call 1: Mode A, inconsistent y2/y3 (needs multiple Newton iterations)
        y_a1 = DaeIc(dae, np.array([1.0, 2.0, 5.0, 0.0]), 0.0, 1e-6)
        assert ext_calls["n"] == 1
        np.testing.assert_allclose(y_a1, [1.0, 2.0, 2.0, 2.0], atol=1e-7)
        assert len(get_daeic_cache(dae)) == 1
        entry_a = next(iter(get_daeic_cache(dae).values()))
        if KLU_AVAILABLE:
            assert entry_a.lin_cache.stats.n_analyze == 1

        # Call 2: Mode A again with different inconsistent state -> 0 new extractor builds & 0 new KLU analyze
        j_before = j_calls["n"]
        y_a2 = DaeIc(dae, np.array([1.0, 2.0, 8.0, -5.0]), 0.0, 1e-6)
        assert ext_calls["n"] == 1
        np.testing.assert_allclose(y_a2, [1.0, 2.0, 2.0, 2.0], atol=1e-7)
        if KLU_AVAILABLE:
            assert entry_a.lin_cache.stats.n_analyze == 1
        # Starting at y2=8 -> y2=2 takes <= 5 outer Newton iterations (no extra J calls in probes!)
        assert j_calls["n"] - j_before <= 6

        # Call 3: In-place ModeSwitch flip M.data[1] = 0.0 (same M.indptr/M.indices!) -> Mode B
        M.data[1] = 0.0
        mode_flag["B"] = True
        y_b = DaeIc(dae, np.array([1.0, 0.5, 5.0, 0.0]), 0.0, 1e-6)
        assert ext_calls["n"] == 2
        assert len(get_daeic_cache(dae)) == 2
        np.testing.assert_allclose(y_b, [1.0, 3.0, 2.0, 1.0], atol=1e-7)

        # Call 4: Flip back to Mode A (M.data[1] = 1.0) -> hits warm Mode A cache (0 new extractor builds!)
        M.data[1] = 1.0
        mode_flag["B"] = False
        y_a3 = DaeIc(dae, np.array([1.0, 2.0, 6.0, 0.0]), 0.0, 1e-6)
        assert ext_calls["n"] == 2
        np.testing.assert_allclose(y_a3, [1.0, 2.0, 2.0, 2.0], atol=1e-7)
    finally:
        sparse_ops.unregister_sparse_op("submatrix_extractor")
