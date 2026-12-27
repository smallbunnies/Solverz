"""Unit tests for the first-class SoA DeviceBlock primitive (EHN-007b)."""
from __future__ import annotations

from copy import deepcopy
import json
import os
import subprocess
import sys
import warnings

import numpy as np
import pytest

from Solverz import (
    DAE,
    DeviceBlock,
    DeviceTemplate,
    Eqn,
    Idx,
    IdxParam,
    Intermediate,
    LoopEqn,
    Model,
    Ode,
    Param,
    Saturation,
    Var,
    cos,
    made_numerical,
    sin,
)
from Solverz.equation.device_block import clear_template_unit_cache


def _make_swing_template(with_inter: bool = False) -> DeviceTemplate:
    m = Model()
    m.delta = Var("delta", np.array([0.2]))
    m.omega = Var("omega", np.array([1.0]))
    m.Pm = Param("Pm", np.array([0.8]))
    m.H = Param("H", np.array([4.0]))
    m.D = Param("D", np.array([0.5]))
    m.E = Param("E", np.array([1.05]))
    m.V = Var("V", np.array([1.0]))
    m.X = Param("X", np.array([0.3]))
    if with_inter:
        pe = Intermediate("pe_elec", m.E * m.V * sin(m.delta) / m.X)
        m.delta_eq = Ode("delta_eq", 376.99111843077515 * (m.omega - 1.0), m.delta)
        m.omega_eq = Ode("omega_eq", (m.Pm - pe - m.D * (m.omega - 1.0)) / (2 * m.H), m.omega)
    else:
        pe = m.E * m.V * sin(m.delta) / m.X
        m.delta_eq = Ode("delta_eq", 376.99111843077515 * (m.omega - 1.0), m.delta)
        m.omega_eq = Ode("omega_eq", (m.Pm - pe - m.D * (m.omega - 1.0)) / (2 * m.H), m.omega)
    return DeviceTemplate.from_model("swing_gen", m)


def test_template_structural_key_independent_of_suffix_and_units():
    clear_template_unit_cache()
    m1 = Model()
    m1.x_a = Var("x_a", np.array([1.0, 2.0]))
    m1.k_a = Param("k_a", np.array([0.5, 0.7]))
    m1.eq_a = Ode("eq_a", -m1.k_a * m1.x_a, m1.x_a)
    t1 = DeviceTemplate.from_model("decay", m1, strip_suffix="_a")

    m2 = Model()
    m2.x_other = Var("x_other", np.array([3.0, 4.0, 5.0, 6.0]))
    m2.k_other = Param("k_other", np.array([9.0, 8.0, 7.0, 6.0]))
    m2.eq_other = Ode("eq_other", -m2.k_other * m2.x_other, m2.x_other)
    t2 = DeviceTemplate.from_model("decay", m2, strip_suffix="_other")

    assert t1.structural_key == t2.structural_key
    assert t1.var_names == ("x",)
    assert t1.param_names == ("k",)
    assert t1.eqn_names == ("eq",)
    assert t1.ode_mask == (True,)
    assert t1.ode_diff_vars == ("x",)

    # Cached 1-unit system is reused across instances sharing structural_key
    u1, y1 = t1.get_unit_system()
    u2, y2 = t2.get_unit_system()
    assert u1 is u2
    assert y1 is y2
    assert u1.eqn_size == 1 and u1.vsize == 1


@pytest.mark.parametrize("with_inter", [False, True])
def test_device_block_dae_parity_inline_and_module(tmp_path, with_inter):
    n = 6
    rng = np.random.default_rng(42)
    delta0 = rng.uniform(0.05, 0.4, n)
    omega0 = np.ones(n)
    V0 = rng.uniform(0.95, 1.05, n)
    H_v = rng.uniform(2.5, 6.0, n)
    D_v = rng.uniform(0.1, 1.0, n)
    E_v = rng.uniform(1.0, 1.15, n)
    X_v = rng.uniform(0.2, 0.5, n)
    Pm_v = E_v * V0 * np.sin(delta0) / X_v

    # Reference pure symbolic model
    m_ref = Model()
    m_ref.delta = Var("delta", delta0.copy())
    m_ref.omega = Var("omega", omega0.copy())
    m_ref.V = Var("V", V0.copy())
    m_ref.V_ref = Param("V_ref", V0.copy())
    m_ref.Pm = Param("Pm", Pm_v.copy())
    m_ref.H = Param("H", H_v.copy())
    m_ref.D = Param("D", D_v.copy())
    m_ref.E = Param("E", E_v.copy())
    m_ref.X = Param("X", X_v.copy())
    pe_ref = m_ref.E * m_ref.V * sin(m_ref.delta) / m_ref.X
    m_ref.delta_eq = Ode("delta_eq", 376.99111843077515 * (m_ref.omega - 1.0), m_ref.delta)
    m_ref.omega_eq = Ode("omega_eq", (m_ref.Pm - pe_ref - m_ref.D * (m_ref.omega - 1.0)) / (2 * m_ref.H), m_ref.omega)
    m_ref.V_pin = Eqn("V_pin", m_ref.V - m_ref.V_ref)
    sdae_ref, y_ref = m_ref.create_instance()
    num_ref = made_numerical(sdae_ref, y_ref, sparse=True, backend="inline")

    # DeviceBlock model
    tmpl = _make_swing_template(with_inter=with_inter)
    m_db = Model()
    m_db.delta = Var("delta", delta0.copy())
    m_db.omega = Var("omega", omega0.copy())
    m_db.V = Var("V", V0.copy())
    m_db.V_ref = Param("V_ref", V0.copy())
    m_db.Pm = Param("Pm", Pm_v.copy())
    m_db.H = Param("H", H_v.copy())
    m_db.D = Param("D", D_v.copy())
    m_db.E = Param("E", E_v.copy())
    m_db.X = Param("X", X_v.copy())
    m_db.swing_blk = DeviceBlock(
        name="swing_blk",
        template=tmpl,
        n_units=n,
        var_bindings={"delta": m_db.delta, "omega": m_db.omega, "V": m_db.V},
        param_bindings={"Pm": m_db.Pm, "H": m_db.H, "D": m_db.D, "E": m_db.E, "X": m_db.X},
        eqn_names={"delta_eq": "delta_eq", "omega_eq": "omega_eq"},
    )
    m_db.V_pin = Eqn("V_pin", m_db.V - m_db.V_ref)
    sdae_db, y_db = m_db.create_instance()

    assert isinstance(sdae_db, DAE)
    assert list(sdae_db.a.object_list) == list(sdae_ref.a.object_list)
    assert sdae_db.eqn_size == sdae_ref.eqn_size
    assert sdae_db.vsize == sdae_ref.vsize
    np.testing.assert_array_equal(sdae_db.M.toarray(), sdae_ref.M.toarray())

    # Direct Equations.F parity
    y_test = deepcopy(y_ref)
    y_test.array[:] = y_ref.array * (1.0 + 0.05 * rng.standard_normal(y_ref.total_size))
    np.testing.assert_allclose(sdae_db.F(0.0, y_test), sdae_ref.F(0.0, y_test), rtol=1e-15, atol=1e-15)

    # Inline fallback parity
    num_inline = made_numerical(sdae_db, y_db, sparse=True, backend="inline")
    np.testing.assert_allclose(
        num_inline.F(0.0, y_test.array, num_inline.p),
        num_ref.F(0.0, y_test.array, num_ref.p),
        rtol=1e-15,
        atol=1e-15,
    )
    np.testing.assert_allclose(
        num_inline.J(0.0, y_test.array, num_inline.p).toarray(),
        num_ref.J(0.0, y_test.array, num_ref.p).toarray(),
        rtol=1e-15,
        atol=1e-15,
    )

    # Module (Numba) fallback parity
    num_mod = made_numerical(
        sdae_db, y_db, sparse=True, backend="module", jit=False, directory=str(tmp_path / f"mod_{with_inter}")
    )
    np.testing.assert_allclose(
        num_mod.F(0.0, y_test.array, num_mod.p),
        num_ref.F(0.0, y_test.array, num_ref.p),
        rtol=1e-15,
        atol=1e-15,
    )
    np.testing.assert_allclose(
        num_mod.J(0.0, y_test.array, num_mod.p).toarray(),
        num_ref.J(0.0, y_test.array, num_ref.p).toarray(),
        rtol=1e-15,
        atol=1e-15,
    )


def test_device_block_scatter_add_multiple_units_same_bus():
    """Verify eqn_accumulate=True when multiple units inject into the same bus equation."""
    nb = 3
    n_gen = 4
    bus_of_gen = np.array([0, 0, 1, 2], dtype=np.int32)  # two gens on bus 0!

    # Template: algebraic current injection + scatter-add into bus KCL
    mt = Model()
    mt.u = Var("u", np.array([1.0]))
    mt.i_inj = Var("i_inj", np.array([0.5]))
    mt.g = Param("g", np.array([0.5]))
    mt.i_def = Eqn("i_def", mt.i_inj - mt.g * mt.u)
    mt.bus_add = Eqn("bus_add", -mt.i_inj)
    tmpl = DeviceTemplate.from_model(
        "shunt_gen", mt, eqn_accumulate={"i_def": False, "bus_add": True}
    )

    # DeviceBlock model
    m = Model()
    m.u_bus = Var("u_bus", np.array([1.0, 0.98, 1.02]))
    m.i_gen = Var("i_gen", np.array([0.1, 0.2, 0.3, 0.4]))
    m.g_gen = Param("g_gen", np.array([0.1, 0.2, 0.3, 0.4]))
    m.i_load = Param("i_load", np.array([0.3, 0.3, 0.4]))
    m.kcl = Eqn("kcl", m.u_bus + m.i_load)  # scatter-add will add -sum(i_gen at bus)
    m.gen_blk = DeviceBlock(
        name="gen_blk",
        template=tmpl,
        n_units=n_gen,
        var_bindings={"u": ("u_bus", bus_of_gen), "i_inj": m.i_gen},
        param_bindings={"g": m.g_gen},
        eqn_names={"i_def": "i_def_gen", "bus_add": "bus_add_gen"},
        eqn_target_maps={"bus_add": ("kcl", bus_of_gen)},
    )
    eqs, y0 = m.create_instance()
    assert eqs.eqn_size == nb + n_gen
    assert list(eqs.a.object_list) == ["kcl", "i_def_gen"]

    # Check direct Python F evaluation
    F_py = eqs.g(y0)
    expected_kcl = np.array([
        1.0 + 0.3 - (0.1 + 0.2),  # bus 0 has gen 0 and gen 1
        0.98 + 0.3 - 0.3,         # bus 1 has gen 2
        1.02 + 0.4 - 0.4,         # bus 2 has gen 3
    ])
    expected_idef = np.array([
        0.1 - 0.1 * 1.0,
        0.2 - 0.2 * 1.0,
        0.3 - 0.3 * 0.98,
        0.4 - 0.4 * 1.02,
    ])
    np.testing.assert_allclose(F_py[:nb], expected_kcl, rtol=1e-15, atol=1e-15)
    np.testing.assert_allclose(F_py[nb:], expected_idef, rtol=1e-15, atol=1e-15)

    # Check expanded inline numerical F and J
    num = made_numerical(eqs, y0, sparse=True, backend="inline")
    np.testing.assert_allclose(num.F(y0.array, num.p), F_py, rtol=1e-15, atol=1e-15)
    J = num.J(y0.array, num.p).toarray()
    # d(kcl[0])/d(i_gen[0]) == -1, d(kcl[0])/d(i_gen[1]) == -1
    assert J[0, nb + 0] == pytest.approx(-1.0)
    assert J[0, nb + 1] == pytest.approx(-1.0)
    assert J[1, nb + 2] == pytest.approx(-1.0)
    assert J[2, nb + 3] == pytest.approx(-1.0)
    # d(i_def_gen[0])/d(u_bus[0]) == -0.1, d(i_def_gen[1])/d(u_bus[0]) == -0.2
    assert J[nb + 0, 0] == pytest.approx(-0.1)
    assert J[nb + 1, 0] == pytest.approx(-0.2)


def test_device_block_slice_broadcast_const_table_and_custom_mass():
    """Verify slice bindings, broadcast scalar Var, inline const_param_tables, and custom mass_diag."""
    mt = Model()
    mt.x = Var("x", np.array([1.0]))
    mt.w_ref = Var("w_ref", np.array([1.0]))
    mt.k = Param("k", np.array([2.0]))
    mt.eq = Ode("eq", -mt.k * (mt.x - mt.w_ref), mt.x)
    tmpl = DeviceTemplate.from_model("sliced_lag", mt, mass_diag={"eq": 2.5})

    m = Model()
    m.x_all = Var("x_all", np.array([1.0, 2.0, 3.0, 4.0]))
    m.w_coi = Var("w_coi", np.array([1.0]))
    m.blk_lo = DeviceBlock(
        name="blk_lo",
        template=tmpl,
        n_units=2,
        var_bindings={"x": ("x_all", slice(0, 2)), "w_ref": m.w_coi},
        const_param_tables={"k": np.array([1.5, 2.5])},
        eqn_names={"eq": "eq_lo"},
    )
    m.blk_hi = DeviceBlock(
        name="blk_hi",
        template=tmpl,
        n_units=2,
        var_bindings={"x": ("x_all", slice(2, 4)), "w_ref": m.w_coi},
        const_param_tables={"k": np.array([3.5, 4.5])},
        eqn_names={"eq": "eq_hi"},
    )
    m.coi_eq = Eqn("coi_eq", m.w_coi - 1.0)

    sdae, y0 = m.create_instance()
    assert sdae.eqn_size == 5 and sdae.vsize == 5
    M = sdae.M.toarray()
    for i in range(4):
        assert M[i, i] == pytest.approx(2.5)
    assert M[4, 4] == 0.0

    F = sdae.F(0.0, y0)
    np.testing.assert_allclose(
        F[:4], np.array([-1.5 * 0.0, -2.5 * 1.0, -3.5 * 2.0, -4.5 * 3.0]), rtol=1e-15, atol=1e-15
    )

    # Offset resolution check
    vo_hi = m.blk_hi.resolve_var_offsets(sdae.var_address)
    np.testing.assert_array_equal(vo_hi[0], np.array([2, 3], dtype=np.int32))
    np.testing.assert_array_equal(vo_hi[1], np.array([4, 4], dtype=np.int32))


def test_device_block_validation_and_edge_cases():
    mt = Model()
    mt.x = Var("x", np.array([1.0]))
    mt.eq = Ode("eq", -mt.x, mt.x)
    tmpl = DeviceTemplate.from_model("tiny", mt)

    # Missing var binding
    with pytest.raises(KeyError, match="missing var binding"):
        DeviceBlock("b", tmpl, 2, var_bindings={})

    # Ode cannot scatter-add
    with pytest.raises(ValueError, match="cannot scatter-add"):
        DeviceBlock("b", tmpl, 2, var_bindings={"x": "x"}, eqn_accumulate={"eq": True})

    # n_units == 0 allowed cleanly
    m0 = Model()
    m0.x = Var("x", np.zeros(0))
    m0.z = Var("z", np.array([1.0]))
    m0.eq_z = Eqn("eq_z", m0.z - 1.0)
    m0.b0 = DeviceBlock("b0", tmpl, 0, var_bindings={"x": m0.x}, eqn_names={"eq": "eq_0"})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        eqs0, y0 = m0.create_instance()
    assert eqs0.eqn_size == 1 and eqs0.vsize == 1


def test_device_block_iparam_selectors_inline_and_module(tmp_path):
    """Verify expand_to_eqns handles IdxParam slice/gather/broadcast/full selectors without Idxidx errors."""
    mt = Model()
    mt.x = Var("x", np.array([1.0]))
    mt.mode = IdxParam("mode", np.array([1]))
    mt.k = Param("k", np.array([2.0]))
    mt.eq = Ode("eq", -mt.k * mt.x * mt.mode + (1 - mt.mode) * (mt.x - 0.5), mt.x)
    tmpl = DeviceTemplate.from_model("mode_lag", mt)

    m = Model()
    m.x_sub = Var("x_sub", np.array([1.2, 2.3]))
    m.x_full = Var("x_full", np.array([0.4, 0.8, 1.2, 1.6]))
    m.x_gath = Var("x_gath", np.array([0.5, 1.5, 2.5]))
    m.x_bcast = Var("x_bcast", np.array([3.0, 4.0]))
    m.modes = IdxParam("modes", np.array([1, 0, 1, 0]))
    m.k_all = Param("k_all", np.array([1.5, 2.0, 2.5, 3.0]))

    m.blk_sub = DeviceBlock(
        name="blk_sub",
        template=tmpl,
        n_units=2,
        var_bindings={"x": m.x_sub},
        param_bindings={"k": ("k_all", slice(0, 2))},
        iparam_bindings={"mode": ("modes", slice(0, 2))},
        eqn_names={"eq": "eq_sub"},
    )
    m.blk_full = DeviceBlock(
        name="blk_full",
        template=tmpl,
        n_units=4,
        var_bindings={"x": m.x_full},
        param_bindings={"k": ("k_all", slice(0, 4))},
        iparam_bindings={"mode": ("modes", slice(0, 4))},
        eqn_names={"eq": "eq_full"},
    )
    m.blk_gath = DeviceBlock(
        name="blk_gath",
        template=tmpl,
        n_units=3,
        var_bindings={"x": m.x_gath},
        param_bindings={"k": ("k_all", np.array([3, 1, 0]))},
        iparam_bindings={"mode": ("modes", np.array([3, 1, 0]))},
        eqn_names={"eq": "eq_gath"},
    )
    m.blk_bcast = DeviceBlock(
        name="blk_bcast",
        template=tmpl,
        n_units=2,
        var_bindings={"x": m.x_bcast},
        param_bindings={"k": ("k_all", np.array([2, 2]))},
        iparam_bindings={"mode": ("modes", np.array([2, 2]))},
        eqn_names={"eq": "eq_bcast"},
    )

    sdae, y0 = m.create_instance()
    f_direct = sdae.F(0.0, y0)

    # Analytical reference
    def _eval_ref(x, k, mode):
        return -k * x * mode + (1 - mode) * (x - 0.5)

    modes_v = np.array([1, 0, 1, 0], dtype=np.int64)
    k_v = np.array([1.5, 2.0, 2.5, 3.0])
    f_expected = np.concatenate([
        _eval_ref(np.array([1.2, 2.3]), k_v[0:2], modes_v[0:2]),
        _eval_ref(np.array([0.4, 0.8, 1.2, 1.6]), k_v[0:4], modes_v[0:4]),
        _eval_ref(np.array([0.5, 1.5, 2.5]), k_v[[3, 1, 0]], modes_v[[3, 1, 0]]),
        _eval_ref(np.array([3.0, 4.0]), k_v[[2, 2]], modes_v[[2, 2]]),
    ])
    j_diag_expected = np.concatenate([
        -k_v[0:2] * modes_v[0:2] + (1 - modes_v[0:2]),
        -k_v[0:4] * modes_v[0:4] + (1 - modes_v[0:4]),
        -k_v[[3, 1, 0]] * modes_v[[3, 1, 0]] + (1 - modes_v[[3, 1, 0]]),
        -k_v[[2, 2]] * modes_v[[2, 2]] + (1 - modes_v[[2, 2]]),
    ])
    np.testing.assert_allclose(f_direct, f_expected, rtol=1e-15, atol=1e-15)

    num_inline = made_numerical(sdae, y0, sparse=True, backend="inline")
    np.testing.assert_allclose(num_inline.F(0.0, y0.array, num_inline.p), f_expected, rtol=1e-15, atol=1e-15)
    np.testing.assert_allclose(
        np.diag(num_inline.J(0.0, y0.array, num_inline.p).toarray()),
        j_diag_expected,
        rtol=1e-15,
        atol=1e-15,
    )

    for jit_flag in (False, True):
        num_mod = made_numerical(
            sdae,
            y0,
            sparse=True,
            backend="module",
            jit=jit_flag,
            directory=str(tmp_path / f"iparam_mod_jit_{int(jit_flag)}"),
        )
        np.testing.assert_allclose(num_mod.F(0.0, y0.array, num_mod.p), f_expected, rtol=1e-15, atol=1e-15)
        np.testing.assert_allclose(
            np.diag(num_mod.J(0.0, y0.array, num_mod.p).toarray()),
            j_diag_expected,
            rtol=1e-15,
            atol=1e-15,
        )


def test_device_block_cross_process_hashseed_determinism(tmp_path):
    """Verify DeviceTemplate, DeviceBlock, Equations, and Eqn.derivatives are PYTHONHASHSEED-invariant."""
    probe = """
import json
import numpy as np
from Solverz import DeviceBlock, DeviceTemplate, Eqn, IdxParam, Model, Ode, Param, Var, sin

mt = Model()
mt.zeta = Var("zeta", np.array([0.2]))
mt.alpha = Var("alpha", np.array([1.0]))
mt.mu = Var("mu", np.array([0.95]))
mt.p_c = Param("p_c", np.array([0.8]))
mt.p_a = Param("p_a", np.array([4.0]))
mt.p_b = Param("p_b", np.array([0.5]))
mt.flag_b = IdxParam("flag_b", np.array([1]))
mt.flag_a = IdxParam("flag_a", np.array([0]))
mt.eq1 = Ode("eq1", mt.p_b * (mt.alpha - 1.0) + mt.flag_b * mt.zeta, mt.zeta)
mt.eq2 = Ode("eq2", (mt.p_c - mt.mu * sin(mt.zeta) + mt.flag_a) / mt.p_a, mt.alpha)
tmpl = DeviceTemplate.from_model("probe_tmpl", mt)

m = Model()
m.z = Var("z", np.array([0.1, 0.2, 0.3]))
m.a = Var("a", np.array([1.0, 1.0, 1.0]))
m.u = Var("u", np.array([0.98, 1.01, 1.02]))
m.pc = Param("pc", np.array([0.5, 0.6, 0.7]))
m.pa = Param("pa", np.array([3.0, 4.0, 5.0]))
m.pb = Param("pb", np.array([0.2, 0.3, 0.4]))
m.fb = IdxParam("fb", np.array([1, 0, 1]))
m.fa = IdxParam("fa", np.array([0, 1, 0]))
m.blk = DeviceBlock(
    name="blk",
    template=tmpl,
    n_units=3,
    var_bindings={"zeta": m.z, "alpha": m.a, "mu": m.u},
    param_bindings={"p_c": m.pc, "p_a": m.pa, "p_b": m.pb},
    iparam_bindings={"flag_b": m.fb, "flag_a": m.fa},
    eqn_names={"eq1": "eq1_blk", "eq2": "eq2_blk"},
)
m.idx_tie = Eqn("idx_tie", m.u[0] + 2.0 * m.u[1] + 3.0 * m.u[2] - 6.0)
eqs, y0 = m.create_instance()
eqs.EQNs["idx_tie"].derive_derivative()

payload = {
    "var_names": list(tmpl.var_names),
    "param_names": list(tmpl.param_names),
    "iparam_names": list(tmpl.iparam_names),
    "structural_key": tmpl.structural_key,
    "ref_vars": list(m.blk.referenced_var_names),
    "ref_params": list(m.blk.referenced_param_names),
    "eqs_param_keys": list(eqs.PARAM.keys()),
    "eqs_symbol_keys": list(eqs.SYMBOLS.keys()),
    "idx_tie_deriv_keys": list(eqs.EQNs["idx_tie"].derivatives.keys()),
}
print(json.dumps(payload, sort_keys=False))
"""
    results = []
    for seed in ("1", "2", "42"):
        env = dict(os.environ)
        env["PYTHONHASHSEED"] = seed
        proc = subprocess.run(
            [sys.executable, "-c", probe],
            env=env,
            cwd=tmp_path,
            capture_output=True,
            text=True,
            check=True,
        )
        results.append(json.loads(proc.stdout.strip().splitlines()[-1]))

    assert results[0] == results[1] == results[2], f"Hashseed drift detected: {results}"
