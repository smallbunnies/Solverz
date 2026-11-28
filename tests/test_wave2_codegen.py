"""Wave 2 codegen tests: budget-chunked F/J/NodeTable, public J_data/jac_pattern,
unified setting['spm'] CSR Mat_Mul, fast jit=False (np_custom_function),
cache-safe rendering, and Layer 1 polish invariants."""
from __future__ import annotations

import importlib
import os
import pickle
import sys

import numpy as np
import pytest
import scipy.sparse as sps

import Solverz
from Solverz import (
    AE,
    AliasVar,
    Eqn,
    Intermediate,
    Mat_Mul,
    Model,
    Ode,
    Param,
    TimeSeriesParam,
    Var,
    made_numerical,
    module_printer,
    nr_method,
    sin,
    cos,
)
from Solverz.num_api.sparse_ops import CooToCsc, precompute_csc_map


def _build_coupled_dae(n: int):
    """Coupled scalar nonlinear DAE with ``n`` ODE states."""
    m = Model()
    for i in range(n):
        setattr(m, f'x{i}', Var(f'x{i}', 0.5 + 0.01 * (i % 7)))
        setattr(m, f'k{i}', Param(f'k{i}', 1.0 + 0.05 * (i % 5)))
    for i in range(n):
        xi = getattr(m, f'x{i}')
        xprev = getattr(m, f'x{(i - 1) % n}')
        xnext = getattr(m, f'x{(i + 1) % n}')
        ki = getattr(m, f'k{i}')
        setattr(
            m,
            f'f{i}',
            Ode(f'f{i}', -ki * xi + 0.2 * sin(xprev) + 0.1 * xi * xnext, diff_var=xi),
        )
    return m.create_instance()


def _reconstruct_from_jdata(mdl, *args):
    row, col, shape = mdl.jac_pattern
    data = mdl.J_data(*args)
    return sps.coo_array((data, (row, col)), shape=shape).tocsc()


# ---------------------------------------------------------------------------
# 1. Budget-chunked F and J parity (jit=True and jit=False)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('jit', [False, True])
def test_chunked_dae_parity_and_structure(tmp_path, jit):
    sdae, y0 = _build_coupled_dae(90)
    mdl_inline = made_numerical(sdae, y0, backend='inline', sparse=True)
    mdl_mod, code = made_numerical(
        sdae, y0, backend='module', directory=str(tmp_path), jit=jit, output_code=True
    )

    mod_src = code['module']
    assert 'def _sz_F_chunk_0(' in mod_src
    assert 'def _sz_F_chunk_1(' in mod_src
    assert 'def _sz_J_chunk_0(' in mod_src
    assert 'def _sz_J_chunk_1(' in mod_src
    # Anti-inlining invariant: chunked dispatchers MUST be plain Python
    assert '@njit(cache=True)\ndef inner_F(' not in mod_src
    assert '@njit(cache=True)\ndef inner_J(' not in mod_src
    if jit:
        assert '@njit(cache=True)\ndef _sz_F_chunk_0(' in mod_src
        assert '@njit(cache=True)\ndef _sz_J_chunk_0(' in mod_src
    else:
        assert '@njit' not in mod_src
        assert 'import Solverz.num_api.np_custom_function as SolCF' in mod_src

    rng = np.random.default_rng(42)
    y_test = y0.derive_alias('') if hasattr(y0, 'derive_alias') else y0
    y_arr = y0.array.copy()
    for trial in range(3):
        y_probe = y0.array + rng.uniform(-0.3, 0.3, size=y_arr.shape)
        F_i = mdl_inline.F(0.1 * trial, y_probe, mdl_inline.p)
        F_m = mdl_mod.F(0.1 * trial, y_probe, mdl_mod.p)
        np.testing.assert_allclose(F_m, F_i, rtol=1e-12, atol=1e-13)

        J_i = mdl_inline.J(0.1 * trial, y_probe, mdl_inline.p)
        J_m = mdl_mod.J(0.1 * trial, y_probe, mdl_mod.p)
        np.testing.assert_allclose(J_m.toarray(), J_i.toarray(), rtol=1e-12, atol=1e-13)

        J_from_data = _reconstruct_from_jdata(mdl_mod, 0.1 * trial, y_probe, mdl_mod.p)
        np.testing.assert_allclose(J_from_data.toarray(), J_i.toarray(), rtol=1e-12, atol=1e-13)


def test_chunked_fdae_with_timeseries_trigger_and_nested_matmul(tmp_path, monkeypatch):
    """Exercise chunked F/J with FDAE AliasVar, TimeSeriesParam, triggerable
    Param, fast-path nested Mat_Mul, and fallback Mat_Mul(-A, x)."""
    monkeypatch.setenv('SOLVERZ_CHUNK_MAX_ITEMS', '2')

    m = Model()
    m.x = Var('x', [0.5, 0.8])
    m.z = Var('z', [0.3, 0.6])
    m.x0 = AliasVar('x', init=m.x)
    m.z0 = AliasVar('z', init=m.z)
    m.A = Param('A', [[2.0, 0.5], [0.5, 1.5]], dim=2, sparse=True)
    m.B = Param('B', [[1.0, -0.2], [0.2, 1.0]], dim=2, sparse=True)
    m.ts = TimeSeriesParam('ts', v_series=[1.0, 2.0], time_series=[0.0, 1.0])
    m.tr = Param('tr', [1.0, 1.0], triggerable=True, trigger_var=['x'],
                 trigger_fun=lambda x: x + 1.0)
    m.f0 = Eqn('f0', Mat_Mul(m.A, Mat_Mul(m.B, m.x)) - m.x0 - m.ts)
    m.f1 = Eqn('f1', m.z * m.tr - m.z0 + cos(m.x))
    m.f2 = Eqn('f2', sin(m.x[0]) + m.z[1] - 0.5)

    sfdae, y0 = m.create_instance()
    mdl_inline = made_numerical(sfdae, y0, backend='inline', sparse=True)
    mdl_mod, code = made_numerical(
        sfdae, y0, backend='module', directory=str(tmp_path), jit=True, output_code=True
    )

    assert 'def _sz_F_chunk_0(' in code['module']
    assert 'SolCF.csr_matvec(' in code['module']

    y_cur = y0.array + 0.15
    y_prev = y0.array - 0.05
    F_i = mdl_inline.F(0.4, y_cur, mdl_inline.p, y_prev)
    F_m = mdl_mod.F(0.4, y_cur, mdl_mod.p, y_prev)
    np.testing.assert_allclose(F_m, F_i, rtol=1e-12, atol=1e-13)

    J_i = mdl_inline.J(0.4, y_cur, mdl_inline.p, y_prev)
    J_m = mdl_mod.J(0.4, y_cur, mdl_mod.p, y_prev)
    np.testing.assert_allclose(J_m.toarray(), J_i.toarray(), rtol=1e-12, atol=1e-13)

    J_d = _reconstruct_from_jdata(mdl_mod, 0.4, y_cur, mdl_mod.p, y_prev)
    np.testing.assert_allclose(J_d.toarray(), J_i.toarray(), rtol=1e-12, atol=1e-13)


# ---------------------------------------------------------------------------
# 2. Budget-chunked NodeTable (inner_H / inner_DH)
# ---------------------------------------------------------------------------

def test_chunked_node_table_parity(tmp_path):
    """80 chained Intermediates exceed the 64-item budget and must split
    ``inner_H`` into budget-bounded ``@njit(cache=True)`` chunks."""
    m = Model()
    m.x = Var('x', [0.4, 0.6])
    m.a = Param('a', 0.15)
    prev = m.x
    for i in range(80):
        node = Intermediate(f'h_{i}', sin(m.a * prev) + 0.5 * prev)
        setattr(m, f'h_{i}', node)
        prev = node
    m.f = Eqn('f', prev - m.x)

    sae, y0 = m.create_instance()
    mdl_inline = made_numerical(sae, y0, backend='inline', sparse=True)
    mdl_mod, code = made_numerical(
        sae, y0, backend='module', directory=str(tmp_path), jit=True, output_code=True
    )

    mod_src = code['module']
    assert 'def _sz_inner_H_chunk_0(' in mod_src
    assert 'def _sz_inner_H_chunk_1(' in mod_src
    assert '@njit(cache=True)\ndef inner_H(' not in mod_src
    assert '@njit(cache=True)\ndef _sz_inner_H_chunk_0(' in mod_src

    y_probe = np.array([0.7, -0.3])
    np.testing.assert_allclose(
        mdl_mod.F(y_probe, mdl_mod.p), mdl_inline.F(y_probe, mdl_inline.p),
        rtol=1e-12, atol=1e-13,
    )
    np.testing.assert_allclose(
        mdl_mod.J(y_probe, mdl_mod.p).toarray(),
        mdl_inline.J(y_probe, mdl_inline.p).toarray(),
        rtol=1e-12, atol=1e-13,
    )


# ---------------------------------------------------------------------------
# 3. Public mdl.J_data and mdl.jac_pattern API across all backends
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('backend,jit', [
    ('inline', False),
    ('module', False),
    ('module', True),
])
def test_public_J_data_and_jac_pattern_parity_and_non_aliasing(tmp_path, backend, jit):
    m = Model()
    m.x = Var('x', [0.5, 0.7])
    m.A = Param('A', [[2.0, 1.0], [1.0, 3.0]], dim=2, sparse=True)
    m.b = Param('b', [4.0, 5.0])
    m.eqn = Eqn('f', m.x * Mat_Mul(m.A, m.x) - m.b)
    sae, y0 = m.create_instance()

    mdl = made_numerical(
        sae, y0, backend=backend, sparse=True, directory=str(tmp_path), jit=jit
    )
    assert mdl.jac_pattern is not None
    row, col, shape = mdl.jac_pattern
    assert shape == (2, 2)
    assert len(row) == len(col)

    y1 = np.array([0.5, 0.7])
    y2 = np.array([1.2, -0.4])
    d1 = mdl.J_data(y1, mdl.p)
    d1_snap = d1.copy()
    d2 = mdl.J_data(y2, mdl.p)
    # Non-aliasing: second J_data call must NOT overwrite d1
    np.testing.assert_array_equal(d1, d1_snap)
    assert not np.shares_memory(d1, d2)

    J1_ref = mdl.J(y1, mdl.p).toarray()
    J2_ref = mdl.J(y2, mdl.p).toarray()
    np.testing.assert_allclose(
        sps.coo_array((d1, (row, col)), shape=shape).tocsc().toarray(),
        J1_ref, rtol=1e-13, atol=1e-14,
    )
    np.testing.assert_allclose(
        sps.coo_array((d2, (row, col)), shape=shape).tocsc().toarray(),
        J2_ref, rtol=1e-13, atol=1e-14,
    )


def test_public_J_data_via_module_printer_render(tmp_path, monkeypatch):
    m = Model()
    m.x = Var('x', [1.0, 2.0])
    m.f1 = Eqn('f1', m.x[0] ** 2 + m.x[1])
    m.f2 = Eqn('f2', sin(m.x[0]) + m.x[1] ** 3)
    sae, y0 = m.create_instance()

    out_dir = str(tmp_path / 'rendered')
    module_printer(sae, y0, 'jdata_rendered_mod', directory=out_dir, jit=True).render()
    monkeypatch.syspath_prepend(out_dir)
    mod = importlib.import_module('jdata_rendered_mod')
    mdl = mod.mdl
    assert mdl.jac_pattern is not None
    J_ref = mdl.J(mod.y, mdl.p)
    J_rec = _reconstruct_from_jdata(mdl, mod.y, mdl.p)
    np.testing.assert_allclose(J_rec.toarray(), J_ref.toarray(), rtol=1e-13, atol=1e-14)


# ---------------------------------------------------------------------------
# 4. Unified setting["spm"] CSR + direct AE + large matrix (> numba_freezes)
# ---------------------------------------------------------------------------

def test_unified_spm_csr_direct_AE_without_model(tmp_path):
    """Direct ``AE`` (without ``Model.create_instance()``) has no synthetic
    ``A_data/A_indices/A_indptr/A_shape0`` params yet still uses CSR fast path."""
    from Solverz.sym_algebra.symbols import iVar
    from Solverz.variable.variables import as_Vars

    A_mat = sps.csc_array([[2.0, 0.5], [-0.5, 3.0]])
    x = iVar('x', [0.0, 0.0])
    A = Param('A', A_mat, dim=2, sparse=True)
    b = Param('b', [1.0, 2.0])
    f = Eqn('f', Mat_Mul(A, x) - b)
    sae = AE([f])
    sae.PARAM['A'] = A
    sae.PARAM['b'] = b
    y0 = as_Vars([x])

    mdl, code = made_numerical(
        sae, y0, backend='module', directory=str(tmp_path), jit=True, output_code=True
    )
    assert 'setting["spm"]["A"]' in code['module']
    assert 'SolCF.csr_matvec(' in code['module']
    sol = nr_method(mdl, y0)
    expected = np.linalg.solve(A_mat.toarray(), np.array([1.0, 2.0]))
    np.testing.assert_allclose(sol.y.array, expected, atol=1e-11)


def test_unified_spm_csr_large_matrix_not_frozen_in_numba(tmp_path):
    """Sparse matrix exceeding ``numba_freezes`` (> 1000 entries) passes its CSR
    arrays via ``spm_extra_args`` so Numba caching succeeds."""
    n = 1200
    diag = np.full(n, 3.0)
    off = np.full(n - 1, -0.5)
    A_mat = sps.csc_array(sps.diags([off, diag, off], [-1, 0, 1], format='csc'))

    m = Model()
    m.x = Var('x', np.zeros(n))
    m.A = Param('A', A_mat, dim=2, sparse=True)
    m.b = Param('b', np.ones(n))
    m.f = Eqn('f', Mat_Mul(m.A, m.x) - m.b)
    sae, y0 = m.create_instance()

    mdl, code = made_numerical(
        sae, y0, backend='module', directory=str(tmp_path), jit=True, output_code=True
    )
    assert '_sz_spm_A_indptr' in code['F']
    assert 'SolCF.csr_matvec(' in code['module']
    F_val = mdl.F(np.ones(n), mdl.p)
    np.testing.assert_allclose(F_val, A_mat @ np.ones(n) - 1.0, rtol=1e-13, atol=1e-13)


# ---------------------------------------------------------------------------
# 5. Cache-safe rendering (_write_if_changed)
# ---------------------------------------------------------------------------

def test_cache_safe_render_preserves_mtimes(tmp_path):
    m = Model()
    m.x = Var('x', [1.0, 2.0])
    m.f1 = Eqn('f1', m.x[0] ** 2 - 1.0)
    m.f2 = Eqn('f2', m.x[1] - 2.0 * m.x[0])
    sae, y0 = m.create_instance()

    out_dir = str(tmp_path / 'cache_safe')
    module_printer(sae, y0, 'stable_mod', directory=out_dir, jit=True).render()

    mod_dir = os.path.join(out_dir, 'stable_mod')
    py_files = [
        os.path.join(mod_dir, '__init__.py'),
        os.path.join(mod_dir, 'dependency.py'),
        os.path.join(mod_dir, 'num_func.py'),
    ]
    # Backdate all three .py files so any rewrite would visibly advance mtime
    old_ts = 1_700_000_000.0
    for p in py_files:
        os.utime(p, (old_ts, old_ts))
    before = {p: os.stat(p).st_mtime_ns for p in py_files}

    # Identical re-render must leave all three .py files untouched
    module_printer(sae, y0, 'stable_mod', directory=out_dir, jit=True).render()
    after = {p: os.stat(p).st_mtime_ns for p in py_files}
    assert after == before

    # Changing an equation must rewrite num_func.py
    m2 = Model()
    m2.x = Var('x', [1.0, 2.0])
    m2.f1 = Eqn('f1', m2.x[0] ** 3 - 1.0)
    m2.f2 = Eqn('f2', m2.x[1] - 2.0 * m2.x[0])
    sae2, y02 = m2.create_instance()
    module_printer(sae2, y02, 'stable_mod', directory=out_dir, jit=True).render()
    assert os.stat(os.path.join(mod_dir, 'num_func.py')).st_mtime_ns > before[os.path.join(mod_dir, 'num_func.py')]


# ---------------------------------------------------------------------------
# 6. Layer 1 polish invariants (from #25 verification notes)
# ---------------------------------------------------------------------------

def test_coo_to_csc_from_precomputed_readonly_and_pickle_roundtrip():
    row = np.array([0, 1, 0], dtype=np.int32)
    col = np.array([0, 1, 1], dtype=np.int32)
    c0 = CooToCsc(row, col, (2, 2))
    indptr, indices, map_idx, has_dups = precompute_csc_map(row, col, (2, 2))
    c1 = CooToCsc.from_precomputed(indptr.copy(), indices.copy(), map_idx.copy(), has_dups, (2, 2))
    assert not c1.indptr.flags.writeable
    assert not c1.indices.flags.writeable
    c2 = pickle.loads(pickle.dumps(c1))
    assert not c2.indptr.flags.writeable
    assert not c2.indices.flags.writeable
    data = np.array([2.0, 3.0, 4.0])
    np.testing.assert_array_equal(c2(data).toarray(), c0(data).toarray())


def test_klu_z_available_in_top_level_all():
    assert 'KLU_Z_AVAILABLE' in Solverz.__all__
    assert hasattr(Solverz, 'KLU_Z_AVAILABLE')


# ---------------------------------------------------------------------------
# 7. Cross-chunk shared CSE (#53) + integer-indexed Ones(1) stripping + chunked Hvp (#54)
# ---------------------------------------------------------------------------

def test_cross_chunk_shared_cse_prevents_denominator_blowup(tmp_path):
    """Regression test for #53 (COI frequency equation): 120 derivatives sharing
    one 120-term denominator must hoist the denominator once into a shared
    @njit pre-pass instead of duplicating it across 120 chunks."""
    n = 120
    m = Model()
    m.w_coi = Var('w_coi', [1.0])
    m.w = Var('w', np.linspace(0.95, 1.05, n))
    m.Tj = Param('Tj', np.linspace(2.0, 8.0, n))
    m.st = Param('st', np.ones(n))
    num = sum(m.Tj[i] * m.w[i] * m.st[i] for i in range(n))
    den = sum(m.Tj[i] * m.st[i] for i in range(n))
    m.eqn_coi = Eqn('eqn_coi', m.w_coi - num / den)
    m.eqn_w = Eqn('eqn_w', m.w - 1.0)

    sae, y0 = m.create_instance()
    mdl_in = made_numerical(sae, y0, backend='inline', sparse=True)
    mdl_jit, code = made_numerical(
        sae, y0, backend='module', directory=str(tmp_path / 'jit'), jit=True, output_code=True
    )
    mdl_nj = made_numerical(
        sae, y0, backend='module', directory=str(tmp_path / 'nj'), jit=False
    )

    src = code['module']
    assert 'def _sz_J_shared_0(' in src
    assert '@njit(cache=True)\ndef _sz_J_shared_0(' in src
    # Compact O(N) source, NOT O(N^2) blowup
    assert len(src) < 40_000, f'Unexpected source blowup: {len(src)} chars'
    assert src.count('def _sz_J_chunk_') <= 5
    # Integer-indexed scalar derivatives should strip np.ones(1)
    j0_start = src.index('def _sz_J_chunk_0(')
    j0_end = src.find('\ndef ', j0_start + 1)
    j0_body = src[j0_start:j0_end if j0_end != -1 else len(src)]
    assert 'np.ones(1)' not in j0_body

    rng = np.random.default_rng(7)
    y_probe = y0.array + rng.uniform(-0.1, 0.1, size=y0.array.shape)
    np.testing.assert_allclose(mdl_jit.F(y_probe, mdl_jit.p), mdl_in.F(y_probe, mdl_in.p), rtol=1e-13, atol=1e-14)
    np.testing.assert_allclose(mdl_nj.F(y_probe, mdl_nj.p), mdl_in.F(y_probe, mdl_in.p), rtol=1e-13, atol=1e-14)
    np.testing.assert_allclose(
        mdl_jit.J(y_probe, mdl_jit.p).toarray(), mdl_in.J(y_probe, mdl_in.p).toarray(),
        rtol=1e-13, atol=1e-14,
    )
    np.testing.assert_allclose(
        mdl_nj.J(y_probe, mdl_nj.p).toarray(), mdl_in.J(y_probe, mdl_nj.p).toarray(),
        rtol=1e-13, atol=1e-14,
    )


def test_cross_chunk_shared_cse_topological_nested_hoisting():
    """Verify ``hoist_large_shared_subexprs`` handles shared base denominators
    used at multiple powers and nested heavy subexpressions in topological order."""
    from sympy import Symbol
    from Solverz.code_printer.python.cse import hoist_large_shared_subexprs

    xs = [Symbol(f'x{i}', real=True) for i in range(10)]
    ks = [Symbol(f'k{i}', real=True) for i in range(10)]
    denom = sum(xs[i] * ks[i] for i in range(10))

    # Case A: denom appears inside both 1/denom (5 exprs) and 1/denom**2 (5 exprs)
    exprs_a = [xs[i] / denom for i in range(5)] + [ks[i] / denom**2 for i in range(5)]
    hoisted_a, red_a = hoist_large_shared_subexprs(exprs_a)
    assert len(hoisted_a) == 1
    assert hoisted_a[0].rhs == denom
    assert all(not r.has(denom) for r in red_a)

    # Case B: nested heavy subexpression denom (repeated inside B and outside)
    # wrapped inside a non-flattened node (1/B) so SymPy preserves B as a subtree
    B = sin(denom) + cos(denom) + denom**2 + xs[0] * xs[1] + xs[2] * xs[3]
    exprs_b = [xs[0] / denom, xs[1] / denom, xs[2] / B, xs[3] / B, xs[4] / B]
    hoisted_b, red_b = hoist_large_shared_subexprs(exprs_b)
    assert len(hoisted_b) == 2
    assert hoisted_b[0].rhs == denom
    # Second hoisted expression must reference the first hoisted symbol
    assert hoisted_b[1].rhs.has(hoisted_b[0].lhs)
    assert not hoisted_b[1].rhs.has(denom)
    assert all(not r.has(denom) for r in red_b)


@pytest.mark.parametrize('jit', [False, True])
def test_chunked_hvp_parity_and_structure(tmp_path, jit):
    """Verify budget-chunked Hvp codegen matches inline HVP to machine
    precision under both jit=True and jit=False."""
    n = 75
    m = Model()
    for i in range(n):
        setattr(m, f'x{i}', Var(f'x{i}', 0.4 + 0.01 * (i % 5)))
    for i in range(n):
        xi = getattr(m, f'x{i}')
        xn = getattr(m, f'x{(i + 1) % n}')
        setattr(m, f'f{i}', Eqn(f'f{i}', xi**3 + sin(xn) + 0.5 * xi * xn - 1.0))
    sae, y0 = m.create_instance()

    mdl_in = made_numerical(sae, y0, backend='inline', sparse=True, make_hvp=True)
    mdl_mod, code = made_numerical(
        sae, y0, backend='module', directory=str(tmp_path), jit=jit,
        make_hvp=True, output_code=True,
    )

    src = code['module']
    assert 'def _sz_Hvp_chunk_0(' in src
    assert 'def _sz_Hvp_chunk_1(' in src
    assert '@njit(cache=True)\ndef inner_Hvp(' not in src
    if jit:
        assert '@njit(cache=True)\ndef _sz_Hvp_chunk_0(' in src
    else:
        assert '@njit' not in src

    rng = np.random.default_rng(99)
    for _ in range(2):
        y_p = y0.array + rng.uniform(-0.2, 0.2, size=y0.array.shape)
        v_p = rng.uniform(-1.0, 1.0, size=y0.array.shape)
        H_in = mdl_in.HVP(y_p, mdl_in.p, v_p).toarray()
        H_mod = mdl_mod.HVP(y_p, mdl_mod.p, v_p).toarray()
        np.testing.assert_allclose(H_mod, H_in, rtol=1e-12, atol=1e-13)


@pytest.mark.parametrize('jit', [False, True])
def test_chained_shared_prepass_schedules_shared_cse_after_definitions(tmp_path, monkeypatch, jit):
    """Regression test for #58: when one pre-pass group defines a topological
    chain ``_sz_xsh_0, _sz_xsh_1, _sz_xsh_2`` where ``_sz_xsh_1`` and
    ``_sz_xsh_2`` share a compound subexpression referencing ``_sz_xsh_0``
    (e.g. ``sin(_sz_xsh_0) + cos(_sz_xsh_0)``), intra-prepass ``shared_cse_statements``
    must schedule ``_sz_shared_*`` AFTER ``_sz_xsh_0`` is assigned."""
    monkeypatch.setenv('SOLVERZ_CHUNK_MAX_ITEMS', '2')

    m = Model()
    m.u = Var('u', [1.1, 0.9, 1.2, 0.8])
    m.v = Var('v', [0.7, 1.3, 0.6, 1.4])
    m.x = Var('x', [0.5, 0.6, 0.7, 0.8])

    # Heavy base expression S0 (weight >= 8), plus two distinct heavy expressions
    # S1 and S2 that both contain ``sin(S0) + cos(S0)`` (creating a chained
    # _sz_xsh_0 -> _sz_shared_0 -> (_sz_xsh_1, _sz_xsh_2) dependency inside one
    # _sz_F_shared_0 pre-pass function).
    S0 = m.u[0]**2 + m.v[0]**2 + m.u[1]**2 + m.v[1]**2 + m.u[2]**2 + m.v[2]**2
    shared_of_S0 = sin(S0) + cos(S0)
    S1 = 1.0 / (shared_of_S0 + m.u[0] * m.v[1] + m.u[1] * m.v[2] + m.u[2] * m.v[0] + 5.0)
    S2 = 1.0 / (shared_of_S0 + m.u[3] * m.v[0] + m.u[2] * m.v[3] + m.u[1] * m.v[1] + 6.0)

    m.f0 = Eqn('f0', m.x[0] - 1.0 / S0)
    m.f1 = Eqn('f1', m.x[1] - 2.0 / S0)
    m.f2 = Eqn('f2', m.x[2] - S1)
    m.f3 = Eqn('f3', m.x[3] - 2.0 * S1)
    m.f4 = Eqn('f4', m.u[0] - S2)
    m.f5 = Eqn('f5', m.u[1] - 2.0 * S2)
    m.f6 = Eqn('f6', m.u[2] - 1.0)
    m.f7 = Eqn('f7', m.u[3] - 1.0)
    m.f8 = Eqn('f8', m.v - 1.0)

    sae, y0 = m.create_instance()
    mdl_in = made_numerical(sae, y0, backend='inline', sparse=True)
    mdl_mod, code = made_numerical(
        sae, y0, backend='module', directory=str(tmp_path), jit=jit, output_code=True
    )
    assert 'def _sz_F_shared_0(' in code['module']
    assert '_sz_xsh_0' in code['module']
    assert '_sz_xsh_1' in code['module']
    assert '_sz_xsh_2' in code['module']

    y_probe = y0.array + 0.05
    np.testing.assert_allclose(mdl_mod.F(y_probe, mdl_mod.p), mdl_in.F(y_probe, mdl_in.p), rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(
        mdl_mod.J(y_probe, mdl_mod.p).toarray(), mdl_in.J(y_probe, mdl_in.p).toarray(),
        rtol=1e-12, atol=1e-13,
    )


def test_sz_xsh_prefix_explicitly_reserved():
    from Solverz.sym_algebra.reserved import SOLVERZ_INTERNAL_PREFIXES, find_reserved_prefix
    assert '_sz_xsh_' in SOLVERZ_INTERNAL_PREFIXES
    assert find_reserved_prefix('_sz_xsh_0') == '_sz_xsh_'


