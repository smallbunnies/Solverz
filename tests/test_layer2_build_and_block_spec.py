"""Tests for Layer 2 symbolic build optimizations, Hvp fixes, and typed BlockSpec IR."""
import pickle

import numpy as np
import pytest
from scipy.sparse import csc_array

from Solverz import (
    Eqn,
    IdxParam,
    KernelBlock,
    KernelEqn,
    LoopEqn,
    Mat_Mul,
    Model,
    Ode,
    Param,
    Set,
    Sum,
    TimeSeriesParam,
    Var,
    cos,
    made_numerical,
    sin,
)
from Solverz.equation.hvp import Hvp
from Solverz.equation.jac import (
    BlockKind,
    ConstantBlockSpec,
    KernelBlockSpec,
    LoopBlockSpec,
    MutableMatrixBlockSpec,
    SymbolicBlockSpec,
)
from tests.kernel_fixtures import F_two, J_two


def test_eqn_num_eqn_is_lazy_and_fast_paths_are_picklable():
    m = Model()
    m.x = Var('x', [1.0, 2.0])
    m.k = Param('k', 3.0)

    e_const = Eqn('c', 5)
    e_float = Eqn('cf', 2.5)
    e_id = Eqn('id', m.x)
    e_neg = Eqn('neg', -m.x)
    e_scale = Eqn('sc', -2.5 * m.x)
    e_expr = Eqn('ex', sin(m.x) + m.k * m.x)

    for eq in (e_const, e_float, e_id, e_neg, e_scale, e_expr):
        assert 'NUM_EQN' not in eq.__dict__, f'{eq.name} lambdified eagerly'

    assert e_const.NUM_EQN() == 5
    assert e_float.NUM_EQN() == 2.5
    xv = np.array([1.0, 2.0])
    np.testing.assert_array_equal(e_id.NUM_EQN(xv), xv)
    np.testing.assert_array_equal(e_neg.NUM_EQN(xv), -xv)
    np.testing.assert_allclose(e_scale.NUM_EQN(xv), -2.5 * xv)
    np.testing.assert_allclose(e_expr.NUM_EQN(3.0, xv), np.sin(xv) + 3.0 * xv)

    # Fast-path callables are picklable
    for eq, args in ((e_const, ()), (e_id, (xv,)), (e_neg, (xv,)), (e_scale, (xv,))):
        fn = pickle.loads(pickle.dumps(eq.NUM_EQN))
        np.testing.assert_allclose(fn(*args), eq.NUM_EQN(*args))


def test_jacblock_typed_block_spec_covers_all_five_kinds():
    # 1. Constant, Symbolic, MutableMatrix
    m = Model()
    m.x = Var('x', [1.0, 2.0])
    m.y = Var('y', [0.5, 1.5])
    m.A = Param('A', csc_array([[1.0, 2.0], [0.0, 3.0]]), dim=2, sparse=True)
    m.e_const_mat = Eqn('e_const_mat', Mat_Mul(m.A, m.x) - m.y)
    m.e_mut_mat = Eqn('e_mut_mat', m.x * Mat_Mul(m.A, m.x) - m.y)
    m.e_sym = Eqn('e_sym', sin(m.y) - m.x)
    eqs, y0 = m.create_instance()
    eqs.FormJac(y0)

    jb_cm = eqs.jac.blocks['e_const_mat'][m.x.symbol]
    assert isinstance(jb_cm.block_spec, ConstantBlockSpec)
    assert jb_cm.block_kind is BlockKind.CONSTANT
    assert not hasattr(jb_cm, '_kernel_block') and not hasattr(jb_cm, '_loop_eqn_diff')

    jb_cn = eqs.jac.blocks['e_const_mat'][m.y.symbol]
    assert isinstance(jb_cn.block_spec, ConstantBlockSpec)
    assert jb_cn.block_kind is BlockKind.CONSTANT

    jb_mm = eqs.jac.blocks['e_mut_mat'][m.x.symbol]
    assert isinstance(jb_mm.block_spec, MutableMatrixBlockSpec)
    assert jb_mm.block_kind is BlockKind.MUTABLE_MATRIX

    jb_sym = eqs.jac.blocks['e_sym'][m.y.symbol]
    assert isinstance(jb_sym.block_spec, SymbolicBlockSpec)
    assert jb_sym.block_kind is BlockKind.SYMBOLIC

    # 2. LoopBlockSpec
    ml = Model()
    ml.x = Var('x', [0.1, 0.2, 0.3])
    ml.A = Param('A', csc_array([[1.0, 0.5, 0.0], [0.5, 1.0, 0.5], [0.0, 0.5, 1.0]]), dim=2, sparse=True)
    ml.N = Set('N', 3)
    i, j = ml.N.idx('i'), ml.N.idx('j')
    ml.f = LoopEqn('f', outer_index=i, body=ml.x[i] * Sum(ml.A[i, j] * sin(ml.x[j]), j), model=ml)
    eqs_l, y0_l = ml.create_instance()
    eqs_l.FormJac(y0_l)
    jb_loop = eqs_l.jac.blocks['f'][ml.x.symbol]
    assert isinstance(jb_loop.block_spec, LoopBlockSpec)
    assert jb_loop.block_kind is BlockKind.LOOP_KERNEL
    assert hasattr(jb_loop, '_loop_eqn_diff')
    assert jb_loop.block_spec.loop_eqn_diff is jb_loop._loop_eqn_diff

    # 3. KernelBlockSpec
    mk = Model()
    mk.x = Var('x', [0.5, 1.0, 1.5])
    mk.y = Var('y', [2.0, 0.5, 1.0])
    mk.k = Param('k', [1.5, 2.0, 0.5])
    d = np.arange(3)
    mk.f = KernelEqn('f', [mk.x, mk.y, mk.k], F_two, index=(0, 3), blocks=[
        KernelBlock(mk.x, J_two, d, d, index=(0, 3)),
        KernelBlock(mk.y, J_two, d, d, index=(3, 6)),
    ])
    mk.g = KernelEqn('g', [mk.x, mk.y, mk.k], F_two, index=(3, 6), blocks=[
        KernelBlock(mk.x, J_two, d, d, index=(6, 9)),
        KernelBlock(mk.y, J_two, d, d, index=(9, 12)),
    ])
    eqs_k, y0_k = mk.create_instance()
    eqs_k.FormJac(y0_k)
    jb_kern = eqs_k.jac.blocks['f'][mk.x.symbol]
    assert isinstance(jb_kern.block_spec, KernelBlockSpec)
    assert jb_kern.block_kind is BlockKind.KERNEL
    assert hasattr(jb_kern, '_kernel_block')
    assert jb_kern.block_spec.kernel_block is jb_kern._kernel_block


def test_hvp_blocks_sorted_is_dynamic_and_accepts_param():
    m = Model()
    m.x = Var('x', [1.0, 2.0])
    m.tp = TimeSeriesParam('tp', v_series=[1.0, 3.0], time_series=[0.0, 10.0])
    m.f = Eqn('f', m.tp * m.x ** 3 - 1.0)
    eqs, y0 = m.create_instance()
    eqs.FormJac(y0)

    h = Hvp(eqs.jac, PARAM=eqs.PARAM)
    assert 'blocks_sorted' not in h.__dict__
    assert h.blocks_sorted is h.jac1.blocks_sorted
    # Adding a block to jac1 is immediately visible through h.blocks_sorted
    jb = next(iter(h.jac1.blocks['f'].values()))
    h.jac1.add_block('z_extra', m.x.symbol, jb)
    assert 'z_extra' in h.blocks_sorted


def test_eval_var_symbol_handles_indexed_vars_in_dae_and_partial_jac():
    m = Model()
    m.x = Var('x', [1.0, 2.0, 3.0, 4.0])
    m.idx_p = IdxParam('idx_p', [0, 2])
    m.f1 = Ode('f1', -m.x[0] + m.x[1], m.x[0])
    m.f2 = Ode('f2', -m.x[1:3] + cos(m.x[3]), m.x[1:3])
    m.g = Eqn('g', m.x[3] - m.x[0] - 1.0)
    eqs, y0 = m.create_instance()
    eqs.FormJac(y0)

    np.testing.assert_array_equal(eqs.eval_lhs(0.0, y0), np.array([1.0, 2.0, 3.0]))
    np.testing.assert_array_equal(eqs._eval_var_symbol(m.x[m.idx_p], y0), np.array([1.0, 3.0]))

    pjac = eqs.FormPartialJac(y0, eqn_list=['f1', 'f2'], var_list=['x'])
    assert pjac.shape.tolist() == [3, 4]
    num = made_numerical(eqs, y0)
    J = num.J(0.0, y0.array, num.p).toarray()
    assert J.shape == (4, 4)
    np.testing.assert_allclose(J[0, 0], -1.0)
    np.testing.assert_allclose(J[0, 1], 1.0)


def test_legacy_pickle_restore_for_jacblock_and_hvp():
    m = Model()
    m.x = Var('x', [1.0, 2.0])
    m.f = Eqn('f', m.x ** 3 - 1.0)
    eqs, y0 = m.create_instance()
    eqs.FormJac(y0)
    jb = eqs.jac.blocks['f'][m.x.symbol]

    # Simulate legacy JacBlock pickle without block_spec
    legacy_jb_state = dict(jb.__dict__)
    legacy_jb_state.pop('block_spec')
    jb_restored = type(jb).__new__(type(jb))
    jb_restored.__setstate__(legacy_jb_state)
    assert isinstance(jb_restored.block_spec, SymbolicBlockSpec)
    assert jb_restored.block_kind is BlockKind.SYMBOLIC

    # Simulate legacy Hvp pickle with snapshotted blocks_sorted
    h = Hvp(eqs.jac)
    legacy_hvp_state = dict(h.__dict__)
    legacy_hvp_state['blocks_sorted'] = h.jac1.blocks_sorted
    h_restored = Hvp.__new__(Hvp)
    h_restored.__setstate__(legacy_hvp_state)
    assert 'blocks_sorted' not in h_restored.__dict__
    assert h_restored.blocks_sorted is h_restored.jac1.blocks_sorted

