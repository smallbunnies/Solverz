"""Backward-compatibility tests for legacy pickled ``Model`` and ``Equations`` objects."""

import copy

import dill
import numpy as np
import pytest

from Solverz import AliasVar, Eqn, Model, Ode, Param, Var, made_numerical
from Solverz.sym_algebra.intermediate import Intermediate


class _LegacyStateProxy:
    """Serialize an arbitrary legacy ``__dict__`` through pickle/dill ``__setstate__``."""

    def __init__(self, cls, state):
        self._cls = cls
        self._state = state

    def __reduce__(self):
        return (self._cls.__new__, (self._cls,), self._state)


def _legacy_roundtrip(obj, drop_keys, *, serializer=dill):
    state = dict(obj.__dict__)
    for key in drop_keys:
        state.pop(key, None)
    return serializer.loads(serializer.dumps(_LegacyStateProxy(type(obj), state)))


def test_legacy_model_pickle_restores_inter_dict(tmp_path):
    m = Model()
    m.x = Var('x', [1.0, 2.0])
    m.p = Param('p', [1.0, 4.0])
    m.f = Eqn('f', m.x ** 2 - m.p)

    # Pre-PR193 Model pickles lacked ``inter_dict``.
    restored = _legacy_roundtrip(m, ('inter_dict',))
    assert restored.inter_dict == {}

    eqs, y0 = restored.create_instance()
    for kwargs in (
        {},
        {'backend': 'module', 'directory': str(tmp_path), 'jit': True},
        {'backend': 'module', 'directory': str(tmp_path), 'jit': False},
    ):
        num = made_numerical(eqs, y0, **kwargs)
        np.testing.assert_allclose(num.F(y0.array, num.p), np.array([0.0, 0.0]))
        np.testing.assert_allclose(num.J(y0.array, num.p).toarray(), np.diag([2.0, 4.0]))

    # Merging into and from a restored legacy Model works without AttributeError.
    other = Model()
    other.z = Var('z', [3.0])
    other.fz = Eqn('fz', other.z - 3.0)
    merged_into = copy.deepcopy(restored).merge(other)
    assert hasattr(merged_into, 'z') and merged_into.inter_dict == {}
    merged_from = copy.deepcopy(other).merge(restored)
    assert hasattr(merged_from, 'x') and merged_from.inter_dict == {}

    # Round-tripping the migrated Model through dill preserves inter_dict.
    rt = dill.loads(dill.dumps(restored))
    assert rt.inter_dict == {}


@pytest.mark.parametrize('backend_kwargs', [
    {},
    {'backend': 'module', 'jit': True},
    {'backend': 'module', 'jit': False},
])
def test_legacy_ae_pickle_builds_inline_and_module(tmp_path, backend_kwargs):
    m = Model()
    m.x = Var('x', [2.0])
    m.f = Eqn('f', m.x ** 2 - 1.0)
    eqs, y0 = m.create_instance()

    # Pre-PR193 AE pickles lacked ``_intermediates`` and ``_kernels``, and
    # Eqn instances lacked ``intermediates`` in ``__dict__``.
    legacy_eqs = copy.deepcopy(eqs)
    for eqn in legacy_eqs.EQNs.values():
        eqn.__dict__.pop('intermediates', None)
    restored = _legacy_roundtrip(legacy_eqs, ('_intermediates', '_kernels'))

    assert restored.intermediates == []
    assert restored.kernels == {}

    kwargs = dict(backend_kwargs)
    if kwargs.get('backend') == 'module':
        kwargs['directory'] = str(tmp_path)
    num = made_numerical(restored, y0, **kwargs)
    np.testing.assert_allclose(num.F(y0.array, num.p), np.array([3.0]))
    np.testing.assert_allclose(num.J(y0.array, num.p).toarray(), np.array([[4.0]]))


def test_legacy_dae_and_fdae_pickles_restore_registries(tmp_path):
    # DAE
    m_dae = Model()
    m_dae.x = Var('x', [1.0])
    m_dae.y = Var('y', [1.0])
    m_dae.fx = Ode('fx', -2.0 * m_dae.x, diff_var=m_dae.x)
    m_dae.gy = Eqn('gy', m_dae.y - m_dae.x)
    dae, y_dae = m_dae.create_instance()
    dae_restored = _legacy_roundtrip(dae, ('_intermediates', '_kernels'))
    assert dae_restored.intermediates == []
    assert dae_restored.kernels == {}

    for kwargs in (
        {},
        {'backend': 'module', 'directory': str(tmp_path), 'jit': True},
        {'backend': 'module', 'directory': str(tmp_path), 'jit': False},
    ):
        num = made_numerical(dae_restored, y_dae, **kwargs)
        np.testing.assert_allclose(num.F(0.0, y_dae.array, num.p), np.array([-2.0, 0.0]))
        np.testing.assert_allclose(
            num.J(0.0, y_dae.array, num.p).toarray(),
            np.array([[-2.0, 0.0], [-1.0, 1.0]]),
        )

    # FDAE
    m_fdae = Model()
    m_fdae.x = Var('x', [2.0])
    m_fdae.x_tag_0 = AliasVar('x', value=[1.0])
    m_fdae.f = Eqn('f', m_fdae.x - m_fdae.x_tag_0)
    fdae, y_fdae = m_fdae.create_instance()
    fdae_restored = _legacy_roundtrip(fdae, ('_intermediates', '_kernels'))
    assert fdae_restored.intermediates == []
    assert fdae_restored.kernels == {}

    num_fdae = made_numerical(fdae_restored, y_fdae)
    np.testing.assert_allclose(num_fdae.F(0.0, y_fdae.array, num_fdae.p, y_fdae.array), np.array([0.0]))


def test_partial_legacy_equations_preserves_existing_intermediates():
    # Models saved between Intermediate (cb391c8) and KernelEqn (a61a046) carry
    # ``_intermediates`` while lacking ``_kernels``.
    m = Model()
    m.x = Var('x', [2.0])
    m.h = Intermediate('h', m.x ** 2)
    m.f = Eqn('f', m.h - 1.0)
    eqs, y0 = m.create_instance()

    restored = _legacy_roundtrip(eqs, ('_kernels',))
    assert [n.name for n in restored.intermediates] == ['h', 'h_d_x']
    assert restored.kernels == {}

    num = made_numerical(restored, y0)
    np.testing.assert_allclose(num.F(y0.array, num.p), np.array([3.0]))
    np.testing.assert_allclose(num.J(y0.array, num.p).toarray(), np.array([[4.0]]))
