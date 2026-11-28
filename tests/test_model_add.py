"""Regression tests for Model.add() name-collision detection (#130)."""
import pytest

from Solverz import Eqn, Intermediate, Model, Ode, Param, Set, Var


def test_add_distinct_names():
    m1 = Model()
    m1.a = Param('a', 1.0)
    m2 = Model()
    m2.b = Param('b', 2.0)
    m1.add(m2)
    assert m1.a.v == 1.0
    assert m1.b.v == 2.0


def test_add_collision_differing_values_raises():
    m1 = Model()
    m1.Cp = Param('Cp', 4186)
    m2 = Model()
    m2.Cp = Param('Cp', 4200)
    with pytest.raises(ValueError, match="Cp"):
        m1.add(m2)


def test_add_collision_equal_values_allowed():
    m1 = Model()
    m1.Cp = Param('Cp', 4186)
    m2 = Model()
    m2.Cp = Param('Cp', 4186)
    m1.add(m2)
    assert m1.Cp.v == 4186


def test_add_collision_shared_object_allowed():
    shared = Param('Cp', 4186)
    m1 = Model()
    m1.Cp = shared
    m2 = Model()
    m2.Cp = shared
    m1.add(m2)
    assert m1.Cp is shared


def test_add_single_attribute_collision_detected():
    m = Model()
    m.Cp = Param('Cp', 4186)
    with pytest.raises(ValueError, match="Cp"):
        m.add(Param('Cp', 4200))


def test_add_dict_with_collision():
    m = Model()
    m.a = Param('a', 1.0)
    with pytest.raises(ValueError, match="'a'"):
        m.add({'a': Param('a', 2.0)})


def test_model_rename_suffixes_elements_and_skips_private_attrs():
    m = Model()
    m.x = Var('x_g1', [1.0, 2.0])
    m.k = Param('k_g1', 0.5)
    m.h = Intermediate('h_g1', m.k * m.x)
    m.f = Ode('f_g1', -m.h, m.x)
    m.S = Set('S_g1', [0, 1])
    m._private_stamp = ('gen', 0)

    ret = m.rename('g1')
    assert ret is m
    assert hasattr(m, 'x_g1') and not hasattr(m, 'x')
    assert hasattr(m, 'k_g1') and not hasattr(m, 'k')
    assert hasattr(m, 'h_g1') and not hasattr(m, 'h')
    assert hasattr(m, 'f_g1') and not hasattr(m, 'f')
    assert hasattr(m, 'S_g1') and not hasattr(m, 'S')
    assert m._private_stamp == ('gen', 0)

    eqs, y0 = m.create_instance()
    assert 'x_g1' in y0.var_list
    assert 'f_g1' in eqs.EQNs

    with pytest.raises(ValueError, match='non-empty string'):
        m.rename('')


def test_model_merge_preserves_internal_dicts_and_intermediates():
    m1 = Model()
    m1.x = Var('x', 1.0)
    m1.h1 = Intermediate('h1', m1.x * 2)
    m1.f1 = Eqn('f1', m1.h1 - 2.0)
    m1.inter_dict['h1'] = m1.h1
    m1._stamp = 'target'

    m2 = Model()
    m2.y = Var('y', 3.0)
    m2.h2 = Intermediate('h2', m2.y * 4)
    m2.f2 = Eqn('f2', m2.h2 - 12.0)
    m2.inter_dict['h2'] = m2.h2
    m2._stamp = 'source_private'

    ret = m1.merge(m2)
    assert ret is m1
    assert m1._stamp == 'target'
    assert hasattr(m1, 'y') and hasattr(m1, 'f2') and hasattr(m1, 'h2')
    assert set(m1.inter_dict) == {'h1', 'h2'}

    m3 = Model()
    m3.x = Var('x', 9.0)
    with pytest.raises(ValueError, match='x'):
        m1.merge(m3)

    m1.merge(m3, overwrite=True)
    assert float(m1.x.value[0]) == 9.0

    with pytest.raises(TypeError, match='expects a Model'):
        m1.merge({'a': 1})
