from Solverz.utilities.address import Address, combine_Address


def test_address():
    a = Address()
    a.add('x')

    a.add('y', 2)
    assert a['y'] == slice(0, 2, None)
    a.update('x', 3)
    assert a['x'] == slice(0, 3, None)

    try:
        a.update('z', 3)
    except KeyError as k:
        assert k.args[0] == "Non-existent name z, use Address.add() instead"

    a.update('x', 0)
    try:
        a['x']
    except IndexError as i:
        assert i.args[0] == "index 0 is out of bounds for axis 0 with size 0"

    a.update('x', 5)
    a0 = a.derive_alias('0')
    assert a0['x0'] == slice(0, 5, None)
    assert a0.size['x0'] == 5
    assert a0.size['y0'] == 2
    assert a0.total_size == 7

    a2 = combine_Address(a, a0)
    assert a2['y0'] == slice(12, 14, None)

    b = Address()
    b.add('x')
    b.add('y')
    b.update('x', 5)
    b.update('y', 2)

    assert a != a0
    assert a == b


def test_address_slice_and_slices():
    import pytest

    a = Address()
    a.add('x', 3)
    a.add('empty', 0)
    a.add('y', 2)

    assert 'x' in a and 'empty' in a and 'z' not in a
    assert len(a) == 3
    assert a.slice('x') == slice(0, 3)
    assert a.slice('empty') == slice(3, 3)
    assert a.slice('y') == slice(3, 5)
    assert a.slices() == {'x': slice(0, 3), 'empty': slice(3, 3), 'y': slice(3, 5)}

    with pytest.raises(KeyError):
        a.slice('missing')

    a.reorder(['y', 'x', 'empty'])
    assert a.slices() == {'y': slice(0, 2), 'x': slice(2, 5), 'empty': slice(5, 5)}

    # slices() returns a fresh copy
    snap = a.slices()
    snap['mutated'] = slice(0, 1)
    assert 'mutated' not in a


def test_address_legacy_pickle_backward_compatibility():
    import copy
    import pickle
    import numpy as np
    from Solverz.variable.variables import Vars

    # Emulate a pre-refactor Address whose __dict__ held only length_array,
    # object_list, and v_cache (no _lengths, _name_to_idx, _slice_cache, _dirty).
    legacy_state = {
        'length_array': np.array([3, 2], dtype=int),
        'object_list': ['Pi', 'qi'],
        'v_cache': {
            'Pi': np.array([0, 1, 2], dtype=int),
            'qi': np.array([3, 4], dtype=int),
        },
    }
    addr = Address.__new__(Address)
    addr.__setstate__(legacy_state)

    assert 'length_array' not in addr.__dict__
    assert 'Pi' in addr and 'qi' in addr and 'missing' not in addr
    assert len(addr) == 2
    assert addr.total_size == 5
    np.testing.assert_array_equal(addr.length_array, np.array([3, 2], dtype=int))
    assert addr['Pi'] == slice(0, 3)
    assert addr['qi'] == slice(3, 5)
    assert addr.slice('Pi') == slice(0, 3)
    assert addr.slices() == {'Pi': slice(0, 3), 'qi': slice(3, 5)}

    # Also test full pickle round-trip via Vars holding a legacy-state Address
    class _LegacyAddressProxy:
        def __reduce__(self):
            return (Address.__new__, (Address,), legacy_state)

    payload = pickle.dumps(_LegacyAddressProxy())
    restored = pickle.loads(payload)
    y = Vars(restored, np.arange(5, dtype=float))
    assert y.var_list == ['Pi', 'qi']
    assert y.total_size == 5
    np.testing.assert_array_equal(y['Pi'], np.array([0.0, 1.0, 2.0]))
    np.testing.assert_array_equal(y['qi'], np.array([3.0, 4.0]))

    # Mutations on a restored legacy Address work identically
    restored.add('zi', 1)
    assert restored.slice('zi') == slice(5, 6)
    restored.update('Pi', 4)
    assert restored.total_size == 7
    assert restored.slice('qi') == slice(4, 6)
    restored.reorder(['qi', 'Pi', 'zi'])
    assert restored.slices() == {'qi': slice(0, 2), 'Pi': slice(2, 6), 'zi': slice(6, 7)}

    # Round-tripping the migrated Address again stays clean
    rt = pickle.loads(pickle.dumps(copy.deepcopy(restored)))
    assert rt == restored
    assert rt.slices() == restored.slices()


