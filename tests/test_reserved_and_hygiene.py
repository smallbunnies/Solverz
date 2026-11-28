"""Tests for unified reserved-name enforcement, weak IndexSet registry, and B0 fixes."""
import gc

import pytest

from Solverz import Model, Var, Param, Eqn, Set, Intermediate, module_printer
from Solverz.equation.eqn import _IDX_SET_TAGS
from Solverz.equation.kernel_eqn import kernel_name


@pytest.mark.parametrize('name', [
    '_sz_h_0', '_sz_pos_0', '_sz_tmp_0', '_sz_ai_tmp_0', '_sz_coo2csc',
    '_sz_custom_future_helper', '_ai_0', '_mut_block_0',
])
def test_reserved_prefixes_rejected_uniformly(name):
    with pytest.raises(ValueError, match='reserv'):
        Var(name, 1.0)
    with pytest.raises(ValueError, match='reserv'):
        Param(name, 1.0)
    with pytest.raises(ValueError, match='reserv'):
        Intermediate(name, Var('x', 1.0) * 2)

    def fn(x):
        return x

    fn.__name__ = name
    with pytest.raises(ValueError, match='reserv|binds'):
        kernel_name(fn)


def test_module_printer_unsupported_lang_raises_not_implemented_error():
    m = Model()
    m.x = Var('x', 1.0)
    m.f = Eqn('f', m.x - 1.0)
    eqs, y0 = m.create_instance()
    with pytest.raises(NotImplementedError):
        module_printer(eqs, y0, 'demo', lang='matlab').render()


def test_index_set_registry_releases_collected_sets():
    s = Set('TempLeakCheck', [0, 2, 4])
    idx = s.idx('i')
    token = idx.token
    assert _IDX_SET_TAGS.get(token) is s
    del s
    gc.collect()
    assert token not in _IDX_SET_TAGS
