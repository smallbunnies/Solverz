"""The names the generated kernels use as locals cannot name a symbol.

``Solverz_internal_name`` listed ``'F__' 'p_'`` and ``'p__' 'row'`` without
the commas between them, so Python joined each pair into one string and
``p_``, ``row``, ``F__`` and ``p__`` were not reserved. The earlier test
asserted only inside its ``except`` and so passed for a name that raised
nothing.
"""
import pytest

from Solverz import Var, Param
from Solverz.sym_algebra.symbols import iVar, Para, iAliasVar, idx, Solverz_internal_name


@pytest.mark.parametrize('name', Solverz_internal_name)
def test_every_internal_name_is_refused(name):
    for make in (iVar, Para, iAliasVar, idx):
        with pytest.raises(ValueError, match=f'Solverz built-in name {name}'):
            make(name)


@pytest.mark.parametrize('name', ['p_', 'row', 'F__', 'p__'])
def test_the_names_the_missing_commas_had_joined(name):
    assert name in Solverz_internal_name
    with pytest.raises(ValueError, match='built-in name'):
        Var(name, 1)
    with pytest.raises(ValueError, match='built-in name'):
        Param(name, 1)


def test_the_list_holds_the_names_the_printers_assign():
    for name in ('y_', 'F_', 'p_', 'J_', 'row', 'col', 'data', '_F_', 'Hvp_', 'v_',
                 'row_hvp', 'col_hvp', 'data_hvp', '_data_', '_data_hvp'):
        assert name in Solverz_internal_name
    assert 'F__p_' not in Solverz_internal_name and 'p__row' not in Solverz_internal_name


def test_internal_use_still_builds_the_printers_own_symbols():
    assert iVar('row', internal_use=True).name == 'row'
    assert Para('p_', internal_use=True).name == 'p_'
