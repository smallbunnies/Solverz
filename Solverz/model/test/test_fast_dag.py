"""Unit tests for lazy ``Model(fast_dag=True)`` delegation and ``made_numerical`` kwargs."""
from __future__ import annotations

import builtins
import subprocess
import sys

import pytest

from Solverz.model.basic import Model


def test_model_default_fast_dag_false_zero_overhead():
    """Default ``Model()`` returns a standard ``Model`` without importing ``Solarz``."""
    code = (
        "import sys\n"
        "from Solverz.model.basic import Model\n"
        "m = Model()\n"
        "assert type(m) is Model\n"
        "assert 'Solarz' not in sys.modules\n"
        "print('DEFAULT_OK')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "DEFAULT_OK" in proc.stdout


def test_model_fast_dag_missing_solarz_raises_clear_import_error(monkeypatch):
    """When ``Solarz.dag`` cannot be imported, ``Model(fast_dag=True)`` raises ImportError."""
    real_import = builtins.__import__

    def fake_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "Solarz.dag" or name.startswith("Solarz."):
            raise ImportError("simulated missing Solarz")
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(ImportError, match="Solarz"):
        Model(fast_dag=True)


def test_model_fast_dag_delegates_to_solarz_fast_dag_model():
    """When ``Solarz.dag`` is installed, ``Model(fast_dag=True)`` returns ``FastDagModel``."""
    dag_mod = pytest.importorskip("Solarz.dag")
    m = Model(fast_dag=True)
    assert isinstance(m, dag_mod.FastDagModel)
    m.x = m.Var("x", [1.0, 2.0])
    m.k = m.Param("k", [3.0, 4.0])
    m.eq = m.Eqn("eq", m.x**2 - m.k)
    dsys, dy0 = m.create_instance()
    assert getattr(dsys, "_is_solarz_dag_system", False) is True
    assert dsys.n_vars == 2
    assert dsys.n_eqns == 2
    assert dy0.array.tolist() == [1.0, 2.0]


def test_made_numerical_rejects_unknown_kwargs_for_builtin_backends():
    from Solverz import Eqn, Model as SzModel, Var, made_numerical

    m = SzModel()
    m.x = Var("x", [1.0])
    m.eq = Eqn("eq", m.x - 1.0)
    eqs, y0 = m.create_instance()
    with pytest.raises(TypeError, match="unexpected keyword"):
        made_numerical(eqs, y0, backend="inline", tier="vm")
    with pytest.raises(TypeError, match="unexpected keyword"):
        made_numerical(eqs, y0, backend="module", frontend="dag")
