"""Each repeated subexpression of a printed kernel is computed once.

``sympy.cse`` names every subtree that occurs more than once in an
expression, and the printers emit those names as temporaries ``_sz_cse_<n>``
ahead of the statement that uses them. The values agree with the plain
printing to rounding and not to the bit: ``cse`` rewrites ``a/b`` as
``a*(1/b)``, and the reduced expression prints its terms in a fresh order,
so a sum may be accumulated in another order. The gate is therefore 1e-14
of the largest entry, and the count of bit-identical entries is printed.
"""
import hashlib
import os
import subprocess
import sys
import textwrap

import numpy as np
import pytest
import sympy as sp

from Solverz import (Model, Var, Param, Eqn, Ode, AliasVar, TimeSeriesParam, LoopEqn, Idx,
                     Mat_Mul, Abs, Saturation, sin, cos, exp, made_numerical, module_printer)
from Solverz.equation.equations import FDAE, DAE
from Solverz.code_printer.backend import resolve_cse
from Solverz.code_printer.python.cse import cse_statements, CSE_PREFIX
from tests.test_unified_build import decay, linear


# ----------------------------------------------------------------------
# fixtures
# ----------------------------------------------------------------------

def two_eqn_dae():
    """The DAE of ``tests/test_dae.py``, one state and one algebraic variable."""
    m = Model()
    m.x = Var('x', 1)
    m.y = Var('y', 1)
    m.f = Ode('f', f=-m.x ** 3 + 0.5 * m.y ** 2, diff_var=m.x)
    m.g = Eqn('g', eqn=m.x ** 2 + m.y ** 2 - 2)
    return m.create_instance()


def clamped():
    """Two algebraic rows that repeat a clamped quantity, two to five
    temporaries per kernel."""
    m = Model()
    m.v = Var('v', [0.1, 0.2, 0.3])
    m.w = Var('w', [1.0, 2.0, 3.0])
    m.a = Param('a', [1.0, 2.0, 3.0])
    m.b = Param('b', [0.5, 0.5, 0.5])
    m.lo = Param('lo', -1.0)
    m.hi = Param('hi', 1.0)
    u = m.a * m.v + m.b * m.w
    s = Saturation(u, m.lo, m.hi)
    m.e0 = Eqn('e0', s * exp(s) + sin(u) * s - m.w)
    m.e1 = Eqn('e1', u ** 2 * s + s / (1 + s ** 2) - m.v)
    return m.create_instance()


def gas_pipe(M=20):
    """The characteristics FDAE of the module-generator golden test, with a
    coarser grid; its rows repeat ``q + q0`` and ``p + p0`` several times."""
    L = 51000 * 0.8
    p0, q0 = 6621246.69079594, 14
    va = sp.Integer(340)
    D = 0.5901
    S = np.pi * (D / 2) ** 2
    lam = 0.03
    dx = L / M
    dt = 1.4706
    m1 = Model()
    m1.p = Var('p', value=p0 * np.ones((M + 1,)))
    m1.q = Var('q', value=q0 * np.ones((M + 1,)))
    m1.p0 = AliasVar('p', init=m1.p)
    m1.q0 = AliasVar('q', init=m1.q)
    m1.ae1 = Eqn('cha1',
                 m1.p[1:M + 1] - m1.p0[0:M] + va / S * (m1.q[1:M + 1] - m1.q0[0:M]) +
                 lam * va ** 2 * dx / (4 * D * S ** 2) * (m1.q[1:M + 1] + m1.q0[0:M]) * Abs(
                     m1.q[1:M + 1] + m1.q0[0:M]) / (m1.p[1:M + 1] + m1.p0[0:M]))
    m1.ae2 = Eqn('cha2',
                 m1.p0[1:M + 1] - m1.p[0:M] + va / S * (m1.q[0:M] - m1.q0[1:M + 1]) +
                 lam * va ** 2 * dx / (4 * D * S ** 2) * (m1.q[0:M] + m1.q0[1:M + 1]) * Abs(
                     m1.q[0:M] + m1.q0[1:M + 1]) / (m1.p[0:M] + m1.p0[1:M + 1]))
    T = 5 * 3600
    pb1 = 1e6
    m1.pb = TimeSeriesParam('pb', v_series=[p0, p0, pb1, pb1], time_series=[0, 1000, 1000 + 10 * dt, T])
    m1.qb = Param('qb', q0)
    m1.bd1 = Eqn('bd1', m1.p[0] - m1.pb)
    m1.bd2 = Eqn('bd2', m1.q[M] - m1.qb)
    return m1.create_instance()


def loop_model():
    m = Model()
    m.x = Var('x', [1.0, 2.0])
    i = Idx('i')
    xs = sp.IndexedBase('x')
    m.f = LoopEqn('f', outer_index=i, n_outer=2, body=2 * xs[i] * xs[i] - xs[i], var_map={'x': m.x})
    return m.create_instance()


FIXTURES = {'decay': lambda: decay(0.5),
            'linear': lambda: linear([[1, 3], [-1, 2]], [0.5, 1.0]),
            'two_eqn_dae': two_eqn_dae,
            'gas_pipe': gas_pipe,
            'clamped': clamped}


def _F(num, eqs, y):
    if isinstance(eqs, FDAE):
        return np.asarray(num.F(0.0, y, num.p, y), dtype=float)
    if isinstance(eqs, DAE):
        return np.asarray(num.F(0.0, y, num.p), dtype=float)
    return np.asarray(num.F(y, num.p), dtype=float)


def _J(num, eqs, y):
    if isinstance(eqs, FDAE):
        J = num.J(0.0, y, num.p, y)
    elif isinstance(eqs, DAE):
        J = num.J(0.0, y, num.p)
    else:
        J = num.J(y, num.p)
    return J.toarray() if hasattr(J, 'toarray') else np.asarray(J, dtype=float)


def agree(a, b, label, tol=1e-14):
    """``b`` equals ``a`` to ``tol`` of the largest entry of ``a``; the
    count of bit-identical entries is printed, since the two printings
    perform the same operations and differ only where a sum is accumulated
    in another order."""
    a, b = np.asarray(a, dtype=float).ravel(), np.asarray(b, dtype=float).ravel()
    same = int(np.sum(a == b))
    scale = max(float(np.abs(a).max()), np.finfo(float).tiny)
    rel = float(np.abs(a - b).max()) / scale
    print(f'{label}: bit-identical {same}/{a.size}, max relative difference {rel:.3e}')
    assert rel <= tol, (label, rel)


def points(y0, seed=0):
    y = np.asarray(y0.array, dtype=float)
    rng = np.random.default_rng(seed)
    r = rng.standard_normal(y.size)
    return y, y * (1 + 1e-3 * r) + 1e-3 * r


# ----------------------------------------------------------------------
# the mechanism
# ----------------------------------------------------------------------

def test_the_repeated_subtree_is_named_once(tmp_path):
    m = Model()
    m.x = Var('x', [0.5, 1.5])
    m.y = Var('y', [2.0, 3.0])
    m.k = Param('k', 0.7)
    u = m.k * m.x * m.y + 1
    m.f = Eqn('f', sin(u) / u + cos(u))
    eqs, y0 = m.create_instance()
    stmts, reduced = cse_statements(eqs.EQNs['f'].RHS)
    assert len(stmts) == 1 and str(stmts[0].lhs) == CSE_PREFIX + '0'
    assert 'k*x*y' not in sp.pycode(reduced)
    # the inline F_ prints one temporary and spells the subtree once
    _, code = made_numerical(eqs, y0, backend='inline', output_code=True)
    assert code['F'].count('k*x*y') == 1 and f'{CSE_PREFIX}0 = ' in code['F']
    # the module kernel keeps its provenance docstring ahead of the temporary
    _, code = made_numerical(eqs, y0, directory=str(tmp_path), output_code=True)
    kernel = code['F'].split('def inner_F0')[1]
    assert kernel.index('"""f"""') < kernel.index(f'{CSE_PREFIX}0 = ')
    assert kernel.count('k*x*y') == 1


def test_a_temporary_name_cannot_be_a_variable():
    with pytest.raises(ValueError, match=CSE_PREFIX):
        Var(CSE_PREFIX + '0', 1)


def test_cse_is_on_by_default_and_off_by_flag_or_environment(monkeypatch):
    monkeypatch.delenv('SOLVERZ_CSE', raising=False)
    assert resolve_cse(None) is True and resolve_cse(False) is False
    eqs, y0 = clamped()
    _, code = made_numerical(eqs, y0, backend='inline', output_code=True)
    assert CSE_PREFIX in code['F'] and CSE_PREFIX in code['J']
    _, code = made_numerical(eqs, y0, backend='inline', output_code=True, cse=False)
    assert CSE_PREFIX not in code['F'] and CSE_PREFIX not in code['J']
    monkeypatch.setenv('SOLVERZ_CSE', '0')
    assert resolve_cse(None) is False
    _, code = made_numerical(eqs, y0, backend='inline', output_code=True)
    assert CSE_PREFIX not in code['F'] and CSE_PREFIX not in code['J']
    assert resolve_cse(True) is True, 'an explicit flag wins over the environment'


# ----------------------------------------------------------------------
# the numerical gate
# ----------------------------------------------------------------------

@pytest.mark.parametrize('name', list(FIXTURES))
def test_inline_kernels_agree_with_the_plain_printing(name):
    eqs, y0 = FIXTURES[name]()
    plain = made_numerical(eqs, y0, backend='inline', cse=False)
    fast = made_numerical(eqs, y0, backend='inline', cse=True)
    for label, y in zip(('y0', 'perturbed'), points(y0)):
        agree(_F(plain, eqs, y), _F(fast, eqs, y), f'{name} F at {label}')
        agree(_J(plain, eqs, y), _J(fast, eqs, y), f'{name} J at {label}')


@pytest.mark.parametrize('name', ['clamped', 'linear'])
def test_module_kernels_agree_with_the_plain_printing(name, tmp_path):
    eqs, y0 = FIXTURES[name]()
    plain = made_numerical(eqs, y0, directory=str(tmp_path / 'plain'), cse=False)
    fast = made_numerical(eqs, y0, directory=str(tmp_path / 'fast'), cse=True)
    for label, y in zip(('y0', 'perturbed'), points(y0)):
        agree(_F(plain, eqs, y), _F(fast, eqs, y), f'{name} module F at {label}')
        agree(_J(plain, eqs, y), _J(fast, eqs, y), f'{name} module J at {label}')


def test_inline_and_module_builds_agree_bit_for_bit_with_cse(tmp_path):
    """Both printers apply ``cse`` to one expression at a time and name its
    temporaries from ``_sz_cse_0``, so every block of the inline ``J_`` is
    the text of its module kernel. The names matter: the printer orders
    the terms of a sum by name, and with one running supply of names for
    the whole inline function one entry of this Jacobian differed from the
    module's by an ulp."""
    eqs, y0 = clamped()
    a = made_numerical(eqs, y0, backend='inline')
    b = made_numerical(eqs, y0, directory=str(tmp_path))
    for y in points(y0):
        np.testing.assert_array_equal(_F(a, eqs, y), _F(b, eqs, y))
        np.testing.assert_array_equal(_J(a, eqs, y), _J(b, eqs, y))


def test_matrix_blocks_are_printed_whole():
    """A kernel holding a matrix node is left as it is, so the placeholder
    machinery of the printers sees it whole; a mutable-matrix Jacobian block
    still builds and agrees."""
    m = Model()
    m.x = Var('x', [1.0, 2.0])
    m.A = Param('A', [[1.0, 3.0], [-1.0, 2.0]], dim=2, sparse=True)
    m.f = Eqn('f', m.x * Mat_Mul(m.A, m.x) - 1)
    eqs, y0 = m.create_instance()
    plain, code_plain = made_numerical(eqs, y0, backend='inline', cse=False, output_code=True)
    fast, code_fast = made_numerical(eqs, y0, backend='inline', cse=True, output_code=True)
    assert CSE_PREFIX not in code_fast['J'] and code_fast['J'] == code_plain['J']
    for label, y in zip(('y0', 'perturbed'), points(y0)):
        agree(_F(plain, eqs, y), _F(fast, eqs, y), f'matrix F at {label}')
        agree(_J(plain, eqs, y), _J(fast, eqs, y), f'matrix J at {label}')


def test_a_loopeqn_kernel_is_untouched(tmp_path):
    eqs, y0 = loop_model()
    num, code = made_numerical(eqs, y0, directory=str(tmp_path), cse=True, output_code=True)
    assert 'for ' in code['F'] and CSE_PREFIX not in code['F']
    y = np.array([1.0, 2.0])
    np.testing.assert_allclose(np.asarray(num.F(y, num.p)), 2 * y * y - y)


# ----------------------------------------------------------------------
# determinism
# ----------------------------------------------------------------------

def test_rendering_is_byte_stable(tmp_path):
    texts = []
    for k in range(2):
        eqs, y0 = clamped()
        module_printer(eqs, y0, 'clamped_k', directory=str(tmp_path / f'r{k}'), jit=False).render()
        with open(tmp_path / f'r{k}' / 'clamped_k' / 'num_func.py') as f:
            texts.append(f.read())
    assert texts[0] == texts[1] and CSE_PREFIX in texts[0]


def test_rendering_is_byte_stable_across_hash_seeds():
    """A text that varied per process would defeat the fingerprint cache
    and recompile at every import."""
    script = textwrap.dedent('''
        import hashlib
        from tests.test_cse import clamped
        from Solverz import made_numerical
        eqs, y0 = clamped()
        _, code = made_numerical(eqs, y0, backend='inline', output_code=True)
        print('SHA', hashlib.sha256((code['F'] + code['J']).encode()).hexdigest())
    ''')
    digests = []
    for seed in ('1', '2'):
        env = dict(os.environ, PYTHONHASHSEED=seed, SOLVERZ_BACKEND='inline')
        env.pop('SOLVERZ_CSE', None)
        r = subprocess.run([sys.executable, '-c', script], env=env, capture_output=True,
                           text=True, check=True, cwd=os.path.dirname(os.path.dirname(__file__)))
        digests.append(r.stdout.split('SHA ')[1].split()[0])
    assert digests[0] == digests[1]
