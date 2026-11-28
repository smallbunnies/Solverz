"""``KernelEqn`` and ``KernelBlock``: rows and Jacobian blocks evaluated by
kernels compiled ahead of the model, see ``Solverz/equation/kernel_eqn.py``.

A kernel row declares its arguments, its kernel and the slice of the
kernel's output that is its own; a kernel block declares the variable, the
kernel, the positions of its nonzeros and its slice. ``FormJac`` registers
the pattern without differentiating, the module backend calls the kernels
from a shared assembly written once per set of kernels and compiled once
per machine, with the addresses passed as arrays, see
``Solverz/code_printer/assembly.py``, the inline backend calls the same
function from Python, and every row and block of one kernel reads one call
of it. The kernels of the tests live in ``tests/kernel_fixtures.py``.
"""
import copy
import os
import subprocess
import sys
import textwrap

import numpy as np
import pytest
from scipy.sparse import csc_array, diags

from Solverz import (Model, Var, Param, TimeSeriesParam, Eqn, Ode, LoopEqn, Set, Sum, sin,
                     KernelEqn, KernelOde, KernelBlock, made_numerical, backend)
from Solverz.code_printer.assembly import (ASSEMBLY_DIR, F_ASSEMBLY, J_ASSEMBLY, MODULE_PREFIX,
                                           PERM_TABLE, assembly_file, load_assembly, write_assembly)
from Solverz.code_printer.python.module.module_generator import generate_modules
from Solverz.equation.equations import AE, DAE
from Solverz.equation.kernel_eqn import KernelBlockDiff, kernel_import, kernel_name
from Solverz.sym_algebra.symbols import Para
from tests import kernel_fixtures as kf
from tests.kernel_fixtures import (F_two, J_two, J_two_reversed, J_two_short, J_gy, F_forced,
                                   J_forced, F_sum, J_sum, plain_F_two, plain_first)

N = 3
X0 = np.array([0.5, 1.0, 1.5])
Y0 = np.array([2.0, 0.5, 1.0])
K0 = np.array([1.5, 2.0, 0.5])
#: another point than the initial one, so that the module's initial data
#: is not what the tests read
POINT = np.concatenate([X0 * 1.1, Y0 * 0.9])
D = np.arange(N)


def symbolic_two(ode=False):
    """``f = k*x*y - 1``, ``g = x**2 + k*y - 1``; with ``ode`` ``f`` is
    ``dx/dt``."""
    m = Model()
    m.x, m.y, m.k = Var('x', X0), Var('y', Y0), Param('k', K0)
    f = m.k * m.x * m.y - 1
    m.f = Ode('f', f, diff_var=m.x) if ode else Eqn('f', f)
    m.g = Eqn('g', m.x ** 2 + m.k * m.y - 1)
    return m.create_instance()


def kernel_two(J=J_two, reversed_gx=False, ode=False, F=F_two, gy=None):
    """The same two rows by the kernels ``F`` and ``J``; ``reversed_gx``
    declares ``dg/dx`` with its positions reversed, ``gy`` names another
    kernel for ``dg/dy``."""
    m = Model()
    m.x, m.y, m.k = Var('x', X0), Var('y', Y0), Param('k', K0)
    gx = D[::-1] if reversed_gx else D
    row = KernelOde if ode else KernelEqn
    m.f = row('f', [m.x, m.y, m.k], F, index=(0, N), diff_var=m.x if ode else None, blocks=[
        KernelBlock(m.x, J, D, D, index=(0, N)),
        KernelBlock(m.y, J, D, D, index=(N, 2 * N))])
    dgy = (KernelBlock(m.y, gy, D, D, symbols=[m.k]) if gy is not None
           else KernelBlock(m.y, J, D, D, index=(3 * N, 4 * N)))
    m.g = KernelEqn('g', [m.x, m.y, m.k], F, index=(N, 2 * N), blocks=[
        KernelBlock(m.x, J, gx, gx, index=(2 * N, 3 * N)), dgy])
    return m.create_instance()


def builds(eqs, y, tmp_path, jit=(False, True)):
    """The numerical models of the three builds, by name."""
    out = {}
    with backend('inline'):
        out['inline'] = made_numerical(eqs, y, sparse=True)
    for j in jit:
        out[f'module jit={j}'] = made_numerical(eqs, y, backend='module', directory=str(tmp_path), jit=j)
    return out


def values(num, point=POINT, t=None):
    args = (point, num.p) if t is None else (t, point, num.p)
    return num.F(*args), num.J(*args).toarray()


def assert_same(built, reference, t=None):
    F0, J0 = values(reference, t=t)
    for name, num in built.items():
        F, J = values(num, t=t)
        np.testing.assert_array_equal(F, F0, err_msg=f'F of {name}')
        np.testing.assert_array_equal(J, J0, err_msg=f'J of {name}')


# ----------------------------------------------------------------------
# the values
# ----------------------------------------------------------------------

def test_two_kernel_rows_agree_with_the_symbolic_form_to_the_bit(tmp_path):
    eqs, y = kernel_two()
    with backend('inline'):
        reference = made_numerical(*symbolic_two(), sparse=True)
    assert_same(builds(eqs, y, tmp_path), reference)


def test_a_block_declared_in_another_order_is_gathered_into_the_stored_order(tmp_path):
    eqs, y = kernel_two(J=J_two_reversed, reversed_gx=True)
    (diff,) = [d for d in eqs.EQNs['g'].derivatives.values() if d.diff_var_name == 'x']
    np.testing.assert_array_equal(diff.perm, [2, 1, 0])
    np.testing.assert_array_equal(diff._sparsity_row, D)
    with backend('inline'):
        reference, _ = made_numerical(*symbolic_two(), sparse=True, output_code=True)
        num, code = made_numerical(eqs, y, sparse=True, output_code=True)
    assert '_sz_out_J_two_reversed[6:9][[2, 1, 0]]' in code['J']
    # the module gathers the block through the slice [0:3] of the one
    # permutation array its wrapper passes to the shared assembly
    module = made_numerical(eqs, y, backend='module', directory=str(tmp_path), jit=False)
    setting = module.module.setting
    np.testing.assert_array_equal(setting[PERM_TABLE], [2, 1, 0])
    blocks = setting['_sz_kernel_blocks_J_two_reversed']
    assert blocks.shape == (4, 6) and blocks.dtype == np.int64
    (permuted,) = [row for row in blocks.tolist() if row[5] > row[4]]
    assert permuted[2:] == [6, 9, 0, 3]
    with open(module.module.num_func._sz_assembly.__file__) as f:
        assert '[_sz_perm[' in f.read()
    assert_same({'inline': num, 'module': module}, reference)


def test_one_call_per_kernel_per_dispatcher(tmp_path):
    """Two rows and four blocks of one kernel each: one call in the shared
    ``inner_F_kernels`` and one in ``inner_J_kernels``, none in the module,
    and no ``inner_F<N>`` for a kernel row."""
    eqs, y = kernel_two()
    num, code = made_numerical(eqs, y, backend='module', directory=str(tmp_path), jit=False, output_code=True)
    assert code['assembly'].count('F_two(') == 1 and code['assembly'].count('J_two(') == 1
    assert 'F_two(' not in code['F'] and 'J_two(' not in code['J']
    assert 'inner_F0' not in code['F'] and 'inner_J0' not in code['J']
    assert f'{F_ASSEMBLY}(_F_, _sz_kernel_rows_F_two, x, y, k)' in code['F']
    assert f'{J_ASSEMBLY}(_data_, {PERM_TABLE}, _sz_kernel_blocks_J_two, x, y, k)' in code['J']
    assert 'from tests.kernel_fixtures import F_two  # ' in code['assembly']
    assert 'from tests.kernel_fixtures import J_two  # ' in code['assembly']
    assert '_sz_load_assembly(current_module_dir, ' in code['module']


def test_kernel_rows_beside_symbolic_rows(tmp_path):
    m = Model()
    m.x, m.y, m.k = Var('x', X0), Var('y', Y0), Param('k', K0)
    m.f = KernelEqn('f', [m.x, m.y, m.k], F_two, index=(0, N), blocks=[
        KernelBlock(m.x, J_two, D, D, index=(0, N)),
        KernelBlock(m.y, J_two, D, D, index=(N, 2 * N))])
    m.g = Eqn('g', m.x ** 2 + m.k * m.y - 1)
    eqs, y = m.create_instance()
    assert isinstance(eqs, AE) and eqs.eqn_size == eqs.vsize == 2 * N
    with backend('inline'):
        reference = made_numerical(*symbolic_two(), sparse=True)
    assert_same(builds(eqs, y, tmp_path), reference)


def _rowsum(kernel_g):
    """The sparse-walker ``LoopEqn`` of issue #179 and a scalar row ``g``,
    symbolic or by kernel."""
    n, r = 8, 3
    offsets = list(range(-(r // 2), r // 2 + 1))
    A = diags([np.full(n - abs(o), 1.0 + 0.1 * abs(o)) for o in offsets], offsets,
              shape=(n, n), format='csc')
    m = Model()
    m.x = Var('x', np.linspace(0.1, 0.2, n))
    m.z = Var('z', 0.5)
    m.A = Param('A', csc_array(A), dim=2, sparse=True)
    m.b = Param('b', np.ones(n))
    m.N = Set('N', n)
    i, j = m.N.idx('i'), m.N.idx('j')
    m.f = LoopEqn('f', outer_index=i, body=m.x[i] * Sum(m.A[i, j] * sin(m.x[j]), j) - m.b[i], model=m)
    if kernel_g:
        m.g = KernelEqn('g', [m.z, m.x], F_sum, blocks=[
            KernelBlock(m.z, J_sum, [0], [0], index=(0, 1)),
            KernelBlock(m.x, J_sum, [0, 0, 0], [0, 1, 2], index=(1, 4))])
    else:
        m.g = Eqn('g', m.z - (m.x[0] + m.x[1] + m.x[2]))
    return m.create_instance()


def test_a_kernel_row_beside_a_loop_eqn(tmp_path):
    eqs, y = _rowsum(kernel_g=True)
    reference = made_numerical(*_rowsum(kernel_g=False), backend='module', directory=str(tmp_path), jit=False)
    point = np.concatenate([y['x'] * 1.3, y['z'] * 0.7])
    F0, J0 = values(reference, point)
    for jit in (False, True):
        num = made_numerical(eqs, y, backend='module', directory=str(tmp_path), jit=jit)
        F, J = values(num, point)
        np.testing.assert_array_equal(F, F0)
        np.testing.assert_array_equal(J, J0)
    assert J0[8, 0] == -1 and J0[8, 8] == 1, 'the row of g reads x[0:3] and z'


@pytest.mark.filterwarnings('ignore:Inconsistent initial values')
def test_a_kernel_ode_forms_the_mass_matrix(tmp_path):
    eqs, y = kernel_two(ode=True)
    ref_eqs, ref_y = symbolic_two(ode=True)
    assert isinstance(eqs, DAE) and isinstance(eqs.EQNs['f'], (KernelOde, Ode))
    np.testing.assert_array_equal(eqs.M.toarray(), ref_eqs.M.toarray())
    with backend('inline'):
        reference = made_numerical(ref_eqs, ref_y, sparse=True)
    assert_same(builds(eqs, y, tmp_path), reference, t=0.0)


def test_a_row_declared_with_diff_var_is_a_kernel_ode():
    x, y, k = Var('x', X0), Var('y', Y0), Param('k', K0)
    row = KernelEqn('f', [x, y, k], F_two, diff_var=x, index=(0, N))
    assert isinstance(row, KernelOde) and isinstance(row, Ode) and isinstance(row, KernelEqn)
    assert row.diff_var == x.symbol
    assert 'F_two' in repr(row) and '[0:3]' in repr(row)
    with pytest.raises(ValueError, match='diff_var'):
        KernelOde('f', [x, y, k], F_two)


def test_a_parameter_only_block_is_evaluated_at_every_call(tmp_path):
    eqs, y = kernel_two(gy=J_gy)
    for name, num in builds(eqs, y, tmp_path).items():
        _, J = values(num)
        np.testing.assert_array_equal(np.diag(J[N:, N:]), K0, err_msg=name)
        num.p['k'] = K0 * 2
        _, J = values(num)
        np.testing.assert_array_equal(np.diag(J[N:, N:]), K0 * 2, err_msg=name)


def test_a_time_series_parameter_is_sampled_for_the_kernel(tmp_path):
    m = Model()
    m.x = Var('x', X0)
    m.u = TimeSeriesParam('u', v_series=[0.0, 1.0], time_series=[0.0, 1.0])
    m.f = KernelOde('f', [m.x, m.u], F_forced, diff_var=m.x,
                    blocks=[KernelBlock(m.x, J_forced, D, D)])
    eqs, y = m.create_instance()
    for name, num in builds(eqs, y, tmp_path).items():
        np.testing.assert_array_equal(num.F(0.5, X0, num.p), X0 - 0.5, err_msg=name)
        np.testing.assert_array_equal(num.J(0.5, X0, num.p).toarray(), np.eye(N), err_msg=name)


def test_a_block_with_several_entries_in_one_row_and_a_length_one_variable():
    """``z`` has one entry and a matrix block, the case of issue #140; the
    block wrt ``x`` holds three entries in its one row."""
    eqs, y = _rowsum(kernel_g=True)
    eqs.FormJac(y)
    jb = eqs.jac.blocks['g'][eqs.EQNs['g'].derivatives['x'].diff_var]
    assert jb.DeriType == 'matrix' and jb.SpEleSize == 3
    np.testing.assert_array_equal(jb.CooRow, [0, 0, 0])
    np.testing.assert_array_equal(jb.CooCol, [0, 1, 2])
    np.testing.assert_array_equal(eqs.EQNs['g'].derivatives['x'].NUM_EQN(y['z'], y['x']), [-1, -1, -1])


def test_formjac_runs_no_block_kernel(monkeypatch):
    """The row kernel runs once when the row is sized; the block kernels
    never run before the generated ``J_`` does."""
    eqs, y = kernel_two()
    diffs = [d for e in eqs.EQNs.values() for d in e.derivatives.values()]
    assert diffs and all(isinstance(d, KernelBlockDiff) for d in diffs)

    def fail(*args):
        raise AssertionError('a kernel block was evaluated')

    for d in diffs:
        monkeypatch.setattr(d, 'NUM_EQN', fail)
    eqs.FormJac(y)
    for d in diffs:
        jb = eqs.jac.blocks[d.name.split()[1]][d.diff_var]
        assert jb._kernel_block is d and jb.SpEleSize == N
        np.testing.assert_array_equal(jb.Value0.toarray(), np.eye(N))


# ----------------------------------------------------------------------
# the module
# ----------------------------------------------------------------------

def test_the_shared_assembly_imports_the_kernel_by_name_with_the_digest_of_its_file(tmp_path):
    module, name, digest = kernel_import(F_two)
    assert (module, name) == ('tests.kernel_fixtures', 'F_two') and len(digest) == 16
    eqs, y = kernel_two()
    num = made_numerical(eqs, y, backend='module', directory=str(tmp_path), jit=False)
    # the shared module is loaded once per process under its key, so an
    # earlier build of the same kernels in another directory may have
    # loaded it; the file of this build holds the same text
    asm = num.module.num_func._sz_assembly
    key = asm.__name__[len(MODULE_PREFIX):]
    path = assembly_file(str(tmp_path), key)
    assert os.path.exists(path) and os.path.basename(asm.__file__) == os.path.basename(path)
    with open(path) as f:
        text = f.read()
    assert f'from tests.kernel_fixtures import F_two  # {digest}\n' in text
    assert asm.F_two is F_two
    # the module names the shared file by its key, so the digest reaches
    # the module's fingerprint through it
    with open(num.module.num_func.__file__) as f:
        assert f"_sz_load_assembly(current_module_dir, '{key}')" in f.read()


def test_a_plain_python_kernel_serves_the_interpreted_module(tmp_path):
    eqs, y = kernel_two(F=plain_F_two)
    with backend('inline'):
        reference = made_numerical(*symbolic_two(), sparse=True)
    assert_same(builds(eqs, y, tmp_path, jit=(False,)), reference)


def test_a_changed_kernel_file_is_another_module(tmp_path, monkeypatch):
    """The digest of the kernel's file is part of the printed module, so a
    model met again after the kernel changed is rendered and compiled
    afresh, instead of reusing a dispatcher that inlined the old kernel."""
    src = textwrap.dedent('''
        import numpy as np
        def F_k(x, k):
            return k * x - {c}
        def J_k(x, k):
            return k
    ''')
    pkg = tmp_path / 'kmod_pkg'
    pkg.mkdir()
    (pkg / '__init__.py').write_text('')
    (pkg / 'kernels.py').write_text(src.format(c=1.0))
    monkeypatch.syspath_prepend(str(tmp_path))
    import importlib
    mod = importlib.import_module('kmod_pkg.kernels')

    def build():
        m = Model()
        m.x, m.k = Var('x', X0), Param('k', K0)
        m.f = KernelEqn('f', [m.x, m.k], mod.F_k, blocks=[KernelBlock(m.x, mod.J_k, D, D)])
        return made_numerical(*m.create_instance(), backend='module', directory=str(tmp_path / 'cache'), jit=False)

    a = build()
    np.testing.assert_array_equal(a.F(X0, a.p), K0 * X0 - 1.0)
    # another size and no bytecode cache, or Python reloads the old
    # bytecode of a file rewritten within one second
    (pkg / 'kernels.py').write_text(src.format(c=10.0))
    import shutil
    shutil.rmtree(pkg / '__pycache__', ignore_errors=True)
    mod = importlib.reload(mod)
    b = build()
    assert os.path.dirname(a.module.__file__) != os.path.dirname(b.module.__file__)
    np.testing.assert_array_equal(b.F(X0, b.p), K0 * X0 - 10.0)


def test_the_scatter_order_is_the_same_in_every_process(tmp_path):
    script = textwrap.dedent('''
        import os, sys
        sys.path.insert(0, os.getcwd())
        from Solverz import made_numerical
        from Solverz.code_printer.python.module.module_generator import generate_modules
        from tests.test_kernel_eqn import kernel_two
        from tests.kernel_fixtures import J_two_reversed
        eqs, y = kernel_two(J=J_two_reversed, reversed_gx=True)
        gen = generate_modules(eqs, y)
        print('RESULT', gen['eqn_parameter']['_sz_kernel_perm'].tolist())
        print('RESULT', gen['code_dict']['assembly_key'])
        num = made_numerical(eqs, y, backend='module', directory=sys.argv[1], jit=False)
        print('RESULT', os.path.basename(os.path.dirname(num.module.__file__)))
    ''')
    outs = []
    for seed in ('1', '2'):
        env = dict(os.environ, PYTHONHASHSEED=seed)
        res = subprocess.run([sys.executable, '-c', script, str(tmp_path)], env=env,
                             cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                             capture_output=True, text=True, check=True)
        outs.append([line for line in res.stdout.splitlines() if line.startswith('RESULT ')])
    assert outs[0] == outs[1] and outs[0][0] == 'RESULT [2, 1, 0]' and len(outs[0]) == 3


# ----------------------------------------------------------------------
# what is refused
# ----------------------------------------------------------------------

def test_a_repeated_position_is_refused():
    x = Var('x', X0)
    with pytest.raises(ValueError, match='declared twice'):
        KernelBlock(x, J_two, [0, 0], [1, 1])
    with pytest.raises(ValueError, match='holds 2 values for 3 positions'):
        KernelBlock(x, J_two, D, D, index=(0, 2))
    with pytest.raises(ValueError, match='no position'):
        KernelBlock(x, J_two, [], [])


def test_a_sparse_matrix_argument_is_refused():
    x = Var('x', X0)
    A = Param('A', csc_array(np.eye(N)), dim=2, sparse=True)
    with pytest.raises(ValueError, match='sparse 2-D Param'):
        KernelEqn('f', [x, A], F_two)


def test_a_kernel_without_a_name_is_refused():
    x = Var('x', X0)
    with pytest.raises(ValueError, match='identifier'):
        KernelEqn('f', [x], lambda x: x)
    with pytest.raises(ValueError, match='numpy'):
        KernelEqn('f', [x], np.sin)


def test_a_kernel_named_like_a_variable_is_refused():
    x, y, k = Var('x', X0), Var('y', Y0), Param('k', K0)
    row = KernelEqn('f', [x, y, k], kf.x)
    with pytest.raises(ValueError, match=r"kernel name\(s\) \['x'\]"):
        AE([row])


def test_a_block_outside_the_row_is_refused():
    x, y, k = Var('x', X0), Var('y', Y0), Param('k', K0)
    with pytest.raises(ValueError, match='not among its arguments'):
        KernelEqn('f', [x, k], F_two, blocks=[KernelBlock(y, J_two, D, D)])
    with pytest.raises(ValueError, match='which the row does not declare'):
        KernelEqn('f', [x, k], F_two, blocks=[KernelBlock(x, J_two, D, D, symbols=[x, y])])
    with pytest.raises(ValueError, match='two blocks'):
        KernelEqn('f', [x, k], F_two, blocks=[KernelBlock(x, J_two, D, D), KernelBlock(x, J_two, D, D)])


def test_a_position_outside_the_block_is_refused():
    m = Model()
    m.x, m.y, m.k = Var('x', X0), Var('y', Y0), Param('k', K0)
    m.f = KernelEqn('f', [m.x, m.y, m.k], F_two, index=(0, N),
                    blocks=[KernelBlock(m.x, J_two, [0, 1, 5], [0, 1, 2], index=(0, N))])
    m.g = KernelEqn('g', [m.x, m.y, m.k], F_two, index=(N, 2 * N))
    eqs, y = m.create_instance()
    with pytest.raises(ValueError, match='outside the block'):
        eqs.FormJac(y)


def test_what_a_kernel_row_cannot_do(tmp_path):
    eqs, y = kernel_two()
    with pytest.raises(NotImplementedError, match='substituted'):
        eqs.EQNs['f'].subs(1, 2)
    with pytest.raises(NotImplementedError, match='sparse Jacobian only'):
        with backend('inline'):
            made_numerical(eqs, y, sparse=False)
    with pytest.raises(NotImplementedError, match='FormPartialJac'):
        eqs.FormPartialJac(y)
    with pytest.raises(NotImplementedError, match='Hvp'):
        with backend('inline'):
            made_numerical(eqs, y, sparse=True, make_hvp=True)


def test_a_nested_kernel_serves_the_inline_backend_only(tmp_path):
    def F_local(x, y, k):
        return F_two(x, y, k)

    eqs, y = kernel_two(F=F_local)
    with backend('inline'):
        num = made_numerical(eqs, y, sparse=True)
        reference = made_numerical(*symbolic_two(), sparse=True)
    assert_same({'inline': num}, reference)
    with pytest.raises(ValueError, match='module-level function'):
        made_numerical(eqs, y, backend='module', directory=str(tmp_path), jit=False)


def test_the_reserved_prefixes_are_refused_for_symbols():
    for name in ('_sz_out_x', '_sz_kernel_perm_0', '_sz_loop_f', '_sz_csr_A_data', '_mut_block_0'):
        with pytest.raises(ValueError, match='reserved'):
            Var(name, X0)
    assert kernel_name(F_two) == 'F_two'


def test_one_kernel_declared_with_two_argument_lists_is_refused():
    """A dispatcher calls a kernel once, so a second declaration with the
    arguments in another order cannot be honoured, and is refused rather
    than reconciled to the first."""
    m = Model()
    m.x, m.y, m.k = Var('x', X0), Var('y', Y0), Param('k', K0)
    m.f = KernelEqn('f', [m.x, m.y, m.k], F_two, index=(0, N), blocks=[
        KernelBlock(m.x, J_two, D, D, index=(0, N)),
        KernelBlock(m.y, J_two, D, D, index=(N, 2 * N), symbols=[m.k, m.x, m.y])])
    with pytest.raises(ValueError, match='same arguments in the same order'):
        m.create_instance()
    m.f = KernelEqn('f', [m.x, m.y, m.k], F_two, index=(0, N))
    m.g = KernelEqn('g', [m.k, m.x, m.y], F_two, index=(N, 2 * N))
    with pytest.raises(ValueError, match=r"\['k', 'x', 'y'\] and elsewhere with \['x', 'y', 'k'\]"):
        m.create_instance()


def test_a_slice_beyond_the_output_is_refused():
    x, y, k = Var('x', X0), Var('y', Y0), Param('k', K0)
    row = KernelEqn('f', [x, y, k], F_two, index=(3, 12))
    with pytest.raises(ValueError, match=r"the row 'f' declares the slice \[3:12\].*returned 6 values"):
        row.NUM_EQN(X0, Y0, K0)
    m = Model()
    m.x, m.y, m.k = x, y, k
    m.f = row
    with pytest.raises(ValueError, match='returned 6 values'):
        m.create_instance()
    eqs, y0 = kernel_two(J=J_two_short)
    with pytest.raises(ValueError, match=r"d\(g\)/d\(y\) declares the slice \[9:12\].*returned 9 values"):
        eqs.EQNs['g'].derivatives['y'].NUM_EQN(X0, Y0, K0)
    row = KernelEqn('f', [x, y, k], F_two, blocks=[KernelBlock(x, F_two, D, D)])
    with pytest.raises(ValueError, match=r"declares 3 positions and its kernel 'F_two' returned 6 values"):
        row.derivatives['x'].NUM_EQN(X0, Y0, K0)


def test_a_kernel_row_copies_like_a_symbolic_one():
    eqs, y = kernel_two(ode=True)
    row = eqs.EQNs['f']
    for fn in (copy.copy, copy.deepcopy):
        other = fn(row)
        assert isinstance(other, KernelOde) and other.kernel is row.kernel
        np.testing.assert_array_equal(other.NUM_EQN(X0, Y0, K0), row.NUM_EQN(X0, Y0, K0))
        np.testing.assert_array_equal(other.derivatives['x'].NUM_EQN(X0, Y0, K0),
                                      row.derivatives['x'].NUM_EQN(X0, Y0, K0))


def test_a_plain_python_kernel_is_refused_by_the_compiled_module(tmp_path):
    eqs, y = kernel_two(F=plain_F_two)
    with pytest.raises(ValueError, match=r"\['plain_F_two'\] are not Numba dispatchers"):
        made_numerical(eqs, y, backend='module', directory=str(tmp_path), jit=True)


def test_a_kernel_without_a_source_file_is_refused(tmp_path, monkeypatch):
    pkg = tmp_path / 'gone_pkg'
    pkg.mkdir()
    (pkg / '__init__.py').write_text('')
    (pkg / 'kernels.py').write_text('def F_gone(x):\n    return x\n')
    monkeypatch.syspath_prepend(str(tmp_path))
    import importlib
    mod = importlib.import_module('gone_pkg.kernels')
    assert kernel_import(mod.F_gone)[:2] == ('gone_pkg.kernels', 'F_gone')
    (pkg / 'kernels.py').unlink()
    with pytest.raises(ValueError, match='source file'):
        kernel_import(mod.F_gone)


def test_a_kernel_named_like_the_module_namespace_is_refused():
    x = Var('x', X0)
    with pytest.raises(ValueError, match='the generated module binds'):
        KernelEqn('f', [x], kf.SolCF)
    with pytest.raises(ValueError, match='the generated module binds'):
        KernelEqn('f', [x], kf.k_trigger_func)
    # a num_api plugin, such as SolMF of SolMuseum, is known at import only
    from Solverz.equation.kernel_eqn import _MODULE_NAMES
    from Solverz.num_api.module_parser import module_dict
    for plugin_name in sorted(set(module_dict) - _MODULE_NAMES)[:1]:
        def plugin(x):
            return x
        plugin.__name__ = plugin_name
        with pytest.raises(ValueError, match='num_api namespace'):
            KernelEqn('f', [x], plugin)
    with pytest.raises(ValueError, match='at least one argument'):
        KernelEqn('f', [], F_two)


def test_float_positions_are_refused():
    x = Var('x', X0)
    with pytest.raises(TypeError, match='rows must be integers'):
        KernelBlock(x, J_two, [0.5, 1.0, 2.0], D)


def test_the_hessian_vector_product_names_the_kernel_block():
    eqs, y = kernel_two()
    with backend('inline'), pytest.raises(NotImplementedError, match=r"Hvp.*kernel block d\(f\)/d\(x\).*'J_two'"):
        made_numerical(eqs, y, sparse=True, make_hvp=True)


def test_print_eqn_assignment_prints_the_call_for_the_inline_form_and_nothing_for_the_module():
    from sympy import pycode
    from Solverz.code_printer.python.utilities import print_eqn_assignment
    eqs, y = kernel_two()
    eqs.assign_eqn_var_address(y)
    text = '\n'.join(pycode(s) for s in print_eqn_assignment(eqs.EQNs, eqs.a, False))
    assert text == ('_sz_out_F_two = F_two(x, y, k)\n_F_[0:3] = _sz_out_F_two[0:3]\n'
                    '_F_[3:6] = _sz_out_F_two[3:6]')
    assert print_eqn_assignment(eqs.EQNs, eqs.a, True) == []


def test_a_block_of_the_whole_output_with_another_length_raises_on_every_backend(tmp_path):
    """A block that declared no slice takes the whole output of its kernel;
    a kernel returning more values than the block holds raises at the
    call, as the literal assembly did, rather than filling the block with
    the first values: on the inline backend at the first call, on the
    module backend at the build, whose import calls the Jacobian once."""
    m = Model()
    m.x, m.y, m.k = Var('x', X0), Var('y', Y0), Param('k', K0)
    m.f = KernelEqn('f', [m.x, m.y, m.k], F_two, index=(0, N), blocks=[KernelBlock(m.x, J_two, D, D)])
    m.g = KernelEqn('g', [m.x, m.y, m.k], F_two, index=(N, 2 * N))
    eqs, y = m.create_instance()
    with backend('inline'):
        num = made_numerical(eqs, y, sparse=True)
    with pytest.raises(ValueError):
        num.J(POINT, num.p)
    for jit in (False, True):
        with pytest.raises(ValueError):
            made_numerical(eqs, y, backend='module', directory=str(tmp_path / f'jit{jit}'), jit=jit)


def test_a_kernel_reading_a_sparse_matrix_symbol_is_refused_when_the_module_is_printed(tmp_path):
    """The wrappers pass the variables and the parameters on, never a
    sparse matrix, which ``F_`` loads for a ``Mat_Mul`` fallback only; a
    kernel declared with the bare symbol of one is refused when the module
    is printed, not by a ``NameError`` at its import."""
    m = Model()
    m.x = Var('x', X0)
    m.A = Param('A', csc_array(np.eye(N)), dim=2, sparse=True)
    m.f = KernelEqn('f', [m.x, Para('A', dim=2)], plain_first, blocks=[KernelBlock(m.x, J_forced, D, D)])
    eqs, y = m.create_instance()
    with pytest.raises(RuntimeError, match=r"F_ does not receive \['A'\]"):
        made_numerical(eqs, y, backend='module', directory=str(tmp_path), jit=False)


def _two_models(n, seed=0):
    """The two rows with ``n`` entries, symbolic and by kernels with
    ``dg/dx`` declared reversed."""
    rng = np.random.default_rng(seed)
    x0, y0, k0 = rng.random(n) + 0.5, rng.random(n) + 0.5, rng.random(n) + 0.5
    d = np.arange(n)
    ms = Model()
    ms.x, ms.y, ms.k = Var('x', x0), Var('y', y0), Param('k', k0)
    ms.f = Eqn('f', ms.k * ms.x * ms.y - 1)
    ms.g = Eqn('g', ms.x ** 2 + ms.k * ms.y - 1)
    mk = Model()
    mk.x, mk.y, mk.k = Var('x', x0), Var('y', y0), Param('k', k0)
    mk.f = KernelEqn('f', [mk.x, mk.y, mk.k], F_two, index=(0, n), blocks=[
        KernelBlock(mk.x, J_two_reversed, d, d, index=(0, n)),
        KernelBlock(mk.y, J_two_reversed, d, d, index=(n, 2 * n))])
    mk.g = KernelEqn('g', [mk.x, mk.y, mk.k], F_two, index=(n, 2 * n), blocks=[
        KernelBlock(mk.x, J_two_reversed, d[::-1], d[::-1], index=(2 * n, 3 * n)),
        KernelBlock(mk.y, J_two_reversed, d, d, index=(3 * n, 4 * n))])
    return ms.create_instance(), mk.create_instance()


def test_a_permutation_of_any_size_is_an_argument_of_the_shared_assembly(tmp_path):
    """An int64 permutation of more than 1e6 bytes, which Numba would not
    freeze as a global, is passed by ``J_`` like any other, since the
    shared assembly reads no global of the module; ``inner_J`` is left
    with nothing to do."""
    n = 130_000
    (ref_eqs, ref_y), (eqs, y) = _two_models(n)
    gen = generate_modules(eqs, y, numba=False)
    assert gen['code_dict']['inner_J'] == 'def inner_J(_data_, x, y, k):\n    return _data_'
    assert gen['code_dict']['empty_inner_J'] and gen['code_dict']['empty_inner_F']
    assert PERM_TABLE in gen['code_dict']['J']
    assert gen['eqn_parameter'][PERM_TABLE].shape == (n,)
    with backend('inline'):
        reference = made_numerical(ref_eqs, ref_y, sparse=True)
    num = made_numerical(eqs, y, backend='module', directory=str(tmp_path), jit=False)
    point = np.concatenate([ref_y['x'] * 1.1, ref_y['y'] * 0.9])
    J0, J = reference.J(point, reference.p).tocsc(), num.J(point, num.p).tocsc()
    np.testing.assert_array_equal(J.indptr, J0.indptr)
    np.testing.assert_array_equal(J.indices, J0.indices)
    np.testing.assert_array_equal(J.data, J0.data)
    np.testing.assert_array_equal(num.F(point, num.p), reference.F(point, reference.p))


# ----------------------------------------------------------------------
# the shared assembly
# ----------------------------------------------------------------------

def _assembly_of(num):
    return os.path.basename(num.module.num_func._sz_assembly.__file__)


def test_two_models_of_one_kernel_set_share_one_assembly_file(tmp_path):
    """The shared text depends on the kernels alone: another unit count,
    other addresses and other variable names load the same file; another
    kernel is another file."""
    (_, _), (eqs3, y3) = _two_models(3)
    (_, _), (eqs5, y5) = _two_models(5)
    a = made_numerical(eqs3, y3, backend='module', directory=str(tmp_path), jit=False)
    b = made_numerical(eqs5, y5, backend='module', directory=str(tmp_path), jit=False)
    m = Model()
    m.u, m.v, m.c = Var('u', X0), Var('v', Y0), Param('c', K0)
    m.f = KernelEqn('f', [m.u, m.v, m.c], F_two, index=(0, N), blocks=[
        KernelBlock(m.u, J_two_reversed, D, D, index=(0, N)),
        KernelBlock(m.v, J_two_reversed, D, D, index=(N, 2 * N))])
    m.g = KernelEqn('g', [m.u, m.v, m.c], F_two, index=(N, 2 * N), blocks=[
        KernelBlock(m.u, J_two_reversed, D[::-1], D[::-1], index=(2 * N, 3 * N)),
        KernelBlock(m.v, J_two_reversed, D, D, index=(3 * N, 4 * N))])
    c = made_numerical(*m.create_instance(), backend='module', directory=str(tmp_path), jit=False)
    assert len({os.path.dirname(x.module.__file__) for x in (a, b, c)}) == 3
    assert _assembly_of(a) == _assembly_of(b) == _assembly_of(c)
    assert a.module.num_func._sz_assembly is c.module.num_func._sz_assembly
    other = made_numerical(*kernel_two(), backend='module', directory=str(tmp_path), jit=False)
    assert _assembly_of(other) != _assembly_of(a)
    files = sorted(f for f in os.listdir(tmp_path / ASSEMBLY_DIR) if f.endswith('.py'))
    assert files == sorted({_assembly_of(a), _assembly_of(other)})
    with backend('inline'):
        reference = made_numerical(*symbolic_two(), sparse=True)
    assert_same({'other names': c, 'other kernels': other}, reference)


def test_a_module_of_kernel_rows_only_compiles_nothing_of_its_own(tmp_path):
    """With every row a kernel row the dispatchers of the module are plain
    functions returning their array, and only the shared assembly is a
    Numba dispatcher; a symbolic row beside a kernel row keeps its
    compiled dispatcher."""
    from numba.core.dispatcher import Dispatcher
    eqs, y = kernel_two()
    num = made_numerical(eqs, y, backend='module', directory=str(tmp_path), jit=True)
    nf = num.module.num_func
    assert not isinstance(nf.inner_F, Dispatcher) and not isinstance(nf.inner_J, Dispatcher)
    assert isinstance(nf.inner_F_kernels, Dispatcher) and isinstance(nf.inner_J_kernels, Dispatcher)
    with backend('inline'):
        reference = made_numerical(*symbolic_two(), sparse=True)
    assert_same({'compiled': num}, reference)
    m = Model()
    m.x, m.y, m.k = Var('x', X0), Var('y', Y0), Param('k', K0)
    m.f = KernelEqn('f', [m.x, m.y, m.k], F_two, index=(0, N), blocks=[
        KernelBlock(m.x, J_two, D, D, index=(0, N)),
        KernelBlock(m.y, J_two, D, D, index=(N, 2 * N))])
    m.g = Eqn('g', m.x ** 2 + m.k * m.y - 1)
    mixed = made_numerical(*m.create_instance(), backend='module', directory=str(tmp_path), jit=True)
    assert isinstance(mixed.module.num_func.inner_F, Dispatcher)
    assert isinstance(mixed.module.num_func.inner_J, Dispatcher)
    assert_same({'mixed': mixed}, reference)


def test_a_second_model_of_the_same_kernels_compiles_no_assembly(tmp_path):
    """Two processes with one Numba cache: the first compiles the shared
    assembly of the kernel set, the second, another unit count in another
    module directory, finds both functions in the cache and compiles
    nothing."""
    script = textwrap.dedent('''
        import os, sys
        sys.path.insert(0, os.getcwd())
        from Solverz import made_numerical
        from tests.test_kernel_eqn import _two_models
        n, root = int(sys.argv[1]), sys.argv[2]
        (_, _), (eqs, y) = _two_models(n)
        num = made_numerical(eqs, y, backend='module', directory=root, jit=True)
        asm = num.module.num_func._sz_assembly
        hits = misses = 0
        for fn in (asm.inner_F_kernels, asm.inner_J_kernels):
            hits += sum(fn.stats.cache_hits.values())
            misses += sum(fn.stats.cache_misses.values())
        print('RESULT', os.path.basename(os.path.dirname(num.module.__file__)),
              os.path.basename(asm.__file__), hits, misses)
    ''')
    cache = tmp_path / 'numba_cache'
    cache.mkdir()
    env = dict(os.environ, NUMBA_CACHE_DIR=str(cache))
    env.pop('SOLVERZ_BACKEND', None)
    outs = []
    for n in (3, 5):
        res = subprocess.run([sys.executable, '-c', script, str(n), str(tmp_path / 'models')], env=env,
                             cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                             capture_output=True, text=True)
        assert res.returncode == 0, res.stderr[-3000:]
        outs.append([l for l in res.stdout.splitlines() if l.startswith('RESULT ')][0].split())
    (_, dir3, asm3, hits3, misses3), (_, dir5, asm5, hits5, misses5) = outs
    assert dir3 != dir5 and asm3 == asm5
    assert (int(hits3), int(misses3)) == (0, 2)
    assert (int(hits5), int(misses5)) == (2, 0)


def test_the_shared_file_is_written_once_and_named_by_its_text(tmp_path):
    from Solverz.code_printer.assembly import assembly_key
    text = 'from numba import njit\n'
    key = assembly_key(text)
    path = write_assembly(str(tmp_path), key, text)
    with open(path, encoding='utf-8') as f:
        assert path == assembly_file(str(tmp_path), key) and f.read() == text
    stamp = os.stat(path).st_mtime_ns
    os.utime(path, ns=(stamp - 10 ** 9, stamp - 10 ** 9))
    assert write_assembly(str(tmp_path), key, 'other text') == path
    with open(path, encoding='utf-8') as f:
        assert f.read() == text and os.stat(path).st_mtime_ns == stamp - 10 ** 9
    module_dir = tmp_path / 'model_x'
    module_dir.mkdir()
    with pytest.raises(ImportError, match='assembly_0123456789abcdef.py .* missing'):
        load_assembly(str(module_dir), '0123456789abcdef')


def test_render_modules_writes_the_shared_file_beside_the_module(tmp_path, monkeypatch):
    from Solverz import module_printer
    eqs, y = kernel_two()
    module_printer(eqs, y, 'rendered_two', directory=str(tmp_path), jit=False).render()
    files = [f for f in os.listdir(tmp_path / ASSEMBLY_DIR) if f.endswith('.py')]
    assert len(files) == 1
    monkeypatch.syspath_prepend(str(tmp_path))
    import importlib
    mod = importlib.import_module('rendered_two')
    with backend('inline'):
        reference = made_numerical(*symbolic_two(), sparse=True)
    F0, J0 = values(reference)
    np.testing.assert_array_equal(mod.mdl.F(POINT, mod.mdl.p), F0)
    np.testing.assert_array_equal(mod.mdl.J(POINT, mod.mdl.p).toarray(), J0)


@pytest.mark.parametrize('ode', [False, True])
def test_contiguous_variable_and_parameter_slices_on_both_backends(tmp_path, ode):
    from tests.kernel_fixtures import F_segment, J_segment
    nums = []
    for kernels in (False, True):
        m = Model()
        m.x = Var('x', np.ones(5))
        m.k = Param('k', [19., 1., 1., 1., 23.])
        x, k = m.x[1:4], m.k[1:4]
        if kernels:
            m.f = KernelEqn('f', [x, k], F_segment,
                diff_var=x if ode else None,
                blocks=[KernelBlock(m.x, J_segment, [0, 1, 2], [1, 2, 3])])
        else:
            rhs = k * x ** 2 - 1.0
            m.f = Ode('f', rhs, x) if ode else Eqn('f', rhs)
        m.left = Eqn('left', m.x[0:1] - 1.)
        m.right = Eqn('right', m.x[4:5] - 1.)
        eqs, y = m.create_instance()
        assert eqs.eqn_size == eqs.vsize == 5
        nums.append(builds(eqs, y, tmp_path / str(kernels)))
    ref = nums[0]['inline']
    for pchange in (False, True):
        for built in nums:
            for num in built.values():
                if pchange:
                    num.p['k'] = np.array([31., 2., 3., 4., 41.])
        for pt in (np.ones(5), np.array([1.2, .7, 1.1, 1.4, .8])):
            args = (0., pt, ref.p) if ode else (pt, ref.p)
            f0, j0 = ref.F(*args), ref.J(*args).toarray()
            if not pchange and np.array_equal(pt, np.ones(5)):
                assert np.max(np.abs(f0)) < 1e-10
            for num in nums[1].values():
                args = (0., pt, num.p) if ode else (pt, num.p)
                np.testing.assert_array_equal(num.F(*args), f0)
                np.testing.assert_array_equal(num.J(*args).toarray(), j0)
                if ode:
                    np.testing.assert_array_equal(num.M.toarray(), ref.M.toarray())


def test_sliced_kernel_arguments_must_have_one_declaration():
    from tests.kernel_fixtures import F_segment
    x, p = Var('sliced_x', np.ones(4)), Param('sliced_p', np.ones(4))
    a = KernelEqn('a', [x[0:2], p[0:2]], F_segment)
    b = KernelEqn('b', [x[2:4], p[2:4]], F_segment)
    with pytest.raises(ValueError, match='same arguments'):
        AE([a, b])


def test_kernel_argument_slice_refusals():
    from tests.kernel_fixtures import F_segment
    x, p = Var('sx', np.ones(4)), Param('sp', np.ones((2, 2)), dim=2)
    for obj in (x[0], x[0:4:2], x[0:4:1], x[-1:2], x[2:2], x[:], p[0:1]):
        with pytest.raises((TypeError, ValueError)):
            KernelEqn('a', [obj], F_segment)
    with pytest.raises(ValueError, match='declared twice'):
        KernelEqn('a', [x[0:2], x[0:2]], F_segment)
    m = Model()
    m.sx = x
    m.a = KernelEqn('a', [x[0:5], x], F_segment)
    with pytest.raises(ValueError, match='exceeds the length'):
        m.create_instance()
