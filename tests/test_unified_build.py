"""``made_numerical`` builds inline by default; ``backend='module'`` builds
a Numba module and caches it by the structure of the model.

A module depends on the structure of a model only, so a model with the same
structure reuses it, whatever its scalar parameter values or initial values,
without a file being rewritten, which would make Numba compile again. The
values of a constant matrix parameter ARE part of the module, since the
generated ``J_`` never rewrites those Jacobian entries.
"""
import glob
import inspect
import multiprocessing as mp
import os
import queue
import subprocess
import sys
import textwrap
import time

import numpy as np
import pytest
import sympy as sp

from Solverz import (Model, Var, Param, Ode, Eqn, LoopEqn, Idx, Mat_Mul, sin,
                     made_numerical, module_printer, backend, set_backend, get_backend)
from Solverz.code_printer.build import _FINGERPRINT_FILE, _is_hit, _write, module_name


def decay(k, x0=(1.0, 2.0)):
    """dx/dt = -k x + sin x, two states, one scalar parameter."""
    m = Model()
    m.x = Var('x', list(x0))
    m.k = Param('k', k)
    m.f = Ode('f', f=-m.k * m.x + sin(m.x), diff_var=m.x)
    return m.create_instance()


def linear(A, b):
    """0 = b - A x, a constant matrix parameter in the Jacobian."""
    m = Model()
    m.x = Var('x', [0.0, 0.0])
    m.b = Param('b', list(b))
    m.A = Param('A', A, dim=2, sparse=True)
    m.f = Eqn('f', m.b - Mat_Mul(m.A, m.x))
    return m.create_instance()


def dirs(root):
    return sorted(os.path.basename(d) for d in glob.glob(os.path.join(root, '*')) if os.path.isdir(d))


def stamps(location):
    files = sorted(glob.glob(os.path.join(location, '*.py'))
                   + glob.glob(os.path.join(location, '*.txt')))
    return {f: os.path.getmtime(f) for f in files}


def _numba_cache_files(dispatcher):
    cache = getattr(dispatcher, '_cache', None)
    if cache is None:
        return []
    cache_path = getattr(cache, '_cache_path', None)
    if not cache_path or not os.path.isdir(cache_path):
        return []
    return sorted(glob.glob(os.path.join(cache_path, '*.nbi'))
                  + glob.glob(os.path.join(cache_path, '*.nbc')))


def test_default_backend_is_inline_and_module_backend_returns_a_working_model(tmp_path):
    assert get_backend() == 'inline'
    inline = made_numerical(*decay(0.5))
    assert not hasattr(inline, 'module')
    with backend('module'):
        dae = made_numerical(*decay(0.5), directory=str(tmp_path))
    assert hasattr(dae, 'module'), 'the module backend hands back the imported module'
    assert dirs(str(tmp_path)) == [os.path.basename(os.path.dirname(dae.module.__file__))]
    y = np.array([1.0, 2.0])
    np.testing.assert_allclose(inline.F(0.0, y, inline.p), -0.5 * y + np.sin(y))
    np.testing.assert_allclose(dae.F(0.0, y, dae.p), -0.5 * y + np.sin(y))


def test_same_structure_is_a_hit_that_writes_nothing_and_carries_its_own_parameters(tmp_path):
    root = str(tmp_path)
    a = made_numerical(*decay(0.5), backend='module', directory=root)
    location = os.path.dirname(a.module.__file__)
    before = stamps(location)
    assert _numba_cache_files(a.module.num_func.inner_F), 'Numba wrote its cache on the first build'
    b = made_numerical(*decay(0.7, x0=(3.0, 4.0)), backend='module', directory=root)
    assert dirs(root) == [os.path.basename(location)], 'other values, same structure, same module'
    assert stamps(location) == before, 'a hit rewrites no file, so the Numba cache stays valid'
    assert a.F is b.F and a.p is not b.p
    y = np.array([1.0, 2.0])
    np.testing.assert_allclose(a.F(0.0, y, a.p), -0.5 * y + np.sin(y))
    np.testing.assert_allclose(b.F(0.0, y, b.p), -0.7 * y + np.sin(y))
    a.p['k'] = np.array([0.9])
    np.testing.assert_allclose(b.F(0.0, y, b.p), -0.7 * y + np.sin(y)), 'one instance cannot reach into another'


def test_a_later_process_reuses_the_module_and_its_numba_cache(tmp_path):
    script = textwrap.dedent('''
        import time, numpy as np
        from Solverz import Model, Var, Param, Ode, made_numerical, sin
        m = Model(); m.x = Var('x', [1.0, 2.0]); m.k = Param('k', 0.5)
        m.f = Ode('f', f=-m.k * m.x + sin(m.x), diff_var=m.x)
        t0 = time.perf_counter(); dae = made_numerical(*m.create_instance()); dt = time.perf_counter() - t0
        print('BUILD', dt, dae.module.__file__)
    ''')
    env = dict(os.environ, SOLVERZ_CACHE_DIR=str(tmp_path), SOLVERZ_BACKEND='module')
    outs = []
    for _ in range(2):
        r = subprocess.run([sys.executable, '-c', script], env=env, capture_output=True, text=True, check=True)
        outs.append(r.stdout)
    first, second = (float(o.split('BUILD ')[1].split()[0]) for o in outs)
    assert 'Rendering python modules' in outs[0] and 'Rendering python modules' not in outs[1]
    assert second < first / 2, f'the second process should load the Numba cache, {first:.2f}s then {second:.2f}s'
    assert len(dirs(str(tmp_path))) == 1


def test_backend_is_chosen_per_call_per_block_or_for_the_script(tmp_path):
    sdae, y0 = decay(0.5)
    inline = made_numerical(sdae, y0, backend='inline')
    assert not hasattr(inline, 'module')
    with backend('inline'):
        assert get_backend() == 'inline'
        assert not hasattr(made_numerical(sdae, y0), 'module')
    prev = get_backend()
    try:
        set_backend('inline')
        assert not hasattr(made_numerical(sdae, y0), 'module')
        set_backend('module')
        assert hasattr(made_numerical(sdae, y0, directory=str(tmp_path)), 'module')
    finally:
        set_backend(prev)
    with pytest.raises(ValueError):
        made_numerical(sdae, y0, backend='fortran')


def test_inline_and_module_builds_agree_bit_for_bit(tmp_path):
    sdae, y0 = decay(0.5)
    a = made_numerical(sdae, y0, backend='inline')
    b = made_numerical(sdae, y0, backend='module', directory=str(tmp_path))
    y = np.array([0.3, -1.2])
    np.testing.assert_array_equal(np.asarray(a.F(0.0, y, a.p)), np.asarray(b.F(0.0, y, b.p)))
    np.testing.assert_array_equal(a.J(0.0, y, a.p).toarray(), b.J(0.0, y, b.p).toarray())


def test_constant_matrix_parameter_values_are_part_of_the_module(tmp_path):
    root = str(tmp_path)
    a = made_numerical(*linear([[1, 3], [-1, 2]], [0.5, 1.0]), backend='module', directory=root)
    b = made_numerical(*linear([[1, 3], [-1, 2]], [2.5, -1.0]), backend='module', directory=root)
    assert len(dirs(root)) == 1, 'another right-hand side, same matrix: the same module'
    c = made_numerical(*linear([[2, 3], [-1, 2]], [0.5, 1.0]), backend='module', directory=root)
    assert len(dirs(root)) == 2, 'another matrix value: another module, since J_ carries the matrix'
    y = np.array([0.0, 0.0])
    np.testing.assert_array_equal(a.J(y, a.p).toarray(), -np.array([[1, 3], [-1, 2]], dtype=float))
    np.testing.assert_array_equal(c.J(y, c.p).toarray(), -np.array([[2, 3], [-1, 2]], dtype=float))
    np.testing.assert_array_equal(b.F(y, b.p), [2.5, -1.0])


def test_module_backend_without_numba_and_with_the_code(tmp_path):
    sdae, y0 = decay(0.5)
    dae, code = made_numerical(sdae, y0, backend='module', directory=str(tmp_path), jit=False, output_code=True)
    assert 'def F_(t, y_, p_, out=None):' in code['F'] and 'inner_F' in code['module']
    assert '@njit' not in code['module']
    y = np.array([1.0, 2.0])
    np.testing.assert_allclose(dae.F(0.0, y, dae.p), -0.5 * y + np.sin(y))


def test_loopeqn_under_the_inline_backend_names_the_module_backend():
    m = Model()
    m.x = Var('x', [1.0, 2.0])
    i = Idx('i')
    xs = sp.IndexedBase('x')
    m.f = LoopEqn('f', outer_index=i, n_outer=2, body=2 * xs[i] - 1, var_map={'x': m.x})
    sae, y0 = m.create_instance()
    with pytest.raises(NotImplementedError, match="backend='module'"):
        made_numerical(sae, y0, backend='inline')


def test_module_printer_compiles_by_default():
    assert inspect.signature(module_printer.__init__).parameters['jit'].default is True


def test_module_names_are_identifiers():
    assert module_name('my model-2') == 'my_model_2'
    assert module_name('9 bus') == 'm_9_bus'
    assert module_name(None) == 'model'


def _concurrent_build_worker(root, barrier, results, idx):
    try:
        import Solverz.code_printer.build as build
        orig = build.create_python_module

        def synchronized(*args, **kwargs):
            orig(*args, **kwargs)
            barrier.wait(timeout=30)

        build.create_python_module = synchronized
        m = Model()
        m.x = Var('x', [2.0])
        m.f = Eqn('f', m.x**2 - 1)
        n = made_numerical(*m.create_instance(), backend='module', jit=False, directory=root)
        val = n.F(np.array([2.0]), n.p).tolist()
        results.put((idx, 'ok', val, os.path.dirname(n.module.__file__)))
    except Exception as exc:
        results.put((idx, 'failed', f'{type(exc).__name__}: {exc}', None))


def test_concurrent_cold_builds_share_winner_without_deleting_it(tmp_path):
    root = str(tmp_path)
    n_workers = 6
    ctx = mp.get_context('spawn')
    barrier = ctx.Barrier(n_workers)
    results = ctx.Queue()
    procs = [ctx.Process(target=_concurrent_build_worker, args=(root, barrier, results, i))
             for i in range(n_workers)]
    for p in procs:
        p.start()
    observed = []
    deadline = time.monotonic() + 60
    try:
        while len(observed) < n_workers:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            try:
                observed.append(results.get(timeout=remaining))
            except queue.Empty:
                break
    finally:
        for p in procs:
            p.join(timeout=2)
            if p.is_alive():
                p.terminate()
                p.join(timeout=2)

    assert len(observed) == n_workers
    failures = [r for r in observed if r[1] != 'ok']
    assert not failures, f'concurrent cold builds failed: {failures}'
    for _, _, val, _ in observed:
        np.testing.assert_allclose(val, [3.0])

    published = dirs(root)
    assert len(published) == 1, f'expected one published module dir and no leftover temps, got {published}'
    location = os.path.join(root, published[0])
    assert {r[3] for r in observed} == {location}

    before = stamps(location)
    m = Model()
    m.x = Var('x', [2.0])
    m.f = Eqn('f', m.x**2 - 1)
    warm = made_numerical(*m.create_instance(), backend='module', jit=False, directory=root)
    np.testing.assert_allclose(warm.F(np.array([2.0]), warm.p), [3.0])
    assert stamps(location) == before, 'warm reuse after concurrent cold build must not rewrite files'


def test_write_keeps_existing_valid_module_and_replaces_stale_entry(tmp_path):
    valid_root = str(tmp_path / 'valid')
    a = made_numerical(*decay(0.5), backend='module', jit=False, directory=valid_root)
    location = os.path.dirname(a.module.__file__)
    dirname = os.path.basename(location)
    with open(os.path.join(location, _FINGERPRINT_FILE), encoding='utf-8') as f:
        key = f.read().strip()

    marker = os.path.join(location, '.winner')
    with open(marker, 'w', encoding='utf-8') as f:
        f.write('keep\n')
    before = stamps(location)

    # Simulate a racing writer whose _is_hit check missed before the winner published.
    out = _write(valid_root, dirname, key, ('', '', ''), {})
    assert out == location
    assert os.path.exists(marker), 'an already-published valid module must never be deleted or replaced'
    assert stamps(location) == before
    assert dirs(valid_root) == [dirname]

    # A stale / corrupt directory at location (wrong fingerprint) is replaced cleanly.
    stale_root = str(tmp_path / 'stale')
    stale_loc = os.path.join(stale_root, dirname)
    os.makedirs(stale_loc)
    with open(os.path.join(stale_loc, _FINGERPRINT_FILE), 'w', encoding='utf-8') as f:
        f.write('stale-fingerprint\n')
    with open(os.path.join(stale_loc, 'junk.txt'), 'w', encoding='utf-8') as f:
        f.write('old\n')

    b = made_numerical(*decay(0.5), backend='module', jit=False, directory=stale_root)
    assert _is_hit(stale_loc, key)
    assert not os.path.exists(os.path.join(stale_loc, 'junk.txt'))
    assert dirs(stale_root) == [dirname]
    y = np.array([1.0, 2.0])
    np.testing.assert_allclose(b.F(0.0, y, b.p), -0.5 * y + np.sin(y))
