"""What computing each repeated subexpression once is worth on one model.

For a model given as ``(eqs, y0)`` this prints, with ``cse`` off and on: the
number of kernels, the printed text, the largest kernel, the ``Saturation(``
calls, the time of the analysis itself, the render, the cold build with its
Numba compile, and the cost of one ``F`` and one ``J`` call; then how far the
two builds agree at the initial point and at a perturbed point, as the count
of bit-identical entries and the largest relative difference.

    python bench/bench_cse.py            runs the clamped fixture of the tests

A driver imports ``bench`` and hands it its own model. The module directory
and the Numba cache are fresh temporary directories, so every build is cold.
"""
import os
import sys
import tempfile
import time

TMP = tempfile.mkdtemp(prefix='bench_cse_')
# before numba is imported, so its cache is cold as well
os.environ.setdefault('NUMBA_CACHE_DIR', os.path.join(TMP, 'numba'))

import numpy as np                                                   # noqa: E402

import Solverz.code_printer.python.cse as cse_mod                    # noqa: E402
from Solverz import made_numerical                                   # noqa: E402
from Solverz.code_printer.python.module.module_generator import generate_modules, module_sources  # noqa: E402
from Solverz.num_api.module_parser import modules                    # noqa: E402
from Solverz.equation.equations import FDAE, DAE                     # noqa: E402


def _args(eqs, y, p):
    if isinstance(eqs, FDAE):
        return (0.0, y, p, y)
    if isinstance(eqs, DAE):
        return (0.0, y, p)
    return (y, p)


def _loop(fn, n):
    fn()
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    return 1e6 * (time.perf_counter() - t0) / n


def _report(label, a, b):
    a, b = np.asarray(a, dtype=float).ravel(), np.asarray(b, dtype=float).ravel()
    same = int(np.sum(a == b))
    rel = float(np.abs(a - b).max()) / max(float(np.abs(a).max()), np.finfo(float).tiny)
    print(f'{label:>14s}: bit-identical {same}/{a.size}, max relative difference {rel:.3e}')


def bench(eqs, y0, name, n=300):
    y = np.asarray(y0.array, dtype=float)
    rng = np.random.default_rng(0)
    r = rng.standard_normal(y.size)
    yp = y * (1 + 1e-3 * r) + 1e-3 * r
    print(f'{name}: {eqs.eqn_size} equations, {eqs.vsize} unknowns; {n} calls per timing\n')
    hdr = (f'{"cse":>5s} {"kernels":>7s} {"text kB":>8s} {"largest":>8s} {"Sat(":>5s} '
           f'{"cse s":>6s} {"render s":>8s} {"build s":>8s} {"F us":>8s} {"J us":>8s}')
    print(hdr)
    print('-' * len(hdr))
    built = {}
    for flag in (False, True):
        acc = [0.0]
        orig = cse_mod._cse

        def timed(*a, **k):
            t = time.perf_counter()
            try:
                return orig(*a, **k)
            finally:
                acc[0] += time.perf_counter() - t

        cse_mod._cse = timed
        t0 = time.perf_counter()
        gen = generate_modules(eqs, y0, numba=True, cse=flag)
        _, code, _ = module_sources(name, gen['code_dict'], gen['eqn_type'],
                                    gen['eqn_parameter'], modules, True)
        t_render = time.perf_counter() - t0
        cse_mod._cse = orig
        cd = gen['code_dict']
        kernels = list(cd['sub_inner_F']) + list(cd['sub_inner_J'])
        t0 = time.perf_counter()
        mdl = made_numerical(eqs, y0, cse=flag, name=name,
                             directory=os.path.join(TMP, f'cse{int(flag)}'))
        args = _args(eqs, y, mdl.p)
        mdl.F(*args)
        mdl.J(*args)
        t_build = time.perf_counter() - t0
        t_F = _loop(lambda: mdl.F(*args), n)
        t_J = _loop(lambda: mdl.J(*args), n)
        print(f'{str(flag):>5s} {len(kernels):7d} {len(code) / 1e3:8.0f} {max(map(len, kernels)):8d} '
              f'{code.count("Saturation("):5d} {acc[0]:6.2f} {t_render:8.2f} {t_build:8.1f} '
              f'{t_F:8.1f} {t_J:8.1f}')
        built[flag] = mdl
    print('\nbuild s is render, write and import with the Numba compile, on a cold cache')
    for label, pt in (('y0', y), ('perturbed', yp)):
        a, b = built[False], built[True]
        _report(label + ' F', a.F(*_args(eqs, pt, a.p)), b.F(*_args(eqs, pt, b.p)))
        _report(label + ' J', a.J(*_args(eqs, pt, a.p)).toarray(), b.J(*_args(eqs, pt, b.p)).toarray())


if __name__ == '__main__':
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from tests.test_cse import clamped
    eqs, y0 = clamped()
    bench(eqs, y0, 'clamped')
