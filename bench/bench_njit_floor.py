"""The fixed compile cost of one ``@njit`` kernel.

A rendered module holds one residual kernel per equation and one Jacobian
kernel per non-constant block, each compiled by Numba on its own. The cold
build of a model whose kernels are all trivial therefore grows linearly
with their number, and the slope is the cost per kernel that no shrinking
of the expressions removes. Models of n trivially small equations, one F
and one J kernel each, are built on a cold cache and the wall clock of the
build is printed against the kernel count.

    python bench/bench_njit_floor.py
"""
import os
import sys
import tempfile
import time

TMP = tempfile.mkdtemp(prefix='bench_floor_')
os.environ.setdefault('NUMBA_CACHE_DIR', os.path.join(TMP, 'numba'))

import numpy as np                                                   # noqa: E402

from Solverz import Model, Var, Param, Eqn, made_numerical            # noqa: E402


def build(n):
    m = Model()
    m.x = Var('x', np.ones(n))
    m.c = Param('c', np.arange(1, n + 1, dtype=float))
    for i in range(n):
        setattr(m, f'e{i}', Eqn(f'e{i}', m.x[i] * m.x[i] - m.c[i]))
    return m.create_instance()


if __name__ == '__main__':
    sizes = [int(a) for a in sys.argv[1:]] or [10, 50, 100, 200, 400]
    print(f'{"eqns":>5s} {"kernels":>8s} {"cold build s":>13s} {"ms per kernel":>14s}')
    rows = []
    for n in sizes:
        eqs, y0 = build(n)
        t0 = time.perf_counter()
        made_numerical(eqs, y0, directory=os.path.join(TMP, f'n{n}'))
        dt = time.perf_counter() - t0
        k = 2 * n + 2     # inner_F<i>, inner_J<i>, inner_F and inner_J
        rows.append((k, dt))
        print(f'{n:5d} {k:8d} {dt:13.1f} {1e3 * dt / k:14.1f}')
    k, t = np.array(rows, dtype=float).T
    slope, icpt = np.polyfit(k, t, 1)
    print(f'\nleast squares: {1e3 * slope:.1f} ms per kernel plus {icpt:.1f} s per module')
