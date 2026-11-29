"""Pure-NumPy / SciPy runtime helpers mirroring :mod:`Solverz.num_api.custom_function`.

Used by ``jit=False`` generated modules and inline evaluators so that
non-JIT execution pays neither Numba import cost nor Numba dispatch overhead.
"""
from __future__ import annotations

from functools import reduce

import numpy as np
from numpy import linalg
from scipy.sparse import diags, csc_array, coo_array, linalg as sla, issparse

from Solverz.num_api.sparse_ops import (
    CooToCsc,
    as_scalar,
    precompute_csc_map,
    csc_from_map,
    csr_matvec_np as csr_matvec,
    csc_matvec_np as csc_matvec,
)


def mutable_mat_fallback_extract(expr_value, rows, cols):
    """Fallback index extraction for a mutable-matrix Jacobian block."""
    if issparse(expr_value):
        return np.asarray(expr_value.tocsr()[rows, cols]).ravel()
    return np.asarray(expr_value)[rows, cols]


def sol_slice(*args):
    """Convert slice arguments to Python ints."""
    return slice(*[int(arg_[0]) if isinstance(arg_, np.ndarray) else arg_ for arg_ in args])


def Slice(*args):
    """Evaluate the slice index of IdxVar/IdxParam/IdxConst."""
    return sol_slice(*args)


def ix_(arg: np.ndarray):
    return arg.reshape(-1,)


def _sign(arg):
    return np.sign(arg)


def Heaviside(x):
    return np.where(x >= 0, 1.0, 0.0)


def switch(*args):
    flag = args[-1]
    flag_shape = args[-1].shape
    v_list = list(args[0:len(args) - 1])

    for i in range(len(v_list)):
        v = v_list[i]
        if isinstance(v, (int, float)):
            v_list[i] = v * np.ones(flag_shape)
        elif isinstance(v, np.ndarray):
            if v.shape[0] == 1:
                v_list[i] = v * np.ones(flag_shape)
    shapes = [v.shape[0] for v in v_list]
    if all(x.shape[0] == v_list[0].shape[0] for x in v_list):
        conditions = [flag == i for i in range(len(args) - 1)]
        choice_list = v_list
    else:
        raise ValueError(f"Length of Input array not consistent {shapes}")
    return np.select(conditions, choice_list, 0)


def Saturation(x, xmin, xmax):
    return np.minimum(xmax, np.maximum(xmin, x))


def In(x, xmin, xmax):
    return np.where((x >= xmin) & (x <= xmax), np.int32(1), np.int32(0))


def GreaterThan(x, y):
    x = np.asarray(x).reshape((-1,))
    return (x > y).astype(np.int32)


def LessThan(x, y):
    x = np.asarray(x).reshape((-1,))
    return (x < y).astype(np.int32)


def And(x, y):
    x = np.asarray(x).reshape((-1,))
    return x & y


def Or(x, y):
    x = np.asarray(x).reshape((-1,))
    return x | y


def Not(x):
    x = np.asarray(x).reshape((-1,))
    return np.ones_like(x) - x


def diag(x) -> np.ndarray:
    """Generate diagonal matrix of given vector X."""
    if not isinstance(x, np.ndarray):
        return diags(x.toarray().reshape(-1,), 0, format='csc')
    return np.diagflat(x)


def DT_conv(*args, method='conv') -> np.ndarray:
    """Perform the convolutions in DT computations."""
    if len(args) <= 2 and method == 'conv':
        x = args[0].reshape((1, -1))
        y = np.flip(args[1].reshape((-1, 1)), 0)
        return x @ y

    if len(args) > 2 or method == 'fft':
        k = args[0].shape[0]
        y = []
        m = 2 * (k - 1) + 1
        n = np.ceil(np.log2(k))
        for arg in args:
            arg = np.pad(arg, (0, int(np.maximum(m, n) - k)), constant_values=0)
            y += [np.fft.fft(arg)]
        return np.array(np.real(np.fft.ifft(reduce(lambda a, b: a * b, y))[k - 1]))


def linspace(start, end) -> np.ndarray:
    return np.arange(start, end, dtype=int)[:, np.newaxis]
