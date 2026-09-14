"""The kernels of ``test_kernel_eqn.py``: module-level ``@njit`` functions,
which the module backend imports by name and the inline backend calls
from Python.

The two-row model of the tests, ``n`` entries each::

    f = k*x*y - 1
    g = x**2 + k*y - 1

``F_two`` evaluates both rows into one array, ``f`` first, in the operation
order the symbolic build prints, ``k*y`` shared by the two rows, so that
the two agree to the bit; ``J_two`` the four diagonal blocks, ``df/dx``,
``df/dy``, ``dg/dx``, ``dg/dy``, each in the order of the entries.
``J_two_reversed`` holds ``dg/dx`` reversed, for a block declared in
another order than the module stores. ``J_gy`` is the block ``dg/dy = k``
alone, a kernel that reads a parameter only.
"""
import numpy as np
from numba import njit


@njit(cache=True)
def F_two(x, y, k):
    s = k * y
    return np.concatenate((s * x - 1.0, s + x ** 2 - 1.0))


@njit(cache=True)
def J_two(x, y, k):
    return np.concatenate((k * y, k * x, 2.0 * x, k))


@njit(cache=True)
def J_two_reversed(x, y, k):
    return np.concatenate((k * y, k * x, (2.0 * x)[::-1], k))


@njit(cache=True)
def J_gy(k):
    return k


@njit(cache=True)
def F_forced(x, u):
    return x - u


@njit(cache=True)
def J_forced(x, u):
    return np.ones_like(x)


@njit(cache=True)
def F_sum(z, x):
    """One row: ``z - (x[0] + x[1] + x[2])``, a block with three entries in one row."""
    return z - (x[0] + x[1] + x[2])


@njit(cache=True)
def J_sum(z, x):
    """``d/dz`` then ``d/dx`` of ``F_sum``: ``[1, -1, -1, -1]``."""
    out = np.empty(4)
    out[0] = 1.0
    out[1:] = -1.0
    return out


def plain_F_two(x, y, k):
    """The residual as a plain Python function, for the interpreted module."""
    s = k * y
    return np.concatenate((s * x - 1.0, s + x ** 2 - 1.0))


def plain_first(x, a):
    """``x`` itself, whatever ``a`` is: a plain kernel that declares an
    argument it does not read, for the generate-time check of what the
    wrappers pass on."""
    return np.array(x, dtype=float)


def x(x, y, k):
    """A kernel named like a variable of the model."""
    return x


def SolCF(x):
    """A kernel named like a num_api namespace of the generated module."""
    return x


def k_trigger_func(x):
    """A kernel named like the trigger function of a parameter ``k``."""
    return x


@njit(cache=True)
def J_two_short(x, y, k):
    """``J_two`` without its last block: 9 values for 12 declared."""
    return np.concatenate((k * y, k * x, 2.0 * x))


@njit(cache=True)
def F_segment(x, k):
    return k * x ** 2 - 1.0


@njit(cache=True)
def J_segment(x, k):
    return 2.0 * k * x
