"""The numerical equation objects the solvers integrate.

Their residual ``F`` always accepts an ``out`` keyword, the array the
residual is written into: the in-place form of SciML's ``f!(du, u, p, t)``
in NumPy's ``out=`` spelling. A solver that owns its work arrays therefore
allocates nothing per residual evaluation, and a caller that passes no
``out`` receives a fresh array, so two residuals are never the same object.
The functions of ``made_numerical`` and of a rendered module accept ``out``
themselves; any other callable, such as a user's lambda or a module rendered
by an older Solverz, is given the keyword here by copying.
"""
import functools
import inspect
from typing import Callable, Dict, Optional, Tuple

import numpy as np
from scipy.sparse import issparse


def _resolve_j_data(J: Callable, J_data: Optional[Callable]) -> Callable:
    """Return a callable returning the flat 1-D COO Jacobian data array.

    Prefers an explicit ``J_data`` callable or the ``_solverz_j_data`` fast
    path attached by Solverz's module and inline builders (which skips CSC
    assembly and returns a fresh float64 vector aligned with ``jac_pattern``).
    Falls back to calling ``J(*args).tocoo().data`` for hand-built sparse
    models.
    """
    fn = J_data if J_data is not None else getattr(J, '_solverz_j_data', None)
    if fn is not None:
        return fn

    def _fallback_j_data(*args):
        mat = J(*args)
        if issparse(mat):
            return np.asarray(mat.tocoo().data, dtype=float)
        raise NotImplementedError(
            "J_data requires a sparse Jacobian or a Solverz-generated J_data callable"
        )

    return _fallback_j_data


def _resolve_jac_pattern(J: Callable, jac_pattern) -> Optional[Tuple[np.ndarray, np.ndarray, Tuple[int, int]]]:
    return jac_pattern if jac_pattern is not None else getattr(J, '_solverz_jac_pattern', None)


def _accepts_out(F: Callable) -> bool:
    """Whether ``F`` takes the residual array as a parameter named ``out``.

    A ``**kwargs`` catch-all does not count: it would accept the keyword and
    silently ignore it.
    """
    try:
        params = inspect.signature(getattr(F, 'py_func', F)).parameters
    except (TypeError, ValueError):
        return False
    return 'out' in params


def _with_out(F: Callable) -> Callable:
    """``F`` itself when it accepts ``out``; otherwise a wrapper that copies
    the out-of-place result into ``out`` when one is given."""
    if _accepts_out(F):
        return F

    @functools.wraps(F)
    def F_(*args, out=None):
        r = F(*args)
        if out is None:
            return r
        out[...] = r
        return out

    return F_


class nAE:

    def __init__(self,
                 F: Callable,
                 J: Callable,
                 p: Dict,
                 *,
                 J_data: Optional[Callable] = None,
                 jac_pattern=None):
        self.F = _with_out(F)
        self.J = J
        self.p = p
        self.J_data = _resolve_j_data(J, J_data)
        self.jac_pattern = _resolve_jac_pattern(J, jac_pattern)


class nFDAE:

    def __init__(self,
                 F: callable,
                 J: callable,
                 p: dict,
                 nstep: int = 0,
                 *,
                 J_data: Optional[Callable] = None,
                 jac_pattern=None):
        self.F = _with_out(F)
        self.J = J
        self.p = p
        self.nstep = nstep
        self.J_data = _resolve_j_data(J, J_data)
        self.jac_pattern = _resolve_jac_pattern(J, jac_pattern)


class nDAE:

    def __init__(self,
                 M,
                 F: Callable,
                 J: Callable,
                 p: Dict,
                 *,
                 J_data: Optional[Callable] = None,
                 jac_pattern=None):
        self.M = M
        self.F = _with_out(F)
        self.J = J
        self.p = p
        self.J_data = _resolve_j_data(J, J_data)
        self.jac_pattern = _resolve_jac_pattern(J, jac_pattern)
