import contextvars
import functools
import os
import sys
from typing import Union

import numpy as np
from scipy.sparse import csc_array, csc_matrix, csr_array, csr_matrix, linalg as sla

# from scikits import umfpack
# umfpack is slow compared with superlu on Apple M4 with MACOS 15.6.1, scikits-umfpack 0.4.2, and suite-sparse 7.10.3.
# Also, it was found that umfpack was not accurate enough, causing non-convergence issues.
#
# Sparse direct linear solvers plug into a lightweight backend registry
# (Solverz.solvers.linalg_backend). KLU (SuiteSparse) is the default backend
# when libklu is installed; SuperLU is the always-available fallback. Custom
# CPU/GPU backends can be registered at runtime via register_linsolver() and
# share a backend-agnostic LinearSolverCache (aliased as KLUCache).

from Solverz.solvers.linalg_backend import (  # noqa: F401
    CSCPattern,
    CscToCsrMap,
    InPlaceLinearFactor,
    LinearFactor,
    LinearSolverBackend,
    LinearSolverCache,
    LinearSolverCacheStats,
    RowMatching,
    _BACKENDS,
    available_linsolvers,
    compute_row_matching,
    ensure_linsolvers_discovered,
    get_linsolver_backend,
    prepare_matrix,
    register_linsolver,
    unregister_linsolver,
)
from Solverz.solvers.klu_backend import (  # noqa: F401
    KLU_AVAILABLE,
    KLU_Z_AVAILABLE,
    KLUBackend,
    KLUCache,
    KLUCacheStats,
    _KLU_BACKEND,
    _KLU_CTYPES_BACKEND,
    klu_decomposition,
    klu_z_decomposition,
)

splu = sla.splu

_FALLBACK_ERRORS = (NotImplementedError, OverflowError, RuntimeError)

# --------------------------------------------------------------------------- #
# Global linear-solver selection.
#
# The backend is read from a ContextVar so it can be set once for a whole script
# (set_linsolver), scoped to a block (the ``linsolver`` context manager), or
# overridden per-solve via Opt(linsolver=...). The default is 'klu', overridable
# at import via the SOLVERZ_LINSOLVER environment variable. Resolution always
# degrades through 'klu' -> 'superlu' when the requested backend is unavailable,
# so the default is safe on any machine. The ContextVar keeps selection thread-
# and async-safe and correctly scoped for nested solves.
# --------------------------------------------------------------------------- #
_LINSOLVER = contextvars.ContextVar(
    'solverz_linsolver',
    default=os.environ.get('SOLVERZ_LINSOLVER', 'klu').strip().lower())


def _check_name(name):
    ensure_linsolvers_discovered()
    if type(name) is str and name in _BACKENDS:
        return name
    key = str(name).strip().lower()
    if key not in _BACKENDS:
        raise ValueError(f"linsolver must be one of {tuple(_BACKENDS)}, got {name!r}")
    return key


def set_linsolver(name):
    """Set the default linear-solver backend for the rest of the script."""
    _LINSOLVER.set(_check_name(name))


def get_linsolver():
    """Return the currently selected backend name."""
    return _LINSOLVER.get()


class linsolver:
    """Context manager scoping the linear-solver backend for a block::

        with linsolver('superlu'):
            sol = Rodas(mdl, tspan, y0)
    """

    def __init__(self, name):
        self.name = _check_name(name)
        self._token = None

    def __enter__(self):
        self._token = _LINSOLVER.set(self.name)
        return self

    def __exit__(self, *exc):
        _LINSOLVER.reset(self._token)
        return False


def _same_backend(a, b) -> bool:
    if a is b:
        return True
    return isinstance(a, KLUBackend) and isinstance(b, KLUBackend)


def resolve_backend(backend=None):
    """Resolve an explicit backend (or None -> the global selection) to the
    effective available backend, degrading along
    ``requested -> 'klu' -> 'klu_ctypes' -> 'superlu'``."""
    req = _check_name(backend if backend is not None else _LINSOLVER.get())
    be = _BACKENDS[req]
    if be.is_available():
        return req
    for cand in ('klu', 'klu_ctypes'):
        if cand == req:
            continue
        cand_be = _BACKENDS.get(cand)
        if cand_be is None or _same_backend(cand_be, be):
            continue
        if cand_be.is_available():
            return cand
    return 'superlu'


def model_cache(obj) -> LinearSolverCache:
    """Return a :class:`LinearSolverCache` attached to ``obj`` (a model/solver
    object), creating it on first use.

    Stored on ``obj._klu_cache`` for backward compatibility. Lets a solver reuse
    backend-specific symbolic analyses, pooled numeric handles, SuperLU column
    orderings, and static CSC-to-CSR gather maps across factorizations of a
    fixed sparsity pattern with a single ``cache=model_cache(dae)`` at the
    factorization site.
    """
    c = getattr(obj, '_klu_cache', None)
    if c is None:
        c = LinearSolverCache()
        try:
            obj._klu_cache = c
        except (AttributeError, TypeError):
            pass
    return c


def _fallback_names(req: str):
    if req == 'superlu':
        return ()
    if req == 'klu_ctypes':
        return ('superlu',)
    if req == 'klu':
        return ('klu_ctypes', 'superlu')
    return ('klu', 'klu_ctypes', 'superlu')


def _factor_fallback(A, req: str, is_complex: bool, cache, use_refactor, force_check: bool):
    tried = []
    req_be = _BACKENDS.get(req)
    if req_be is not None:
        tried.append(req_be)
    names = _fallback_names(req)
    for name in names:
        be = _BACKENDS.get(name)
        if be is None or any(_same_backend(be, prev) for prev in tried):
            continue
        tried.append(be)
        if not be.is_available():
            continue
        if is_complex and not be.supports_complex:
            continue
        if name == 'superlu':
            return be.factor(A, cache=cache, use_refactor=use_refactor, force_check=force_check)
        try:
            return be.factor(A, cache=cache, use_refactor=use_refactor, force_check=force_check)
        except _FALLBACK_ERRORS:
            continue
    return _BACKENDS['superlu'].factor(A, cache=cache, use_refactor=use_refactor, force_check=force_check)


def _solve_fallback(A, b, req: str, is_complex: bool, cache, use_refactor, force_check: bool):
    tried = []
    req_be = _BACKENDS.get(req)
    if req_be is not None:
        tried.append(req_be)
    names = _fallback_names(req)
    for name in names:
        be = _BACKENDS.get(name)
        if be is None or any(_same_backend(be, prev) for prev in tried):
            continue
        tried.append(be)
        if not be.is_available():
            continue
        if is_complex and not be.supports_complex:
            continue
        be_solve = getattr(be, 'solve', None)
        if name == 'superlu':
            if be_solve is not None:
                return be_solve(A, b, cache=cache, use_refactor=use_refactor, force_check=force_check)
            return be.factor(A, cache=cache, use_refactor=use_refactor, force_check=force_check).solve(b)
        try:
            if be_solve is not None:
                return be_solve(A, b, cache=cache, use_refactor=use_refactor, force_check=force_check)
            return be.factor(A, cache=cache, use_refactor=use_refactor, force_check=force_check).solve(b)
        except _FALLBACK_ERRORS:
            continue
    be = _BACKENDS['superlu']
    be_solve = getattr(be, 'solve', None)
    if be_solve is not None:
        return be_solve(A, b, cache=cache, use_refactor=use_refactor, force_check=force_check)
    return be.factor(A, cache=cache, use_refactor=use_refactor, force_check=force_check).solve(b)


def solve(A, b, backend=None, cache=None, *, use_refactor=None, force_check: bool = False):
    """Single linear solve. ``cache`` (a :class:`LinearSolverCache`) reuses
    symbolic analyses, pooled numeric handles, column orderings, and static
    format maps across calls of the same sparsity pattern."""
    if isinstance(A, (csc_array, csc_matrix, csr_array, csr_matrix)):
        a_complex = A.data.dtype.kind == 'c'
        b_complex = (b.dtype.kind == 'c') if type(b) is np.ndarray else np.iscomplexobj(b)
        if b_complex and not a_complex:
            return sla.spsolve(A, b)
        ensure_linsolvers_discovered()
        req = _LINSOLVER.get() if backend is None else _check_name(backend)
        be = _BACKENDS.get(req)
        if be is None:
            req = _check_name(req)
            be = _BACKENDS[req]
        if be.is_available() and (not a_complex or be.supports_complex):
            be_solve = getattr(be, 'solve', None)
            if req == 'superlu':
                if be_solve is not None:
                    return be_solve(A, b, cache=cache, use_refactor=use_refactor, force_check=force_check)
                return be.factor(A, cache=cache, use_refactor=use_refactor, force_check=force_check).solve(b)
            try:
                if be_solve is not None:
                    return be_solve(A, b, cache=cache, use_refactor=use_refactor, force_check=force_check)
                return be.factor(A, cache=cache, use_refactor=use_refactor, force_check=force_check).solve(b)
            except _FALLBACK_ERRORS:
                pass
        return _solve_fallback(A, b, req, a_complex, cache, use_refactor, force_check)
    else:
        return np.linalg.solve(A, b)


def lu_decomposition(A: Union[np.ndarray, csc_array, csc_matrix],
                     backend: str = None,
                     cache: LinearSolverCache = None,
                     *,
                     use_refactor: bool = None,
                     force_check: bool = False) -> LinearFactor:
    """Factorize ``A`` and return a :class:`LinearFactor` exposing ``.solve(b)``
    (and optionally ``.solve_into(b, out)``).

    backend : str, optional
        Name of any registered linear-solver backend (``'klu'``,
        ``'klu_ctypes'``, ``'superlu'``, or a backend registered via
        :func:`register_linsolver` / ``solverz.linsolver_backend`` entry
        points). ``None`` defers to the global selection
        (:func:`set_linsolver` / :class:`linsolver`). Unavailable backends or
        factorization failures raising ``(NotImplementedError, OverflowError,
        RuntimeError)`` degrade gracefully along
        ``requested -> 'klu' -> 'klu_ctypes' -> 'superlu'``.
    cache : LinearSolverCache, optional
        Persistent per-model/solver cache holding reusable symbolic analyses,
        numeric handle pools, SuperLU column orderings, and static format maps.
    use_refactor : bool, optional
        Per-call override for in-place refactorization; ``None`` defers to
        ``cache.use_refactor``.
    force_check : bool, default False
        When ``True``, forces conditioning and pivot-growth validation on
        this refactorization even when periodic check intervals are ``> 1``.
    """
    if isinstance(A, np.ndarray):
        return dense_decomposition(A)
    ensure_linsolvers_discovered()
    req = _LINSOLVER.get() if backend is None else _check_name(backend)
    be = _BACKENDS.get(req)
    if be is None:
        req = _check_name(req)
        be = _BACKENDS[req]
    is_complex = A.data.dtype.kind == 'c'
    if be.is_available() and (not is_complex or be.supports_complex):
        if req == 'superlu':
            return be.factor(A, cache=cache, use_refactor=use_refactor, force_check=force_check)
        try:
            return be.factor(A, cache=cache, use_refactor=use_refactor, force_check=force_check)
        except _FALLBACK_ERRORS:
            pass
    return _factor_fallback(A, req, is_complex, cache, use_refactor, force_check)


class dense_decomposition:
    def __init__(self,
                 A: np.ndarray):
        self.A = A

    def solve(self, b):
        return solve(self.A, b)


class SuperLUOrdering:
    """The column ordering of a SuperLU factorization, kept so that the next
    factorization of the same sparsity pattern skips COLAMD (issue #182).

    Composes :class:`CSCPattern` for O(1) read-only buffer recognition and
    value-equality fallback on writeable index buffers.

    SciPy's factors satisfy ``Pr A Pc = L U`` with ``Pc[j, perm_c[j]] = 1``,
    so ``A Pc = A[:, argsort(perm_c)]``; indexing with ``perm_c`` itself
    scrambles the columns and the fill explodes. Once the ordering is known,
    :class:`sp_decomposition` factorizes ``A Pc`` with ``permc_spec='NATURAL'``.
    """

    __slots__ = ("pattern", "shape", "indptr", "indices", "perm_c", "gather", "indptr_q", "indices_q")

    def __init__(self, A, perm_c, pattern: CSCPattern = None):
        if pattern is None or not pattern.matches_matrix(A):
            pattern = CSCPattern.from_csc(A)
        self.pattern = pattern
        n = pattern.shape[1]
        self.shape = pattern.shape
        self.indptr = pattern.indptr
        self.indices = pattern.indices
        self.perm_c = np.asarray(perm_c, dtype=np.intp)
        q = np.argsort(self.perm_c)
        counts = np.diff(self.indptr)[q]
        self.indptr_q = np.zeros(n + 1, dtype=np.intc)
        np.cumsum(counts, out=self.indptr_q[1:])
        # Column j of A Pc is column q[j] of A, the slice indptr[q[j]]:indptr[q[j] + 1].
        self.gather = (np.repeat(np.asarray(self.indptr[q], dtype=np.intp) - self.indptr_q[:-1], counts)
                       + np.arange(int(self.indptr_q[-1]), dtype=np.intp))
        self.indices_q = np.ascontiguousarray(self.indices[self.gather], dtype=np.intc)

    def matches(self, A):
        """Whether the canonical CSC matrix ``A`` has the pattern of this ordering."""
        indptr = A.indptr
        nnz = int(indptr[-1]) if indptr.size else 0
        return self.pattern.matches(A.shape, nnz, indptr, A.indices)

    def permute(self, A):
        """``A Pc`` for a canonical ``A`` of this pattern."""
        Aq = csc_array((A.data[self.gather], self.indices_q, self.indptr_q), shape=self.shape)
        Aq.has_canonical_format = True      # the columns of a canonical matrix, reordered
        return Aq


class sp_decomposition:
    """SuperLU factorization behind the :class:`LinearFactor` interface.

    ``L``, ``U`` and ``nnz`` are read from the SuperLU object on first
    access and kept, since each of ``L`` and ``U`` builds a scipy sparse
    matrix from the factor, a copy of the factor's size that most callers
    never read (issue #159); ``perm_r`` and ``perm_c`` are cheap and eager.

    With a ``cache``, the first factorization of a pattern stores its column
    ordering in ``cache.superlu`` (``cache.get_state('superlu')``), and every
    later factorization of that pattern factorizes ``A Pc`` with SuperLU's
    ordering switched off, see :class:`SuperLUOrdering` (issue #182).
    """

    def __init__(self,
                 A: Union[(csc_array, csc_matrix)],
                 cache: LinearSolverCache = None):
        ordering = None
        if cache is not None:
            if getattr(A, 'format', None) != 'csc':
                A = A.tocsc()
            if not A.has_canonical_format:
                A.sum_duplicates()  # as splu does, so that the pattern compares canonically
            ordering = cache.superlu
            if ordering is not None and not ordering.matches(A):
                ordering = None
        if ordering is None:
            self.splu = splu(A)
            self.perm_c = self.splu.perm_c
            self._perm_c = None
            if cache is not None:
                pat = cache._pattern
                if pat is None or not pat.matches_matrix(A):
                    pat = CSCPattern.from_csc(A)
                    cache._pattern = pat
                    cache._matching = None
                cache.superlu = SuperLUOrdering(A, self.perm_c, pattern=pat)
        else:
            self.splu = splu(ordering.permute(A), permc_spec='NATURAL')
            # Column i of A is column perm_c[i] of A Pc, which SuperLU puts at
            # its own perm_c; with the ordering off that is the identity.
            self.perm_c = self.splu.perm_c[ordering.perm_c]
            self._perm_c = ordering.perm_c
        self.perm_r = self.splu.perm_r

    @functools.cached_property
    def L(self):
        return self.splu.L

    @functools.cached_property
    def U(self):
        return self.splu.U

    @functools.cached_property
    def nnz(self):
        return self.splu.nnz

    def solve(self, b):
        z = self.splu.solve(b)
        # (A Pc) z = b gives x = Pc z, that is x[i] = z[perm_c[i]].
        return z if self._perm_c is None else z[self._perm_c]


class SuperLUBackend:
    """SciPy SuperLU sparse-LU backend implementing :class:`LinearSolverBackend`."""

    name = "superlu"
    supports_complex = True
    supports_refactor = False
    preferred_format = "csc"

    def is_available(self) -> bool:
        return True

    def create_cache(self, **opts) -> LinearSolverCache:
        return LinearSolverCache(**opts)

    def factor(
        self,
        A,
        cache: LinearSolverCache = None,
        *,
        use_refactor=None,
        force_check: bool = False,
    ) -> sp_decomposition:
        return sp_decomposition(A, cache=cache)

    def solve(
        self,
        A,
        b,
        cache: LinearSolverCache = None,
        *,
        use_refactor=None,
        force_check: bool = False,
    ):
        if cache is not None:
            return sp_decomposition(A, cache=cache).solve(b)
        return sla.spsolve(A, b)


_SUPERLU_BACKEND = SuperLUBackend()
register_linsolver(_SUPERLU_BACKEND, overwrite=True)

# Allow monkeypatching laesolver.KLU_AVAILABLE / laesolver.KLU_Z_AVAILABLE in tests
# to continue taking effect on the registered KLU backends without extra lookups.
_KLU_BACKEND._lae_mod = sys.modules[__name__]
_KLU_CTYPES_BACKEND._lae_mod = sys.modules[__name__]
