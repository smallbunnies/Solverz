"""Fixed-pattern union CSC sparse pencil assembly for ``W = alpha * M + beta * J``.

Provides:
- :class:`_UnionPattern` (aliased as :class:`UnionPattern`): canonical CSC union
  pattern of ``M`` and ``J`` with read-only shared ``indptr``/``indices`` and
  O(1) memory-identity recognition for repeated Jacobians.
- :func:`_assemble_w`: row-scaled ``diag(rscale) * (M - dtgamma * J)`` kernel
  preserving exact floating-point bit-parity with SciPy's operation chain
  (used by :class:`Solverz.integrator.linalg.IterationMatrix`).
- :func:`_assemble_pencil_real` and :func:`_assemble_pencil_complex`: unscaled
  real and complex pencil kernels for ``alpha * M + beta * J``.
- :class:`PencilCache`: reusable pencil assembler + factorizer sharing one
  canonical union pattern and one :class:`LinearSolverCache` across both real
  and complex shifted pencils (used by Radau IIA(5), SolDT Matrix Padé, and
  similar implicit integrators).
"""
from __future__ import annotations

import numpy as np
from numba import njit
from scipy.sparse import csc_array

from Solverz.solvers.linalg_backend import (
    LinearSolverCache,
    _fast_ro_match,
    _immutable_root,
    _same_readonly_buf,
)
from Solverz.solvers.laesolver import get_linsolver_backend, lu_decomposition, resolve_backend

__all__ = [
    "UnionPattern",
    "PencilCache",
    "_UnionPattern",
    "_InputPattern",
    "_same_memory",
    "_equal_pattern",
    "_keys",
    "_csc_float64",
    "_freeze_csc_indices",
    "_assemble_w",
    "_assemble_adams_bdf",
    "_assemble_pencil_real",
    "_assemble_pencil_complex",
]


@njit(cache=True, error_model='numpy')
def _assemble_w(m_slot, m_val, j_slot, j_val, dtgamma, indices, j_dup, j_sum, w, rscale):
    """Write the row-scaled ``M - dtgamma J`` into ``w`` and its row scaling
    into ``rscale``, on the union pattern, with the operations of the SciPy
    chain of ``IterationMatrix.build`` in their order.

    ``m_slot[k]`` and ``j_slot[k]`` are the positions in ``w`` of the
    ``k``-th stored entry of ``M`` and of ``J``, and ``indices[p]`` is the row
    of position ``p``. ``j_sum`` is scratch of the size of ``w`` when ``j_dup``
    is true. NumPy's error model makes ``1 / 0`` give ``inf``, as the chain
    does, where the Python model would raise ``ZeroDivisionError``.
    """
    nnz = w.shape[0]
    n = rscale.shape[0]
    for p in range(nnz):
        w[p] = 0.0
    for k in range(m_slot.shape[0]):
        w[m_slot[k]] += m_val[k]
    if j_dup:
        for p in range(nnz):
            j_sum[p] = 0.0
        for k in range(j_slot.shape[0]):
            j_sum[j_slot[k]] += dtgamma * j_val[k]
        for p in range(nnz):
            w[p] = w[p] - j_sum[p]
    else:
        for k in range(j_slot.shape[0]):
            p = j_slot[k]
            w[p] = w[p] - dtgamma * j_val[k]
    for r in range(n):
        rscale[r] = 0.0
    for p in range(nnz):
        a = abs(w[p])
        r = indices[p]
        if a > rscale[r] or a != a:
            rscale[r] = a
    for r in range(n):
        rscale[r] = 1.0 / rscale[r]
    for p in range(nnz):
        v = w[p]
        s = rscale[indices[p]]
        if v != 0.0 and s != 0.0:
            w[p] = v * s
        else:
            w[p] = 0.0


@njit(cache=True)
def _assemble_adams_bdf(m_slot, m_val, j_slot, j_val, h, l1, diff_eqn, indices, w, rscale):
    """Assemble row-scaled ``diag(rscale) (diag(row_scale_J) J - l1 M)`` for
    :func:`Solverz.solvers.daesolver.adams_bdf.AdamsBDF` on the union pattern."""
    nnz = w.shape[0]
    n = rscale.shape[0]
    for p in range(nnz):
        w[p] = 0.0
    for k in range(m_slot.shape[0]):
        w[m_slot[k]] -= l1 * m_val[k]
    for k in range(j_slot.shape[0]):
        p = j_slot[k]
        s_j = h if diff_eqn[indices[p]] else 1.0
        w[p] += s_j * j_val[k]
    for r in range(n):
        rscale[r] = 0.0
    for p in range(nnz):
        a = abs(w[p])
        r = indices[p]
        if a > rscale[r] or a != a:
            rscale[r] = a
    for r in range(n):
        rm = rscale[r]
        rscale[r] = 1.0 / (rm if (rm > 1e-30 or rm != rm) else 1e-30)
    for p in range(nnz):
        w[p] *= rscale[indices[p]]


@njit(cache=True)
def _assemble_pencil_real(m_slot, m_val, j_slot, j_val, alpha, beta, w):
    """Assemble ``alpha * M + beta * J`` into real float64 buffer ``w`` on the union pattern."""
    nnz = w.shape[0]
    for p in range(nnz):
        w[p] = 0.0
    for k in range(m_slot.shape[0]):
        w[m_slot[k]] += alpha * m_val[k]
    for k in range(j_slot.shape[0]):
        w[j_slot[k]] += beta * j_val[k]


@njit(cache=True)
def _assemble_pencil_complex(m_slot, m_val, j_slot, j_val, alpha, beta, w):
    """Assemble ``alpha * M + beta * J`` into complex128 buffer ``w`` on the union pattern."""
    nnz = w.shape[0]
    for p in range(nnz):
        w[p] = 0.0j
    for k in range(m_slot.shape[0]):
        w[m_slot[k]] += alpha * m_val[k]
    for k in range(j_slot.shape[0]):
        w[j_slot[k]] += beta * j_val[k]


_same_memory = _same_readonly_buf


def _equal_pattern(A, indptr, indices):
    """Whether the CSC matrix ``A`` has the pattern ``(indptr, indices)``, by value."""
    return (A.indptr.shape == indptr.shape and A.indices.shape == indices.shape
            and np.array_equal(A.indptr, indptr) and np.array_equal(A.indices, indices))


class _InputPattern:
    """The pattern of ``M`` or ``J`` for which the slots of a ``_UnionPattern``
    were computed.

    Read-only ``indptr`` and ``indices`` backed by immutable memory (such as
    every Jacobian of a rendered model) are recognized in O(1) by memory
    identity. Writeable arrays, views of writeable buffers, and distinct
    buffers are compared by value against private copies so an in-place index
    mutation cannot reuse stale assembly slots.
    """

    __slots__ = (
        'indptr', 'indices',
        '_indptr_owner', '_indices_owner',
        '_indptr_addr', '_indices_addr',
        'indptr_copy', 'indices_copy',
    )

    def __init__(self, A):
        self.indptr = self.indices = None
        self._indptr_owner = self._indices_owner = None
        self._indptr_addr = self._indices_addr = 0
        self.indptr_copy, self.indices_copy = A.indptr.copy(), A.indices.copy()
        self._cache_ro(A.indptr, A.indices)

    def _cache_ro(self, indptr, indices):
        if not indptr.flags.writeable and not indices.flags.writeable:
            ok_p, owner_p = _immutable_root(indptr)
            if ok_p:
                ok_i, owner_i = _immutable_root(indices)
                if ok_i:
                    self.indptr = indptr
                    self.indices = indices
                    self._indptr_owner = owner_p
                    self._indices_owner = owner_i
                    self._indptr_addr = indptr.ctypes.data
                    self._indices_addr = indices.ctypes.data

    def holds(self, A, equal_fn=None):
        ro_p = self.indptr
        if (ro_p is not None
                and _fast_ro_match(A.indptr, ro_p, self._indptr_owner, self._indptr_addr)
                and _fast_ro_match(A.indices, self.indices, self._indices_owner, self._indices_addr)):
            return True
        cmp = _equal_pattern if equal_fn is None else equal_fn
        if cmp(A, self.indptr_copy, self.indices_copy):
            self._cache_ro(A.indptr, A.indices)
            return True
        return False

    def forget(self):
        """Drop cached read-only references so the next matrix is compared by value."""
        self.indptr = self.indices = None
        self._indptr_owner = self._indices_owner = None
        self._indptr_addr = self._indices_addr = 0


def _keys(A, n):
    """``col * n + row`` of every stored entry of the CSC matrix ``A``, in storage order."""
    indptr = np.asarray(A.indptr, dtype=np.int64)
    col = np.repeat(np.arange(n, dtype=np.int64), np.diff(indptr))
    return col * n + np.asarray(A.indices[:indptr[-1]], dtype=np.int64)


class _UnionPattern:
    """The canonical CSC pattern of ``M + J`` and the position in it of every
    stored entry of ``M`` and of ``J``.

    The pattern holds every entry that ``M`` or ``J`` stores, so an entry
    that SciPy would drop as an exact zero stays as an explicit zero, and the
    pattern of ``W`` is that of the model rather than of its values. Its rows
    are sorted and unique, so ``W`` is canonical by construction. ``indices``
    and ``indptr`` are read-only, since every ``W`` of the pattern holds them.
    """

    __slots__ = ('indptr', 'indices', 'm', 'j', 'm_slot', 'j_slot', 'j_dup', 'j_sum')

    def __init__(self, M, J, n):
        m_key, j_key = _keys(M, n), _keys(J, n)
        key = np.concatenate((m_key, j_key))
        key.sort()
        first = np.ones(key.size, dtype=bool)
        first[1:] = key[1:] != key[:-1]
        key = key[first]
        idx = np.int32 if max(key.size, n) < np.iinfo(np.int32).max else np.int64
        self.indices = (key % n).astype(idx)
        self.indptr = np.zeros(n + 1, dtype=idx)
        self.indptr[1:] = np.cumsum(np.bincount(key // n, minlength=n))
        self.indices.flags.writeable = False
        self.indptr.flags.writeable = False
        self.m, self.j = _InputPattern(M), _InputPattern(J)
        self.m_slot = np.searchsorted(key, m_key)
        self.j_slot = np.searchsorted(key, j_key)
        j_sorted = np.sort(j_key)
        self.j_dup = bool(np.any(j_sorted[1:] == j_sorted[:-1]))
        self.j_sum = np.empty(key.size if self.j_dup else 0)


UnionPattern = _UnionPattern


def _csc_float64(A, n):
    """Whether ``A`` is a SciPy CSC matrix of float64 entries and shape ``(n, n)``."""
    return getattr(A, 'format', None) == 'csc' and A.shape == (n, n) and A.data.dtype == np.float64


def _freeze_csc_indices(A):
    """Return a CSC view of ``A`` whose ``indptr`` and ``indices`` are
    contiguous read-only int32 arrays backed by immutable memory (leaving
    ``A`` itself untouched), so :class:`_InputPattern` and
    :meth:`KLUSymbolic.matches` can use their O(1) memory-identity fast path.

    Returns ``A`` unchanged if it is not CSC, already holds immutable read-only
    int32 indices, or its dimensions exceed int32.
    """
    if getattr(A, 'format', None) != 'csc':
        return A
    if max(A.shape[0], A.shape[1], A.nnz) >= np.iinfo(np.int32).max:
        return A
    indptr, indices = A.indptr, A.indices
    if (not indptr.flags.writeable and not indices.flags.writeable
            and indptr.dtype == np.int32 and indices.dtype == np.int32
            and _immutable_root(indptr)[0] and _immutable_root(indices)[0]):
        return A
    indptr_ro = np.array(indptr, dtype=np.int32, copy=True, order='C')
    indices_ro = np.array(indices, dtype=np.int32, copy=True, order='C')
    indptr_ro.flags.writeable = False
    indices_ro.flags.writeable = False
    out = csc_array((A.data, indices_ro, indptr_ro), shape=A.shape)
    out.has_canonical_format = bool(getattr(A, 'has_canonical_format', False))
    return out


class PencilCache:
    """Cached union-pattern assembler and factorizer for ``W = alpha * M + beta * J``.

    Both real and complex shifted pencils built from the same ``(M, J)``
    patterns share one canonical CSC :class:`UnionPattern` and one
    :class:`LinearSolverCache`:
    1. Per-step pencil assembly skips SciPy sparse addition and canonicalization.
    2. Real and complex factorizations share a single pattern fingerprint,
       symbolic analysis (e.g. KLU real/complex symbolic, SuperLU column
       ordering, or static CSC-to-CSR gather map), and guarded in-place
       refactorization where supported by the backend.
    3. Every assembled ``W`` owns a fresh ``data`` buffer so multiple live
       factorizations (e.g., Radau's real + complex stages or Padé's multiple
       poles) never overwrite each other.
    """

    __slots__ = (
        'backend',
        'cache',
        '_pattern',
        '_use_refactor',
        '_last_alpha_real',
        '_last_alpha_complex',
    )

    def __init__(
        self,
        backend=None,
        cache: LinearSolverCache = None,
        *,
        use_refactor: bool = None,
        refactor_min_n: int = None,
        rcond_tol: float = None,
        rgrowth_tol: float = None,
        rcond_check_every: int = None,
        rgrowth_check_every: int = None,
    ):
        self.backend = backend
        guard_kwargs = {
            name: val for name, val in (
                ('refactor_min_n', refactor_min_n),
                ('rcond_tol', rcond_tol),
                ('rgrowth_tol', rgrowth_tol),
                ('rcond_check_every', rcond_check_every),
                ('rgrowth_check_every', rgrowth_check_every),
            ) if val is not None
        }
        if cache is None:
            # PencilCache tracks >5x alpha ratio jumps and passes force_check=True
            # on rejections/jumps while keeping rcond_check_every=1, so periodic
            # O(nnz) rgrowth checks every 5 refactors avoid redundant scans.
            guard_kwargs.setdefault('rgrowth_check_every', 5)
            if backend is not None:
                be = get_linsolver_backend(resolve_backend(backend))
                self.cache = be.create_cache(use_refactor=None, **guard_kwargs)
            else:
                self.cache = LinearSolverCache(use_refactor=None, **guard_kwargs)
        else:
            if guard_kwargs:
                raise ValueError(
                    f"cannot pass LinearSolverCache guard arguments {sorted(guard_kwargs)} together with an external "
                    f"cache; configure them on the cache instance instead"
                )
            self.cache = cache
        self._use_refactor = None if use_refactor is None else bool(use_refactor)
        self._pattern = None
        self._last_alpha_real = None
        self._last_alpha_complex = None

    @property
    def use_refactor(self) -> bool:
        return self.cache.use_refactor if self._use_refactor is None else self._use_refactor

    @use_refactor.setter
    def use_refactor(self, value: bool | None) -> None:
        self._use_refactor = None if value is None else bool(value)

    @property
    def stats(self):
        return self.cache.stats

    def reset(self):
        """Drop pooled numeric handles, value-dependent cached orderings, and
        force pattern re-check by value."""
        self.cache.reset(keep_unmatched_symbolic=True)
        self._last_alpha_real = None
        self._last_alpha_complex = None
        if self._pattern is not None:
            self._pattern.m.forget()
            self._pattern.j.forget()

    def _get_pattern(self, M, J):
        if not hasattr(M, 'shape') or len(M.shape) != 2 or M.shape[0] != M.shape[1]:
            return None
        n = M.shape[0]
        if not (_csc_float64(M, n) and _csc_float64(J, n)):
            return None
        pat = self._pattern
        if pat is None or not (pat.m.holds(M) and pat.j.holds(J)):
            pat = self._pattern = _UnionPattern(M, J, n)
        if M.data.shape[0] < pat.m_slot.shape[0] or J.data.shape[0] < pat.j_slot.shape[0]:
            raise ValueError("the data of M or J holds fewer entries than its pattern")
        return pat

    def build_real(self, M, J, alpha: float = 1.0, beta: float = 1.0):
        """Assemble real ``W = alpha * M + beta * J``."""
        pat = self._get_pattern(M, J)
        if pat is not None:
            n = M.shape[0]
            w = np.empty(pat.indices.shape[0], dtype=np.float64)
            _assemble_pencil_real(pat.m_slot, M.data, pat.j_slot, J.data,
                                  float(alpha), float(beta), w)
            W = csc_array((w, pat.indices, pat.indptr), shape=(n, n))
            W.has_canonical_format = True
            return W
        W = float(alpha) * M + float(beta) * J
        return W.tocsc() if hasattr(W, 'tocsc') else W

    def build_complex(self, M, J, alpha: complex = 1.0, beta: complex = 1.0):
        """Assemble complex128 ``W = alpha * M + beta * J``."""
        pat = self._get_pattern(M, J)
        if pat is not None:
            n = M.shape[0]
            w = np.empty(pat.indices.shape[0], dtype=np.complex128)
            _assemble_pencil_complex(pat.m_slot, M.data, pat.j_slot, J.data,
                                     complex(alpha), complex(beta), w)
            W = csc_array((w, pat.indices, pat.indptr), shape=(n, n))
            W.has_canonical_format = True
            return W
        Mc = M.astype(np.complex128) if hasattr(M, 'astype') else np.asarray(M, dtype=np.complex128)
        Jc = J.astype(np.complex128) if hasattr(J, 'astype') else np.asarray(J, dtype=np.complex128)
        W = complex(alpha) * Mc + complex(beta) * Jc
        return W.tocsc() if hasattr(W, 'tocsc') else W

    def factor_real(self, M, J, alpha: float = 1.0, beta: float = 1.0, *, force_check: bool = False):
        """Assemble and factorize real ``W = alpha * M + beta * J``."""
        a = float(alpha)
        prev = self._last_alpha_real
        ratio_jump = False
        if prev is not None:
            ap = abs(prev)
            aa = abs(a)
            ratio_jump = (ap == 0.0 and aa != 0.0) or (ap > 0.0 and (aa / ap > 5.0 or aa / ap < 0.2))
        self._last_alpha_real = a
        W = self.build_real(M, J, alpha=a, beta=beta)
        return lu_decomposition(
            W, backend=self.backend, cache=self.cache,
            use_refactor=self._use_refactor, force_check=(force_check or ratio_jump),
        )

    def factor_complex(self, M, J, alpha: complex = 1.0, beta: complex = 1.0, *, force_check: bool = False):
        """Assemble and factorize complex128 ``W = alpha * M + beta * J``."""
        a = complex(alpha)
        prev = self._last_alpha_complex
        ratio_jump = False
        if prev is not None:
            ap = abs(prev)
            aa = abs(a)
            ratio_jump = (ap == 0.0 and aa != 0.0) or (ap > 0.0 and (aa / ap > 5.0 or aa / ap < 0.2))
        self._last_alpha_complex = a
        W = self.build_complex(M, J, alpha=a, beta=beta)
        return lu_decomposition(
            W, backend=self.backend, cache=self.cache,
            use_refactor=self._use_refactor, force_check=(force_check or ratio_jump),
        )
