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
  canonical union pattern and one :class:`KLUCache` across both real and complex
  shifted pencils (used by Radau IIA(5), SolDT Matrix Padé, and similar implicit
  integrators).
"""
from __future__ import annotations

import numpy as np
from numba import njit
from scipy.sparse import csc_array

from Solverz.solvers.klu_backend import KLUCache
from Solverz.solvers.laesolver import lu_decomposition

__all__ = [
    "UnionPattern",
    "PencilCache",
    "_UnionPattern",
    "_InputPattern",
    "_same_memory",
    "_equal_pattern",
    "_keys",
    "_csc_float64",
    "_assemble_w",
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


def _same_memory(a, ref):
    """Whether the array ``a`` is ``ref``, or a contiguous view of exactly the
    memory of ``ref``.

    SciPy builds every ``csc_array`` with ``indices[:nnz]``, a new view of the
    array it is given, so the ``indices`` of two Jacobians of a rendered
    model are two views of one array, not one object. A view whose bytes
    cover the whole of the array that owns the memory starts at its first
    byte. ``ref`` is kept alive by the caller, so the owner cannot be freed
    and its memory handed to another array.
    """
    if a is ref:
        return True
    if ref is None:
        return False
    owner = a if a.base is None else a.base
    ref_owner = ref if ref.base is None else ref.base
    return (owner is ref_owner and type(owner) is np.ndarray and owner.base is None
            and a.dtype == ref.dtype and a.shape == ref.shape
            and a.flags.c_contiguous and ref.flags.c_contiguous and a.nbytes == owner.nbytes)


def _equal_pattern(A, indptr, indices):
    """Whether the CSC matrix ``A`` has the pattern ``(indptr, indices)``, by value."""
    return (A.indptr.shape == indptr.shape and A.indices.shape == indices.shape
            and np.array_equal(A.indptr, indptr) and np.array_equal(A.indices, indices))


class _InputPattern:
    """The pattern of ``M`` or ``J`` for which the slots of a ``_UnionPattern``
    were computed.

    ``indptr`` and ``indices`` are the caller's arrays, kept to recognize the
    next matrix by its memory, which costs no pass over the pattern. A matrix
    with other arrays is compared by value with the private copies, since
    each Jacobian of an inline model, for one, comes with new arrays of the
    same pattern; it then becomes the matrix recognized by memory.
    """

    __slots__ = ('indptr', 'indices', 'indptr_copy', 'indices_copy')

    def __init__(self, A):
        self.indptr, self.indices = A.indptr, A.indices
        self.indptr_copy, self.indices_copy = A.indptr.copy(), A.indices.copy()

    def holds(self, A, equal_fn=None):
        if _same_memory(A.indptr, self.indptr) and _same_memory(A.indices, self.indices):
            return True
        cmp = _equal_pattern if equal_fn is None else equal_fn
        if cmp(A, self.indptr_copy, self.indices_copy):
            self.indptr, self.indices = A.indptr, A.indices
            return True
        return False

    def forget(self):
        """Compare the next matrix by value, after its arrays may have been changed in place."""
        self.indptr = self.indices = None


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


class PencilCache:
    """Cached union-pattern assembler and factorizer for ``W = alpha * M + beta * J``.

    Both real and complex shifted pencils built from the same ``(M, J)``
    patterns share one canonical CSC :class:`UnionPattern` and one
    :class:`KLUCache`:
    1. Per-step pencil assembly skips SciPy sparse addition and canonicalization.
    2. Real KLU and complex KLU (``klu_z_decomposition``) share a single cached
       ``KLUSymbolic`` ordering, and SuperLU shares a single ``SuperLUOrdering``.
    3. Every assembled ``W`` owns a fresh ``data`` buffer so multiple live
       factorizations (e.g., Radau's real + complex stages or Padé's multiple
       poles) never overwrite each other.
    """

    __slots__ = ('backend', 'cache', '_pattern')

    def __init__(self, backend=None, cache: KLUCache = None):
        self.backend = backend
        self.cache = cache if cache is not None else KLUCache()
        self._pattern = None

    def reset(self):
        """Drop value-dependent cached orderings and force pattern re-check by value."""
        self.cache.superlu = None
        sym = self.cache.symbolic
        if sym is not None and sym.perm is not None:
            self.cache.symbolic = None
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

    def factor_real(self, M, J, alpha: float = 1.0, beta: float = 1.0):
        """Assemble and factorize real ``W = alpha * M + beta * J``."""
        W = self.build_real(M, J, alpha=alpha, beta=beta)
        return lu_decomposition(W, backend=self.backend, cache=self.cache)

    def factor_complex(self, M, J, alpha: complex = 1.0, beta: complex = 1.0):
        """Assemble and factorize complex128 ``W = alpha * M + beta * J``."""
        W = self.build_complex(M, J, alpha=alpha, beta=beta)
        return lu_decomposition(W, backend=self.backend, cache=self.cache)
