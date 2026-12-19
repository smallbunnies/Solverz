"""Linear-solver backend protocol, registry, shared CSC pattern invariants,
and persistent multi-backend cache (:class:`LinearSolverCache`).

This module sits at the base of Solverz's linear-algebra layer (zero imports
from ``klu_backend``, ``laesolver``, ``pencil``, or ``integrator``) so any
sparse direct backend (SuiteSparse KLU, SciPy SuperLU, or user-registered
CPU/GPU backends) can plug into ``solve``, ``lu_decomposition``,
``PencilCache``, and ``IterationMatrix`` without backend-specific coupling.
"""
from __future__ import annotations

import contextvars
import importlib.metadata
import inspect
import os
import warnings
import weakref
from typing import Any, Callable, Protocol, runtime_checkable

import numpy as np
from scipy.sparse import csr_array

__all__ = [
    "LinearFactor",
    "InPlaceLinearFactor",
    "LinearSolverBackend",
    "CSCPattern",
    "CscToCsrMap",
    "RowMatching",
    "compute_row_matching",
    "prepare_matrix",
    "LinearSolverCacheStats",
    "LinearSolverCache",
    "register_linsolver",
    "unregister_linsolver",
    "available_linsolvers",
    "get_linsolver_backend",
    "ensure_linsolvers_discovered",
    "refactor_enabled",
    "refactor_min_n",
    "set_default_refactor",
]

_INT32_DTYPE = np.dtype(np.int32)
_INT64_DTYPE = np.dtype(np.int64)
_FLOAT64_DTYPE = np.dtype(np.float64)
_COMPLEX128_DTYPE = np.dtype(np.complex128)
_INT32_MAX = 2 ** 31

# --------------------------------------------------------------------------- #
# Global/context-scoped default switches for guarded in-place refactorization
# --------------------------------------------------------------------------- #
_REFACTOR = contextvars.ContextVar(
    "solverz_klu_refactor",
    default=os.environ.get("SOLVERZ_KLU_REFACTOR", "1").strip() != "0",
)
_DEFAULT_REFACTOR_MIN_N = max(0, int(os.environ.get("SOLVERZ_KLU_REFACTOR_MIN_N", "100")))
_REFACTOR_MIN_N: contextvars.ContextVar[int | None] = contextvars.ContextVar(
    "solverz_klu_refactor_min_n",
    default=None,
)


def refactor_enabled() -> bool:
    """Return whether guarded in-place refactorization is globally enabled."""
    return bool(_REFACTOR.get())


def refactor_min_n() -> int:
    """Return the effective minimum matrix size for automatic refactorization."""
    ctx_min = _REFACTOR_MIN_N.get()
    return _DEFAULT_REFACTOR_MIN_N if ctx_min is None else ctx_min


def set_default_refactor(enabled: bool, min_n: int = None) -> int:
    """Update the default refactorization flag and optional size threshold."""
    global _DEFAULT_REFACTOR_MIN_N
    _REFACTOR.set(bool(enabled))
    if min_n is not None:
        val = max(0, int(min_n))
        if _REFACTOR_MIN_N.get() is not None:
            _REFACTOR_MIN_N.set(val)
        else:
            _DEFAULT_REFACTOR_MIN_N = val
    return _DEFAULT_REFACTOR_MIN_N


# --------------------------------------------------------------------------- #
# Lazily loaded zero-allocation Numba gather kernels (avoid Numba at import)
# --------------------------------------------------------------------------- #
_GATHER_LOADED = False
_GATHER_1D = None
_GATHER_2D_F = None


def _load_gather_kernels():
    global _GATHER_LOADED, _GATHER_1D, _GATHER_2D_F
    if not _GATHER_LOADED:
        _GATHER_LOADED = True
        try:
            from Solverz.solvers.matching import gather_1d, gather_2d_f
            _GATHER_1D = gather_1d
            _GATHER_2D_F = gather_2d_f
        except Exception:
            _GATHER_1D = None
            _GATHER_2D_F = None
    return _GATHER_1D, _GATHER_2D_F


# --------------------------------------------------------------------------- #
# Immutable buffer & O(1) read-only memory-identity helpers
# --------------------------------------------------------------------------- #
def _immutable_root(a):
    """Return ``(True, root_owner)`` iff ``a`` is a C-contiguous ndarray backed
    exclusively by immutable memory (a read-only owning ndarray such as
    :class:`Solverz.solvers.pencil.UnionPattern` or an immutable ``bytes``
    object such as a ``dill``-deserialized buffer).

    Walks the entire ``.base`` chain so a read-only view of a writeable base
    array (or of a ``bytearray`` / writeable buffer) is rejected.
    """
    if type(a) is not np.ndarray and not isinstance(a, np.ndarray):
        return False, None
    flags = a.flags
    if not flags.c_contiguous or flags.writeable:
        return False, None
    cur = a.base
    if cur is None:
        return True, a
    prev = a
    while isinstance(cur, np.ndarray):
        if cur.flags.writeable:
            return False, None
        prev = cur
        cur = cur.base
    if cur is None:
        return True, prev
    if isinstance(cur, bytes):
        return True, cur
    return False, None


def _is_truly_immutable(a) -> bool:
    """Return True iff ``a`` is a C-contiguous ndarray backed exclusively by
    immutable memory."""
    return _immutable_root(a)[0]


def _fast_ro_match(a, ref, owner, addr: int) -> bool:
    """O(1) verification that ``a`` views the exact same immutable bytes as ``ref``.

    ``ref`` and ``owner`` were verified via :func:`_immutable_root` when cached.
    Handles exact identity, SciPy ``csc_array`` full-span slice views of a
    read-only owning ndarray, and ``dill``-deserialized ``bytes``-backed views.
    """
    flags = a.flags
    if flags.writeable:
        return False
    if a is ref:
        return owner is a or isinstance(owner, bytes) or not owner.flags.writeable
    base = a.base
    if base is owner:
        if isinstance(owner, np.ndarray):
            if (not owner.flags.writeable
                    and a.shape == ref.shape
                    and a.dtype == ref.dtype
                    and a.nbytes == owner.nbytes
                    and flags.c_contiguous):
                return True
        elif isinstance(owner, bytes):
            if (a.shape == ref.shape
                    and a.dtype == ref.dtype
                    and a.nbytes == len(owner)
                    and flags.c_contiguous):
                return True
    ok, _ = _immutable_root(a)
    if not ok:
        return False
    if isinstance(owner, np.ndarray) and owner.flags.writeable:
        return False
    return a.dtype == ref.dtype and a.shape == ref.shape and a.ctypes.data == addr


def _same_readonly_buf(a, ref) -> bool:
    """O(1) buffer-identity check valid ONLY for truly immutable C-contiguous arrays."""
    if ref is None or a is None:
        return False
    ok_a, _ = _immutable_root(a)
    if not ok_a:
        return False
    if a is ref:
        return True
    ok_r, _ = _immutable_root(ref)
    return (
        ok_r
        and a.dtype == ref.dtype
        and a.shape == ref.shape
        and a.ctypes.data == ref.ctypes.data
    )


# --------------------------------------------------------------------------- #
# Static one-time CSC -> CSR index/gather map
# --------------------------------------------------------------------------- #
class CscToCsrMap:
    """Precomputed static transpose map from a fixed CSC sparsity pattern to
    canonical CSR (ascending column indices within each row).

    Built lazily once per :class:`CSCPattern` so CSR-native backends can
    scatter numeric CSC values into canonical CSR in O(nnz) without calling
    ``A.tocsr()`` or sorting indices on every solve or Newton step.

    Handles both duplicate-free CSC patterns (the common Solverz case, via a
    zero-sort O(nnz) gather) and CSC patterns with duplicate ``(row, col)``
    entries (via precomputed destination-slot summation).
    """

    __slots__ = (
        "shape",
        "nnz",
        "_csc_nnz",
        "indptr",
        "indices",
        "gather",
        "has_duplicates",
        "_scatter_dst",
    )

    def __init__(self, shape: tuple[int, int], indptr: np.ndarray, indices: np.ndarray):
        if len(shape) != 2:
            raise ValueError(f"CscToCsrMap requires a 2D shape, got {shape}")
        m, n = int(shape[0]), int(shape[1])
        if m < 0 or n < 0:
            raise ValueError(f"CscToCsrMap requires non-negative shape, got {shape}")
        self.shape = (m, n)
        if indptr.ndim != 1 or indptr.shape[0] != n + 1:
            raise ValueError(f"malformed CSC indptr: expected shape ({n + 1},), got {indptr.shape}")
        indptr_i = np.asarray(indptr, dtype=np.int64)
        if int(indptr_i[0]) != 0:
            raise ValueError(f"malformed CSC indptr: indptr[0] must be 0, got {int(indptr_i[0])}")
        col_nnz = np.diff(indptr_i)
        if col_nnz.size and int(col_nnz.min()) < 0:
            raise ValueError("malformed CSC indptr: pointers must be non-decreasing")
        csc_nnz = int(indptr_i[-1])
        if csc_nnz < 0:
            raise ValueError(f"malformed CSC indptr: negative nnz {csc_nnz}")
        if indices.ndim != 1 or indices.shape[0] < csc_nnz:
            raise ValueError(f"malformed CSC indices: length {indices.shape[0]} < nnz {csc_nnz}")
        self._csc_nnz = csc_nnz
        idx_dtype = _INT32_DTYPE if max(m, n, csc_nnz) < _INT32_MAX else _INT64_DTYPE

        if csc_nnz == 0:
            csr_indptr = np.zeros(m + 1, dtype=idx_dtype)
            csr_indices = np.zeros(0, dtype=idx_dtype)
            gather = np.zeros(0, dtype=np.intp)
            csr_indptr.flags.writeable = False
            csr_indices.flags.writeable = False
            gather.flags.writeable = False
            self.indptr = csr_indptr
            self.indices = csr_indices
            self.gather = gather
            self.has_duplicates = False
            self._scatter_dst = None
            self.nnz = 0
            return

        rows = np.asarray(indices[:csc_nnz], dtype=idx_dtype)
        if int(rows.min()) < 0 or int(rows.max()) >= m:
            raise ValueError(f"CSC row indices out of bounds for {m} rows")
        # Entries in CSC appear in non-decreasing column order. A stable sort
        # by row index therefore orders entries by ascending row and ascending
        # column within each row, even when CSC columns are unsorted.
        cols = np.repeat(np.arange(n, dtype=idx_dtype), col_nnz)
        order = np.argsort(rows, kind="stable")
        rows_s = rows[order]
        cols_s = cols[order]

        if csc_nnz > 1:
            same = (rows_s[1:] == rows_s[:-1]) & (cols_s[1:] == cols_s[:-1])
            has_dup = bool(np.any(same))
        else:
            same = None
            has_dup = False

        if not has_dup:
            csr_indptr = np.zeros(m + 1, dtype=idx_dtype)
            np.cumsum(np.bincount(rows_s, minlength=m), out=csr_indptr[1:])
            csr_indices = np.ascontiguousarray(cols_s, dtype=idx_dtype)
            gather = np.ascontiguousarray(order, dtype=np.intp)
            csr_indptr.flags.writeable = False
            csr_indices.flags.writeable = False
            gather.flags.writeable = False
            self.indptr = csr_indptr
            self.indices = csr_indices
            self.gather = gather
            self.has_duplicates = False
            self._scatter_dst = None
            self.nnz = csc_nnz
        else:
            first = np.ones(csc_nnz, dtype=bool)
            first[1:] = ~same
            u_rows = rows_s[first]
            u_cols = cols_s[first]
            csr_indptr = np.zeros(m + 1, dtype=idx_dtype)
            np.cumsum(np.bincount(u_rows, minlength=m), out=csr_indptr[1:])
            csr_indices = np.ascontiguousarray(u_cols, dtype=idx_dtype)
            slot_sorted = np.cumsum(first, dtype=np.intp) - 1
            scatter_dst = np.empty(csc_nnz, dtype=np.intp)
            scatter_dst[order] = slot_sorted
            csr_indptr.flags.writeable = False
            csr_indices.flags.writeable = False
            scatter_dst.flags.writeable = False
            self.indptr = csr_indptr
            self.indices = csr_indices
            self.gather = None
            self.has_duplicates = True
            self._scatter_dst = scatter_dst
            self.nnz = int(u_cols.shape[0])

    def values(self, csc_data: np.ndarray, out: np.ndarray = None) -> np.ndarray:
        """Scatter numeric CSC ``data`` into canonical CSR value order in O(nnz)."""
        data = csc_data if type(csc_data) is np.ndarray else np.asarray(csc_data)
        if data.ndim != 1 or data.shape[0] < self._csc_nnz:
            raise ValueError(
                f"CSC data length {data.shape[0] if data.ndim == 1 else data.shape} "
                f"is smaller than pattern nnz {self._csc_nnz}"
            )
        if data.shape[0] > self._csc_nnz:
            data = data[:self._csc_nnz]
        if out is None:
            out = np.empty(self.nnz, dtype=data.dtype)
        else:
            if not (isinstance(out, np.ndarray) and out.ndim == 1
                    and out.shape[0] == self.nnz and out.flags.writeable):
                raise ValueError(f"out must be a writeable 1D ndarray of length {self.nnz}")
            if not np.can_cast(data.dtype, out.dtype, casting="safe"):
                raise TypeError(f"cannot safely cast CSC data of dtype {data.dtype} into out dtype {out.dtype}")
            if out is data or np.shares_memory(out, data):
                raise ValueError("csc_data and out must not share memory")
        if self.nnz == 0:
            return out
        if not self.has_duplicates:
            g1d = _GATHER_1D if _GATHER_LOADED else _load_gather_kernels()[0]
            if (g1d is not None and data.flags.c_contiguous and out.flags.c_contiguous
                    and data.dtype == out.dtype
                    and (data.dtype == _FLOAT64_DTYPE or data.dtype == _COMPLEX128_DTYPE)):
                g1d(data, self.gather, out)
            else:
                out[:] = data[self.gather]
        else:
            out.fill(0)
            np.add.at(out, self._scatter_dst, data)
        return out

    def to_csr(self, A, out: np.ndarray = None) -> csr_array:
        """Build a canonical :class:`scipy.sparse.csr_array` sharing read-only
        ``indptr`` and ``indices`` without calling ``A.tocsr()``."""
        vals = self.values(A.data, out=out)
        M = csr_array((vals, self.indices, self.indptr), shape=self.shape)
        M.has_canonical_format = True
        return M


# --------------------------------------------------------------------------- #
# Shared CSC pattern fingerprint (O(1) read-only fast path + value fallback)
# --------------------------------------------------------------------------- #
class CSCPattern:
    """Reusable CSC sparsity-pattern fingerprint shared across sparse backends.

    Owns private read-only C-contiguous copies of ``indptr`` and ``indices``
    (``int32`` whenever dimensions and ``nnz`` fit in 32 bits, else ``int64``).
    When callers supply truly immutable read-only index arrays (such as
    rendered model Jacobians or :class:`Solverz.solvers.pencil.UnionPattern`),
    :meth:`matches` recognizes the pattern in O(1) by memory identity;
    writeable arrays and views of writeable buffers are always verified by
    value so in-place index mutations cannot reuse stale factorizations.

    Lazily caches a :class:`CscToCsrMap` on :attr:`csr_map` for CSR-native
    backends.
    """

    __slots__ = (
        "shape",
        "nnz",
        "indptr",
        "indices",
        "_Ap_ptr",
        "_Ai_ptr",
        "_ro_indptr",
        "_ro_indices",
        "_ro_indptr_owner",
        "_ro_indices_owner",
        "_ro_indptr_addr",
        "_ro_indices_addr",
        "_csr_map",
    )

    def __init__(
        self,
        shape: tuple[int, int],
        nnz: int,
        indptr: np.ndarray,
        indices: np.ndarray,
        *,
        copy: bool = True,
        ro_indptr=None,
        ro_indices=None,
        _ro_indptr_owner=None,
        _ro_indices_owner=None,
    ):
        if len(shape) != 2:
            raise ValueError(f"CSCPattern requires a 2D shape, got {shape}")
        self.shape = (int(shape[0]), int(shape[1]))
        self.nnz = int(nnz)
        if self.nnz < 0:
            raise ValueError(f"malformed CSC nnz: {self.nnz}")
        if indptr.ndim != 1 or indptr.shape[0] != self.shape[1] + 1:
            raise ValueError(
                f"malformed CSC indptr: expected shape ({self.shape[1] + 1},), got {indptr.shape}"
            )
        if indices.ndim != 1 or indices.shape[0] < self.nnz:
            raise ValueError(f"malformed CSC indices: length {indices.shape[0]} < nnz {self.nnz}")
        idx_dtype = _INT32_DTYPE if max(self.shape[0], self.shape[1], self.nnz) < _INT32_MAX else _INT64_DTYPE
        idx_src = indices[:self.nnz] if indices.shape[0] > self.nnz else indices
        if copy:
            indptr_c = np.array(indptr, dtype=idx_dtype, order="C", copy=True)
            indices_c = np.array(idx_src, dtype=idx_dtype, order="C", copy=True)
        else:
            indptr_c = indptr if (indptr.dtype == idx_dtype and indptr.flags.c_contiguous) else np.array(
                indptr, dtype=idx_dtype, order="C", copy=True
            )
            indices_c = idx_src if (idx_src.dtype == idx_dtype and idx_src.flags.c_contiguous) else np.array(
                idx_src, dtype=idx_dtype, order="C", copy=True
            )
        if indptr_c.flags.writeable:
            indptr_c.flags.writeable = False
        if indices_c.flags.writeable:
            indices_c.flags.writeable = False
        self.indptr = indptr_c
        self.indices = indices_c
        self._Ap_ptr = int(indptr_c.ctypes.data)
        self._Ai_ptr = int(indices_c.ctypes.data)
        self._csr_map: CscToCsrMap | None = None

        self._ro_indptr = None
        self._ro_indices = None
        self._ro_indptr_owner = None
        self._ro_indices_owner = None
        self._ro_indptr_addr = 0
        self._ro_indices_addr = 0

        if ro_indptr is not None and ro_indices is not None and ro_indices.shape[0] == self.nnz:
            if _ro_indptr_owner is not None and _ro_indices_owner is not None:
                self._ro_indptr = ro_indptr
                self._ro_indices = ro_indices
                self._ro_indptr_owner = _ro_indptr_owner
                self._ro_indices_owner = _ro_indices_owner
                self._ro_indptr_addr = ro_indptr.ctypes.data
                self._ro_indices_addr = ro_indices.ctypes.data
            else:
                self._cache_ro(ro_indptr, ro_indices)

    def _cache_ro(self, indptr, indices) -> None:
        if (not indptr.flags.writeable and not indices.flags.writeable
                and indices.shape[0] == self.nnz):
            ok_p, owner_p = _immutable_root(indptr)
            if ok_p:
                ok_i, owner_i = _immutable_root(indices)
                if ok_i:
                    self._ro_indptr = indptr
                    self._ro_indices = indices
                    self._ro_indptr_owner = owner_p
                    self._ro_indices_owner = owner_i
                    self._ro_indptr_addr = indptr.ctypes.data
                    self._ro_indices_addr = indices.ctypes.data

    @classmethod
    def from_arrays(
        cls,
        shape: tuple[int, int],
        nnz: int,
        indptr: np.ndarray,
        indices: np.ndarray,
        *,
        copy: bool = True,
    ) -> "CSCPattern":
        ro_p = ro_i = owner_p = owner_i = None
        if (not indptr.flags.writeable and not indices.flags.writeable
                and indices.shape[0] == nnz):
            ok_p, op = _immutable_root(indptr)
            if ok_p:
                ok_i, oi = _immutable_root(indices)
                if ok_i:
                    ro_p, ro_i, owner_p, owner_i = indptr, indices, op, oi
        return cls(
            shape, nnz, indptr, indices,
            copy=copy,
            ro_indptr=ro_p, ro_indices=ro_i,
            _ro_indptr_owner=owner_p, _ro_indices_owner=owner_i,
        )

    @classmethod
    def from_csc(cls, A) -> "CSCPattern":
        if getattr(A, "format", None) != "csc":
            A = A.tocsc()
        indptr = A.indptr
        indices = A.indices
        nnz = int(indptr[-1]) if indptr.size else 0
        return cls.from_arrays(A.shape, nnz, indptr, indices, copy=True)

    def matches(self, shape, nnz: int, indptr: np.ndarray, indices: np.ndarray) -> bool:
        if shape != self.shape or nnz != self.nnz:
            return False
        ro_p = self._ro_indptr
        if (ro_p is not None
                and _fast_ro_match(indptr, ro_p, self._ro_indptr_owner, self._ro_indptr_addr)
                and _fast_ro_match(indices, self._ro_indices, self._ro_indices_owner, self._ro_indices_addr)):
            return True
        idx_view = indices[:nnz] if indices.shape[0] > nnz else indices
        if (indptr.shape == self.indptr.shape
                and idx_view.shape == self.indices.shape
                and np.array_equal(indptr, self.indptr)
                and np.array_equal(idx_view, self.indices)):
            self._cache_ro(indptr, indices)
            return True
        return False

    def matches_matrix(self, A) -> bool:
        if getattr(A, "format", None) != "csc":
            return False
        indptr = A.indptr
        nnz = int(indptr[-1]) if indptr.size else 0
        return self.matches(A.shape, nnz, indptr, A.indices)

    def forget_ro(self) -> None:
        """Drop cached read-only buffer references so the next check compares by value."""
        self._ro_indptr = None
        self._ro_indices = None
        self._ro_indptr_owner = None
        self._ro_indices_owner = None
        self._ro_indptr_addr = 0
        self._ro_indices_addr = 0

    @property
    def csr_map(self) -> CscToCsrMap:
        """Lazily computed static :class:`CscToCsrMap` for this CSC pattern."""
        m = self._csr_map
        if m is None:
            m = self._csr_map = CscToCsrMap(self.shape, self.indptr, self.indices)
        return m


# --------------------------------------------------------------------------- #
# Shared optional MC64 maximum-product row matching helper
# --------------------------------------------------------------------------- #
class RowMatching:
    """Result of MC64 maximum-product row matching on a square CSC matrix.

    Attributes
    ----------
    perm : ndarray of int64 or None
        Row permutation such that ``A[perm]`` places the matched entries on its
        diagonal. ``None`` when matching failed or short-circuited on the
        identity permutation.
    indices_p : read-only int32 ndarray or None
        Permuted, column-sorted CSC row indices corresponding to ``A[perm]``.
    gather : read-only intp ndarray or None
        1-D gather indices reordering CSC ``data`` into ``A[perm]`` order.
    is_identity : bool
        ``True`` when MC64 returned the identity permutation and short-circuited
        ``perm``, ``indices_p``, and ``gather`` to ``None``.
    strictly_sorted : bool
        ``True`` when CSC columns are strictly ascending (relevant for BTF
        preservation on identity matchings).
    disable_btf : bool
        ``True`` when a downstream BTF transversal must be disabled to preserve
        the matched diagonal (always ``True`` for non-identity matchings, and
        for identity matchings on unsorted CSC columns).
    """

    __slots__ = ("perm", "indices_p", "gather", "is_identity", "strictly_sorted", "disable_btf")

    def __init__(
        self,
        perm=None,
        indices_p=None,
        gather=None,
        *,
        is_identity: bool = False,
        strictly_sorted: bool = False,
        disable_btf: bool = False,
    ):
        self.perm = perm
        self.indices_p = indices_p
        self.gather = gather
        self.is_identity = bool(is_identity)
        self.strictly_sorted = bool(strictly_sorted)
        self.disable_btf = bool(disable_btf)

    def apply_values(self, data: np.ndarray, out: np.ndarray = None) -> np.ndarray:
        """Apply the matching value gather (zero-copy when ``gather is None``)."""
        data = data if type(data) is np.ndarray else np.asarray(data)
        if data.ndim != 1:
            raise ValueError(f"data must be a 1D array, got shape {data.shape}")
        gather = self.gather
        if gather is None:
            if out is None:
                return data
            if not (isinstance(out, np.ndarray) and out.shape == data.shape and out.flags.writeable):
                raise ValueError(f"out must be a writeable ndarray of shape {data.shape}")
            if not np.can_cast(data.dtype, out.dtype, casting="safe"):
                raise TypeError(f"cannot safely cast data of dtype {data.dtype} into out dtype {out.dtype}")
            if out is not data:
                np.copyto(out, data)
            return out
        nnz = gather.shape[0]
        if data.shape[0] < nnz:
            raise ValueError(f"data length {data.shape[0]} is smaller than matching nnz {nnz}")
        if data.shape[0] > nnz:
            data = data[:nnz]
        if out is None:
            out = np.empty(nnz, dtype=data.dtype)
        else:
            if not (isinstance(out, np.ndarray) and out.ndim == 1
                    and out.shape[0] == nnz and out.flags.writeable):
                raise ValueError(f"out must be a writeable 1D ndarray of length {nnz}")
            if not np.can_cast(data.dtype, out.dtype, casting="safe"):
                raise TypeError(f"cannot safely cast data of dtype {data.dtype} into out dtype {out.dtype}")
            if out is data or np.shares_memory(out, data):
                raise ValueError("data and out must not share memory when row matching is active")
        if nnz == 0:
            return out
        g1d = _GATHER_1D if _GATHER_LOADED else _load_gather_kernels()[0]
        if (g1d is not None and data.flags.c_contiguous and out.flags.c_contiguous
                and data.dtype == out.dtype
                and (data.dtype == _FLOAT64_DTYPE or data.dtype == _COMPLEX128_DTYPE)):
            g1d(data, gather, out)
        else:
            out[:] = data[gather]
        return out

    def apply_rhs(self, b: np.ndarray, out: np.ndarray = None) -> np.ndarray:
        """Permute a 1D ``(n,)`` or 2D ``(n, nrhs)`` RHS vector by ``perm``."""
        b_arr = b if type(b) is np.ndarray else np.asarray(b)
        if b_arr.ndim not in (1, 2):
            raise ValueError(f"b must be 1D or 2D, got shape {b_arr.shape}")
        perm = self.perm
        if perm is None:
            if out is None:
                return b_arr.copy()
            if not (isinstance(out, np.ndarray) and out.shape == b_arr.shape and out.flags.writeable):
                raise ValueError(f"out must be a writeable ndarray of shape {b_arr.shape}")
            if not np.can_cast(b_arr.dtype, out.dtype, casting="safe"):
                raise TypeError(f"cannot safely cast b of dtype {b_arr.dtype} into out dtype {out.dtype}")
            if b_arr is not out:
                np.copyto(out, b_arr)
            return out
        n = perm.shape[0]
        if b_arr.shape[0] != n:
            raise ValueError(f"b leading dimension {b_arr.shape[0]} does not match permutation length {n}")
        if out is None:
            out = np.empty(b_arr.shape, dtype=b_arr.dtype, order="F" if b_arr.ndim == 2 else "C")
        else:
            if not (isinstance(out, np.ndarray) and out.shape == b_arr.shape and out.flags.writeable):
                raise ValueError(f"out must be a writeable ndarray of shape {b_arr.shape}")
            if not np.can_cast(b_arr.dtype, out.dtype, casting="safe"):
                raise TypeError(f"cannot safely cast b of dtype {b_arr.dtype} into out dtype {out.dtype}")
            if out is b_arr or np.shares_memory(out, b_arr):
                raise ValueError("b and out must not share memory when row matching is active")
        if b_arr.ndim == 1:
            if n == 0:
                return out
            g1d = _GATHER_1D if _GATHER_LOADED else _load_gather_kernels()[0]
            if (g1d is not None and b_arr.dtype == out.dtype
                    and (b_arr.dtype == _FLOAT64_DTYPE or b_arr.dtype == _COMPLEX128_DTYPE)):
                g1d(b_arr, perm, out)
            else:
                out[:] = b_arr[perm]
            return out
        if n == 0 or b_arr.shape[1] == 0:
            return out
        g2d = _GATHER_2D_F if _GATHER_LOADED else _load_gather_kernels()[1]
        if (g2d is not None and out.flags.f_contiguous and b_arr.dtype == out.dtype
                and (b_arr.dtype == _FLOAT64_DTYPE or b_arr.dtype == _COMPLEX128_DTYPE)):
            g2d(b_arr, perm, out)
        else:
            out[:] = b_arr[perm, :]
        return out


_EMPTY_MATCHING = RowMatching()


def compute_row_matching(
    n: int,
    indptr: np.ndarray,
    indices: np.ndarray,
    data: np.ndarray,
    *,
    work_factor: float = 200.0,
) -> RowMatching:
    """Compute a maximum-product (MC64) row permutation for a square CSC matrix.

    Shared across KLU and any custom sparse backend. Handles both real and
    complex128 numeric data, short-circuits identity permutations, and returns
    read-only ``indices_p`` and ``gather`` arrays.
    """
    if n <= 1:
        return _EMPTY_MATCHING
    try:
        from Solverz.solvers.matching import is_strictly_sorted_csc, max_product_matching
        _load_gather_kernels()
        match_data = np.abs(data) if data.dtype.kind == "c" else data
        perm = max_product_matching(indptr, indices, match_data, n, work_factor=work_factor)
    except Exception:
        return _EMPTY_MATCHING
    if perm is None:
        return _EMPTY_MATCHING
    if np.array_equal(perm, np.arange(n, dtype=perm.dtype)):
        keep_btf = bool(is_strictly_sorted_csc(n, indptr, indices))
        return RowMatching(
            None, None, None,
            is_identity=True,
            strictly_sorted=keep_btf,
            disable_btf=not keep_btf,
        )
    inv = np.empty(n, dtype=np.int64)
    inv[perm] = np.arange(n)
    nnz = int(indptr[-1])
    new_rows = inv[np.asarray(indices[:nnz], dtype=np.int64)]
    key = np.repeat(np.arange(n, dtype=np.int64), np.diff(indptr)) * n + new_rows
    gather = np.ascontiguousarray(np.argsort(key, kind="stable"), dtype=np.intp)
    indices_p = np.ascontiguousarray(new_rows[gather], dtype=_INT32_DTYPE)
    perm_ro = np.ascontiguousarray(perm, dtype=np.int64)
    perm_ro.flags.writeable = False
    indices_p.flags.writeable = False
    gather.flags.writeable = False
    return RowMatching(
        perm_ro, indices_p, gather,
        is_identity=False,
        strictly_sorted=True,
        disable_btf=True,
    )


# --------------------------------------------------------------------------- #
# Unified factorization & backend protocols
# --------------------------------------------------------------------------- #
@runtime_checkable
class LinearFactor(Protocol):
    """Protocol satisfied by every factorization returned by ``lu_decomposition``.

    Implementations MUST expose ``.solve(b)`` and MAY expose ``.solve_into(b, out)``
    for zero-allocation in-place solves (1D C-contiguous or 2D Fortran-contiguous).
    """

    def solve(self, b: np.ndarray) -> np.ndarray:
        ...


@runtime_checkable
class InPlaceLinearFactor(LinearFactor, Protocol):
    """Optional refinement of :class:`LinearFactor` exposing ``.solve_into(b, out)``."""

    def solve_into(self, b: np.ndarray, out: np.ndarray) -> np.ndarray:
        ...


@runtime_checkable
class LinearSolverBackend(Protocol):
    """Protocol / descriptor for a pluggable sparse linear-solver backend.

    Required members:
      - ``name``: canonical lowercase identifier (e.g. ``'klu'``, ``'superlu'``).
      - ``is_available() -> bool``: runtime availability probe.
      - ``supports_complex``: ``bool`` indicating complex128 matrix support.
      - ``supports_refactor``: ``bool`` indicating in-place numeric refactorization support.
      - ``preferred_format``: ``'csc'`` or ``'csr'``.
      - ``create_cache(**opts) -> LinearSolverCache``: allocate a cache for this backend.
      - ``factor(A, cache=None, *, use_refactor=None, force_check=False) -> LinearFactor``.

    Optional hooks recognized by Solverz (no-op if omitted):
      - ``solve(A, b, cache=None, *, use_refactor=None, force_check=False)``:
        specialized one-shot solve (default calls ``factor(...).solve(b)``).
      - ``seed_cache(target_cache, shared_cache, n)``:
        seed a per-call cache with pattern-only symbolic state from ``model_cache``.
      - ``publish_cache(source_cache, shared_cache, factor)``:
        publish pattern-only symbolic state back to ``model_cache``.
    """

    name: str
    supports_complex: bool
    supports_refactor: bool
    preferred_format: str

    def is_available(self) -> bool:
        ...

    def create_cache(self, **opts) -> "LinearSolverCache":
        ...

    def factor(
        self,
        A,
        cache: "LinearSolverCache" = None,
        *,
        use_refactor: bool = None,
        force_check: bool = False,
    ) -> LinearFactor:
        ...


# --------------------------------------------------------------------------- #
# Backend registry & lazy entry-point discovery
# --------------------------------------------------------------------------- #
_LINSOLVER_ENTRY_POINT_GROUP = "solverz.linsolver_backend"
_BACKENDS: dict[str, LinearSolverBackend] = {}
_LINSOLVERS_DISCOVERED = False
_DISCOVERING_LINSOLVERS = False
_VALID_FORMATS = ("csc", "csr")
_REQUIRED_BACKEND_ATTRS = (
    "name",
    "is_available",
    "supports_complex",
    "supports_refactor",
    "preferred_format",
    "create_cache",
    "factor",
)


def register_linsolver(
    backend: LinearSolverBackend,
    *,
    name: str | None = None,
    overwrite: bool = False,
) -> LinearSolverBackend:
    """Register a sparse linear-solver backend under ``name`` (or ``backend.name``)."""
    for attr in _REQUIRED_BACKEND_ATTRS:
        if not hasattr(backend, attr):
            raise TypeError(f"linear solver backend missing required attribute {attr!r}")
    if not callable(backend.is_available) or not callable(backend.create_cache) or not callable(backend.factor):
        raise TypeError("linear solver backend 'is_available', 'create_cache', and 'factor' must be callable")
    raw_name = backend.name if name is None else name
    if not isinstance(raw_name, str) or not raw_name.strip():
        raise ValueError(f"linear solver backend name must be a non-empty string, got {raw_name!r}")
    key = raw_name.strip().lower()
    fmt = backend.preferred_format
    if fmt not in _VALID_FORMATS:
        raise ValueError(f"preferred_format must be one of {_VALID_FORMATS}, got {fmt!r}")
    if not overwrite and key in _BACKENDS:
        raise ValueError(f"linear solver backend {key!r} is already registered (pass overwrite=True to replace)")
    _BACKENDS[key] = backend
    return backend


def _looks_like_linsolver_backend(obj: Any) -> bool:
    return all(hasattr(obj, attr) for attr in _REQUIRED_BACKEND_ATTRS)


def _register_ep_linsolver(ep_name: str, obj: Any) -> None:
    if obj is None:
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            key = str(k).strip().lower()
            allow_overwrite = key == "klu" and bool(v.is_available())
            if allow_overwrite or key not in _BACKENDS:
                register_linsolver(v, name=key, overwrite=allow_overwrite)
        return
    if isinstance(obj, (list, tuple)):
        for item in obj:
            _register_ep_linsolver(ep_name, item)
        return
    key = str(obj.name).strip().lower()
    allow_overwrite = key == "klu" and bool(obj.is_available())
    if allow_overwrite or key not in _BACKENDS:
        register_linsolver(obj, overwrite=allow_overwrite)
    ep_key = str(ep_name).strip().lower()
    if ep_key == "klu" and key != "klu" and bool(obj.is_available()):
        register_linsolver(obj, name="klu", overwrite=True)


def ensure_linsolvers_discovered() -> None:
    """Lazily discover and load ``solverz.linsolver_backend`` entry points once.

    Guarded against re-entrancy so plugins calling :func:`register_linsolver`
    or inspecting Solverz during loading cannot trigger recursive discovery.
    """
    global _LINSOLVERS_DISCOVERED, _DISCOVERING_LINSOLVERS
    if _LINSOLVERS_DISCOVERED or _DISCOVERING_LINSOLVERS:
        return
    _DISCOVERING_LINSOLVERS = True
    try:
        eps = importlib.metadata.entry_points(group=_LINSOLVER_ENTRY_POINT_GROUP)
        for ep in eps:
            try:
                loaded = ep.load()
                if isinstance(loaded, type) or (
                    callable(loaded) and not _looks_like_linsolver_backend(loaded)
                ):
                    result = loaded()
                else:
                    result = loaded
                _register_ep_linsolver(ep.name, result)
            except Exception as exc:
                warnings.warn(f"Failed to load linsolver_backend plugin {ep.name!r}: {exc}")
    finally:
        _DISCOVERING_LINSOLVERS = False
        _LINSOLVERS_DISCOVERED = True


def _reset_linsolver_discovery() -> None:
    """Reset the one-time discovery flag (for test isolation)."""
    global _LINSOLVERS_DISCOVERED
    _LINSOLVERS_DISCOVERED = False


def unregister_linsolver(name: str) -> LinearSolverBackend:
    """Remove a registered linear-solver backend by name and return it.

    The built-in ultimate fallback backend ``'superlu'`` cannot be unregistered.
    """
    key = str(name).strip().lower()
    if key == "superlu":
        raise ValueError("cannot unregister built-in fallback linear solver backend 'superlu'")
    if key not in _BACKENDS:
        raise KeyError(f"linear solver backend {name!r} is not registered")
    return _BACKENDS.pop(key)


def get_linsolver_backend(name: str) -> LinearSolverBackend:
    """Return the registered :class:`LinearSolverBackend` for ``name``."""
    if not _LINSOLVERS_DISCOVERED:
        ensure_linsolvers_discovered()
    if type(name) is str:
        be = _BACKENDS.get(name)
        if be is not None:
            return be
    key = str(name).strip().lower()
    be = _BACKENDS.get(key)
    if be is None:
        raise ValueError(f"linsolver must be one of {tuple(_BACKENDS)}, got {name!r}")
    return be


def available_linsolvers(*, include_unavailable: bool = False) -> tuple[str, ...]:
    """Return names of registered linear-solver backends that are currently available."""
    if not _LINSOLVERS_DISCOVERED:
        ensure_linsolvers_discovered()
    if include_unavailable:
        return tuple(_BACKENDS.keys())
    return tuple(name for name, be in _BACKENDS.items() if be.is_available())


# --------------------------------------------------------------------------- #
# Format-preparation helper for backends preferring CSC or CSR
# --------------------------------------------------------------------------- #
def prepare_matrix(A, preferred_format: str = "csc", cache: "LinearSolverCache" = None, *, out: np.ndarray = None):
    """Convert ``A`` to ``preferred_format`` (``'csc'`` or ``'csr'``), using
    ``cache``'s static :class:`CscToCsrMap` when converting CSC to CSR so
    per-step numeric updates avoid ``A.tocsr()`` and index sorting."""
    fmt = getattr(A, "format", None)
    if preferred_format == "csc":
        return A if fmt == "csc" else A.tocsc()
    if preferred_format == "csr":
        if fmt == "csr":
            return A
        if cache is not None:
            return cache.as_csr(A, out=out)
        return A.tocsr()
    raise ValueError(f"preferred_format must be 'csc' or 'csr', got {preferred_format!r}")


# --------------------------------------------------------------------------- #
# Unified cache diagnostics & persistent multi-backend LinearSolverCache
# --------------------------------------------------------------------------- #
class LinearSolverCacheStats:
    """Lightweight counters tracking symbolic, numeric, refactor, and fallback activity."""

    __slots__ = (
        "n_analyze",
        "n_factor_real",
        "n_factor_complex",
        "n_refactor_real",
        "n_refactor_complex",
        "n_fallback_status",
        "n_fallback_nonfinite",
        "n_fallback_rcond",
        "n_fallback_rgrowth",
        "n_pattern_reset",
        "last_rcond",
        "last_rgrowth",
    )

    def __init__(self):
        self.reset()

    def reset(self):
        self.n_analyze = 0
        self.n_factor_real = 0
        self.n_factor_complex = 0
        self.n_refactor_real = 0
        self.n_refactor_complex = 0
        self.n_fallback_status = 0
        self.n_fallback_nonfinite = 0
        self.n_fallback_rcond = 0
        self.n_fallback_rgrowth = 0
        self.n_pattern_reset = 0
        self.last_rcond = None
        self.last_rgrowth = None

    @property
    def n_factor(self) -> int:
        return self.n_factor_real + self.n_factor_complex

    @property
    def n_refactor(self) -> int:
        return self.n_refactor_real + self.n_refactor_complex

    @property
    def n_fallback(self) -> int:
        return (self.n_fallback_status + self.n_fallback_nonfinite
                + self.n_fallback_rcond + self.n_fallback_rgrowth)

    @property
    def n_total(self) -> int:
        return self.n_factor + self.n_refactor

    @property
    def hit_rate(self) -> float:
        total = self.n_total
        return (self.n_refactor / total) if total > 0 else 0.0

    def as_dict(self) -> dict:
        return {
            "n_analyze": self.n_analyze,
            "n_factor_real": self.n_factor_real,
            "n_factor_complex": self.n_factor_complex,
            "n_factor": self.n_factor,
            "n_refactor_real": self.n_refactor_real,
            "n_refactor_complex": self.n_refactor_complex,
            "n_refactor": self.n_refactor,
            "n_fallback_status": self.n_fallback_status,
            "n_fallback_nonfinite": self.n_fallback_nonfinite,
            "n_fallback_rcond": self.n_fallback_rcond,
            "n_fallback_rgrowth": self.n_fallback_rgrowth,
            "n_fallback": self.n_fallback,
            "n_pattern_reset": self.n_pattern_reset,
            "n_total": self.n_total,
            "hit_rate": self.hit_rate,
            "last_rcond": self.last_rcond,
            "last_rgrowth": self.last_rgrowth,
        }

    def __repr__(self) -> str:
        return (
            f"LinearSolverCacheStats(factor={self.n_factor}, refactor={self.n_refactor}, "
            f"hit_rate={self.hit_rate:.1%}, fallback={self.n_fallback}, "
            f"analyze={self.n_analyze})"
        )


def _factor_accepts_kwargs(factor_fn: Callable, names: tuple[str, ...]) -> bool:
    try:
        params = inspect.signature(factor_fn).parameters
    except (TypeError, ValueError):
        return False
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return True
    return all(
        name in params
        and params[name].kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        )
        for name in names
    )


class LinearSolverCache:
    """Backend-agnostic persistent cache attached to a model, pencil, or integrator.

    Composes:
    - Shared pattern-level invariants (:class:`CSCPattern`, lazy static
      :class:`CscToCsrMap`, and optional MC64 :class:`RowMatching`).
    - Per-backend state slots (``get_state`` / ``set_state`` /
      ``get_or_create_state``) so multiple backends (e.g. KLU, SuperLU, or a
      custom CPU/GPU backend) can coexist cleanly on one model without
      interfering with one another.
    - Unified diagnostics (:attr:`stats`), refactorization controls
      (:attr:`use_refactor`, :attr:`refactor_min_n`, guard tolerances/intervals),
      and lifecycle management (:meth:`clear_numeric`, :meth:`reset`).

    Also exposes backward-compatible ``symbolic`` and ``superlu`` properties
    and is aliased as :class:`Solverz.solvers.klu_backend.KLUCache`.
    """

    __slots__ = (
        "_backend_states",
        "_pattern",
        "_matching",
        "_use_refactor",
        "_refactor_min_n",
        "rcond_tol",
        "rgrowth_tol",
        "rcond_check_every",
        "rgrowth_check_every",
        "_max_pool",
        "stats",
        "_self_ref",
        "__weakref__",
    )

    def __init__(
        self,
        *,
        use_refactor: bool | None = None,
        refactor_min_n: int | None = None,
        rcond_tol: float = 1e-12,
        rgrowth_tol: float = 1e-8,
        rcond_check_every: int = 1,
        rgrowth_check_every: int = 1,
        max_pool: int = 4,
    ):
        self._backend_states: dict[str, Any] = {}
        self._pattern: CSCPattern | None = None
        self._matching: RowMatching | None = None
        self._use_refactor = None if use_refactor is None else bool(use_refactor)
        self._refactor_min_n = None if refactor_min_n is None else max(0, int(refactor_min_n))
        self.rcond_tol = float(rcond_tol)
        self.rgrowth_tol = float(rgrowth_tol)
        self.rcond_check_every = max(1, int(rcond_check_every))
        self.rgrowth_check_every = max(1, int(rgrowth_check_every))
        self._max_pool = max(1, int(max_pool))
        self.stats = LinearSolverCacheStats()
        self._self_ref = weakref.ref(self)

    # -- Shared pattern & CSR / matching helpers ---------------------------- #
    @property
    def pattern(self) -> CSCPattern | None:
        """Most recently observed :class:`CSCPattern`, if any."""
        return self._pattern

    def ensure_pattern(self, A) -> tuple[CSCPattern, bool]:
        """Verify ``A``'s CSC pattern against this cache and return ``(pattern, changed)``.

        Recognizes immutable read-only index buffers in O(1); falls back to
        value equality for writeable buffers. When the pattern changes, cached
        value-dependent row matching is invalidated.
        """
        A_csc = A if getattr(A, "format", None) == "csc" else A.tocsc()
        indptr = A_csc.indptr
        indices = A_csc.indices
        nnz = int(indptr[-1]) if indptr.size else 0
        shape = A_csc.shape
        pat = self._pattern
        if pat is not None and pat.matches(shape, nnz, indptr, indices):
            return pat, False
        pat = CSCPattern.from_arrays(shape, nnz, indptr, indices, copy=True)
        self._pattern = pat
        self._matching = None
        return pat, True

    def get_csr_map(self, A) -> tuple[CscToCsrMap, bool]:
        """Return ``(csr_map, pattern_changed)`` for CSC matrix ``A``."""
        pat, changed = self.ensure_pattern(A)
        return pat.csr_map, changed

    def as_csr(self, A, *, out: np.ndarray = None) -> csr_array:
        """Convert ``A`` to canonical CSR using the cached static :class:`CscToCsrMap`."""
        if getattr(A, "format", None) == "csr":
            return A
        A_csc = A if getattr(A, "format", None) == "csc" else A.tocsc()
        csr_map, _ = self.get_csr_map(A_csc)
        return csr_map.to_csr(A_csc, out=out)

    def get_row_matching(self, A, *, work_factor: float = 200.0) -> RowMatching:
        """Compute or reuse MC64 maximum-product row matching for square CSC ``A``."""
        A_csc = A if getattr(A, "format", None) == "csc" else A.tocsc()
        pat, changed = self.ensure_pattern(A_csc)
        if not changed and self._matching is not None:
            return self._matching
        if pat.shape[0] != pat.shape[1]:
            raise ValueError(f"row matching requires a square matrix, got shape {pat.shape}")
        m = compute_row_matching(
            pat.shape[0], pat.indptr, pat.indices, A_csc.data[:pat.nnz], work_factor=work_factor,
        )
        self._matching = m
        return m

    # -- Per-backend state slots -------------------------------------------- #
    def get_state(self, name: str) -> Any:
        """Return the cached state object for backend ``name``, or ``None``."""
        return self._backend_states.get(name)

    def set_state(self, name: str, state: Any) -> None:
        """Store or clear (when ``state is None``) backend ``name``'s state slot."""
        if state is None:
            old = self._backend_states.pop(name, None)
            if old is not None:
                clr = getattr(old, "clear_numeric", None)
                if callable(clr):
                    clr()
        else:
            old = self._backend_states.get(name)
            if old is not None and old is not state:
                clr = getattr(old, "clear_numeric", None)
                if callable(clr):
                    clr()
            self._backend_states[name] = state

    def get_or_create_state(self, name: str, factory: Callable[[], Any]) -> Any:
        """Return existing backend state for ``name`` or initialize it via ``factory``."""
        state = self._backend_states.get(name)
        if state is None:
            state = factory()
            self._backend_states[name] = state
        return state

    @property
    def backend_names(self) -> tuple[str, ...]:
        """Names of backends that currently hold state in this cache."""
        return tuple(self._backend_states.keys())

    # -- Refactorization configuration & diagnostics ------------------------ #
    @property
    def use_refactor(self) -> bool:
        return refactor_enabled() if self._use_refactor is None else self._use_refactor

    @use_refactor.setter
    def use_refactor(self, value: bool | None) -> None:
        self._use_refactor = None if value is None else bool(value)

    @property
    def refactor_min_n(self) -> int:
        return refactor_min_n() if self._refactor_min_n is None else self._refactor_min_n

    @refactor_min_n.setter
    def refactor_min_n(self, value: int | None) -> None:
        self._refactor_min_n = None if value is None else max(0, int(value))

    def reset_stats(self) -> None:
        """Zero all diagnostic counters on :attr:`stats`."""
        self.stats.reset()

    # -- Lifecycle ---------------------------------------------------------- #
    def clear_numeric(self, backend: str = None) -> None:
        """Release pooled numeric handles on all (or the named) backend state."""
        if backend is not None:
            st = self._backend_states.get(backend)
            if st is not None:
                clr = getattr(st, "clear_numeric", None)
                if callable(clr):
                    clr()
            return
        for st in self._backend_states.values():
            clr = getattr(st, "clear_numeric", None)
            if callable(clr):
                clr()

    def reset(self, *, keep_unmatched_symbolic: bool = False) -> None:
        """Drop pooled numeric handles, value-dependent matchings/orderings,
        and per-backend cached analyses.

        When ``keep_unmatched_symbolic=True``, backend states implementing
        ``reset(keep_unmatched_symbolic=True)`` may preserve purely structural
        (value-independent) symbolic analyses, matching the integrator
        modification-protocol contract.
        """
        self._matching = None
        if self._pattern is not None:
            if keep_unmatched_symbolic:
                self._pattern.forget_ro()
            else:
                self._pattern = None
        for name in list(self._backend_states.keys()):
            st = self._backend_states[name]
            rst = getattr(st, "reset", None)
            if callable(rst):
                rst(keep_unmatched_symbolic=keep_unmatched_symbolic)
            else:
                clr = getattr(st, "clear_numeric", None)
                if callable(clr):
                    clr()
                del self._backend_states[name]

    def factor(
        self,
        A,
        tol=None,
        matching=None,
        *,
        backend: str = None,
        use_refactor: bool = None,
        force_check: bool = False,
    ):
        """Factorize sparse matrix ``A`` using this cache."""
        if tol is not None or matching is not None:
            be_name = "klu" if backend is None else backend
            be = get_linsolver_backend(be_name)
            needed = tuple(
                k for k, v in (("tol", tol), ("matching", matching)) if v is not None
            )
            if not _factor_accepts_kwargs(be.factor, needed):
                raise TypeError(
                    f"KLU-specific arguments 'tol'/'matching' are not supported for backend {be_name!r}"
                )
            extra = {}
            if tol is not None:
                extra["tol"] = tol
            if matching is not None:
                extra["matching"] = matching
            return be.factor(
                A, cache=self, use_refactor=use_refactor, force_check=force_check, **extra
            )
        from Solverz.solvers.laesolver import lu_decomposition
        return lu_decomposition(
            A, backend=backend, cache=self,
            use_refactor=use_refactor, force_check=force_check,
        )

    # -- Backward-compatible KLU / SuperLU slot accessors ------------------- #
    @property
    def superlu(self):
        return self._backend_states.get("superlu")

    @superlu.setter
    def superlu(self, value) -> None:
        if value is None:
            self._backend_states.pop("superlu", None)
        else:
            self._backend_states["superlu"] = value

    @property
    def symbolic(self):
        st = self._backend_states.get("klu")
        return None if st is None else st.symbolic

    @symbolic.setter
    def symbolic(self, value) -> None:
        st = self._backend_states.get("klu")
        if value is None:
            if st is not None:
                st.symbolic = None
            return
        if st is None:
            be = _BACKENDS.get("klu")
            if be is None or not hasattr(be, "init_cache_state"):
                be = _BACKENDS.get("klu_ctypes")
            if be is None or not hasattr(be, "init_cache_state"):
                raise RuntimeError("KLU backend is not registered")
            st = be.init_cache_state(self)
        st.symbolic = value
        pat = getattr(value, "pattern", None)
        if isinstance(pat, CSCPattern) and self._pattern is not pat:
            self._pattern = pat
            self._matching = None

    @property
    def _real_pool(self):
        st = self._backend_states.get("klu")
        return () if st is None else st._real_pool

    @property
    def _complex_pool(self):
        st = self._backend_states.get("klu")
        return () if st is None else st._complex_pool

    @property
    def _real_gather_buf(self):
        st = self._backend_states.get("klu")
        return None if st is None else st._real_gather_buf

    @property
    def _complex_gather_buf(self):
        st = self._backend_states.get("klu")
        return None if st is None else st._complex_gather_buf

    def __del__(self):
        try:
            self.clear_numeric()
        except Exception:
            pass
