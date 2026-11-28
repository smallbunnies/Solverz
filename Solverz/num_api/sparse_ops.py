"""Pure-NumPy / SciPy fixed-pattern sparse matrix operations.

This module intentionally avoids importing ``numba`` so that ``jit=False``
execution paths and lightweight callers pay zero JIT import overhead.
"""
from __future__ import annotations

import numpy as np
from scipy.sparse import csc_array, _sparsetools

__all__ = [
    "as_scalar",
    "precompute_csc_map",
    "csc_from_map",
    "CooToCsc",
    "csr_matvec_np",
    "csc_matvec_np",
]


def as_scalar(v):
    """Extract the scalar element of a length-1 NumPy array, or pass a Python
    scalar through unchanged. Used by plain-Python chunked dispatchers when
    forwarding scalar parameters to ``@njit`` chunks."""
    return v.flat[0] if isinstance(v, np.ndarray) else v


def precompute_csc_map(row, col, shape):
    """Precompute a fixed COO -> canonical CSC mapping once for a structural pattern.

    Returns ``(indptr, indices, map_idx, has_dups)`` where ``indptr`` and
    ``indices`` are read-only int32 (or int64 if sizes exceed int32) arrays of
    the canonical CSC structure (duplicates merged, rows strictly ascending
    within each column).

    At runtime, :func:`csc_from_map` builds the canonical ``csc_array`` in
    O(nnz) with zero sorting and guarantees a byte-identical sparsity pattern
    across evaluations for KLU symbolic reuse and SuperLU ordering reuse.
    """
    m, n = int(shape[0]), int(shape[1])
    row = np.asarray(row, dtype=np.int64).ravel()
    col = np.asarray(col, dtype=np.int64).ravel()
    if row.shape != col.shape:
        raise ValueError("row and col must have the same length")
    n_coo = row.size
    if n_coo == 0:
        indptr = np.zeros(n + 1, dtype=np.int32)
        indices = np.zeros(0, dtype=np.int32)
        indptr.flags.writeable = False
        indices.flags.writeable = False
        return indptr, indices, np.zeros(0, dtype=np.int64), False

    order = np.lexsort((row, col))
    r_s = row[order]
    c_s = col[order]
    same = np.empty(n_coo, dtype=bool)
    same[0] = False
    same[1:] = (r_s[1:] == r_s[:-1]) & (c_s[1:] == c_s[:-1])
    has_dups = bool(same.any())
    uniq_mask = ~same

    nnz = int(np.count_nonzero(uniq_mask))
    idx_dtype = np.int32 if max(nnz, m, n) < np.iinfo(np.int32).max else np.int64
    csc_indices = np.ascontiguousarray(r_s[uniq_mask], dtype=idx_dtype)
    counts = np.bincount(c_s[uniq_mask], minlength=n)
    csc_indptr = np.zeros(n + 1, dtype=idx_dtype)
    np.cumsum(counts, out=csc_indptr[1:])
    csc_indptr.flags.writeable = False
    csc_indices.flags.writeable = False

    if not has_dups:
        return csc_indptr, csc_indices, np.ascontiguousarray(order, dtype=np.int64), False
    target_sorted = np.cumsum(uniq_mask) - 1
    coo_to_csc = np.empty(n_coo, dtype=np.int64)
    coo_to_csc[order] = target_sorted
    return csc_indptr, csc_indices, coo_to_csc, True


def csc_from_map(data, indptr, indices, map_idx, has_dups, shape):
    """Materialize a canonical :class:`scipy.sparse.csc_array` from COO ``data``
    using a precomputed map from :func:`precompute_csc_map`."""
    data = np.asarray(data)
    nnz = indices.size
    if nnz == 0:
        dtype = data.dtype if data.size else np.float64
        csc_data = np.zeros(0, dtype=dtype)
    elif has_dups:
        if np.iscomplexobj(data):
            csc_data = np.zeros(nnz, dtype=data.dtype)
            np.add.at(csc_data, map_idx, data)
        else:
            csc_data = np.bincount(map_idx, weights=data, minlength=nnz)
    else:
        csc_data = np.ascontiguousarray(data[map_idx])
    mat = csc_array((csc_data, indices, indptr), shape=shape)
    mat.has_canonical_format = True
    return mat


class CooToCsc:
    """Fixed-pattern COO to canonical CSC converter for generated Jacobians.

    The pattern ``(row, col)`` of a generated Jacobian never changes between
    calls, only the values do, so the sort and duplicate merge that
    ``coo_array(...).tocsc()`` repeats at every call are done once here.
    A call gathers fresh values into canonical CSC order and, when the pattern
    has duplicate entries, sums them as SciPy does (issue #160).

    The returned ``csc_array`` shares read-only ``indices`` and ``indptr``
    arrays and sets ``has_canonical_format = True`` directly so downstream
    consumers (SciPy, SuperLU, KLU) skip duplicate/sort scans.
    """

    def __init__(self, row, col, shape):
        m, n = int(shape[0]), int(shape[1])
        self.shape = (m, n)
        indptr, indices, map_idx, has_dups = precompute_csc_map(row, col, self.shape)
        self.indptr = indptr
        self.indices = indices
        self.nnz = int(indices.size)
        self.has_duplicates = has_dups
        if has_dups:
            self.slot, self.order = map_idx, None
        else:
            self.slot, self.order = None, map_idx

    @classmethod
    def from_precomputed(cls, indptr, indices, map_idx, has_dups, shape):
        """Construct a :class:`CooToCsc` directly from a precomputed map
        without repeating the sort or duplicate analysis."""
        obj = cls.__new__(cls)
        obj.shape = (int(shape[0]), int(shape[1]))
        indptr_arr = np.asarray(indptr)
        if indptr_arr.flags.writeable:
            indptr_arr = indptr_arr.copy()
            indptr_arr.flags.writeable = False
        indices_arr = np.asarray(indices)
        if indices_arr.flags.writeable:
            indices_arr = indices_arr.copy()
            indices_arr.flags.writeable = False
        obj.indptr = indptr_arr
        obj.indices = indices_arr
        obj.nnz = int(obj.indices.size)
        obj.has_duplicates = bool(has_dups)
        map_arr = np.asarray(map_idx, dtype=np.int64)
        if obj.has_duplicates:
            obj.slot, obj.order = map_arr, None
        else:
            obj.slot, obj.order = None, map_arr
        return obj

    def to_precomputed(self):
        """Return ``(indptr, indices, map_idx, has_dups, shape)`` suitable for
        serialization and :meth:`from_precomputed`."""
        return (
            self.indptr,
            self.indices,
            self.slot if self.has_duplicates else self.order,
            self.has_duplicates,
            self.shape,
        )

    def __setstate__(self, state):
        self.__dict__.update(state)
        self.indptr.flags.writeable = False
        self.indices.flags.writeable = False

    def __call__(self, data):
        return csc_from_map(
            data,
            self.indptr,
            self.indices,
            self.slot if self.has_duplicates else self.order,
            self.has_duplicates,
            self.shape,
        )


def _match_index_and_value_dtypes(indptr, indices, data, x):
    idx_dtype = np.int64 if (indptr.dtype == np.int64 or indices.dtype == np.int64) else np.int32
    indptr = np.ascontiguousarray(indptr, dtype=idx_dtype)
    indices = np.ascontiguousarray(indices, dtype=idx_dtype)
    val_dtype = np.result_type(data, x, np.float64)
    data = np.ascontiguousarray(data, dtype=val_dtype)
    x = np.ascontiguousarray(x, dtype=val_dtype)
    return indptr, indices, data, x, val_dtype


def csr_matvec_np(indptr, indices, data, x):
    """Pure C/SciPy CSR matrix-vector product ``A @ x`` (no Numba)."""
    indptr, indices, data, x, val_dtype = _match_index_and_value_dtypes(indptr, indices, data, x)
    m = int(indptr.shape[0]) - 1
    n = int(x.shape[0])
    out = np.zeros(m, dtype=val_dtype)
    if m > 0 and data.size > 0:
        _sparsetools.csr_matvec(m, n, indptr, indices, data, x, out)
    return out


def csc_matvec_np(data, indices, indptr, shape, x):
    """Pure C/SciPy CSC matrix-vector product ``A @ x`` matching ``csc_matvec``."""
    indptr, indices, data, x, val_dtype = _match_index_and_value_dtypes(indptr, indices, data, x)
    m, n = int(shape[0]), int(shape[1])
    out = np.zeros(m, dtype=val_dtype)
    if m > 0 and data.size > 0:
        _sparsetools.csc_matvec(m, n, indptr, indices, data, x, out)
    return out
