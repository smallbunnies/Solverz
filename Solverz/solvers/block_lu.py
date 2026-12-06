"""Automatic block-lower-triangular sparse LU solver exploiting invariant rows.

Given a square sparse linear system ``A x = b`` and a boolean mask of rows
whose matrix entries remain constant across solves (e.g., linear/constant
equations in Newton-Raphson iterations or order-k algebraic matrices in
differential-transformation integrators), this module discovers the maximal
constant leading block ``W22`` automatically via maximum bipartite matching
and Tarjan strongly connected components:

    [ W22   0  ] [ x2 ]   [ b2 ]
    [ W32  W33 ] [ x3 ] = [ b3 ]

Three operating modes are selected automatically:
  - ``"const"``: all rows are invariant -> factorizes ``A`` once; subsequent
    :meth:`update` calls perform zero factorizations.
  - ``"block"``: a nontrivial constant leading block ``W22`` of at least
    ``min_split`` rows exists -> factorizes ``W22`` once up front and updates
    and factorizes only the smaller ``W33`` on each :meth:`update` using
    precomputed O(nnz) CSC data gather arrays.
  - ``"full"``: falls back transparently to full-matrix ``lu_decomposition``.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sps
from scipy.sparse.csgraph import connected_components, maximum_bipartite_matching

from Solverz.solvers.laesolver import KLUCache, lu_decomposition

__all__ = ["BlockTriangularSolver", "_submatrix_gather"]


def _submatrix_gather(A_csc: sps.csc_array, rows: np.ndarray, cols: np.ndarray):
    """Precompute canonical CSC structure + 1-D gather array into ``A_csc.data``
    for ``A_csc[rows][:, cols]``, so later updates refresh ``sub.data`` in one
    vectorized gather."""
    n_rows = A_csc.shape[0]
    row_map = np.full(n_rows, -1, dtype=np.int32)
    row_map[rows] = np.arange(rows.size, dtype=np.int32)

    sub_indptr = np.zeros(cols.size + 1, dtype=np.int32)
    sub_indices_list = []
    gather_list = []
    for j_new, c_orig in enumerate(cols):
        lo, hi = int(A_csc.indptr[c_orig]), int(A_csc.indptr[c_orig + 1])
        r_orig = A_csc.indices[lo:hi]
        mapped = row_map[r_orig]
        keep = np.flatnonzero(mapped >= 0)
        if keep.size:
            sub_r = mapped[keep]
            src_idx = lo + keep
            order = np.argsort(sub_r)
            sub_indices_list.append(sub_r[order])
            gather_list.append(src_idx[order])
        sub_indptr[j_new + 1] = sub_indptr[j_new] + keep.size

    if sub_indices_list:
        sub_indices = np.concatenate(sub_indices_list).astype(np.int32, copy=False)
        gather = np.concatenate(gather_list).astype(np.int64, copy=False)
    else:
        sub_indices = np.zeros(0, dtype=np.int32)
        gather = np.zeros(0, dtype=np.int64)
    sub_indptr.flags.writeable = False
    sub_indices.flags.writeable = False
    return sub_indptr, sub_indices, gather, (rows.size, cols.size)


class BlockTriangularSolver:
    """Factorize and solve ``A x = b`` exploiting constant row blocks when present."""

    def __init__(
        self,
        A0,
        const_row_mask=None,
        backend=None,
        cache=None,
        min_split: int = 32,
        *,
        tier1_row_mask=None,
    ):
        if const_row_mask is None:
            const_row_mask = tier1_row_mask
        A0 = A0.tocsc()
        if not A0.has_canonical_format:
            A0.sum_duplicates()
            A0.sort_indices()
        self.n = A0.shape[0]
        self.backend = backend
        self.cache = cache if cache is not None else KLUCache()
        self.mode = "full"
        self.n_const_rows = 0
        self.lu_full = None
        self.lu22 = None
        self.lu33 = None
        self._cache33 = KLUCache()
        self._indptr = A0.indptr.copy()
        self._indices = A0.indices.copy()

        if const_row_mask is None or self.n == 0:
            self.lu_full = lu_decomposition(A0, backend=backend, cache=self.cache)
            return

        const_mask = np.asarray(const_row_mask, dtype=bool)
        if const_mask.size != self.n:
            self.lu_full = lu_decomposition(A0, backend=backend, cache=self.cache)
            return

        if bool(const_mask.all()):
            self.mode = "const"
            self.n_const_rows = self.n
            self.lu_full = lu_decomposition(A0, backend=backend, cache=self.cache)
            return

        if int(const_mask.sum()) >= min_split:
            R2, C2, R3, C3 = self._discover_block_partition(A0, const_mask)
            if R2 is not None and R2.size >= min_split and R3.size > 0:
                self.mode = "block"
                self.n_const_rows = int(R2.size)
                self.R2, self.C2, self.R3, self.C3 = R2, C2, R3, C3
                self._w22_spec = _submatrix_gather(A0, R2, C2)
                self._w32_spec = _submatrix_gather(A0, R3, C2)
                self._w33_spec = _submatrix_gather(A0, R3, C3)
                W22 = self._build_sub(A0.data, self._w22_spec)
                self._W32 = self._build_sub(A0.data, self._w32_spec)
                W33 = self._build_sub(A0.data, self._w33_spec)
                self.lu22 = lu_decomposition(W22, backend=backend, cache=KLUCache())
                self.lu33 = lu_decomposition(W33, backend=backend, cache=self._cache33)
                return

        self.lu_full = lu_decomposition(A0, backend=backend, cache=self.cache)

    @staticmethod
    def _build_sub(a_data, spec):
        indptr, indices, gather, shape = spec
        mat = sps.csc_array(
            (np.ascontiguousarray(a_data[gather]), indices, indptr),
            shape=shape,
        )
        mat.has_canonical_format = True
        return mat

    @staticmethod
    def _discover_block_partition(A0: sps.csc_array, const_mask: np.ndarray):
        n = A0.shape[0]
        A_csr = A0.tocsr()
        pat = sps.csr_array(
            (np.ones(A_csr.nnz, dtype=np.int8), A_csr.indices, A_csr.indptr),
            shape=A_csr.shape,
        )
        match = maximum_bipartite_matching(pat, perm_type="column")
        if np.any(match < 0):
            return None, None, None, None

        inv_match = np.empty(n, dtype=np.int64)
        inv_match[match] = np.arange(n, dtype=np.int64)
        dep_cols = inv_match[A_csr.indices]
        G = sps.csr_array(
            (np.ones(dep_cols.size, dtype=np.int8), dep_cols, A_csr.indptr),
            shape=(n, n),
        )
        n_comp, labels = connected_components(G, directed=True, connection="strong")

        comp_const = np.ones(n_comp, dtype=bool)
        for r in range(n):
            if not const_mask[r]:
                comp_const[labels[r]] = False

        out_adj = [set() for _ in range(n_comp)]
        for r in range(n):
            u = int(labels[r])
            lo, hi = int(G.indptr[r]), int(G.indptr[r + 1])
            for idx in range(lo, hi):
                v = int(labels[G.indices[idx]])
                if v != u:
                    out_adj[u].add(v)

        const_comp = comp_const.copy()
        changed = True
        while changed:
            changed = False
            for u in range(n_comp):
                if const_comp[u]:
                    for v in out_adj[u]:
                        if not const_comp[v]:
                            const_comp[u] = False
                            changed = True
                            break

        is_r2 = const_comp[labels]
        R2 = np.flatnonzero(is_r2)
        if R2.size == 0 or R2.size == n:
            return None, None, None, None
        C2 = match[R2]
        R3 = np.flatnonzero(~is_r2)
        C3 = match[R3]

        c3_mask = np.zeros(n, dtype=bool)
        c3_mask[C3] = True
        for r in R2:
            lo, hi = int(A_csr.indptr[r]), int(A_csr.indptr[r + 1])
            if np.any(c3_mask[A_csr.indices[lo:hi]]):
                return None, None, None, None
        return R2, C2, R3, C3

    def update(self, A_csc) -> int:
        """Update factorization for a new matrix ``A_csc``.

        Returns the number of LU factorizations performed (0 in ``"const"`` mode,
        1 in ``"block"`` or ``"full"`` mode).
        """
        if self.mode == "const":
            return 0
        A_csc = A_csc.tocsc()
        if not A_csc.has_canonical_format:
            A_csc.sum_duplicates()
            A_csc.sort_indices()
        if self.mode == "block":
            if (A_csc.indptr.shape == self._indptr.shape
                    and np.array_equal(A_csc.indptr, self._indptr)
                    and np.array_equal(A_csc.indices, self._indices)):
                self._W32 = self._build_sub(A_csc.data, self._w32_spec)
                W33 = self._build_sub(A_csc.data, self._w33_spec)
                self.lu33 = None
                self.lu33 = lu_decomposition(W33, backend=self.backend, cache=self._cache33)
                return 1
            self.mode = "full"
            self.lu_full = None
            self.lu_full = lu_decomposition(A_csc, backend=self.backend, cache=self.cache)
            return 1
        self.lu_full = None
        self.lu_full = lu_decomposition(A_csc, backend=self.backend, cache=self.cache)
        return 1

    def solve(self, rhs: np.ndarray) -> np.ndarray:
        """Solve ``A x = rhs``."""
        if self.mode != "block":
            return self.lu_full.solve(rhs)
        rhs = np.asarray(rhs)
        if rhs.ndim == 0 or rhs.shape[0] != self.n:
            raise ValueError(f"rhs leading dimension must be {self.n}, got shape {rhs.shape}")
        x2 = self.lu22.solve(rhs[self.R2])
        rhs3 = rhs[self.R3] - self._W32 @ x2
        x3 = self.lu33.solve(rhs3)
        out = np.empty((self.n,) + rhs.shape[1:], dtype=np.result_type(x2, x3))
        out[self.C2] = x2
        out[self.C3] = x3
        return out
