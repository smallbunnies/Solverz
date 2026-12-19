import numpy as np
from numpy.linalg import norm
from scipy.sparse import csc_array, issparse, linalg as sla

from Solverz.num_api.num_eqn import nDAE
from Solverz.solvers import sparse_ops
from Solverz.solvers.laesolver import CSCPattern, LinearSolverCache, lu_decomposition, solve

from scipy.sparse.linalg import svds

_MAX_DAEIC_MODES = 64


class _DaeIcModeEntry:
    """Cached algebraic submatrix extractor and linear-solver cache for one
    live ``(AlgEqn, AlgVar)`` mode of a DAE mass matrix ``M``."""

    __slots__ = (
        "j_pattern",
        "sub_indptr",
        "sub_indices",
        "gather",
        "sub_shape",
        "lin_cache",
    )

    def __init__(self):
        self.j_pattern: CSCPattern | None = None
        self.sub_indptr: np.ndarray | None = None
        self.sub_indices: np.ndarray | None = None
        self.gather: np.ndarray | None = None
        self.sub_shape: tuple[int, int] | None = None
        self.lin_cache = LinearSolverCache()


def get_daeic_cache(dae) -> dict:
    """Return the per-model ``DaeIc`` mode cache attached to ``dae``."""
    cache = getattr(dae, "_daeic_cache", None)
    if cache is None:
        cache = {}
        try:
            dae._daeic_cache = cache
        except (AttributeError, TypeError):
            pass
    return cache


def _extract_alg_jac(J_full, AlgEqn, AlgVar, entry: _DaeIcModeEntry, submatrix_extractor):
    """Extract ``J_full[AlgEqn, AlgVar]`` using a cached CSC gather map when sparse."""
    if not issparse(J_full):
        return J_full[np.ix_(AlgEqn, AlgVar)]
    J_csc = J_full if getattr(J_full, "format", None) == "csc" else J_full.tocsc()
    if not J_csc.has_canonical_format:
        J_csc = J_csc.copy()
        J_csc.sum_duplicates()
        J_csc.sort_indices()
    if entry.j_pattern is None or not entry.j_pattern.matches_matrix(J_csc):
        entry.j_pattern = CSCPattern.from_csc(J_csc)
        sub_p, sub_i, gather, sub_shape = submatrix_extractor(J_csc, AlgEqn, AlgVar)
        entry.sub_indptr = sub_p
        entry.sub_indices = sub_i
        entry.gather = gather
        entry.sub_shape = sub_shape
        entry.lin_cache.reset(keep_unmatched_symbolic=False)
    sub_data = J_csc.data[entry.gather]
    Jn = csc_array((sub_data, entry.sub_indices, entry.sub_indptr), shape=entry.sub_shape)
    Jn.has_canonical_format = True
    return Jn


def getyp0(dae: nDAE, y0: np.ndarray, t0):

    M = dae.M
    p = dae.p
    F0 = dae.F(t0, y0, p)
    DiffEqn, DiffVar = M.nonzero()

    yp0 = np.zeros_like(y0)

    nonzero_rows = set(DiffEqn)
    nonzero_cols = set(DiffVar)
    Mp = M[list(nonzero_rows), :][:, list(nonzero_cols)]
    yp0[DiffVar] = solve(Mp, F0[DiffEqn])
    return yp0


def DaeIc(dae: nDAE, y0: np.ndarray, t0, rtol):
    """
    Check and solve for more consistent initial values of algebraic variables in DAEs.
    Only supports mass matrix with one-entry in each column/row.

    Caches the algebraic submatrix CSC gather extractor and ``LinearSolverCache``
    per live ``(M_pattern, active_diff_mask, J_pattern)`` (where ``M.nonzero()``
    reflects live ``M.data != 0`` so ``ModeSwitch`` flips switch modes cleanly)
    and reuses the factored Jacobian inside affine-invariant line-search probes.
    """
    M = dae.M
    p = dae.p
    F0 = dae.F(t0, y0, p)
    if issparse(M):
        M_csc = M if getattr(M, "format", None) == "csc" else M.tocsc()
        DiffEqn, DiffVar = M_csc.nonzero()
    else:
        DiffEqn, DiffVar = np.nonzero(M)
    all_idx = np.arange(y0.shape[0], dtype=np.int32)
    AlgVar = np.setdiff1d(all_idx, DiffVar)
    AlgEqn = np.setdiff1d(all_idx, DiffEqn)
    if AlgEqn.size == 0 or norm(F0[AlgEqn]) <= 1e-6:
        return y0

    cache = get_daeic_cache(dae)
    alg_key = (AlgEqn.tobytes(), AlgVar.tobytes())
    entry = cache.get(alg_key)
    if entry is None:
        if len(cache) >= _MAX_DAEIC_MODES:
            cache.pop(next(iter(cache)))
        entry = _DaeIcModeEntry()
        cache[alg_key] = entry

    submatrix_extractor = sparse_ops.get_op("submatrix_extractor")
    F = lambda y_: dae.F(t0, y_, p)
    J = lambda y_: dae.J(t0, y_, p)
    y = y0
    Fn = F0
    for _ in range(15):
        J_full = J(y)
        Jn = _extract_alg_jac(J_full, AlgEqn, AlgVar, entry, submatrix_extractor)
        rhs_alg = -Fn[AlgEqn]
        lu_n = None
        if issparse(Jn):
            try:
                lu_n = lu_decomposition(Jn, cache=entry.lin_cache)
                dY = lu_n.solve(rhs_alg)
            except RuntimeError:
                # Preserve SciPy spsolve warning + NaN on singular sparse blocks
                lu_n = None
                dY = np.atleast_1d(sla.spsolve(Jn, rhs_alg))
        else:
            dY = np.linalg.solve(Jn, rhs_alg)
        nz_idx = np.abs(y[AlgVar]) > np.spacing(t0)  # in case some variables are too small
        res = norm(dY[nz_idx] / y[AlgVar][nz_idx])
        # weak line search with affine-invariant test reusing the factored Jn
        lam = 1.0
        ynew = y.copy()
        for _probe in range(3):
            ynew[AlgVar] = y[AlgVar] + lam * dY
            Fnew = F(ynew)
            if norm(Fnew[AlgEqn]) <= 1e-5 * rtol:
                return ynew
            if lu_n is not None:
                dYnew = lu_n.solve(Fnew[AlgEqn])
            elif issparse(Jn):
                dYnew = np.atleast_1d(sla.spsolve(Jn, Fnew[AlgEqn]))
            else:
                dYnew = np.linalg.solve(Jn, Fnew[AlgEqn])
            resnew = norm(dYnew[nz_idx] / y[AlgVar][nz_idx])
            if resnew < 0.9 * res:
                break
            lam = 0.5 * lam
        y = ynew
        Fn = Fnew
        if resnew <= 1e-3 * rtol:
            return ynew

    raise ValueError("Need Better y0")
