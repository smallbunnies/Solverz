"""The iteration matrix ``W = M - (dt*gamma) J`` of an integration: its
assembly, its factorization and its solves."""
import numpy as np
from scipy.linalg.lapack import dgetrf, dgetrs
from scipy.sparse import csc_array, diags_array

# MATCHING_MIN_N is read as an attribute at the time of use, since
# set_klu_matching rebinds it
import Solverz.solvers.klu_backend as klu_backend
from Solverz.solvers.klu_backend import KLUCache, klu_decomposition, klu_matching_enabled
from Solverz.solvers.laesolver import lu_decomposition, model_cache
from Solverz.solvers.pencil import (
    _InputPattern,
    _UnionPattern,
    _assemble_w,
    _csc_float64,
    _equal_pattern,
    _keys,
    _same_memory,
)
from Solverz.integrator.algorithm import StepFailure

__all__ = []


class IterationMatrix:
    """Assembles and factorizes ``W = M - (dt*gamma) J`` for one integration.

    In the legacy-compatible configuration, and in the default one for a
    dense ``M`` or ``J`` or a sparse one in another format than CSC, the
    assembly is the operation chain of legacy Rodas, so the matrix handed
    to the factorization is the legacy one bit for bit, including three
    effects that depend on the values. SciPy drops exact zeros in the
    subtraction and in the row scaling, so the pattern of ``W`` can change
    from step to step. The row scaling emits the row indices of each column
    in descending order, which KLU receives unsorted and compares verbatim
    when it decides whether to reuse its analysis; KLU's factors depend on
    that order, so no assembly that sorts them is used in this
    configuration. A row whose largest entry is zero gets an infinite scale,
    and the factorization or the solve then fails or returns non-finite
    values.

    In the default configuration a sparse ``W`` with float64 CSC ``M`` and
    ``J`` is assembled by ``_assemble_w`` on the union of the patterns of
    ``M`` and ``J`` (``fixed_pattern``). The chain spends 6 to 40 us in each
    SciPy operation, 146 to 570 us per assembly on the benchmark models of 28
    to 10 000 unknowns, against 6.5 to 46 us here, of which 5 us build the
    ``csc_array``. The kernel performs the operations of the chain in their
    order, so every entry that the chain stores has the same bits and every
    entry that it drops is an explicit zero; ``rscale`` is the same, ``inf``
    for a zero row included. The pattern of ``W`` is then fixed, and the
    factorization receives sorted rows and the explicit zeros, so its last
    bits differ from legacy's under KLU, whose factors depend on the order of
    the rows within a column; the KLU analysis and the SuperLU ordering are
    computed once per pattern instead of whenever a value becomes exactly
    zero. The first assembly in a process in which no Numba function has run
    yet also starts Numba, about 0.1 s from a filled cache. The chain is not
    taken until then, since the last bits of a run would then depend on what
    the process ran before it.

    The pattern is checked at every assembly. ``M`` and ``J`` with the
    read-only arrays of the previous assembly, as every Jacobian of a rendered
    model has, are recognized by memory; writeable arrays and other arrays are
    compared by value, and a different pattern, as a user's ``J`` may return,
    rebuilds the union. ``M.data`` is read at every assembly, so a value
    changed by the modification protocol enters the next ``W``; ``reset``
    makes the next assembly compare both patterns by value, since the protocol
    may also have changed the arrays of ``M`` in place.

    Buffers. Every assembly writes a new data array and a new ``rscale``. A
    factorization keeps its ``rscale`` for its solves, and the KLU object
    holds the data array it factorized; several factorizations are alive
    within one attempt, one per distinct ``gamma``, and the Newton iteration
    of ``implicit`` keeps one across its iterations, so an array shared
    between assemblies would be overwritten under a live factorization, the
    defect of #187. The two allocations cost 0.2 us. The read-only ``indices``
    and ``indptr`` of the pattern are shared by every ``W`` of the call: ``W``
    is flagged canonical, which it is, so ``sum_duplicates`` and
    ``sort_indices``, which ``sp_decomposition`` and ``splu`` call and which
    would sort in place, return at once; KLU and SuperLU only read them; and
    any write raises instead of changing the pattern of another ``W``.

    ``J`` is never modified: either assembly only reads it and hands only the
    scaled matrix to a backend. The Jacobians of a rendered model share one
    ``indices`` and one ``indptr`` array.

    ``backend`` is the backend resolved once for the call. ``cache`` is the
    call's ``KLUCache``; it carries the KLU analysis, or the SuperLU column
    ordering, from one factorization of the call to the next of the same
    pattern. In the legacy-compatible configuration it starts empty, as in
    legacy Rodas. In the default configuration it starts with the KLU
    analysis that ``model_cache(dae)`` holds, if that analysis contains no
    row matching and the current setting would compute none for this size,
    and every analysis without a matching that a factorization makes is
    stored back there. Such an analysis depends only on the pattern, so it
    gives the bits of a fresh one. An analysis with a matching depends on
    the values of the matrix that triggered it, and the SuperLU ordering
    can break an exact pivot tie on another row than COLAMD does, so
    neither leaves the call: a call's result never depends on the calls
    made before it.

    A failed factorization or solve raises ``StepFailure``, which rejects the
    attempt. ``ndecomp`` counts every factorization that succeeds and
    ``nsolve`` every solve that succeeds. A dense ``W`` is factorized once by
    LAPACK in the default configuration, and goes to the legacy
    ``dense_decomposition`` in the legacy-compatible one, whose ``solve``
    runs ``np.linalg.solve`` and so repeats the factorization at every
    solve.
    """

    __slots__ = ('backend', 'cache', 'shared', 'legacy', 'fixed_pattern', 'n', 'stats', 'rscale_to_dense',
                 '_scaled', '_pattern', '_last_dtgamma')

    def __init__(self, integ):
        self.backend = integ.opts.linsolver
        self.legacy = legacy = integ.opts.legacy_compat
        # Default adaptive runs pass force_check=True on rejections and >5x
        # step-size jumps while keeping rcond checked on every refactor, so
        # checking O(nnz) rgrowth every 5 refactors avoids redundant scans on
        # smooth steps. Legacy mode keeps rgrowth_check_every=1 for bit-parity.
        self.cache = KLUCache() if legacy else KLUCache(rgrowth_check_every=5)
        self.fixed_pattern = not legacy
        self.shared = None
        self.n = n = integ.n
        if not legacy:
            self.shared = model_cache(integ.dae)
            sym = self.shared.symbolic
            if (sym is not None and not sym._matched
                    and not (klu_matching_enabled() and n >= klu_backend.MATCHING_MIN_N)):
                self.cache.symbolic = sym
        self.stats = integ.stats
        # Whether the row maxima of W come back sparse is fixed for a call,
        # so it is decided once, on the first assembly, as legacy decides it.
        self.rscale_to_dense = None
        # The scaled right-hand side, consumed by the backend before a solve
        # returns, so the factorizations of a call share it.
        self._scaled = np.empty(integ.n)
        self._pattern = None
        self._last_dtgamma = None

    def reset(self):
        """Return the cache to the state from which a new call starts, after
        the model changed within the call.

        Pooled KLU numeric handles and the SuperLU ordering are dropped, and so
        is a KLU analysis that holds a row matching, which depends on the
        values of the matrix that triggered it; an analysis without a matching
        depends only on the pattern and is kept. A run changed at ``t1`` is
        then byte-equal to two calls split at ``t1``, on either backend. The
        next assembly compares the patterns of ``M`` and ``J`` by value.
        """
        self.cache.reset(keep_unmatched_symbolic=True)
        self._last_dtgamma = None
        if self._pattern is not None:
            self._pattern.m.forget()
            self._pattern.j.forget()

    def build(self, M, J, dt, gamma):
        """``(Wm, rscale, dtgamma)``: the row-scaled matrix ``diag(rscale) (M -
        (dt*gamma) J)``, the row scaling and ``dt * gamma``."""
        dtgamma = dt * gamma
        n = self.n
        if self.fixed_pattern and _csc_float64(M, n) and _csc_float64(J, n):
            pat = self._pattern
            if pat is None or not (pat.m.holds(M, _equal_pattern) and pat.j.holds(J, _equal_pattern)):
                pat = self._pattern = _UnionPattern(M, J, n)
            m_val, j_val = M.data, J.data
            # the kernel does not check its bounds
            if m_val.shape[0] < pat.m_slot.shape[0] or j_val.shape[0] < pat.j_slot.shape[0]:
                raise ValueError("the data of M or J holds fewer entries than its pattern")
            w = np.empty(pat.indices.shape[0])
            rscale = np.empty(n)
            _assemble_w(pat.m_slot, m_val, pat.j_slot, j_val, float(dtgamma), pat.indices, pat.j_dup,
                        pat.j_sum, w, rscale)
            Wm = csc_array((w, pat.indices, pat.indptr), shape=(n, n))
            Wm.has_canonical_format = True
            return Wm, rscale, dtgamma
        Miter = M - dtgamma * J
        row_max = np.max(np.abs(Miter), axis=1)
        if self.rscale_to_dense is None:
            self.rscale_to_dense = hasattr(row_max, 'toarray')
        if self.rscale_to_dense:
            row_max = row_max.toarray()
        rscale = (1.0 / np.asarray(row_max)).ravel()
        Wm = diags_array(rscale, format='csc') @ Miter
        return Wm, rscale, dtgamma

    def factorize(self, M, J, dt, gamma, *, rejected: bool = False):
        """Assemble ``W`` and factorize it with the call's backend and cache."""
        Wm, rscale, dtgamma = self.build(M, J, dt, gamma)
        force_check = False
        if not self.legacy:
            prev = self._last_dtgamma
            cur = abs(float(dtgamma))
            ratio_jump = False
            if prev is not None:
                ratio_jump = (prev == 0.0 and cur != 0.0) or (prev > 0.0 and (cur / prev > 5.0 or cur / prev < 0.2))
            self._last_dtgamma = cur
            force_check = bool(rejected) or ratio_jump
        try:
            if not self.legacy and isinstance(Wm, np.ndarray):
                lu = DenseLU(Wm)
            else:
                lu = lu_decomposition(Wm, backend=self.backend, cache=self.cache, force_check=force_check)
        except (RuntimeError, np.linalg.LinAlgError) as e:
            raise StepFailure(f"the factorization of W failed: {e}") from e
        shared = self.shared
        if shared is not None and isinstance(lu, klu_decomposition) and not lu.symbolic._matched:
            shared.symbolic = lu.symbolic
        self.stats.ndecomp += 1
        return Factorization(self, lu, rscale, dtgamma)


class DenseLU:
    """The LU factors of a dense ``W`` from one LAPACK ``getrf``, solved with ``getrs``.

    The legacy dense path runs ``np.linalg.solve`` at every solve and so
    factorizes ``W`` once per stage. A zero pivot, or any other nonzero
    ``info``, raises ``LinAlgError``.
    """

    __slots__ = ('lu', 'piv')

    def __init__(self, A):
        lu, piv, info = dgetrf(np.asarray(A))
        if info != 0:
            raise np.linalg.LinAlgError(f"getrf returned info = {info}")
        self.lu = lu
        self.piv = piv

    def solve(self, b):
        return self.solve_into(b, np.empty(self.lu.shape[0]))

    def solve_into(self, b, out):
        """Solve into ``out``, a C-contiguous float64 vector that does not share memory with ``b``."""
        np.copyto(out, b)
        # a contiguous vector is solved in place, without the copy getrs makes otherwise
        x, info = dgetrs(self.lu, self.piv, out, overwrite_b=True)
        if info != 0:
            raise np.linalg.LinAlgError(f"getrs returned info = {info}")
        if x is not out:
            np.copyto(out, x)
        return out


class Factorization:
    """The factorization of one ``W``: ``rscale``, ``dtgamma`` and ``solve``.

    ``lu`` is the backend's factorization of the row-scaled matrix.
    """

    __slots__ = ('lu', 'rscale', 'dtgamma', '_owner', '_into')

    def __init__(self, owner, lu, rscale, dtgamma):
        self._owner = owner
        self.lu = lu
        self.rscale = rscale
        self.dtgamma = dtgamma
        self._into = lu.solve_into if isinstance(lu, (klu_decomposition, DenseLU)) else None

    def solve(self, b, out=None):
        """Solve ``W x = b``; into ``out`` when it is given, else into a new array.

        ``b`` is scaled by ``rscale`` into the scratch buffer of the
        ``IterationMatrix``, which all its factorizations share and which the
        backend consumes before the solve returns; this gives the bits of
        legacy's ``rscale * rhs`` without an allocation, and the scaled system
        is solved. The result is byte-equal with and without ``out``, and
        ``out`` may be ``b`` itself. KLU and the dense LAPACK factors solve in
        place in ``out``; SuperLU and the legacy dense path return a new
        array, which is copied into ``out``.
        ``out`` must be a writeable C-contiguous float64 vector of length
        ``n``, otherwise ``ValueError``: a strided view, such as a column of a
        C-ordered stage matrix, cannot be handed to ``klu_solve``.
        """
        owner = self._owner
        n = owner.n
        if np.shape(b) != (n,):
            raise ValueError(f"b must be a vector of length {n}, not of shape {np.shape(b)}")
        if out is not None and not (isinstance(out, np.ndarray) and out.dtype == np.float64
                                    and out.shape == (n,) and out.flags.c_contiguous
                                    and out.flags.writeable):
            raise ValueError(f"out must be a writeable C-contiguous float64 vector of length {n}; "
                             f"solve into a buffer of that form and copy a strided target from it")
        scaled = np.multiply(self.rscale, b, out=owner._scaled)
        try:
            if self._into is not None:
                if out is None:
                    out = np.empty(n)
                self._into(scaled, out)
            else:
                x = self.lu.solve(scaled)
                if out is None:
                    out = x
                else:
                    np.copyto(out, x)
        except (RuntimeError, np.linalg.LinAlgError) as e:
            raise StepFailure(f"the solve with W failed: {e}") from e
        owner.stats.nsolve += 1
        return out
