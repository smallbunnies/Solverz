"""Optional SuiteSparse KLU sparse-LU backend.

Pure-Python ``ctypes`` binding to an already-installed ``libklu`` (SuiteSparse).
There is no build step: the shared library is ``dlopen``-ed at runtime, so
Solverz stays a pure-Python package and KLU is an *optional* backend that
activates only when ``libklu`` is found. When it is absent (or its ABI does not
match), :data:`KLU_AVAILABLE` is ``False`` and callers fall back to scipy
SuperLU.

KLU's symbolic factorization (BTF + AMD ordering) depends only on the matrix
*sparsity pattern*, which is invariant across a Solverz integration: the code
generator bakes fixed coordinate arrays, so only the values change with
``t / y / p``. :class:`klu_decomposition` therefore accepts a previously
computed :class:`KLUSymbolic` and reuses it (calling ``klu_factor`` with the
cached ordering), which is the regime that makes KLU roughly twice as fast as
SuperLU on power-system / IEGS Jacobians.

When a :class:`KLUCache` is supplied and in-place refactorization is enabled
(the default, controlled by ``use_refactor`` / :func:`set_klu_refactor` /
:class:`klu_refactor`), the cache also pools idle ``klu_numeric*`` handles
(separately for real and complex matrices) and calls ``klu_refactor`` /
``klu_z_refactor`` to reuse both the symbolic ordering and the numeric pivot
sequence without C heap allocations or pivot search. Every refactorization is
guarded against non-finite inputs, non-OK KLU status (including zero pivots),
ill-conditioning (``klu_rcond`` / ``klu_z_rcond``), and pivot growth
(``klu_rgrowth`` / ``klu_z_rgrowth``); on any guard failure the stale numeric
handle is freed and the call transparently re-pivots via full ``klu_factor`` /
``klu_z_factor``. Returned decomposition objects hold exclusive ownership of
their ``klu_numeric*`` while alive, so multiple live factorizations from the
same cache never alias or overwrite one another.

Before the symbolic analysis the rows are permuted by the maximum-product
matching of :mod:`Solverz.solvers.matching`, so that every column has its
largest entry, or an entry close to it, on the diagonal, and the block
triangular form is switched off so that KLU keeps that diagonal as its pivot
sequence. KLU's own transversal is blind to the magnitudes, and for a Jacobian
whose structural diagonal is empty, which every LoopEqn model produces, the
AMD ordering of that arbitrary matching can carry several times the fill of
the matched one; on the SolUtil power flow of MATPOWER case_ACTIVSg70k the
factorization drops from 1.3 s to 52 ms. The permutation is part of the cached
:class:`KLUSymbolic`, and :meth:`klu_decomposition.solve` applies it to the
right-hand side, so callers see the same interface as before. Systems below
``MATCHING_MIN_N`` unknowns (1000 by default) keep KLU's own transversal,
since the fixed cost of the matching exceeds their whole factorization. Set
the environment variable ``SOLVERZ_KLU_MATCHING=0`` or call
:func:`set_klu_matching` to fall back to KLU's own transversal everywhere.

Real matrices use :class:`klu_decomposition`; complex128 matrices use
:class:`klu_z_decomposition` when ``libklu`` exports the ``klu_z_*`` symbols
(:data:`KLU_Z_AVAILABLE`). Both classes share :class:`KLUSymbolic` so real and
complex shifted pencils of the same sparsity pattern (as in Radau IIA(5) or
Matrix Padé) analyze the pattern once. When ``klu_z_*`` is absent,
``lu_decomposition`` routes complex systems to SciPy SuperLU.

Set the environment variable ``SOLVERZ_LIBKLU`` to point at a specific
``libklu`` if automatic discovery does not find it.
"""
from __future__ import annotations

import contextvars
import ctypes
import ctypes.util
import math
import os
import weakref
from ctypes import (
    Structure, POINTER, byref,
    c_double, c_int, c_int32, c_size_t, c_void_p,
)

import numpy as np

__all__ = [
    "KLU_AVAILABLE",
    "KLU_Z_AVAILABLE",
    "KLU_REFACTOR_AVAILABLE",
    "KLU_Z_REFACTOR_AVAILABLE",
    "KLU_RCOND_AVAILABLE",
    "KLU_Z_RCOND_AVAILABLE",
    "KLU_RGROWTH_AVAILABLE",
    "KLU_Z_RGROWTH_AVAILABLE",
    "libklu_path",
    "klu_decomposition",
    "klu_z_decomposition",
    "KLUSymbolic",
    "KLUCache",
    "KLUCacheStats",
    "set_klu_matching",
    "klu_matching_enabled",
    "set_klu_refactor",
    "klu_refactor_enabled",
    "klu_refactor",
]

# Row matching before the KLU ordering (see the module docstring). Off when
# the environment variable is "0"; toggled at runtime by set_klu_matching.
# Below MATCHING_MIN_N unknowns the matching is skipped: its fixed cost of
# 0.1 to 0.5 ms per pattern exceeds the whole factorization of such systems,
# and the fill it saves there is negligible. Measured gains start around
# 2 000 unknowns and reach a factor of 8 in the Newton solve at 140 000.
_MATCHING = os.environ.get("SOLVERZ_KLU_MATCHING", "1").strip() != "0"
MATCHING_MIN_N = int(os.environ.get("SOLVERZ_KLU_MATCHING_MIN_N", "1000"))

# Global/context-scoped switch for in-place klu_refactor / klu_z_refactor.
# Default is True (overridable via SOLVERZ_KLU_REFACTOR=0, set_klu_refactor,
# the klu_refactor context manager, or per-cache use_refactor=False).
_REFACTOR = contextvars.ContextVar(
    "solverz_klu_refactor",
    default=os.environ.get("SOLVERZ_KLU_REFACTOR", "1").strip() != "0",
)


def set_klu_matching(enabled: bool, min_n: int = None) -> None:
    """Enable or disable the maximum-product row matching before the KLU
    symbolic analysis, and optionally set the smallest number of unknowns it
    applies to. Takes effect for the next symbolic analysis; a cached
    :class:`KLUSymbolic` keeps the setting it was built with."""
    global _MATCHING, MATCHING_MIN_N
    _MATCHING = bool(enabled)
    if min_n is not None:
        MATCHING_MIN_N = int(min_n)


def klu_matching_enabled() -> bool:
    return _MATCHING


def set_klu_refactor(enabled: bool) -> None:
    """Enable or disable in-place ``klu_refactor`` / ``klu_z_refactor`` for
    caches that do not specify an explicit ``use_refactor`` flag."""
    _REFACTOR.set(bool(enabled))


def klu_refactor_enabled() -> bool:
    """Return whether in-place ``klu_refactor`` is globally enabled."""
    return bool(_REFACTOR.get())


class klu_refactor:
    """Context manager scoping in-place ``klu_refactor`` enablement::

        with klu_refactor(False):
            sol = Rodas4()(dae, tspan, y0)
    """

    def __init__(self, enabled: bool):
        self.enabled = bool(enabled)
        self._token = None

    def __enter__(self):
        self._token = _REFACTOR.set(self.enabled)
        return self

    def __exit__(self, *exc):
        _REFACTOR.reset(self._token)
        return False


# --------------------------------------------------------------------------- #
# Library discovery + dlopen (runtime only, no compilation)
# --------------------------------------------------------------------------- #
def _load_libklu():
    cands = []
    env = os.environ.get("SOLVERZ_LIBKLU")
    if env:
        cands.append(env)
    found = ctypes.util.find_library("klu")
    if found:
        cands.append(found)
    cands += [
        "libklu.so", "libklu.dylib", "klu.dll",
        "/opt/homebrew/lib/libklu.dylib", "/usr/local/lib/libklu.dylib",
        "/usr/local/lib/libklu.so", "/usr/lib/libklu.so",
    ]
    for c in cands:
        if not c:
            continue
        try:
            return ctypes.CDLL(c), c
        except OSError:
            continue
    return None, None


_lib, libklu_path = _load_libklu()
KLU_AVAILABLE = _lib is not None


# --------------------------------------------------------------------------- #
# klu_common: 24 fields, native alignment (mirrors klu.h)
# --------------------------------------------------------------------------- #
class _kluCommon(Structure):
    _fields_ = [
        ("tol", c_double), ("memgrow", c_double), ("initmem_amd", c_double),
        ("initmem", c_double), ("maxwork", c_double),
        ("btf", c_int), ("ordering", c_int), ("scale", c_int),
        ("user_order", c_void_p), ("user_data", c_void_p),
        ("halt_if_singular", c_int), ("status", c_int), ("nrealloc", c_int),
        ("structural_rank", c_int32), ("numerical_rank", c_int32),
        ("singular_col", c_int32), ("noffdiag", c_int32),
        ("flops", c_double), ("rcond", c_double), ("condest", c_double),
        ("rgrowth", c_double), ("work", c_double),
        ("memusage", c_size_t), ("mempeak", c_size_t),
    ]


_KLU_OK = 0
_KLU_SINGULAR = 1
_DEFAULT_KLU_TOL = 0.001

KLU_REFACTOR_AVAILABLE = False
KLU_RCOND_AVAILABLE = False
KLU_RGROWTH_AVAILABLE = False

if KLU_AVAILABLE:
    _lib.klu_defaults.argtypes = [POINTER(_kluCommon)]
    _lib.klu_defaults.restype = c_int
    _lib.klu_analyze.argtypes = [c_int32, POINTER(c_int32), POINTER(c_int32), POINTER(_kluCommon)]
    _lib.klu_analyze.restype = c_void_p
    _lib.klu_factor.argtypes = [POINTER(c_int32), POINTER(c_int32), POINTER(c_double), c_void_p, POINTER(_kluCommon)]
    _lib.klu_factor.restype = c_void_p
    _lib.klu_solve.argtypes = [c_void_p, c_void_p, c_int32, c_int32, POINTER(c_double), POINTER(_kluCommon)]
    _lib.klu_solve.restype = c_int
    _lib.klu_free_symbolic.argtypes = [POINTER(c_void_p), POINTER(_kluCommon)]
    _lib.klu_free_symbolic.restype = c_int
    _lib.klu_free_numeric.argtypes = [POINTER(c_void_p), POINTER(_kluCommon)]
    _lib.klu_free_numeric.restype = c_int

    # Validate the struct layout once: klu_defaults must return KLU's documented
    # defaults. A mismatch means our ABI mirror is wrong for this build -> disable.
    _c = _kluCommon()
    _lib.klu_defaults(byref(_c))
    if not (_c.tol == 0.001 and _c.btf == 1 and _c.ordering == 0 and _c.scale == 2):
        KLU_AVAILABLE = False
    else:
        _DEFAULT_KLU_TOL = float(_c.tol)
        if hasattr(_lib, "klu_refactor"):
            _lib.klu_refactor.argtypes = [
                POINTER(c_int32), POINTER(c_int32), POINTER(c_double),
                c_void_p, c_void_p, POINTER(_kluCommon),
            ]
            _lib.klu_refactor.restype = c_int
            KLU_REFACTOR_AVAILABLE = True
        if hasattr(_lib, "klu_rcond"):
            _lib.klu_rcond.argtypes = [c_void_p, c_void_p, POINTER(_kluCommon)]
            _lib.klu_rcond.restype = c_int
            KLU_RCOND_AVAILABLE = True
        if hasattr(_lib, "klu_rgrowth"):
            _lib.klu_rgrowth.argtypes = [
                POINTER(c_int32), POINTER(c_int32), POINTER(c_double),
                c_void_p, c_void_p, POINTER(_kluCommon),
            ]
            _lib.klu_rgrowth.restype = c_int
            KLU_RGROWTH_AVAILABLE = True

KLU_Z_AVAILABLE = False
KLU_Z_REFACTOR_AVAILABLE = False
KLU_Z_RCOND_AVAILABLE = False
KLU_Z_RGROWTH_AVAILABLE = False

if (KLU_AVAILABLE and hasattr(_lib, "klu_z_factor")
        and hasattr(_lib, "klu_z_solve") and hasattr(_lib, "klu_z_free_numeric")):
    try:
        _lib.klu_z_factor.argtypes = [
            POINTER(c_int32), POINTER(c_int32), POINTER(c_double), c_void_p, POINTER(_kluCommon),
        ]
        _lib.klu_z_factor.restype = c_void_p
        _lib.klu_z_solve.argtypes = [
            c_void_p, c_void_p, c_int32, c_int32, POINTER(c_double), POINTER(_kluCommon),
        ]
        _lib.klu_z_solve.restype = c_int
        _lib.klu_z_free_numeric.argtypes = [POINTER(c_void_p), POINTER(_kluCommon)]
        _lib.klu_z_free_numeric.restype = c_int
        KLU_Z_AVAILABLE = True
        if hasattr(_lib, "klu_z_refactor"):
            _lib.klu_z_refactor.argtypes = [
                POINTER(c_int32), POINTER(c_int32), POINTER(c_double),
                c_void_p, c_void_p, POINTER(_kluCommon),
            ]
            _lib.klu_z_refactor.restype = c_int
            KLU_Z_REFACTOR_AVAILABLE = True
        if hasattr(_lib, "klu_z_rcond"):
            _lib.klu_z_rcond.argtypes = [c_void_p, c_void_p, POINTER(_kluCommon)]
            _lib.klu_z_rcond.restype = c_int
            KLU_Z_RCOND_AVAILABLE = True
        if hasattr(_lib, "klu_z_rgrowth"):
            _lib.klu_z_rgrowth.argtypes = [
                POINTER(c_int32), POINTER(c_int32), POINTER(c_double),
                c_void_p, c_void_p, POINTER(_kluCommon),
            ]
            _lib.klu_z_rgrowth.restype = c_int
            KLU_Z_RGROWTH_AVAILABLE = True
    except Exception:
        KLU_Z_AVAILABLE = False
        KLU_Z_REFACTOR_AVAILABLE = False
        KLU_Z_RCOND_AVAILABLE = False
        KLU_Z_RGROWTH_AVAILABLE = False


def _fresh_common():
    c = _kluCommon()
    _lib.klu_defaults(byref(c))
    return c


def _is_truly_immutable(a) -> bool:
    """Return True iff ``a`` is a C-contiguous ndarray backed exclusively by
    immutable memory (a read-only owning ndarray such as ``UnionPattern`` or
    an immutable ``bytes`` object such as a ``dill``-deserialized buffer).

    Walks the entire ``.base`` chain so a read-only view of a writeable base
    array (or of a ``bytearray`` / writeable buffer) is rejected.
    """
    if not (isinstance(a, np.ndarray) and a.flags.c_contiguous and not a.flags.writeable):
        return False
    cur = a.base
    while isinstance(cur, np.ndarray):
        if cur.flags.writeable:
            return False
        cur = cur.base
    return cur is None or isinstance(cur, bytes)


def _same_readonly_buf(a, ref) -> bool:
    """O(1) buffer-identity check valid ONLY for truly immutable C-contiguous arrays.

    Both ``a`` and ``ref`` must satisfy :func:`_is_truly_immutable`. Because
    ``ref`` is kept alive by the cache object, its address cannot be reused by
    the allocator, and deep immutability guarantees no writeable base buffer
    can silently mutate the data behind a read-only view. Also safe for
    ``dill``-deserialized views whose ``.base`` is a ``bytes`` object.
    """
    if ref is None or a is None or not _is_truly_immutable(a):
        return False
    if a is ref:
        return True
    return (
        _is_truly_immutable(ref)
        and a.dtype == ref.dtype
        and a.shape == ref.shape
        and a.__array_interface__["data"][0] == ref.__array_interface__["data"][0]
    )


def _metric_ok(val: float, tol: float) -> bool:
    """Return True iff ``val`` is finite and ``>= tol`` (safe against NaN)."""
    return math.isfinite(val) and val >= tol


def _common_metrics_ok(common: _kluCommon, rcond_tol: float, rgrowth_tol: float) -> bool:
    """Verify that any ``rcond`` / ``rgrowth`` recorded on ``common`` meets thresholds.

    ``klu_defaults`` initializes both fields to ``-1.0`` (not yet computed);
    only computed values (``!= -1.0``) are tested here.
    """
    rc = float(common.rcond)
    if rc != -1.0 and rcond_tol > 0.0 and not _metric_ok(rc, rcond_tol):
        return False
    rg = float(common.rgrowth)
    if rg != -1.0 and rgrowth_tol > 0.0 and not _metric_ok(rg, rgrowth_tol):
        return False
    return True


def _is_data_finite(data: np.ndarray, is_complex: bool) -> bool:
    if data.size == 0:
        return True
    if is_complex:
        return bool(np.isfinite(data.view(np.float64)).all())
    return bool(np.isfinite(data).all())


# --------------------------------------------------------------------------- #
# Reusable symbolic factorization (owns the klu_symbolic* and frees it)
# --------------------------------------------------------------------------- #
class KLUSymbolic:
    """Owns a ``klu_symbolic*`` plus the pattern fingerprint it was built from.

    The fingerprint is ``(shape, nnz, indptr, indices)``. Private read-only
    contiguous ``int32`` copies of ``indptr``, ``indices``, and (when row
    matching is active) ``indices_p`` are owned by this object and passed
    directly to KLU C routines, preventing caller-buffer aliasing or mutation
    hazards across ``klu_factor`` and ``klu_refactor`` calls.

    When callers supply read-only contiguous index arrays (for example from
    :class:`Solverz.solvers.pencil.UnionPattern`), :meth:`matches` takes an
    O(1) read-only memory-identity fast path; writeable arrays are always
    verified by value.
    """

    __slots__ = (
        "ptr",
        "shape",
        "nnz",
        "indptr",
        "indices",
        "_common",
        "perm",
        "indices_p",
        "gather",
        "_Ap_ptr",
        "_Ai_ptr",
        "_ro_indptr",
        "_ro_indices",
    )

    def __init__(
        self,
        ptr,
        shape,
        nnz,
        indptr,
        indices,
        common,
        perm=None,
        indices_p=None,
        gather=None,
        ro_indptr=None,
        ro_indices=None,
    ):
        self.ptr = ptr
        self.shape = shape
        self.nnz = nnz
        indptr_c = np.array(indptr, dtype=np.int32, order="C", copy=True)
        indices_c = np.array(indices, dtype=np.int32, order="C", copy=True)
        indptr_c.flags.writeable = False
        indices_c.flags.writeable = False
        self.indptr = indptr_c
        self.indices = indices_c
        self._common = common
        self.perm = perm
        if indices_p is not None:
            indices_pc = np.array(indices_p, dtype=np.int32, order="C", copy=True)
            indices_pc.flags.writeable = False
            self.indices_p = indices_pc
        else:
            self.indices_p = None
        self.gather = gather
        self._Ap_ptr = self.indptr.ctypes.data_as(POINTER(c_int32))
        ai_arr = self.indices_p if self.indices_p is not None else self.indices
        self._Ai_ptr = ai_arr.ctypes.data_as(POINTER(c_int32))
        if _is_truly_immutable(ro_indptr) and _is_truly_immutable(ro_indices):
            self._ro_indptr = ro_indptr
            self._ro_indices = ro_indices
        else:
            self._ro_indptr = None
            self._ro_indices = None

    def matches(self, shape, nnz, indptr, indices):
        if shape != self.shape or nnz != self.nnz:
            return False
        if (self._ro_indptr is not None
                and _same_readonly_buf(indptr, self._ro_indptr)
                and _same_readonly_buf(indices, self._ro_indices)):
            return True
        if (indptr.shape == self.indptr.shape
                and indices.shape == self.indices.shape
                and np.array_equal(indptr, self.indptr)
                and np.array_equal(indices, self.indices)):
            if _is_truly_immutable(indptr) and _is_truly_immutable(indices):
                self._ro_indptr = indptr
                self._ro_indices = indices
            return True
        return False

    def __del__(self):
        ptr = getattr(self, "ptr", None)
        if ptr and KLU_AVAILABLE and _lib is not None:
            p = c_void_p(ptr)
            try:
                _lib.klu_free_symbolic(byref(p), byref(self._common))
            except Exception:
                pass
            self.ptr = None


# --------------------------------------------------------------------------- #
# Single-owner RAII wrapper for klu_numeric*
# --------------------------------------------------------------------------- #
class _KLUNumericHandle:
    """Exclusive owner of a ``klu_numeric*`` handle.

    Guarantees idempotent deallocation (zero double-free) and cleanly separates
    live handles held by a :class:`klu_decomposition` /
    :class:`klu_z_decomposition` from idle handles pooled in :class:`KLUCache`.
    """

    __slots__ = ("ptr", "is_complex", "_common", "symbolic", "tol", "epoch", "cacheable")

    def __init__(self, ptr, is_complex: bool, common: _kluCommon, symbolic: KLUSymbolic,
                 tol: float, epoch: int, cacheable: bool = True):
        self.ptr = ptr
        self.is_complex = bool(is_complex)
        self._common = common
        self.symbolic = symbolic
        self.tol = float(tol)
        self.epoch = int(epoch)
        self.cacheable = bool(cacheable)

    def free(self):
        ptr = self.ptr
        if ptr:
            self.ptr = None
            self.symbolic = None
            lib = _lib
            if lib is not None and c_void_p is not None and byref is not None:
                p = c_void_p(ptr)
                fn = lib.klu_z_free_numeric if self.is_complex else lib.klu_free_numeric
                try:
                    fn(byref(p), byref(self._common))
                except Exception:
                    pass

    def __del__(self):
        self.free()


# --------------------------------------------------------------------------- #
# Lightweight cache diagnostics
# --------------------------------------------------------------------------- #
class KLUCacheStats:
    """Lightweight counters tracking KLU symbolic/numeric/refactor activity."""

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
            f"KLUCacheStats(factor={self.n_factor}, refactor={self.n_refactor}, "
            f"hit_rate={self.hit_rate:.1%}, fallback={self.n_fallback}, "
            f"analyze={self.n_analyze})"
        )


# --------------------------------------------------------------------------- #
# Per-model cache for symbolic analysis + pooled numeric handles
# --------------------------------------------------------------------------- #
class KLUCache:
    """Per-model holder for reusable KLU symbolic analysis and numeric handles.

    Stored on the model (``dae``/``ae``/``fdae``) by the solver and threaded
    into :func:`Solverz.solvers.laesolver.lu_decomposition` /
    :func:`Solverz.solvers.laesolver.solve` so the BTF+AMD ordering is computed
    once and idle ``klu_numeric*`` handles are refactored in place with
    ``klu_refactor`` / ``klu_z_refactor`` whenever the CSC pattern matches.

    Ownership contract
    ------------------
    Each live :class:`klu_decomposition` / :class:`klu_z_decomposition` holds
    exclusive ownership of its :class:`_KLUNumericHandle`. While a
    decomposition object is alive, its ``klu_numeric*`` is never stored in the
    cache pool and can never be overwritten or freed by subsequent
    factorizations or cache resets. When the decomposition object is
    finalized, if its handle is still healthy and matches the cache's active
    symbolic and epoch, the handle is returned to the bounded idle pool for
    reuse; otherwise it is freed immediately.

    Parameters
    ----------
    use_refactor : bool or None, optional
        Enable/disable in-place ``klu_refactor`` / ``klu_z_refactor`` for this
        cache. ``None`` (default) defers dynamically to
        :func:`klu_refactor_enabled` (which defaults to ``True``).
    rcond_tol : float, default 1e-12
        Minimum acceptable ``klu_rcond`` reciprocal diagonal ratio. Set ``<= 0``
        to disable the ``rcond`` guard.
    rgrowth_tol : float, default 1e-8
        Minimum acceptable ``klu_rgrowth`` reciprocal pivot growth. Set ``<= 0``
        to disable the ``rgrowth`` guard.
    rcond_check_every : int, default 1
        Check ``klu_rcond`` every ``N`` accepted refactors (and whenever
        ``force_check=True``).
    rgrowth_check_every : int, default 1
        Check ``klu_rgrowth`` every ``N`` accepted refactors (and whenever
        ``force_check=True``).
    max_pool : int, default 4
        Maximum number of idle ``klu_numeric*`` handles retained per numeric
        type (real / complex).
    """

    __slots__ = (
        "symbolic",
        "superlu",
        "_use_refactor",
        "rcond_tol",
        "rgrowth_tol",
        "rcond_check_every",
        "rgrowth_check_every",
        "_max_pool",
        "_real_pool",
        "_complex_pool",
        "_real_epoch",
        "_complex_epoch",
        "_real_since_rcond",
        "_real_since_rgrowth",
        "_complex_since_rcond",
        "_complex_since_rgrowth",
        "stats",
        "__weakref__",
    )

    def __init__(
        self,
        *,
        use_refactor: bool | None = None,
        rcond_tol: float = 1e-12,
        rgrowth_tol: float = 1e-8,
        rcond_check_every: int = 1,
        rgrowth_check_every: int = 1,
        max_pool: int = 4,
    ):
        self.symbolic = None
        self.superlu = None
        self._use_refactor = None if use_refactor is None else bool(use_refactor)
        self.rcond_tol = float(rcond_tol)
        self.rgrowth_tol = float(rgrowth_tol)
        self.rcond_check_every = max(1, int(rcond_check_every))
        self.rgrowth_check_every = max(1, int(rgrowth_check_every))
        self._max_pool = max(1, int(max_pool))
        self._real_pool: list[_KLUNumericHandle] = []
        self._complex_pool: list[_KLUNumericHandle] = []
        self._real_epoch = 0
        self._complex_epoch = 0
        self._real_since_rcond = 0
        self._real_since_rgrowth = 0
        self._complex_since_rcond = 0
        self._complex_since_rgrowth = 0
        self.stats = KLUCacheStats()

    @property
    def use_refactor(self) -> bool:
        return klu_refactor_enabled() if self._use_refactor is None else self._use_refactor

    @use_refactor.setter
    def use_refactor(self, value: bool | None) -> None:
        self._use_refactor = None if value is None else bool(value)

    def reset_stats(self) -> None:
        """Zero all diagnostic counters on :attr:`stats`."""
        self.stats.reset()

    def _invalidate_kind(self, is_complex: bool) -> None:
        if is_complex:
            self._complex_epoch += 1
            self._complex_since_rcond = 0
            self._complex_since_rgrowth = 0
            pool = self._complex_pool
        else:
            self._real_epoch += 1
            self._real_since_rcond = 0
            self._real_since_rgrowth = 0
            pool = self._real_pool
        while pool:
            pool.pop().free()

    def clear_numeric(self) -> None:
        """Free all pooled ``klu_numeric*`` handles and invalidate in-flight epochs.

        Live decomposition objects keep their own handles intact and free them
        when finalized instead of returning them to the cache.
        """
        self._invalidate_kind(False)
        self._invalidate_kind(True)

    def reset(self, *, keep_unmatched_symbolic: bool = False) -> None:
        """Drop pooled numeric handles, SuperLU ordering, and cached symbolic.

        When ``keep_unmatched_symbolic=True``, a pattern-only ``KLUSymbolic``
        without value-dependent row matching (``symbolic.perm is None``) is
        preserved, matching the integrator modification-protocol contract.
        """
        self.clear_numeric()
        self.superlu = None
        sym = self.symbolic
        if sym is not None:
            if not keep_unmatched_symbolic or sym.perm is not None:
                self.symbolic = None

    def _acquire_numeric(self, sym: KLUSymbolic, is_complex: bool, req_tol: float):
        pool = self._complex_pool if is_complex else self._real_pool
        while pool:
            handle = pool.pop()
            if (handle.ptr and handle.symbolic is sym
                    and handle.tol == req_tol and handle.cacheable):
                return handle
            handle.free()
        return None

    def _release_numeric(self, handle: _KLUNumericHandle) -> None:
        if not handle.ptr or not handle.cacheable:
            handle.free()
            return
        if handle.symbolic is not self.symbolic:
            handle.free()
            return
        if handle.is_complex:
            if handle.epoch != self._complex_epoch or len(self._complex_pool) >= self._max_pool:
                handle.free()
                return
            self._complex_pool.append(handle)
        else:
            if handle.epoch != self._real_epoch or len(self._real_pool) >= self._max_pool:
                handle.free()
                return
            self._real_pool.append(handle)

    def factor(self, A, tol=None, matching=None, *, use_refactor=None, force_check: bool = False):
        """Factorize real or complex sparse matrix ``A`` using this cache."""
        A_csc = A.tocsc()
        if np.iscomplexobj(A_csc.data):
            return self._factor_complex(A_csc, tol=tol, matching=matching,
                                        use_refactor=use_refactor, force_check=force_check)
        return self._factor_real(A_csc, tol=tol, matching=matching,
                                 use_refactor=use_refactor, force_check=force_check)

    def _factor_real(self, A, tol=None, matching=None, *, use_refactor=None, force_check: bool = False):
        return _factor_with_cache(
            A, self, is_complex=False, tol=tol, matching=matching,
            use_refactor=use_refactor, force_check=force_check,
        )

    def _factor_complex(self, A, tol=None, matching=None, *, use_refactor=None, force_check: bool = False):
        return _factor_with_cache(
            A, self, is_complex=True, tol=tol, matching=matching,
            use_refactor=use_refactor, force_check=force_check,
        )

    def __del__(self):
        try:
            self.clear_numeric()
        except Exception:
            pass


# --------------------------------------------------------------------------- #
# CSC normalization + row matching + symbolic analysis helpers
# --------------------------------------------------------------------------- #
def _as_int32_csc(A):
    A = A.tocsc()
    if len(A.shape) != 2 or A.shape[0] != A.shape[1]:
        raise ValueError(f"KLU requires a square matrix, got shape {A.shape}")
    if np.iscomplexobj(A.data):
        raise NotImplementedError("KLU real backend handles real matrices only")
    n = A.shape[0]
    indptr = A.indptr
    indices = A.indices
    if indptr.ndim != 1 or indptr.shape[0] != n + 1:
        raise ValueError(f"malformed CSC indptr: expected shape ({n + 1},), got {indptr.shape}")
    nnz = int(indptr[-1])
    if nnz < 0:
        raise ValueError(f"malformed CSC indptr: negative nnz {nnz}")
    if nnz >= 2 ** 31 or n >= 2 ** 31:
        raise OverflowError("nnz or dimension exceeds int32; KLU long (klu_l_*) API not wired")
    if indices.ndim != 1 or indices.shape[0] < nnz:
        raise ValueError(f"malformed CSC indices: length {indices.shape[0]} < nnz {nnz}")
    data = A.data
    if data.ndim != 1 or data.shape[0] < nnz:
        raise ValueError(f"malformed CSC data: length {data.shape[0]} < nnz {nnz}")
    if indptr.dtype != np.int32 or not indptr.flags.c_contiguous:
        indptr = np.ascontiguousarray(indptr, dtype=np.int32)
    if indices.shape[0] > nnz:
        indices = indices[:nnz]
    if indices.dtype != np.int32 or not indices.flags.c_contiguous:
        indices = np.ascontiguousarray(indices, dtype=np.int32)
    if data.shape[0] > nnz:
        data = data[:nnz]
    if data.dtype != np.float64 or not data.flags.c_contiguous:
        data = np.ascontiguousarray(data, dtype=np.float64)
    return A.shape, nnz, indptr, indices, data, A.data


def _as_int32_csc_complex(A):
    A = A.tocsc()
    if len(A.shape) != 2 or A.shape[0] != A.shape[1]:
        raise ValueError(f"KLU requires a square matrix, got shape {A.shape}")
    n = A.shape[0]
    indptr = A.indptr
    indices = A.indices
    if indptr.ndim != 1 or indptr.shape[0] != n + 1:
        raise ValueError(f"malformed CSC indptr: expected shape ({n + 1},), got {indptr.shape}")
    nnz = int(indptr[-1])
    if nnz < 0:
        raise ValueError(f"malformed CSC indptr: negative nnz {nnz}")
    if nnz >= 2 ** 31 or n >= 2 ** 31:
        raise OverflowError("nnz or dimension exceeds int32; KLU long (klu_zl_*) API not wired")
    if indices.ndim != 1 or indices.shape[0] < nnz:
        raise ValueError(f"malformed CSC indices: length {indices.shape[0]} < nnz {nnz}")
    data = A.data
    if data.ndim != 1 or data.shape[0] < nnz:
        raise ValueError(f"malformed CSC data: length {data.shape[0]} < nnz {nnz}")
    if indptr.dtype != np.int32 or not indptr.flags.c_contiguous:
        indptr = np.ascontiguousarray(indptr, dtype=np.int32)
    if indices.shape[0] > nnz:
        indices = indices[:nnz]
    if indices.dtype != np.int32 or not indices.flags.c_contiguous:
        indices = np.ascontiguousarray(indices, dtype=np.int32)
    if data.shape[0] > nnz:
        data = data[:nnz]
    if data.dtype != np.complex128 or not data.flags.c_contiguous:
        data = np.ascontiguousarray(data, dtype=np.complex128)
    return A.shape, nnz, indptr, indices, data, A.data


def _row_matching(n, indptr, indices, data):
    """Maximum-product row permutation of the CSC matrix and the arrays that
    apply it to the pattern once and to the data at every factorization.

    Returns ``(perm, indices_p, gather)`` or ``(None, None, None)`` when the
    matching is unavailable. ``A[perm]`` has the matched entries on its
    diagonal; ``gather`` reorders the entries of ``A.data`` so that
    ``(data[gather], indices_p, indptr)`` is the CSC form of ``A[perm]`` with
    sorted row indices, which ``klu_analyze`` and ``klu_factor`` expect.
    """
    try:
        from Solverz.solvers.matching import max_product_matching
        perm = max_product_matching(indptr, indices, data, n)
    except Exception:
        return None, None, None
    if perm is None:
        return None, None, None
    inv = np.empty(n, dtype=np.int64)
    inv[perm] = np.arange(n)
    new_rows = inv[np.asarray(indices, dtype=np.int64)]
    # one stable sort on the combined (column, new row) key; a lexsort on
    # two keys costs an order of magnitude more on large patterns
    key = np.repeat(np.arange(n, dtype=np.int64), np.diff(indptr)) * n + new_rows
    gather = np.argsort(key, kind='stable')
    indices_p = np.ascontiguousarray(new_rows[gather], dtype=np.int32)
    return perm, indices_p, gather


def _build_symbolic(shape, nnz, indptr, indices, data, matching, is_complex: bool) -> KLUSymbolic:
    n = shape[0]
    common = _fresh_common()
    # ``matching=None`` follows the global switch and the size threshold;
    # an explicit True or False overrides both.
    use_matching = (_MATCHING and n >= MATCHING_MIN_N) if matching is None else bool(matching)
    perm = indices_p = gather = None
    if use_matching and n > 1:
        match_data = np.abs(data) if is_complex else data
        perm, indices_p, gather = _row_matching(n, indptr, indices, match_data)
    # KLU keeps the diagonal it is given only without the block triangular
    # form; with BTF on it would recompute a structural transversal and
    # discard the matching.
    common.btf = 0 if perm is not None else 1
    common.status = _KLU_OK
    indptr_priv = np.array(indptr, dtype=np.int32, order="C", copy=True)
    indices_priv = np.array(indices, dtype=np.int32, order="C", copy=True)
    ai_arr = indices_p if indices_p is not None else indices_priv
    Ap = indptr_priv.ctypes.data_as(POINTER(c_int32))
    Ai = ai_arr.ctypes.data_as(POINTER(c_int32))
    ptr = _lib.klu_analyze(n, Ap, Ai, byref(common))
    if not ptr or common.status != _KLU_OK:
        if ptr:
            p = c_void_p(ptr)
            _lib.klu_free_symbolic(byref(p), byref(common))
        raise RuntimeError(f"klu_analyze failed (status {common.status})")
    ro_indptr = indptr if _is_truly_immutable(indptr) else None
    ro_indices = indices if _is_truly_immutable(indices) else None
    return KLUSymbolic(
        ptr, shape, nnz, indptr_priv, indices_priv, common,
        perm=perm, indices_p=indices_p, gather=gather,
        ro_indptr=ro_indptr, ro_indices=ro_indices,
    )


def _prepare_owned_data(data, orig_data, sym: KLUSymbolic, is_complex: bool) -> np.ndarray:
    """Return a freshly owned, writeable, contiguous data buffer for KLU."""
    if sym.perm is not None:
        return np.ascontiguousarray(data[sym.gather])
    if np.shares_memory(data, orig_data) or not data.flags.writeable:
        return np.array(data, dtype=(np.complex128 if is_complex else np.float64), order="C", copy=True)
    return data


def _check_rcond(sym: KLUSymbolic, num_ptr, common: _kluCommon, is_complex: bool):
    """Run ``klu_rcond`` / ``klu_z_rcond`` and return ``(ok_flag, status, rcond)``."""
    fn = _lib.klu_z_rcond if is_complex else _lib.klu_rcond
    common.status = _KLU_OK
    ok = fn(sym.ptr, num_ptr, byref(common))
    return ok, int(common.status), float(common.rcond)


def _check_rgrowth(sym: KLUSymbolic, num_ptr, Ax_ptr, common: _kluCommon, is_complex: bool):
    """Run ``klu_rgrowth`` / ``klu_z_rgrowth`` and return ``(ok_flag, status, rgrowth)``."""
    fn = _lib.klu_z_rgrowth if is_complex else _lib.klu_rgrowth
    common.status = _KLU_OK
    ok = fn(sym._Ap_ptr, sym._Ai_ptr, Ax_ptr, sym.ptr, num_ptr, byref(common))
    return ok, int(common.status), float(common.rgrowth)


def _factor_with_cache(
    A,
    cache: KLUCache,
    *,
    is_complex: bool,
    tol=None,
    matching=None,
    use_refactor=None,
    force_check: bool = False,
):
    if is_complex:
        if not KLU_Z_AVAILABLE:
            raise RuntimeError("libklu complex (klu_z_*) not available")
        shape, nnz, indptr, indices, data, orig_data = _as_int32_csc_complex(A)
    else:
        if not KLU_AVAILABLE:
            raise RuntimeError("libklu not available")
        shape, nnz, indptr, indices, data, orig_data = _as_int32_csc(A)

    stats = cache.stats
    sym = cache.symbolic
    if sym is None or not sym.ptr or not sym.matches(shape, nnz, indptr, indices):
        if sym is not None:
            cache.clear_numeric()
            stats.n_pattern_reset += 1
        sym = _build_symbolic(shape, nnz, indptr, indices, data, matching, is_complex)
        cache.symbolic = sym
        stats.n_analyze += 1

    data_p = _prepare_owned_data(data, orig_data, sym, is_complex)
    Ax = data_p.ctypes.data_as(POINTER(c_double))
    req_tol = _DEFAULT_KLU_TOL if tol is None else float(tol)
    eff_refactor = cache.use_refactor if use_refactor is None else bool(use_refactor)
    refac_avail = KLU_Z_REFACTOR_AVAILABLE if is_complex else KLU_REFACTOR_AVAILABLE
    rcond_avail = KLU_Z_RCOND_AVAILABLE if is_complex else KLU_RCOND_AVAILABLE
    rgrowth_avail = KLU_Z_RGROWTH_AVAILABLE if is_complex else KLU_RGROWTH_AVAILABLE
    cls = klu_z_decomposition if is_complex else klu_decomposition
    cache_ref = weakref.ref(cache)

    data_finite = None

    if eff_refactor and refac_avail:
        handle = cache._acquire_numeric(sym, is_complex, req_tol)
        if handle is not None:
            data_finite = _is_data_finite(data_p, is_complex)
            if not data_finite:
                # Never feed NaN/Inf into klu_refactor (SuiteSparse returns KLU_OK
                # and corrupts the numeric handle). Preserve the healthy idle handle
                # and let full klu_factor handle this step.
                stats.n_fallback_nonfinite += 1
                cache._release_numeric(handle)
            else:
                common = handle._common
                common.tol = req_tol
                common.btf = 0 if sym.perm is not None else 1
                common.status = _KLU_OK
                common.rcond = -1.0
                common.rgrowth = -1.0
                refac_fn = _lib.klu_z_refactor if is_complex else _lib.klu_refactor
                ok = refac_fn(sym._Ap_ptr, sym._Ai_ptr, Ax, sym.ptr, handle.ptr, byref(common))
                if ok != 1 or common.status != _KLU_OK:
                    stats.n_fallback_status += 1
                    handle.free()
                    cache._invalidate_kind(is_complex)
                else:
                    if is_complex:
                        cache._complex_since_rcond += 1
                        cache._complex_since_rgrowth += 1
                        do_rcond = (
                            rcond_avail and cache.rcond_tol > 0.0
                            and (force_check or cache._complex_since_rcond >= cache.rcond_check_every)
                        )
                        do_rgrowth = (
                            rgrowth_avail and cache.rgrowth_tol > 0.0
                            and (force_check or cache._complex_since_rgrowth >= cache.rgrowth_check_every)
                        )
                    else:
                        cache._real_since_rcond += 1
                        cache._real_since_rgrowth += 1
                        do_rcond = (
                            rcond_avail and cache.rcond_tol > 0.0
                            and (force_check or cache._real_since_rcond >= cache.rcond_check_every)
                        )
                        do_rgrowth = (
                            rgrowth_avail and cache.rgrowth_tol > 0.0
                            and (force_check or cache._real_since_rgrowth >= cache.rgrowth_check_every)
                        )

                    good = True
                    if do_rcond:
                        if is_complex:
                            cache._complex_since_rcond = 0
                        else:
                            cache._real_since_rcond = 0
                        rc_ok, rc_st, rc = _check_rcond(sym, handle.ptr, common, is_complex)
                        if rc_ok != 1 or rc_st < 0:
                            stats.n_fallback_status += 1
                            good = False
                        else:
                            stats.last_rcond = rc
                            if not math.isfinite(rc):
                                stats.n_fallback_nonfinite += 1
                                good = False
                            elif rc_st != _KLU_OK or rc < cache.rcond_tol:
                                stats.n_fallback_rcond += 1
                                good = False

                    if good and do_rgrowth:
                        if is_complex:
                            cache._complex_since_rgrowth = 0
                        else:
                            cache._real_since_rgrowth = 0
                        rg_ok, rg_st, rg = _check_rgrowth(sym, handle.ptr, Ax, common, is_complex)
                        if rg_ok != 1 or rg_st < 0:
                            stats.n_fallback_status += 1
                            good = False
                        else:
                            stats.last_rgrowth = rg
                            if not math.isfinite(rg):
                                stats.n_fallback_nonfinite += 1
                                good = False
                            elif rg_st != _KLU_OK or rg < cache.rgrowth_tol:
                                stats.n_fallback_rgrowth += 1
                                good = False

                    if good:
                        common.status = _KLU_OK
                        if is_complex:
                            stats.n_refactor_complex += 1
                        else:
                            stats.n_refactor_real += 1
                        return cls._from_parts(sym, handle, common, data_p, cache_ref)

                    handle.free()
                    cache._invalidate_kind(is_complex)

    # Full numeric factorization (cold start, pattern change, use_refactor=False,
    # concurrent live handle, or automatic re-pivoting fallback).
    common = _fresh_common()
    common.tol = req_tol
    common.btf = 0 if sym.perm is not None else 1
    common.status = _KLU_OK
    fac_fn = _lib.klu_z_factor if is_complex else _lib.klu_factor
    num_ptr = fac_fn(sym._Ap_ptr, sym._Ai_ptr, Ax, sym.ptr, byref(common))
    if not num_ptr or common.status != _KLU_OK:
        if num_ptr:
            p = c_void_p(num_ptr)
            free_fn = _lib.klu_z_free_numeric if is_complex else _lib.klu_free_numeric
            free_fn(byref(p), byref(common))
        fname = "klu_z_factor" if is_complex else "klu_factor"
        raise RuntimeError(f"{fname} failed (status {common.status})")

    cacheable = eff_refactor and refac_avail
    if cacheable:
        if data_finite is None:
            data_finite = _is_data_finite(data_p, is_complex)
        if not data_finite:
            cacheable = False
        else:
            if rcond_avail and cache.rcond_tol > 0.0:
                rc_ok, rc_st, rc = _check_rcond(sym, num_ptr, common, is_complex)
                stats.last_rcond = rc
                if rc_ok != 1 or rc_st != _KLU_OK or not _metric_ok(rc, cache.rcond_tol):
                    cacheable = False
            if cacheable and rgrowth_avail and cache.rgrowth_tol > 0.0:
                rg_ok, rg_st, rg = _check_rgrowth(sym, num_ptr, Ax, common, is_complex)
                stats.last_rgrowth = rg
                if rg_ok != 1 or rg_st != _KLU_OK or not _metric_ok(rg, cache.rgrowth_tol):
                    cacheable = False
            common.status = _KLU_OK

    epoch = cache._complex_epoch if is_complex else cache._real_epoch
    handle = _KLUNumericHandle(num_ptr, is_complex, common, sym, req_tol, epoch, cacheable=cacheable)
    if is_complex:
        stats.n_factor_complex += 1
    else:
        stats.n_factor_real += 1
    return cls._from_parts(sym, handle, common, data_p, cache_ref)


# --------------------------------------------------------------------------- #
# Solve helpers (shared between real and complex decompositions)
# --------------------------------------------------------------------------- #
def _solve_dispatch(dec, b, is_complex: bool):
    b_arr = np.asarray(b)
    n = dec.shape[0]
    if b_arr.ndim not in (1, 2):
        raise ValueError(f"b must be 1D or 2D, got shape {b_arr.shape}")
    if b_arr.shape[0] != n:
        raise ValueError(f"b leading dimension {b_arr.shape[0]} does not match matrix size {n}")
    if not is_complex and np.iscomplexobj(b_arr):
        raise TypeError("real klu_decomposition cannot solve complex right-hand side")
    target_dtype = np.complex128 if is_complex else np.float64
    if b_arr.dtype != target_dtype:
        b_arr = np.asarray(b_arr, dtype=target_dtype)
    perm = dec.symbolic.perm

    if b_arr.ndim == 1:
        x = np.empty(n, dtype=target_dtype)
        if perm is not None:
            np.take(b_arr, perm, out=x, mode="clip")
        else:
            np.copyto(x, b_arr)
        nrhs = 1
    else:
        nrhs = b_arr.shape[1]
        # SuiteSparse klu_solve / klu_z_solve expects column-major (Fortran)
        # storage of shape (n, nrhs), with complex128 stored as interleaved
        # (re, im) float64 pairs.
        x = np.empty((n, nrhs), dtype=target_dtype, order="F")
        if nrhs == 0:
            return x
        if perm is not None:
            np.take(b_arr, perm, axis=0, out=x, mode="clip")
        else:
            np.copyto(x, b_arr)

    if n == 0:
        return x

    solve_fn = _lib.klu_z_solve if is_complex else _lib.klu_solve
    dec._common.status = _KLU_OK
    ok = solve_fn(
        dec.symbolic.ptr, dec._num, n, nrhs,
        x.ctypes.data_as(POINTER(c_double)), byref(dec._common),
    )
    if ok != 1 or dec._common.status != _KLU_OK:
        fname = "klu_z_solve" if is_complex else "klu_solve"
        raise RuntimeError(f"{fname} failed (status {dec._common.status})")
    return x


def _solve_into_dispatch(dec, b, out, is_complex: bool):
    n = dec.shape[0]
    target_dtype = np.complex128 if is_complex else np.float64
    dtype_name = "complex128" if is_complex else "float64"
    perm = dec.symbolic.perm

    if not (isinstance(out, np.ndarray) and out.dtype == target_dtype and out.flags.writeable):
        raise ValueError(f"out must be a writeable {dtype_name} ndarray")

    if out.ndim == 1:
        if not (out.shape == (n,) and out.flags.c_contiguous):
            raise ValueError(f"out must be a writeable C-contiguous {dtype_name} vector of length {n}")
        if not (isinstance(b, np.ndarray) and b.dtype == target_dtype and b.shape == (n,)):
            raise ValueError(f"b must be a {dtype_name} vector of length {n}")
        if perm is not None and np.shares_memory(b, out):
            raise ValueError("b and out must not share memory when row matching permutation is active")
        if perm is not None:
            # mode='clip' gathers straight into out; 'raise' would buffer it.
            # perm is a permutation, so no index is clipped.
            np.take(b, perm, out=out, mode="clip")
        elif b is not out:
            np.copyto(out, b)
        nrhs = 1
    elif out.ndim == 2:
        if not (out.shape[0] == n and out.flags.f_contiguous):
            raise ValueError(
                f"2D out must be a writeable Fortran-contiguous {dtype_name} array of shape ({n}, nrhs)"
            )
        if not (isinstance(b, np.ndarray) and b.dtype == target_dtype and b.shape == out.shape):
            raise ValueError(f"b must be a {dtype_name} array of shape {out.shape}")
        if perm is not None and np.shares_memory(b, out):
            raise ValueError("b and out must not share memory when row matching permutation is active")
        nrhs = out.shape[1]
        if nrhs == 0:
            return out
        if perm is not None:
            np.take(b, perm, axis=0, out=out, mode="clip")
        elif b is not out:
            np.copyto(out, b)
    else:
        raise ValueError(f"out must be 1D or 2D, got shape {out.shape}")

    if n == 0:
        return out

    solve_fn = _lib.klu_z_solve if is_complex else _lib.klu_solve
    dec._common.status = _KLU_OK
    ok = solve_fn(
        dec.symbolic.ptr, dec._num, n, nrhs,
        out.ctypes.data_as(POINTER(c_double)), byref(dec._common),
    )
    if ok != 1 or dec._common.status != _KLU_OK:
        fname = "klu_z_solve" if is_complex else "klu_solve"
        raise RuntimeError(f"{fname} failed (status {dec._common.status})")
    return out


def _finalize_decomposition(dec):
    handle = getattr(dec, "_num_handle", None)
    dec._num_handle = None
    num = getattr(dec, "_num", None)
    dec._num = None
    if handle is None or not handle.ptr:
        return
    try:
        cache_ref = getattr(dec, "_cache_ref", None)
        cache = cache_ref() if cache_ref is not None else None
        if (cache is not None and handle.cacheable and num == handle.ptr
                and dec._common.status == _KLU_OK
                and _common_metrics_ok(dec._common, cache.rcond_tol, cache.rgrowth_tol)):
            cache._release_numeric(handle)
            return
    except Exception:
        pass
    handle.free()


# --------------------------------------------------------------------------- #
# Decomposition objects: match sp_decomposition's .solve(b) interface
# --------------------------------------------------------------------------- #
class klu_decomposition:
    """KLU factorization of a scipy CSC matrix, with optional symbolic & numeric reuse.

    Parameters
    ----------
    A : scipy.sparse csc matrix/array (real)
    symbolic : KLUSymbolic, optional
        A symbolic factorization from a prior decomposition of the *same*
        pattern. When supplied and the fingerprint matches, ``klu_analyze`` is
        skipped and the cached ordering is reused.
    tol : float, optional
        KLU pivot tolerance: ``0.001`` (default) prefers the diagonal;
        ``1.0`` is partial pivoting.
    matching : bool, optional
        Override maximum-product row matching for symbolic analysis.
    cache : KLUCache, optional
        If supplied, uses ``cache`` for both symbolic reuse and guarded
        in-place ``klu_refactor``.
    """

    def __init__(self, A, symbolic=None, tol=None, matching=None, *,
                 cache: KLUCache = None, use_refactor=None, force_check: bool = False):
        if cache is not None:
            if cache.symbolic is None and symbolic is not None and symbolic.ptr:
                cache.symbolic = symbolic
            dec = _factor_with_cache(
                A, cache, is_complex=False, tol=tol, matching=matching,
                use_refactor=use_refactor, force_check=force_check,
            )
            self._adopt(dec)
            return

        if not KLU_AVAILABLE:
            raise RuntimeError("libklu not available")
        self._common = _fresh_common()
        if tol is not None:
            self._common.tol = float(tol)
        shape, nnz, indptr, indices, data, orig_data = _as_int32_csc(A)
        self.shape = shape
        self.nnz = nnz

        if symbolic is not None and symbolic.ptr and symbolic.matches(shape, nnz, indptr, indices):
            sym = symbolic
        else:
            sym = _build_symbolic(shape, nnz, indptr, indices, data, matching, is_complex=False)

        self.symbolic = sym
        self._common.btf = 0 if sym.perm is not None else 1
        self._common.status = _KLU_OK
        self._indptr = sym.indptr
        self._indices = sym.indices_p if sym.indices_p is not None else sym.indices
        self._data = _prepare_owned_data(data, orig_data, sym, is_complex=False)
        Ax = self._data.ctypes.data_as(POINTER(c_double))
        num_ptr = _lib.klu_factor(sym._Ap_ptr, sym._Ai_ptr, Ax, sym.ptr, byref(self._common))
        if not num_ptr or self._common.status != _KLU_OK:
            if num_ptr:
                p = c_void_p(num_ptr)
                _lib.klu_free_numeric(byref(p), byref(self._common))
            raise RuntimeError(f"klu_factor failed (status {self._common.status})")
        req_tol = _DEFAULT_KLU_TOL if tol is None else float(tol)
        self._num_handle = _KLUNumericHandle(num_ptr, False, self._common, sym, req_tol, 0, cacheable=False)
        self._num = num_ptr
        self._cache_ref = None

    @classmethod
    def _from_parts(cls, sym: KLUSymbolic, handle: _KLUNumericHandle, common: _kluCommon,
                    data_p: np.ndarray, cache_ref):
        obj = cls.__new__(cls)
        obj.symbolic = sym
        obj.shape = sym.shape
        obj.nnz = sym.nnz
        obj._common = common
        obj._indptr = sym.indptr
        obj._indices = sym.indices_p if sym.indices_p is not None else sym.indices
        obj._data = data_p
        obj._num_handle = handle
        obj._num = handle.ptr
        obj._cache_ref = cache_ref
        return obj

    def _adopt(self, other: "klu_decomposition") -> None:
        self.symbolic = other.symbolic
        self.shape = other.shape
        self.nnz = other.nnz
        self._common = other._common
        self._indptr = other._indptr
        self._indices = other._indices
        self._data = other._data
        self._num_handle = other._num_handle
        self._num = other._num
        self._cache_ref = other._cache_ref
        other._num_handle = None
        other._num = None
        other._cache_ref = None

    def solve(self, b):
        """Solve ``A x = b`` for 1D ``(n,)`` or 2D ``(n, nrhs)`` real RHS."""
        return _solve_dispatch(self, b, is_complex=False)

    def solve_into(self, b, out):
        """Solve ``A x = b`` into ``out`` and return ``out``.

        Supports 1D C-contiguous ``(n,)`` and 2D Fortran-contiguous
        ``(n, nrhs)`` writeable float64 arrays.
        """
        return _solve_into_dispatch(self, b, out, is_complex=False)

    def __del__(self):
        _finalize_decomposition(self)


class klu_z_decomposition:
    """Complex128 SuiteSparse KLU factorization sharing :class:`KLUSymbolic` with real KLU.

    ``np.complex128`` stores interleaved ``(re, im)`` float64 pairs, matching
    SuiteSparse's ``double* Ax`` layout for ``klu_z_factor``,
    ``klu_z_refactor``, and ``klu_z_solve``.
    """

    def __init__(self, A, symbolic=None, tol=None, matching=None, *,
                 cache: KLUCache = None, use_refactor=None, force_check: bool = False):
        if cache is not None:
            if cache.symbolic is None and symbolic is not None and symbolic.ptr:
                cache.symbolic = symbolic
            dec = _factor_with_cache(
                A, cache, is_complex=True, tol=tol, matching=matching,
                use_refactor=use_refactor, force_check=force_check,
            )
            self._adopt(dec)
            return

        if not KLU_Z_AVAILABLE:
            raise RuntimeError("libklu complex (klu_z_*) not available")
        self._common = _fresh_common()
        if tol is not None:
            self._common.tol = float(tol)
        shape, nnz, indptr, indices, data, orig_data = _as_int32_csc_complex(A)
        self.shape = shape
        self.nnz = nnz

        if symbolic is not None and symbolic.ptr and symbolic.matches(shape, nnz, indptr, indices):
            sym = symbolic
        else:
            sym = _build_symbolic(shape, nnz, indptr, indices, data, matching, is_complex=True)

        self.symbolic = sym
        self._common.btf = 0 if sym.perm is not None else 1
        self._common.status = _KLU_OK
        self._indptr = sym.indptr
        self._indices = sym.indices_p if sym.indices_p is not None else sym.indices
        self._data = _prepare_owned_data(data, orig_data, sym, is_complex=True)
        Ax = self._data.ctypes.data_as(POINTER(c_double))
        num_ptr = _lib.klu_z_factor(sym._Ap_ptr, sym._Ai_ptr, Ax, sym.ptr, byref(self._common))
        if not num_ptr or self._common.status != _KLU_OK:
            if num_ptr:
                p = c_void_p(num_ptr)
                _lib.klu_z_free_numeric(byref(p), byref(self._common))
            raise RuntimeError(f"klu_z_factor failed (status {self._common.status})")
        req_tol = _DEFAULT_KLU_TOL if tol is None else float(tol)
        self._num_handle = _KLUNumericHandle(num_ptr, True, self._common, sym, req_tol, 0, cacheable=False)
        self._num = num_ptr
        self._cache_ref = None

    @classmethod
    def _from_parts(cls, sym: KLUSymbolic, handle: _KLUNumericHandle, common: _kluCommon,
                    data_p: np.ndarray, cache_ref):
        obj = cls.__new__(cls)
        obj.symbolic = sym
        obj.shape = sym.shape
        obj.nnz = sym.nnz
        obj._common = common
        obj._indptr = sym.indptr
        obj._indices = sym.indices_p if sym.indices_p is not None else sym.indices
        obj._data = data_p
        obj._num_handle = handle
        obj._num = handle.ptr
        obj._cache_ref = cache_ref
        return obj

    def _adopt(self, other: "klu_z_decomposition") -> None:
        self.symbolic = other.symbolic
        self.shape = other.shape
        self.nnz = other.nnz
        self._common = other._common
        self._indptr = other._indptr
        self._indices = other._indices
        self._data = other._data
        self._num_handle = other._num_handle
        self._num = other._num
        self._cache_ref = other._cache_ref
        other._num_handle = None
        other._num = None
        other._cache_ref = None

    def solve(self, b):
        """Solve ``A x = b`` for 1D ``(n,)`` or 2D ``(n, nrhs)`` real or complex RHS."""
        return _solve_dispatch(self, b, is_complex=True)

    def solve_into(self, b, out):
        """Solve ``A x = b`` into ``out`` and return ``out`` (complex128 1D C-order or 2D F-order)."""
        return _solve_into_dispatch(self, b, out, is_complex=True)

    def __del__(self):
        _finalize_decomposition(self)
