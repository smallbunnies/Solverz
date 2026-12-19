"""Pluggable sparse-kernel and integrator-primitive dispatch registry.

External native acceleration packages (for example ``Solarz``) can override any
subset of the 15 named primitive slots programmatically via
:func:`register_sparse_op` / :func:`register_sparse_ops` or automatically via
the ``solverz.sparse_ops`` ``importlib.metadata`` entry-point group.

Discovery is lazy, one-time, and guarded against re-entrancy. Every slot
retains a built-in Solverz fallback implementation whose heavier dependencies
(``pencil``, ``matching``, ``block_lu``) are imported only when that fallback
is invoked, avoiding circular imports and eager compilation overhead.
"""
from __future__ import annotations

import importlib.metadata
import warnings
from typing import Any, Callable, Mapping

import numpy as np

__all__ = [
    "SPARSE_OP_SLOTS",
    "register_sparse_op",
    "register_sparse_ops",
    "unregister_sparse_op",
    "get_op",
    "get_fallback_op",
    "has_override",
    "available_sparse_ops",
    "active_overrides",
    "ensure_sparse_ops_discovered",
    "reset_sparse_ops",
]

_SPARSE_OPS_ENTRY_POINT_GROUP = "solverz.sparse_ops"

SPARSE_OP_SLOTS: tuple[str, ...] = (
    "assemble_w",
    "assemble_adams_bdf",
    "assemble_pencil_real",
    "assemble_pencil_complex",
    "max_product_matching",
    "gather_1d",
    "gather_2d_f",
    "is_strictly_sorted_csc",
    "submatrix_extractor",
    "spmv",
    "spmv_add",
    "ntrp1_into",
    "ntrp2_into",
    "error_norm_into",
    "rosenbrock_stage_prep",
)


# --------------------------------------------------------------------------- #
# Built-in fallback implementations (lazy imports where Numba modules live)
# --------------------------------------------------------------------------- #
def _fallback_assemble_w(
    m_slot, m_val, j_slot, j_val, dtgamma, indices, j_dup, j_sum, w, rscale
):
    from Solverz.solvers.pencil import _assemble_w
    return _assemble_w(m_slot, m_val, j_slot, j_val, dtgamma, indices, j_dup, j_sum, w, rscale)


def _fallback_assemble_adams_bdf(
    m_slot, m_val, j_slot, j_val, h, l1, diff_eqn, indices, w, rscale
):
    from Solverz.solvers.pencil import _assemble_adams_bdf
    return _assemble_adams_bdf(m_slot, m_val, j_slot, j_val, h, l1, diff_eqn, indices, w, rscale)


def _fallback_assemble_pencil_real(m_slot, m_val, j_slot, j_val, alpha, beta, w):
    from Solverz.solvers.pencil import _assemble_pencil_real
    return _assemble_pencil_real(m_slot, m_val, j_slot, j_val, alpha, beta, w)


def _fallback_assemble_pencil_complex(m_slot, m_val, j_slot, j_val, alpha, beta, w):
    from Solverz.solvers.pencil import _assemble_pencil_complex
    return _assemble_pencil_complex(m_slot, m_val, j_slot, j_val, alpha, beta, w)


def _fallback_max_product_matching(indptr, indices, data, n, work_factor=200.0):
    from Solverz.solvers.matching import max_product_matching
    return max_product_matching(indptr, indices, data, n, work_factor=work_factor)


def _fallback_gather_1d(src, idx, dst):
    from Solverz.solvers.matching import gather_1d
    return gather_1d(src, idx, dst)


def _fallback_gather_2d_f(src, idx, dst):
    from Solverz.solvers.matching import gather_2d_f
    return gather_2d_f(src, idx, dst)


def _fallback_is_strictly_sorted_csc(n, indptr, indices):
    from Solverz.solvers.matching import is_strictly_sorted_csc
    return is_strictly_sorted_csc(n, indptr, indices)


def _fallback_submatrix_extractor(A_csc, rows, cols):
    from Solverz.solvers.block_lu import _submatrix_gather
    return _submatrix_gather(A_csc, rows, cols)


def _sparsetools_spmv_into(A, x, out) -> bool:
    """Zero-allocation C++ in-place ``out = A @ x`` for CSC/CSR via SciPy sparsetools.

    Returns True when executed in place (bit-identical to ``A @ x``), else False.
    """
    fmt = getattr(A, "format", None)
    if fmt not in ("csc", "csr"):
        return False
    if (
        type(x) is not np.ndarray
        or type(out) is not np.ndarray
        or x.ndim != 1
        or out.ndim != 1
        or not x.flags.c_contiguous
        or not out.flags.c_contiguous
        or not out.flags.writeable
        or out is x
        or np.shares_memory(x, out)
    ):
        return False
    m, n = A.shape
    if x.shape[0] != n or out.shape[0] != m:
        return False
    data = A.data
    if data.dtype != out.dtype or x.dtype != out.dtype:
        return False
    if out.dtype not in (np.float64, np.complex128):
        return False
    indptr = A.indptr
    indices = A.indices
    if indptr.dtype != indices.dtype or indptr.dtype not in (np.int32, np.int64):
        return False
    from scipy.sparse import _sparsetools

    out.fill(0.0)
    if fmt == "csc":
        _sparsetools.csc_matvec(m, n, indptr, indices, data, x, out)
    else:
        _sparsetools.csr_matvec(m, n, indptr, indices, data, x, out)
    return True


def _fallback_spmv(A, x, out=None):
    """Compute ``A @ x``, writing into ``out`` when provided."""
    if out is not None and _sparsetools_spmv_into(A, x, out):
        return out
    res = A @ x
    if out is None:
        return res
    np.copyto(out, res)
    return out


def _fallback_spmv_add(A, x, y, alpha=1.0, beta=1.0, out=None):
    """Compute ``alpha * (A @ x) + beta * y``, writing into ``out`` when provided."""
    if (
        out is not None
        and out is not y
        and not np.shares_memory(y, out)
        and _sparsetools_spmv_into(A, x, out)
    ):
        if alpha == 1.0:
            if beta == 1.0:
                np.add(out, y, out=out)
            elif beta == -1.0:
                np.subtract(out, y, out=out)
            elif beta != 0.0:
                out += beta * y
        elif alpha == -1.0:
            if beta == 1.0:
                np.subtract(y, out, out=out)
            elif beta == 0.0:
                np.negative(out, out=out)
            else:
                np.negative(out, out=out)
                out += beta * y
        else:
            np.multiply(out, alpha, out=out)
            if beta == 1.0:
                np.add(out, y, out=out)
            elif beta == -1.0:
                np.subtract(out, y, out=out)
            elif beta != 0.0:
                out += beta * y
        return out
    prod = A @ x
    if out is None:
        out = np.empty(prod.shape, dtype=np.result_type(prod, y, alpha, beta))
    if alpha == 1.0:
        if beta == 1.0:
            np.add(prod, y, out=out)
        elif beta == -1.0:
            np.subtract(prod, y, out=out)
        elif beta == 0.0:
            np.copyto(out, prod)
        else:
            np.multiply(y, beta, out=out)
            np.add(prod, out, out=out)
    elif alpha == -1.0:
        if beta == 1.0:
            np.subtract(y, prod, out=out)
        elif beta == 0.0:
            np.negative(prod, out=out)
        else:
            np.multiply(y, beta, out=out)
            np.subtract(out, prod, out=out)
    else:
        if prod.dtype != np.result_type(prod, alpha):
            prod = prod * alpha
        else:
            np.multiply(prod, alpha, out=prod)
        if beta == 1.0:
            np.add(prod, y, out=out)
        elif beta == -1.0:
            np.subtract(prod, y, out=out)
        elif beta == 0.0:
            np.copyto(out, prod)
        else:
            np.multiply(y, beta, out=out)
            np.add(prod, out, out=out)
    return out


def _fallback_ntrp1_into(y0, tau, dt, K, b, c, d, e, out):
    """In-place dense output matching ``Solverz.solvers.daesolver.rodas.rodas.ntrp1``."""
    coeffs = b + (tau - 1.0) * (c + tau * (d + tau * e))
    if out is y0 or np.shares_memory(y0, out):
        tmp = K @ coeffs
        np.multiply(tmp, tau * dt, out=tmp)
        np.add(y0, tmp, out=out)
    else:
        np.matmul(K, coeffs, out=out)
        np.multiply(out, tau * dt, out=out)
        np.add(y0, out, out=out)
    return out


def _fallback_ntrp2_into(y0, y1, F0, F1, tau, dt, out):
    """In-place cubic Hermite dense output matching ``rodas.ntrp2``."""
    res = (
        (1.0 - tau) * y0
        + tau * y1
        + tau * (tau - 1.0) * (
            (1.0 - 2.0 * tau) * (y1 - y0)
            + (tau - 1.0) * dt * F0
            + tau * dt * F1
        )
    )
    np.copyto(out, res)
    return out


def _fallback_error_norm_into(e, u, uprev, rtol, atol, w, w2=None, norm="max"):
    """Weighted step error norm matching ``Solverz.integrator.policies``."""
    if norm == "legacy":
        np.abs(u, out=w)
        np.multiply(w, rtol, out=w)
        np.add(w, atol, out=w)
        np.divide(e, w, out=w)
        np.abs(w, out=w)
        err = np.max(w)
        if not np.isfinite(u).all():
            err = np.float64(1.0e6)
        return np.float64(err)
    if w2 is None:
        w2 = np.empty_like(w)
    np.abs(u, out=w)
    np.abs(uprev, out=w2)
    np.maximum(w, w2, out=w)
    np.multiply(w, rtol, out=w)
    np.add(w, atol, out=w)
    np.divide(e, w, out=w)
    if norm == "max":
        return np.float64(np.max(np.abs(w, out=w)))
    if norm == "rms":
        return np.float64(np.sqrt(np.mean(np.square(w, out=w))))
    raise ValueError(f"norm must be 'max', 'rms', or 'legacy', got {norm!r}")


def _fallback_rosenbrock_stage_prep(K, alpha_j, gt_j, y0, dt, sum1, sum2, y1):
    """In-place Rosenbrock stage preparation matching ``rosenbrock.py:228-231``."""
    np.matmul(K, alpha_j, out=sum1)
    np.matmul(K, gt_j, out=sum2)
    np.multiply(sum1, dt, out=y1)
    np.add(y0, y1, out=y1)
    return sum1, sum2, y1


_FALLBACK_OPS: dict[str, Callable[..., Any]] = {
    "assemble_w": _fallback_assemble_w,
    "assemble_adams_bdf": _fallback_assemble_adams_bdf,
    "assemble_pencil_real": _fallback_assemble_pencil_real,
    "assemble_pencil_complex": _fallback_assemble_pencil_complex,
    "max_product_matching": _fallback_max_product_matching,
    "gather_1d": _fallback_gather_1d,
    "gather_2d_f": _fallback_gather_2d_f,
    "is_strictly_sorted_csc": _fallback_is_strictly_sorted_csc,
    "submatrix_extractor": _fallback_submatrix_extractor,
    "spmv": _fallback_spmv,
    "spmv_add": _fallback_spmv_add,
    "ntrp1_into": _fallback_ntrp1_into,
    "ntrp2_into": _fallback_ntrp2_into,
    "error_norm_into": _fallback_error_norm_into,
    "rosenbrock_stage_prep": _fallback_rosenbrock_stage_prep,
}

_OVERRIDE_OPS: dict[str, Callable[..., Any]] = {}
_DISCOVERED = False
_DISCOVERING = False


def _validate_slot(name: str) -> str:
    if not isinstance(name, str) or name not in _FALLBACK_OPS:
        raise ValueError(
            f"unknown sparse_ops slot {name!r}; expected one of {SPARSE_OP_SLOTS}"
        )
    return name


def register_sparse_op(
    name: str,
    fn: Callable[..., Any],
    *,
    overwrite: bool = True,
) -> Callable[..., Any]:
    """Register an external override for a named sparse/integrator primitive slot."""
    slot = _validate_slot(name)
    if not callable(fn):
        raise TypeError(f"sparse_ops override for {slot!r} must be callable, got {type(fn).__name__!r}")
    if not overwrite and slot in _OVERRIDE_OPS:
        raise ValueError(
            f"sparse_ops slot {slot!r} already has an override (pass overwrite=True to replace)"
        )
    _OVERRIDE_OPS[slot] = fn
    return fn


def register_sparse_ops(
    mapping: Mapping[str, Callable[..., Any]],
    *,
    overwrite: bool = True,
) -> None:
    """Register multiple sparse/integrator primitive overrides from a mapping."""
    if not isinstance(mapping, Mapping):
        raise TypeError(f"mapping must be a Mapping, got {type(mapping).__name__!r}")
    for name, fn in mapping.items():
        register_sparse_op(name, fn, overwrite=overwrite)


def unregister_sparse_op(name: str) -> Callable[..., Any] | None:
    """Remove any override for ``name`` (restoring its built-in fallback)."""
    slot = _validate_slot(name)
    return _OVERRIDE_OPS.pop(slot, None)


def _register_ep_sparse_ops(ep_name: str, obj: Any) -> None:
    if obj is None:
        return
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            if k in _FALLBACK_OPS and callable(v):
                register_sparse_op(k, v, overwrite=True)
            else:
                raise ValueError(f"entry point {ep_name!r} provided invalid sparse_ops entry {k!r}")
        return
    if ep_name in _FALLBACK_OPS and callable(obj):
        register_sparse_op(ep_name, obj, overwrite=True)
        return
    # Module or namespace object exposing slot-named callables
    found = False
    for slot in SPARSE_OP_SLOTS:
        fn = getattr(obj, slot, None)
        if callable(fn):
            register_sparse_op(slot, fn, overwrite=True)
            found = True
    if not found:
        raise TypeError(
            f"entry point {ep_name!r} returned unsupported sparse_ops object {type(obj).__name__!r}"
        )


def ensure_sparse_ops_discovered() -> None:
    """Lazily discover and load ``solverz.sparse_ops`` entry points once.

    Guarded against re-entrancy so plugins calling :func:`register_sparse_op`
    or inspecting this module while loading cannot trigger recursive discovery.
    """
    global _DISCOVERED, _DISCOVERING
    if _DISCOVERED or _DISCOVERING:
        return
    _DISCOVERING = True
    try:
        eps = importlib.metadata.entry_points(group=_SPARSE_OPS_ENTRY_POINT_GROUP)
        for ep in eps:
            try:
                loaded = ep.load()
                if ep.name in _FALLBACK_OPS and callable(loaded):
                    result = loaded
                elif isinstance(loaded, Mapping):
                    result = loaded
                elif callable(loaded):
                    result = loaded()
                else:
                    result = loaded
                _register_ep_sparse_ops(ep.name, result)
            except Exception as exc:
                warnings.warn(f"Failed to load sparse_ops plugin {ep.name!r}: {exc}")
    finally:
        _DISCOVERING = False
        _DISCOVERED = True


def _reset_sparse_ops_discovery() -> None:
    """Reset the one-time discovery flag (for test isolation)."""
    global _DISCOVERED
    _DISCOVERED = False


def reset_sparse_ops() -> None:
    """Clear all overrides and reset entry-point discovery state."""
    _OVERRIDE_OPS.clear()
    _reset_sparse_ops_discovery()


def get_op(name: str) -> Callable[..., Any]:
    """Return the active callable for ``name`` (override if registered, else fallback)."""
    if not _DISCOVERED:
        ensure_sparse_ops_discovered()
    slot = _validate_slot(name)
    return _OVERRIDE_OPS.get(slot, _FALLBACK_OPS[slot])


def get_fallback_op(name: str) -> Callable[..., Any]:
    """Return the built-in fallback callable for ``name`` directly."""
    slot = _validate_slot(name)
    return _FALLBACK_OPS[slot]


def has_override(name: str) -> bool:
    """Return whether ``name`` currently has an active external override."""
    if not _DISCOVERED:
        ensure_sparse_ops_discovered()
    slot = _validate_slot(name)
    return slot in _OVERRIDE_OPS


def available_sparse_ops() -> dict[str, bool]:
    """Return a dict mapping each of the 15 slot names to whether it is overridden."""
    if not _DISCOVERED:
        ensure_sparse_ops_discovered()
    return {slot: (slot in _OVERRIDE_OPS) for slot in SPARSE_OP_SLOTS}


def active_overrides() -> tuple[str, ...]:
    """Return canonical names of all slots currently backed by an override."""
    if not _DISCOVERED:
        ensure_sparse_ops_discovered()
    return tuple(slot for slot in SPARSE_OP_SLOTS if slot in _OVERRIDE_OPS)
