"""Optional lazy passthrough to Solarz Mode-2 C++20 native solver loops (EHN-006).

``Solverz`` remains 100% standalone when ``Solarz`` is not installed: all
imports of ``Solarz.solvers.native_loops`` are lazy and guarded by
``try/except ImportError``. When ``opt.solver_backend`` is ``'python'``, no
import or capability check is performed at all.
"""
from __future__ import annotations

import copy
from typing import Any, Sequence

import numpy as np

_VALID_SOLVER_BACKENDS = ('auto', 'cpp', 'python')


def _resolve_solver_backend(opt: Any) -> str:
    if opt is None:
        return 'auto'
    raw = getattr(opt, 'solver_backend', 'auto')
    if not isinstance(raw, str):
        raise ValueError(
            f"solver_backend must be 'auto', 'cpp', or 'python'; got {raw!r}"
        )
    sb = raw.lower()
    if sb not in _VALID_SOLVER_BACKENDS:
        raise ValueError(
            f"solver_backend must be 'auto', 'cpp', or 'python'; got {raw!r}"
        )
    return sb


def _import_native_loops():
    try:
        import Solarz.solvers.native_loops as nl
        return nl
    except ImportError:
        return None


def maybe_solve_nr(eqn: Any, y0: Any, opt: Any = None):
    """Dispatch ``nr_method`` to Solarz C++ solver when eligible; else return ``None``."""
    sb = _resolve_solver_backend(opt)
    if sb == 'python':
        return None

    if np.iscomplexobj(y0):
        if sb == 'cpp':
            raise RuntimeError(
                "solver_backend='cpp' requested for nr_method, but complex initial state y0 is unsupported"
            )
        return None

    if getattr(eqn, 'constant_jac_rows', None) is not None:
        if sb == 'cpp':
            raise RuntimeError(
                "solver_backend='cpp' requested for nr_method, but constant_jac_rows requires Python BlockTriangularSolver"
            )
        return None

    nl = _import_native_loops()
    if nl is None:
        if sb == 'cpp':
            raise RuntimeError(
                "solver_backend='cpp' requested for nr_method, but Solarz.solvers.native_loops is not installed"
            )
        return None

    ok, reason = nl.can_use_cpp_solver(eqn, 'nr', opt)
    if not ok:
        if sb == 'cpp':
            raise RuntimeError(
                f"solver_backend='cpp' requested for nr_method but unavailable: {reason}"
            )
        return None

    return nl.solve_nr(eqn, y0, opt, solver_backend='cpp')


def maybe_solve_integrator(
    dae: Any,
    tspan: Any,
    y0: Any,
    alg: Any,
    opt: Any = None,
    *,
    callbacks: Sequence[Any] = (),
    tstops: Sequence[float] = (),
    validate: Any = None,
):
    """Dispatch ``Solverz.integrator.solve`` / ``Algorithm.__call__`` to Solarz C++ solver."""
    sb = _resolve_solver_backend(opt)
    if sb == 'python':
        return None

    nl = _import_native_loops()
    if nl is None:
        if sb == 'cpp':
            raise RuntimeError(
                "solver_backend='cpp' requested, but Solarz.solvers.native_loops is not installed"
            )
        return None

    ok, reason = nl.can_use_cpp_solver(
        dae, alg, opt, callbacks=callbacks, tstops=tstops
    )
    if not ok:
        if sb == 'cpp':
            raise RuntimeError(
                f"solver_backend='cpp' requested for {type(alg).__name__} but unavailable: {reason}"
            )
        return None

    if callable(validate):
        validate()

    return nl.solve_dae(
        dae,
        tspan,
        y0,
        method=alg,
        opt=opt,
        callbacks=callbacks,
        tstops=tstops,
        solver_backend='cpp',
    )


def maybe_solve_dae(
    dae: Any,
    tspan: Any,
    y0: Any,
    method: str,
    opt: Any = None,
    *,
    fixed_step_size: float | None = None,
):
    """Dispatch legacy/function DAE solvers (``Rodas``, ``Radau``, ``ode15s``,
    ``implicit_trapezoid``, ``backward_euler``) to Solarz C++ solver when eligible."""
    sb = _resolve_solver_backend(opt)
    if sb == 'python':
        return None

    nl = _import_native_loops()
    if nl is None:
        if sb == 'cpp':
            raise RuntimeError(
                f"solver_backend='cpp' requested for {method!r}, but Solarz.solvers.native_loops is not installed"
            )
        return None

    eff_opt = opt
    if fixed_step_size is not None:
        if fixed_step_size <= 0:
            if sb == 'cpp':
                raise ValueError(f"step_size must be positive, got {fixed_step_size!r}")
            return None
        eff_opt = copy.copy(opt) if opt is not None else None
        if eff_opt is not None:
            eff_opt.fix_h = True
            eff_opt.hinit = float(fixed_step_size)

    ok, reason = nl.can_use_cpp_solver(dae, method, eff_opt)
    if not ok:
        if sb == 'cpp':
            raise RuntimeError(
                f"solver_backend='cpp' requested for {method!r} but unavailable: {reason}"
            )
        return None

    return nl.solve_dae(
        dae,
        tspan,
        y0,
        method=method,
        opt=eff_opt,
        solver_backend='cpp',
    )


__all__ = [
    "maybe_solve_nr",
    "maybe_solve_integrator",
    "maybe_solve_dae",
]
