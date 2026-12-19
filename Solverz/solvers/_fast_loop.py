"""Optional lazy passthrough to Solarz Mode-2 C++20 native solver loops (EHN-006).

``Solverz`` remains 100% standalone when ``Solarz`` is not installed: all
imports of ``Solarz.solvers.native_loops`` are lazy and guarded by
``try/except ImportError``. When ``opt.fast_loop`` is ``False``, no import
or capability check is performed at all.
"""
from __future__ import annotations

import copy
from typing import Any, Sequence

import numpy as np


def _resolve_fast_loop(opt: Any) -> Any:
    if opt is None:
        return 'auto'
    return getattr(opt, 'fast_loop', 'auto')


def _import_native_loops():
    try:
        import Solarz.solvers.native_loops as nl
        return nl
    except ImportError:
        return None


def maybe_solve_nr(eqn: Any, y0: Any, opt: Any = None):
    """Dispatch ``nr_method`` to Solarz Mode-2 when eligible; else return ``None``."""
    fl = _resolve_fast_loop(opt)
    if fl is False:
        return None

    if np.iscomplexobj(y0):
        if fl is True:
            raise RuntimeError(
                "Mode-2 fast_loop=True requested for nr_method, but complex initial state y0 is unsupported"
            )
        return None

    if getattr(eqn, 'constant_jac_rows', None) is not None:
        if fl is True:
            raise RuntimeError(
                "Mode-2 fast_loop=True requested for nr_method, but constant_jac_rows requires Mode-1 BlockTriangularSolver"
            )
        return None

    nl = _import_native_loops()
    if nl is None:
        if fl is True:
            raise RuntimeError(
                "Mode-2 fast_loop=True requested for nr_method, but Solarz.solvers.native_loops is not installed"
            )
        return None

    ok, reason = nl.can_use_fast_loop(eqn, 'nr', opt)
    if not ok:
        if fl is True:
            raise RuntimeError(
                f"Mode-2 fast_loop=True requested for nr_method but unavailable: {reason}"
            )
        return None

    return nl.solve_nr(eqn, y0, opt, fast_loop=True)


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
    """Dispatch ``Solverz.integrator.solve`` / ``Algorithm.__call__`` to Solarz Mode-2."""
    fl = _resolve_fast_loop(opt)
    if fl is False:
        return None

    nl = _import_native_loops()
    if nl is None:
        if fl is True:
            raise RuntimeError(
                "Mode-2 fast_loop=True requested, but Solarz.solvers.native_loops is not installed"
            )
        return None

    ok, reason = nl.can_use_fast_loop(
        dae, alg, opt, callbacks=callbacks, tstops=tstops
    )
    if not ok:
        if fl is True:
            raise RuntimeError(
                f"Mode-2 fast_loop=True requested for {type(alg).__name__} but unavailable: {reason}"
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
        fast_loop=True,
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
    ``implicit_trapezoid``, ``backward_euler``) to Solarz Mode-2 when eligible."""
    fl = _resolve_fast_loop(opt)
    if fl is False:
        return None

    nl = _import_native_loops()
    if nl is None:
        if fl is True:
            raise RuntimeError(
                f"Mode-2 fast_loop=True requested for {method!r}, but Solarz.solvers.native_loops is not installed"
            )
        return None

    eff_opt = opt
    if fixed_step_size is not None:
        if fixed_step_size <= 0:
            if fl is True:
                raise ValueError(f"step_size must be positive, got {fixed_step_size!r}")
            return None
        eff_opt = copy.copy(opt) if opt is not None else None
        if eff_opt is not None:
            eff_opt.fix_h = True
            eff_opt.hinit = float(fixed_step_size)

    ok, reason = nl.can_use_fast_loop(dae, method, eff_opt)
    if not ok:
        if fl is True:
            raise RuntimeError(
                f"Mode-2 fast_loop=True requested for {method!r} but unavailable: {reason}"
            )
        return None

    return nl.solve_dae(
        dae,
        tspan,
        y0,
        method=method,
        opt=eff_opt,
        fast_loop=True,
    )


__all__ = [
    "maybe_solve_nr",
    "maybe_solve_integrator",
    "maybe_solve_dae",
]
