import inspect

from scipy.sparse import issparse

from Solverz.solvers._solver_backend import maybe_solve_nr
from Solverz.solvers.block_lu import BlockTriangularSolver
from Solverz.solvers.nlaesolver.utilities import *


def _fn_takes_out(fn) -> bool:
    try:
        return 'out' in inspect.signature(getattr(fn, 'py_func', fn), follow_wrapped=False).parameters
    except (TypeError, ValueError):
        return False


@ae_io_parser
def nr_method(eqn: nAE,
              y: np.ndarray,
              opt: Opt = None):
    r"""
    The Newton-Raphson method.

    Parameters
    ==========

    eqn : nAE
        Numerical AE object.

    y : np.ndarray
        The initial values of variables

    opt : Opt
        The solver options, including:

        - ite_tol: 1e-5(default)|float
            The iteration error tolerance.

        - linsolver: None(default)|'klu'|'superlu'
            The sparse linear solver of the Newton step; None uses the global
            selection of ``set_linsolver`` or the ``linsolver`` context manager.

    Returns
    =======

    sol : aesol
        The aesol object.

    References
    ==========

    .. [1] https://en.wikipedia.org/wiki/Newton%27s_method

    """
    if opt is None:
        opt = Opt()

    cpp_sol = maybe_solve_nr(eqn, y, opt)
    if cpp_sol is not None:
        return cpp_sol

    stats = Stats('Newton')
    tol = opt.ite_tol
    p = eqn.p
    f_takes_out = _fn_takes_out(eqn.F)
    df = np.array(eqn.F(y, p), copy=True)
    stats.nfeval += 1
    y = np.array(y, dtype=np.result_type(y, df), copy=True)
    # Reuse the KLU symbolic ordering across the iterations and across the
    # calls: the Jacobian pattern of an nAE is fixed, so only its values change
    # between Newton steps, and a repeated solve of the same equations must not
    # pay the symbolic analysis and the row matching again. The holder lives on
    # the nAE (laesolver.model_cache); a pattern change is detected there.
    cache = model_cache(eqn)
    const_rows = getattr(eqn, 'constant_jac_rows', None)
    bts = None

    # main loop
    while np.max(np.abs(df)) > tol:

        if stats.nstep > opt.max_it:
            print(f"Cannot converge within 100 iterations. Deviation: {np.max(np.abs(df))}!")
            break

        stats.nstep += 1

        J = eqn.J(y, p)
        stats.nJeval += 1
        if const_rows is not None and issparse(J):
            if bts is None:
                bts = BlockTriangularSolver(
                    J, const_row_mask=const_rows, backend=opt.linsolver, cache=cache
                )
                stats.ndecomp += 1
            else:
                stats.ndecomp += bts.update(J)
            dy = bts.solve(df)
        else:
            dy = solve(J, df, backend=opt.linsolver, cache=cache)
            stats.ndecomp += 1
        if dy.dtype == y.dtype and dy.shape == y.shape:
            np.subtract(y, dy, out=y)
        else:
            y = y - dy
        stats.nsolve += 1
        if f_takes_out:
            eqn.F(y, p, out=df)
        else:
            np.copyto(df, eqn.F(y, p))
        stats.nfeval += 1

    if np.max(np.abs(df)) < tol:
        stats.succeed = True

    return aesol(y, stats)
