import os
import sys
import warnings

from Solverz.solvers._solver_backend import maybe_solve_dae
from Solverz.solvers.daesolver.utilities import *
from Solverz.solvers.daesolver.rodas.param import Rodas_param

_NOT_CALLER = (os.path.abspath(__file__), os.path.abspath(dae_io_parser.__code__.co_filename))


def _caller_stacklevel():
    """Stack level of the first frame outside this module and the dae_io_parser wrapper."""
    frame, level = sys._getframe(1), 1
    while frame is not None and os.path.abspath(frame.f_code.co_filename) in _NOT_CALLER:
        frame, level = frame.f_back, level + 1
    return level


@dae_io_parser
def Rodas(dae: nDAE,
          tspan: List | np.ndarray,
          y0: np.ndarray,
          opt: Opt = None):
    r"""
    The stiffly accurate Rosenbrock methods including Rodas4 [1]_, Rodasp [2]_, Rodas5p [3]_.

    Parameters
    ==========

    dae : nDAE
        Numerical DAE object.

    tspan : List | np.ndarray
        Either
        - a list specifying [t0, tend], or
        - a `np.ndarray` specifying the time nodes that you are concerned about

    y0 : np.ndarray
        The initial values of variables

    opt : Opt
        The solver options, including:

        - scheme: 'rodas4'(default)|'rodasp'|'rodas5p'
            The rodas scheme
        - rtol: 1e-3(default)|float
            The relative error tolerance
        - atol: 1e-6(default)|float
            The absolute error tolerance
        - event: Callable
            The simulation events, with $t$ and $y$ being args,
            and `value`, `is_terminal` and `direction` being outputs
        - fixed_h: False(default)|bool
            To use fixed step size
        - hinit: None(default)|float
            Initial step size
        - hmax: None(default)|float
            Maximum step size.
        - pbar: False(default)|bool
            To display progress bar

    Returns
    =======

    sol : daesol
        The daesol object.


    References
    ==========

    .. [1] Hairer and Wanner, Solving Ordinary Differential Equations II , 2nd ed. Berlin, Heidelberg, Germany: Springer-Verlag, 1996.
    .. [2] Steinebach, Order-reduction of ROW-methods for DAEs and method of lines applications. Preprint-Nr. 1741, FB Mathematik, TH Darmstadt, 1995
    .. [3] Steinebach, “Construction of rosenbrock-wanner method rodas5p and numerical benchmarks within the julia differential equations package,” BIT, vol. 63, no. 27, Jun 2023.
    """
    warnings.warn("Rodas is deprecated. Use Rodas3, Rodas4, Rodasp or Rodas5P from "
                  "Solverz.integrator, called as Rodas4()(dae, tspan, y0, opt); the class "
                  "selects the method, not opt.scheme. Rodas4(legacy_compat=True) and the "
                  "other three reproduce Rodas on adaptive runs without events, given the "
                  "class that matches opt.scheme and an Opt that no earlier Rodas call has "
                  "changed; the user guide lists the conditions.",
                  DeprecationWarning, stacklevel=_caller_stacklevel())

    if opt is None:
        opt = Opt()
    tspan = np.array(tspan)
    tend = tspan[-1]
    t0 = tspan[0]
    if t0 > tend:
        raise ValueError(f't0: {t0} > tend: {tend}')
    cpp_sol = maybe_solve_dae(dae, tspan, y0, method=opt.scheme, opt=opt)
    if cpp_sol is not None:
        return cpp_sol

    stats = Stats(opt.scheme)

    rparam = Rodas_param(opt.scheme)
    vsize = y0.shape[0]
    if opt.hmax is None:
        opt.hmax = np.abs(tend - t0)
    nt = 0
    t = t0
    hmin = 16 * np.spacing(t0)
    uround = np.spacing(1.0)
    # Dense output may emit many requested points inside one accepted step.
    # Reserve the full requested grid plus one terminal event before writing it.
    output_capacity = max(10001, len(tspan) + 1)
    T = np.zeros((output_capacity,))
    T[nt] = t0
    Y = np.zeros((output_capacity, vsize))
    y0 = DaeIc(dae, y0, t0, opt.rtol)  # check and modify initial values
    Y[0, :] = y0

    if opt.pbar:
        pbar = tqdm(total=tend - t0)

    dense_output = False
    n_tspan = len(tspan)
    told = t0
    if n_tspan > 2:
        dense_output = True
        inext = 1
        tnext = tspan[inext]

    events = opt.event
    haveEvent = True if events is not None else False

    if haveEvent:
        value, isterminal, direction = events(t, y0)
    stop = 0
    nevent = -1
    te = np.zeros((10001,))
    ye = np.zeros((10001, vsize))
    ie = np.zeros((10001,))

    # The initial step size
    if opt.hinit is None:
        dt = 1e-6 * (tend - t0)
    else:
        dt = opt.hinit

    dt = np.maximum(dt, hmin)
    dt = np.minimum(dt, opt.hmax)

    M = dae.M
    p = dae.p
    linsolver = resolve_backend(getattr(opt, 'linsolver', None))
    # Keeps the KLU symbolic analysis and numeric handle pool, or the SuperLU
    # column ordering, of the iteration matrix, whose pattern the steps share.
    klu_cache = KLUCache()
    lu = None
    done = False
    reject = 0
    # Whether the row-equilibration reduction densifies (sparse iteration
    # matrix) or is already dense is fixed for the whole integration, so
    # decide it once on the first reduction instead of per step.
    rscale_to_dense = None
    while not done:
        # step size too small
        # pass

        if np.abs(dt) < uround:
            print(f"Error exit of RODAS at time = {t}: step size too small h = {dt}.\n")
            stats.ret = 'failed'
            break

        if reject > 100:
            print(f"Step rejected over 100 times at time = {t}.\n")
            stats.ret = 'failed'
            break

        # Stretch the step if within 10% of T-t.
        if t + dt >= tend:
            dt = tend - t
        else:
            dt = np.minimum(dt, 0.5 * (tend - t))

        if opt.fix_h:
            dt = opt.hinit

        if done:
            break
        K = np.zeros((vsize, rparam.s))

        if reject == 0:
            J = dae.J(t, y0, p)
            stats.nJeval += 1

        dfdt0 = dt * dfdt(dae, t, y0)
        rhs = dae.F(t, y0, p) + rparam.g[0] * dfdt0
        stats.nfeval = stats.nfeval + 1

        # Row-equilibrate the iteration matrix (rscale = 1/max|row|) before
        # the LU, matching NDF.perf_lu. On tightly-coupled DAEs (e.g. IEGS
        # with gas-Pa and EPS-pu blocks linked by an algebraic coupling) the
        # unscaled M - dt*gamma*J is so ill-conditioned that the LU returns
        # ~1e100 garbage and the integration NaN-storms; row scaling keeps
        # the solve well-conditioned. The rhs is scaled by the same factor,
        # so every stage solution is unchanged.
        Miter = M - dt * rparam.gamma * J
        # Row max |.| of the (changing) iteration matrix. A sparse Miter
        # yields a sparse column that must be densified; a dense Miter
        # (made_numerical(sparse=False)) yields an ndarray with no
        # ``.toarray()``. The sparse/dense nature is invariant, so judge
        # it once (first reduction) rather than per step.
        row_max = np.max(np.abs(Miter), axis=1)
        if rscale_to_dense is None:
            rscale_to_dense = hasattr(row_max, 'toarray')
        if rscale_to_dense:
            row_max = row_max.toarray()
        rscale = (1.0 / np.asarray(row_max)).ravel()
        Miter = diags_array(rscale, format='csc') @ Miter
        lu = None  # release previous handle to klu_cache before refactorizing
        try:
            lu = lu_decomposition(Miter, backend=linsolver, cache=klu_cache)
        except RuntimeError:
            break
        stats.ndecomp = stats.ndecomp + 1
        K[:, 0] = lu.solve(rscale * rhs)

        for j in range(1, rparam.s):
            sum_1 = K @ rparam.alpha[:, j]
            sum_2 = K @ rparam.gammatilde[:, j]
            y1 = y0 + dt * sum_1

            rhs = dae.F(t + dt * rparam.a[j], y1, p) + M @ sum_2 + rparam.g[j] * dfdt0
            stats.nfeval = stats.nfeval + 1
            sol = lu.solve(rscale * rhs)
            K[:, j] = sol - sum_2
        stats.nsolve += rparam.s

        sum_1 = K @ (dt * rparam.b)
        ynew = y0 + sum_1
        if not opt.fix_h:
            sum_2 = K @ (dt * rparam.bd)
            SK = (opt.atol + opt.rtol * abs(ynew)).reshape((-1,))
            err = np.max(np.abs((sum_1 - sum_2) / SK))
            if np.any(np.isinf(ynew)) or np.any(np.isnan(ynew)):
                err = 1.0e6
                print('Warning Rodas: NaN or Inf occurs.')
            err = np.maximum(err, 1.0e-6)
            fac = opt.f_savety / (err ** (1 / rparam.pord))
            fac = np.minimum(opt.facmax, np.maximum(opt.fac1, fac))
            dtnew = dt * fac
        else:
            err = 1.0
            dtnew = dt

        if err <= 1.0:
            reject = 0
            told = t
            t = t + dt

            stats.nstep = stats.nstep + 1
            # events
            if haveEvent:
                valueold = value
                value, isterminal, direction = events(t, ynew)
                value_save = value
                # Include a root exactly at the accepted endpoint. A
                # strict sign-product test loses positive -> zero -> negative.
                # An initial zero is left alone, preserving the event API's
                # initial-point convention.
                ff = np.where((value * valueold < 0) | ((value == 0) & (valueold != 0)))[0]
                if ff.size > 0:
                    for i in ff:
                        v0 = valueold[i]
                        v1 = value[i]
                        detect = 1
                        if direction[i] < 0 and v0 <= v1:
                            detect = 0
                        if direction[i] > 0 and v0 >= v1:
                            detect = 0
                        if detect:
                            iterate = 1
                            tL = told
                            tR = t
                            if np.abs(v1 - v0) > uround:
                                tevent = told - v0 * dt / (v1 - v0)  # initial guess for tevent
                            else:
                                iterate = 0
                                tevent = t
                                ynext = ynew

                            tol = 128 * np.max([np.spacing(told), np.spacing(t)])
                            tol = np.min([tol, np.abs(t - told)])
                            while iterate > 0:
                                iterate = iterate + 1
                                tau = (tevent - told) / dt
                                ynext = ntrp(y0,
                                             ynew,
                                             told,
                                             dt,
                                             opt.scheme,
                                             rparam,
                                             K,
                                             tau,
                                             dae)
                                value, isterminal, direction = events(tevent, ynext)
                                if v1 * value[i] < 0:
                                    tL = tevent
                                    tevent = 0.5 * (tevent + tR)
                                    v0 = value[i]
                                elif v0 * value[i] < 0:
                                    tR = tevent
                                    tevent = 0.5 * (tL + tevent)
                                    v1 = value[i]
                                else:
                                    iterate = 0
                                if (tR - tL) < tol:
                                    iterate = 0
                                if iterate > 100:
                                    print(f"Lost Event in interval [{told}, {t}].\n")
                                    break
                            # The exclusion interval separates repeated reports
                            # of the SAME event. A real crossing can occur
                            # arbitrarily soon after an accepted step.
                            previous = te[:nevent + 1][ie[:nevent + 1] == i]
                            if previous.size and np.abs(tevent - previous[-1]) < opt.event_duration:
                                value = value_save
                                continue
                            t = tevent
                            ynew = ynext
                            nevent += 1
                            te[nevent] = tevent
                            ie[nevent] = i
                            ye[nevent] = ynext
                            value, isterminal, direction = events(tevent, ynext)
                            value = value_save
                            if isterminal[i]:
                                if dense_output:
                                    if tnext >= tevent:
                                        tnext = tevent
                                stop = 1
                                break

            if dense_output:  # dense_output
                while t >= tnext > told:
                    tau = (tnext - told) / dt
                    ynext = ntrp(y0,
                                 ynew,
                                 told,
                                 dt,
                                 opt.scheme,
                                 rparam,
                                 K,
                                 tau,
                                 dae)
                    nt = nt + 1
                    T[nt] = tnext
                    Y[nt] = ynext

                    if opt.pbar:
                        pbar.update(T[nt] - T[nt - 1])

                    if haveEvent and stop:
                        if tnext >= tevent:
                            break

                    inext = inext + 1
                    if inext <= n_tspan - 1:
                        tnext = tspan[inext]
                        if haveEvent and stop:
                            if tnext >= tevent:
                                tnext = tevent
                    else:
                        tnext = tend + dt
            else:
                nt = nt + 1
                T[nt] = t
                Y[nt] = ynew

                if opt.pbar:
                    pbar.update(T[nt] - T[nt - 1])

            if nt == T.shape[0] - 1:
                # warnings.warn("Time steps more than 10000! Rodas breaks. Try input a smaller tspan!")
                # done = True
                T = np.concatenate([T, np.zeros(1000)])
                Y = np.concatenate([Y, np.zeros((1000, vsize))])

            if np.abs(tend - t) < uround or stop:
                done = True
            y0 = ynew
            opt.facmax = opt.fac2

        else:
            reject = reject + 1
            stats.nreject = stats.nreject + 1
            opt.facmax = 1
        dt = np.min([opt.hmax, np.max([hmin, dtnew])])

    T = T[0:nt + 1]
    Y = Y[0:nt + 1]

    if opt.pbar:
        pbar.close()

    if haveEvent:
        if nevent >= 0:
            te = te[0:nevent + 1]
            ye = ye[0:nevent + 1]
            ie = ie[0:nevent + 1]
            return daesol(T, Y, te, ye, ie, stats)
        else:
            return daesol(T, Y, stats=stats)
    else:
        return daesol(T, Y, stats=stats)


def dfdt(dae: nDAE, t, y):
    tscale = np.maximum(0.1 * np.abs(t), 1e-8)
    ddt = t + np.sqrt(np.spacing(1)) * tscale - t
    f0 = dae.F(t, y, dae.p)
    f1 = dae.F(t + ddt, y, dae.p)
    return (f1 - f0) / ddt


def ntrp(y0,
         ynew,
         told,
         dt,
         scheme,
         rparam,
         K,
         tau,
         dae):
    if scheme != 'rodas3':
        ynext = ntrp1(y0,
                      tau,
                      dt,
                      K,
                      rparam.b,
                      rparam.c,
                      rparam.d,
                      rparam.e)
    else:
        ynext = ntrp2(y0,
                      ynew,
                      dae.F(told, y0, dae.p),
                      dae.F(told+dt, ynew, dae.p),
                      tau,
                      dt)
    return ynext


@njit(cache=True)
def ntrp1(y0, tau, dt, K, b, c, d, e):
    ynew = y0 + tau * dt * K @ (b + (tau - 1) * (c + tau * (d + tau * e)))
    return ynew


@njit(cache=True)
def ntrp2(y0, y1, F0, F1, tau, dt):
    ynew = ((1 - tau) * y0 + tau * y1 +
            tau * (tau - 1) * ((1 - 2 * tau) * (y1 - y0) + (tau - 1) * dt * F0 + tau * dt * F1))
    return ynew
