import inspect
import warnings

import numpy as np
from scipy.sparse import csc_array
from Solverz.solvers import sparse_ops
from Solverz.solvers._solver_backend import maybe_solve_dae
from Solverz.solvers.daesolver.utilities import *
from Solverz.solvers.pencil import (
    _UnionPattern,
    _csc_float64,
    _freeze_csc_indices,
)
from .ntrp15s import ntrp15s


def _fn_takes_out(fn) -> bool:
    try:
        return 'out' in inspect.signature(getattr(fn, 'py_func', fn), follow_wrapped=False).parameters
    except (TypeError, ValueError):
        return False


maxk = 5
G = np.array([1, 3 / 2, 11 / 6, 25 / 12, 137 / 60])
alpha = np.array([-37 / 200, -1 / 9, -0.0823, -0.0415, 0])
invGa = 1 / (G * (1 - alpha))
erconst = alpha * G + 1 / np.arange(2, 7)
difU = np.array([
    [-1, -2, -3, -4, -5],  # difU is its own inverse!
    [0, 1, 3, 6, 10],
    [0, 0, -1, -4, -10],
    [0, 0, 0, 1, 5],
    [0, 0, 0, 0, -1]
])
kJ = np.arange(1, maxk + 1).reshape((1, -1))
kI = kJ.T
difU = difU[0:maxk + 1, 0:maxk + 1]


@dae_io_parser
def ode15s(dae: nDAE,
           tspan: List | np.ndarray,
           y0: np.ndarray,
           opt: Opt = None):
    """
    The python implementation of MATLAB Ode15s without event detection [1]_.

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

        - rtol: 1e-3(default)|float
            The relative error tolerance
        - atol: 1e-6(default)|float
            The absolute error tolerance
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

    .. [1] L. F. Shampine and M. W. Reichelt, “The MATLAB ODE Suite,” SIAM J. Sci. Comput., vol. 18, no. 1, pp. 1–22, Jan. 1997, doi: 10.1137/S1064827594276424.

    """
    if opt is None:
        opt = Opt()
    tspan = np.array(tspan)
    tend = tspan[-1]
    t0 = tspan[0]
    if t0 > tend:
        raise ValueError(f't0: {t0} > tend: {tend}')
    cpp_sol = maybe_solve_dae(dae, tspan, y0, method='ode15s', opt=opt)
    if cpp_sol is not None:
        return cpp_sol

    stats = Stats('ode15s')

    vsize = y0.shape[0]
    if opt.hmax is None:
        opt.hmax = np.abs(tend - t0)
    nt = 0
    t = t0
    hmin = 16 * np.spacing(t0)
    uround = np.spacing(1.0)

    if opt.pbar:
        pbar = tqdm(total=tend - t0)

    dense_output = False
    n_tspan = len(tspan)
    told = t0
    if n_tspan > 2:
        dense_output = True
        inext = 1
        tnext = tspan[inext]
    else:
        n_tspan = 10001

    T = np.zeros((n_tspan,))
    T[nt] = t0
    Y = np.zeros((n_tspan, vsize))
    y0 = np.array(DaeIc(dae, y0, t0, opt.rtol), dtype=np.float64, copy=True)  # check and modify initial values
    yp0 = getyp0(dae, y0, t0)
    Y[0, :] = y0

    events = opt.event
    haveEvent = True if events is not None else False

    if haveEvent:
        value, isterminal, direction = events(t, y0)
        stop = 0
        nevent = -1
        te = np.zeros((10001,))
        ye = np.zeros((10001, vsize))
        ie = np.zeros((10001,))

    Jconstant = False
    Jcurrent = True
    threshold = opt.atol / opt.rtol
    # The initial step size
    if opt.hinit is None:
        if opt.normcontrol:
            pass
        else:
            wt = np.maximum(np.abs(y0), threshold)
            rh = 1.25 * linalg.norm(yp0 / wt, np.inf) / (opt.rtol) ** (1 / 2)
        absh = np.minimum(opt.hmax, tend - t0)
        if absh * rh > 1:
            absh = 1 / rh
        absh = np.maximum(absh, hmin)
    else:
        absh = np.minimum(opt.hmax, np.maximum(hmin, opt.hinit))

    dt = absh

    M = dae.M
    M_ro = _freeze_csc_indices(M) if _csc_float64(M, vsize) else M
    p = dae.p
    linsolver_backend = getattr(opt, 'linsolver', None)
    klu_cache = KLUCache(rgrowth_check_every=5)
    miter_pat = None
    last_hinvGak = None
    assemble_w = sparse_ops.get_op('assemble_w')
    spmv = sparse_ops.get_op('spmv')
    f_takes_out = _fn_takes_out(dae.F)
    eps = float(np.finfo(float).eps)

    # Preallocated work buffers reused across all time steps and Newton iterations.
    F_buf = np.empty(vsize, dtype=np.float64)
    rhs = np.empty(vsize, dtype=np.float64)
    del_ = np.empty(vsize, dtype=np.float64)
    psi = np.empty(vsize, dtype=np.float64)
    pred = np.empty(vsize, dtype=np.float64)
    y1 = np.empty(vsize, dtype=np.float64)
    difkp1 = np.empty(vsize, dtype=np.float64)
    invwt_buf = np.empty(vsize, dtype=np.float64)
    abs_y = np.empty(vsize, dtype=np.float64)
    work = np.empty(vsize, dtype=np.float64)
    mv_in = np.empty(vsize, dtype=np.float64)
    mv_out = np.empty(vsize, dtype=np.float64)
    g_scaled = np.empty(maxk, dtype=np.float64)

    def _build_miter(dfdy_cur, hinvGak_cur):
        nonlocal miter_pat
        M_cur = M_ro if dae.M is M else dae.M
        if _csc_float64(M_cur, vsize) and _csc_float64(dfdy_cur, vsize):
            pat = miter_pat
            if pat is None or not (pat.m.holds(M_cur) and pat.j.holds(dfdy_cur)):
                pat = miter_pat = _UnionPattern(M_cur, dfdy_cur, vsize)
            w = np.empty(pat.indices.shape[0], dtype=np.float64)
            rs = np.empty(vsize, dtype=np.float64)
            assemble_w(pat.m_slot, M_cur.data, pat.j_slot, dfdy_cur.data,
                       float(hinvGak_cur), pat.indices, pat.j_dup, pat.j_sum, w, rs)
            Miter_cur = csc_array((w, pat.indices, pat.indptr), shape=(vsize, vsize))
            Miter_cur.has_canonical_format = True
            return Miter_cur, rs
        Miter_cur = M_cur - hinvGak_cur * dfdy_cur
        rs = np.asarray(RowScale(Miter_cur), dtype=np.float64).reshape(-1)
        Miter_cur = diags_array(rs, format='csc') @ Miter_cur
        return Miter_cur, rs

    def _need_force_check(hinvGak_cur, explicit_force=False):
        nonlocal last_hinvGak
        cur = abs(float(hinvGak_cur))
        prev = last_hinvGak
        ratio_jump = False
        if prev is not None:
            ratio_jump = (prev == 0.0 and cur != 0.0) or (prev > 0.0 and (cur / prev > 5.0 or cur / prev < 0.2))
        last_hinvGak = cur
        return explicit_force or ratio_jump

    done = False

    k = 1
    K = k
    klast = k
    abshlast = absh

    dif = np.zeros((vsize, maxk + 2))
    dif[:, 0] = dt * yp0

    hinvGak = dt * invGa[k - 1]
    nconhk = 0

    if opt.numJac:
        Fty, dFdyt, nfevals = numjac(lambda t_, y_: dae.F(t_, y_, p),
                                     t,
                                     y0,
                                     dae.F(t, y0, p),
                                     1e-5 * np.ones_like(y0),
                                     0,
                                     0,
                                     0,
                                     0)
        dfdy = dFdyt[:, 0:vsize]
    else:
        dfdy = dae.J(t, y0, p)
    stats.nJeval += 1
    Miter, rscale = _build_miter(dfdy, hinvGak)

    lu = lu_decomposition(
        Miter, backend=linsolver_backend, cache=klu_cache,
        force_check=_need_force_check(hinvGak),
    )
    lu_solve_into = getattr(lu, 'solve_into', None)
    stats.ndecomp += 1
    havrate = False

    # THE MAIN LOOP
    done = False
    at_hmin = False
    while not done:
        hmin = 16 * np.spacing(t)
        absh = np.minimum(opt.hmax, np.maximum(hmin, absh))
        if absh == hmin:
            if at_hmin:
                absh = abshlast
            at_hmin = True
        else:
            at_hmin = False
        dt = absh

        # Stretch the step if within 10% of tfinal-t.
        if 1.1 * absh >= abs(tend - t):
            dt = tend - t
            absh = abs(dt)
            done = True

        if (absh != abshlast) or (k != klast):
            # Calculate difRU using cumprod and element-wise operations
            ratio = (kI - 1 - kJ * (absh / abshlast)) / kI
            difRU = np.cumprod(ratio, axis=0) @ difU
            dif[:, 0:K] = dif[:, 0:K] @ difRU[0:K, 0:K]

            hinvGak = dt * invGa[k - 1]
            nconhk = 0
            Miter, rscale = _build_miter(dfdy, hinvGak)

            lu = None
            lu = lu_decomposition(
                Miter, backend=linsolver_backend, cache=klu_cache,
                force_check=_need_force_check(hinvGak),
            )
            lu_solve_into = getattr(lu, 'solve_into', None)
            stats.ndecomp = stats.ndecomp + 1
            havrate = False

        # LOOP FOR ADVANCING ONE STEP
        nofailed = True
        while True:
            gotynew = False

            while not gotynew:
                # Compute the constant terms in the equation for y1.
                np.multiply(G[0:K], invGa[k - 1], out=g_scaled[0:K])
                np.matmul(dif[:, 0:K], g_scaled[0:K], out=psi)

                # Predict a solution at t + dt.
                tnew = t + dt
                if done:
                    tnew = tend  # Hit end point exactly.

                dt = tnew - t  # Purify dt.
                np.sum(dif[:, 0:K], axis=1, out=pred)
                np.add(y0, pred, out=pred)
                np.copyto(y1, pred)

                # Initialize difkp1 to zero for the iteration to compute y1.
                difkp1.fill(0.0)

                if opt.normcontrol:
                    # Compute the norm of y1.
                    normynew = np.linalg.norm(y1)

                    # Calculate invwt and minnrm for norm control.
                    invwt = 1 / max(max(np.linalg.norm(y0), normynew), threshold)
                    minnrm = 100 * eps * (normynew * invwt)
                else:
                    # Calculate invwt and minnrm without norm control.
                    np.abs(y0, out=abs_y)
                    np.abs(y1, out=work)
                    np.maximum(abs_y, work, out=invwt_buf)
                    np.maximum(invwt_buf, threshold, out=invwt_buf)
                    np.reciprocal(invwt_buf, out=invwt_buf)
                    invwt = invwt_buf
                    np.multiply(y1, invwt, out=work)
                    np.abs(work, out=work)
                    minnrm = 100.0 * eps * float(np.max(work))

                tooslow = False
                M_cur = M_ro if dae.M is M else dae.M
                # Iterate with simplified Newton method
                for iter in range(1, opt.ode15smaxit + 1):

                    # Compute the right-hand side (rhs) into preallocated buffers
                    if f_takes_out:
                        dae.F(tnew, y1, p, out=F_buf)
                    else:
                        np.copyto(F_buf, dae.F(tnew, y1, p))
                    np.add(psi, difkp1, out=mv_in)
                    spmv(M_cur, mv_in, out=mv_out)
                    np.multiply(F_buf, hinvGak, out=rhs)
                    np.subtract(rhs, mv_out, out=rhs)

                    # Account for row scaling
                    np.multiply(rhs, rscale, out=rhs)

                    # Solve the linear system to get del
                    if lu_solve_into is not None:
                        lu_solve_into(rhs, del_)
                    else:
                        np.copyto(del_, lu.solve(rhs))

                    # Compute the norm of del
                    if opt.normcontrol:
                        newnrm = np.linalg.norm(del_) * invwt
                    else:
                        np.multiply(del_, invwt, out=work)
                        np.abs(work, out=work)
                        newnrm = float(np.max(work))

                    # Update difkp1 and y1 in place
                    np.add(difkp1, del_, out=difkp1)
                    np.add(pred, difkp1, out=y1)

                    # Check convergence criteria
                    if newnrm <= minnrm:
                        gotynew = True
                        break
                    elif iter == 1:
                        if havrate:
                            errit = newnrm * rate / (1 - rate)
                            if errit <= 0.05 * opt.rtol:  # More stringent when using old rate
                                gotynew = True
                                break
                        else:
                            rate = 0
                    elif newnrm > 0.9 * oldnrm:
                        tooslow = True
                        break
                    else:
                        rate = max(0.9 * rate, newnrm / oldnrm)
                        havrate = True
                        errit = newnrm * rate / (1 - rate)
                        if errit <= 0.5 * opt.rtol:
                            gotynew = True
                            break
                        elif iter == opt.ode15smaxit:
                            tooslow = True
                            break
                        elif 0.5 * opt.rtol < errit * rate ** (opt.ode15smaxit - iter):
                            tooslow = True
                            break

                    oldnrm = newnrm
                # Update evaluation and solve counts
                stats.nfeval += iter
                stats.nsolve += iter

                if tooslow:
                    stats.nreject += 1
                    # speed up the iteration by forming new linearization or reducing dt
                    if not Jcurrent:
                        if opt.numJac:
                            Fty, dFdyt, nfevals = numjac(lambda t_, y_: dae.F(t_, y_, p),
                                                         t,
                                                         y0,
                                                         dae.F(t, y0, p),
                                                         1e-5 * np.ones_like(y0),
                                                         0,
                                                         0,
                                                         0,
                                                         0)
                            dfdy = dFdyt[:, 0:vsize]
                        else:
                            dfdy = dae.J(t, y0, p)
                        stats.nJeval += 1
                        Jcurrent = True
                    elif absh <= hmin:
                        print(f"Error exit of ode15s at time = {t}: step size too small dt = {dt}.\n")
                        stats.ret = 'failed'
                        break
                    else:
                        abshlast = absh
                        absh = max(0.3 * absh, hmin)
                        dt = absh
                        done = False

                        ratio = (kI - 1 - kJ * (absh / abshlast)) / kI
                        difRU = np.cumprod(ratio, axis=0) @ difU
                        dif[:, 0:K] = dif[:, 0:K] @ difRU[0:K, 0:K]

                        hinvGak = dt * invGa[k - 1]
                        nconhk = 0
                    Miter, rscale = _build_miter(dfdy, hinvGak)

                    lu = None
                    lu = lu_decomposition(
                        Miter, backend=linsolver_backend, cache=klu_cache,
                        force_check=_need_force_check(hinvGak, explicit_force=True),
                    )
                    lu_solve_into = getattr(lu, 'solve_into', None)
                    stats.ndecomp += 1
                    havrate = False

            # Calculate the error based on normcontrol flag
            if opt.normcontrol:
                err = np.linalg.norm(difkp1) * invwt * erconst[k - 1]
            else:
                np.multiply(difkp1, invwt, out=work)
                np.abs(work, out=work)
                err = float(np.max(work)) * erconst[k - 1]

            # Check for non-negative constraints and update error if necessary
            # if nonNegative and (err <= rtol) and np.any(ynew[idxNonNegative] < 0):
            #     if normcontrol:
            #         errNN = np.linalg.norm(np.maximum(0, -ynew[idxNonNegative])) * invwt
            #     else:
            #         errNN = np.linalg.norm(np.maximum(0, -ynew[idxNonNegative]) / thresholdNonNegative, ord=np.inf)
            #
            #     if errNN > rtol:
            #         err = errNN

            if err > opt.rtol:  # Failed step
                stats.nreject += 1

                if absh <= hmin:
                    print(f"Error exit of RODAS at time = {t}: step size too small dt = {dt}.\n")
                    stats.ret = 'failed'
                    break

                abshlast = absh

                if nofailed:
                    nofailed = False
                    hopt = absh * max(0.1, 0.833 * (opt.rtol / err) ** (1 / (k + 1)))  # 1/1.2

                    if k > 1:
                        if opt.normcontrol:
                            errkm1 = np.linalg.norm(dif[:, k - 1] + difkp1) * invwt * erconst[k - 2]
                        else:
                            np.add(dif[:, k - 1], difkp1, out=work)
                            np.multiply(work, invwt, out=work)
                            np.abs(work, out=work)
                            errkm1 = float(np.max(work)) * erconst[k - 2]

                        hkm1 = absh * max(0.1, 0.769 * (opt.rtol / errkm1) ** (1 / k))  # 1/1.3

                        if hkm1 > hopt:
                            hopt = min(absh, hkm1)  # don't allow step size increase
                            k -= 1
                            K = k

                    absh = max(hmin, hopt)
                else:
                    absh = max(hmin, 0.5 * absh)

                dt = absh

                if absh < abshlast:
                    done = False

                ratio = (kI - 1 - kJ * (absh / abshlast)) / kI
                difRU = np.cumprod(ratio, axis=0) @ difU
                dif[:, 0:K] = dif[:, 0:K] @ difRU[0:K, 0:K]

                hinvGak = dt * invGa[k - 1]
                nconhk = 0
                Miter, rscale = _build_miter(dfdy, hinvGak)

                lu = None
                lu = lu_decomposition(
                    Miter, backend=linsolver_backend, cache=klu_cache,
                    force_check=_need_force_check(hinvGak, explicit_force=True),
                )
                lu_solve_into = getattr(lu, 'solve_into', None)
                stats.ndecomp += 1
                havrate = False

            else:  # Successful step
                break

        stats.nstep += 1

        dif[:, k + 1] = difkp1 - dif[:, k]
        dif[:, k] = difkp1
        for j in range(k, 0, -1):
            dif[:, j - 1] += dif[:, j]

        # event detection
        if haveEvent:
            pass

        told = t
        # output sol
        if dense_output:
            while tnew >= tnext > told:
                ynext = ntrp15s(tnext, tnew, y1, dt, dif, k)
                nt = nt + 1
                if nt == n_tspan:
                    n_tspan = n_tspan + 1000
                    T = np.concatenate([T, np.zeros(1000)])
                    Y = np.concatenate([Y, np.zeros((1000, vsize))])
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
            nt += 1
            if nt == n_tspan:
                n_tspan = n_tspan + 1000
                T = np.concatenate([T, np.zeros(1000)])
                Y = np.concatenate([Y, np.zeros((1000, vsize))])
            T[nt] = tnew
            Y[nt] = y1

            if opt.pbar:
                pbar.update(T[nt] - T[nt - 1])

        if done:
            break

        klast = k
        abshlast = absh

        nconhk = min(nconhk + 1, maxk + 2)

        if nconhk >= k + 2:
            temp = 1.2 * (err / opt.rtol) ** (1 / (k + 1))
            if temp > 0.1:
                hopt = absh / temp
            else:
                hopt = 10 * absh
            kopt = k

            # reduce order?
            if k > 1:
                if opt.normcontrol:
                    errkm1 = np.linalg.norm(dif[:, k - 1]) * invwt * erconst[k - 2]
                else:
                    np.multiply(dif[:, k - 1], invwt, out=work)
                    np.abs(work, out=work)
                    errkm1 = float(np.max(work)) * erconst[k - 2]

                temp = 1.3 * (errkm1 / opt.rtol) ** (1 / k)
                if temp > 0.1:
                    hkm1 = absh / temp
                else:
                    hkm1 = 10 * absh

                if hkm1 > hopt:
                    hopt = hkm1
                    kopt = k - 1

            # increase order?
            if k < maxk:
                if opt.normcontrol:
                    errkp1 = np.linalg.norm(dif[:, k + 1]) * invwt * erconst[k]
                else:
                    np.multiply(dif[:, k + 1], invwt, out=work)
                    np.abs(work, out=work)
                    errkp1 = float(np.max(work)) * erconst[k]

                temp = 1.4 * (errkp1 / opt.rtol) ** (1 / (k + 2))
                if temp > 0.1:
                    hkp1 = absh / temp
                else:
                    hkp1 = 10 * absh

                if hkp1 > hopt:
                    hopt = hkp1
                    kopt = k + 1

            # update dt and order
            if hopt > absh:
                absh = hopt
                if k != kopt:
                    k = kopt
                    K = k

        # update the integration one step (copy into y0 so y1 buffer stays distinct)
        t = tnew
        np.copyto(y0, y1)

        if opt.normcontrol:
            normy = normynew
        Jcurrent = Jconstant

    T = T[0:nt + 1]
    Y = Y[0:nt + 1]

    if opt.pbar:
        pbar.close()

    if haveEvent:
        pass
        # te = te[0:nevent + 1]
        # ye = ye[0:nevent + 1]
        # ie = ie[0:nevent + 1]
        # return daesol(T, Y, te, ye, ie, stats)
    else:
        return daesol(T, Y, stats=stats)


def RowScale(Miter):
    # TODO: RowScale performs the row manipulation, which is not suitable for csc type

    RowScale = 1 / np.max(np.abs(Miter), axis=1).toarray()

    return RowScale
