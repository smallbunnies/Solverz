from typing import Callable, Literal


class Opt:
    def __init__(self,
                 atol=1e-6,
                 rtol=1e-3,
                 f_savety=0.9,
                 facmax=6,
                 fac1=0.2,
                 fac2=6,
                 scheme='rodas4',
                 ite_tol=1e-5,
                 fix_h: bool = False,
                 hinit=None,
                 hmax=None,
                 pbar=False,
                 stats=False,
                 step_size=1e-3,
                 event: Callable = None,
                 event_duration=1e-8,
                 partial_decompose=False,
                 ode15smaxit=4,
                 ndfmaxit=4,
                 normcontrol=False,
                 numJac=False,
                 max_it=100,
                 profile=False,
                 linsolver=None,
                 solver_backend: Literal['auto', 'cpp', 'python'] = 'auto'):
        self.atol = atol
        self.rtol = rtol
        self.f_savety = f_savety
        self.facmax = facmax
        self.fac1 = fac1
        self.fac2 = fac2
        self.fix_h = fix_h  # To force the step sizes to be invariant. This is not robust.
        self.hinit = hinit
        self.hmax = hmax
        self.scheme = scheme
        self.pbar = pbar
        self.ite_tol = ite_tol  # tol for iterative solver
        self.stats = stats
        self.step_size = step_size
        self.event = event
        self.event_duration = event_duration
        self.partial_decompose = partial_decompose
        self.ode15smaxit = ode15smaxit
        self.ndfmaxit = ndfmaxit
        self.normcontrol = normcontrol
        self.numJac = numJac
        self.max_it = max_it
        self.profile = profile
        # None -> use the global selection (set_linsolver / linsolver context
        # manager / SOLVERZ_LINSOLVER, default 'klu'); any registered backend
        # name ('klu', 'superlu', or a custom backend registered via
        # register_linsolver) overrides this solve, degrading along
        # requested -> 'klu' -> 'superlu' when unavailable.
        self.linsolver = linsolver
        if not isinstance(solver_backend, str):
            raise ValueError(
                f"solver_backend must be 'auto', 'cpp', or 'python'; got {solver_backend!r}"
            )
        normalized_backend = solver_backend.lower()
        if normalized_backend not in ('auto', 'cpp', 'python'):
            raise ValueError(
                f"solver_backend must be 'auto', 'cpp', or 'python'; got {solver_backend!r}"
            )
        self.solver_backend = normalized_backend
