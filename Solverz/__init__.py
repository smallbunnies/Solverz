from Solverz.equation.eqn import Eqn, LoopEqn, LoopOde, Ode, Idx, Sum, IndexSet as Set
from Solverz.equation.kernel_eqn import KernelEqn, KernelOde, KernelBlock
from Solverz.equation.device_block import DeviceBlock, DeviceTemplate
from Solverz.equation.equations import AE, FDAE, DAE
from Solverz.equation.param import Param, IdxParam, TimeSeriesParam
from Solverz.sym_algebra.functions import (Sign, Abs, transpose, exp, Diag, Mat_Mul, sin, cos, atan2, Min,
                                           AntiWindUp, Saturation, heaviside, ln, MulVarFunc, UniVarFunc,
                                           MatVecMul)
from Solverz.variable.variables import Vars, TimeVars
from Solverz.solvers import *
from Solverz.code_printer import (
    BuildBackend,
    available_backends,
    backend,
    get_backend,
    get_build_backend,
    made_numerical,
    module_printer,
    register_build_backend,
    set_backend,
    unregister_build_backend,
)
from Solverz.integrator import Rodas3, Rodas4, Rodasp, Rodas5P, ContinuousCallback, DiscreteCallback
from Solverz.utilities.io import save, load, save_result
from Solverz.utilities.profile import count_time
from Solverz.utilities.miscellaneous import derive_incidence_matrix
from Solverz.variable.ssymbol import Var, AliasVar
from Solverz.sym_algebra.intermediate import Intermediate
from Solverz.model.basic import Model
from Solverz.equation.source import stamp_source, format_source

from importlib.metadata import version, PackageNotFoundError

try:
    __version__ = version("Solverz")
except PackageNotFoundError:
    # package is not installed
    pass

__all__ = [
    # Equations & modeling
    'Model', 'Eqn', 'Ode', 'LoopEqn', 'LoopOde', 'Idx', 'Sum', 'Set',
    'KernelEqn', 'KernelOde', 'KernelBlock',
    'DeviceBlock', 'DeviceTemplate',
    'AE', 'FDAE', 'DAE',
    'Var', 'AliasVar', 'Vars', 'TimeVars',
    'Param', 'IdxParam', 'TimeSeriesParam',
    'Intermediate',
    'stamp_source', 'format_source',
    # Symbolic functions
    'Sign', 'Abs', 'transpose', 'exp', 'Diag', 'Mat_Mul', 'sin', 'cos',
    'atan2', 'Min', 'AntiWindUp', 'Saturation', 'heaviside', 'ln',
    'MulVarFunc', 'UniVarFunc', 'MatVecMul',
    # Code generation & build backends
    'made_numerical', 'module_printer', 'set_backend', 'get_backend', 'backend',
    'BuildBackend', 'register_build_backend', 'unregister_build_backend',
    'available_backends', 'get_build_backend',
    # Integrator core (public methods and callbacks; solve/init stay in Solverz.integrator)
    'Rodas3', 'Rodas4', 'Rodasp', 'Rodas5P',
    'ContinuousCallback', 'DiscreteCallback',
    # Legacy solvers & linear solver controls
    'Rodas', 'Radau', 'ode15s', 'PE', 'AdamsBDF',
    'backward_euler', 'implicit_trapezoid',
    'nr_method', 'continuous_nr', 'sicnm', 'lm',
    'fdae_solver',
    'Opt',
    'set_linsolver', 'get_linsolver', 'linsolver', 'KLU_AVAILABLE', 'KLU_Z_AVAILABLE',
    'register_linsolver', 'unregister_linsolver', 'available_linsolvers', 'get_linsolver_backend',
    'LinearSolverBackend', 'LinearFactor', 'LinearSolverCache',
    'set_klu_matching', 'klu_matching_enabled',
    'set_klu_refactor', 'klu_refactor_enabled', 'klu_refactor_min_n', 'klu_refactor',
    'KLU_REFACTOR_AVAILABLE', 'KLU_Z_REFACTOR_AVAILABLE',
    # Utilities
    'save', 'load', 'save_result', 'count_time', 'derive_incidence_matrix',
]
