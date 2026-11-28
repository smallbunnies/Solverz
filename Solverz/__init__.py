from Solverz.equation.eqn import Eqn, LoopEqn, LoopOde, Ode, Idx, Sum, IndexSet as Set
from Solverz.equation.kernel_eqn import KernelEqn, KernelOde, KernelBlock
from Solverz.equation.equations import AE, FDAE, DAE
from Solverz.equation.param import Param, IdxParam, TimeSeriesParam
from Solverz.sym_algebra.functions import (Sign, Abs, transpose, exp, Diag, Mat_Mul, sin, cos, atan2, Min,
                                           AntiWindUp, Saturation, heaviside, ln, MulVarFunc, UniVarFunc,
                                           MatVecMul)
from Solverz.variable.variables import Vars, TimeVars
from Solverz.solvers import *
from Solverz.code_printer import made_numerical, module_printer, set_backend, get_backend, backend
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
