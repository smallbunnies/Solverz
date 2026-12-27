from __future__ import annotations

from sympy.utilities.lambdify import _import, _module_present, _get_namespace

from Solverz.variable.variables import Vars
from Solverz.code_printer.python.cse import shared_cse_statements
from Solverz.code_printer.python.utilities import *
from Solverz.num_api.module_parser import modules

# %%


def print_F(eqs_type: str,
            EQNs: Dict[str, Eqn],
            EqnAddr: Address,
            var_addr: Address,
            PARAM: Dict[str, ParamBase],
            nstep: int = 0,
            cse=True):
    fp = print_F_J_prototype(eqs_type,
                             'F_',
                             nstep,
                             out=True)
    body = [residual_buffer(EqnAddr.total_size)]
    body.extend(print_var(var_addr,
                          nstep)[0])
    param_decla = print_param(PARAM, output_sparse=False)[0]
    body.extend(param_decla)
    body.extend(print_trigger(PARAM))
    body.extend(print_eqn_assignment(EQNs,
                                     EqnAddr,
                                     False,
                                     cse=cse))
    temp = iVar('_F_', internal_use=True)
    body.extend([Return(temp)])
    fd = PyFunctionDefinition.from_FunctionPrototype(fp, body)
    return pycode(fd, fully_qualified_modules=False)


def print_J(eqs_type: str,
            jac: Jac,
            EqnAddr: Address,
            var_addr: Address,
            PARAM: Dict[str, ParamBase],
            nstep: int = 0,
            sparse=False,
            cse=True):
    fp = print_F_J_prototype(eqs_type,
                             'J_',
                             nstep)
    # initialize temp
    temp = iVar('J_', internal_use=True)
    body = list()
    body.extend(print_var(var_addr,
                          nstep)[0])
    param_decla = print_param(PARAM, output_sparse=not sparse)[0]
    body.extend(param_decla)
    body.extend(print_trigger(PARAM))
    if not sparse:
        body.append(Assignment(temp, zeros(
            EqnAddr.total_size, var_addr.total_size)))
        body.extend(print_J_blocks(jac, False, cse))
        body.append(Return(temp))
    else:
        body.extend([Assignment(iVar('row', internal_use=True), SolList()),
                     Assignment(iVar('col', internal_use=True), SolList()),
                     Assignment(iVar('data', internal_use=True), SolList())])
        body.extend(print_J_blocks(jac, True, cse))
        body.append(Return(coo_2_csc(EqnAddr.total_size, var_addr.total_size)))
    Jd = FunctionDefinition.from_FunctionPrototype(fp, body)
    return pycode(Jd, fully_qualified_modules=False)


def print_J_blocks(jac: Jac, sparse: bool, cse=True):
    """The statements of every block. The intermediate definitions the
    blocks need are printed once, ahead of the first block, since the
    inline ``J_`` is one function; a matrix block never holds one. Then,
    for the sparse printing, whose blocks are the kernels of the module,
    the subtrees two or more blocks repeat, computed once."""
    blocks = [jb for jbs_row in jac.blocks_sorted.values() for jb in jbs_row.values()]
    exprs = [None if jb.DeriType == 'matrix' else (jb.SpDeriExpr if sparse else jb.DenDeriExpr)
             for jb in blocks]
    stmts, reduced = intermediate_statements(exprs, reserved=symbol_names(exprs))
    eqn_declaration = print_definitions(stmts, cse)
    # the kernels of the kernel blocks, each called once ahead of the
    # blocks that slice its output, see ``kernel_eqn.py``
    kernel_calls = {}
    for jb in blocks:
        kd = getattr(jb, '_kernel_block', None)
        if kd is not None and kd.kernel_name not in kernel_calls:
            kernel_calls[kd.kernel_name] = list(kd.SYMBOLS)
    eqn_declaration.extend(kernel_call_statement(name, names) for name, names in kernel_calls.items())
    temps = [None] * len(blocks)
    if cse and sparse:
        # the blocks that are kernels of the module: a numeric block is
        # baked into it, so it shares nothing
        kernels = [None if jb.IsDeriNumber else e for jb, e in zip(blocks, reduced)]
        shared, found, red = shared_cse_statements(kernels)
        eqn_declaration.extend(shared)
        reduced = [e if k is None else r for e, k, r in zip(reduced, kernels, red)]
        temps = [None if k is None else t for k, t in zip(kernels, found)]
    for jb, expr, t in zip(blocks, reduced, temps):
        eqn_declaration.extend(print_J_block(jb, sparse, cse, expr=expr, temps=t))
    return eqn_declaration


def print_J_block(jb: JacBlock, sparse: bool, cse=True, expr=None, temps=None) -> List:
    """The statements of one block. With ``cse`` a vector or scalar block
    computes each subexpression it repeats once, into temporaries named
    from ``_sz_cse_0`` again for every block, so that the block prints the
    text of its module kernel and the two builds agree to the bit; matrix
    blocks are printed whole. ``expr`` is the derivative with its
    intermediates reduced to their names; ``None`` prints the attribute.
    ``temps`` are the temporaries of the block when its subtrees were
    already found together with the other blocks'; ``None`` finds them
    here."""
    sp_expr = jb.SpDeriExpr if expr is None else expr
    den_expr = jb.DenDeriExpr if expr is None else expr
    if sparse:
        match jb.DeriType:
            case 'matrix':
                stmts = [extend(iVar('row', internal_use=True), SolList(*jb.SpEqnAddr.tolist())),
                         extend(iVar('col', internal_use=True),
                                SolList(*jb.SpVarAddr.tolist()))]
                if hasattr(jb, '_kernel_block'):
                    # A kernel block, see ``kernel_eqn.py``: its values are
                    # the slice of the output of its kernel, called once
                    # ahead of the blocks by ``print_J_blocks``, gathered
                    # into the stored order when the positions were
                    # declared in another; the permutation is a list
                    # literal, like the addresses.
                    kd = jb._kernel_block
                    stmts.append(extend(iVar('data', internal_use=True),
                                        kernel_gather(kd.kernel_name, kd.index, kd.perm)))
                elif hasattr(jb, '_loop_eqn_diff'):
                    # LoopEqn-native J block (Phase J4). The
                    # ``LoopEqnDiff.NUM_EQN`` wraps the @njit
                    # sparse kernel and returns a 1-D ``(nnz,)``
                    # ndarray already in column-major ``(row,
                    # col)`` order — the downstream ``data``
                    # ``.extend(...)`` can consume it directly,
                    # no fancy-indexing needed. ``SpDeriExpr`` is
                    # a ``_LoopJacBlockCall`` sympy Function that
                    # lambdifies (via the inline ``custom_func``
                    # namespace set in ``made_numerical``) to a
                    # call into the wrapped kernel.
                    stmts.append(extend(iVar('data', internal_use=True),
                                        sp_expr))
                elif jb.is_mutable_matrix:
                    # Mutable matrix derivative: evaluate expression at runtime,
                    # then extract values at pre-determined COO positions using
                    # fancy indexing. The expression (SpDeriExpr) evaluates to a
                    # dense/sparse matrix; we index into it with the COO positions
                    # from the initial Value0 to get the data in the correct order.
                    stmts.append(extend(iVar('data', internal_use=True),
                                        MutableMatJacData(sp_expr,
                                                          jb.CooRow,
                                                          jb.CooCol)))
                else:
                    # Constant matrix derivative (e.g., A from ∂(A@x)/∂x = A)
                    stmts.append(extend(iVar('data', internal_use=True),
                                        SolList(*jb.Value0.tocoo().data)))
                return stmts
            case 'vector' | 'scalar':
                if temps is None:
                    temps, rhs = (cse_statements(sp_expr) if cse
                                  else ([], sp_expr))
                else:
                    rhs = sp_expr
                return temps + [extend(iVar('row', internal_use=True), SolList(*jb.SpEqnAddr.tolist())),
                                extend(iVar('col', internal_use=True),
                                       SolList(*jb.SpVarAddr.tolist())),
                                extend(iVar('data', internal_use=True), rhs)]
    else:
        if hasattr(jb, '_kernel_block'):
            raise NotImplementedError(
                f"the kernel block d({jb.EqnName})/d({jb.DiffVar.name}) prints into a sparse "
                f"Jacobian only; build with sparse=True")
        expr, temps = den_expr, []
        if cse and isinstance(expr, Diag):
            # a vector block prints as ``Diag(expr)``; the elementwise
            # expression inside is what repeats
            temps, inner = cse_statements(expr.args[0])
            if temps:
                expr = Diag(inner)
        elif cse:
            temps, expr = cse_statements(expr)
        return temps + [AddAugmentedAssignment(iVar('J_', internal_use=True)[jb.DenEqnAddr, jb.DenVarAddr],
                                               expr)]


def print_Hvp(eqs_type: str,
              hvp: Hvp,
              EqnAddr: Address,
              var_addr: Address,
              PARAM: Dict[str, ParamBase],
              nstep: int = 0,
              sparse=True,
              cse=True):
    fp = print_Hvp_prototype(eqs_type,
                             nstep=nstep)
    # initialize temp
    temp = iVar('Hvp_', internal_use=True)
    body = list()
    body.extend(print_var(var_addr,
                          nstep)[0])
    param_decla = print_param(PARAM)[0]
    body.extend(param_decla)
    body.extend(print_trigger(PARAM))
    if not sparse:
        body.append(Assignment(temp, zeros(
            EqnAddr.total_size, var_addr.total_size)))
        body.extend(print_J_blocks(hvp, False, cse))
        body.append(Return(temp))
    else:
        body.extend([Assignment(iVar('row', internal_use=True), SolList()),
                     Assignment(iVar('col', internal_use=True), SolList()),
                     Assignment(iVar('data', internal_use=True), SolList())])
        body.extend(print_J_blocks(hvp, True, cse))
        body.append(Return(coo_2_csc(EqnAddr.total_size, var_addr.total_size)))
    Jd = FunctionDefinition.from_FunctionPrototype(fp, body)
    return pycode(Jd, fully_qualified_modules=False)


def _print_J_data_inline(code_J: str) -> str:
    """Derive an inline ``J_data_`` function from a sparse ``print_J`` source.

    Returns the flat 1-D float64 COO values array aligned with
    ``eqs.jac.parse_row_col_data()`` without constructing a CSC matrix.
    """
    lines = code_J.splitlines()
    if not lines or not lines[0].startswith('def J_('):
        raise ValueError("Expected sparse print_J source starting with 'def J_('")
    lines[0] = 'def J_data_(' + lines[0][len('def J_('):]
    for i in range(len(lines) - 1, -1, -1):
        stripped = lines[i].lstrip()
        if stripped.startswith('return '):
            indent = lines[i][:len(lines[i]) - len(stripped)]
            lines[i] = f'{indent}return np.asarray(data, dtype=float)'
            break
    return '\n'.join(lines)


def made_numerical(eqs: SymEquations,
                   y: Vars,
                   sparse=False,
                   output_code=False,
                   make_hvp=False,
                   cse=True,
                   *,
                   _structural_digests=None):
    """
    factory method of numerical equations
    """
    from Solverz.equation.equations import _guard_loopeqn_not_supported
    from Solverz.num_api.num_eqn import verify_structural_param_digests
    _guard_loopeqn_not_supported(eqs, 'made_numerical')
    if _structural_digests is None:
        _structural_digests = verify_structural_param_digests(eqs)
    print(f"Printing numerical codes of {eqs.name}")
    eqs.FormJac(y, _verify_structural=False)
    code_F = print_F(eqs.__class__.__name__,
                     eqs.EQNs,
                     eqs.a,
                     eqs.var_address,
                     eqs.PARAM,
                     eqs.nstep,
                     cse=cse)
    code_J = print_J(eqs.__class__.__name__,
                     eqs.jac,
                     eqs.a,
                     eqs.var_address,
                     eqs.PARAM,
                     eqs.nstep,
                     sparse,
                     cse=cse)
    code = {'F': code_F, 'J': code_J}
    if make_hvp:
        eqs.hvp = Hvp(eqs.jac)
        code_HVP = print_Hvp(eqs.__class__.__name__,
                             eqs.hvp,
                             eqs.a,
                             eqs.var_address,
                             eqs.PARAM,
                             eqs.nstep,
                             sparse,
                             cse=cse)
        code['HVP'] = code_HVP
    custom_func = dict()
    custom_func.update(parse_trigger_func(eqs.PARAM))
    # the kernels of the kernel rows and blocks, called by name from the
    # printed code, see ``kernel_eqn.py``
    custom_func.update(eqs.kernels)
    F = Solverzlambdify(code_F, 'F_', modules=[custom_func]+modules)
    J = Solverzlambdify(code_J, 'J_', modules=[custom_func]+modules)
    if sparse:
        row0, col0, _ = eqs.jac.parse_row_col_data()
        jac_shape = tuple(int(s) for s in eqs.jac.shape)
        code_J_data = _print_J_data_inline(code_J)
        J_data = Solverzlambdify(code_J_data, 'J_data_', modules=[custom_func]+modules)
        J._solverz_j_data = J_data
        J._solverz_jac_pattern = (row0, col0, jac_shape)
    if make_hvp:
        HVP = Solverzlambdify(code_HVP, 'Hvp_', modules=[custom_func]+modules)
    p = parse_p(eqs.PARAM)
    print('Complete!')
    if isinstance(eqs, SymAE) and not isinstance(eqs, SymFDAE):
        num_eqn = nAE(F, J, p)
    elif isinstance(eqs, SymFDAE):
        num_eqn = nFDAE(F, J, p, eqs.nstep)
    elif isinstance(eqs, SymDAE):
        num_eqn = nDAE(eqs.M, F, J, p)
    else:
        raise ValueError(f'Unknown equation type {type(eqs)}')
    num_eqn._solverz_has_explicit_t = eqs_has_explicit_t(eqs)
    if make_hvp:
        num_eqn.HVP = HVP
    from Solverz.num_api.num_eqn import guard_structural_params
    guard_structural_params(num_eqn, eqs, structural_digests=_structural_digests)
    if output_code:
        return num_eqn, code
    else:
        return num_eqn


def parse_name_space(modules=None):
    # If the user hasn't specified any modules, use what is available.
    if modules is None:
        try:
            _import("scipy")
        except ImportError:
            try:
                _import("numpy")
            except ImportError:
                # Use either numpy (if available) or python.math where possible.
                # XXX: This leads to different behaviour on different systems and
                #      might be the reason for irreproducible errors.
                modules = ["math", "mpmath", "sympy"]
            else:
                modules = ["numpy"]
        else:
            modules = ["numpy", "scipy"]

    # Get the needed namespaces.
    namespaces = []

    # Check for dict before iterating
    if isinstance(modules, (dict, str)) or not hasattr(modules, '__iter__'):
        namespaces.append(modules)
    else:
        # consistency check
        if _module_present('numexpr', modules) and len(modules) > 1:
            raise TypeError("numexpr must be the only item in 'modules'")
        namespaces += list(modules)
    # fill namespace with first having highest priority
    namespace = {}
    for m in namespaces[::-1]:
        buf = _get_namespace(m)
        namespace.update(buf)

    # Provide lambda expression with builtins, and compatible implementation of range
    namespace.update({'builtins': builtins, 'range': range})
    return namespace


def Solverzlambdify(funcstr, funcname, modules=None):
    """Convert a Solverz numerical f/g/F/J evaluation expression into a function that allows for fast
        numeric evaluation.
        """
    namespace = parse_name_space(modules)

    funclocals = {}
    current_time = datetime.now()
    filename = '<generated at-%s>' % current_time
    c = compile(funcstr, filename, 'exec')
    exec(c, namespace, funclocals)

    func = funclocals[funcname]
    # Apply the docstring
    src_str = funcstr
    # TODO: should collect and show the module imports from the code printers instead of the namespace
    func.__doc__ = (
        "Created with Solverz at \n\n"
        "{sig}\n\n"
        "Source code:\n\n"
        "{src}\n\n"
    ).format(sig=current_time, src=src_str)
    return func


class MutableMatJacData(Function):
    """Evaluate a mutable matrix derivative expression and extract data values
    at pre-determined COO positions using fancy indexing.

    Generated code: ``(expr)[[row_indices], [col_indices]].ravel().tolist()``

    This evaluates the full matrix expression (which may use np.diagflat and @),
    then picks values at the positions determined by the initial sparsity pattern.
    """

    def __new__(cls, expr, coo_row, coo_col):
        obj = super().__new__(cls, expr)
        obj._coo_row = coo_row.tolist()
        obj._coo_col = coo_col.tolist()
        return obj

    def _numpycode(self, printer, **kwargs):
        inner = printer._print(self.args[0])
        return (f'({inner})'
                f'[{self._coo_row}, {self._coo_col}]'
                f'.ravel().tolist()')

    def _pythoncode(self, printer, **kwargs):
        return self._numpycode(printer, **kwargs)


class SolList(Function):

    # @classmethod
    # def eval(cls, *args):
    #     if any([not isinstance(arg, Number) for arg in args]):
    #         raise ValueError(f"Solverz' list object accepts only number inputs.")

    def _numpycode(self, printer, **kwargs):
        return r'[' + ', '.join([printer._print(arg) for arg in self.args]) + r']'

    def _pythoncode(self, printer, **kwargs):
        return self._numpycode(printer, **kwargs)


class tolist(Function):

    @classmethod
    def eval(cls, *args):
        if len(args) != 1:
            raise ValueError(
                f"Solverz' tolist function accepts only one input.")

    def _numpycode(self, printer, **kwargs):
        return r'((' + printer._print(self.args[0]) + r').tolist())'

    def _pythoncode(self, printer, **kwargs):
        return self._numpycode(printer, **kwargs)
