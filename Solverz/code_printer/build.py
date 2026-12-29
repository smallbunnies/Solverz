"""One entry point to build the numerical form of a model.

``made_numerical(eqs, y)`` returns an ``nAE``, ``nFDAE`` or ``nDAE`` either
way; the ``backend`` decides how its ``F`` and ``J`` are made.

``'inline'``, the default, compiles the printed code in the running process,
which takes no file and no Numba compile and evaluates more slowly.

``'module'`` prints the model as a Python module whose kernels Numba compiles,
and keeps the module on disk. The module depends only on the STRUCTURE of the
model: the printed source, the mass matrix, the sparsity pattern of the
Jacobian, the index arrays of its matrix blocks, and the Jacobian entries the
generated ``J_`` never rewrites, which are the values of the constant matrix
parameters. A model with that structure, met again in this or a later process,
whatever its scalar parameter values or initial values, reuses the module
without writing a file, so the Numba compile is paid once per structure; the
parameters of the instance at hand are the ones the returned object carries.
Rewriting the files would make Numba compile again, since its cache is keyed
on the file.

The kernel rows and blocks of a model, see ``Solverz/equation/kernel_eqn.py``,
are assembled by a pair of functions shared by every module that calls the
same kernels, written once beside the module directories and compiled once
per machine, see ``Solverz/code_printer/assembly.py``; a module whose rows
are all kernel rows compiles nothing of its own.
"""
import hashlib
import importlib.util
import os
import re
import shutil
import sys
import tempfile

import numpy as np
from scipy.sparse import issparse
import sympy as sp

from Solverz.code_printer.assembly import write_assembly
from Solverz.code_printer.backend import get_build_backend, resolve_backend, resolve_cse
from Solverz.code_printer.python.inline.inline_printer import made_numerical as _made_numerical_inline
from Solverz.code_printer.python.module.module_generator import (
    create_python_module,
    generate_modules,
    print_dependency_code,
    print_init_code,
    print_module_code,
)
from Solverz.code_printer.python.module.module_printer import get_chunk_limits
from Solverz.code_printer.python.utilities import eqs_has_explicit_t, parse_p
from Solverz.equation.eqn import LoopEqn, Ode
from Solverz.equation.equations import AE as SymAE, DAE as SymDAE, FDAE as SymFDAE
from Solverz.equation.index_set import SetIdx
from Solverz.equation.jac import is_constant_matrix_deri
from Solverz.equation.kernel_eqn import KernelBlockDiff, KernelEqn, kernel_import
from Solverz.equation.loop_eqn import LoopEqnDiff, _LoopJacEye, _LoopJacSelectMat
from Solverz.equation.param import IdxParam, TimeSeriesParam
from Solverz.num_api.module_parser import modules
from Solverz.num_api.num_eqn import nAE, nFDAE, nDAE
from Solverz.sym_algebra.functions import (
    Diag,
    MatVecMul,
    Mat_Mul,
    MatrixFunction,
    MulVarFunc,
    SpDiag,
    UniVarFunc,
)
from Solverz.sym_algebra.intermediate import Intermediate, all_intermediates
from Solverz.sym_algebra.symbols import (
    IdxAliasVar,
    IdxPara,
    IdxVar,
    Para,
    iAliasVar,
    iVar,
    idx,
)

_FINGERPRINT_FILE = 'fingerprint.txt'
#: hidden directory beside module directories holding pre-FormJac index entries
#: (dot-prefixed so ``glob(os.path.join(root, '*'))`` still lists only module dirs)
_PRE_INDEX_DIR = '.index'
#: modules imported by this process, by directory
_IMPORTED = {}


def made_numerical(eqs, y, sparse=True, output_code=False, make_hvp=False, *,
                   backend=None, name=None, directory=None, jit=True, cse=None,
                   shared_intermediates=True, **backend_kwargs):
    """The numerical form of ``eqs`` at the initial values ``y``.

    Parameters
    ----------
    eqs : AE | FDAE | DAE
        The symbolic equations, from ``Model.create_instance()``.
    y : Vars
        The initial values, which also fix the sparsity pattern.
    sparse : bool
        Whether the Jacobian is sparse. The module backend always returns a
        sparse Jacobian; the flag matters to the inline backend only.
    output_code : bool
        Also return the printed code.
    make_hvp : bool
        Also print the Hessian-vector product.
    backend : str or None
        ``'module'``, ``'inline'``, or the name of any external build backend
        registered via ``register_build_backend`` / ``solverz.build_backend``
        entry points. ``None`` takes the global selection, ``'inline'`` by
        default; see ``set_backend`` and the ``backend`` context manager.
    name : str or None
        The module name, a Python identifier; the model's name, else
        ``'model'``. The directory of the module is ``<name>_<hash>``.
    directory : str or None
        Where the modules live: ``SOLVERZ_CACHE_DIR`` if set, else
        ``~/.cache/Solverz/models``.
    jit : bool
        Whether the module's kernels are compiled by Numba.
    cse : bool or None
        Whether each repeated subexpression of a kernel is computed once,
        into a temporary ``_sz_cse_<n>``. ``None`` takes ``SOLVERZ_CSE``,
        on by default. The printed text shrinks by the repetition, and the
        values agree with the plain printing to rounding, not to the bit.
    shared_intermediates : bool
        Module backend only. Whether each ``Intermediate`` is computed once
        per call, in a node function whose buffer the kernels read slices
        of, and each subtree two or more kernels of a dispatcher repeat
        once per call in the dispatcher, the default; or every kernel
        prints the definitions it reads and computes every subtree it
        reads, the form before Solverz 0.11. The inline backend prints the
        default form, so the default agrees with it to the bit and the
        other form to rounding.
    **backend_kwargs
        Optional backend-specific keyword arguments (for example ``tier`` or
        ``frontend`` for external backends such as ``'Solarz'``).
    """
    cse = resolve_cse(cse)
    is_dag_system = bool(getattr(eqs, '_is_solarz_dag_system', False))
    be_name = resolve_backend('Solarz' if (is_dag_system and backend is None) else backend)
    if is_dag_system and be_name in ('inline', 'module'):
        raise TypeError(
            f"DagSystem from Model(fast_dag=True) requires backend='Solarz', got {be_name!r}"
        )
    structural_digests = None
    if not is_dag_system and be_name in ('inline', 'module'):
        from Solverz.num_api.num_eqn import verify_structural_param_digests
        structural_digests = verify_structural_param_digests(eqs)
    if be_name == 'inline':
        if backend_kwargs:
            raise TypeError(
                f"made_numerical() got unexpected keyword argument(s) for backend 'inline': "
                f"{sorted(backend_kwargs)}"
            )
        if getattr(eqs, 'device_blocks', None):
            eqs = eqs.expand_device_blocks(y)
            structural_digests = None
        return _made_numerical_inline(eqs, y, sparse=sparse, output_code=output_code,
                                      make_hvp=make_hvp, cse=cse,
                                      _structural_digests=structural_digests)
    if be_name == 'module':
        if backend_kwargs:
            raise TypeError(
                f"made_numerical() got unexpected keyword argument(s) for backend 'module': "
                f"{sorted(backend_kwargs)}"
            )
        if getattr(eqs, 'device_blocks', None):
            eqs = eqs.expand_device_blocks(y)
            structural_digests = None
        return _build_module(eqs, y, name=name, directory=directory, jit=jit,
                             make_hvp=make_hvp, output_code=output_code, cse=cse,
                             shared_intermediates=shared_intermediates,
                             structural_digests=structural_digests)
    be = get_build_backend(be_name)
    is_avail = getattr(be, 'is_available', None)
    if (
        is_avail is not None
        and not is_avail()
        and not getattr(be, 'supports_fallback', False)
        and 'tier' not in backend_kwargs
    ):
        raise RuntimeError(f"build backend {be_name!r} is registered but not available")
    return be.build(
        eqs,
        y,
        sparse=sparse,
        output_code=output_code,
        make_hvp=make_hvp,
        name=name,
        directory=directory,
        jit=jit,
        cse=cse,
        shared_intermediates=shared_intermediates,
        **backend_kwargs,
    )


def cache_root(directory=None):
    """The directory the modules are kept in."""
    root = directory or os.environ.get('SOLVERZ_CACHE_DIR') or os.path.join(
        os.path.expanduser('~'), '.cache', 'Solverz', 'models')
    os.makedirs(root, exist_ok=True)
    return root


def module_name(name):
    """``name`` as a Python identifier, ``'model'`` when there is none."""
    s = re.sub(r'\W', '_', str(name)) if name else 'model'
    if not re.match(r'[A-Za-z_]', s):
        s = 'm_' + s
    return s


def _feed(h, value):
    if issparse(value):
        value = value.tocsc()
        h.update(repr(value.shape).encode())
        for a in (value.indptr, value.indices, value.data):
            _feed(h, a)
    elif isinstance(value, np.ndarray):
        h.update(str(value.dtype).encode())
        h.update(repr(value.shape).encode())
        h.update(np.ascontiguousarray(value).tobytes())
    elif isinstance(value, (list, tuple)):
        for v in value:
            _feed(h, v)
    else:
        h.update(repr(value).encode())


def fingerprint(module_code, eqn_parameter, constant_data_slices):
    """What a module depends on: its source, the structural settings, and the
    Jacobian entries its ``J_`` never writes. The initial values and the
    parameter dictionary are left out, since the instance supplies them."""
    from Solverz._version import __version__
    h = hashlib.sha256()
    h.update(str(__version__).encode())
    h.update(module_code.encode('utf-8'))
    for key in sorted(eqn_parameter):
        # the mass matrix is not baked into the module: the object built
        # here carries the instance's own, so its values do not count
        if key in ('data', 'data_hvp', 'M'):
            continue
        h.update(key.encode())
        _feed(h, eqn_parameter[key])
    data = np.asarray(eqn_parameter['data'])
    for start, stop in constant_data_slices:
        _feed(h, data[start:stop])
    data_hvp = eqn_parameter.get('data_hvp', 0)
    if not isinstance(data_hvp, int):
        # which Hessian entries are constant is not recorded, so all of them count
        _feed(h, np.asarray(data_hvp))
    return h.hexdigest()


def _is_hit(location, key):
    try:
        with open(os.path.join(location, _FINGERPRINT_FILE), encoding='utf-8') as f:
            return f.read().strip() == key and os.path.exists(os.path.join(location, 'num_func.py'))
    except OSError:
        return False


def _write(root, dirname, key, sources, auxiliary):
    """Write the module next to its fingerprint, atomically: into a temporary
    directory first, moved into place when complete. An existing valid module
    for ``key`` is never replaced, so concurrent cold builds keep the winner
    and its Numba cache intact."""
    location = os.path.join(root, dirname)
    tmp_parent = tempfile.mkdtemp(prefix=dirname + '-', dir=root)
    try:
        init_code, module_code, dependency_code = sources
        create_python_module(dirname, init_code, module_code, dependency_code,
                             auxiliary, directory=tmp_parent)
        staged = os.path.join(tmp_parent, dirname)
        with open(os.path.join(staged, _FINGERPRINT_FILE), 'w',
                  encoding='utf-8', newline='\n') as f:
            f.write(key + '\n')
        try:
            os.rename(staged, location)
        except OSError:
            if not _is_hit(location, key):
                # Stale, incomplete, or prefix-colliding entry: move aside and publish once.
                try:
                    os.rename(location, os.path.join(tmp_parent, 'stale'))
                except OSError:
                    pass
                try:
                    os.rename(staged, location)
                except OSError:
                    if not _is_hit(location, key):
                        raise
    finally:
        shutil.rmtree(tmp_parent, ignore_errors=True)
    return location


def _import(dirname, location):
    module = _IMPORTED.get(location)
    if module is not None:
        return module
    init_path = os.path.join(location, '__init__.py')
    modname = dirname
    if modname in sys.modules and getattr(sys.modules[modname], '__file__', None) != init_path:
        modname = f'{dirname}_{len(_IMPORTED)}'
    spec = importlib.util.spec_from_file_location(modname, init_path,
                                                  submodule_search_locations=[location])
    module = importlib.util.module_from_spec(spec)
    sys.modules[modname] = module
    spec.loader.exec_module(module)
    _IMPORTED[location] = module
    return module


_VAR_SYM_TYPES = (iVar, IdxVar, iAliasVar, IdxAliasVar)
_MATRIX_DERI_NODES = (
    Diag,
    SpDiag,
    Mat_Mul,
    MatVecMul,
    MatrixFunction,
    _LoopJacEye,
    _LoopJacSelectMat,
    sp.MatrixBase,
)


def _param_base_name(sym) -> str | None:
    if isinstance(sym, Para):
        return sym.name
    if isinstance(sym, IdxPara):
        base = getattr(sym, 'symbol0', None)
        if base is not None:
            return base.name
        return sym.name.split('[', 1)[0]
    if isinstance(sym, idx):
        return sym.name
    return None


def _all_expr_symbols(expr) -> set:
    if expr is None or not isinstance(expr, sp.Basic):
        return set()
    syms = set(getattr(expr, 'free_symbols', ()))
    for node in all_intermediates((expr,)):
        syms.update(getattr(node.expr, 'free_symbols', ()))
    return syms


def _inspect_derivative_for_pre_index(
    diff,
    eqs,
    sparse_2d_names: set[str],
    non_sparse_param_names: set[str],
) -> tuple[bool, tuple[str, ...]]:
    """Verify a pre-``FormJac`` derivative does not bake a non-sparse ``Param``
    into ``setting['data']`` as a ``ConstantBlockSpec``.

    Returns ``(safe, mutable_matrix_param_names)``. When ``safe`` is ``False``,
    ``_pre_formjac_key`` must return ``None`` so ``FormJac`` + ``fingerprint``
    run normally. For dynamic ``MutableMatrixBlockSpec`` blocks that reference
    non-sparse ``Param``s, returns the referenced parameter names so their zero
    masks can be hashed (since ``FormJac`` perturbs ``Var``s but not ``Param``s
    when probing ``Value0`` sparsity).
    """
    if isinstance(diff, (LoopEqnDiff, KernelBlockDiff)):
        return True, ()
    rhs = getattr(diff, 'RHS', None)
    if rhs is None or not isinstance(rhs, sp.Basic):
        return True, ()
    syms = _all_expr_symbols(rhs)
    is_matrix_valued = (
        bool(getattr(diff, 'mixed_matrix_vector', False))
        or rhs.has(*_MATRIX_DERI_NODES)
        or any(_param_base_name(s) in sparse_2d_names for s in syms)
    )
    if not is_matrix_valued:
        return True, ()
    non_sp = sorted(
        {name for s in syms if (name := _param_base_name(s)) in non_sparse_param_names}
    )
    if not non_sp:
        return True, ()
    if is_constant_matrix_deri(rhs, eqs.PARAM):
        return False, ()
    for pname in non_sp:
        param = eqs.PARAM.get(pname)
        if isinstance(param, TimeSeriesParam) or getattr(param, 'v', None) is None:
            return False, ()
    return True, tuple(non_sp)


def _canonical_ast_repr(expr) -> str:
    """Deterministic canonical string of a SymPy expression, stripping
    transient runtime ``SetIdx.token`` counters so identical models hash
    identically across calls and processes."""
    if expr is None:
        return 'None'
    if isinstance(expr, SetIdx):
        return f'SetIdx({expr.args[0]!r},{expr.args[1]!r})'
    if isinstance(expr, Intermediate):
        return f'Intermediate({expr.name!r})'
    if not isinstance(expr, sp.Basic):
        return repr(expr)
    args = expr.args
    if not args:
        return sp.srepr(expr)
    cls_name = f'{type(expr).__module__}.{type(expr).__qualname__}'
    inner = ','.join(_canonical_ast_repr(a) for a in args)
    return f'{cls_name}({inner})'


def _expr_is_pre_index_safe(expr, sparse_2d_names: set[str], non_sparse_param_names: set[str]) -> bool:
    """Conservatively verify that ``expr`` has static sparsity and known ops.

    Returns ``False`` (bypassing the pre-FormJac index) when ``expr`` contains:
    - any sparse 2-D ``Param`` combined with a non-sparse ``Param`` (``c * A``
      or ``c * Mat_Mul(A, x)``) or with a variable (mutable matrix derivative);
    - any ``Diag``/``SpDiag`` in a model with sparse 2-D matrices;
    - any custom ``UniVarFunc``/``MulVarFunc`` or external SymPy ``Function``
      subclass outside ``sympy.*`` / ``Solverz.*``.
    """
    if expr is None or not isinstance(expr, sp.Basic):
        return True
    stack = [expr]
    visited: set[int] = set()
    while stack:
        node = stack.pop()
        nid = id(node)
        if nid in visited:
            continue
        visited.add(nid)
        if isinstance(node, Intermediate):
            stack.append(node.expr)
            continue
        if type(node) in (UniVarFunc, MulVarFunc):
            return False
        if isinstance(node, (Diag, SpDiag)) and sparse_2d_names:
            return False
        if isinstance(node, (Mat_Mul, MatVecMul)):
            if len(node.args) < 2:
                return False
            mat_arg, vec_arg = node.args[0], node.args[1]
            # Matrix factor must not mix non-sparse Params (c * A) or Vars (mutable matrix)
            for s in getattr(mat_arg, 'free_symbols', ()):
                if isinstance(s, _VAR_SYM_TYPES):
                    return False
                if _param_base_name(s) in non_sparse_param_names:
                    return False
            if mat_arg.has(Diag, SpDiag):
                return False
            if vec_arg.has(Diag, SpDiag):
                return False
            for s in getattr(vec_arg, 'free_symbols', ()):
                if _param_base_name(s) in sparse_2d_names:
                    return False
        elif isinstance(node, sp.Mul):
            has_sparse_mat = False
            for a in node.args:
                if isinstance(a, (Mat_Mul, MatVecMul)):
                    has_sparse_mat = True
                    break
                if _param_base_name(a) in sparse_2d_names:
                    has_sparse_mat = True
                    break
                if any(_param_base_name(s) in sparse_2d_names
                       for s in getattr(a, 'free_symbols', ())):
                    has_sparse_mat = True
                    break
            if has_sparse_mat:
                for a in node.args:
                    if isinstance(a, (Mat_Mul, MatVecMul)):
                        continue
                    for s in getattr(a, 'free_symbols', ()):
                        if isinstance(s, _VAR_SYM_TYPES):
                            return False
                        if _param_base_name(s) in non_sparse_param_names:
                            return False
        elif isinstance(node, sp.Function):
            mod = type(node).__module__ or ''
            if not (mod.startswith('sympy.') or mod.startswith('Solverz.')):
                return False
        for child in node.args:
            if isinstance(child, sp.Basic):
                stack.append(child)
    return True


def _pre_formjac_key(eqs, y, *, base_name: str, jit: bool, make_hvp: bool,
                     cse: bool, shared_intermediates: bool,
                     structural_digests=None) -> str | None:
    """Compute a structural SHA-256 key before ``FormJac`` runs, or return
    ``None`` when any conservative safety guard disqualifies the model."""
    if eqs.a.total_size <= 0 or eqs.var_address.total_size <= 0:
        return None
    if isinstance(eqs, SymAE) and not isinstance(eqs, SymFDAE):
        eqn_type = 'AE'
    elif isinstance(eqs, SymFDAE):
        eqn_type = 'FDAE'
    elif isinstance(eqs, SymDAE):
        eqn_type = 'DAE'
    else:
        return None

    sparse_2d_names: set[str] = set()
    non_sparse_param_names: set[str] = set()
    for pname, param in eqs.PARAM.items():
        if getattr(param, 'triggerable', False) or getattr(param, 'trigger_fun', None) is not None:
            return None
        is_sp = bool(getattr(param, 'sparse', False))
        dim = int(getattr(param, 'dim', 1))
        if isinstance(param, TimeSeriesParam) and is_sp:
            return None
        if dim == 2 and not is_sp:
            return None
        if is_sp and dim == 2:
            sparse_2d_names.add(pname)
        else:
            non_sparse_param_names.add(pname)

    from Solverz._version import __version__

    h = hashlib.sha256()
    # Earlier kernels could omit outer limits of nested reductions.
    h.update(b'pre_formjac_v5\0')
    h.update(str(__version__).encode('utf-8'))
    _feed(h, (base_name, bool(jit), bool(make_hvp), bool(cse),
              bool(shared_intermediates), get_chunk_limits()))
    _feed(h, (eqn_type, int(getattr(eqs, 'nstep', 0))))

    # Variable and equation address layouts (insertion order preserved)
    _feed(h, ('var_address', int(eqs.var_address.total_size)))
    for vname, sl in eqs.var_address.v.items():
        _feed(h, (vname, np.asarray(sl)))
    _feed(h, ('eqn_address', int(eqs.a.total_size)))
    for ename, sl in eqs.a.v.items():
        _feed(h, (ename, np.asarray(sl)))

    # Mass matrix sparsity for DAE (explicitly excluding M.data for ModeSwitch)
    if eqn_type == 'DAE':
        M = eqs.M
        if issparse(M):
            Mc = M.tocsc()
            if not Mc.has_sorted_indices:
                Mc = Mc.copy()
                Mc.sort_indices()
            _feed(h, ('M_sparse', Mc.shape))
            _feed(h, np.asarray(Mc.indptr, dtype=np.int64))
            _feed(h, np.asarray(Mc.indices, dtype=np.int64))
        else:
            Ma = np.asarray(M)
            _feed(h, ('M_dense', Ma.shape, str(Ma.dtype)))

    # Parameter schema, static sparse 2-D values, and structural index arrays
    from Solverz.num_api.num_eqn import _structural_value_digest, structural_index_params
    structural_idx_names = structural_index_params(eqs)
    _feed(h, ('PARAM', len(eqs.PARAM)))
    for pname, param in eqs.PARAM.items():
        is_sp = bool(getattr(param, 'sparse', False))
        dim = int(getattr(param, 'dim', 1))
        is_alias = bool(getattr(param, 'is_alias', False))
        _feed(h, (pname, type(param).__name__, dim, is_sp, is_alias, str(getattr(param, 'dtype', None))))
        if isinstance(param, TimeSeriesParam):
            v0 = getattr(param, 'v', None)
            shape0 = tuple(np.asarray(v0).shape) if v0 is not None else None
            _feed(h, ('tsp', shape0))
        elif is_sp and dim == 2:
            v = param.v
            if not issparse(v):
                return None
            _feed(h, v)
        else:
            v = param.v
            if v is None:
                _feed(h, ('none',))
            else:
                arr = np.asarray(v)
                _feed(h, (arr.shape, str(arr.dtype), int(arr.size == 1)))
                if pname in structural_idx_names:
                    cached = structural_digests.get(pname) if structural_digests is not None else None
                    if cached is not None and cached[0] == id(v):
                        digest = cached[1]
                    else:
                        digest = _structural_value_digest(v)
                    _feed(h, ('structural_digest', digest))
                elif isinstance(param, IdxParam) or np.issubdtype(arr.dtype, np.integer):
                    _feed(h, arr)

    # Equations in declaration order
    _feed(h, ('EQNs', len(eqs.EQNs)))
    for ename, eqn in eqs.EQNs.items():
        _feed(h, (ename, type(eqn).__name__))
        if isinstance(eqn, Ode) and hasattr(eqn, 'diff_var'):
            _feed(h, ('diff_var', _canonical_ast_repr(eqn.diff_var)))
        if isinstance(eqn, KernelEqn):
            try:
                k_info = kernel_import(eqn.kernel)
            except Exception:
                return None
            eqn_syms = tuple((k, _canonical_ast_repr(v)) for k, v in eqn.SYMBOLS.items())
            _feed(h, ('kernel_eqn', k_info, eqn_syms,
                      (eqn.index.start, eqn.index.stop) if eqn.index is not None else None))
            for kb in getattr(eqn, 'blocks', ()):
                try:
                    kb_info = kernel_import(kb.kernel)
                except Exception:
                    return None
                kb_syms = (
                    tuple((k, _canonical_ast_repr(v)) for k, v in kb.symbols.items())
                    if kb.symbols is not None
                    else None
                )
                _feed(h, ('kernel_block', kb.var_name, kb_info, kb_syms,
                          (kb.index.start, kb.index.stop) if kb.index is not None else None))
                _feed(h, np.asarray(kb.rows, dtype=np.int64))
                _feed(h, np.asarray(kb.cols, dtype=np.int64))
        elif isinstance(eqn, LoopEqn):
            if not _expr_is_pre_index_safe(eqn.body, sparse_2d_names, non_sparse_param_names):
                return None
            _feed(h, ('loop_eqn', int(eqn.n_outer), bool(eqn.expand_trig),
                      _canonical_ast_repr(eqn.outer_index),
                      _canonical_ast_repr(eqn.body)))
            # Verify var_map entries and hash any LoopEqn CSR walkers.
            # Non-identity IndexSet element arrays are stored strongly as
            # integer Params in eqs.PARAM (already hashed above) and var_map,
            # avoiding the weakref _IDX_SET_TAGS registry whose entries vanish
            # when the Model is garbage-collected.
            for vm_name in sorted(eqn.var_map):
                vm_obj = eqn.var_map[vm_name]
                if getattr(vm_obj, 'triggerable', False):
                    return None
                if getattr(vm_obj, 'dim', 1) == 2 and not getattr(vm_obj, 'sparse', False):
                    return None
                _feed(h, ('vm', vm_name, type(vm_obj).__name__, getattr(vm_obj, 'name', None)))
                if vm_name not in eqs.PARAM:
                    vm_v = getattr(vm_obj, 'v', None)
                    if vm_v is not None and not issparse(vm_v):
                        vm_arr = np.asarray(vm_v)
                        if isinstance(vm_obj, IdxParam) or np.issubdtype(vm_arr.dtype, np.integer):
                            _feed(h, ('vm_int', vm_name, vm_arr))
            for wname in sorted(eqn._sparse_csr):
                csr = eqn._sparse_csr[wname]
                _feed(h, ('csr', wname))
                _feed(h, csr['indptr'])
                _feed(h, csr['indices'])
                _feed(h, csr['data'])
            for dname in sorted(getattr(eqn, 'derivatives', ())):
                diff = eqn.derivatives[dname]
                if isinstance(diff, LoopEqnDiff):
                    _feed(h, ('loop_diff_j3', dname, int(diff.n_outer), int(diff.n_diff)))
                    _feed(h, np.asarray(diff._sparsity_row, dtype=np.int64))
                    _feed(h, np.asarray(diff._sparsity_col, dtype=np.int64))
                else:
                    _feed(h, ('loop_diff_sym', dname, _canonical_ast_repr(diff.RHS)))
        else:
            rhs = eqn.RHS
            if not _expr_is_pre_index_safe(rhs, sparse_2d_names, non_sparse_param_names):
                return None
            _feed(h, ('rhs', _canonical_ast_repr(rhs)))
            if isinstance(rhs, sp.Basic):
                for node in all_intermediates((rhs,)):
                    _feed(h, ('inter', node.name, _canonical_ast_repr(node.expr)))

        for dname in sorted(getattr(eqn, 'derivatives', ())):
            diff = eqn.derivatives[dname]
            ok, zmask_params = _inspect_derivative_for_pre_index(
                diff, eqs, sparse_2d_names, non_sparse_param_names
            )
            if not ok:
                return None
            for pname in zmask_params:
                _feed(h, ('mut_mat_param_zero_mask', dname, pname,
                          np.asarray(eqs.PARAM[pname].v) == 0))

    # Equation-level intermediate registry in insertion order
    inters = getattr(eqs, '_intermediates', {})
    _feed(h, ('_intermediates', len(inters)))
    for iname, node in inters.items():
        if not _expr_is_pre_index_safe(node.expr, sparse_2d_names, non_sparse_param_names):
            return None
        _feed(h, (iname, _canonical_ast_repr(node.expr)))

    return h.hexdigest()


def _pre_index_path(root: str, pre_key: str) -> str:
    return os.path.join(root, _PRE_INDEX_DIR, f'{pre_key}.txt')


def _lookup_pre_index(root: str, pre_key: str) -> tuple[str, str] | None:
    try:
        with open(_pre_index_path(root, pre_key), encoding='utf-8') as f:
            lines = [ln.strip() for ln in f.read().splitlines() if ln.strip()]
        if len(lines) == 2:
            return lines[0], lines[1]
    except OSError:
        return None
    return None


def _write_pre_index(root: str, pre_key: str, dirname: str, fp_key: str) -> None:
    index_dir = os.path.join(root, _PRE_INDEX_DIR)
    os.makedirs(index_dir, exist_ok=True)
    target = _pre_index_path(root, pre_key)
    fd, tmp_path = tempfile.mkstemp(prefix=pre_key[:12] + '-', dir=index_dir)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8', newline='\n') as f:
            f.write(f'{dirname}\n{fp_key}\n')
        os.replace(tmp_path, target)
    except OSError:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


def _wrap_numerical(eqs, module, p, *, make_hvp: bool, eqn_type: str | None = None,
                    eqn_param: dict | None = None, structural_digests=None):
    if eqn_type is None:
        if isinstance(eqs, SymAE) and not isinstance(eqs, SymFDAE):
            eqn_type = 'AE'
        elif isinstance(eqs, SymFDAE):
            eqn_type = 'FDAE'
        elif isinstance(eqs, SymDAE):
            eqn_type = 'DAE'
        else:
            raise ValueError(f'Unknown equation type {type(eqs)}')
    if eqn_type == 'AE':
        num = nAE(module.F_, module.J_, p)
    elif eqn_type == 'FDAE':
        nstep = eqn_param['nstep'] if eqn_param is not None else eqs.nstep
        num = nFDAE(module.F_, module.J_, p, nstep)
    else:
        M = eqn_param['M'] if eqn_param is not None else eqs.M
        num = nDAE(M, module.F_, module.J_, p)
    num._solverz_has_explicit_t = eqs_has_explicit_t(eqs)
    if make_hvp:
        num.HVP = module.Hvp_
    num.module = module
    from Solverz.num_api.num_eqn import guard_structural_params
    guard_structural_params(num, eqs, structural_digests=structural_digests)
    return num


def _build_module(eqs, y, name, directory, jit, make_hvp, output_code, cse=True,
                  shared_intermediates=True, structural_digests=None):
    base = module_name(name if name is not None else getattr(eqs, 'name', None))
    root = cache_root(directory)
    pre_key = None
    if not output_code:
        pre_key = _pre_formjac_key(
            eqs, y, base_name=base, jit=jit, make_hvp=make_hvp,
            cse=cse, shared_intermediates=shared_intermediates,
            structural_digests=structural_digests,
        )
        if pre_key is not None:
            hit = _lookup_pre_index(root, pre_key)
            if hit is not None:
                dirname, fp_key = hit
                location = os.path.join(root, dirname)
                if _is_hit(location, fp_key):
                    module = _import(dirname, location)
                    p = parse_p(eqs.PARAM)
                    return _wrap_numerical(eqs, module, p, make_hvp=make_hvp,
                                           structural_digests=structural_digests)

    gen = generate_modules(eqs, y, numba=jit, make_hvp=make_hvp, cse=cse,
                           shared_intermediates=shared_intermediates,
                           _verify_structural=(structural_digests is None))
    code_dict, eqn_type, p, eqn_param = gen['code_dict'], gen['eqn_type'], gen['p'], gen['eqn_parameter']
    module_code = print_module_code(code_dict, numba=jit)
    key = fingerprint(module_code, eqn_param, gen['constant_data_slices'])
    dirname = f'{base}_{key[:8]}'
    location = os.path.join(root, dirname)
    if code_dict.get('assembly'):
        # the shared assembly of the kernel rows, beside the module
        # directories, written once per text, see ``assembly.py``
        write_assembly(root, code_dict['assembly_key'], code_dict['assembly'])
    if not _is_hit(location, key):
        print(f"Rendering python modules!")
        init_code = print_init_code(eqn_type, dirname, eqn_param,
                                    manifest=code_dict.get('manifest'))
        dependency_code = print_dependency_code(modules)
        sources = (init_code, module_code, dependency_code)
        _write(root, dirname, key, sources, {'p': p, 'eqn_param': eqn_param, 'vars': y})
        print('Complete!')
    module = _import(dirname, location)
    if pre_key is not None:
        _write_pre_index(root, pre_key, dirname, key)
    num = _wrap_numerical(eqs, module, p, make_hvp=make_hvp,
                          eqn_type=eqn_type, eqn_param=eqn_param,
                          structural_digests=structural_digests)
    if output_code:
        # the whole of F and of J: the wrapper, the dispatcher, the node
        # functions the dispatcher calls, and the kernels
        nodes = code_dict.get('node_functions', {})
        node_chunks = code_dict.get('node_chunk_functions', {})

        def _node_parts(names):
            parts = []
            for k in names:
                parts.append(nodes[k])
                parts.extend(node_chunks.get(k, []))
            return parts

        code = {'F': '\n\n'.join([code_dict['F'], code_dict['inner_F']]
                                 + _node_parts(code_dict.get('f_node_functions', []))
                                 + list(code_dict['sub_inner_F'])),
                'J': '\n\n'.join([code_dict['J'], code_dict['inner_J']]
                                 + _node_parts(code_dict.get('j_node_functions', []))
                                 + list(code_dict['sub_inner_J'])
                                 + list(code_dict.get('mut_mat_block_funcs', []))),
                'module': module_code}
        if code_dict.get('assembly'):
            code['assembly'] = code_dict['assembly']
        return num, code
    return num
