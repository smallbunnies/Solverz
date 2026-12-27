from __future__ import annotations

import ast
import textwrap
import inspect
import os
import re
from typing import Dict

from Solverz.equation.equations import AE as SymAE, FDAE as SymFDAE, DAE as SymDAE
from Solverz.equation.kernel_eqn import KernelEqn, check_kernel_arguments
from Solverz.equation.param import TimeSeriesParam
from Solverz.utilities.io import save
from Solverz.code_printer.python.utilities import parse_p, parse_trigger_func, print_var, print_param
from Solverz.code_printer.assembly import (assemble, row_tables, write_assembly,
                                           F_ASSEMBLY, J_ASSEMBLY)
from Solverz.code_printer.python.module.module_printer import (
    collect_fast_spm_info,
    extract_precompute_info_only,
    get_chunk_limits,
    print_F,
    print_Hvp,
    print_J,
    print_J_data,
    print_chunked_F,
    print_inner_F,
    print_inner_Hvp,
    print_inner_J,
    print_sub_inner_F,
)
from Solverz.code_printer.python.module.nodes import SharedNodes
from Solverz.equation.equations import Equations as SymEquations
from Solverz.num_api.module_parser import modules
from Solverz.variable.variables import Vars, combine_Vars
from Solverz.equation.hvp import Hvp


def _has_sparse_in_param_list(PARAM) -> bool:
    """Return True iff ``print_param`` would emit any sparse parameter
    into the ``param_list`` (the list that's forwarded as arguments to
    ``inner_F`` / ``inner_J``) *in this module's code path*.

    With the Mat_Mul precompute architecture, ``print_F`` / ``print_J``
    call ``print_param`` with ``include_sparse_in_list=False``, so
    plain sparse ``dim=2`` params never enter ``param_list``. They
    still get loaded inside the ``F_`` / ``J_`` wrappers, where scipy
    is available, and only the precomputed dense vectors cross the
    boundary into the inner functions.

    That still leaves two branches in ``print_param`` that unconditionally
    append to ``param_list`` regardless of the flag — and if any
    parameter hits either branch the receiving ``inner_F`` / ``inner_J``
    cannot be decorated with ``@njit`` (Numba rejects scipy.sparse
    arguments at compile time):

    - ``TimeSeriesParam`` with ``sparse=True`` — the time-series branch
      always appends;
    - ``triggerable=True`` with ``sparse=True`` — the ``if not sparse or
      triggerable`` branch appends unconditionally.

    Pure element-wise models with no sparse params at all trivially
    return False and continue to use ``@njit`` on everything.
    """
    for name, param in PARAM.items():
        if getattr(param, 'is_alias', False):
            continue
        if not getattr(param, 'sparse', False):
            continue
        if isinstance(param, TimeSeriesParam):
            return True
        if getattr(param, 'triggerable', False):
            return True
    return False


def generate_modules(eqs: SymEquations,
                     y,
                     numba=False,
                     make_hvp=False,
                     cse=True,
                     shared_intermediates=True,
                     *,
                     _verify_structural: bool = True):
    """Print the code of a module without writing it.

    With ``cse`` each kernel computes every subexpression it repeats once,
    see ``Solverz/code_printer/python/cse.py``.

    With ``shared_intermediates`` the module computes each ``Intermediate``
    once per call, in the node functions ``inner_H``, ``inner_DH`` and
    ``inner_D2H`` that fill buffers the kernels read slices of, and each
    subtree that two or more kernels of a dispatcher repeat once per call
    in the dispatcher, see ``Solverz/code_printer/python/module/nodes.py``;
    without it every kernel prints the definitions it reads and computes
    every subtree it reads, the form before Solverz 0.11.

    The kernel rows and blocks of the model, see ``kernel_eqn.py``, are
    written by a shared assembly, see ``assembly.py``: ``code_dict`` then
    carries its text under ``'assembly'`` and its key under
    ``'assembly_key'``, the wrappers call it with the address tables that
    ``eqn_parameter`` carries, and a dispatcher left with nothing to do is
    printed as a plain function.

    Returns a dict with ``code_dict``, ``eqn_type``, ``p``, ``eqn_parameter``
    and ``constant_data_slices``, the ``(start, stop)`` ranges of the
    Jacobian data array that the generated ``J_`` never writes, whose
    values are therefore part of the module rather than of the instance.
    ``render_modules`` writes what this returns.
    """
    print(f"Printing python codes of {eqs.name}...")
    eqs.FormJac(y, _verify_structural=_verify_structural)
    p = parse_p(eqs.PARAM)
    if make_hvp:
        eqs.hvp = Hvp(eqs.jac)
    # the node tables and the subtrees the kernels share, see ``nodes.py``
    sharing = (SharedNodes(eqs, y, eqs.hvp if make_hvp else None, cse=cse, allow_chunking=True)
               if shared_intermediates else None)

    code_dict = dict()
    from Solverz.equation.eqn import LoopEqn as _LoopEqnCls
    walker_args = sorted({w for _eqn in eqs.EQNs.values() if isinstance(_eqn, _LoopEqnCls)
                          for w in _eqn.walker_arg_names()})
    f_tables = sharing.f_tables if sharing is not None else []

    # Decide whether residual F should use budget-bounded @njit chunks
    lim_items, lim_chars = get_chunk_limits()
    sym_f_eqns = [
        (n, e) for n, e in eqs.EQNs.items()
        if not isinstance(e, (KernelEqn, _LoopEqnCls))
    ]
    f_chunked = False
    if len(sym_f_eqns) > 1:
        if len(sym_f_eqns) > lim_items:
            f_chunked = True
        else:
            est_f = 0
            for _n, _e in sym_f_eqns:
                _expr = (sharing.reduced_F[_n]
                         if (sharing is not None and _n in sharing.reduced_F)
                         else _e.RHS)
                est_f += len(str(_expr)) + 30
                if est_f > lim_chars:
                    f_chunked = True
                    break
    if any(getattr(t, 'is_chunked', False) for t in f_tables):
        f_chunked = True

    eqn_to_chunk = {}
    if f_chunked:
        precompute_info_F = extract_precompute_info_only(eqs.EQNs)
        spm_dict, spm_extra_args = collect_fast_spm_info(precompute_info_F, eqs.PARAM)
        inner_F_code, sub_inner_F_codes, eqn_to_chunk = print_chunked_F(
            eqs.EQNs, eqs.a, eqs.var_address, eqs.PARAM, eqs.nstep,
            precompute_info=precompute_info_F,
            walker_args=walker_args,
            sharing=sharing,
            cse=cse,
            spm_extra_args=spm_extra_args,
        )
    else:
        sub_inner_F_codes, precompute_info_F = print_sub_inner_F(eqs.EQNs, cse=cse, sharing=sharing)
        spm_dict, spm_extra_args = collect_fast_spm_info(precompute_info_F, eqs.PARAM)
        inner_F_code = print_inner_F(
            eqs.EQNs, eqs.a, eqs.var_address, eqs.PARAM, eqs.nstep,
            precompute_info=precompute_info_F,
            walker_args=walker_args,
            sharing=sharing,
            spm_extra_args=spm_extra_args,
        )

    code_dict["sub_inner_F"] = sub_inner_F_codes
    code_dict["no_njit_sub_inner_F"] = set()
    code_dict["f_chunked"] = f_chunked
    code_dict["spm_names"] = sorted(spm_dict.keys())

    _, _, f_kernel_args, _ = row_tables(eqs.EQNs, eqs.a)
    wrapper_scope = ({v.name for v in print_var(eqs.var_address, eqs.nstep)[1]}
                     | {p.name for p in print_param(eqs.PARAM)[1]})
    check_kernel_arguments(eqs.EQNs, wrapper_scope, 'F_')
    code_dict['F'] = print_F(eqs.__class__.__name__,
                             eqs.var_address,
                             eqs.PARAM,
                             eqs.nstep,
                             precompute_info=precompute_info_F,
                             walker_args=walker_args,
                             buffers=f_tables,
                             kernel_args=f_kernel_args,
                             spm_extra_args=spm_extra_args,
                             chunked=f_chunked)
    # ``F_`` sizes its per-call residual from this; see ``print_F``.
    code_dict['eqn_size'] = int(eqs.a.total_size)
    code_dict["inner_F"] = inner_F_code

    tables = sharing.tables if sharing is not None else []
    node_functions = {}
    node_chunk_functions = {}
    chunked_node_funcs = set()
    for t in tables:
        disp_code, ch_codes = t.code_and_chunks(cse)
        node_functions[t.func] = disp_code
        if ch_codes:
            node_chunk_functions[t.func] = ch_codes
            chunked_node_funcs.add(t.func)
    code_dict['node_functions'] = node_functions
    code_dict['node_chunk_functions'] = node_chunk_functions
    code_dict['chunked_node_funcs'] = chunked_node_funcs
    code_dict['buffer_sizes'] = [(t.size_name, int(t.size)) for t in tables]
    code_dict['f_node_functions'] = [t.func for t in f_tables]
    code_dict['j_node_functions'] = [t.func for t in (sharing.j_tables if sharing is not None else [])]

    source_map = {n: getattr(e, 'source', None) for n, e in eqs.EQNs.items()}

    # Provenance manifest for the module docstring: one row per F
    # equation with its function name, declaration-order row range, and
    # source. eqs.a maps eqn name -> row slice.
    manifest = []
    for _idx, (_eqn_name, _eqn) in enumerate(eqs.EQNs.items()):
        _addr = eqs.a[_eqn_name]
        _start = getattr(_addr, 'start', None)
        _stop = getattr(_addr, 'stop', None)
        if isinstance(_eqn, KernelEqn):
            _fn = _eqn.kernel_name
        elif f_chunked and _eqn_name in eqn_to_chunk:
            _fn = eqn_to_chunk[_eqn_name]
        else:
            _fn = f'inner_F{_idx}'
        manifest.append({
            'func': _fn,
            'eqn': _eqn_name,
            'rows': (_start, _stop),
            'source': getattr(_eqn, 'source', None),
        })
    code_dict['manifest'] = manifest
    # the shared assembly calls its kernels from Numba, so each must be a
    # Numba dispatcher; Numba's own error would name neither the kernel
    # nor the remedy
    if numba:
        from numba.core.dispatcher import Dispatcher
        plain = sorted(name for name, k in eqs.kernels.items() if not isinstance(k, Dispatcher))
        if plain:
            raise ValueError(f"the compiled module calls its kernels from @njit dispatchers, and "
                             f"{plain} are not Numba dispatchers; compile them with "
                             f"numba.njit(cache=True), or build with jit=False")

    J = print_inner_J(eqs.var_address,
                      eqs.PARAM,
                      eqs.jac,
                      eqs.nstep,
                      source_map=source_map,
                      cse=cse,
                      sharing=sharing,
                      allow_chunking=True)
    j_chunked = bool(J.get('chunked', False))
    code_dict['j_chunked'] = j_chunked
    kernel_blocks = [mb for mb in J.get('mutable_matrix_blocks', []) if mb.get('mode') == 'kernel']
    for mb in kernel_blocks:
        missing = [nm for nm in mb['kernel_symbols'] if nm.split('[', 1)[0] not in wrapper_scope]
        if missing:
            raise RuntimeError(f"J_ does not receive {missing}, which the kernel "
                               f"{mb['kernel_name']!r} reads")
    assembly = assemble(eqs.EQNs, eqs.a, kernel_blocks)
    j_kernel_args = assembly.j_args if assembly is not None else ()
    code_dict["J"] = print_J(eqs.__class__.__name__,
                             eqs.eqn_size,
                             eqs.var_address,
                             eqs.PARAM,
                             eqs.jac.shape,
                             eqs.nstep,
                             mutable_matrix_blocks=J.get('mutable_matrix_blocks'),
                             inner_J_extra_args=J.get('inner_J_extra_args', []),
                             buffers=J.get('inner_J_buffers', []),
                             kernel_args=j_kernel_args,
                             chunked=j_chunked)
    code_dict["J_data"] = print_J_data(eqs.__class__.__name__,
                                       eqs.eqn_size,
                                       eqs.var_address,
                                       eqs.PARAM,
                                       eqs.jac.shape,
                                       eqs.nstep,
                                       mutable_matrix_blocks=J.get('mutable_matrix_blocks'),
                                       inner_J_extra_args=J.get('inner_J_extra_args', []),
                                       buffers=J.get('inner_J_buffers', []),
                                       kernel_args=j_kernel_args,
                                       chunked=j_chunked)
    code_dict["inner_J"] = J['code_inner_J']
    # in a module with kernel rows a dispatcher left with nothing to do,
    # every row or block a kernel one, stays a plain function, so that the
    # module compiles nothing of its own; a module without kernel rows
    # prints as before, its empty dispatcher included
    code_dict['empty_inner_F'] = assembly is not None and _only_returns(code_dict['inner_F'], '_F_')
    code_dict['empty_inner_J'] = assembly is not None and _only_returns(code_dict['inner_J'], '_data_')
    code_dict['constant_data_slices'] = J.get('constant_data_slices', [])
    code_dict["sub_inner_J"] = J['code_sub_inner_J']
    if J.get('no_njit_sub_inner_J'):
        code_dict["no_njit_sub_inner_J"] = J['no_njit_sub_inner_J']
    # @njit decision for inner_F / inner_J is based on what actually
    # lands in the function's argument list. Even though the Mat_Mul
    # precompute architecture forces plain sparse ``dim=2`` matrices
    # OUT of ``param_list``, sparse matrices can still enter via the
    # ``TimeSeriesParam`` or ``triggerable=True`` branches of
    # ``print_param``. If any such sparse parameter exists we must NOT
    # wrap the inner function with ``@njit`` because Numba cannot
    # digest scipy.sparse arguments.
    sparse_in_inner_list = _has_sparse_in_param_list(eqs.PARAM)
    code_dict["no_njit_inner_F"] = sparse_in_inner_list
    code_dict["no_njit_inner_J"] = sparse_in_inner_list
    if sparse_in_inner_list:
        # Sub-functions inherit whatever inner_F / inner_J forward to
        # them, so they are also unsafe to @njit in this case.
        no_njit_F_set = code_dict.get("no_njit_sub_inner_F") or set()
        code_dict["no_njit_sub_inner_F"] = no_njit_F_set | {
            i for i in range(len(code_dict["sub_inner_F"]))}
    # Mutable matrix block functions — dedicated @njit scatter-add loops.
    code_dict["mut_mat_block_funcs"] = J.get('mut_mat_block_funcs', [])
    mut_mat_mappings = J.get('mut_mat_mappings', {})
    if assembly is not None:
        # the shared text and its key, which names the file the module
        # loads; the address tables ride to the module through
        # ``eqn_parameter`` like the mapping arrays below, module-level
        # arrays the wrappers pass to the shared functions
        code_dict['assembly'] = assembly.text
        code_dict['assembly_key'] = assembly.key
        code_dict['assembly_kernels'] = assembly.kernel_names
        mut_mat_mappings.update(assembly.tables)

    # LoopEqn CSR walker arrays — pre-computed ``.tocsr()`` views of
    # any sparse 2-D Param referenced as ``M[outer, dummy]`` inside a
    # ``Sum`` body. They ride to the module through the same
    # ``mut_mat_mappings`` → ``eqn_parameter`` → pickle →
    # ``setting["<key>"] = ...`` pipeline used by mutable matrix
    # Jacobian blocks. The @njit functions read the arrays Numba freezes
    # as these globals; the Python-level ``F_`` / ``J_`` wrappers pass
    # every other one down as an argument, since a global reference to
    # it would disable Numba's cache (issues #162 and #170).
    from Solverz.equation.eqn import LoopEqn as _LoopEqnCls
    for _eqn in eqs.EQNs.values():
        if not isinstance(_eqn, _LoopEqnCls):
            continue
        for _walker_name, _csr in _eqn._sparse_csr.items():
            mut_mat_mappings[f'_sz_csr_{_walker_name}_data'] = _csr['data']
            mut_mat_mappings[f'_sz_csr_{_walker_name}_indices'] = _csr['indices']
            mut_mat_mappings[f'_sz_csr_{_walker_name}_indptr'] = _csr['indptr']

    code_dict["mut_mat_mapping_keys"] = sorted(mut_mat_mappings.keys())

    if make_hvp:
        inner_Hvp = print_inner_Hvp(eqs.var_address,
                                    eqs.PARAM,
                                    eqs.hvp,
                                    eqs.nstep,
                                    cse=cse,
                                    sharing=sharing,
                                    allow_chunking=True)
        hvp_chunked = bool(inner_Hvp.get('chunked', False))
        code_dict["hvp_chunked"] = hvp_chunked
        code_dict["Hvp"] = print_Hvp(eqs.__class__.__name__,
                                     eqs.eqn_size,
                                     eqs.var_address,
                                     eqs.PARAM,
                                     eqs.nstep,
                                     buffers=inner_Hvp['hvp_buffers'],
                                     chunked=hvp_chunked)
        code_dict["inner_Hvp"] = inner_Hvp['code_inner_Hvp']
        code_dict["sub_inner_Hvp"] = inner_Hvp['code_sub_inner_Hvp']

    def print_trigger_func_code():
        code_tfuc = dict()
        trigger_func = parse_trigger_func(eqs.PARAM)
        for func_name, func in trigger_func.items():
            code_tfuc[func_name] = trigger_func_source(func, func_name)
        return code_tfuc

    code_dict["tfunc_dict"] = print_trigger_func_code()

    print('Complete!')

    # parse equation parameters, which is different the p dict
    eqn_parameter = {}
    if isinstance(eqs, SymAE) and not isinstance(eqs, SymFDAE):
        eqn_type = 'AE'
    elif isinstance(eqs, SymFDAE):
        eqn_type = 'FDAE'
        eqn_parameter.update({'nstep': eqs.nstep})
    elif isinstance(eqs, SymDAE):
        eqn_type = 'DAE'
        eqn_parameter.update({'M': eqs.M})
    else:
        raise ValueError(f'Unknown equation type {type(eqs)}')

    row, col, data = eqs.jac.parse_row_col_data()
    eqn_parameter.update({'row': row, 'col': col, 'data': data,
                          'jac_shape': tuple(int(s) for s in eqs.jac.shape)})
    # Store mutable matrix block mapping arrays and unified CSR Mat_Mul arrays
    if mut_mat_mappings:
        eqn_parameter.update(mut_mat_mappings)
    if spm_dict:
        eqn_parameter['spm'] = spm_dict
    if make_hvp:
        row_hvp, col_hvp, data_hvp = eqs.hvp.jac1.parse_row_col_data()
    else:
        row_hvp = 0
        col_hvp = 0
        data_hvp = 0
    eqn_parameter.update({'row_hvp': row_hvp,
                          'col_hvp': col_hvp,
                          'data_hvp': data_hvp})

    return {'code_dict': code_dict,
            'eqn_type': eqn_type,
            'p': p,
            'eqn_parameter': eqn_parameter,
            'constant_data_slices': list(code_dict.get('constant_data_slices', []))}


def _only_returns(code: str, name: str) -> bool:
    """Whether the printed dispatcher ``code`` does nothing but return
    ``name``: its ``def`` line and ``return <name>`` and no other line."""
    lines = [ln.strip() for ln in code.splitlines() if ln.strip()]
    return len(lines) == 2 and lines[0].startswith('def ') and lines[1] == f'return {name}'


def render_modules(eqs: SymEquations,
                   y,
                   name,
                   directory=None,
                   numba=False,
                   make_hvp=False,
                   cse=True,
                   shared_intermediates=True):
    """Render the module of ``eqs`` as the package ``<directory>/<name>``.
    A model with kernel rows also gets the shared assembly of its kernels
    written as ``<directory>/assembly/assembly_<key>.py``, see
    ``assembly.py``; the package is moved together with that directory.
    """
    gen = generate_modules(eqs, y, numba=numba, make_hvp=make_hvp, cse=cse,
                           shared_intermediates=shared_intermediates)
    print(f"Rendering python modules!")
    render_as_modules(name,
                      gen['code_dict'],
                      gen['eqn_type'],
                      gen['p'],
                      gen['eqn_parameter'],
                      y,
                      modules,
                      numba,
                      directory)
    print('Complete!')


def trigger_func_source(func, func_name):
    """The definition of the trigger function ``func`` under the name
    ``func_name``, as the module's source. A ``def`` is taken from its
    file verbatim. A ``lambda`` has no definition of its own, so it is
    rebuilt from the AST of the file that holds it."""
    try:
        src = inspect.getsource(func)
    except (OSError, TypeError) as e:
        raise ValueError(
            f"The source of the trigger function {func_name!r} is not available, so it "
            f"cannot be written into a module; define it in a file, or build with "
            f"made_numerical(..., backend='inline')") from e
    if func.__name__ != '<lambda>':
        return textwrap.dedent(src).replace(func.__name__, func_name).replace('np.', '')
    with open(inspect.getsourcefile(func), encoding='utf-8') as f:
        tree = ast.parse(f.read())
    lineno = func.__code__.co_firstlineno
    nodes = [n for n in ast.walk(tree) if isinstance(n, ast.Lambda) and n.lineno == lineno]
    if len(nodes) > 1:
        nodes = [n for n in nodes
                 if eval(compile(ast.Expression(n), '<lambda>', 'eval')).__code__.co_code == func.__code__.co_code]
    if len(nodes) != 1:
        raise ValueError(
            f"The trigger function {func_name!r} is a lambda that cannot be told apart from "
            f"another on line {lineno}; give it a name with def, or build with "
            f"made_numerical(..., backend='inline')")
    node = nodes[0]
    return (f'def {func_name}({ast.unparse(node.args)}):\n'
            f'    return {ast.unparse(node.body)}\n').replace('np.', '')


def is_valid_python_module_name(module_name):
    pattern = re.compile(r'^[a-zA-Z_][a-zA-Z0-9_]*$')
    return bool(pattern.match(module_name))


_INIT_TS_RE = re.compile(r'\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\+00:00')


def _normalize_init_timestamp(text: str) -> str:
    return _INIT_TS_RE.sub('<TS>', text)


def _write_if_changed(path: str, text: str, *, normalize=None) -> bool:
    """Write ``text`` to ``path`` only when content differs, preserving file
    mtime so Numba's on-disk cache remains valid across re-renders."""
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as existing_f:
                existing = existing_f.read()
            if normalize is not None:
                same = normalize(existing) == normalize(text)
            else:
                same = existing == text
            if same:
                return False
        except OSError:
            pass
    with open(path, "w", encoding="utf-8", newline="\n") as file:
        file.write(text)
    return True


def create_python_module(module_name,
                         initiate_code,
                         module_code,
                         dependency_code,
                         auxiliary,
                         directory=None):
    location = module_name if directory is None else os.path.join(directory, module_name)

    # Create the parent directory if it doesn't exist
    os.makedirs(location, exist_ok=True)

    # Generated files are Python source, which the interpreter decodes as
    # UTF-8 by default (PEP 3120). Write them as UTF-8 explicitly with Unix
    # newlines, and skip rewriting when unchanged to preserve Numba cache.
    init_path = os.path.join(location, "__init__.py")
    _write_if_changed(init_path, initiate_code, normalize=_normalize_init_timestamp)

    dep_path = os.path.join(location, "dependency.py")
    _write_if_changed(dep_path, dependency_code)

    num_func_path = os.path.join(location, "num_func.py")
    _write_if_changed(num_func_path, module_code)

    save(auxiliary, os.path.join(location, "param_and_setting.pkl"))


try_hvp = """
try:
    from .num_func import Hvp_
    mdl.HVP = Hvp_
    has_hvp = True
except ImportError:
    has_hvp = False
"""

code_compile = """
mdl.F({alpha})
mdl.J({alpha})
if has_hvp:
    from numpy import ones_like
    v = ones_like(y)
    mdl.HVP({beta})
"""


def print_init_code(eqn_type: str, module_name, eqn_param, manifest=None):
    import datetime
    from ...._version import __version__
    ts = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')

    lines = [f'Auto-generated by Solverz {__version__} on {ts}.', '']

    manifest = manifest or []
    # Provenance summary: distinct package+version -> set of components.
    prov = {}
    for row in manifest:
        s = row.get('source')
        if s:
            key = f"{s.get('package', '?')} {s.get('version', '?')}"
            prov.setdefault(key, set()).add(s.get('component', '?'))
        else:
            prov.setdefault('(user-defined)', set())
    if prov:
        lines.append('Provenance:')
        for key in sorted(prov):
            comps = ', '.join(sorted(c for c in prov[key] if c))
            lines.append(f'  {key}' + (f'   components: {comps}' if comps else ''))
        lines.append('')

    if manifest:
        # the columns fit the longest name, since a kernel row is listed
        # under its kernel, ``F_<class>__<variant>``, not ``inner_F<N>``
        w_func = max(12, max(len(row['func']) for row in manifest) + 2)
        w_eqn = max(24, max(len(row['eqn']) for row in manifest) + 2)
        lines.append('Equations:')
        lines.append(f"  {'function':<{w_func}}{'equation':<{w_eqn}}{'rows':<14}source")
        for row in manifest:
            r0, r1 = row['rows']
            rng = f'[{r0}:{r1}]'
            s = row.get('source')
            src = (f"{s.get('package', '?')} {s.get('version', '?')} / "
                   f"{s.get('component', '?')}") if s else '(user-defined)'
            lines.append(f"  {row['func']:<{w_func}}{row['eqn']:<{w_eqn}}{rng:<14}{src}")
        lines.append('')

    code = '"""\n' + '\n'.join(lines) + '\n"""\n'
    code += 'from .num_func import F_, J_\n'
    code += 'from .dependency import setting, p__ as p, y__ as y\n'
    code += 'import time\n'
    match eqn_type:
        case 'AE':
            code += 'from Solverz.num_api.num_eqn import nAE\n'
            code += 'mdl = nAE(F_, J_, p)\n'
            code_compile_args_F_J = "y, p"
            code_compile_args_Hvp = "y, p, v"
        case 'FDAE':
            try:
                nstep = eqn_param['nstep']
            except KeyError as e:
                raise ValueError("Cannot parse nstep attribute for FDAE object printing!")
            code += 'from Solverz.num_api.num_eqn import nFDAE\n'
            code += 'mdl = nFDAE(F_, J_, p, setting["nstep"])\n'
            args_str = ', '.join(['y' for i in range(nstep)])
            code_compile_args_F_J = f"0, y, p, {args_str}"
            code_compile_args_Hvp = f"0, y, p, v, {args_str}"
        case 'DAE':
            code += 'from Solverz.num_api.num_eqn import nDAE\n'
            code += 'mdl = nDAE(setting["M"], F_, J_, p)\n'
            code_compile_args_F_J = "0, y, p"
            code_compile_args_Hvp = "0, y, p, v"
        case _:
            raise ValueError(f'Unknown equation type {eqn_type}')
    code += try_hvp
    code += f'print("Compiling model {module_name}...")\n'
    code += f'start = time.perf_counter()\n'
    code += code_compile.format(alpha=code_compile_args_F_J, beta=code_compile_args_Hvp)
    code += f'end = time.perf_counter()\n'
    code += "print(f'Compiling time elapsed: {end - start}s')\n"
    return code


def print_module_code(code_dict: Dict[str, str], numba=False):
    code = 'from .dependency import *\n'
    if not numba:
        code += 'import Solverz.num_api.np_custom_function as SolCF\n'
    # the shared assembly of the kernel rows and blocks, see
    # ``assembly.py``: loaded from the file its key names, beside the
    # module directories, and its two functions bound under their names,
    # interpreted when the module is
    key = code_dict.get('assembly_key')
    if key:
        code += 'from Solverz.code_printer.assembly import load_assembly as _sz_load_assembly\n'
        code += (f"_sz_assembly = _sz_load_assembly(current_module_dir, '{key}')"
                 f"  # the kernels {', '.join(code_dict.get('assembly_kernels', []))}\n")
        for fn in (F_ASSEMBLY, J_ASSEMBLY):
            code += f'{fn} = _sz_assembly.{fn}' + ('' if numba else '.py_func') + '\n'
    code += """_data_ = setting["data"]\n"""
    code += """_data_hvp = setting["data_hvp"]\n"""
    # the CSC pattern of J_ is analysed once at import; J_ only gathers the values (issue #160)
    code += '_sz_coo2csc = SolCF.CooToCsc(row, col, setting["jac_shape"])\n'
    code += f'_F_size_ = {int(code_dict["eqn_size"])}\n'
    # the lengths of the node buffers, see ``nodes.py``
    for size_name, size in code_dict.get('buffer_sizes', []):
        code += f'{size_name} = {int(size)}\n'
    # Unified CSR sparse matrices for fast-path Mat_Mul
    for mname in code_dict.get('spm_names', []):
        code += (f'_sz_spm_{mname}_indptr, _sz_spm_{mname}_indices, '
                 f'_sz_spm_{mname}_data = setting["spm"]["{mname}"]\n')
    # Load mutable matrix block mapping arrays from setting at module-level
    # so the J_ wrapper can reference them directly (and numba sees typed
    # numpy arrays).
    for mapping_key in code_dict.get('mut_mat_mapping_keys', []):
        code += f'{mapping_key} = setting["{mapping_key}"]\n'
    code += '\n'
    for tfunc in code_dict['tfunc_dict'].values():
        if numba:
            code += '@njit(cache=True)\n'
        code += tfunc
        code += '\n\n'

    no_njit_F = code_dict.get('no_njit_sub_inner_F', set())
    no_njit_J = code_dict.get('no_njit_sub_inner_J', set())
    has_mat_mul_F = len(no_njit_F) > 0
    has_mat_mul_J = len(no_njit_J) > 0
    no_njit_inner_F = code_dict.get('no_njit_inner_F', False)
    no_njit_inner_J = code_dict.get('no_njit_inner_J', False)
    f_chunked = bool(code_dict.get('f_chunked', False))
    j_chunked = bool(code_dict.get('j_chunked', False))

    node_functions = code_dict.get('node_functions', {})
    node_chunk_functions = code_dict.get('node_chunk_functions', {})
    chunked_node_funcs = code_dict.get('chunked_node_funcs', set())
    njit_nodes = (numba and not has_mat_mul_F and not no_njit_inner_F
                  and not has_mat_mul_J and not no_njit_inner_J)

    def _emit_node_func(nf_name: str) -> str:
        out = ''
        if nf_name not in node_functions:
            return out
        if nf_name in chunked_node_funcs:
            out += node_functions[nf_name] + '\n\n'
            for ch_src in node_chunk_functions.get(nf_name, []):
                if njit_nodes:
                    out += '@njit(cache=True)\n'
                out += ch_src + '\n\n'
        else:
            if njit_nodes:
                out += '@njit(cache=True)\n'
            out += node_functions[nf_name] + '\n\n'
        return out

    code += code_dict['F']
    code += '\n\n'
    # Chunked dispatchers stay plain Python so Numba compiles each chunk
    # independently without monolithic LLVM inlining.
    if (numba and not f_chunked and not has_mat_mul_F
            and not no_njit_inner_F and not code_dict.get('empty_inner_F')):
        code += '@njit(cache=True)\n'
    code += code_dict['inner_F']
    code += '\n\n'
    code += _emit_node_func('inner_H')
    for i, sub_func in enumerate(code_dict['sub_inner_F']):
        if numba and i not in no_njit_F:
            code += '@njit(cache=True)\n'
        code += sub_func
        code += '\n\n'

    # Mutable matrix block @njit functions must be defined BEFORE J_ wrapper
    # (which calls them). They're pure scatter-add loops, always @njit-able.
    for block_func in code_dict.get('mut_mat_block_funcs', []):
        if numba:
            code += '@njit(cache=True)\n'
        code += block_func
        code += '\n\n'

    code += code_dict['J']
    code += '\n\n'
    if 'J_data' in code_dict:
        code += code_dict['J_data']
        code += '\n\n'
    if (numba and not j_chunked and not has_mat_mul_J
            and not no_njit_inner_J and not code_dict.get('empty_inner_J')):
        code += '@njit(cache=True)\n'
    code += code_dict['inner_J']
    code += '\n\n'
    code += _emit_node_func('inner_DH')
    for i, sub_func in enumerate(code_dict['sub_inner_J']):
        if numba and i not in no_njit_J:
            code += '@njit(cache=True)\n'
        code += sub_func
        code += '\n\n'

    try:
        code += code_dict['Hvp']
        code += '\n\n'
        if numba and not code_dict.get('hvp_chunked') and not chunked_node_funcs:
            code += '@njit(cache=True)\n'
        code += code_dict['inner_Hvp']
        code += '\n\n'
        code += _emit_node_func('inner_D2H')
        for sub_func in code_dict['sub_inner_Hvp']:
            if numba:
                code += '@njit(cache=True)\n'
            code += sub_func
            code += '\n\n'
    except KeyError:
        pass

    if 'J_data' in code_dict:
        code += 'J_._solverz_j_data = J_data_\n'
        code += 'J_._solverz_jac_pattern = (row, col, setting["jac_shape"])\n'

    return code


def print_dependency_code(modules):
    code = "import os\n"
    code += "current_module_dir = os.path.dirname(os.path.abspath(__file__))\n"
    code += 'from Solverz import load\n'
    code += 'auxiliary = load(os.path.join(current_module_dir, "param_and_setting.pkl"))\n'
    code += 'from numpy import *\n'
    code += 'from Solverz.num_api.module_parser import *\n'
    code += 'setting = auxiliary["eqn_param"]\n'
    code += 'row = setting["row"]\n'
    code += 'col = setting["col"]\n'
    code += 'row_hvp = setting["row_hvp"]\n'
    code += 'col_hvp = setting["col_hvp"]\n'
    code += 'data_hvp = setting["data_hvp"]\n'
    code += 'p__ = auxiliary["p"]\n'
    code += 'y__ = auxiliary["vars"]\n'
    return code


def module_sources(module_name, code_dict, eqn_type, eqn_param, modules=None, numba=False):
    """The three source files of a module: ``__init__.py``, ``num_func.py``,
    ``dependency.py``. Only the first carries a timestamp."""
    init_code = print_init_code(eqn_type, module_name, eqn_param,
                                manifest=code_dict.get('manifest'))
    module_code = print_module_code(code_dict, numba=numba)
    dependency_code = print_dependency_code(modules)
    return init_code, module_code, dependency_code


def render_as_modules(name,
                      code_dict: Dict[str, str],
                      eqn_type: str,
                      p: dict,
                      eqn_param: dict,
                      variables: Vars,
                      modules=None,
                      numba=False,
                      directory=None):
    if is_valid_python_module_name(name):
        module_name = name
    else:
        raise ValueError("Invalid python module name!")

    init_code, module_code, dependency_code = module_sources(
        module_name, code_dict, eqn_type, eqn_param, modules, numba)

    create_python_module(module_name,
                         init_code,
                         module_code,
                         dependency_code,
                         {'p': p, 'eqn_param': eqn_param, 'vars': variables},
                         directory)
    if code_dict.get('assembly'):
        # the shared assembly of the kernel rows, beside the module, see
        # ``assembly.py``
        write_assembly(directory if directory is not None else os.getcwd(),
                       code_dict['assembly_key'], code_dict['assembly'])
