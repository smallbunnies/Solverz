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
from Solverz.num_api.module_parser import modules
from Solverz.num_api.num_eqn import nAE, nFDAE, nDAE

_FINGERPRINT_FILE = 'fingerprint.txt'
#: modules imported by this process, by directory
_IMPORTED = {}


def made_numerical(eqs, y, sparse=True, output_code=False, make_hvp=False, *,
                   backend=None, name=None, directory=None, jit=True, cse=None,
                   shared_intermediates=True):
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
    """
    cse = resolve_cse(cse)
    be_name = resolve_backend(backend)
    if be_name == 'inline':
        return _made_numerical_inline(eqs, y, sparse=sparse, output_code=output_code,
                                      make_hvp=make_hvp, cse=cse)
    if be_name == 'module':
        return _build_module(eqs, y, name=name, directory=directory, jit=jit,
                             make_hvp=make_hvp, output_code=output_code, cse=cse,
                             shared_intermediates=shared_intermediates)
    be = get_build_backend(be_name)
    is_avail = getattr(be, 'is_available', None)
    if is_avail is not None and not is_avail():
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


def _build_module(eqs, y, name, directory, jit, make_hvp, output_code, cse=True,
                  shared_intermediates=True):
    gen = generate_modules(eqs, y, numba=jit, make_hvp=make_hvp, cse=cse,
                           shared_intermediates=shared_intermediates)
    code_dict, eqn_type, p, eqn_param = gen['code_dict'], gen['eqn_type'], gen['p'], gen['eqn_parameter']
    base = module_name(name if name is not None else getattr(eqs, 'name', None))
    module_code = print_module_code(code_dict, numba=jit)
    key = fingerprint(module_code, eqn_param, gen['constant_data_slices'])
    dirname = f'{base}_{key[:8]}'
    root = cache_root(directory)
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
    if eqn_type == 'AE':
        num = nAE(module.F_, module.J_, p)
    elif eqn_type == 'FDAE':
        num = nFDAE(module.F_, module.J_, p, eqn_param['nstep'])
    else:
        num = nDAE(eqn_param['M'], module.F_, module.J_, p)
    if make_hvp:
        num.HVP = module.Hvp_
    num.module = module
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
