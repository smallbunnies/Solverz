"""The shared assembly of the kernel rows and blocks of a module.

A kernel row or block, see ``Solverz/equation/kernel_eqn.py``, is evaluated
by a kernel that exists ahead of the model and, when it is a Numba
dispatcher with ``cache=True``, is compiled once per machine. What the
module of a model adds is the assembly: the calls of the kernels and the
copies of their outputs into the residual and the Jacobian data array at
the addresses of the rows and blocks. Printed into the module with the
addresses as literals, ``_F_[3:6] = _sz_out_F[0:3]``, the assembly is
another text for every unit count and every position of a device in a
system, so Numba compiles it again for every model and links the cached
kernels into it each time: 18 s per model on the three-layer data centre
of SolPSDyn, about 7 s of them the re-linking of two cached kernels.

Here the assembly is printed once per SET OF KERNELS, free of the model.
``inner_F_kernels`` and ``inner_J_kernels`` call each kernel once and copy
its output through address tables passed as integer arrays, one entry per
row or block: ``[lo, hi, out_lo, out_hi]`` for a row, which is
``_F_[lo:hi] = out[out_lo:out_hi]``, and ``[lo, hi, out_lo, out_hi,
perm_lo, perm_hi]`` for a block, the last two the slice of one permutation
array through which a block declared in another order than the stored one
is gathered, empty when the orders agree; ``out_hi`` is ``-1`` for a row
or block that declared no slice and takes the whole output, so that a
kernel returning another length than the row or block holds raises, as
the literal form did. The text depends on the kernels, their modules, the
digests of their files and their arities, and on nothing of the model, so
it is written once under the digest of its own text,
``assembly/assembly_<digest>.py`` beside the module directories of the
cache root, and every module of a model that calls the same kernels loads
that one file. Numba keys its cache on the file, the line and the type
signature, so the two functions compile once per cache root, and a model
of the same kernels compiles only what stays symbolic in it; the kernels
themselves compile once per machine, since their files are fixed.

The boundary between the shared functions and the module is a Python
call: the wrappers ``F_`` and ``J_`` call the shared functions with the
tables and the kernel arguments read from their own scope, then the
module's own compiled dispatchers for the symbolic rows and blocks. A
compiled caller of a cached function is linked and optimised again with
it, which is the very cost the sharing removes, so the module never calls
the shared functions from compiled code. A module whose rows are all
kernel rows keeps its dispatchers as plain Python functions that return
their array, and compiles nothing of its own.
"""
from __future__ import annotations

import hashlib
import importlib.util
import os
import sys
import tempfile
from typing import Dict, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np

from Solverz.equation.kernel_eqn import KERNEL_PREFIX, KernelEqn, kernel_import, output_name

#: the directory beside the module directories that holds the shared files
ASSEMBLY_DIR = 'assembly'
#: the two functions of a shared file
F_ASSEMBLY = 'inner_F_kernels'
J_ASSEMBLY = 'inner_J_kernels'
#: the name a shared file is imported under: ``solverz_assembly_<key>``
MODULE_PREFIX = 'solverz_assembly_'
#: the address tables of a module, arrays of its ``setting``, passed by
#: the wrappers: one per kernel of the rows, one per kernel of the blocks,
#: and the one permutation array of the blocks; under the reserved prefix
#: of ``kernel_eqn.py``
ROWS_PREFIX = KERNEL_PREFIX + 'rows_'
BLOCKS_PREFIX = KERNEL_PREFIX + 'blocks_'
PERM_TABLE = KERNEL_PREFIX + 'perm'


class KernelSpec(NamedTuple):
    """One kernel as the shared text sees it: its name, where it is
    imported from, the digest of its file, and how many arguments it
    takes. Two models whose kernels give the same specs share one file."""
    name: str
    module: str
    digest: str
    arity: int


class Assembly(NamedTuple):
    """What ``generate_modules`` records of a model's shared assembly."""
    text: str
    key: str
    kernel_names: List[str]
    #: the address tables, keyed by the module-level name the wrapper passes
    tables: Dict[str, np.ndarray]
    #: the arguments of the two calls after the array being written, by
    #: name in the wrapper's scope: the tables and the kernel arguments
    f_args: List[str]
    j_args: List[str]


def rows_table(name: str) -> str:
    return ROWS_PREFIX + name


def blocks_table(name: str) -> str:
    return BLOCKS_PREFIX + name


def _spec(kernel, arg_names) -> KernelSpec:
    module, name, digest = kernel_import(kernel)
    return KernelSpec(name, module, digest, len(arg_names))


def row_tables(EQNs, EqnAddr) -> Tuple[List[KernelSpec], Dict[str, np.ndarray], List[str], Dict[str, List[str]]]:
    """The kernels of the rows in name order, their address tables, the
    arguments of ``inner_F_kernels`` after ``_F_``, and the argument names
    of each kernel. A row's entry is its address in the residual and its
    slice of the kernel's output, ``[0, -1]`` for the whole output when
    the row declared none."""
    entries: Dict[str, List[List[int]]] = {}
    kernels, args = {}, {}
    for eqn_name, eqn in EQNs.items():
        if not isinstance(eqn, KernelEqn):
            continue
        addr = EqnAddr[eqn_name]
        lo, hi = int(addr.start), int(addr.stop)
        olo, ohi = (0, -1) if eqn.index is None else (eqn.index.start, eqn.index.stop)
        entries.setdefault(eqn.kernel_name, []).append([lo, hi, int(olo), int(ohi)])
        kernels.setdefault(eqn.kernel_name, eqn.kernel)
        args.setdefault(eqn.kernel_name, list(eqn.SYMBOLS))
    return _tables(entries, kernels, args, rows_table, 4)


def block_tables(blocks: Sequence[dict]) -> Tuple[List[KernelSpec], Dict[str, np.ndarray], List[str], Dict[str, List[str]]]:
    """The same for the kernel blocks, from the descriptors of
    ``print_inner_J``: the kernels in name order, their tables with the
    slice of the permutation array each block gathers through, the
    arguments of ``inner_J_kernels`` after ``_data_``, which begin with the
    permutation array, and the argument names of each kernel."""
    entries: Dict[str, List[List[int]]] = {}
    kernels, args = {}, {}
    perm: List[np.ndarray] = []
    plen = 0
    for mb in blocks:
        addr = mb['addr_slice']
        lo, hi = int(addr.start), int(addr.stop)
        index = mb['index']
        olo, ohi = (0, -1) if index is None else (index.start, index.stop)
        p = mb['perm']
        if p is None:
            plo = phi = plen
        else:
            plo, phi = plen, plen + int(p.size)
            perm.append(np.asarray(p, dtype=np.int64))
            plen = phi
        entries.setdefault(mb['kernel_name'], []).append([lo, hi, int(olo), int(ohi), plo, phi])
        kernels.setdefault(mb['kernel_name'], mb['kernel'])
        args.setdefault(mb['kernel_name'], list(mb['kernel_symbols']))
    specs, tables, call_args, arg_names = _tables(entries, kernels, args, blocks_table, 6)
    tables[PERM_TABLE] = (np.concatenate(perm) if perm else np.zeros(0, dtype=np.int64)).astype(np.int64)
    return specs, tables, [PERM_TABLE] + call_args, arg_names


def _tables(entries, kernels, args, table_name, width):
    specs, tables, call_args, arg_names = [], {}, [], {}
    for name in sorted(entries):
        specs.append(_spec(kernels[name], args[name]))
        tables[table_name(name)] = np.ascontiguousarray(np.array(entries[name], dtype=np.int64).reshape(-1, width))
        call_args.extend([table_name(name)] + list(args[name]))
        arg_names[name] = list(args[name])
    return specs, tables, call_args, arg_names


def _function(name: str, params: Sequence[str], doc: str, body: Sequence[str]) -> str:
    text = f'@njit(cache=True)\ndef {name}({", ".join(params)}):\n    """{doc}"""\n'
    for line in body:
        text += '    ' + line + '\n'
    return text


def print_assembly(f_kernels: Sequence[KernelSpec], j_kernels: Sequence[KernelSpec]) -> str:
    """The text of the shared file for these kernels, which is the same
    whatever model, unit count or addresses produced the specs."""
    from Solverz._version import __version__
    imports = sorted({(s.module, s.name, s.digest) for s in list(f_kernels) + list(j_kernels)})
    text = ('"""The shared assembly of the kernel rows and blocks of a Solverz module, see\n'
            '``Solverz/code_printer/assembly.py``.\n\n'
            f'Written by Solverz {__version__} and named by the digest of its own text; every\n'
            'module whose rows and blocks call the kernels imported below, whatever its\n'
            'unit count and its addresses, loads this file and passes its address tables\n'
            'as arrays, so that Numba compiles the two functions once per machine.\n'
            '"""\n'
            'from numba import njit\n')
    for module, name, digest in imports:
        text += f'from {module} import {name}  # {digest}\n'
    # the rows
    params, body = ['_F_'], []
    for k, s in enumerate(f_kernels):
        a = [f'_sz_a{k}_{j}' for j in range(s.arity)]
        rows, out = f'_sz_rows_{k}', output_name(s.name)
        params += [rows] + a
        body += [f'{out} = {s.name}({", ".join(a)})',
                 f'for _sz_i in range({rows}.shape[0]):',
                 f'    if {rows}[_sz_i, 3] < 0:',
                 f'        _F_[{rows}[_sz_i, 0]:{rows}[_sz_i, 1]] = {out}',
                 '    else:',
                 f'        _F_[{rows}[_sz_i, 0]:{rows}[_sz_i, 1]] = {out}[{rows}[_sz_i, 2]:{rows}[_sz_i, 3]]']
    body.append('return _F_')
    doc = ('The kernel rows: for kernel k, called once, _sz_rows_k holds one entry per row, '
           '[lo, hi, out_lo, out_hi], the row being _F_[lo:hi] = out[out_lo:out_hi], or the whole '
           'output when out_hi < 0.')
    text += '\n\n' + _function(F_ASSEMBLY, params, doc, body)
    # the blocks
    params, body = ['_data_', '_sz_perm'], []
    for k, s in enumerate(j_kernels):
        a = [f'_sz_a{k}_{j}' for j in range(s.arity)]
        blk, out = f'_sz_blocks_{k}', output_name(s.name)
        params += [blk] + a
        lhs = f'_data_[{blk}[_sz_i, 0]:{blk}[_sz_i, 1]]'
        sliced = f'{out}[{blk}[_sz_i, 2]:{blk}[_sz_i, 3]]'
        perm = f'[_sz_perm[{blk}[_sz_i, 4]:{blk}[_sz_i, 5]]]'
        body += [f'{out} = {s.name}({", ".join(a)})',
                 f'for _sz_i in range({blk}.shape[0]):',
                 f'    if {blk}[_sz_i, 3] < 0:',
                 f'        if {blk}[_sz_i, 5] > {blk}[_sz_i, 4]:',
                 f'            {lhs} = {out}{perm}',
                 '        else:',
                 f'            {lhs} = {out}',
                 f'    elif {blk}[_sz_i, 5] > {blk}[_sz_i, 4]:',
                 f'        {lhs} = {sliced}{perm}',
                 '    else:',
                 f'        {lhs} = {sliced}']
    body.append('return _data_')
    doc = ('The kernel blocks: for kernel k, called once, _sz_blocks_k holds one entry per block, '
           '[lo, hi, out_lo, out_hi, perm_lo, perm_hi], the block being _data_[lo:hi] = '
           'out[out_lo:out_hi], or the whole output when out_hi < 0, gathered through '
           '_sz_perm[perm_lo:perm_hi] when that slice is not empty.')
    text += '\n\n' + _function(J_ASSEMBLY, params, doc, body)
    return text


def assembly_key(text: str) -> str:
    """The name of the shared file: a sha256 prefix of its text."""
    return hashlib.sha256(text.encode('utf-8')).hexdigest()[:16]


def assemble(EQNs, EqnAddr, blocks: Sequence[dict]) -> Optional[Assembly]:
    """The shared assembly of a model, ``None`` when it has no kernel row."""
    f_specs, f_tables, f_args, _ = row_tables(EQNs, EqnAddr)
    if not f_specs:
        return None
    j_specs, j_tables, j_args, _ = block_tables(blocks)
    text = print_assembly(f_specs, j_specs)
    tables = dict(f_tables)
    tables.update(j_tables)
    names = sorted({s.name for s in f_specs + j_specs})
    return Assembly(text, assembly_key(text), names, tables, f_args, j_args)


def assembly_file(root: str, key: str) -> str:
    return os.path.join(root, ASSEMBLY_DIR, f'assembly_{key}.py')


def write_assembly(root: str, key: str, text: str) -> str:
    """Write the shared file under ``root`` unless it exists; the path.
    A file that exists is never rewritten, since Numba keys its cache on
    the file's stamp and the text of a file is fixed by its name: the text
    is written whole to a temporary file, which is then linked into place,
    a step that fails when another process published the file first."""
    path = assembly_file(root, key)
    if os.path.exists(path):
        return path
    folder = os.path.dirname(path)
    os.makedirs(folder, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f'assembly_{key}.', suffix='.tmp', dir=folder)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8', newline='\n') as f:
            f.write(text)
        try:
            os.link(tmp, path)
        except FileExistsError:
            pass
        except OSError:
            # a file system without hard links: the plain move, once
            if not os.path.exists(path):
                os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    return path


def load_assembly(module_dir: str, key: str):
    """The shared module ``assembly_<key>`` of the module in ``module_dir``,
    imported once per process from the ``assembly`` directory beside the
    module directories; the generated ``num_func.py`` calls this at import."""
    name = MODULE_PREFIX + key
    module = sys.modules.get(name)
    if module is not None:
        return module
    path = assembly_file(os.path.dirname(os.path.abspath(module_dir)), key)
    if not os.path.exists(path):
        raise ImportError(f"the shared assembly {path} of the module in {module_dir} is missing; "
                          f"build the model again with made_numerical, or render it again with "
                          f"module_printer(...).render(), either of which writes it; a rendered "
                          f"package is moved together with the assembly directory beside it")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module
