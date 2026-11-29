"""Single source of truth for Solverz-reserved symbol names and prefixes.

Every generated kernel, dispatcher, shared assembly, and module wrapper binds
fixed internal identifiers and codegen-prefixed helper names. Centralizing the
reserved sets here keeps :class:`Solverz.sym_algebra.symbols.SolSymBasic`,
:class:`Solverz.sym_algebra.intermediate.Intermediate`, and
:func:`Solverz.equation.kernel_eqn.kernel_name` consistent and blocks every
``_sz_*`` helper name uniformly.
"""
from __future__ import annotations

import re

from sympy.printing.numpy import _known_constants_numpy, _known_functions_numpy
from sympy.printing.pycode import (
    _known_constants_math,
    _known_functions,
    _known_functions_math,
)

#: Blanket prefix reserved for all Solverz codegen helper identifiers
#: (``_sz_mm_``, ``_sz_mb_``, ``_sz_cse_``, ``_sz_shared_``, ``_sz_xsh_``,
#: ``_sz_out_``, ``_sz_kernel_``, ``_sz_loop_``, ``_sz_csr_``, ``_sz_h_``,
#: ``_sz_pos_``, ``_sz_tmp_``, ``_sz_ai_tmp_``, ``_sz_coo2csc``,
#: ``_sz_assembly``, etc.).
RESERVED_PREFIX: str = '_sz_'

#: Prefix reserved for intermediates extracted by ``Model.extract_intermediates``.
AUTO_INTERMEDIATE_PREFIX: str = '_ai_'

#: Prefix reserved for mutable-matrix Jacobian block helper functions.
MUTABLE_BLOCK_PREFIX: str = '_mut_block_'

#: All reserved prefixes checked against user-defined symbols, intermediates,
#: and kernel names. Specific sub-prefixes of ``_sz_`` are listed before the
#: blanket ``'_sz_'`` prefix so error messages name the specific family when
#: matched, while any future ``_sz_*`` helper is still refused automatically.
SOLVERZ_INTERNAL_PREFIXES: tuple[str, ...] = (
    '_sz_mm_',
    '_sz_mb_',
    '_sz_cse_',
    '_sz_shared_',
    '_sz_xsh_',
    '_sz_out_',
    '_sz_kernel_',
    '_sz_loop_',
    '_sz_csr_',
    '_sz_',
    AUTO_INTERMEDIATE_PREFIX,
    MUTABLE_BLOCK_PREFIX,
)

#: Built-in names used by Solverz residual/Jacobian/Hvp wrappers, dispatchers,
#: shared assemblies, and node-function buffers.
SOLVERZ_INTERNAL_NAMES: frozenset[str] = frozenset({
    'y_', 'F_', 'F__', 'p_', 'J_', 'p__',
    'row', 'col', 'data', '_F_', 'data_', 'Hvp_', 'v_',
    'row_hvp', 'col_hvp', 'data_hvp', '_data_', '_data_hvp',
    # Shared assembly functions for kernel rows and blocks
    'inner_F_kernels', 'inner_J_kernels',
    # Node buffers, sizes, and node functions for shared intermediates
    '_H_', '_DH_', '_D2H_', '_H_size_', '_DH_size_', '_D2H_size_',
    'inner_H', 'inner_DH', 'inner_D2H',
})

#: Names assigned or received as locals inside generated kernels.
KERNEL_LOCAL_NAMES: frozenset[str] = SOLVERZ_INTERNAL_NAMES | frozenset({
    't', 'out', '_F_size_',
})

#: Module aliases and bare functions/constants emitted by the SymPy printers.
PRINTED_CALLABLE_NAMES: frozenset[str] = (
    frozenset({'np', 'sps', 'SolCF', 'numpy', 'scipy', 'math', 'builtins', 'range', 'numba'})
    | frozenset(_known_functions_numpy.values())
    | frozenset(_known_constants_numpy.values())
    | frozenset(_known_functions_math.values())
    | frozenset(_known_constants_math.values())
    | frozenset(_known_functions.values())
)

#: Names bound at module scope in generated numerical modules.
MODULE_BOUND_NAMES: frozenset[str] = frozenset({
    'np', 'sps', 'SolCF', 'njit', 'os', 'load', 'auxiliary', 'setting',
    'current_module_dir', 'row', 'col', 'row_hvp', 'col_hvp', 'data_hvp',
    'p__', 'y__', 'p', 'y', 'mdl', 'time', '_sz_coo2csc', '_F_size_',
    'F_', 'J_', 'J_data_', 'Hvp_', 'inner_F', 'inner_J', 'inner_Hvp',
    'inner_H', 'inner_DH', 'inner_D2H', 't', 'out',
    'inner_F_kernels', 'inner_J_kernels',
})

#: FDAE previous-stage argument names ``y_0, y_1, ...``
FDAE_STAGE_RE = re.compile(r'^y_\d+$')

#: Generated dispatcher / kernel function names ``inner_F0``, ``inner_J1``, etc.
KERNEL_LIKE_RE = re.compile(r'inner_(F|J|Hvp|H|DH|D2H)\d*')


def find_reserved_prefix(name: str) -> str | None:
    """Return the first reserved prefix matching ``name``, or ``None``."""
    for prefix in SOLVERZ_INTERNAL_PREFIXES:
        if name.startswith(prefix):
            return prefix
    return None


def check_symbol_name(name: str) -> None:
    """Reject user symbol names that collide with Solverz built-ins or prefixes."""
    if name in SOLVERZ_INTERNAL_NAMES:
        raise ValueError(
            f"Solverz built-in name {name}, cannot be used as variable name."
        )
    prefix = find_reserved_prefix(name)
    if prefix is not None:
        raise ValueError(
            f"Symbol name {name!r} starts with Solverz-reserved "
            f"internal prefix {prefix!r}. This prefix is reserved for "
            f"code-generator helper names and cannot be used for user "
            f"variables or parameters."
        )
