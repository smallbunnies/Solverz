"""Compatibility facade for the Python module code printer.

The implementation has been decomposed into four focused modules:

- :mod:`~Solverz.code_printer.python.module.matmul_classifier` —
  ``Mat_Mul`` placeholder classification, L1/L2 fallback warning diagnostics,
  and ``MutableMatJacDataModule``.
- :mod:`~Solverz.code_printer.python.module.wrappers` —
  top-level ``F_``, ``J_``, ``J_data_``, and ``Hvp_`` wrapper printers.
- :mod:`~Solverz.code_printer.python.module.dispatchers` —
  ``inner_F``, ``inner_J``, ``inner_Hvp``, and leaf/chunk kernel printers.
- :mod:`~Solverz.code_printer.python.module.chunker` —
  budget-chunked ``@njit`` partitioning helpers.

All historically imported symbols are re-exported here so callers and tests
importing from ``module_printer`` continue to work unchanged.
"""
from Solverz.code_printer.python.module.chunker import (
    CHUNK_MAX_CHARS,
    CHUNK_MAX_ITEMS,
    build_var_slice_map,
    emit_chunk_function,
    emit_shared_prepass_functions,
    get_chunk_limits,
    should_chunk,
    split_by_budget,
)
from Solverz.code_printer.python.module.dispatchers import (
    _print_hoisted_vectors,
    collect_fast_spm_info,
    extract_precompute_info_only,
    print_chunked_F,
    print_eqn_assignment_with_precompute,
    print_inner_F,
    print_inner_Hvp,
    print_inner_J,
    print_sub_inner_F,
)
from Solverz.code_printer.python.module.matmul_classifier import (
    MutableMatJacDataModule,
    _classify_l1_fallback_reason,
    _classify_l2_fallback_reason,
    _classify_matmul_placeholders,
    _emit_l1_fallback_warnings,
    _emit_l2_fallback_warnings,
    _format_fallback_warning,
    _is_matrix_factor,
    _user_stacklevel,
)
from Solverz.code_printer.python.module.wrappers import (
    print_F,
    print_Hvp,
    print_J,
    print_J_data,
)
from Solverz.code_printer.python.utilities import with_docstring as _with_docstring

__all__ = [
    "CHUNK_MAX_CHARS",
    "CHUNK_MAX_ITEMS",
    "MutableMatJacDataModule",
    "_classify_l1_fallback_reason",
    "_classify_l2_fallback_reason",
    "_classify_matmul_placeholders",
    "_emit_l1_fallback_warnings",
    "_emit_l2_fallback_warnings",
    "_format_fallback_warning",
    "_is_matrix_factor",
    "_print_hoisted_vectors",
    "_user_stacklevel",
    "_with_docstring",
    "build_var_slice_map",
    "collect_fast_spm_info",
    "emit_chunk_function",
    "emit_shared_prepass_functions",
    "extract_precompute_info_only",
    "get_chunk_limits",
    "print_F",
    "print_Hvp",
    "print_J",
    "print_J_data",
    "print_chunked_F",
    "print_eqn_assignment_with_precompute",
    "print_inner_F",
    "print_inner_Hvp",
    "print_inner_J",
    "print_sub_inner_F",
    "should_chunk",
    "split_by_budget",
]
