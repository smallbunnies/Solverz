"""LoopEqn Jacobian pipeline facade.

Re-exports the canonicalizer (:mod:`loop_jac_canon`), Phase J1/J2 symbolic
classifier (:mod:`loop_jac_classify`), and Phase J3 sparsity analyzer & kernel
generator (:mod:`loop_jac_kernel`) so all existing ``Solverz.equation.loop_jac``
imports remain unchanged.
"""
from __future__ import annotations

from Solverz.equation.loop_jac_canon import (  # noqa: F401
    UnsoundLoopJacobianError,
    _canonicalize_sum,
    _index_matches,
    _name_of,
    _references_index,
    canonical_problems,
    canonicalize_kronecker,
    check_canonical_invariants,
)
from Solverz.equation.loop_jac_classify import (  # noqa: F401
    _MAX_INDEX_MAP_DEPTH,
    _classify_and_translate_term,
    _emit_constant_plus_scalars,
    _indirect_kd_is_identity,
    _resolve_row_gather,
    _split_param_var_indexed,
    _sum_to_matmul,
    _touches_idx,
    _translate_index_scalar_to_vec,
    _translate_indexed_param,
    _translate_kronecker_delta,
    _try_kd_outer_scalars,
    _try_outer_scalar_times_sum_kd,
    _try_sum_kd_collapse,
    loop_jac_to_solverz_expr,
    resolve_outer_index_values,
)
from Solverz.equation.loop_jac_kernel import (  # noqa: F401
    _csr_row_entries,
    _eval_index_code,
    _probe_kron_entries,
    build_loop_jac_kernel_source,
    compute_loop_jac_sparsity,
    csr_point_positions,
)
