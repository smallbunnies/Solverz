"""Budget-chunked code generation for Solverz modules.

LLVM optimization passes inside Numba scale superlinearly (roughly O(N^2))
when a single ``@njit`` dispatcher links hundreds of scalar sub-functions or
receives hundreds of distinct variable arguments. When a model's symbolic row
count, Jacobian block count, or intermediate node count exceeds the per-chunk
budget, this module partitions the items into independent ``@njit(cache=True)``
chunks bounded by both item count (default 64) and source character count
(default 3,500):

- Each chunk takes the flat state vector ``y_`` (and ``y_0, ...`` for FDAE) and
  unpacks only the slices its own equations/blocks read, eliminating giant
  argument lists and per-call Python view unpacking.
- Each chunk performs chunk-scoped CSE (keeping SymPy CSE O(N) instead of
  O(N^2)) and writes directly into ``_F_[lo:hi]`` or ``_data_[lo:hi]`` inline
  (no per-row ``inner_Fi`` call fan-out).
- The outer dispatcher (``inner_F``, ``inner_J``, ``inner_H``, ...) stays a
  plain Python function calling each ``@njit(cache=True)`` chunk sequentially
  so Numba compiles every chunk as an independent LLVM module in O(1) time.
"""
from __future__ import annotations

import os
from typing import Callable, Dict, List, Sequence, Tuple

from sympy import Basic, Function, Integer, Symbol, pycode, symbols
from sympy.codegen.ast import Assignment, FunctionDefinition, FunctionPrototype, Return, real

from Solverz.code_printer.python.cse import cse_statements, shared_cse_statements
from Solverz.code_printer.python.utilities import print_definitions, with_docstring
from Solverz.sym_algebra.functions import Ones
from Solverz.sym_algebra.intermediate import intermediate_statements, symbol_names
from Solverz.sym_algebra.symbols import iVar
from Solverz.utilities.address import Address

_SCALAR_SAFE_FUNC_NAMES = frozenset({
    'sin', 'cos', 'tan', 'asin', 'acos', 'atan', 'atan2',
    'sinh', 'cosh', 'tanh', 'exp', 'log', 'ln', 'sqrt',
    'Abs', 'Sign', 'sign', 'Heaviside', 'heaviside',
    'Saturation', 'In', 'Min', 'Max', 'Pow',
})

_ONES_1 = Ones(1)


def _is_ones_1(fn) -> bool:
    return fn.func.__name__ == 'Ones' and len(fn.args) == 1 and fn.args[0] == 1


def _expr_is_scalar_safe(expr, allow_ones_1: bool = False) -> bool:
    if not isinstance(expr, Basic):
        return True
    for fn in expr.atoms(Function):
        if fn.func.__name__ in _SCALAR_SAFE_FUNC_NAMES:
            continue
        if allow_ones_1 and _is_ones_1(fn):
            continue
        return False
    return True


def _indexed_base_names(exprs) -> set:
    indexed = set()
    for e in exprs:
        if not isinstance(e, Basic):
            continue
        for s in e.free_symbols:
            if hasattr(s, 'name0'):
                indexed.add(s.name0)
    return indexed

__all__ = [
    "CHUNK_MAX_ITEMS",
    "CHUNK_MAX_CHARS",
    "get_chunk_limits",
    "split_by_budget",
    "should_chunk",
    "build_var_slice_map",
    "emit_chunk_function",
]

CHUNK_MAX_ITEMS = 64
CHUNK_MAX_CHARS = 8000


def get_chunk_limits(max_items: int | None = None, max_chars: int | None = None) -> Tuple[int, int]:
    """Resolve effective ``(max_items, max_chars)`` chunk limits, honoring
    ``SOLVERZ_CHUNK_MAX_ITEMS`` / ``SOLVERZ_CHUNK_MAX_CHARS`` overrides."""
    if max_items is None:
        raw = os.environ.get('SOLVERZ_CHUNK_MAX_ITEMS')
        max_items = int(raw) if raw is not None and raw.strip() else CHUNK_MAX_ITEMS
    if max_chars is None:
        raw = os.environ.get('SOLVERZ_CHUNK_MAX_CHARS')
        max_chars = int(raw) if raw is not None and raw.strip() else CHUNK_MAX_CHARS
    return max(1, int(max_items)), max(1, int(max_chars))


def split_by_budget(items: Sequence, max_count: int, max_chars: int, len_fn: Callable) -> List[List]:
    """Partition ``items`` into contiguous chunks bounded by both item count
    and estimated source character length."""
    chunks: List[List] = []
    cur: List = []
    cur_chars = 0
    for item in items:
        sz = int(len_fn(item))
        if cur and (len(cur) >= max_count or cur_chars + sz > max_chars):
            chunks.append(cur)
            cur = []
            cur_chars = 0
        cur.append(item)
        cur_chars += sz
    if cur:
        chunks.append(cur)
    return chunks


def should_chunk(n_items: int, total_chars: int,
                 max_items: int | None = None, max_chars: int | None = None) -> bool:
    """Whether a collection of ``n_items`` symbolic rows/blocks/nodes should
    be emitted via budget-bounded ``@njit`` chunks."""
    lim_items, lim_chars = get_chunk_limits(max_items, max_chars)
    return n_items > 1 and (n_items > lim_items or total_chars > lim_chars)


def build_var_slice_map(var_addr: Address, nstep: int = 0) -> Dict[str, Tuple[str, slice]]:
    """Map every variable (and FDAE alias ``<v>_tag_<k>``) name to
    ``(vector_arg_name, slice)`` so chunks unpack only the slices they read."""
    mapping: Dict[str, Tuple[str, slice]] = {}
    for var_name in var_addr.v.keys():
        sl = var_addr[var_name]
        mapping[var_name] = ('y_', sl)
    for k in range(nstep):
        vec_name = f'y_{k}'
        for var_name in var_addr.v.keys():
            sl = var_addr[var_name]
            mapping[f'{var_name}_tag_{k}'] = (vec_name, sl)
    return mapping


def emit_chunk_function(
    fn_name: str,
    target_name: str,
    chunk_items: Sequence[Tuple[slice, object, bool]],
    var_slices: Dict[str, Tuple[str, slice]],
    tables=(),
    cse: bool = True,
    shared_intermediates: bool = True,
    doc: str = '',
    scalar_params: set | None = None,
) -> Tuple[str, List[str], set]:
    """Emit one self-contained chunk function writing into ``target_name``.

    Parameters
    ----------
    fn_name : str
        Name of the generated chunk function, e.g. ``'_sz_F_chunk_0'``.
    target_name : str
        Output array argument name (``'_F_'`` or ``'_data_'``).
    chunk_items : sequence of (slice, expr, is_plain)
        Each entry is ``(addr_slice, expr, is_plain)`` where ``is_plain`` is
        True when ``expr`` can participate in chunk-scoped CSE (no matrix node
        or ``Mat_Mul`` placeholders).
    var_slices : dict[str, (vec_name, slice)]
        From :func:`build_var_slice_map`.
    tables : sequence of NodeTable
        Upstream node tables (``_H_``, ``_DH_``) available for slice unpack.
    cse : bool
        Whether to run chunk-scoped CSE.
    shared_intermediates : bool
        When False, any ``Intermediate`` definitions read by the chunk are
        emitted at the top of the chunk.
    scalar_params : set[str] or None
        Names of plain length-1 static parameters that can safely be passed as
        Python/NumPy float scalars instead of 1-element arrays.

    Returns
    -------
    code : str
        Printed Python function source (without ``@njit`` decorator).
    call_arg_names : list[str]
        Ordered argument names the caller passes to ``fn_name``.
    scalar_arg_names : set[str]
        Subset of ``call_arg_names`` that expect scalar values (extracted via
        ``SolCF.as_scalar`` in the plain-Python dispatcher).
    """
    target_sym = iVar(target_name, internal_use=True)
    exprs = [e for _, e, _ in chunk_items]

    # Reduce intermediates locally when shared node tables are off
    def_stmts = []
    if not shared_intermediates:
        reserved = symbol_names(exprs)
        def_stmts, exprs = intermediate_statements(exprs, reserved=reserved)

    node_lookup = {}
    for t in tables:
        for nm in t.slices:
            node_lookup[nm] = t

    # Determine which symbols MUST stay 1-D arrays (indexed, vector length > 1,
    # non-scalar param, or appearing inside an array-only function).
    all_raw = [st.rhs for st in def_stmts] + list(exprs)
    indexed_names = _indexed_base_names(all_raw)
    array_required = set(indexed_names)
    for e in all_raw:
        if not _expr_is_scalar_safe(e, allow_ones_1=True):
            array_required.update(symbol_names([e]))

    # Identify scalar-only target items (length-1 output, scalar-safe ops,
    # no vector/indexed/array-required operands): strip redundant ``* Ones(1)``
    # broadcast and emit direct scalar store ``target[i] = ...``.
    def _sym_is_scalar(nm: str) -> bool:
        if nm in array_required:
            return False
        if nm in var_slices:
            _, sl = var_slices[nm]
            return (sl.stop - sl.start) == 1
        if nm in node_lookup:
            sl = node_lookup[nm].slices[nm]
            return (sl.stop - sl.start) == 1
        if scalar_params is not None and nm in scalar_params:
            return True
        return False

    local_def_names = {str(st.lhs) for st in def_stmts}
    def_all_scalar = (
        all(_expr_is_scalar_safe(st.rhs, allow_ones_1=False) for st in def_stmts)
        and all(_sym_is_scalar(nm) for nm in (symbol_names([st.rhs for st in def_stmts]) - local_def_names))
    ) if def_stmts else True

    scalar_target_flags: List[bool] = []
    cleaned_exprs = []
    for (addr_slice, _, is_plain), e in zip(chunk_items, exprs):
        is_len1 = (addr_slice.stop - addr_slice.start) == 1
        e_syms = symbol_names([e])
        all_syms_scalar = all(
            (nm in local_def_names and def_all_scalar) or _sym_is_scalar(nm)
            for nm in e_syms
        )
        if is_len1 and is_plain and all_syms_scalar and _expr_is_scalar_safe(e, allow_ones_1=True):
            if isinstance(e, Basic) and e.has(_ONES_1):
                e = e.xreplace({_ONES_1: Integer(1)})
            scalar_target_flags.append(True)
        else:
            scalar_target_flags.append(False)
        cleaned_exprs.append(e)
    exprs = cleaned_exprs

    # Chunk-scoped CSE across all plain items in this chunk
    shared_stmts: List[Assignment] = []
    local_stmts_list: List[List[Assignment]] = [[] for _ in exprs]
    reduced_exprs = list(exprs)
    if cse and exprs:
        plain_idx = [i for i, (_, _, is_plain) in enumerate(chunk_items) if is_plain]
        if len(plain_idx) >= 2:
            sh, locs, reds = shared_cse_statements([exprs[i] for i in plain_idx])
            shared_stmts = list(sh)
            for idx_pos, orig_i in enumerate(plain_idx):
                local_stmts_list[orig_i] = list(locs[idx_pos])
                reduced_exprs[orig_i] = reds[idx_pos]
        elif len(plain_idx) == 1:
            i0 = plain_idx[0]
            locs0, red0 = cse_statements(exprs[i0])
            local_stmts_list[i0] = list(locs0)
            reduced_exprs[i0] = red0
        # Non-plain (e.g. Mat_Mul placeholder) expressions still get per-expr CSE
        for i, (_, _, is_plain) in enumerate(chunk_items):
            if not is_plain:
                locs_i, red_i = cse_statements(exprs[i])
                local_stmts_list[i] = list(locs_i)
                reduced_exprs[i] = red_i

    # Collect all external symbol names read by definitions, shared temps,
    # local temps, and reduced expressions (excluding locally assigned temps).
    local_assigned = {str(st.lhs) for st in def_stmts}
    local_assigned.update(str(st.lhs) for st in shared_stmts)
    for locs in local_stmts_list:
        local_assigned.update(str(st.lhs) for st in locs)

    all_rhs = ([st.rhs for st in def_stmts]
               + [st.rhs for st in shared_stmts]
               + [st.rhs for locs in local_stmts_list for st in locs]
               + list(reduced_exprs))
    needed_names = sorted(symbol_names(all_rhs) - local_assigned)

    used_vecs: List[str] = []
    used_vecs_set = set()
    var_unpack_stmts: List[Assignment] = []

    used_buffers: List[str] = []
    used_buffers_set = set()
    node_unpack_stmts: List[Assignment] = []
    extra_param_names: List[str] = []
    scalar_arg_names: set = set()

    for nm in needed_names:
        if nm in var_slices:
            vec_name, sl = var_slices[nm]
            if vec_name not in used_vecs_set:
                used_vecs_set.add(vec_name)
                used_vecs.append(vec_name)
            if (sl.stop - sl.start) == 1 and nm not in array_required:
                var_unpack_stmts.append(
                    Assignment(iVar(nm), iVar(vec_name, internal_use=True)[sl.start])
                )
            else:
                var_unpack_stmts.append(
                    Assignment(iVar(nm), iVar(vec_name, internal_use=True)[sl])
                )
        elif nm in node_lookup:
            tbl = node_lookup[nm]
            if tbl.buffer not in used_buffers_set:
                used_buffers_set.add(tbl.buffer)
                used_buffers.append(tbl.buffer)
            sl = tbl.slices[nm]
            if (sl.stop - sl.start) == 1 and nm not in array_required:
                node_unpack_stmts.append(
                    Assignment(Symbol(nm, real=True), iVar(tbl.buffer, internal_use=True)[sl.start])
                )
            else:
                node_unpack_stmts.append(
                    Assignment(Symbol(nm, real=True), tbl.ref(nm))
                )
        else:
            extra_param_names.append(nm)
            if scalar_params is not None and nm in scalar_params and nm not in array_required:
                scalar_arg_names.add(nm)

    # Keep canonical order for state vectors: y_, y_0, y_1, ...
    used_vecs.sort(key=lambda v: (-1 if v == 'y_' else int(v.split('_', 1)[1])))
    # Keep canonical level order for node buffers
    table_order = {t.buffer: i for i, t in enumerate(tables)}
    used_buffers.sort(key=lambda b: table_order[b])

    call_arg_names = [target_name] + used_vecs + used_buffers + extra_param_names
    proto_syms = [symbols(nm, real=True) for nm in call_arg_names]

    body: List = []
    body.extend(var_unpack_stmts)
    body.extend(node_unpack_stmts)
    if def_stmts:
        body.extend(print_definitions(def_stmts, cse))
    body.extend(shared_stmts)
    for (addr_slice, _, _), is_sc, locs, red in zip(
        chunk_items, scalar_target_flags, local_stmts_list, reduced_exprs
    ):
        body.extend(locs)
        if is_sc:
            body.append(Assignment(target_sym[addr_slice.start], red))
        else:
            body.append(Assignment(target_sym[addr_slice], red))
    body.append(Return(target_sym))

    fp = FunctionPrototype(real, fn_name, proto_syms)
    fd = FunctionDefinition.from_FunctionPrototype(fp, body)
    src = pycode(fd, fully_qualified_modules=False)
    return with_docstring(src, doc), call_arg_names, scalar_arg_names
