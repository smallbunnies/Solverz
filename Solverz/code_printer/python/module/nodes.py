"""The intermediates of a module, computed once per call in node functions.

The module backend prints one kernel per residual row and per Jacobian
block, each a function of its own. Without this module every kernel prints
the definitions of the intermediates it reads ahead of its ``return``, so a
definition that ``k`` kernels read is printed, compiled and evaluated ``k``
times; the three-layer data-centre model printed 290 kB of Jacobian kernels
for 46 kB of distinct text, the rest being copies.

Here the nodes are computed in node functions, one per level, into buffers
with static addresses, the way ``inner_F`` fills ``_F_`` and ``inner_J``
fills ``_data_``:

- ``inner_H(_H_, ...)`` computes every node the residual reads;
- ``inner_DH(_DH_, _H_, ...)`` computes the nodes the Jacobian reads and the
  residual does not, which are its derivative nodes, reading the nodes of
  the residual from ``_H_``;
- ``inner_D2H(_D2H_, _H_, _DH_, ...)`` does the same for the Hessian-vector
  product.

A kernel that reads a node receives it as a slice of the buffer and keeps
only its own expression. The subtrees that two or more kernels of a
dispatcher repeat are computed once per call as well, in the dispatcher
ahead of the kernels, as the temporaries ``_sz_shared_<n>`` of
``shared_cse_statements``; a subtree one kernel repeats stays that kernel's
own ``_sz_cse_<n>``. The definitions go through ``print_definitions`` and
the kernel expressions through the same cse exactly as the inline backend
prints them, so the text of every statement is the same in the two
backends and their values agree to the bit.

The address of a node is its place in the dependency order, and its length
is that of its value at the initial point, evaluated here the way
``FormJac`` evaluates the Jacobian blocks.
"""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np
from sympy import Basic, Expr, Symbol, lambdify as splambdify, pycode, symbols
from sympy.codegen.ast import Assignment, FunctionDefinition, FunctionPrototype, Return, real

from Solverz.code_printer.python.cse import shared_cse_statements
from Solverz.code_printer.python.module.chunker import get_chunk_limits, split_by_budget
from Solverz.code_printer.python.utilities import FunctionCall, print_definitions, with_docstring
from Solverz.equation.eqn import LoopEqn
from Solverz.equation.kernel_eqn import KernelEqn
from Solverz.num_api.module_parser import modules
from Solverz.sym_algebra.functions import zeros
from Solverz.sym_algebra.intermediate import (Intermediate, all_intermediates, definitions_of,
                                              direct_children, intermediate_statements, symbol_names)
from Solverz.sym_algebra.symbols import (IdxAliasVar, IdxPara, IdxVar, Para, iAliasVar, iVar, idx)

#: the three levels: the buffer, the module-level constant that holds its
#: length, the function that fills it, and its docstring
LEVELS = (('_H_', '_H_size_', 'inner_H', 'the intermediates the residual reads'),
          ('_DH_', '_DH_size_', 'inner_DH',
           'the intermediates the Jacobian reads and the residual does not'),
          ('_D2H_', '_D2H_size_', 'inner_D2H',
           'the intermediates the Hessian-vector product reads and the Jacobian does not'))


def _kernel_symbols(exprs) -> Dict[str, Symbol]:
    """The variables and parameters the expressions read, keyed by the name
    a kernel receives them under, as ``Eqn.obtain_symbols`` keys them: an
    indexed symbol by its base name, with the symbols of its index. Unlike
    ``symbol_names`` this returns the symbols, for ``lambdify``, and leaves
    out the plain symbols that stand for reduced intermediates."""
    temp = {}
    for e in exprs:
        if not isinstance(e, Basic):
            continue
        for s in e.free_symbols:
            if isinstance(s, (iVar, Para, idx, iAliasVar)):
                temp[s.name] = s
            elif isinstance(s, (IdxVar, IdxPara, IdxAliasVar)):
                temp[s.name0] = s.symbol0
                temp.update(s.SymInIndex)
    return {k: temp[k] for k in sorted(temp)}


def _aliases(exprs) -> List[Symbol]:
    """The plain symbols of the expressions, which are the names of the
    intermediates they read once reduced, in name order."""
    names = {s for e in exprs if isinstance(e, Basic) for s in e.free_symbols if type(s) is Symbol}
    return sorted(names, key=lambda s: s.name)


def node_sizes(eqs, y, nodes: Sequence[Intermediate]) -> Dict[str, int]:
    """The length of the value of every node at ``y`` and ``t = 0``, the
    point at which ``FormJac`` sizes the Jacobian blocks. The definitions
    are evaluated once, in dependency order, in one lambdified function."""
    if not nodes:
        return {}
    stmts, values_of = intermediate_statements(list(nodes))
    syms = _kernel_symbols([st.rhs for st in stmts])
    args = eqs.obtain_args(syms, y, 0)
    pairs = [(st.lhs, st.rhs) for st in stmts]
    f = splambdify(list(syms.values()), list(values_of), modules, cse=lambda e: (pairs, e))
    # only the lengths are read, so a definition that is singular at the
    # initial point, a division by a state that starts at zero, is no error
    with np.errstate(all='ignore'):
        values = f(*args)
    return {node.name: int(np.asarray(v).size) for node, v in zip(nodes, values)}


class NodeTable:
    """The nodes of one buffer, name to slice, in dependency order, with the
    statements of the node function that fills it, the tables it reads, and
    the variables and parameters its definitions read."""

    def __init__(self, level: int, nodes: Sequence[Intermediate], sizes: Dict[str, int],
                 upstream: Sequence['NodeTable'] = (), allow_chunking: bool = False):
        self.buffer, self.size_name, self.func, self.doc = LEVELS[level]
        self.nodes = list(nodes)
        self.slices: Dict[str, slice] = {}
        start = 0
        for node in self.nodes:
            n = int(sizes[node.name])
            self.slices[node.name] = slice(start, start + n)
            start += n
        self.size = start
        # the definitions of these nodes only, each with its children
        # reduced to their names; the ones of an upstream table are read
        self.stmts = definitions_of(self.nodes)
        rhs = [st.rhs for st in self.stmts]
        self.args = list(_kernel_symbols(rhs))
        read = {s.name for s in _aliases(rhs)} - set(self.slices)
        self.upstream = [u for u in upstream if any(name in u for name in read)]
        self.reads = {u.buffer: [name for name in u.slices if name in read] for u in self.upstream}
        missing = read - {name for u in self.upstream for name in u.slices}
        if missing:
            raise RuntimeError(f"{self.func} reads {sorted(missing)}, which no node function computes")
        self.is_chunked = False
        if allow_chunking and len(self.stmts) > 1:
            lim_items, lim_chars = get_chunk_limits()
            if len(self.stmts) > lim_items:
                self.is_chunked = True
            else:
                est = 0
                for st in self.stmts:
                    est += len(str(st.rhs)) + len(str(st.lhs)) + 20
                    if est > lim_chars:
                        self.is_chunked = True
                        break

    def __contains__(self, name) -> bool:
        return name in self.slices

    def __bool__(self) -> bool:
        return bool(self.nodes)

    def __len__(self) -> int:
        return len(self.nodes)

    @property
    def symbol(self):
        return symbols(self.buffer, real=True)

    def ref(self, name: str):
        """``<buffer>[a:b]``, the slice of the node ``name``."""
        return iVar(self.buffer, internal_use=True)[self.slices[name]]

    def call(self):
        """The statement that fills the buffer, for the dispatcher."""
        return FunctionCall(self.func, [self.symbol] + [u.symbol for u in self.upstream]
                            + [symbols(n, real=True) for n in self.args])

    def code(self, cse=True) -> str:
        """The node function: the nodes it reads unpacked from the upstream
        buffers, then each definition, through ``print_definitions`` like
        any statement, followed by its store into the buffer."""
        fp = FunctionPrototype(real, self.func,
                               [self.symbol] + [u.symbol for u in self.upstream]
                               + [symbols(n, real=True) for n in self.args])
        body = []
        for u in self.upstream:
            for name in self.reads[u.buffer]:
                body.append(Assignment(Symbol(name, real=True), u.ref(name)))
        for st in self.stmts:
            body.extend(print_definitions([st], cse))
            body.append(Assignment(self.ref(str(st.lhs)), st.lhs))
        body.append(Return(self.symbol))
        fd = FunctionDefinition.from_FunctionPrototype(fp, body)
        return with_docstring(pycode(fd, fully_qualified_modules=False), self.doc)


    def code_and_chunks(self, cse=True) -> Tuple[str, List[str]]:
        """Return ``(dispatcher_code, chunk_codes)``. When ``self.is_chunked``
        is False, returns ``(self.code(cse), [])``. When True, splits the node
        definitions into budget-bounded ``@njit`` chunks called sequentially by
        a plain-Python dispatcher with the same signature as ``self.func``."""
        if not self.is_chunked:
            return self.code(cse), []

        lim_items, lim_chars = get_chunk_limits()
        chunks = split_by_budget(
            self.stmts, lim_items, lim_chars,
            len_fn=lambda st: len(str(st.rhs)) + len(str(st.lhs)) + 20,
        )
        disp_body = []
        chunk_codes: List[str] = []
        for ci, stmts_chunk in enumerate(chunks):
            ch_name = f'_sz_{self.func}_chunk_{ci}'
            assigned_here = {str(st.lhs) for st in stmts_chunk}
            ch_rhs = [st.rhs for st in stmts_chunk]
            ch_args = list(_kernel_symbols(ch_rhs))
            ch_aliases = {s.name for s in _aliases(ch_rhs)} - assigned_here
            ch_upstreams = [u for u in self.upstream if any(nm in u for nm in ch_aliases)]
            ch_self_reads = [nm for nm in self.slices if nm in ch_aliases]

            ch_proto_args = ([self.symbol]
                             + [u.symbol for u in ch_upstreams]
                             + [symbols(n, real=True) for n in ch_args])
            ch_body = []
            for u in ch_upstreams:
                for nm in u.slices:
                    if nm in ch_aliases:
                        ch_body.append(Assignment(Symbol(nm, real=True), u.ref(nm)))
            for nm in ch_self_reads:
                ch_body.append(Assignment(Symbol(nm, real=True), self.ref(nm)))
            for st in stmts_chunk:
                ch_body.extend(print_definitions([st], cse))
                ch_body.append(Assignment(self.ref(str(st.lhs)), st.lhs))
            ch_body.append(Return(self.symbol))
            ch_fp = FunctionPrototype(real, ch_name, ch_proto_args)
            ch_fd = FunctionDefinition.from_FunctionPrototype(ch_fp, ch_body)
            chunk_codes.append(with_docstring(
                pycode(ch_fd, fully_qualified_modules=False),
                f'{self.doc} (chunk {ci})',
            ))
            disp_body.append(FunctionCall(ch_name, ch_proto_args))

        disp_body.append(Return(self.symbol))
        disp_fp = FunctionPrototype(real, self.func,
                                    [self.symbol] + [u.symbol for u in self.upstream]
                                    + [symbols(n, real=True) for n in self.args])
        disp_fd = FunctionDefinition.from_FunctionPrototype(disp_fp, disp_body)
        return with_docstring(pycode(disp_fd, fully_qualified_modules=False), self.doc), chunk_codes


def _exceeds_chunk_budget(reduced: Dict) -> bool:
    if len(reduced) <= 1:
        return False
    lim_items, lim_chars = get_chunk_limits()
    if len(reduced) > lim_items:
        return True
    est = 0
    for expr in reduced.values():
        est += len(str(expr)) + 30
        if est > lim_chars:
            return True
    return False


class SharedNodes:
    """The node tables of a module, the kernel expressions with their nodes
    reduced to names, and the temporaries the kernels of each dispatcher
    share.

    ``H`` holds the closure of the residual, ``DH`` what the Jacobian adds,
    ``D2H`` what the Hessian-vector product adds; each may be empty.
    ``f_tables``, ``j_tables`` and ``hvp_tables`` list the buffers each
    wrapper allocates and each dispatcher fills and hands to its kernels.
    ``reduced_F``, ``reduced_J`` and ``reduced_Hvp`` hold the kernel
    expressions by row or block, ``locals_*`` the temporaries of each kernel
    and ``shared_*`` the temporaries the dispatcher computes for all of
    them; with ``cse`` off there are none of either.

    A dispatcher that reads any node of a level fills the whole level: the
    Jacobian of a model whose residual holds many nodes and whose Jacobian
    reads one of them evaluates them all at every call. That is the price
    of one node function per level, paid once per call; a per-dispatcher
    subset would remove it, at the cost of a second copy of the text.
    """

    def __init__(self, eqs, y, hvp=None, cse=True, allow_chunking: bool = False):
        self.cse = cse
        EQNs = eqs.EQNs
        # a kernel row holds no expression, see ``kernel_eqn.py``
        plain = [n for n, e in EQNs.items()
                 if not isinstance(e, (LoopEqn, KernelEqn)) and not e.mixed_matrix_vector]
        F_exprs = [EQNs[n].RHS for n in plain]
        reserved = set().union(*[set(EQNs[n].SYMBOLS) for n in plain]) if plain else set()
        _, reduced = intermediate_statements(F_exprs, reserved=reserved)
        self.reduced_F: Dict[str, Expr] = dict(zip(plain, reduced))
        H_nodes = all_intermediates(F_exprs)

        self.reduced_J, J_nodes = self._reduce_blocks(eqs.jac)
        self.reduced_Hvp, Hvp_nodes = self._reduce_blocks(hvp) if hvp is not None else ({}, [])

        in_H = {n.name for n in H_nodes}
        DH_nodes = [n for n in J_nodes if n.name not in in_H]
        in_DH = {n.name for n in DH_nodes}
        D2H_nodes = [n for n in Hvp_nodes if n.name not in in_H and n.name not in in_DH]

        sizes = node_sizes(eqs, y, H_nodes + DH_nodes + D2H_nodes)
        self.H = NodeTable(0, H_nodes, sizes, allow_chunking=allow_chunking)
        self.DH = NodeTable(1, DH_nodes, sizes, upstream=[self.H], allow_chunking=allow_chunking)
        self.D2H = NodeTable(2, D2H_nodes, sizes, upstream=[self.H, self.DH], allow_chunking=allow_chunking)
        self.tables = [t for t in (self.H, self.DH, self.D2H) if t]

        self.f_tables = [self.H] if self.H else []
        self.j_tables = self._used((self.H, self.DH), J_nodes)
        self.hvp_tables = self._used((self.H, self.DH, self.D2H), Hvp_nodes)

        # Skip global O(N^2) shared_cse_statements when chunking will perform
        # O(N) chunk-scoped CSE inside each emitted chunk.
        skip_f = allow_chunking and (_exceeds_chunk_budget(self.reduced_F)
                                     or any(t.is_chunked for t in self.f_tables))
        skip_j = allow_chunking and (_exceeds_chunk_budget(self.reduced_J)
                                     or any(t.is_chunked for t in self.j_tables))
        skip_hvp = allow_chunking and (_exceeds_chunk_budget(self.reduced_Hvp)
                                       or any(t.is_chunked for t in self.hvp_tables))
        self.shared_F, self.locals_F, self.reduced_F = (
            ([], {k: [] for k in self.reduced_F}, dict(self.reduced_F))
            if skip_f else self._share(self.reduced_F)
        )
        self.shared_J, self.locals_J, self.reduced_J = (
            ([], {k: [] for k in self.reduced_J}, dict(self.reduced_J))
            if skip_j else self._share(self.reduced_J)
        )
        self.shared_Hvp, self.locals_Hvp, self.reduced_Hvp = (
            ([], {k: [] for k in self.reduced_Hvp}, dict(self.reduced_Hvp))
            if skip_hvp else self._share(self.reduced_Hvp)
        )

    def _share(self, reduced: Dict):
        """``(shared, locals, reduced)`` over the kernel expressions of one
        dispatcher, in their order, see ``shared_cse_statements``; nothing
        with ``cse`` off."""
        keys = list(reduced)
        if not self.cse or not keys:
            return [], {k: [] for k in keys}, dict(reduced)
        shared, locals_, red = shared_cse_statements([reduced[k] for k in keys])
        return shared, dict(zip(keys, locals_)), dict(zip(keys, red))

    @staticmethod
    def _reduce_blocks(jac):
        """The blocks of ``jac`` that are kernels, the vector and scalar ones
        that are not numbers, with their nodes reduced to names, keyed by
        ``(equation, variable)``, and the closure of their nodes; a matrix
        block holds none, and a numeric block is baked into the module."""
        if jac is None:
            return {}, []
        keys, exprs = [], []
        for eqn_name, row in jac.blocks_sorted.items():
            for var, jb in row.items():
                if jb.DeriType == 'matrix':
                    if direct_children(jb.SpDeriExpr):
                        raise NotImplementedError(
                            f"the matrix block d({eqn_name})/d({var.name}) holds an Intermediate, "
                            f"which the matrix printers cannot read")
                    continue
                if jb.IsDeriNumber:
                    continue
                keys.append((eqn_name, var))
                exprs.append(jb.SpDeriExpr)
        _, reduced = intermediate_statements(exprs, reserved=symbol_names(exprs))
        return dict(zip(keys, reduced)), all_intermediates(exprs)

    @staticmethod
    def _used(tables, nodes):
        """The tables a dispatcher needs: those holding a node of the closure
        of its kernels, and the tables those read, since a node function
        reads its upstream buffers whether or not the kernels do."""
        names = {n.name for n in nodes}
        chosen = [t for t in tables if t and any(name in t for name in names)]
        for t in chosen:               # a table comes after the ones it reads
            for u in t.upstream:
                if u not in chosen:
                    chosen.append(u)
        return [t for t in tables if t in chosen]

    @staticmethod
    def kernel_names(reduced, temps=()) -> List[str]:
        """The arguments of a kernel of the reduced expression: the
        variables, parameters, nodes and shared temporaries that it and its
        own temporaries ``temps`` read, in name order; the temporaries
        themselves are its locals."""
        own = {str(t.lhs) for t in temps}
        return sorted(symbol_names([reduced] + [t.rhs for t in temps]) - own)

    def ref(self, name: str, tables: Sequence[NodeTable]):
        """What the dispatcher passes for ``name``: the slice of the buffer
        that holds the node, or the symbol of a variable or parameter."""
        for t in tables:
            if name in t:
                return t.ref(name)
        if any(name in t for t in self.tables):
            raise RuntimeError(f"the node {name!r} is read by a kernel of a dispatcher that does not "
                               f"receive its buffer")
        return symbols(name, real=True)

    def prelude(self, level: str) -> list:
        """The statements at the head of the dispatcher of ``level``, ``'F'``,
        ``'J'`` or ``'Hvp'``: the calls that fill its buffers, in the order
        of the levels, since a level reads the ones below it; then the nodes
        the shared temporaries read, unpacked from the buffers under their
        names, so that the temporaries print as in the inline backend; then
        the shared temporaries."""
        tables = {'F': self.f_tables, 'J': self.j_tables, 'Hvp': self.hvp_tables}[level]
        shared = {'F': self.shared_F, 'J': self.shared_J, 'Hvp': self.shared_Hvp}[level]
        # the nodes the shared temporaries read: the plain symbols of their
        # definitions that some table holds (the others are variables,
        # parameters and earlier temporaries)
        read = {s.name for st in shared for s in st.rhs.free_symbols
                if type(s) is Symbol and any(s.name in t for t in self.tables)}
        missing = sorted(name for name in read if not any(name in t for t in tables))
        if missing:
            raise RuntimeError(f"the shared temporaries of inner_{level} read the node(s) {missing}, "
                               f"whose buffer the dispatcher does not receive")
        stmts = [t.call() for t in tables]
        for t in tables:
            for name in t.slices:
                if name in read:
                    stmts.append(Assignment(Symbol(name, real=True), t.ref(name)))
        stmts.extend(shared)
        return stmts

    @staticmethod
    def allocations(tables: Sequence[NodeTable]) -> list:
        """``<buffer> = zeros(<size>)`` for every buffer of a wrapper."""
        return [Assignment(iVar(t.buffer, internal_use=True), zeros(Symbol(t.size_name)))
                for t in tables]

    @staticmethod
    def buffer_symbols(tables: Sequence[NodeTable]) -> list:
        return [t.symbol for t in tables]
