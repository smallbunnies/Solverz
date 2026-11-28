"""Rows and Jacobian blocks evaluated by kernels compiled ahead of the model.

A symbolic ``Eqn`` is differentiated, printed and compiled with every model
it takes part in. A :class:`KernelEqn` is a row whose right-hand side is a
kernel, a function ``kernel(*values) -> ndarray`` that already exists,
compiled or not, and whose dependencies, the variables and parameters the
kernel takes, in the order it takes them, are declared rather than derived
from an expression. Its Jacobian is declared as well: each
:class:`KernelBlock` names a variable, a kernel that evaluates the block,
and the positions of the block's nonzeros, and ``FormJac`` registers the
pattern without differentiating anything. The residual rows and the
Jacobian blocks of one device may all be evaluated by one kernel each,
``F_<device>`` and ``J_<device>``; every row and block then declares the
slice of the kernel's output that is its own, and a dispatcher calls a
kernel once per call however many rows or blocks read it.

The printers write the values of a kernel into the residual and the
Jacobian data array at the addresses a symbolic row or block gets, so
placeholder rows and symbolic rows mix in one ``Equations``. The module
backend imports a kernel from its module by name into a shared assembly,
a pair of functions written once per set of kernels and compiled once per
machine, which the wrappers ``F_`` and ``J_`` call with the addresses of
the rows and blocks as arrays, see ``Solverz/code_printer/assembly.py``;
the inline backend calls the same function from Python. A kernel is
therefore a module-level function with a name that is an identifier,
importable as ``<module>.<name>``, defined in a source file; nothing is
derived from its body, which is a Python function or, for a compiled
module, a Numba dispatcher. A row kernel runs once at the
initial point, when the row is sized; a block kernel never runs before
the generated ``J_`` does. Every declaration of one kernel, by a row or a
block, names the same arguments in the same order.

The values of a block are declared in any order of its positions. The
module stores a block in the column-major order of SciPy's CSC format,
and a block whose positions are declared in another order is gathered
through a permutation the module passes to the shared assembly. Two positions of
one block may not coincide, since the module stores one value per
position; a kernel that has two contributions to one entry sums them.

A kernel is opaque: ``subs`` into a placeholder raises, a placeholder holds
no ``Intermediate``, the Hessian-vector product of a model with a kernel
block is not available, a kernel block prints into a sparse Jacobian
only, and a kernel reads the current step only, so an alias variable of
an FDAE is not among its arguments.
"""
from __future__ import annotations

import hashlib
import importlib
import inspect
import keyword
import re
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from sympy import Derivative, Function, Integer, Symbol, Tuple as SymTuple
from sympy.abc import t

from Solverz.equation.eqn import Eqn, EqnDiff, Ode
from Solverz.equation.param import ParamBase
from Solverz.num_api.module_parser import module_dict
from Solverz.sym_algebra.symbols import (Para, Solverz_internal_name, Solverz_internal_prefixes,
                                         IdxVar, IdxPara, iVar, idx)
from Solverz.variable.ssymbol import Var, sSym2Sym, sSymBasic

#: the local of a dispatcher that holds the output of a kernel: ``_sz_out_<kernel>``
OUTPUT_PREFIX = '_sz_out_'
#: the address tables of the kernel rows and blocks in a module, arrays
#: the wrappers pass to the shared assembly: ``_sz_kernel_rows_<kernel>``,
#: ``_sz_kernel_blocks_<kernel>`` and ``_sz_kernel_perm``
KERNEL_PREFIX = '_sz_kernel_'

#: names the generated module binds besides the variables and parameters
_MODULE_NAMES = frozenset({
    'np', 'sps', 'SolCF', 'njit', 'os', 'load', 'auxiliary', 'setting', 'current_module_dir',
    'row', 'col', 'row_hvp', 'col_hvp', 'data_hvp', 'p__', 'y__', 'p', 'y', 'mdl', 'time',
    '_sz_coo2csc', '_F_size_', 'F_', 'J_', 'Hvp_', 'inner_F', 'inner_J', 'inner_Hvp',
    'inner_H', 'inner_DH', 'inner_D2H', 't', 'out',
    # the two functions of the shared assembly, see ``assembly.py``
    'inner_F_kernels', 'inner_J_kernels',
})
_KERNEL_LIKE = re.compile(r'inner_(F|J|Hvp|H|DH|D2H)\d*')


def kernel_name(kernel) -> str:
    """The name under which the printed code calls ``kernel``, its
    ``__name__``.

    The name is an identifier that the generated module binds to nothing
    else: none of the names the module prints, none of the trigger
    functions ``<parameter>_trigger_func``, none of the names of ``numpy``
    and of the ``num_api`` namespaces, which ``dependency.py`` imports as
    a whole and the inline backend binds ahead of them, and no reserved
    prefix. Whether it is the name of a variable, a parameter, an
    intermediate or another kernel of the system is checked when the row
    joins an ``Equations``.
    """
    if not callable(kernel):
        raise TypeError(f"a kernel must be callable, got {type(kernel).__name__}")
    name = getattr(kernel, '__name__', None)
    if not isinstance(name, str) or not name.isidentifier() or keyword.iskeyword(name):
        raise ValueError(f"a kernel needs a __name__ that is an identifier, got {name!r}; "
                         f"a lambda has none")
    if (name in Solverz_internal_name or name in _MODULE_NAMES or _KERNEL_LIKE.fullmatch(name)
            or name.endswith('_trigger_func')):
        raise ValueError(f"kernel name {name!r} is a name the generated module binds")
    for prefix in Solverz_internal_prefixes:
        if name.startswith(prefix):
            raise ValueError(f"kernel name {name!r} starts with the reserved prefix {prefix!r}")
    if hasattr(np, name):
        raise ValueError(f"kernel name {name!r} is a name of numpy, which the generated module "
                         f"imports as a whole")
    if name in module_dict:
        raise ValueError(f"kernel name {name!r} is a num_api namespace the generated module imports")
    return name


def kernel_import(kernel) -> Tuple[str, str, str]:
    """``(module, name, digest)`` for the module backend: where the kernel
    is imported from, the name it is imported under, and a digest of the
    source file that defines it.

    The kernel must be a module-level function, ``<module>.<name>`` must
    resolve to the very object, and the module must be importable, since
    the shared assembly imports it at load. The digest is part of the
    shared text, whose key is part of the printed module, so a model met
    again after the file that defines the kernel changed prints another
    module and another assembly and Numba compiles the assembly again,
    instead of reusing a compiled one into which the old kernel was
    inlined, which Numba's cache would not detect. The digest covers that
    one file: a change in another file the kernel calls into is not seen,
    so a kernel keeps what it calls in its own file, or the module cache
    is cleared by hand.
    """
    name = kernel_name(kernel)
    module = getattr(kernel, '__module__', None)
    qualname = getattr(kernel, '__qualname__', name)
    if not isinstance(module, str) or qualname != name:
        raise ValueError(f"the module backend imports a kernel by name, so {name!r} must be a "
                         f"module-level function; it is defined as {module!r}.{qualname!r}")
    try:
        found = getattr(importlib.import_module(module), name)
    except (ImportError, AttributeError) as e:
        raise ValueError(f"the module backend imports the kernel {name!r} as {module}.{name}, "
                         f"which cannot be imported: {e}") from e
    if found is not kernel:
        raise ValueError(f"{module}.{name} is not the kernel {name!r} declared; the module "
                         f"backend imports a kernel by name")
    return module, name, _digest(kernel)


def _digest(kernel) -> str:
    """A sha256 prefix of the file that defines the kernel, the function
    behind a Numba dispatcher. A kernel without a readable source file is
    refused, since nothing else names its version the same way in every
    process."""
    target = getattr(kernel, 'py_func', kernel)
    try:
        path = inspect.getsourcefile(target)
        with open(path, 'rb') as f:
            text = f.read()
    except (TypeError, OSError):
        raise ValueError(f"the module backend needs the source file that defines the kernel "
                         f"{kernel.__name__!r}, which cannot be read") from None
    return hashlib.sha256(text).hexdigest()[:16]


def output_name(name: str) -> str:
    """The local of a dispatcher that holds the output of the kernel ``name``."""
    return OUTPUT_PREFIX + name


def argument_base(symbol):
    """The whole variable or parameter an argument reads."""
    return symbol.symbol0 if isinstance(symbol, (IdxVar, IdxPara)) else symbol


def argument_expression(name):
    """A printed argument as one symbol, without interpreting slice colons.

    ``sympy.symbols`` treats a colon as a range constructor. A single
    ``Symbol`` preserves the validated slice text in the Python wrapper.
    """
    return name if isinstance(name, Symbol) else Symbol(name, real=True)


def declared_symbols(symbols: Iterable) -> Dict[str, Symbol]:
    """The symbols a kernel takes, keyed by name in the declared order,
    which is the order of the kernel's arguments.

    A symbol is a ``Var``, a ``Param`` or an ``IdxParam``, or the sympy
    symbol behind one. A contiguous, bounded slice of a one-dimensional
    variable or dense parameter is also accepted. Slice bounds are part
    of the declaration, so two calls with different bounds cannot share
    one kernel name. A sparse 2-D ``Param`` is refused, since the
    dispatchers receive its CSC arrays and not the matrix; declare those
    arrays as 1-D parameters instead.
    """
    out: Dict[str, Symbol] = {}
    for obj in symbols:
        if isinstance(obj, ParamBase):
            if getattr(obj, 'sparse', False) and obj.dim == 2:
                raise ValueError(f"kernel argument {obj.name!r} is a sparse 2-D Param, which no "
                                 f"dispatcher receives; declare its CSC arrays as 1-D parameters")
            if isinstance(obj.symbol, idx):
                sym = obj.symbol
            else:
                sym = Para(obj.name, dim=obj.dim)
                sym._solverz_dtype = getattr(obj, 'dtype', float)
        elif isinstance(obj, Var):
            sym = obj.symbol
        elif isinstance(obj, (IdxVar, IdxPara)):
            # Slices are arguments, not separate unknowns or parameters.
            if obj.dim != 1 or not isinstance(obj.index, slice):
                raise TypeError(f"kernel argument {obj}: only contiguous slices of a dense "
                                f"one-dimensional Var or Param are supported")
            parse_index(obj.index)
            sym = obj
        elif isinstance(obj, (iVar, Para, idx)):
            sym = obj
        elif isinstance(obj, sSymBasic):
            raise TypeError(f"kernel argument {obj.name!r} is a {type(obj).__name__}; a kernel "
                            f"takes Var, Param and IdxParam arguments")
        else:
            raise TypeError(f"kernel argument {obj!r} is not a Var, Param or IdxParam")
        if sym.name in out:
            raise ValueError(f"kernel argument {sym.name!r} is declared twice")
        out[sym.name] = sym
    if not out:
        raise ValueError("a kernel takes at least one argument")
    return out


def parse_index(index) -> Optional[slice]:
    """``None`` for the whole output of the kernel, else the slice
    ``[start:stop]`` of it; ``(start, stop)`` is accepted."""
    if index is None:
        return None
    if isinstance(index, tuple) and len(index) == 2:
        index = slice(*index)
    if not isinstance(index, slice) or index.step is not None:
        raise TypeError(f"index must be None, a slice [start:stop] or (start, stop), got {index!r}")
    start = 0 if index.start is None else index.start
    stop = index.stop
    if stop is None or not isinstance(start, (int, np.integer)) or not isinstance(stop, (int, np.integer)):
        raise TypeError(f"index needs integer bounds, got {index!r}")
    if start < 0 or stop <= start:
        raise ValueError(f"index {index!r} is empty or negative")
    return slice(int(start), int(stop))


class KernelValues:
    """The values of one row or block from the output of its kernel: the
    output as a one-dimensional float array, its slice ``index`` when one
    was declared, gathered by ``perm`` into the stored order for a block.
    ``expect`` is the number of values the block declared, checked against
    what the kernel returned; a slice beyond the output is an error rather
    than the shorter array NumPy would return. A class rather than a
    closure, so that a row can be copied like a symbolic one."""

    def __init__(self, kernel, what: str, index: Optional[slice] = None, perm=None,
                 expect: Optional[int] = None):
        self.kernel = kernel
        self.what = what
        self.index = index
        self.perm = perm
        self.expect = expect

    def __call__(self, *args):
        v = np.asarray(self.kernel(*args), dtype=float)
        name = getattr(self.kernel, '__name__', '?')
        if v.ndim != 1:
            raise ValueError(f"the kernel {name!r} of {self.what} returned an array of "
                             f"{v.ndim} dimensions; a kernel returns one-dimensional values")
        if self.index is not None:
            if v.shape[0] < self.index.stop:
                raise ValueError(f"{self.what} declares the slice [{self.index.start}:"
                                 f"{self.index.stop}] of the output of the kernel {name!r}, "
                                 f"which returned {v.shape[0]} values")
            v = v[self.index]
        if self.expect is not None and v.shape[0] != self.expect:
            raise ValueError(f"{self.what} declares {self.expect} positions and its kernel "
                             f"{name!r} returned {v.shape[0]} values")
        return v if self.perm is None else v[self.perm]


class KernelCall(Function):
    """The marker that stands for the right-hand side of a kernel row or
    block: ``<kernel>(<symbols>)``, whose free symbols are the declared
    ones, so that the machinery that reads an expression sees the true
    dependencies, and whose printed form is the call."""

    @classmethod
    def eval(cls, *args):
        return None

    def _numpycode(self, printer, **kwargs):
        return f'{self.args[0]}(' + ', '.join(printer._print(a) for a in self.args[1:]) + ')'

    def _pythoncode(self, printer, **kwargs):
        return self._numpycode(printer, **kwargs)

    def _lambdacode(self, printer, **kwargs):
        return self._numpycode(printer, **kwargs)


class KernelGather(Function):
    """The values of one row or block read from the output of its kernel by
    the inline backend: ``<output>``, ``<output>[start:stop]`` when the row
    or block declared a slice, followed by ``[[<perm>]]`` when the block's
    positions were declared in another order than the module stores them.
    ``index`` is ``Tuple(start, stop)`` or the empty ``Tuple``; ``perm`` a
    ``Tuple`` of integers printed as a list literal, or the empty ``Tuple``.
    The module backend prints no gather: its shared assembly reads the
    addresses from arrays, see ``Solverz/code_printer/assembly.py``."""

    @classmethod
    def eval(cls, *args):
        return None

    def _numpycode(self, printer, **kwargs):
        output, index, perm = self.args
        text = printer._print(output)
        if len(index) == 2:
            text += f'[{int(index[0])}:{int(index[1])}]'
        if len(perm):
            text += '[[' + ', '.join(str(int(p)) for p in perm) + ']]'
        return text

    def _pythoncode(self, printer, **kwargs):
        return self._numpycode(printer, **kwargs)

    def _lambdacode(self, printer, **kwargs):
        return self._numpycode(printer, **kwargs)


def gather(name: str, index: Optional[slice], perm=None) -> KernelGather:
    """The :class:`KernelGather` of the output of the kernel ``name``;
    ``perm`` is ``None`` or the permutation itself, printed as a list
    literal."""
    idx_ = SymTuple(Integer(index.start), Integer(index.stop)) if index is not None else SymTuple()
    perm_ = SymTuple() if perm is None else SymTuple(*(Integer(int(p)) for p in perm))
    return KernelGather(Symbol(output_name(name)), idx_, perm_)


class KernelBlock:
    """One Jacobian block of a :class:`KernelEqn`, declared.

    Parameters
    ----------
    var : Var or iVar
        The variable the block is the derivative with respect to, whole.
    kernel : callable
        The function that evaluates the block: ``kernel(*values)`` returns a
        one-dimensional array, of which ``index`` is the block, one value
        per declared position in the declared order.
    rows, cols : sequence of int
        The positions of the nonzeros: ``rows[k]`` within the row's own
        entries, from 0, and ``cols[k]`` within the entries of ``var``. The
        positions are distinct.
    index : slice, (start, stop) or None
        The slice of the kernel's output that is the block; ``None`` is the
        whole output.
    symbols : sequence or None
        The arguments the kernel takes, in order, when they are not those of
        the row; a subset of the row's, since a Jacobian reads what the
        residual reads.
    """

    def __init__(self, var, kernel, rows, cols, index=None, symbols=None):
        var_sym = sSym2Sym(var)
        if not isinstance(var_sym, iVar):
            raise TypeError(f"a kernel block is declared against a whole Var, got {var!r}")
        self.var = var_sym
        self.var_name = var_sym.name
        self.kernel = kernel
        self.kernel_name = kernel_name(kernel)
        rows, cols = np.asarray(rows).reshape(-1), np.asarray(cols).reshape(-1)
        for arr, label in ((rows, 'rows'), (cols, 'cols')):
            if arr.size and not np.issubdtype(arr.dtype, np.integer):
                raise TypeError(f"block wrt {self.var_name!r}: {label} must be integers, "
                                f"got {arr.dtype}")
        rows, cols = rows.astype(np.int64), cols.astype(np.int64)
        if rows.size != cols.size:
            raise ValueError(f"block wrt {self.var_name!r}: rows and cols differ in length, "
                             f"{rows.size} and {cols.size}")
        if rows.size == 0:
            raise ValueError(f"block wrt {self.var_name!r} declares no position; leave it out")
        if rows.min() < 0 or cols.min() < 0:
            raise ValueError(f"block wrt {self.var_name!r}: a position is negative")
        key = cols * (int(rows.max()) + 1) + rows
        if np.unique(key).size != key.size:
            raise ValueError(f"block wrt {self.var_name!r}: a position is declared twice; the "
                             f"module stores one value per position, so sum the contributions "
                             f"in the kernel")
        self.rows, self.cols = rows, cols
        self.index = parse_index(index)
        if self.index is not None and self.index.stop - self.index.start != rows.size:
            raise ValueError(f"block wrt {self.var_name!r}: the slice {self.index} holds "
                             f"{self.index.stop - self.index.start} values for {rows.size} positions")
        self.symbols = declared_symbols(symbols) if symbols is not None else None

    def __repr__(self):
        return f"KernelBlock(d/d{self.var_name} by {self.kernel_name}, {self.rows.size} entries)"


class KernelBlockDiff(EqnDiff):
    """The derivative object ``FormJac`` reads for a :class:`KernelBlock`:
    its pattern in the column-major order the module stores, the
    permutation from the declared order into it, and a ``NUM_EQN`` that
    returns the values of the block in the stored order, one dimensional,
    as ``LoopEqnDiff`` does. ``FormJac`` builds the block from the pattern
    and runs no kernel; the generated ``J_`` writes the values at every
    call."""

    def __init__(self, eqn: 'KernelEqn', block: KernelBlock):
        # Not through ``EqnDiff.__init__``, which lambdifies an expression;
        # the marker stands for the kernel, see ``KernelCall``.
        self.block = block
        self.name = f'Diff {eqn.name} w.r.t. {block.var_name}'
        self.kernel = block.kernel
        self.kernel_name = block.kernel_name
        self.index = block.index
        self.SYMBOLS: Dict[str, Symbol] = (dict(block.symbols) if block.symbols is not None
                                           else dict(eqn.SYMBOLS))
        extra = sorted(set(self.SYMBOLS) - set(eqn.SYMBOLS))
        if extra:
            raise ValueError(f"the block of {eqn.name!r} wrt {block.var_name!r} reads {extra}, "
                             f"which the row does not declare; a Jacobian reads what the residual reads")
        self.diff_var = block.var
        self.diff_var_name = block.var_name
        self.var_idx = None
        self.var_idx_func = None
        self.LHS = Derivative(Function('F'), self.diff_var)
        self.RHS = KernelCall(Symbol(self.kernel_name), *self.SYMBOLS.values())
        self.dim = -1
        self.v_type = ''
        self.intermediates = ()
        self.mixed_matrix_vector = False
        self.derivatives: Dict[str, EqnDiff] = dict()
        self.source = None
        # the stored order is column-major with the rows of a column
        # ascending, the canonical CSC order that ``Value0.tocoo()`` yields
        order = np.lexsort((block.rows, block.cols)).astype(np.int64)
        self._sparsity_row = block.rows[order]
        self._sparsity_col = block.cols[order]
        self._nnz = int(order.size)
        #: the declared position of each stored entry; ``None`` when the
        #: declared order is the stored one
        self.perm: Optional[np.ndarray] = None if np.array_equal(order, np.arange(order.size)) else order
        self.NUM_EQN = KernelValues(self.kernel, f'the block d({eqn.name})/d({block.var_name})',
                                    self.index, self.perm, expect=self._nnz)

    def __repr__(self):
        return f"{self.LHS} = {self.kernel_name}(...)[{self._nnz} entries]"


class KernelEqn(Eqn):
    """A row of the system evaluated by a kernel.

    ``KernelEqn(name, symbols, kernel, diff_var=None, index=None, blocks=())``
    declares a row whose values are ``kernel(*values)``, with ``values``
    those of ``symbols`` in the declared order, or the slice ``index`` of
    them. With ``diff_var`` the row is the time derivative of that state
    and the object is a :class:`KernelOde`. ``blocks`` declares the
    Jacobian, one :class:`KernelBlock` per variable the row depends on.

    Parameters
    ----------
    name : str
        The name of the row.
    symbols : sequence of Var, Param, IdxParam or contiguous array slices
        The arguments of the kernel, in the order it takes them.
    kernel : callable
        A module-level function returning a one-dimensional array.
    diff_var : Var or contiguous variable slice, optional
        The state whose time derivative the row is.
    index : slice, (start, stop) or None
        The slice of the kernel's output that is this row; ``None`` is the
        whole output.
    blocks : sequence of KernelBlock
        The Jacobian blocks, at most one per variable.
    """

    def __new__(cls, name=None, symbols=None, kernel=None, diff_var=None, index=None, blocks=()):
        # a row with a state is an Ode, whichever name it was declared
        # under; the defaults let ``copy`` rebuild a row through
        # ``cls.__new__(cls)``, as it rebuilds a symbolic one
        if cls is KernelEqn and diff_var is not None:
            cls = KernelOde
        return super().__new__(cls)

    def __init__(self, name: str, symbols: Sequence, kernel: Callable, diff_var=None,
                 index=None, blocks: Sequence[KernelBlock] = ()):
        if not isinstance(name, str):
            raise ValueError("Equation name must be string!")
        # Not through ``Eqn.__init__``, which sympifies and lambdifies an
        # expression and differentiates it; here everything is declared.
        self.name = name
        self.kernel = kernel
        self.kernel_name = kernel_name(kernel)
        self.SYMBOLS: Dict[str, Symbol] = declared_symbols(symbols)
        self.index = parse_index(index)
        self.LHS = Integer(0)
        self.RHS = KernelCall(Symbol(self.kernel_name), *self.SYMBOLS.values())
        self.intermediates = ()
        self.mixed_matrix_vector = False
        self.source = None
        self.NUM_EQN = KernelValues(kernel, f'the row {name!r}', self.index)
        self.blocks: Tuple[KernelBlock, ...] = tuple(blocks)
        self.derivatives: Dict[str, EqnDiff] = dict()
        for block in self.blocks:
            if not isinstance(block, KernelBlock):
                raise TypeError(f"blocks of {name!r} must be KernelBlock, got {type(block).__name__}")
            if block.var_name in self.derivatives:
                raise ValueError(f"row {name!r} declares two blocks wrt {block.var_name!r}")
            if block.var_name not in {argument_base(s).name for s in self.SYMBOLS.values()}:
                raise ValueError(f"row {name!r} declares a block wrt {block.var_name!r}, which is "
                                 f"not among its arguments")
            self.derivatives[block.var_name] = KernelBlockDiff(self, block)

    @property
    def kernels(self) -> Dict[str, Callable]:
        """The kernels of the row and of its blocks, by name."""
        out = {self.kernel_name: self.kernel}
        for d in self.derivatives.values():
            out.setdefault(d.kernel_name, d.kernel)
        return out

    def declarations(self) -> List[Tuple[str, Callable, Tuple[str, ...]]]:
        """``(name, kernel, argument names)`` as the row and each block
        declare their kernel; ``Equations`` checks that every declaration
        of one kernel agrees, since a dispatcher calls it once."""
        out = [(self.kernel_name, self.kernel, tuple(self.SYMBOLS))]
        for d in self.derivatives.values():
            out.append((d.kernel_name, d.kernel, tuple(d.SYMBOLS)))
        return out

    def derive_derivative(self):
        """The blocks are declared, so there is nothing to derive."""
        return

    def subs(self, *args, **kwargs):
        raise NotImplementedError(f"{self.name!r} is a kernel row; nothing can be substituted "
                                  f"into a kernel")

    def __repr__(self):
        sl = '' if self.index is None else f'[{self.index.start}:{self.index.stop}]'
        return f"{self.LHS}={self.kernel_name}({', '.join(self.SYMBOLS)}){sl}"

    def _repr_latex_(self):
        return r"$\displaystyle %s$" % (self.__repr__().replace('_', r'\_'))


class KernelOde(KernelEqn, Ode):
    r"""A :class:`KernelEqn` that is the time derivative of ``diff_var``,
    :math:`\mathrm{d}y/\mathrm{d}t = \text{kernel}(\ldots)`, so that the DAE
    assembly and the mass matrix treat it as an ``Ode``."""

    def __init__(self, name: str, symbols: Sequence, kernel: Callable, diff_var=None,
                 index=None, blocks: Sequence[KernelBlock] = ()):
        if diff_var is None:
            raise ValueError(f"KernelOde {name!r} needs diff_var, the state it is the derivative of")
        KernelEqn.__init__(self, name, symbols, kernel, None, index, blocks)
        diff_var = sSym2Sym(diff_var)
        self.diff_var = diff_var
        self.LHS = Derivative(diff_var, t)

    def __repr__(self):
        sl = '' if self.index is None else f'[{self.index.start}:{self.index.stop}]'
        return f"{self.LHS}={self.kernel_name}({', '.join(self.SYMBOLS)}){sl}"


def kernel_functions(EQNs: Dict[str, Eqn]) -> Dict[str, Callable]:
    """Every kernel of the rows and the blocks, by name, in the order of
    first use, from the equations alone; ``Equations.kernels`` is the
    checked registry the inline backend binds the printed calls to."""
    out: Dict[str, Callable] = {}
    for eqn in EQNs.values():
        if isinstance(eqn, KernelEqn):
            for name, kernel in eqn.kernels.items():
                out.setdefault(name, kernel)
    return out


def check_kernel_arguments(EQNs: Dict[str, Eqn], available: Iterable[str], where: str):
    """Raise when a kernel of the rows reads a name the dispatcher
    ``where`` does not receive."""
    have = set(available)
    for eqn in EQNs.values():
        if isinstance(eqn, KernelEqn):
            missing = [s.name for s in eqn.SYMBOLS.values() if argument_base(s).name not in have]
            if missing:
                raise RuntimeError(f"{where} does not receive {missing}, which the kernel "
                                   f"{eqn.kernel_name!r} of {eqn.name!r} reads")
