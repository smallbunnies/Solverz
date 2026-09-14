from typing import Dict

import numpy as np
from sympy import Basic, Expr, Integer, Symbol, Tuple
from sympy.core.symbol import Str

from Solverz.num_api.Array import Array

Sympify_Mapping = {}


def IndexPrinter(index):
    if not isinstance(index, (int, np.integer, list, idx, IdxSymBasic, Expr, slice, tuple)):
        raise TypeError(f"Unsupported idx type {type(index)}")

    def print_(index_):
        if isinstance(index_, slice):
            start = index_.start if index_.start is not None else ''
            stop = index_.stop if index_.stop is not None else ''
            slice_str = f'{start}:{stop}'
            slice_str += f':{index_.step}' if index_.step is not None else ''
            return slice_str
        elif isinstance(index_, (int, np.integer, list, idx, IdxSymBasic, Expr)):
            return f'{index_}'

    if isinstance(index, tuple):
        if len(index) != 2:
            raise ValueError("Support only two element tuples!")
        else:
            return print_(index[0]) + ',' + print_(index[1])
    else:
        return print_(index)


def SymbolExtractor(index) -> Dict:
    if not isinstance(index, (int, np.integer, list, idx, IdxSymBasic, Expr, slice, tuple)):
        raise TypeError(f"Unsupported idx type {type(index)}")

    temp = dict()

    # Solverz leaf symbols used as indices (``Para``, ``iVar``,
    # ``iAliasVar``) need to be registered by name so the downstream
    # SYMBOLS walker picks them up for lambdify — otherwise an
    # expression like ``iVar('Ts')[Para('fht_nl')]`` emits a
    # lambdified function whose body references ``fht_nl`` but whose
    # signature omits it, producing a ``NameError`` at runtime.
    if isinstance(index, (int, np.integer, idx, IdxSymBasic,
                          iVar, Para, iAliasVar)):
        if isinstance(index, idx):
            temp.update({index.name: index})
        elif isinstance(index, IdxSymBasic):
            temp.update({index.name0: index.symbol0})
            temp.update(index.SymInIndex)
        elif isinstance(index, (iVar, Para, iAliasVar)):
            temp.update({index.name: index})
    elif isinstance(index, list):
        for i in range(len(index)):
            temp.update(SymbolExtractor(index[i]))
    elif isinstance(index, Expr):
        for var_ in list(index.free_symbols):
            # Atomic ``Expr`` subclasses (e.g. ``sympy.Idx``, bare
            # ``Symbol`` not representing a Solverz object) have
            # ``free_symbols == {self}`` and would cause
            # ``SymbolExtractor`` to recurse on itself forever. Only
            # recurse into genuinely nested free symbols.
            if var_ == index:
                continue
            temp.update(SymbolExtractor(var_))
    elif isinstance(index, slice):
        if index.start is not None:
            temp.update(SymbolExtractor(index.start))
        if index.stop is not None:
            temp.update(SymbolExtractor(index.stop))
        if index.step is not None:
            temp.update(SymbolExtractor(index.step))
    elif isinstance(index, tuple):
        if len(index) != 2:
            raise ValueError("Support only two element tuples!")
        else:
            temp.update(SymbolExtractor(index[0]))
            temp.update(SymbolExtractor(index[1]))

    return temp


def IndexKey(index) -> Basic:
    """A SymPy object that compares equal exactly when two indices do.

    The printed form of an index is not enough, because it drops what an
    index does not print: the token of a ``Set`` index and the bounds of an
    ``Idx`` (issue #168). Lists and slices are not hashable, so they are
    converted, each tagged with its kind.
    """
    if isinstance(index, Basic):
        return index
    if isinstance(index, (int, np.integer)):
        return Integer(int(index))
    if isinstance(index, (list, tuple)):
        return Tuple(Str(type(index).__name__), *(IndexKey(i) for i in index))
    if isinstance(index, slice):
        return Tuple(Str('slice'), *(Str('None') if v is None else IndexKey(v)
                                     for v in (index.start, index.stop, index.step)))
    raise TypeError(f"Unsupported idx type {type(index)}")


Solverz_internal_name = ['y_', 'F_', 'F__', 'p_', 'J_', 'p__',
                         'row', 'col', 'data', '_F_', 'data_', 'Hvp_', 'v_', 'row_hvp', 'col_hvp', 'data_hvp',
                         '_data_', '_data_hvp',
                         # the two functions of the shared assembly of the kernel rows, see
                         # ``Solverz/code_printer/assembly.py``
                         'inner_F_kernels', 'inner_J_kernels',
                         # the node buffers of a module, their lengths and the
                         # functions that fill them, which the dispatchers call, see
                         # ``Solverz/code_printer/python/module/nodes.py``
                         '_H_', '_DH_', '_D2H_', '_H_size_', '_DH_size_', '_D2H_size_',
                         'inner_H', 'inner_DH', 'inner_D2H']

# Reserved *prefixes* for code-generator internal helper identifiers.
# Any user symbol whose name starts with one of these is rejected at
# model-build time so the code generator can emit unlimited helpers of
# the form ``<prefix><int>`` without risk of shadowing a user symbol.
#
# - ``_sz_mm_`` : Mat_Mul precompute placeholders in the F_/J_ wrapper
#                 (e.g. ``_sz_mm_0 = G @ e``).
# - ``_sz_mb_`` : mutable-matrix Jacobian block helpers (diag inners,
#                 row/col-scale scaling vectors, mapping arrays).
# - ``_sz_cse_``: the temporaries of the subexpressions a printed kernel
#                 computes once (``Solverz/code_printer/python/cse.py``).
# - ``_sz_shared_``: the temporaries of the subexpressions the kernels of a
#                 dispatcher share, computed once per call ahead of them.
# - ``_ai_``:     the intermediates ``Model.extract_intermediates`` names,
#                 see ``Solverz/sym_algebra/intermediate.py``.
# - ``_sz_out_``: the local of a dispatcher that holds the output of a
#                 kernel, ``_sz_out_<kernel>``, see ``Solverz/equation/kernel_eqn.py``.
# - ``_sz_kernel_``: the module-level constants of the kernel blocks, the
#                 permutations ``_sz_kernel_perm_<n>``.
# - ``_sz_loop_``, ``_sz_csr_``, ``_mut_block_``: the LoopEqn functions and
#                 their CSR and index arrays, and the mutable-matrix block
#                 functions, which the generated module binds as well.
Solverz_internal_prefixes = ['_sz_mm_', '_sz_mb_', '_sz_cse_', '_sz_shared_', '_ai_',
                             '_sz_out_', '_sz_kernel_', '_sz_loop_', '_sz_csr_', '_mut_block_']


def ValueKey(value) -> tuple:
    """A key that compares equal exactly when two symbol values do.

    ``SolSymBasic`` keeps its value as a dense ndarray, and
    ``Equations.add_eqn`` registers an undeclared parameter from the value of
    the symbol it finds in an equation, so two symbols that carry different
    values must not compare equal (issue #175).
    """
    if value is None:
        return ()
    return value.dtype.str, value.shape, value.tobytes()


class SolSymBasic(Symbol):
    """
    Basic class for Solverz Symbols
    """
    _iterable = False  # sp.lambdify gets into infinite loop if _iterable == True
    is_real = True

    def __new__(cls, name: str, value=None, dim: int = 1, internal_use=False):
        if any([name == built_in_name for built_in_name in Solverz_internal_name]):
            if not internal_use:
                raise ValueError(
                    f"Solverz built-in name {name}, cannot be used as variable name.")
        if not internal_use:
            for prefix in Solverz_internal_prefixes:
                if name.startswith(prefix):
                    raise ValueError(
                        f"Symbol name {name!r} starts with Solverz-reserved "
                        f"internal prefix {prefix!r}. This prefix is used by "
                        f"the code generator for Mat_Mul / mutable-matrix "
                        f"Jacobian helper names and for the temporaries of a "
                        f"kernel, and cannot be used for user variables or "
                        f"parameters.")
        # Not through Symbol.__new__, whose cache is keyed on the name alone:
        # every construction of one name would get the same instance back,
        # and the assignments below would rewrite the dim and value of an
        # object that earlier expressions already hold (issue #175).
        obj = Symbol.__xnew__(cls, f'{name}')
        obj.name = f'{name}'
        obj.dim = dim
        if value is not None:
            obj.value = Array(value, dim)
        else:
            obj.value = None
        obj.value_key = ValueKey(obj.value)
        obj.initialized = True if value is not None else False
        return obj

    def _hashable_content(self):
        # The name says neither whether the symbol is a vector or a matrix
        # nor which value it carries. Compare both, or SymPy's caches, which
        # are keyed on this equality, hand one model an expression that
        # holds another model's symbol (issue #175).
        return super()._hashable_content() + (self.dim, self.value_key)

    def __getnewargs_ex__(self):
        # Symbol rebuilds a pickled or copied symbol from its name alone,
        # which now gives a symbol unequal to the original.
        return (self.name,), {'value': self.value, 'dim': self.dim, 'internal_use': True}

    def __getitem__(self, index):
        pass


class IdxSymBasic(Symbol):
    """
    Basic class for Solverz indexed Symbols
    """
    is_real = True

    def __new__(cls, symbol, index, dim):
        if not isinstance(index, (int, np.integer, list, idx, IdxSymBasic, Expr, slice, tuple)):
            raise TypeError(f"Unsupported idx type {type(index)}")
        if not isinstance(symbol, Symbol):
            raise TypeError(f"Invalid symbol type {type(symbol)}")
        # Not through Symbol.__new__, whose cache is keyed on the name alone:
        # every construction of one printed name would get the same instance
        # back, and the assignments below would rewrite the index of an
        # object that earlier expressions already hold (issue #168).
        obj = Symbol.__xnew__(cls, f'{symbol.name}[{index}]')
        obj.symbol0 = symbol
        obj.index = index
        obj.name0 = symbol.name
        obj.name = obj.name0 + '[' + IndexPrinter(index) + ']'
        obj.SymInIndex = SymbolExtractor(index)
        obj.dim = dim
        obj.index_key = IndexKey(index)

        return obj

    def _hashable_content(self):
        # The name prints a Set index or an Idx by its label alone, and the
        # base symbol without its dim or value. Compare the index itself
        # (issue #168) and the base symbol and dim (issue #175), or SymPy's
        # caches, which are keyed on this equality, hand one model an
        # expression that holds another model's index or symbol.
        return super()._hashable_content() + (self.index_key, self.symbol0, self.dim)

    def _numpycode(self, printer, **kwargs):

        def IndexCodePrinter(index, printer):
            if isinstance(index, (int, np.integer, list)):
                return '{i}'.format(i=printer._print(index))
            elif isinstance(index, idx):
                return '{i}'.format(i=printer._print(index))
            elif isinstance(index, Expr):
                return '{i}'.format(i=printer._print(index))
            elif isinstance(index, slice):
                start = index.start
                stop = index.stop
                step = index.step
                if any([isinstance(arg, (idx, Expr)) for arg in [start, stop, step]]):
                    start = IndexCodePrinter(
                        start, printer) if start is not None else None
                    stop = IndexCodePrinter(
                        stop, printer) if stop is not None else None
                    step = IndexCodePrinter(
                        step, printer) if step is not None else None
                    return 'sol_slice({i}, {j}, {k})'.format(i=start, j=stop, k=step)
                else:
                    start = IndexCodePrinter(
                        start, printer) if start is not None else ''
                    stop = IndexCodePrinter(
                        stop, printer) if stop is not None else ''
                    slice_str = '{i}:{j}'.format(i=start, j=stop)
                    slice_str += f':{IndexCodePrinter(step, printer)}' if step is not None else ''
                    return slice_str

        if isinstance(self.index, tuple):
            if len(self.index) != 2:
                raise ValueError("Support only two element tuples!")
            else:
                temp = IndexCodePrinter(
                    self.index[0], printer) + ',' + IndexCodePrinter(self.index[1], printer)
        else:
            temp = IndexCodePrinter(self.index, printer)

        return self.name0 + '[' + temp + ']'

    def _lambdacode(self, printer, **kwargs):
        return self._numpycode(printer, **kwargs)

    def _pythoncode(self, printer, **kwargs):
        return self._numpycode(printer, **kwargs)


class iVar(SolSymBasic):
    def __getitem__(self, index):
        return IdxVar(self, index, self.dim)


class iAliasVar(SolSymBasic):
    def __getitem__(self, index):
        return IdxAliasVar(self, index, self.dim)


class Para(SolSymBasic):
    def __getitem__(self, index):
        return IdxPara(self, index, self.dim)


class idx(SolSymBasic):
    def __new__(cls, name: str, value=None, dim: int = 1):
        if dim > 1:
            raise ValueError("idx can only be one-dimensional")
        obj = SolSymBasic.__new__(cls, name, value, dim=1)
        if obj.value is not None:
            obj.value = Array(value, dim=1, dtype=int)
            obj.value_key = ValueKey(obj.value)
        return obj

    def __getnewargs_ex__(self):
        # idx is always 1-D, and its constructor takes no internal_use.
        return (self.name,), {'value': self.value}

    def __getitem__(self, index):
        return Idxidx(self, index, dim=1)


class IdxVar(IdxSymBasic):
    pass


class IdxAliasVar(IdxSymBasic):
    pass


class IdxPara(IdxSymBasic):
    pass


class Idxidx(IdxSymBasic):
    pass


class SolDict(Symbol):
    """
    Solverz' Dict class for numerical equation code printer, which accepts only str index
    """
    _iterable = False  # sp.lambdify gets into infinite loop if _iterable == True

    def __new__(cls, name: str):
        obj = Symbol.__new__(cls, f'{name}')
        obj.name = f'{name}'
        return obj

    def __getitem__(self, index):
        return IdxDict(self, index)


class IdxDict(Symbol):
    """
    Indexed Dicts
    """

    def __new__(cls, symbol, index):
        if not isinstance(index, str):
            raise TypeError(f"Unsupported idx type {type(index)}")
        if not isinstance(symbol, SolDict):
            raise TypeError(f"Invalid symbol type {type(symbol)}")
        obj = Symbol.__new__(cls, f'{symbol.name}["{index}"]')
        obj.index = index

        return obj

    def _numpycode(self, printer, **kwargs):
        return self.name

    def _lambdacode(self, printer, **kwargs):
        return self._numpycode(printer, **kwargs)

    def _pythoncode(self, printer, **kwargs):
        return self._numpycode(printer, **kwargs)


class coo_2_csc(Symbol):

    def __new__(cls, eqn_size: int, vsize: int):
        obj = Symbol.__new__(cls, f'coo_2_csc')
        obj.eqn_size = eqn_size
        obj.vsize = vsize
        return obj

    def _numpycode(self, printer, **kwargs):
        return f'sps.coo_array((data, (row, col)), ({self.eqn_size}, {self.vsize})).tocsc()'

    def _pythoncode(self, printer, **kwargs):
        return self._numpycode(printer, **kwargs)


class coo_2_csc_fixed(Symbol):
    """The ``J_`` epilogue of the module printer: gather the fresh values
    into the CSC pattern analysed once at import, the ``SolCF.CooToCsc``
    named ``_sz_coo2csc`` in the generated ``dependency.py`` (issue #160)."""

    def __new__(cls):
        return Symbol.__new__(cls, 'coo_2_csc_fixed')

    def _numpycode(self, printer, **kwargs):
        return '_sz_coo2csc(data)'

    def _pythoncode(self, printer, **kwargs):
        return self._numpycode(printer, **kwargs)


class coo_2_csc_hvp(Symbol):

    def __new__(cls, eqn_size: int, vsize: int):
        obj = Symbol.__new__(cls, f'coo_2_csc')
        obj.eqn_size = eqn_size
        obj.vsize = vsize
        return obj

    def _numpycode(self, printer, **kwargs):
        return f'sps.coo_array((data_hvp, (row_hvp, col_hvp)), ({self.eqn_size}, {self.vsize})).tocsc()'

    def _pythoncode(self, printer, **kwargs):
        return self._numpycode(printer, **kwargs)
