(kernel_eqn)=

# Kernel equations and shared assembly

A device can have the same equations in systems with different unit counts and variable positions. `KernelEqn` lets those systems call the same numerical function. The function supplies equation values, and `KernelBlock` supplies its Jacobian values and positions. Solverz retains symbolic equations for the rest of the model.

## Declare the functions in an importable file

The module backend imports a kernel by its module and function name. Put the functions in a source file that remains importable when a generated model is loaded. For a compiled model, use Numba dispatchers with disk caching enabled.

```python
# device_kernels.py
import numpy as np
from numba import njit

@njit(cache=True)
def device_residual(x, k):
    return k * x ** 2 - 1.0

@njit(cache=True)
def device_jacobian(x, k):
    return 2.0 * k * x
```

The functions take arrays. Their source contains no unit count or system address. Numba can reuse one type signature for contiguous float64 arrays of different lengths.

```python
import numpy as np
from Solverz import Model, Var, Param, KernelEqn, KernelBlock, made_numerical
from device_kernels import device_residual, device_jacobian

m = Model()
m.x = Var('x', np.ones(3))
m.k = Param('k', np.ones(3))
diagonal = np.arange(3)
m.balance = KernelEqn(
    'balance', [m.x, m.k], device_residual,
    blocks=[KernelBlock(m.x, device_jacobian, diagonal, diagonal)],
)
eqs, y0 = m.create_instance()
assert eqs.eqn_size == eqs.vsize
num = made_numerical(eqs, y0, backend='module', jit=True)
assert np.max(np.abs(num.F(y0.array, num.p))) < 1e-10
```

A function returns a one-dimensional array. `index=(start, stop)` selects the output entries belonging to a row or block. Several rows can read different slices of one residual function, and several blocks can read different slices of one Jacobian function. Every declaration of that function must provide the same arguments in the same order. Each numerical residual or Jacobian dispatcher calls it once. Model construction separately evaluates row functions to determine row sizes.

## Rows, states and Jacobian positions

| Declaration | Meaning |
| --- | --- |
| `KernelEqn(name, symbols, kernel, index=None, blocks=())` | Algebraic equation values supplied by the function. |
| `KernelOde(name, symbols, kernel, diff_var=state, index=None, blocks=())` | Time derivative of the declared state supplied by the function. |
| `KernelEqn(..., diff_var=state)` | Creates a `KernelOde`. |
| `KernelBlock(var, kernel, rows, cols, index=None, symbols=None)` | Jacobian entries with respect to the complete variable `var`. |

Each block position is a pair of integers. A row index is local to the equation row. A column index is local to the complete variable array. The block must declare distinct nonnegative positions. There is at most one block per differentiated variable in a row. Sum repeated contributions inside the function before declaring that block.

`FormJac` uses the declared positions without differentiating the function or evaluating its Jacobian. The generated Jacobian call writes every declared block. The module stores its entries in compressed sparse column format (CSC). When a block declares another order, Solverz supplies a permutation that gathers the output into CSC order. A block can declare its own argument list with `symbols=`, provided those arguments are also declared by the residual row.

## Contiguous arguments from a larger array

A grouped device can read `x[start:stop]` without introducing another variable. Dense one-dimensional parameters support the same slicing. The slice remains in the Python wrapper, so the shared compiled function still receives an array of the same type.

```python
from Solverz import KernelOde

# x and k belong to the full model and each has at least four entries.
m.segment = KernelOde(
    'segment', [m.x[1:4], m.k[1:4]], device_residual,
    diff_var=m.x[1:4],
    blocks=[KernelBlock(m.x, device_jacobian,
                        rows=[0, 1, 2], cols=[1, 2, 3])],
)
```

This example is a declaration fragment. The full model must supply equations for the other entries of `x`. Its differential state is the slice `x[1:4]`, but its block is declared against the complete `x`. Replacing `num.p['k']` changes the values the parameter slice reads at the next call.

Slice bounds must be nonnegative integers with a finite stop greater than the start. An omitted start means zero. A step, including an explicit step of one, is refused. Integer indexing, lists, open-ended stops and matrix-parameter slices are refused. Model construction checks that the stop does not exceed the current array length. Two declarations of one function with different slice bounds are refused, since one dispatcher cannot call that function twice with different arguments.

## The three parts of a generated model

The case-specific wrappers `F_` and `J_` read the current variable slices and parameter values. They call shared compiled assembly functions for kernel rows and the case's compiled dispatchers for symbolic rows.

```text
case num_func.py
  F_ / J_                         Python, reads this case's arrays
    inner_F_kernels / inner_J_kernels
      imported device functions   shared compiled assembly and kernels
    inner_F / inner_J
      symbolic row functions      compiled for this case
      inner_H / inner_DH          named-node calculations, when needed
```

If every row is a kernel row, the case's own dispatchers remain plain Python functions. The case compiles no functions of its own. A mixed model still compiles its symbolic rows, such as network equations, load equations and wiring constraints.

The boundary between the wrapper and shared assembly is a Python call. Compiling another caller of a cached function still links and optimizes that function into the caller. Keeping shared assembly outside the case's compiled dispatcher avoids paying that cost for each new case.

## Address tables and cache files

The shared functions receive address tables as arguments. They never read a case's address tables as compiled global constants.

| Table | One entry contains |
| --- | --- |
| Residual rows | Target start, target stop, output start, output stop. |
| Jacobian blocks | The same four entries, then permutation start and permutation stop. |
| Permutation array | The gather indices for blocks declared in another order. |

`out_hi=-1` means that a row or block takes the complete output. The assignment then uses that complete array and preserves length checking. It does not truncate the output to the target length.

Solverz writes the shared source once as `assembly/assembly_<key>.py`. The key is the first 16 hexadecimal characters of the SHA-256 digest of that source. The source records the Solverz version, imported function names and modules, digests of the files defining those functions, and argument counts. It contains neither unit counts nor case addresses. The case wrappers load it with `load_assembly`.

For `made_numerical`, the assembly directory belongs to `directory=`, `SOLVERZ_CACHE_DIR`, or the default `~/.cache/Solverz/models`. The case directories sit beside it. `module_printer` writes the assembly directory beside the rendered package. Move the rendered package together with this assembly directory, and keep its device modules importable.

Numba also keys its cache on the source file path, modification stamp, size, function location, CPU target and type signature. Different case directories in one cache root reuse the shared file. A different cache root has a different file path and needs its own assembly compilation. An edit to a device function's defining file changes the shared source digest. Edits to other files called by that function are not tracked transitively, so keep such dependencies in the same file or explicitly invalidate and rebuild the cache.

`jit=False` uses the Python implementations of the shared assembly and case dispatchers. A declared Numba device function still follows its own compilation policy. To use entirely interpreted functions, declare plain module-level Python kernels.

## Refusals and numerical agreement

Kernel functions are opaque. Symbolic substitution into a kernel row is refused. Hessian-vector products, partial Jacobians and dense Jacobian generation are not supported for models containing these rows. A row cannot contain a named intermediate. Historical alias variables are not kernel arguments. Sparse two-dimensional parameters are not passed as whole matrices; declare their component arrays when needed.

A kernel name must be a valid importable function name that conflicts with no variable, parameter, intermediate or name used by generated code. A module-level function must resolve to the very object declared in the model. Two different functions cannot use the same name.

The author supplies the declared Jacobian. Check its positions and values against a symbolic or finite-difference reference. Partitioning symbolic expressions into separate functions can change CSE choices and floating-point association. Exact agreement of every numerical bit is therefore case-dependent. Structural positions and the mass matrix should still agree exactly when the two models represent the same equations.

On the SolPSDyn data-center case, the shared assembly reduces a new all-kernel module build to 0.16–0.19 seconds after device and assembly caches exist. A per-case compiled assembly takes 18.0 seconds for the three-layer model and about 10.1 seconds for the plain model. These measurements concern compilation reuse. The measured call-time ranges overlap with those of the symbolic module.
