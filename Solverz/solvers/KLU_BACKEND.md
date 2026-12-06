# Solverz KLU backend: design philosophy

This document records why and how the SuiteSparse KLU sparse-LU backend (`klu_backend.py`) is wired into Solverz, and the reasoning behind each decision. It is the rationale companion to the code; the code is the source of truth for the interface.

## Summary

KLU is the default sparse linear-solver backend when SuiteSparse `libklu` is installed, with scipy SuperLU as the automatic fallback. It is bound through a pure-Python `ctypes` layer to an already-installed `libklu`, so Solverz remains a pure-Python package with no compiled extension and no per-platform wheels. Real matrices use `klu_decomposition` and complex128 matrices use `klu_z_decomposition` when `libklu` exports the `klu_z_*` entry points. When `libklu` is absent, its ABI does not match, or the matrix is dense, the backend transparently uses SuperLU or dense LAPACK. On the sparse network-DAE Jacobians that Solverz is built for, symbolic reuse makes KLU roughly 2.1 to 2.8 times faster than SuperLU, and guarded in-place refactorization (`klu_refactor` and `klu_z_refactor`) eliminates repeated pivot search and C heap allocations across steps of the same sparsity pattern.

## Why KLU specifically

KLU is the SuiteSparse sparse-LU solver designed by Tim Davis for circuit-simulation matrices. It applies a block-triangular-form (BTF) permutation, an approximate-minimum-degree (AMD) ordering on each diagonal block, and a left-looking LU with partial pivoting. Power-system and other network-DAE Jacobians are structurally the same class of matrix, which is why Andes, Milano's Dome, and PSAT all default to KLU. An earlier trial of UMFPACK in Solverz was slow and not accurate enough on one Apple-silicon build, since UMFPACK is a multifrontal solver tuned for matrices with dense substructure, a different algorithm for a different matrix class. That result does not predict KLU's behavior, and the benchmark below confirms KLU is the right fit.

## Binding strategy: a pure-Python ctypes backend

Three properties drove the choice of a pure-Python ctypes binding over the alternatives.

1. Packaging. A ctypes binding compiles nothing and `dlopen`s `libklu` at runtime. Solverz therefore ships a single platform-agnostic wheel, and KLU activates only when the library is found. A compiled C or Cython extension would force either a C toolchain at install time or pre-built binary wheels for every platform and operating system, which is the maintenance burden this design avoids.
2. License. KLU is `LGPL-2.1+`, which a permissively licensed package can use through dynamic linking while keeping its own license. The `kvxopt` package, the usual route to KLU from Python, is `GPL-3.0`, so it could only ever be an optional extra. Binding KLU directly inherits only the LGPL obligation.
3. Zero-copy C interop. KLU's C entry points take the matrix as `Ap`, `Ai`, and `Ax`, namely column pointers, row indices, and values. These match `scipy.csc_array`'s `indptr`, `indices`, and `data` layout directly for int32 indices, and complex128 NumPy arrays store interleaved `(re, im)` float64 pairs that match SuiteSparse's `klu_z_*` `double*` layout directly.

The `klu_common` control struct is mirrored as a 24-field `ctypes.Structure`. At import the backend calls `klu_defaults` and checks that the returned values match KLU's documented defaults, disabling itself if the ABI does not match. The binding covers the real entry points (`klu_defaults`, `klu_analyze`, `klu_factor`, `klu_refactor`, `klu_solve`, `klu_rcond`, `klu_rgrowth`, `klu_free_symbolic`, `klu_free_numeric`) and, when exported by `libklu`, the complex128 entry points (`klu_z_factor`, `klu_z_refactor`, `klu_z_solve`, `klu_z_rcond`, `klu_z_rgrowth`, `klu_z_free_numeric`).

## Backend and refactorization selection

Both the linear-solver backend and KLU in-place refactorization are controlled through `contextvars.ContextVar`, so they can be set for a whole script, scoped to a block, or overridden per call without leaking across threads or nested solves.

- `Opt(linsolver='klu' | 'superlu')` overrides a single solve. The default `linsolver=None` defers to the global selection.
- `set_linsolver('superlu')`, `with linsolver('superlu'):`, and `SOLVERZ_LINSOLVER=superlu` select the backend globally, per block, or at import time. The default is `'klu'`, degrading cleanly to `'superlu'` when `libklu` is absent.
- `set_klu_refactor(False)`, `with klu_refactor(False):`, and `SOLVERZ_KLU_REFACTOR=0` disable in-place refactorization globally, per block, or at import time so every call runs full `klu_factor` / `klu_z_factor` while still reusing `KLUSymbolic`. Both `set_klu_refactor(enabled, min_n=...)` and `with klu_refactor(enabled, min_n=...):` also configure the size threshold `REFACTOR_MIN_N` (default `100`, import-time override `SOLVERZ_KLU_REFACTOR_MIN_N`, readable via `klu_refactor_min_n()`), with `with klu_refactor(..., min_n=...):` scoped through a `ContextVar` so overrides stay isolated across threads and nested blocks.
- `KLUCache(use_refactor=False)`, `PencilCache(use_refactor=False)`, and `lu_decomposition(A, cache=cache, use_refactor=False)` override refactorization for a specific cache or call. Passing an explicit `use_refactor=True` opts in even below `REFACTOR_MIN_N`; passing `refactor_min_n=...` adjusts the per-cache size threshold while still deferring enablement to `klu_refactor_enabled()`.

## Symbolic-cache and CSC buffer safety

KLU separates the symbolic factorization, namely the BTF and AMD ordering that depends only on the sparsity pattern, from the numeric factorization that depends on the values. A Solverz model's Jacobian pattern is invariant for the model's lifetime because the code generator bakes fixed coordinate arrays into the generated `J`, so only the values change with `t`, `y`, and `p`. Diagonal row-scaling, fault hooks that add to an existing entry, and time-series parameters all change values rather than structure. The iteration matrix the solvers factorize, `c*M - J` for a differential-algebraic system or `J` for an algebraic Newton step, therefore also has an invariant pattern, and real and complex shifted pencils of the same pattern share one `KLUSymbolic`.

A `KLUSymbolic` owns the `klu_symbolic*`, cached integer pointer addresses (`_Ap_ptr`, `_Ai_ptr`, `_common_addr`), and private, contiguous, read-only `int32` copies of `indptr`, `indices`, and (when a non-identity maximum-product row matching is active) the permuted row indices `indices_p`. When maximum-product row matching finds the identity permutation (`perm == arange(n)`), `perm` and `gather` are short-circuited to `None` so factor/refactor and solve skip value and RHS permutation altogether; on strictly sorted CSC inputs `common.btf` remains `1` (because SuiteSparse `btf_maxtrans` preserves the diagonal on sorted CSC with full diagonal support), whereas on unsorted CSC inputs `common.btf` is set to `0` so `btf_maxtrans` cannot disturb the diagonal. All C calls pass these private read-only index buffers rather than the caller's arrays. Because `klu_factor`, `klu_refactor`, and `klu_rgrowth` consume `Ax` synchronously before returning and `klu_numeric` stores only its own heap-allocated factors, contiguous float64/complex128 `A.data` is passed directly without copying when `sym.gather is None`; when a non-identity matching is active, values are gathered via a `@njit` kernel into a reusable cache-owned scratch buffer. Thus in-place caller mutations of `A.indptr`, `A.indices`, or `A.data` after `lu_decomposition` can never corrupt a cached symbolic or numeric handle. For read-only index arrays such as those emitted by `UnionPattern` in `PencilCache`, `IterationMatrix`, `ode15s`, `AdamsBDF`, and `_submatrix_gather` in `BlockTriangularSolver` and `PE`, `KLUSymbolic.matches` takes an O(1) read-only buffer-identity fast path that also works on `dill`-deserialized views whose `.base` is `bytes`. Writeable caller arrays are always compared by value so an in-place index mutation is caught immediately.

## Guarded in-place refactorization (`klu_refactor` / `klu_z_refactor`)

When `use_refactor` is enabled and the sparsity pattern matches the cached `KLUSymbolic`, `KLUCache` reuses idle `klu_numeric*` handles in place via `klu_refactor` (real) or `klu_z_refactor` (complex128). Refactorization keeps the pivot sequence chosen by an earlier `klu_factor` / `klu_z_factor`, avoiding pivot search and repeated C heap allocations.

### Ownership and multi-handle safety

`KLUCache` separates real and complex numeric pools (`_real_pool` and `_complex_pool`), each holding idle `_KLUNumericHandle` single-owner RAII wrappers whose `free()` method is strictly idempotent. When a decomposition is created, its `_KLUNumericHandle` is popped from the pool (or freshly allocated via `klu_factor` / `klu_z_factor` when the pool is empty) and owned exclusively by that `klu_decomposition` or `klu_z_decomposition` object. While a decomposition object is alive, its `klu_numeric*` is absent from the cache pool and can never be overwritten or freed by subsequent factorizations, cache resets, or pattern changes. Multiple live factorizations from one cache (for example Radau's simultaneous real and complex stages, or an integrator holding two different `gamma` matrices in one attempt) therefore remain completely independent.

When a decomposition object is finalized, it checks via a `weakref` to its `KLUCache` whether the handle is still healthy (`status == KLU_OK`, finite condition metrics, matching `symbolic`, and matching cache epoch). Healthy handles are returned to the bounded idle pool (`max_pool=4` by default); stale or invalid handles are freed immediately via `klu_free_numeric` / `klu_z_free_numeric`. No strong reference cycle exists between the cache and returned decompositions, so handles recycle deterministically on rebinding or scope exit without waiting for cyclic GC.

### Automatic re-pivoting fallback guards

Because `klu_refactor` skips pivot search, a matrix whose values shift substantially can encounter a zero pivot, severe ill-conditioning, or large off-diagonal pivot growth. `KLUCache` enforces four layered guards and transparently re-pivots with full `klu_factor` / `klu_z_factor` whenever any guard trips:

1. Non-finite input guard. SuiteSparse `klu_refactor` and `klu_rgrowth` return `KLU_OK` even when `Ax` contains `NaN` or `Inf`. Before calling `klu_refactor`, `KLUCache` verifies that all entries of `Ax` are finite; non-finite inputs bypass refactorization without corrupting the pooled handle and fall back to full `klu_factor`, marking the resulting handle non-cacheable.
2. Status guard. `Common.status` is reset to `KLU_OK` before every C call, and both the return value (`ok == 1`) and `Common.status == KLU_OK` are checked immediately afterward. On failure (such as `KLU_SINGULAR` on a zero pivot), the partially overwritten numeric object is freed immediately and the epoch is invalidated.
3. Diagonal condition guard (`klu_rcond` / `klu_z_rcond`). Checks `math.isfinite(rcond) and rcond >= rcond_tol` (default `1e-12`).
4. Pivot-growth guard (`klu_rgrowth` / `klu_z_rgrowth`). Because `klu_rcond` only inspects `diag(U)`, off-diagonal pivot growth can erode several digits of accuracy while `rcond` remains close to `1`. Checking `math.isfinite(rgrowth) and rgrowth >= rgrowth_tol` (default `1e-8`) catches pivot growth immediately.

By default a standalone `KLUCache` checks both `rcond` and `rgrowth` on every refactor (`rcond_check_every=1`, `rgrowth_check_every=1`), eliminating any blind window when no outer step-rejection loop exists. Adaptive and iterative solvers that maintain an outer residual or error-rejection loop and pass `force_check=True` on step rejections and >5x step-size ratio jumps (`IterationMatrix` in default non-legacy mode, `PencilCache`, `Radau`, `ode15s`, `AdamsBDF`, and `PE`) keep `rcond_check_every=1` on every refactor while setting `rgrowth_check_every=5`, avoiding repeated `O(nnz)` `klu_rgrowth` scans on smooth steps of low-fill sparse networks. After a fresh `klu_factor` / `klu_z_factor`, the handle is marked cacheable only if its data are finite and its fresh `rcond` satisfies `rcond_tol`, preventing thrashing on intrinsically ill-conditioned matrices; because fresh `klu_factor` just performed threshold partial pivoting, the `O(nnz)` `klu_rgrowth` check is skipped on fresh factors unless the cache is recovering from a prior `rgrowth` fallback.

### Small-system threshold (`REFACTOR_MIN_N`)

On very small systems (`n < 100`), full `klu_factor` completes in roughly 4 to 10 microseconds, so the fixed Python and C guard cost of `klu_refactor` (finiteness, `klu_rcond`, `klu_rgrowth`, and handle pooling) matches or exceeds the time saved by skipping pivot search. Mirroring `MATCHING_MIN_N`, default caches (`use_refactor=None`) automatically bypass `klu_refactor` and its pooling and guard machinery whenever `n < REFACTOR_MIN_N` (default `100`, configurable via `SOLVERZ_KLU_REFACTOR_MIN_N`, `set_klu_refactor(enabled, min_n=...)`, or `KLUCache(refactor_min_n=...)`), taking a direct `klu_factor` path with zero pool or guard overhead. Empirical crossover measurements across tridiagonal, 5-point real and complex, and network-like (roughly 6 nonzeros per row) matrices show net speedups of 1.26 to 1.57 times at `n = 100` on 2D and network sparsity patterns while maintaining parity on 1D tridiagonal systems, and zero slowdown on tiny `n = 26` to `35` models. Callers that want refactorization on smaller matrices can opt in explicitly with `KLUCache(use_refactor=True)`, `PencilCache(use_refactor=True)`, or `lu_decomposition(..., use_refactor=True)`.

### Diagnostics

Every `KLUCache` exposes lightweight counters on `cache.stats` (`KLUCacheStats`), also accessible via `pencil_cache.stats`:

- `n_analyze`: symbolic analyses performed.
- `n_factor_real`, `n_factor_complex`, `n_factor`: full `klu_factor` / `klu_z_factor` calls.
- `n_refactor_real`, `n_refactor_complex`, `n_refactor`: accepted `klu_refactor` / `klu_z_refactor` hits.
- `n_fallback_status`, `n_fallback_nonfinite`, `n_fallback_rcond`, `n_fallback_rgrowth`, `n_fallback`: automatic re-pivoting fallbacks broken down by cause.
- `n_pattern_reset`: numeric pool resets triggered by a CSC sparsity pattern change.
- `n_total`, `hit_rate`, `last_rcond`, `last_rgrowth`, `as_dict()`, and `reset()`.

## Multi-RHS support

Both `klu_decomposition.solve(b)` and `klu_z_decomposition.solve(b)` accept 1D `(n,)` vectors and 2D `(n, nrhs)` arrays directly in a single call to `klu_solve` / `klu_z_solve` with `nrhs > 1`, without looping in Python. Both C-contiguous and Fortran-contiguous 2D inputs are accepted and converted into column-major (`order="F"`) storage matching SuiteSparse's `B[ldim * nrhs]` layout (with interleaved `(re, im)` float64 pairs for complex128). Dimension mismatches raise `ValueError`, passing a complex right-hand side to real `klu_decomposition` raises `TypeError` (matching `scipy.sparse.linalg.splu`), and `nrhs == 0` returns an empty `(n, 0)` array without calling into C. `solve_into(b, out)` similarly supports zero-allocation 1D C-contiguous `(n,)` and 2D Fortran-contiguous `(n, nrhs)` buffers, using `@njit` gather kernels (with pure-NumPy fallback when Numba is unavailable) and rejecting aliasing between `b` and `out` when a non-identity row matching is active. Both decomposition classes use `__slots__` and direct `c_void_p` integer-address `ctypes` marshalling on the solve and refactor hot paths.

## Ecosystem coverage

Every linear-solve site routes through the backend-aware `lu_decomposition` or `solve` (with a `KLUCache` local to the solver or attached via `model_cache` for all multi-step and iterative solvers), so the whole solver suite honors backend and refactor selection and degrades to SuperLU when needed. This covers `Solverz.integrator` (`Rodas3`, `Rodas4`, `Rodasp`, `Rodas5P`, `ImplicitEuler`, `Trapezoid` via `IterationMatrix`), legacy `Rodas`, `Radau` (real and complex shifted pencils via `PencilCache`), `ode15s`, `AdamsBDF`, `PE`, `backward_euler`, `implicit_trapezoid`, `fdae_solver`, `nr_method`, `BlockTriangularSolver`, `continuous_nr`, `DaeIc`, and the full-decomposition path of `sicnm`. The one place that remains on SuperLU by design is the partial-decomposition path of `sicnm`, which reads explicit `L`, `U`, and permutation factors that KLU does not expose in the same form.

## Accuracy and parity

Under identical step control, the KLU linear-solve result matches SuperLU to machine precision; a 100-step fixed-step run on a stiff network DAE agrees to order `1e-15` in the final state. Guarded `klu_refactor` / `klu_z_refactor` reproduces full `klu_factor` / `klu_z_factor` to machine precision on well-conditioned shifts and automatically re-pivots whenever a pivot vanishes, becomes ill-conditioned, or exhibits significant pivot growth.

KLU's default pivot tolerance (`0.001`) prefers the diagonal, which gives a slightly larger linear-solve residual than SuperLU's partial pivoting, on the order of `1e-7` against `1e-9` on large cases. This is well within solver tolerances and is corrected by the Newton iteration in implicit solvers. On an adaptive run, KLU and SuperLU, or `use_refactor=True` and `use_refactor=False` when pivot orders differ, can take slightly different accepted-step sequences, after which trajectories separate at the tolerance level; this is expected behavior for adaptive step control. For applications that require the per-solve residual to match SuperLU's, `klu_decomposition(A, tol=1.0)` selects partial pivoting.

## Benchmark

Factorization of the iteration matrix `W = c*M - J` from three sparse network-DAE Jacobians, comparing scipy SuperLU against KLU symbolic reuse in four regimes. The production ctypes wrapper meets or slightly beats the no-conversion ceiling, confirming the Python layer adds no measurable overhead.

| n | nnz | SuperLU factor+solve | KLU via a copy-in binding | KLU zero-copy ceiling | Solverz ctypes wrapper |
| --- | --- | --- | --- | --- | --- |
| 10,459 | 97,273 | 3.29 ms | 1.18x | 2.55x | 2.62x |
| 72,196 | 674,793 | 22.94 ms | 0.93x | 2.08x | 2.12x |
| 158,957 | 1,432,859 | 72.68 ms | 1.28x | 2.47x | 2.79x |

End to end, with symbolic ordering cached across steps, KLU reduces dynamic-simulation wall time by a factor of 1.4 to 1.6 on stiff network DAEs, and in-place `klu_refactor` / `klu_z_refactor` further reduces the numeric factorization cost whenever the pivot order remains stable across steps.

## Scope and limits

1. Int32 indices. Matrices with `2^31` or more nonzeros or dimension `2^31` or larger would need KLU's `klu_l_*` / `klu_zl_*` long-integer API; the backend raises `OverflowError` rather than silently truncating, allowing `lu_decomposition` to fall back to SuperLU.
2. Persistent union-pattern assembly is already implemented for `IterationMatrix` (`Solverz/integrator/linalg.py`) and `PencilCache` (`Solverz/solvers/pencil.py`), pairing O(1) read-only pattern checks with pooled `klu_refactor` / `klu_z_refactor`.

## Usage

Install SuiteSparse so that `libklu` is on the loader path: `brew install suite-sparse` on macOS, `conda install -c conda-forge suitesparse`, or the distribution package on Linux. KLU and in-place refactorization are then enabled by default. Set `SOLVERZ_LIBKLU` to a full path if automatic discovery does not find the library. To force SuperLU, pass `Opt(linsolver='superlu')`, call `set_linsolver('superlu')`, use `with linsolver('superlu'):`, or set `SOLVERZ_LINSOLVER=superlu`. To disable in-place refactorization while keeping KLU symbolic reuse, pass `KLUCache(use_refactor=False)` or `PencilCache(use_refactor=False)`, call `set_klu_refactor(False)`, use `with klu_refactor(False):`, or set `SOLVERZ_KLU_REFACTOR=0`.
