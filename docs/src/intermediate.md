(intermediate)=

# Named Intermediates

`Intermediate(name, expr)` declares a quantity that several equations of a model read, and keeps it as one node through construction, differentiation and printing. This page states the defect that a substituted intermediate quantity causes, shows the node in use on a small differential-algebraic equation system, lists the rules a definition must satisfy, and gives the measurements of the printed text, of the differentiation time and of the agreement with the substituted form.

## The defect it removes

A model usually writes an intermediate quantity as a Python local and uses it in several equations. Python substitutes the expression into each of them, so the model that Solverz receives holds one copy of the expression per use. SymPy holds a tree and not a graph, so nothing in the model records that the copies are one quantity. The chain rule then copies the substituted expression again along every path of every derivative, and the printed text of a derivative grows exponentially with the depth of a chain of such quantities. The Jacobian kernels of a model with a few chained intermediate quantities print tens of kilobytes each, and a Numba compile of such a module takes minutes. Print-time `cse`, described in the {ref}`modeling guide <gettingstarted>`, recovers the copies inside one kernel, but it runs after the differentiation has already built them and paid for them.

## The node in use

`Intermediate(name, expr)` takes a name and an expression and returns a node that stands for the expression. Use the node in the equations exactly where the Python local would have stood. The following differential-algebraic equation system has three units and two chained intermediate quantities, `h1` and the saturated `h2` that reads it.

```python
import numpy as np
from Solverz import (Model, Var, Param, Eqn, Ode, Intermediate, Saturation, sin,
                     made_numerical)

m = Model()
m.x1 = Var('x1', [0.1, 0.2, 0.3])
m.x2 = Var('x2', [1.0, 2.0, 3.0])
m.k = Param('k', [0.5, 0.7, 0.9])
m.a = Param('a', [0.5, 1.0, 1.5])
m.u = Param('u', 0.3)

m.h1 = Intermediate('h1', sin(m.x1) * m.x2 + m.a * m.x1)
h2 = Intermediate('h2', m.h1 ** 2 / (1 + m.h1 ** 2) + Saturation(m.h1, 0, 1))

x1v, x2v, av = np.array([0.1, 0.2, 0.3]), np.array([1.0, 2.0, 3.0]), np.array([0.5, 1.0, 1.5])
h1v = np.sin(x1v) * x2v + av * x1v
m.y = Var('y', h1v ** 2 / (1 + h1v ** 2) + np.clip(h1v, 0, 1))

m.f1 = Ode('f1', -m.k * h2 + m.u, m.x1)
m.f2 = Ode('f2', m.h1 * m.x2 - m.x1, m.x2)
m.g = Eqn('g', m.y - h2)

eqs, y0 = m.create_instance()
dae = made_numerical(eqs, y0)
```

A `Model` may hold the node as an attribute, as `m.h1` does here, and it need not, as `h2` shows. An attribute is convenient when several equations read the node, and it changes nothing in the model. The system gains no unknown, no row and no initial value from either form, so `y0` holds `x1`, `x2` and `y`, and the mass matrix is the one that the two `Ode` and the one `Eqn` give.

The residual and the Jacobian are expressed in the named intermediates and in their derivatives, which are named `<name>_d_<var>` and are themselves intermediates. The default module backend computes each definition once per call in shared node functions. With `shared_intermediates=False`, each kernel instead prints its required definitions before its return. The following diagnostic form shows the definitions needed by `d(f1)/d(x1)`.

```python
def inner_J0(a, k, x1, x2):
    """d(f1)/d(x1)"""
    h1 = a*x1 + x2*np.sin(x1)
    h1_d_x1 = a + x2*cos(x1)
    _sz_cse_0 = h1**2 + 1
    _sz_cse_1 = 2*h1_d_x1
    h2_d_x1 = h1_d_x1*SolCF.In(h1, 0, 1) + _sz_cse_1*h1/_sz_cse_0 - _sz_cse_1*h1**3/_sz_cse_0**2
    return -k*h2_d_x1
```

A definition, and the reduced expression that reads it, may be preceded by `_sz_cse_<n>` temporaries of its own, since each is printed through `cse` like any other expression. The head of the inline residual shows the same for `h2`, whose definition repeats `h1**2`.

```python
h1 = a*x1 + x2*np.sin(x1)
_sz_cse_0 = h1**2
h2 = _sz_cse_0/(_sz_cse_0 + 1) + SolCF.Saturation(h1, 0, 1)
_F_[0:3] = -k*h2 + u
```

An equation lists the nodes its right-hand side reads as `Eqn.intermediates`, and the system lists those of every equation together with those of every derivative as `Equations.intermediates`, each once and in dependency order. Here `eqs.EQNs['f1'].intermediates` gives `h1` and `h2`, and `eqs.intermediates` gives `h1`, `h2`, `h1_d_x1`, `h2_d_x1`, `h1_d_x2` and `h2_d_x2`. The symbols of the equation are the true variables and parameters and never a name, so `eqs.EQNs['f1'].SYMBOLS` gives `a`, `k`, `u`, `x1` and `x2`.

## Shared node functions and common subexpressions

With the default `shared_intermediates=True`, `inner_H` computes the nodes needed by the residual into `_H_`. `inner_DH` computes the additional derivative nodes into `_DH_`, and `inner_D2H` computes the additional second-derivative nodes needed by a Hessian-vector product. The wrappers allocate these buffers per call. Compiled dispatchers fill them in dependency order and pass each equation kernel the slices it reads. A dispatcher that needs a node level computes that complete level.

With `cse=True`, the printers also analyze the expressions of one dispatcher together. A repeated subexpression read by two or more kernels becomes a `_sz_shared_<n>` temporary computed once in the dispatcher. A repeated subexpression read only by one kernel remains its local `_sz_cse_<n>`. The inline backend applies the same analysis to the same expressions. `shared_intermediates=False` restores separate definitions in every module kernel and disables this cross-kernel sharing. `cse=False` disables algebraic CSE but leaves node-function sharing enabled.

On the three-layer SolPSDyn data-center model, separate definitions produce 290.3 kB of Jacobian text and take 93.9 seconds to build with an empty Numba cache. Node functions produce 87.2 kB and take 56.7 seconds. Adding shared algebraic temporaries produces 80.7 kB and takes 58.3 seconds in that measurement. Jacobian calls take 222.5, 54.8 and 47.0 microseconds, respectively. A later 20-case batch measures 53.6 seconds for the complete sharing configuration. Compilation and call time must be compared separately.

## Automatic extraction before differentiation

`Model.extract_intermediates(prefix='_ai_')` names repeated subexpressions before differentiation. `Model.create_instance(auto_intermediates=True)` performs that operation during construction. An optional string selects another prefix. Existing named nodes remain. `LoopEqn`, matrix expressions, kernel rows and other unsupported expression forms remain unchanged. Repeating extraction does not create duplicate nodes.

Automatic extraction can improve differentiation and auditing without improving runtime. On a two-unit gfm model, construction and differentiation decrease from 2.44 to 0.45 seconds, while module compilation increases from 28.0 to 36.6 seconds and Jacobian calls increase from 23.6 to 29.6 microseconds. The shared CSE of the substituted derivatives is more compact in this case. Choose extraction for its symbolic structure or audit benefit, and measure runtime separately.

## The rules

The name becomes the local variable of every kernel that reads the node, so it must be a Python identifier that no generated kernel already binds. The internal names such as `y_`, `p_`, `row` and `data`, the names `t`, `out` and `_F_size_`, the stage arguments `y_<n>` of a finite-difference kernel, and every name starting with the reserved prefix `_sz_` are refused at construction. So are the modules and functions the printed kernels call, namely the aliases `np`, `sps` and `SolCF` and the functions and constants the SymPy printers emit bare, such as `cos`, `sqrt`, `abs` and `pi`, since a definition of that name would shadow the call.

For the same reason a name may be neither a variable nor a parameter of the system. This holds even when the clashing variable or parameter is read only by another equation, since the inline `F_` prints every equation of the system into one function. `Eqn` refuses a clash inside one equation, the equation system refuses a clash across equations, and `create_instance` refuses a name that is also a variable, parameter or alias of the model.

One name is bound to one definition across the whole system. Two equations that build `Intermediate('h', k * x ** 2)` separately hold one node, because a name and a definition that are equal give the same object. Two different definitions under one name are refused.

A definition is elementwise. It may hold no `Mat_Mul`, `Diag`, `SpDiag`, `transpose`, `Indexed`, `IndexedBase`, `Sum`, `Idx` or unevaluated `Derivative`, and no matrix parameter, namely a `Param` with `dim=2`. The reason is that an atom hides such a node from `has(Mat_Mul)`, from `has(Diag)` and from the `LoopEqn` body rewriter, each of which finds what it needs by walking the tree. An equation that holds a `Mat_Mul` together with an intermediate raises `NotImplementedError`, and so does a `LoopEqn` whose body holds one.

A substitution into a definition, by `subs` or by `xreplace`, raises `NotImplementedError` rather than leaving a stale definition in silence. Build the intermediate from the substituted expression instead. Replacing the node itself is allowed, so `expr.xreplace({h: other})` works and only a rule that reaches inside the definition raises.

A derivative that holds neither a variable nor an intermediate is returned as the plain expression and not as a named node. This is the constant-slice rule. A derivative in the parameters alone therefore stays a constant slice of the Jacobian, which Solverz evaluates once, and a numeric derivative stays a literal. With `x` a variable and `k` a parameter, the derivative of `Intermediate('g', k * x) - x` by `x` prints as `k - 1`, and that of `Intermediate('c2', 0 * x + 3) - x` prints as `-1`.

For an indexed variable the name of the derivative keeps the index, so that the derivatives by two slices of one variable are two names. `x[0]` gives `h_d_x_i0`, `x[1:3]` gives `h_d_x_s1_3`, `x[:3]` gives `h_d_x_s_3` and `x[-1]` gives `h_d_x_im1`.

## Why the node is an atom

The node is a `Symbol` subclass, an atom, that carries its definition as metadata. A `Function` node with the name and the expression as its arguments gives the same values, and it is much slower. SymPy walks the arguments of every `Function` in `has`, `atoms`, `xreplace`, `sort_key` and, above all, in the `replace` epilogue of `Derivative.__new__`, which runs after every `diff`. With a `Function` node a chain of six such quantities was differentiated in 1.3 s, of which 1.21 s were spent in 1 396 117 tree-walk calls, and a chain of eight took 9.6 s against 5.5 s for the substituted tree it replaces. Nothing descends into an atom, so the walk never reaches the definition and the cost of a differentiation is that of the one definition it differentiates.

Being an atom is guarded in three places. `free_symbols` returns the free symbols of the definition and never the name, so that `Eqn.SYMBOLS` and `derive_derivative` see the true variables. A substitution into the definition raises. A definition may hold no matrix or indexed node.

## The measurement

The chain is `h_i = sin(h_{i-1}) h_{i-1} + h_{i-1}^2 / (1 + h_{i-1}^2)` with `h_0 = x`. The measured quantities are the printed text of `d h_depth / d x` in `pycode` characters and the time of that one differentiation, taken on 2026-09-13 on an Apple M4 laptop. The named text is the sum of the definitions and of the reduced expression, which is what a kernel prints.

| depth | substituted characters | substituted time | named characters | named statements | named time |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 66 | 0.005 s | 72 | 1 | 3.2 ms |
| 2 | 552 | 0.009 s | 202 | 3 | 6.2 ms |
| 3 | 3 330 | 0.016 s | 336 | 5 | 9.4 ms |
| 4 | 17 746 | 0.032 s | 470 | 7 | 12.4 ms |
| 5 | 88 626 | 0.093 s | 604 | 9 | 16.3 ms |
| 6 | 425 010 | 0.338 s | 738 | 11 | 18.3 ms |
| 7 | 1 982 002 | 1.457 s | 872 | 13 | 21.8 ms |
| 8 | 9 055 794 | 6.493 s | 1 006 | 15 | 25.2 ms |
| 16 | --- | --- | 2 165 | 31 | 47.9 ms |
| 32 | --- | --- | 4 549 | 63 | 101.3 ms |
| 64 | --- | --- | 9 317 | 127 | 197.5 ms |
| 128 | --- | --- | 19 270 | 255 | 400.6 ms |

The SymPy caches were cleared before every differentiation, so that no derivative memo was warm, and the named time is the smallest of three runs. The named text grows by 134 characters per level and the named time by about 3 ms per level, while the substituted text grows by a factor of about 4.6 per level.

## Agreement with the substituted form

The three-unit system above was built twice, once with the two nodes and once with the expressions substituted, and both were compiled with the inline backend and `make_hvp=True`. At the initial point the residuals agree within 3.0e-17 and at a perturbed point they are bit-identical. The Jacobian is bit-identical at the initial point and agrees within 2.3e-18 at the perturbed point, where 80 of its 81 entries are bit-identical. The Hessian-vector product agrees within 1.9e-16. Both Jacobians store 21 nonzeros. Against central finite differences the named Jacobian agrees within 3.8e-11.

The module backend and the inline backend of the named model agree bit for bit in the residual and in the Jacobian, because both printers print each definition as its own expression and name its temporaries from `_sz_cse_0`.

## The one side effect

Where an author multiplies a quantity back out, the substituted form cancels the product and the named form does not. Take `md = Intermediate('md', (3*w + 1)/v)` with the two equations `e1 = v*md - 2` and `e2 = w - md`. In the substituted model SymPy cancels `v*(.../v)` while the equation is being built, so `e1` does not read `v` at all and the Jacobian has no `e1` by `v` block. In the named model the product rule gives `de1/dv = md + md_d_v*v`, which evaluates to 0.0. The substituted model therefore has three Jacobian blocks and 6 stored nonzeros, the named model has four blocks and 8 stored nonzeros, and the Jacobian values are identical entry for entry. The effect is a larger sparsity pattern and never a wrong value, and its price is that a linear solver factorizes a few more entries.

## Not covered

A `LoopEqn` body may hold no intermediate, and an intermediate may not be matrix-valued. The Hessian-vector product keeps the two symmetric second derivatives of a definition as separate nodes. Precompiled kernel rows are opaque and do not support Hessian-vector products. See {ref}`kernel_eqn` for device kernels and shared assembly across cases.
