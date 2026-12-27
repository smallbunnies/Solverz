"""Logical finite reductions shared by loop kernels and structural AD."""
from __future__ import annotations

from itertools import combinations
import math

import numpy as np
import sympy as sp
from scipy.sparse import csr_array


class Reduce(sp.Expr):
    """One additive reduction with one lexical binder and inclusive bounds.

    Keep reductions as expressions, so arithmetic, function calls and other
    reductions can contain them. There is no storage format or traversal
    decision here. The user-facing notation and interchange format stay Sum.
    """

    is_commutative = True

    def __new__(cls, body, index, lo, hi):
        if not isinstance(index, (sp.Idx, sp.Symbol)):
            raise NotImplementedError(f"LoopEqn Sum requires an index, got {index}")
        lo, hi = sp.sympify(lo), sp.sympify(hi)
        if not isinstance(lo, sp.Integer) or not isinstance(hi, sp.Integer):
            raise NotImplementedError(
                f"LoopEqn Sum requires static integer bounds, got {(index, lo, hi)}")
        if hi < lo - 1:
            raise NotImplementedError(
                f"LoopEqn Sum has reversed bounds: {(index, lo, hi)}")
        return sp.Expr.__new__(cls, sp.sympify(body), index, lo, hi)

    @property
    def body(self):
        return self.args[0]

    @property
    def limit(self):
        return self.args[1:]

    @property
    def free_symbols(self):
        return self.body.free_symbols - {self.limit[0]}

    def _eval_derivative(self, symbol):
        # The domain is independent of the state. Keep the binding even if
        # the differentiated body no longer depends on the bound index.
        derivative = self.body.diff(symbol)
        if derivative == 0:
            return sp.S.Zero
        return Reduce(derivative, *self.limit)

    @classmethod
    def from_sum(cls, body, *limits):
        # SymPy stores the innermost limit first, including flattened sums.
        for limit in limits:
            body = cls(body, *limit)
        return body


def lower_reductions(expr):
    """Normalize every Sum, including those underneath arbitrary arithmetic."""
    if not expr.has(sp.Sum):
        return expr
    return expr.replace(sp.Sum, Reduce.from_sum)


def as_sums(expr):
    """Restore the compatibility expression after differentiating the core."""
    if not expr.has(Reduce):
        return expr
    return expr.replace(Reduce, lambda body, *limit: sp.Sum(body, limit))


def zero_preserving_arg(node):
    """Return the argument whose zero implies zero output, if known."""
    if isinstance(node, sp.Pow) and node.exp.is_positive is True:
        return node.base
    if (isinstance(node, sp.Function) and len(node.args) == 1
            and node.func.__name__ in ('sin', 'tan', 'sinh', 'tanh', 'Abs', 'abs')):
        return node.args[0]
    return None


# A clause is a conjunction of binary Boolean relations. Axes 0 and 1
# represent residual rows and derivative columns. A one-element constant
# axis represents unary restrictions, e.g. the nonempty rows of a matrix.
_ROW, _COL, _ONE = 0, 1, 2


def _restrict(clause, a, b, relation):
    """Intersect constraints on the same axes; return False on empty support."""
    if a > b:
        a, b, relation = b, a, relation.T
    if (a, b) in clause:
        relation = clause[a, b].minimum(relation)
    if not relation.nnz:
        return False
    clause[a, b] = relation
    return True


def _project(clause, axis):
    """Eliminate one bound index using Boolean sparse matrix products.

    A chain R(i,j) & S(j,k) becomes (R @ S)(i,k). For a higher-degree
    join every pair of neighbors must have a common witness. Keeping those
    pairwise constraints can overestimate support, but never loses a valid
    contribution. Independent, unused domains require no enumeration.
    """
    out, neighbors = {}, {}
    for (a, b), relation in clause.items():
        if b == axis:
            neighbors[a] = relation
        elif a == axis:
            neighbors[b] = relation.T
        else:
            out[a, b] = relation
    if len(neighbors) == 1:
        a, r = next(iter(neighbors.items()))
        if a != _ONE:
            mask = csr_array((np.diff(r.tocsr().indptr) > 0)[:, None])
            if not _restrict(out, a, _ONE, mask):
                return None
    for (a, r), (b, s) in combinations(neighbors.items(), 2):
        if not _restrict(out, a, b, r @ s.T):
            return None
    return out


def _union(clauses):
    """Merge disjunctions on identical axes before combining further factors."""
    pairs, more = {}, []
    for clause in clauses:
        if not clause:
            return [{}]  # one unrestricted alternative covers the domain
        if len(clause) == 1:
            (axes, matrix), = clause.items()
            pairs[axes] = (pairs[axes].maximum(matrix) if axes in pairs else matrix)
        else:
            more.append(clause)
    return [{axes: matrix} for axes, matrix in pairs.items()] + more


def _intersection(left, right):
    out = []
    for a in left:
        for b in right:
            child = a.copy()
            if all(_restrict(child, u, v, m) for (u, v), m in b.items()):
                out.append(child)
    return _union(out)


def _is_integral_float_array(arr):
    """True when arr is a floating array of finite int64-representable integers."""
    if not np.issubdtype(arr.dtype, np.floating):
        return False
    if not arr.size:
        return True
    first = arr.flat[0]
    if not np.isfinite(first) or first != np.floor(first):
        return False
    if not (np.all(np.isfinite(arr)) and np.all(arr == np.floor(arr))):
        return False
    i64 = np.iinfo(np.int64)
    return not (arr.min() < i64.min or arr.max() >= float(i64.max))


def _as_int_gather(value):
    """Return a 1-D int64 array for integer or exact integral float values."""
    if value is None:
        return None
    arr = np.asarray(value).reshape(-1)
    if np.issubdtype(arr.dtype, np.integer):
        return arr.astype(np.int64, copy=False)
    if _is_integral_float_array(arr):
        return arr.astype(np.int64)
    return None


def _index(expr, domains, var_map):
    """Resolve one static axis, including offsets and composed integer gathers."""
    from Solverz.equation.param import ParamBase, TimeSeriesParam

    if isinstance(expr, sp.Integer):
        return _ONE, np.array([int(expr)], dtype=np.int64)
    if isinstance(expr, (sp.Idx, sp.Symbol)) and expr.name in domains:
        axis, lo, stop = domains[expr.name]
        return axis, np.arange(lo, stop, dtype=np.int64)
    if isinstance(expr, sp.Indexed) and len(expr.indices) == 1:
        obj = var_map.get(expr.base.name)
        if (not isinstance(obj, ParamBase) or isinstance(obj, TimeSeriesParam)
                or obj.triggerable or obj.dim != 1):
            return None
        gather = _as_int_gather(obj.v)
        if gather is None:
            return None
        inner = _index(expr.indices[0], domains, var_map)
        if inner is None:
            return None
        axis, offsets = inner
        if offsets.size and (int(offsets.min()) < 0 or int(offsets.max()) >= gather.size):
            raise IndexError(
                f"LoopEqn index gather {expr}: index {expr.indices[0]} "
                f"outside axis of length {gather.size}")
        return axis, gather[offsets]
    if isinstance(expr, (sp.Add, sp.Mul)):
        operands = [_index(arg, domains, var_map) for arg in expr.args]
        if any(o is None for o in operands):
            return None
        axes = {a for a, _ in operands} - {_ONE}
        if len(axes) > 1:
            return None
        op = np.add if expr.is_Add else np.multiply
        values = operands[0][1]
        for _, arg in operands[1:]:
            values = op(values, arg)
        return next(iter(axes), _ONE), values
    return None


def check_sparse_read(node, bounds, outer, n_outer, var_map, shape):
    """Check all static nested subscripts before enabling a CSR traversal."""
    if n_outer <= 0 or any(int(lo) > int(hi) for lo, hi in bounds.values()):
        return
    env = {outer: (_ROW, 0, n_outer)}
    for name, (lo, hi) in bounds.items():
        env[name] = len(env) + 2, int(lo), int(hi) + 1
    for index, extent in zip(node.indices, shape):
        axis = _index(index, env, var_map)
        if axis is None:
            raise NotImplementedError(
                f"LoopEqn nested sparse read {node} requires a static axis map")
        values = axis[1]
        if values.size and (values.min() < 0 or values.max() >= extent):
            raise IndexError(f"LoopEqn nested sparse read {node}: index {index} "
                             f"outside axis of length {extent}")


def _target_shape(obj):
    """Return the indexable array shape of a Var or ParamBase, or None."""
    from Solverz.equation.param import ParamBase
    from Solverz.variable.ssymbol import Var

    if isinstance(obj, Var):
        arr = obj.value
    elif isinstance(obj, ParamBase):
        arr = obj.v
    else:
        return None
    if arr is None:
        return None
    shape = getattr(arr, 'shape', None)
    if shape is None:
        shape = np.asarray(arr).shape
    return shape if len(shape) > 0 else None


def _affine_step_and_dense(expr, env, lo):
    """Return ``(step, is_dense_affine)`` for ``expr`` over ``env``.

    ``step`` divides every reachable difference ``expr - constant``.
    ``is_dense_affine`` is True only when ``expr`` is a linear combination of
    distinct active axes whose coefficients all have magnitude ``step``, so
    ``range(lo, hi + 1, step)`` is the exact image (no unvisited gaps).
    """
    constant = 0
    step = 0
    coeffs = []
    seen_vars = set()
    linear = True
    for arg in sp.Add.make_args(expr):
        if isinstance(arg, sp.Integer):
            constant += int(arg)
            continue
        if isinstance(arg, (sp.Idx, sp.Symbol)) and arg.name in env:
            if arg.name in seen_vars:
                linear = False
            seen_vars.add(arg.name)
            coeffs.append(1)
            step = math.gcd(step, 1)
            continue
        if isinstance(arg, sp.Mul):
            coeff = 1
            vars_in_mul = []
            for f in arg.args:
                if isinstance(f, sp.Integer):
                    coeff *= int(f)
                elif isinstance(f, (sp.Idx, sp.Symbol)) and f.name in env:
                    vars_in_mul.append(f.name)
                else:
                    return 1, False
            if not vars_in_mul:
                constant += coeff
                continue
            if len(vars_in_mul) != 1 or vars_in_mul[0] in seen_vars:
                linear = False
            else:
                seen_vars.add(vars_in_mul[0])
                coeffs.append(abs(coeff))
            step = math.gcd(step, abs(coeff))
        else:
            return 1, False
    if step <= 0:
        return 1, True
    if step > 1 and (lo - constant) % step != 0:
        return 1, False
    is_dense = linear and all(c == step for c in coeffs)
    return (step if step > 1 else 1), is_dense


def _eval_index_grid(expr, grid, var_map):
    """Evaluate a static index expression over a dict of 1-D int64 axis grids."""
    from Solverz.equation.param import ParamBase, TimeSeriesParam

    def eval_node(node):
        if isinstance(node, sp.Integer):
            return np.array([int(node)], dtype=np.int64)
        if isinstance(node, (sp.Idx, sp.Symbol)) and node.name in grid:
            return grid[node.name]
        if isinstance(node, sp.Indexed) and len(node.indices) == 1:
            obj = var_map.get(node.base.name)
            if (not isinstance(obj, ParamBase) or isinstance(obj, TimeSeriesParam)
                    or obj.triggerable or obj.dim != 1):
                return None
            gather = _as_int_gather(obj.v)
            if gather is None:
                return None
            offsets = eval_node(node.indices[0])
            if offsets is None:
                return None
            if offsets.size and (int(offsets.min()) < 0 or int(offsets.max()) >= gather.size):
                raise IndexError(
                    f"LoopEqn index gather {node}: index {node.indices[0]} "
                    f"outside axis of length {gather.size}")
            return gather[offsets]
        if isinstance(node, (sp.Add, sp.Mul)):
            op = np.add if node.is_Add else np.multiply
            vals = None
            for arg in node.args:
                part = eval_node(arg)
                if part is None:
                    return None
                vals = part if vals is None else op(vals, part)
            return vals
        if isinstance(node, sp.Pow) and isinstance(node.exp, sp.Integer) and int(node.exp) >= 0:
            base = eval_node(node.base)
            if base is None:
                return None
            return np.power(base, int(node.exp))
        return None

    return eval_node(expr)


def _exact_index_values(expr, env, var_map, max_points=4096):
    """Evaluate exact reachable values of a small-domain static index expression."""
    free = sorted(
        s.name for s in expr.free_symbols
        if isinstance(s, (sp.Idx, sp.Symbol)) and s.name in env
    )
    total = 1
    ranges = []
    for name in free:
        _, lo, stop = env[name]
        span = max(0, stop - lo)
        if span == 0:
            return np.empty(0, dtype=np.int64)
        total *= span
        if total > max_points:
            return None
        ranges.append(np.arange(lo, stop, dtype=np.int64))
    if free:
        meshes = np.meshgrid(*ranges, indexing='ij')
        grid = {nm: arr.ravel() for nm, arr in zip(free, meshes)}
    else:
        grid = {}
    return _eval_index_grid(expr, grid, var_map)


def _witness_index_values(expr, env, var_map, max_points=256):
    """Evaluate deterministic reachable witness points (domain corners + neighbors)."""
    free = sorted(
        s.name for s in expr.free_symbols
        if isinstance(s, (sp.Idx, sp.Symbol)) and s.name in env
    )
    total = 1
    samples = []
    for name in free:
        _, lo, stop = env[name]
        if stop <= lo:
            return np.empty(0, dtype=np.int64)
        hi = stop - 1
        pts = sorted({lo, hi} | ({lo + 1} if lo + 1 < hi else set())
                     | ({hi - 1} if hi - 1 > lo else set()))
        total *= len(pts)
        if total > max_points:
            # Fall back to just endpoints (lo, hi) when many axes appear.
            pts = [lo] if lo == hi else [lo, hi]
        samples.append(np.array(pts, dtype=np.int64))
    prod = 1
    for s in samples:
        prod *= s.size
    if prod > max_points:
        return None
    if free:
        meshes = np.meshgrid(*samples, indexing='ij')
        grid = {nm: arr.ravel() for nm, arr in zip(free, meshes)}
    else:
        grid = {}
    return _eval_index_grid(expr, grid, var_map)


def _active_env_syms(expr, env):
    """Return the set of active loop index names referenced by ``expr``."""
    return {
        s.name for s in expr.free_symbols
        if isinstance(s, (sp.Idx, sp.Symbol)) and s.name in env
    }


def _index_bounds_ex(expr, env, var_map):
    """Return ``(min_val, max_val, bounds_attained, range_dense)`` or None.

    ``bounds_attained`` is True only when both ``min_val`` and ``max_val`` are
    genuinely attained by reachable loop-index tuples (so an interval violation
    is a proven out-of-bounds read rather than an interval over-approximation).
    ``range_dense`` is True only when every integer in ``range(min_val,
    max_val + 1, step)`` (with ``step`` from ``_affine_step_and_dense``) is
    attained, so indexing a gather array over that slice hits no unvisited gap.
    """
    part = _index(expr, env, var_map)
    if part is not None:
        values = part[1]
        if not values.size:
            return None
        lo, hi = int(values.min()), int(values.max())
        _, dense = _affine_step_and_dense(expr, env, lo)
        return lo, hi, True, dense
    if isinstance(expr, sp.Indexed) and len(expr.indices) == 1:
        from Solverz.equation.param import ParamBase, TimeSeriesParam

        obj = var_map.get(expr.base.name)
        if (not isinstance(obj, ParamBase) or isinstance(obj, TimeSeriesParam)
                or obj.triggerable or obj.dim != 1):
            return None
        gather = _as_int_gather(obj.v)
        if gather is None:
            return None
        inner = _index_bounds_ex(expr.indices[0], env, var_map)
        if inner is None:
            return None
        lo, hi, inner_attained, inner_dense = inner
        if lo < 0 or hi >= gather.size:
            if inner_attained:
                raise IndexError(
                    f"LoopEqn index gather {expr}: index {expr.indices[0]} "
                    f"outside axis of length {gather.size}")
            exact_off = _exact_index_values(expr.indices[0], env, var_map)
            if exact_off is not None:
                if not exact_off.size:
                    return None
                if int(exact_off.min()) < 0 or int(exact_off.max()) >= gather.size:
                    raise IndexError(
                        f"LoopEqn index gather {expr}: index {expr.indices[0]} "
                        f"outside axis of length {gather.size}")
                vals = gather[exact_off]
                return int(vals.min()), int(vals.max()), True, False
            wit_off = _witness_index_values(expr.indices[0], env, var_map)
            if wit_off is not None and wit_off.size:
                if int(wit_off.min()) < 0 or int(wit_off.max()) >= gather.size:
                    raise IndexError(
                        f"LoopEqn index gather {expr}: index {expr.indices[0]} "
                        f"outside axis of length {gather.size}")
            clamped_lo, clamped_hi = max(0, lo), min(gather.size - 1, hi)
            if clamped_lo > clamped_hi:
                return None
            window = gather[clamped_lo:clamped_hi + 1]
            return int(window.min()), int(window.max()), False, False
        step, dense_affine = _affine_step_and_dense(expr.indices[0], env, lo)
        window = gather[lo:hi + 1:step]
        if not window.size:
            return None
        return int(window.min()), int(window.max()), bool(inner_dense and dense_affine), False
    if isinstance(expr, sp.Add):
        terms = {}
        term_syms = {}
        constant = 0
        extra_lo = 0
        extra_hi = 0
        all_attained = True
        all_dense = True
        extra_sym_sets = []
        for arg in expr.args:
            sub = _index(arg, env, var_map)
            if sub is not None:
                axis, values = sub
                if not values.size:
                    return None
                if axis == _ONE:
                    constant += int(values[0])
                else:
                    terms[axis] = terms.get(axis, 0) + values
                    term_syms.setdefault(axis, set()).update(_active_env_syms(arg, env))
            else:
                b = _index_bounds_ex(arg, env, var_map)
                if b is None:
                    return None
                extra_lo += b[0]
                extra_hi += b[1]
                all_attained = all_attained and b[2]
                all_dense = all_dense and b[3]
                extra_sym_sets.append(_active_env_syms(arg, env))
        seen_syms = set()
        disjoint = True
        for sset in (*term_syms.values(), *extra_sym_sets):
            if seen_syms & sset:
                disjoint = False
                break
            seen_syms.update(sset)
        lo = constant + extra_lo + sum(int(v.min()) for v in terms.values())
        hi = constant + extra_hi + sum(int(v.max()) for v in terms.values())
        _, dense_affine = _affine_step_and_dense(expr, env, lo)
        return lo, hi, bool(all_attained and disjoint), bool(all_dense and disjoint and dense_affine)
    if isinstance(expr, sp.Mul):
        lo, hi = 1, 1
        all_attained = True
        seen_syms = set()
        disjoint = True
        for arg in expr.args:
            b = _index_bounds_ex(arg, env, var_map)
            if b is None:
                return None
            sset = _active_env_syms(arg, env)
            if seen_syms & sset:
                disjoint = False
            seen_syms.update(sset)
            all_attained = all_attained and b[2]
            products = (lo * b[0], lo * b[1], hi * b[0], hi * b[1])
            lo, hi = min(products), max(products)
        _, dense_affine = _affine_step_and_dense(expr, env, lo)
        return lo, hi, bool(all_attained and disjoint), bool(disjoint and dense_affine)
    if isinstance(expr, sp.Pow) and isinstance(expr.exp, sp.Integer) and int(expr.exp) >= 0:
        b = _index_bounds_ex(expr.base, env, var_map)
        if b is None:
            return None
        exp = int(expr.exp)
        if exp == 0:
            return 1, 1, True, True
        if exp == 1:
            return b
        p0, p1 = b[0] ** exp, b[1] ** exp
        if exp % 2 == 0 and b[0] <= 0 <= b[1]:
            step, _ = _affine_step_and_dense(expr.base, env, b[0])
            zero_hit = b[3] and (b[0] % step == 0)
            return 0, max(p0, p1), bool(b[2] and zero_hit), False
        lo, hi = (p0, p1) if p0 <= p1 else (p1, p0)
        return lo, hi, b[2], False
    return None


def _index_bounds(expr, env, var_map):
    """Return (min_val, max_val) over all reachable static index combinations."""
    res = _index_bounds_ex(expr, env, var_map)
    return None if res is None else (res[0], res[1])


def check_loop_reads(body, outer, n_outer, var_map):
    """Validate static indices of reachable Var/Param reads in a LoopEqn body."""
    if n_outer <= 0:
        return
    stack = [(body, {outer: (_ROW, 0, n_outer)})]
    while stack:
        node, env = stack.pop()
        if isinstance(node, Reduce):
            dummy, lo, hi = node.limit
            if dummy.name in env:
                raise NotImplementedError(
                    f"LoopEqn Sum requires distinct active index names, got {dummy}")
            if int(lo) > int(hi):
                continue
            axis = len(env) + 2
            stack.append((node.body, {**env, dummy.name: (axis, int(lo), int(hi) + 1)}))
            continue
        if isinstance(node, sp.Indexed):
            obj = var_map.get(node.base.name)
            shape = _target_shape(obj)
            if shape is not None and len(node.indices) == len(shape):
                for index, extent in zip(node.indices, shape):
                    res = _index_bounds_ex(index, env, var_map)
                    if res is not None and (res[0] < 0 or res[1] >= extent):
                        if res[2]:
                            raise IndexError(
                                f"LoopEqn read {node}: index {index} "
                                f"outside axis of length {extent}")
                        exact = _exact_index_values(index, env, var_map)
                        if exact is not None:
                            if exact.size and (int(exact.min()) < 0 or int(exact.max()) >= extent):
                                raise IndexError(
                                    f"LoopEqn read {node}: index {index} "
                                    f"outside axis of length {extent}")
                            continue
                        wit = _witness_index_values(index, env, var_map)
                        if wit is not None and wit.size and (
                            int(wit.min()) < 0 or int(wit.max()) >= extent
                        ):
                            raise IndexError(
                                f"LoopEqn read {node}: index {index} "
                                f"outside axis of length {extent}")
            stack.extend((ix, env) for ix in node.indices)
            continue
        stack.extend((arg, env) for arg in node.args)


check_nested_reads = check_loop_reads


def _shifted_delta(expr, env, var_map, n_diff):
    """Support of a bounded stencil x[i + k], including integer strides.

    Project the offsets onto the anchor axis, preferentially the equation
    row. Further sparse constraints can narrow the result. A coupled
    offset with no static map stays unrestricted.
    """
    terms = {}
    constant = 0
    for arg in sp.Add.make_args(expr):
        part = _index(arg, env, var_map)
        if part is None:
            return [{}]
        axis, values = part
        if axis == _ONE:
            constant += int(values[0])
        else:
            terms[axis] = terms.get(axis, 0) + values
    if len(terms) != 2 or _COL in terms:
        return [{}]
    anchor, other = sorted(terms)
    values = terms[anchor] + constant
    shifts = np.unique(terms[other])
    cols = (values[:, None] + shifts).ravel()
    rows = np.repeat(np.arange(len(values)), len(shifts))
    valid = (cols >= 0) & (cols < n_diff)
    matrix = csr_array((np.ones(valid.sum(), dtype=bool),
                        (rows[valid], cols[valid])), shape=(len(values), n_diff))
    out = {}
    return [out] if _restrict(out, anchor, _COL, matrix) else []


def _incidence(values, extent):
    """One true entry per position, with repeats mapping to one column."""
    return csr_array((np.ones(len(values), dtype=bool), values,
                      np.arange(len(values) + 1)), shape=(len(values), extent))


def _relation(left, right, pattern=None):
    """Read a Boolean sparse pattern or the equality relation on two axes."""
    if left is None or right is None:
        return [{}]
    a, x = left
    b, y = right
    if pattern is not None:
        if ((x.size and (int(x.min()) < 0 or int(x.max()) >= pattern.shape[0]))
                or (y.size and (int(y.min()) < 0 or int(y.max()) >= pattern.shape[1]))):
            raise IndexError(
                f"LoopEqn sparse read index outside pattern shape {pattern.shape}")
    if a == b:
        mask = (x == y if pattern is None
                else np.asarray(pattern[x, y]).reshape(-1))
        if not mask.any():
            return []
        return [{}] if a == _ONE else [{(a, _ONE): csr_array(mask[:, None])}]
    if pattern is None:
        # Match distinct values instead of sizing an identity by max(index).
        labels, codes = np.unique(np.concatenate((x, y)), return_inverse=True)
        mat = (_incidence(codes[:len(x)], len(labels))
               @ _incidence(codes[len(x):], len(labels)).T)
    else:
        mat = pattern[x, :][:, y]
    out = {}
    return [out] if _restrict(out, a, b, mat) else []


def reduction_sparsity(expr, outer, diff, var_map, n_outer, n_diff):
    """Project sparse reads and derivative deltas through all reductions.

    No variable values or numerical matrix entries enter this analysis.
    A missing rule weakens only the corresponding constraint. For example,
    an unknown scalar factor cannot erase the delta in its product.
    """
    from Solverz.equation.param import ParamBase

    if n_outer <= 0 or n_diff <= 0:
        return
    patterns = {}
    domains = {outer.name: (_ROW, 0, n_outer), diff.name: (_COL, 0, n_diff)}

    def visit(node, env):
        if isinstance(node, Reduce):
            index, lo, hi = node.limit
            if hi < lo:
                return []
            if index.name in env:
                raise NotImplementedError(
                    f"LoopEqn Sum requires distinct active index names, got {index}")
            axis = len(env) + 1
            inner = {**env, index.name: (axis, int(lo), int(hi) + 1)}
            projected = (_project(c, axis) for c in visit(node.body, inner))
            return _union(c for c in projected if c is not None)
        if isinstance(node, sp.Add):
            return _union(c for arg in node.args for c in visit(arg, env))
        if isinstance(node, sp.Mul):
            clauses = [{}]
            for arg in node.args:
                clauses = _intersection(clauses, visit(arg, env))
                if not clauses:
                    break
            return clauses
        if isinstance(node, sp.KroneckerDelta):
            a, b = node.args[:2]
            left, right = _index(a, env, var_map), _index(b, env, var_map)
            if a == diff and right is None:
                return _shifted_delta(b, env, var_map, n_diff)
            if b == diff and left is None:
                return _shifted_delta(a, env, var_map, n_diff)
            return _relation(left, right)
        if isinstance(node, sp.Indexed) and len(node.indices) == 2:
            name = node.base.name
            obj = var_map.get(name)
            if isinstance(obj, ParamBase) and obj.sparse:
                if name not in patterns:
                    mat = obj.v.tocsr(copy=True)
                    mat.sum_duplicates()
                    mat.data = np.ones(mat.nnz, dtype=bool)
                    patterns[name] = mat
                x, y = (_index(i, env, var_map) for i in node.indices)
                return _relation(x, y, patterns[name])
        child = zero_preserving_arg(node)
        if child is not None:
            return visit(child, env)
        return [] if node == 0 else [{}]

    for clause in visit(lower_reductions(expr), domains):
        rows = clause.get((_ROW, _ONE))
        cols = clause.get((_COL, _ONE))
        pair = clause.get((_ROW, _COL))
        if pair is not None:
            if rows is not None:
                pair = pair.multiply(rows)
            if cols is not None:
                pair = pair.multiply(cols.T)
            coords = pair.tocoo()
            yield coords.row, coords.col
        else:
            r = rows.nonzero()[0] if rows is not None else np.arange(n_outer)
            c = cols.nonzero()[0] if cols is not None else np.arange(n_diff)
            yield np.tile(r, len(c)), np.repeat(c, len(r))
