"""Phase 0 smoke tests for ``LoopEqn`` — declare an equation as a
parameterised scalar template that prints to a Python ``for``-loop in
the generated ``inner_F`` / ``inner_J`` code.

The substrate for the body of a ``LoopEqn`` is **sympy's native
``IndexedBase`` + ``Idx`` + ``Sum``**, NOT Solverz's own
``IdxVar``/``IdxPara`` (those are opaque to sympy ``subs`` /
``Sum.doit()``, see ``PHASE0_FINDINGS.md`` Iteration 0).
The user provides a ``var_map`` linking each ``IndexedBase`` name to a
real Solverz ``Var`` / ``Param``. Solverz's printer translates the
``IndexedBase`` references back to concrete Var/Param accesses at
code-gen time, and replaces ``Sum`` nodes with Python ``for``-loops.
"""

import contextlib
import importlib
import os
import sys
import tempfile
import uuid
import warnings

import numpy as np
import sympy as sp
from scipy.sparse import csc_array

from Solverz import (
    Abs, Eqn, Idx, LoopEqn, Mat_Mul, Model, Param, Sign, Sum, Var,
    cos, heaviside, made_numerical, module_printer, nr_method, sin,
)


_LOOPEQN_TEST_TEMPDIRS = []


def _mdl_from_module(spf, y0, jit: bool = False):
    """Drop-in replacement for ``made_numerical(spf, y0, sparse=True)`` for
    LoopEqn tests: renders ``spf`` with ``module_printer(jit=jit)`` into a
    unique tempdir, imports the generated module, and returns
    ``(mdl, y)`` — the same shape ``made_numerical`` produced.

    The inline ``made_numerical`` path rejects LoopEqn (issue #132)
    because it runs Python for-loops at interpreter speed.
    ``jit=False`` renders a plain Python module (no ``@njit``) —
    interpreter-speed but correct — which is what these tests
    exercise. Tempdirs are kept alive for the test session (deleted by
    the OS); cleanup is not critical for a test fixture.
    """
    mod_name = f'_sz_loop_test_{uuid.uuid4().hex[:8]}'
    d = tempfile.mkdtemp()
    _LOOPEQN_TEST_TEMPDIRS.append(d)
    printer = module_printer(spf, y0, mod_name, directory=d, jit=jit)
    printer.render()
    sys.path.insert(0, d)
    mod = importlib.import_module(mod_name)
    return mod.mdl, mod.y


def test_loop_eqn_eps_minimal():
    """Phase 0 minimum smoke test.

    A 3-bus EPS-style current-balance model expressed as a single
    ``LoopEqn``. The math: for each bus ``i``, enforce

        ix[i] - sum_j (G[i, j] * ux[j] - B[i, j] * uy[j]) = 0
        iy[i] - sum_j (G[i, j] * uy[j] + B[i, j] * ux[j]) = 0

    where ``G`` and ``B`` are the real and imaginary parts of the bus
    admittance matrix.  We pin ``ix`` and ``iy`` to known values and
    expect the Newton solve to recover the corresponding ``ux`` / ``uy``.

    The two equations are declared as **two separate** ``LoopEqn``s so
    each emits one ``inner_F`` sub-function with a for-loop body, NOT
    ``2 * nb`` scalar Eqns.

    Stock Solverz 0.8.3 does not have ``LoopEqn`` — this import will
    fail. That ImportError is the first observation in
    ``PHASE0_FINDINGS.md``, and it drives Hypothesis A in step 0.3.
    """
    # The import is the first thing that fails on stock Solverz —
    # putting it inside the function so test discovery still picks up
    # the test file even when LoopEqn is not defined yet.
    from Solverz import LoopEqn  # type: ignore[attr-defined]

    nb = 3
    # G and B are the real / imag parts of a 3-bus admittance matrix
    # WITH non-trivial diagonal shunts — without the shunts, both
    # matrices have zero row sums (the structural ``Y @ 1 = 0``
    # property of a bus-admittance matrix that has no ground branches),
    # which makes the resulting Newton Jacobian rank-deficient.
    G_dense = np.array([
        [ 4.5, -1.0, -3.0],
        [-1.0,  3.5, -2.0],
        [-3.0, -2.0,  5.5],
    ])
    B_dense = np.array([
        [ 0.7, -0.2, -0.3],
        [-0.2,  0.6, -0.2],
        [-0.3, -0.2,  0.6],
    ])

    # A known voltage profile we want the Newton solve to recover.
    ux_target = np.array([1.0,  0.95, 0.92])
    uy_target = np.array([0.0, -0.05, -0.02])
    # The corresponding current injections that the equations enforce.
    ix_pin = G_dense @ ux_target - B_dense @ uy_target
    iy_pin = G_dense @ uy_target + B_dense @ ux_target

    m = Model()
    m.ux = Var('ux', np.ones(nb))           # flat-start initial guess
    m.uy = Var('uy', np.zeros(nb))
    # Use DENSE matrix params for the Phase 0 prototype — sparse
    # CSC printing is a separate concern that can be addressed in 0.4.x.
    m.G = Param('G', G_dense, dim=2, sparse=False)
    m.B = Param('B', B_dense, dim=2, sparse=False)
    m.ix_pin = Param('ix_pin', ix_pin)
    m.iy_pin = Param('iy_pin', iy_pin)

    # === Build the LoopEqn body using sympy native primitives ===
    i, j = sp.Idx('i'), sp.Idx('j')
    ux_sym = sp.IndexedBase('ux')
    uy_sym = sp.IndexedBase('uy')
    G_sym = sp.IndexedBase('G')
    B_sym = sp.IndexedBase('B')
    ix_pin_sym = sp.IndexedBase('ix_pin')
    iy_pin_sym = sp.IndexedBase('iy_pin')

    # Body for the real-part current balance row i:
    #   ix_pin[i] - sum_j (G[i, j] * ux[j] - B[i, j] * uy[j])
    body_re = ix_pin_sym[i] - sp.Sum(
        G_sym[i, j] * ux_sym[j] - B_sym[i, j] * uy_sym[j],
        (j, 0, nb - 1),
    )

    body_im = iy_pin_sym[i] - sp.Sum(
        G_sym[i, j] * uy_sym[j] + B_sym[i, j] * ux_sym[j],
        (j, 0, nb - 1),
    )

    var_map = {
        'ux': m.ux, 'uy': m.uy,
        'G': m.G, 'B': m.B,
        'ix_pin': m.ix_pin, 'iy_pin': m.iy_pin,
    }

    m.eqn_re = LoopEqn(
        'eqn_re',
        outer_index=i,
        n_outer=nb,
        body=body_re,
        var_map=var_map,
    )
    m.eqn_im = LoopEqn(
        'eqn_im',
        outer_index=i,
        n_outer=nb,
        body=body_im,
        var_map=var_map,
    )

    # === Stage 1: create_instance ===
    spf, y0 = m.create_instance()

    # === Stage 2: made_numerical ===
    mdl, y0 = _mdl_from_module(spf, y0)

    # === Stage 3: F evaluation at flat-start ===
    F_val = mdl.F(y0, mdl.p)
    assert F_val.shape == (2 * nb,)
    # At flat-start ux=1, uy=0:
    #   F_re[i] = ix_pin[i] - (G @ 1 - B @ 0)[i] = ix_pin[i] - G.sum(axis=1)[i]
    #   F_im[i] = iy_pin[i] - (G @ 0 + B @ 1)[i] = iy_pin[i] - B.sum(axis=1)[i]
    expected_F_re = ix_pin - G_dense.sum(axis=1)
    expected_F_im = iy_pin - B_dense.sum(axis=1)
    np.testing.assert_allclose(
        F_val,
        np.concatenate([expected_F_re, expected_F_im]),
        atol=1e-12,
    )

    # === Stage 4: Newton solve ===
    sol = nr_method(mdl, y0)
    np.testing.assert_allclose(sol.y['ux'], ux_target, atol=1e-8)
    np.testing.assert_allclose(sol.y['uy'], uy_target, atol=1e-8)


def test_loop_eqn_eps_dyn_with_var_residual():
    """Phase 0.4.1: outer-index Var residual term (identity Jacobian).

    The actual SolMuseum ``eps_network.mdl(dyn=True)`` model
    (``SolMuseum/ae/eps_network.py:88-97``) writes the rectangular
    current-balance row as

        ``ix[i] - sum_j (G[i,j] * ux[j] - B[i,j] * uy[j]) = 0``

    where **``ix`` is a Var**, NOT a parameter. Differentiating
    ``ix[i]`` w.r.t. ``ix[k]`` produces ``KroneckerDelta(i, k)`` — i.e.
    the per-(eqn-row, var-col) Jacobian block is the identity matrix.

    Phase 0 minimum doesn't handle this (only handles the simpler
    ``±IndexedBase[outer, k]`` → ``±Para(dim=2)`` pattern). This test
    drives the next translator extension.

    Setup: keep ``ix_pin`` and ``iy_pin`` as Params for the bus-side
    forcing, but introduce ``ix`` and ``iy`` as Vars whose residual is
    ``ix[i] - (the right-hand side)``. Add two extra "anchor" Eqns
    that enforce ``ix == ix_pin`` and ``iy == iy_pin`` so the system is
    square (4*nb equations in 4*nb variables).
    """
    from Solverz import LoopEqn

    nb = 3
    G_dense = np.array([
        [ 4.5, -1.0, -3.0],
        [-1.0,  3.5, -2.0],
        [-3.0, -2.0,  5.5],
    ])
    B_dense = np.array([
        [ 0.7, -0.2, -0.3],
        [-0.2,  0.6, -0.2],
        [-0.3, -0.2,  0.6],
    ])

    ux_target = np.array([1.0, 0.95, 0.92])
    uy_target = np.array([0.0, -0.05, -0.02])
    ix_pin = G_dense @ ux_target - B_dense @ uy_target
    iy_pin = G_dense @ uy_target + B_dense @ ux_target

    m = Model()
    m.ux = Var('ux', np.ones(nb))
    m.uy = Var('uy', np.zeros(nb))
    m.ix = Var('ix', np.zeros(nb))   # NEW — Var, not Param
    m.iy = Var('iy', np.zeros(nb))   # NEW — Var, not Param
    m.G = Param('G', G_dense, dim=2, sparse=False)
    m.B = Param('B', B_dense, dim=2, sparse=False)
    m.ix_pin = Param('ix_pin', ix_pin)
    m.iy_pin = Param('iy_pin', iy_pin)

    i, j = sp.Idx('i'), sp.Idx('j')
    ux_sym = sp.IndexedBase('ux')
    uy_sym = sp.IndexedBase('uy')
    ix_sym = sp.IndexedBase('ix')
    iy_sym = sp.IndexedBase('iy')
    G_sym = sp.IndexedBase('G')
    B_sym = sp.IndexedBase('B')

    body_re = ix_sym[i] - sp.Sum(
        G_sym[i, j] * ux_sym[j] - B_sym[i, j] * uy_sym[j],
        (j, 0, nb - 1),
    )
    body_im = iy_sym[i] - sp.Sum(
        G_sym[i, j] * uy_sym[j] + B_sym[i, j] * ux_sym[j],
        (j, 0, nb - 1),
    )

    var_map = {
        'ux': m.ux, 'uy': m.uy,
        'ix': m.ix, 'iy': m.iy,
        'G': m.G, 'B': m.B,
    }

    m.eqn_re = LoopEqn('eqn_re', outer_index=i, n_outer=nb,
                       body=body_re, var_map=var_map)
    m.eqn_im = LoopEqn('eqn_im', outer_index=i, n_outer=nb,
                       body=body_im, var_map=var_map)

    # Anchor eqns to make the system square: ix == ix_pin, iy == iy_pin.
    m.anchor_ix = Eqn('anchor_ix', m.ix - m.ix_pin)
    m.anchor_iy = Eqn('anchor_iy', m.iy - m.iy_pin)

    spf, y0 = m.create_instance()
    mdl, y0 = _mdl_from_module(spf, y0)

    # F-side smoke: residual at flat-start.
    F_val = mdl.F(y0, mdl.p)
    assert F_val.shape == (4 * nb,)

    # Newton solve.
    sol = nr_method(mdl, y0)
    np.testing.assert_allclose(sol.y['ux'], ux_target, atol=1e-8)
    np.testing.assert_allclose(sol.y['uy'], uy_target, atol=1e-8)
    np.testing.assert_allclose(sol.y['ix'], ix_pin, atol=1e-8)
    np.testing.assert_allclose(sol.y['iy'], iy_pin, atol=1e-8)


def test_loop_eqn_mass_continuity():
    """Phase 0.4.2: 1-D Var inside Sum at inner dummy + 2-D incidence Param.

    Models the heat / gas network mass-continuity equation:

        ``f_inj[node] + sum_p (V_in[node, p] - V_out[node, p]) * m[p] = 0``

    where:

    - ``f_inj[node]`` is a 1-D Param (net injection per node) — Phase 0
      already handles this via the ``IndexedBase('M')[outer]`` 1-D
      Param branch (used in the EPS smoke test).
    - ``m[p]`` is a 1-D Var (pipe mass-flow) accessed at the inner
      sum dummy — this is the NEW pattern.
    - ``V_in[node, p]`` and ``V_out[node, p]`` are 2-D incidence Params
      (1 wherever pipe ``p`` enters / leaves node).

    The Jacobian:

    - ``∂F[node]/∂m[k] = V_in[node, k] - V_out[node, k]``
      → translates to ``Para('V_in', dim=2) - Para('V_out', dim=2)``,
      which JacBlock should classify as a (mutable, but
      free-symbol-only-on-Paras) matrix block. Phase 0 might still
      exercise the constant-matrix path because the result is ``Para
      + (-Para)``, which sympy may simplify.

    Topology (4 nodes, 3 pipes; linear chain):

        f_inj=+6 ─[p0]─→ ─[p1]─→ ─[p2]─→ f_inj=-6
          node 0    node 1    node 2    node 3

    All three nodes other than the sink carry flow 6 (mass conserved).
    The 4-node mass continuity has rank 3 (rows sum to 0), so we use
    ``n_outer = 3`` to skip the redundant 4th row. Square system: 3
    pipe vars, 3 LoopEqn rows.
    """
    from Solverz import LoopEqn

    n_node_eqn = 3   # n_outer for the LoopEqn — skip the redundant 4th
    n_pipe = 3
    V_in_full = np.array([
        [0.0, 0.0, 0.0],   # node 0: no inflow
        [1.0, 0.0, 0.0],   # node 1: pipe 0 in
        [0.0, 1.0, 0.0],   # node 2: pipe 1 in
    ])
    V_out_full = np.array([
        [1.0, 0.0, 0.0],   # node 0: pipe 0 out
        [0.0, 1.0, 0.0],   # node 1: pipe 1 out
        [0.0, 0.0, 1.0],   # node 2: pipe 2 out
    ])
    f_inj_full = np.array([6.0, 0.0, 0.0])

    m = Model()
    m.m_pipe = Var('m_pipe', np.zeros(n_pipe))     # flat-start
    m.V_in = Param('V_in', V_in_full, dim=2, sparse=False)
    m.V_out = Param('V_out', V_out_full, dim=2, sparse=False)
    m.f_inj = Param('f_inj', f_inj_full)

    i, p = sp.Idx('i'), sp.Idx('p')
    f_inj_sym = sp.IndexedBase('f_inj')
    V_in_sym = sp.IndexedBase('V_in')
    V_out_sym = sp.IndexedBase('V_out')
    m_pipe_sym = sp.IndexedBase('m_pipe')

    body_mass = f_inj_sym[i] + sp.Sum(
        (V_in_sym[i, p] - V_out_sym[i, p]) * m_pipe_sym[p],
        (p, 0, n_pipe - 1),
    )
    var_map_mass = {
        'm_pipe': m.m_pipe,
        'V_in': m.V_in,
        'V_out': m.V_out,
        'f_inj': m.f_inj,
    }
    m.mass_eqn = LoopEqn(
        'mass_eqn',
        outer_index=i,
        n_outer=n_node_eqn,
        body=body_mass,
        var_map=var_map_mass,
    )

    spf, y0 = m.create_instance()
    mdl, y0 = _mdl_from_module(spf, y0)

    sol = nr_method(mdl, y0)
    m_target = np.array([6.0, 6.0, 6.0])
    np.testing.assert_allclose(sol.y['m_pipe'], m_target, atol=1e-8)


def test_loop_eqn_single_element_length1():
    """Regression for issue #140: a single-element ``LoopEqn`` over a
    length-1 ``Var`` must render and produce a correct 1x1 identity
    Jacobian block.

    The body ``x[i] - 1`` differentiates to ``KroneckerDelta(i, k)`` →
    ``_LoopJacEye(1)``, a 1x1 matrix derivative. The diff Var has size
    1, so the Jacobian builder classified it as 'scalar', and the
    'scalar'/'matrix' combination previously raised
    ``TypeError("Matrix derivative of scalar variables not supported!")``
    in ``JacBlock.__init__``. A matrix derivative of a length-1 Var is
    now reclassified as a 1-element vector so the block flows through
    the same vector/matrix path as the n>=2 case (which always
    rendered).
    """
    for jit in (False, True):
        m = Model()
        m.x = Var('x', [1.0])
        i = Idx('i', 1)
        m.eqn = LoopEqn('eqn', outer_index=i, body=m.x[i] - 1.0, model=m)
        spf, y0 = m.create_instance()
        assert spf.eqn_size == spf.vsize == 1

        mdl, y = _mdl_from_module(spf, y0, jit=jit)

        # F(x) = x - 1, zero at the flat start x=1.
        F_val = np.array(mdl.F(y, mdl.p)).reshape(-1).copy()
        np.testing.assert_allclose(F_val, [0.0], atol=1e-12)

        # J = d(x-1)/dx = 1, a 1x1 identity block.
        J = mdl.J(y, mdl.p)
        Jd = np.asarray(J.todense()) if hasattr(J, 'todense') else np.asarray(J)
        assert Jd.shape == (1, 1)
        np.testing.assert_allclose(Jd, [[1.0]], atol=1e-12)

        # Newton solves x - 1 = 0 -> x = 1.
        sol = nr_method(mdl, y)
        np.testing.assert_allclose(sol.y['x'], [1.0], atol=1e-10)


def test_loop_eqn_single_element_multiple_vars():
    """Two single-element ``LoopEqn`` devices over distinct length-1
    Vars must each scatter their 1x1 identity block to the correct
    (non-zero) equation/variable address, not collapse onto address 0.
    Guards the sparse-addressing path of the issue #140 fix: the second
    block lives at row 1 / col 1, so a wrong address would make the
    2x2 Jacobian non-identity and the Newton solve diverge or land on
    the wrong root.
    """
    for jit in (False, True):
        m = Model()
        m.x = Var('x', [2.0])
        m.z = Var('z', [5.0])
        i = Idx('i', 1)
        m.eqn_x = LoopEqn('eqn_x', outer_index=i, body=m.x[i] - 1.0, model=m)
        m.eqn_z = LoopEqn('eqn_z', outer_index=i, body=m.z[i] - 3.0, model=m)
        spf, y0 = m.create_instance()
        assert spf.eqn_size == spf.vsize == 2

        mdl, y = _mdl_from_module(spf, y0, jit=jit)

        J = mdl.J(y, mdl.p)
        Jd = np.asarray(J.todense()) if hasattr(J, 'todense') else np.asarray(J)
        np.testing.assert_allclose(Jd, np.eye(2), atol=1e-12)

        sol = nr_method(mdl, y)
        np.testing.assert_allclose(sol.y['x'], [1.0], atol=1e-10)
        np.testing.assert_allclose(sol.y['z'], [3.0], atol=1e-10)


def _build_eps_minimal_model(nb=3):
    """Shared model factory for the Phase 0 minimum + JIT path tests."""
    from Solverz import LoopEqn

    G_dense = np.array([
        [ 4.5, -1.0, -3.0],
        [-1.0,  3.5, -2.0],
        [-3.0, -2.0,  5.5],
    ])
    B_dense = np.array([
        [ 0.7, -0.2, -0.3],
        [-0.2,  0.6, -0.2],
        [-0.3, -0.2,  0.6],
    ])
    ux_target = np.array([1.0, 0.95, 0.92])
    uy_target = np.array([0.0, -0.05, -0.02])
    ix_pin_v = G_dense @ ux_target - B_dense @ uy_target
    iy_pin_v = G_dense @ uy_target + B_dense @ ux_target

    m = Model()
    m.ux = Var('ux', np.ones(nb))
    m.uy = Var('uy', np.zeros(nb))
    m.G = Param('G', G_dense, dim=2, sparse=False)
    m.B = Param('B', B_dense, dim=2, sparse=False)
    m.ix_pin = Param('ix_pin', ix_pin_v)
    m.iy_pin = Param('iy_pin', iy_pin_v)

    i, j = sp.Idx('i'), sp.Idx('j')
    ux_sym = sp.IndexedBase('ux')
    uy_sym = sp.IndexedBase('uy')
    G_sym = sp.IndexedBase('G')
    B_sym = sp.IndexedBase('B')
    ix_pin_sym = sp.IndexedBase('ix_pin')
    iy_pin_sym = sp.IndexedBase('iy_pin')
    body_re = ix_pin_sym[i] - sp.Sum(
        G_sym[i, j] * ux_sym[j] - B_sym[i, j] * uy_sym[j],
        (j, 0, nb - 1),
    )
    body_im = iy_pin_sym[i] - sp.Sum(
        G_sym[i, j] * uy_sym[j] + B_sym[i, j] * ux_sym[j],
        (j, 0, nb - 1),
    )
    var_map = {
        'ux': m.ux, 'uy': m.uy,
        'G': m.G, 'B': m.B,
        'ix_pin': m.ix_pin, 'iy_pin': m.iy_pin,
    }
    m.eqn_re = LoopEqn('eqn_re', outer_index=i, n_outer=nb,
                       body=body_re, var_map=var_map)
    m.eqn_im = LoopEqn('eqn_im', outer_index=i, n_outer=nb,
                       body=body_im, var_map=var_map)

    return m, ux_target, uy_target


def test_loop_eqn_eps_minimal_jit_module():
    """Phase 0.4.3: end-to-end ``module_printer(jit=True)`` path.

    The whole point of LoopEqn is to reduce numba LLVM compile time on
    the IES benchmark. This requires the JIT path to actually work:

    1. ``module_printer(jit=True).render()`` must succeed (no
       ``PrintMethodNotImplementedError`` from sympy's ``pycode`` on
       ``Sum`` over ``Idx``) — handled by emitting a hand-built source
       string for each LoopEqn's ``inner_F<N>`` instead of going
       through the AST + pycode path.

    2. The generated ``@njit(cache=True)``-decorated ``inner_F<N>``
       must contain explicit nested ``for`` loops (NOT Python
       ``sum(...)`` generators, which numba rejects).

    3. The compiled module must produce the same numerical result as
       the inline ``made_numerical`` path: Newton solve converges to
       the analytical answer.

    The eps minimum case has a constant Jacobian (all derivatives are
    bare Params), so ``inner_J`` reduces to ``return _data_`` with the
    full COO data precomputed at module-build time. This is the
    best-case scenario for the JIT path — no runtime Jacobian
    computation, just a constant-data lookup.
    """
    nb = 3
    m, ux_target, uy_target = _build_eps_minimal_model(nb=nb)
    spf, y0 = m.create_instance()

    with tempfile.TemporaryDirectory() as d:
        printer = module_printer(spf, y0, 'phase04_jit_eps',
                                 directory=d, jit=True)
        printer.render()

        sys.path.insert(0, d)
        try:
            import phase04_jit_eps
            mdl = phase04_jit_eps.mdl
            y0_loaded = phase04_jit_eps.y

            sol = nr_method(mdl, y0_loaded)
            np.testing.assert_allclose(sol.y['ux'], ux_target,
                                       atol=1e-8)
            np.testing.assert_allclose(sol.y['uy'], uy_target,
                                       atol=1e-8)

            # Sanity check: the inner_F<N> source must contain an
            # explicit ``for`` loop over the outer index AND the inner
            # sum dummy. If it falls back to a generator expression,
            # numba would reject it long before we get here, but be
            # explicit about what we expect.
            module_path = os.path.join(d, 'phase04_jit_eps',
                                       'num_func.py')
            with open(module_path) as f:
                src = f.read()
            assert 'def inner_F0' in src
            assert 'for i in range(3):' in src
            assert 'for j in range(0, 3):' in src
            assert '_sz_loop_acc_0' in src
            # No generator expression
            assert 'sum(' not in src
        finally:
            sys.path.remove(d)
            for mod_name in list(sys.modules):
                if mod_name.startswith('phase04_jit_eps'):
                    del sys.modules[mod_name]


def test_loop_eqn_sparse_walker_inline():
    """Phase 1 sparse-walker smoke test (inline path).

    Reuses the 3-bus EPS minimum geometry but declares ``G`` and ``B``
    as sparse 2-D ``Param``s. Each current-balance row is a separate
    ``LoopEqn`` whose Sum body contains exactly ONE sparse walker
    (``G`` for the real part, ``B`` for the imag part, split across
    FOUR LoopEqns). The translator should emit CSR-walking code (not
    a dense ``for j in range(0, 3)`` loop), and the generated function
    should close over the CSR arrays via the ``exec`` namespace.

    The expected numerics match the dense test exactly because the
    test matrices have no structural zeros being lost.
    """
    from Solverz import LoopEqn

    nb = 3
    G_dense = np.array([
        [ 4.5, -1.0, -3.0],
        [-1.0,  3.5, -2.0],
        [-3.0, -2.0,  5.5],
    ])
    B_dense = np.array([
        [ 0.7, -0.2, -0.3],
        [-0.2,  0.6, -0.2],
        [-0.3, -0.2,  0.6],
    ])

    ux_target = np.array([1.0,  0.95, 0.92])
    uy_target = np.array([0.0, -0.05, -0.02])
    ix_pin = G_dense @ ux_target - B_dense @ uy_target
    iy_pin = G_dense @ uy_target + B_dense @ ux_target

    m = Model()
    m.ux = Var('ux', np.ones(nb))
    m.uy = Var('uy', np.zeros(nb))
    # Sparse 2-D Params — stored as csc_array in Solverz's default
    # convention. LoopEqn detects these and switches to CSR walking.
    m.G = Param('G', csc_array(G_dense), dim=2, sparse=True)
    m.B = Param('B', csc_array(B_dense), dim=2, sparse=True)
    m.ix_pin = Param('ix_pin', ix_pin)
    m.iy_pin = Param('iy_pin', iy_pin)

    i, j = sp.Idx('i'), sp.Idx('j')
    ux_sym = sp.IndexedBase('ux')
    uy_sym = sp.IndexedBase('uy')
    G_sym = sp.IndexedBase('G')
    B_sym = sp.IndexedBase('B')
    ix_pin_sym = sp.IndexedBase('ix_pin')
    iy_pin_sym = sp.IndexedBase('iy_pin')

    # Keep the original split-sum form as a single-walker regression.
    body_re = (
        ix_pin_sym[i]
        - sp.Sum(G_sym[i, j] * ux_sym[j], (j, 0, nb - 1))
        + sp.Sum(B_sym[i, j] * uy_sym[j], (j, 0, nb - 1))
    )
    body_im = (
        iy_pin_sym[i]
        - sp.Sum(G_sym[i, j] * uy_sym[j], (j, 0, nb - 1))
        - sp.Sum(B_sym[i, j] * ux_sym[j], (j, 0, nb - 1))
    )

    var_map = {
        'ux': m.ux, 'uy': m.uy,
        'G': m.G, 'B': m.B,
        'ix_pin': m.ix_pin, 'iy_pin': m.iy_pin,
    }

    m.eqn_re = LoopEqn('eqn_re', outer_index=i, n_outer=nb,
                       body=body_re, var_map=var_map)
    m.eqn_im = LoopEqn('eqn_im', outer_index=i, n_outer=nb,
                       body=body_im, var_map=var_map)

    # Pre-init checks: the translator should have registered CSR
    # caches for both walkers, keyed by IndexedBase name.
    assert set(m.eqn_re._sparse_csr.keys()) == {'G', 'B'}
    assert set(m.eqn_im._sparse_csr.keys()) == {'G', 'B'}

    # Generated source for the inline path must contain CSR walk
    # (``_sz_csr_<M>_indptr`` and ``_sz_csr_<M>_indices``) and must
    # NOT contain a dense ``for j in range(0, 3):`` loop.
    src = m.eqn_re.NUM_EQN._loopeqn_source
    assert '_sz_csr_G_indptr' in src
    assert '_sz_csr_B_indptr' in src
    assert '_sz_csr_G_indices' in src
    assert '_sz_csr_G_data' in src
    # The dense form would produce "for j in range(0, 3):"; CSR form
    # binds ``j`` via an assignment "j = _sz_csr_<M>_indices[_sz_kk_N]".
    assert 'for j in range(0, 3):' not in src
    assert 'j = _sz_csr_G_indices' in src or 'j = _sz_csr_B_indices' in src

    spf, y0 = m.create_instance()
    mdl, y0 = _mdl_from_module(spf, y0)

    # F-side evaluation at flat-start should match the dense expected.
    F_val = mdl.F(y0, mdl.p)
    assert F_val.shape == (2 * nb,)
    expected_F_re = ix_pin - G_dense.sum(axis=1)   # flat ux = 1, uy = 0
    expected_F_im = iy_pin - B_dense.sum(axis=1)
    np.testing.assert_allclose(
        F_val,
        np.concatenate([expected_F_re, expected_F_im]),
        atol=1e-12,
    )

    # Newton solve recovers the target voltages.
    sol = nr_method(mdl, y0)
    np.testing.assert_allclose(sol.y['ux'], ux_target, atol=1e-8)
    np.testing.assert_allclose(sol.y['uy'], uy_target, atol=1e-8)


def test_loop_eqn_sparse_walker_jit_module():
    """Phase 1 sparse walker + ``module_printer(jit=True)`` end-to-end.

    Renders the 3-bus EPS geometry with SPARSE ``G`` and ``B`` through
    the JIT module printer, imports the generated module, and solves
    the Newton system. Asserts:

    1. The rendered ``inner_F<N>`` source contains CSR-walking code
       (``_sz_csr_G_indptr[i]``, ``_sz_csr_G_indices[...]``) and NOT
       a dense ``for j in range(0, 3)`` loop.
    2. The generated module references the CSR arrays at module level
       (``_sz_csr_G_data = setting["_sz_csr_G_data"]``).
    3. Newton converges to the analytical answer — proving the
       module-level constants are correctly loaded, numba accepts
       the @njit-decorated inner_F<N>, and CSR walking produces
       numerically identical results to dense walking.
    """
    from Solverz import LoopEqn

    nb = 3
    G_dense = np.array([
        [ 4.5, -1.0, -3.0],
        [-1.0,  3.5, -2.0],
        [-3.0, -2.0,  5.5],
    ])
    B_dense = np.array([
        [ 0.7, -0.2, -0.3],
        [-0.2,  0.6, -0.2],
        [-0.3, -0.2,  0.6],
    ])

    ux_target = np.array([1.0,  0.95, 0.92])
    uy_target = np.array([0.0, -0.05, -0.02])
    ix_pin = G_dense @ ux_target - B_dense @ uy_target
    iy_pin = G_dense @ uy_target + B_dense @ ux_target

    m = Model()
    m.ux = Var('ux', np.ones(nb))
    m.uy = Var('uy', np.zeros(nb))
    m.G = Param('G', csc_array(G_dense), dim=2, sparse=True)
    m.B = Param('B', csc_array(B_dense), dim=2, sparse=True)
    m.ix_pin = Param('ix_pin', ix_pin)
    m.iy_pin = Param('iy_pin', iy_pin)

    i, j = sp.Idx('i'), sp.Idx('j')
    ux_sym = sp.IndexedBase('ux')
    uy_sym = sp.IndexedBase('uy')
    G_sym = sp.IndexedBase('G')
    B_sym = sp.IndexedBase('B')
    ix_pin_sym = sp.IndexedBase('ix_pin')
    iy_pin_sym = sp.IndexedBase('iy_pin')

    # One sparse walker per Sum (Case A). Split G/B across two Sums
    # per equation so each Sum contains exactly one sparse Param.
    body_re = (
        ix_pin_sym[i]
        - sp.Sum(G_sym[i, j] * ux_sym[j], (j, 0, nb - 1))
        + sp.Sum(B_sym[i, j] * uy_sym[j], (j, 0, nb - 1))
    )
    body_im = (
        iy_pin_sym[i]
        - sp.Sum(G_sym[i, j] * uy_sym[j], (j, 0, nb - 1))
        - sp.Sum(B_sym[i, j] * ux_sym[j], (j, 0, nb - 1))
    )

    var_map = {
        'ux': m.ux, 'uy': m.uy,
        'G': m.G, 'B': m.B,
        'ix_pin': m.ix_pin, 'iy_pin': m.iy_pin,
    }
    m.eqn_re = LoopEqn('eqn_re', outer_index=i, n_outer=nb,
                       body=body_re, var_map=var_map)
    m.eqn_im = LoopEqn('eqn_im', outer_index=i, n_outer=nb,
                       body=body_im, var_map=var_map)

    spf, y0 = m.create_instance()

    with tempfile.TemporaryDirectory() as d:
        printer = module_printer(spf, y0, 'phase1_jit_sparse',
                                 directory=d, jit=True)
        printer.render()

        sys.path.insert(0, d)
        try:
            import phase1_jit_sparse
            mdl = phase1_jit_sparse.mdl
            y0_loaded = phase1_jit_sparse.y

            sol = nr_method(mdl, y0_loaded)
            np.testing.assert_allclose(sol.y['ux'], ux_target,
                                       atol=1e-8)
            np.testing.assert_allclose(sol.y['uy'], uy_target,
                                       atol=1e-8)

            module_path = os.path.join(d, 'phase1_jit_sparse',
                                       'num_func.py')
            with open(module_path) as f:
                src = f.read()

            # Module-level constant loads emitted before any function.
            assert '_sz_csr_G_data = setting["_sz_csr_G_data"]' in src
            assert '_sz_csr_G_indices = setting["_sz_csr_G_indices"]' in src
            assert '_sz_csr_G_indptr = setting["_sz_csr_G_indptr"]' in src
            assert '_sz_csr_B_data = setting["_sz_csr_B_data"]' in src

            # inner_F<N> bodies contain CSR walks, not dense range loops.
            assert 'def inner_F0' in src
            assert '_sz_csr_G_indptr[i]' in src
            assert '_sz_csr_G_indices[_sz_kk_' in src
            assert '_sz_csr_G_data[_sz_kk_' in src
            # No dense inner loop over the full column range.
            assert 'for j in range(0, 3):' not in src
            # No sparse 2-D Param names should appear in an inner_F<N>
            # signature — they must not cross into the @njit body as
            # arguments (they'd be csc_array, which numba can't type).
            # (Use a conservative substring check: "def inner_F0(B"
            # would mean B showed up as first arg.)
            assert 'def inner_F0(B' not in src
            assert 'def inner_F1(B' not in src
            assert 'def inner_F0(G' not in src
        finally:
            sys.path.remove(d)
            for mod_name in list(sys.modules):
                if mod_name.startswith('phase1_jit_sparse'):
                    del sys.modules[mod_name]


def test_loop_eqn_native_solverz_syntax_inline():
    """New preferred API: write the body using ``m.G[i, j]`` /
    ``m.ux[j]`` directly, and pass ``model=m``. LoopEqn walks the
    body once at construction, rewrites every Solverz ``IdxVar`` /
    ``IdxPara`` to its ``sympy.IndexedBase`` equivalent, and auto-
    builds ``var_map`` by looking up each name on the model.

    Verifies numerical equivalence with the legacy ``var_map`` API
    (``test_loop_eqn_sparse_walker_inline`` uses the same geometry).
    """
    from Solverz import LoopEqn

    nb = 3
    G_dense = np.array([
        [ 4.5, -1.0, -3.0],
        [-1.0,  3.5, -2.0],
        [-3.0, -2.0,  5.5],
    ])
    B_dense = np.array([
        [ 0.7, -0.2, -0.3],
        [-0.2,  0.6, -0.2],
        [-0.3, -0.2,  0.6],
    ])

    ux_target = np.array([1.0, 0.95, 0.92])
    uy_target = np.array([0.0, -0.05, -0.02])
    ix_pin = G_dense @ ux_target - B_dense @ uy_target
    iy_pin = G_dense @ uy_target + B_dense @ ux_target

    m = Model()
    m.ux = Var('ux', np.ones(nb))
    m.uy = Var('uy', np.zeros(nb))
    m.G = Param('G', csc_array(G_dense), dim=2, sparse=True)
    m.B = Param('B', csc_array(B_dense), dim=2, sparse=True)
    m.ix_pin = Param('ix_pin', ix_pin)
    m.iy_pin = Param('iy_pin', iy_pin)

    # Native syntax: use m.<name>[index] directly in the body. No
    # parallel sympy IndexedBase declarations, no var_map dict.
    i, j = sp.Idx('i'), sp.Idx('j')
    body_re = (
        m.ix_pin[i]
        - sp.Sum(m.G[i, j] * m.ux[j], (j, 0, nb - 1))
        + sp.Sum(m.B[i, j] * m.uy[j], (j, 0, nb - 1))
    )
    body_im = (
        m.iy_pin[i]
        - sp.Sum(m.G[i, j] * m.uy[j], (j, 0, nb - 1))
        - sp.Sum(m.B[i, j] * m.ux[j], (j, 0, nb - 1))
    )

    m.eqn_re = LoopEqn('eqn_re', outer_index=i, n_outer=nb,
                       body=body_re, model=m)
    m.eqn_im = LoopEqn('eqn_im', outer_index=i, n_outer=nb,
                       body=body_im, model=m)

    # Internally the body has been rewritten to sympy IndexedBase
    # form; var_map is auto-populated.
    assert set(m.eqn_re.var_map.keys()) == {
        'ux', 'uy', 'G', 'B', 'ix_pin'}
    assert m.eqn_re.var_map['G'] is m.G
    assert m.eqn_re.var_map['ux'] is m.ux
    assert set(m.eqn_re._sparse_csr.keys()) == {'G', 'B'}

    # The rewritten body no longer contains Solverz IdxVar/IdxPara.
    from Solverz.sym_algebra.symbols import IdxVar, IdxPara
    for atom in m.eqn_re.body.atoms():
        assert not isinstance(atom, (IdxVar, IdxPara))

    spf, y0 = m.create_instance()
    mdl, y0 = _mdl_from_module(spf, y0)

    F_val = mdl.F(y0, mdl.p)
    expected_F_re = ix_pin - G_dense.sum(axis=1)
    expected_F_im = iy_pin - B_dense.sum(axis=1)
    np.testing.assert_allclose(
        F_val,
        np.concatenate([expected_F_re, expected_F_im]),
        atol=1e-12,
    )

    sol = nr_method(mdl, y0)
    np.testing.assert_allclose(sol.y['ux'], ux_target, atol=1e-8)
    np.testing.assert_allclose(sol.y['uy'], uy_target, atol=1e-8)


def test_loop_eqn_native_solverz_syntax_jit_module():
    """Native syntax end-to-end through the JIT module path.

    Same setup as the native inline test; this one runs the full
    ``module_printer(jit=True)`` → compiled @njit → Newton pipeline
    to confirm the auto-derived var_map flows through unchanged.
    """
    from Solverz import LoopEqn

    nb = 3
    G_dense = np.array([
        [ 4.5, -1.0, -3.0],
        [-1.0,  3.5, -2.0],
        [-3.0, -2.0,  5.5],
    ])
    B_dense = np.array([
        [ 0.7, -0.2, -0.3],
        [-0.2,  0.6, -0.2],
        [-0.3, -0.2,  0.6],
    ])
    ux_target = np.array([1.0, 0.95, 0.92])
    uy_target = np.array([0.0, -0.05, -0.02])
    ix_pin = G_dense @ ux_target - B_dense @ uy_target
    iy_pin = G_dense @ uy_target + B_dense @ ux_target

    m = Model()
    m.ux = Var('ux', np.ones(nb))
    m.uy = Var('uy', np.zeros(nb))
    m.G = Param('G', csc_array(G_dense), dim=2, sparse=True)
    m.B = Param('B', csc_array(B_dense), dim=2, sparse=True)
    m.ix_pin = Param('ix_pin', ix_pin)
    m.iy_pin = Param('iy_pin', iy_pin)

    i, j = sp.Idx('i'), sp.Idx('j')
    body_re = (
        m.ix_pin[i]
        - sp.Sum(m.G[i, j] * m.ux[j], (j, 0, nb - 1))
        + sp.Sum(m.B[i, j] * m.uy[j], (j, 0, nb - 1))
    )
    body_im = (
        m.iy_pin[i]
        - sp.Sum(m.G[i, j] * m.uy[j], (j, 0, nb - 1))
        - sp.Sum(m.B[i, j] * m.ux[j], (j, 0, nb - 1))
    )
    m.eqn_re = LoopEqn('eqn_re', outer_index=i, n_outer=nb,
                       body=body_re, model=m)
    m.eqn_im = LoopEqn('eqn_im', outer_index=i, n_outer=nb,
                       body=body_im, model=m)

    spf, y0 = m.create_instance()

    with tempfile.TemporaryDirectory() as d:
        printer = module_printer(spf, y0, 'native_jit_sparse',
                                 directory=d, jit=True)
        printer.render()

        sys.path.insert(0, d)
        try:
            import native_jit_sparse
            mdl = native_jit_sparse.mdl
            y0_loaded = native_jit_sparse.y

            sol = nr_method(mdl, y0_loaded)
            np.testing.assert_allclose(sol.y['ux'], ux_target,
                                       atol=1e-8)
            np.testing.assert_allclose(sol.y['uy'], uy_target,
                                       atol=1e-8)

            module_path = os.path.join(d, 'native_jit_sparse',
                                       'num_func.py')
            with open(module_path) as f:
                src = f.read()
            assert '_sz_csr_G_indptr[i]' in src
            assert '_sz_csr_B_indptr[i]' in src
        finally:
            sys.path.remove(d)
            for mod_name in list(sys.modules):
                if mod_name.startswith('native_jit_sparse'):
                    del sys.modules[mod_name]


def test_loop_eqn_ultra_concise_api():
    """Maximally concise API: no ``import sympy``, no
    ``sp.Idx('i')``, no ``sp.Sum(expr, (j, 0, n-1))``, no explicit
    ``n_outer``.

    The user writes a body using Solverz's re-exported
    :func:`Solverz.Idx` / :func:`Solverz.Sum` helpers and
    constructs the ``LoopEqn`` with just an outer ``Idx`` and a
    body expression. Bounds flow through automatically via
    ``Idx('i', n)`` → ``Sum`` range → ``LoopEqn.n_outer``.
    """
    nb = 3
    G_dense = np.array([
        [ 4.5, -1.0, -3.0],
        [-1.0,  3.5, -2.0],
        [-3.0, -2.0,  5.5],
    ])
    B_dense = np.array([
        [ 0.7, -0.2, -0.3],
        [-0.2,  0.6, -0.2],
        [-0.3, -0.2,  0.6],
    ])
    ux_target = np.array([1.0, 0.95, 0.92])
    uy_target = np.array([0.0, -0.05, -0.02])
    ix_pin = G_dense @ ux_target - B_dense @ uy_target
    iy_pin = G_dense @ uy_target + B_dense @ ux_target

    m = Model()
    m.ux = Var('ux', np.ones(nb))
    m.uy = Var('uy', np.zeros(nb))
    m.G = Param('G', csc_array(G_dense), dim=2, sparse=True)
    m.B = Param('B', csc_array(B_dense), dim=2, sparse=True)
    m.ix_pin = Param('ix_pin', ix_pin)
    m.iy_pin = Param('iy_pin', iy_pin)

    # Bounded indices — range flows automatically.
    i = Idx('i', nb)
    j = Idx('j', nb)

    body_re = (
        m.ix_pin[i]
        - Sum(m.G[i, j] * m.ux[j], j)
        + Sum(m.B[i, j] * m.uy[j], j)
    )
    body_im = (
        m.iy_pin[i]
        - Sum(m.G[i, j] * m.uy[j], j)
        - Sum(m.B[i, j] * m.ux[j], j)
    )

    # No n_outer — LoopEqn auto-infers from i.upper - i.lower + 1.
    m.eqn_re = LoopEqn('eqn_re', outer_index=i, body=body_re, model=m)
    m.eqn_im = LoopEqn('eqn_im', outer_index=i, body=body_im, model=m)

    assert m.eqn_re.n_outer == nb
    assert set(m.eqn_re.var_map.keys()) == {
        'ux', 'uy', 'G', 'B', 'ix_pin'}
    assert set(m.eqn_re._sparse_csr.keys()) == {'G', 'B'}

    spf, y0 = m.create_instance()
    mdl, y0 = _mdl_from_module(spf, y0)
    sol = nr_method(mdl, y0)
    np.testing.assert_allclose(sol.y['ux'], ux_target, atol=1e-8)
    np.testing.assert_allclose(sol.y['uy'], uy_target, atol=1e-8)


def test_loop_eqn_sum_with_explicit_n():
    """``Sum(expr, j, n)`` form still works with unbounded ``Idx`` —
    user explicitly supplies ``n`` at the Sum call site and
    ``n_outer`` at the LoopEqn call site.
    """
    nb = 3
    G_dense = np.array([
        [ 4.5, -1.0, -3.0],
        [-1.0,  3.5, -2.0],
        [-3.0, -2.0,  5.5],
    ])
    rhs = G_dense @ np.array([1.0, 2.0, 3.0])

    m = Model()
    m.x = Var('x', np.zeros(nb))
    m.G = Param('G', csc_array(G_dense), dim=2, sparse=True)
    m.rhs = Param('rhs', rhs)

    # Unbounded Idx — user supplies explicit n / n_outer.
    i = Idx('i')
    j = Idx('j')
    body = m.rhs[i] - Sum(m.G[i, j] * m.x[j], j, nb)
    m.eqn = LoopEqn('eqn', outer_index=i, n_outer=nb, body=body, model=m)

    spf, y0 = m.create_instance()
    mdl, y0 = _mdl_from_module(spf, y0)
    sol = nr_method(mdl, y0)
    np.testing.assert_allclose(sol.y['x'],
                               np.array([1.0, 2.0, 3.0]),
                               atol=1e-8)


def test_loop_eqn_function_dispatch_f_side():
    """Blanket Class C check — every function in ``_FUNCTION_NUMPY_MAP``
    used in a LoopEqn body lowers to the expected ``np.*`` /
    ``SolCF.*`` call and produces the numerically correct F value.

    Picks a handful of unary funcs (``Abs``, ``Sign``, ``heaviside``,
    ``exp``, ``sin``, ``cos``) composed in a single body. F-side only —
    some of these are non-differentiable (``Sign`` / ``heaviside``), so
    Jacobian handling is not exercised here.
    """
    from Solverz import exp as sz_exp

    n = 4
    x_init = np.array([1.0, -2.0, 0.5, -0.1])
    m = Model()
    m.x = Var('x', x_init)
    m.coef = Param('coef', np.array([0.3, 0.4, 0.5, 0.6]))

    i = Idx('i', n)
    # Composite body: |x| + sign(x) * coef + heaviside(x) + exp(coef)
    #               + sin(x) - cos(coef)
    body = (
        Abs(m.x[i])
        + Sign(m.x[i]) * m.coef[i]
        + heaviside(m.x[i])
        + sz_exp(m.coef[i])
        + sin(m.x[i])
        - cos(m.coef[i])
    )
    eqn = LoopEqn('dispatch_eqn', outer_index=i, body=body, model=m)

    # Generated source should contain every mapped call.
    src = eqn.NUM_EQN._loopeqn_source
    assert 'np.abs' in src
    assert 'np.sign' in src
    assert 'SolCF.Heaviside' in src
    assert 'np.exp' in src
    assert 'np.sin' in src
    assert 'np.cos' in src

    # Reference F: hand-computed element-wise using numpy.
    # SolCF.Heaviside convention: H(0) = 1, H(x<0) = 0, H(x>0) = 1.
    def sz_heaviside(x):
        return np.where(x >= 0, 1.0, 0.0)
    coef_v = m.coef.v
    expected = (
        np.abs(x_init)
        + np.sign(x_init) * coef_v
        + sz_heaviside(x_init)
        + np.exp(coef_v)
        + np.sin(x_init)
        - np.cos(coef_v)
    )
    arg_names = sorted(eqn.SYMBOLS.keys())  # ['coef', 'x']
    args = [m.coef.v if n == 'coef' else x_init for n in arg_names]
    F = eqn.NUM_EQN(*args)
    np.testing.assert_allclose(F, expected, atol=1e-12)


def test_loop_eqn_indirect_index_subset_loop():
    """Subset-of-nodes LoopEqn via an int Param index map.

    Pattern: the user wants one equation per source node (not per
    total node). They build an ``int`` Param ``source_idx`` listing
    the source-node indices and write the body using
    ``m.Ts[m.source_idx[i]]`` so the outer index ``i`` walks only the
    source subset.

    This is the enabling primitive for splitting a node-type-
    conditional equation (like the heat-network supply temperature
    mixing, ``heat_network.py:93-120``) into multiple per-type
    LoopEqns — one for source nodes, one for load nodes, one for
    intermediate nodes — each iterating only its own subset. Requires
    the recursive index rewrite in ``_rewrite_solverz_body`` so the
    inner ``IdxPara('source_idx', i)`` flows through as an
    ``IndexedBase`` access.
    """
    from Solverz import LoopEqn

    n_total = 5
    source_idx_v = np.array([0, 3], dtype=int)   # two source nodes
    Ts_init = np.array([305., 315., 320., 335., 340.])
    Tsource_v = np.array([300., 310., 320., 330., 340.])

    m = Model()
    m.Ts = Var('Ts', Ts_init)
    m.Tsource = Param('Tsource', Tsource_v)
    m.source_idx = Param('source_idx', source_idx_v, dim=1, dtype=int)

    # Subset LoopEqn: enforces Ts[source_idx[i]] == Tsource[source_idx[i]]
    i = Idx('i', len(source_idx_v))
    body = m.Ts[m.source_idx[i]] - m.Tsource[m.source_idx[i]]
    eqn = LoopEqn('Ts_source', outer_index=i, body=body, model=m)

    # Generated source should reference the nested index walk.
    src = eqn.NUM_EQN._loopeqn_source
    assert 'Ts[source_idx[i]]' in src
    assert 'Tsource[source_idx[i]]' in src

    arg_names = sorted(eqn.SYMBOLS.keys())  # ['Ts', 'Tsource', 'source_idx']
    arg_values = {'Ts': Ts_init, 'Tsource': Tsource_v,
                  'source_idx': source_idx_v}
    args = [arg_values[n] for n in arg_names]
    F = eqn.NUM_EQN(*args)
    # Expected: [305-300, 335-330] = [5, 5]
    np.testing.assert_allclose(F, Ts_init[source_idx_v]
                               - Tsource_v[source_idx_v],
                               atol=1e-12)


def test_loop_eqn_heat_power_balance_source_split_f_side():
    """Node-type-split port of the heat power balance source-node
    branch (``heat_network.py:180-196``). For a source node ``N``
    the equation is

        phi[N] = Cp / 1e6 * |min[N]| * (Tsource[N] - Tr[N])

    Demonstrates three primitives composing in one body:

    - ``m.Cp`` as a bare (non-indexed) scalar ``Param`` — registered
      in ``var_map`` by the walker without an index, flows into the
      function signature as a normal arg. (Previously a blocker.)
    - ``Abs(m.min[m.source_idx[i]])`` — Class C function dispatch
      stacked on top of recursive indirect indexing.
    - One LoopEqn over the source-node subset via
      ``m.source_idx[i]``, mirroring how the real heat_network
      refactor would split the 5-branch node-type case switch into
      one LoopEqn per node type.

    F-side only — Newton solve on a bilinear body
    (``|min| * (Tsource - Tr)``) needs a J-side extension that's
    still deferred (see issue #128).
    """
    from Solverz import LoopEqn

    n_total = 5
    source_idx_v = np.array([0, 2, 4], dtype=int)
    phi_init = np.array([100., 200., 300., 400., 500.])
    min_init = np.array([5.0, -3.0, 4.0, -7.0, 2.0])
    Tsource_v = np.array([350., 355., 360., 365., 370.])
    Tr_init = np.array([310., 315., 320., 325., 330.])

    m = Model()
    m.phi = Var('phi', phi_init)
    m.min_f = Var('min_f', min_init)
    m.Tr = Var('Tr', Tr_init)
    m.Tsource = Param('Tsource', Tsource_v)
    m.Cp = Param('Cp', 4182.0)
    # ``source_idx`` is an *integer index map* — the body uses it
    # as the second-level index in ``m.phi[m.source_idx[i]]``.
    # Must pass ``dtype=int`` so Solverz's ``Array`` keeps it as
    # int64; otherwise Param defaults to float64 and the generated
    # ``phi[source_idx[i]]`` access hits numpy 2.x's "only integers
    # are valid indices" error.
    m.source_idx = Param('source_idx', source_idx_v,
                         dim=1, dtype=int)

    i = Idx('i', len(source_idx_v))
    body = (
        m.phi[m.source_idx[i]]
        - m.Cp / 1e6 * Abs(m.min_f[m.source_idx[i]])
        * (m.Tsource[m.source_idx[i]] - m.Tr[m.source_idx[i]])
    )
    eqn = LoopEqn('phi_source', outer_index=i, body=body, model=m)

    # Every ingredient should have landed in var_map.
    assert set(eqn.var_map.keys()) == {
        'phi', 'min_f', 'Tr', 'Tsource', 'Cp', 'source_idx'}

    # The generated source should emit the indirect lookups + np.abs.
    # ``Cp`` is a scalar Param stored as a shape-(1,) ndarray — the
    # ``_rewrite_solverz_body`` walker rewrites bare scalar-Param
    # references to ``IndexedBase(name)[0]`` so the generator emits
    # ``Cp[0]`` (a numpy float scalar) instead of the broadcasting
    # shape-(1,) array, avoiding ``out[i] = array_like`` errors under
    # numpy ≥ 1.25.
    src = eqn.NUM_EQN._loopeqn_source
    assert 'def _loop_eqn_func(Cp,' in src or ', Cp,' in src
    assert 'Cp[0]' in src  # scalar-Param fix
    assert 'phi[source_idx[i]]' in src
    assert 'min_f[source_idx[i]]' in src
    assert 'Tsource[source_idx[i]]' in src
    assert 'Tr[source_idx[i]]' in src
    assert 'np.abs' in src

    # F-side check: hand-compute the 3-element residual.
    expected = (
        phi_init[source_idx_v]
        - 4182e-6 * np.abs(min_init[source_idx_v])
        * (Tsource_v[source_idx_v] - Tr_init[source_idx_v])
    )
    arg_names = sorted(eqn.SYMBOLS.keys())
    arg_values = {
        'Cp': m.Cp.v, 'Tr': Tr_init, 'Tsource': Tsource_v,
        'min_f': min_init, 'phi': phi_init,
        'source_idx': m.source_idx.v,  # use Param's stored int64 view
    }
    args = [arg_values[n] for n in arg_names]
    F = eqn.NUM_EQN(*args)
    np.testing.assert_allclose(F, expected, atol=1e-10)


def test_loop_eqn_sum_with_sign_and_pow_f_side():
    """Mirror of the heat ``loop_pressure`` expression (heat_network.py
    lines 88-90): ``Sum(K[j] * m[j]**2 * Sign(m[j]) * pinloop[j])``.

    The heat loop-pressure equation is actually a SCALAR equation
    (single residual, not one-per-pipe), so LoopEqn doesn't reduce the
    sub-function count for this particular pattern. But it's still a
    useful check that:

    - ``Sign`` dispatch works inside a Sum body.
    - ``Pow`` (``m[j] ** 2``) composes with ``Sign`` through the
      translator.
    - A LoopEqn with ``n_outer = 1`` (single-row) behaves like a
      standard scalar Eqn.
    """
    n_pipe = 3
    m_flow = np.array([6.0, -4.0, 2.0])
    K_val = np.array([0.01, 0.02, 0.015])
    pinloop_val = np.array([1.0, 1.0, 1.0])

    m = Model()
    m.m = Var('m', m_flow)
    m.K = Param('K', K_val)
    m.pinloop = Param('pinloop', pinloop_val)

    # Outer index is unused inside the body (n_outer = 1 — the whole
    # equation is a single scalar). We still need an Idx for the
    # LoopEqn API.
    i = Idx('i', 1)
    j = Idx('j', n_pipe)
    body = Sum(
        m.K[j] * m.m[j] ** 2 * Sign(m.m[j]) * m.pinloop[j],
        j,
    )
    eqn = LoopEqn('loop_pressure', outer_index=i, body=body, model=m)

    src = eqn.NUM_EQN._loopeqn_source
    assert 'np.sign' in src
    # Integer exponent emits as Python int (``2``), not float
    # (``2.0``) — numpy 2.x fancy-indexing and some numba paths
    # reject float literals in index / power positions.
    assert '** 2' in src

    expected = (K_val * m_flow ** 2 * np.sign(m_flow) * pinloop_val).sum()
    arg_names = sorted(eqn.SYMBOLS.keys())  # ['K', 'm', 'pinloop']
    arg_values = {'K': K_val, 'm': m_flow, 'pinloop': pinloop_val}
    args = [arg_values[n] for n in arg_names]
    F = eqn.NUM_EQN(*args)
    assert F.shape == (1,)
    np.testing.assert_allclose(F[0], expected, atol=1e-12)


def test_loop_eqn_pow_body_newton_pattern1():
    """Pattern 1 end-to-end: ``x[i]**2`` diagonal body lands on the
    Phase J2 ``Diag(2*x)`` fast path (no LoopEqnDiff), and Newton
    solves to the analytic answer ``Vm = sqrt(rhs)``.

    Body: ``Vm[i]**2 - rhs[i]``. Differentiating:

        ∂F[i] / ∂Vm[k] = 2 * Vm[i] * δ(k, i)

    After Pattern 1 (``KD(outer,diff) * scalar_of_outer``), this
    translates directly to ``Diag(2*iVar(Vm))`` — a bare Solverz
    Diag with a Var-dependent inner. Before this session the same
    canonical form fell to the Phase J3 LoopEqnDiff kernel (see the
    #133 tracking issue for the translator evolution).
    """
    from Solverz import LoopEqn
    from Solverz.equation.eqn import LoopEqnDiff

    n = 3
    Vm_target = np.array([1.0, 2.0, 3.0])
    rhs_value = Vm_target ** 2

    m = Model()
    m.Vm = Var('Vm', np.array([0.8, 2.3, 2.7]))
    m.rhs = Param('rhs', rhs_value)

    i = Idx('i', n)
    body = m.Vm[i] ** 2 - m.rhs[i]
    m.eqn = LoopEqn('sq_eqn', outer_index=i, body=body, model=m)

    spf, y0 = m.create_instance()

    # Pattern 1 must translate the ``δ(k,i) * 2 * Vm[i]`` derivative.
    for ed in m.eqn.derivatives.values():
        assert not isinstance(ed, LoopEqnDiff), (
            f"Pattern 1 should classify diag*Var-scalar to J2, got "
            f"LoopEqnDiff fallback for {ed.name}"
        )

    mdl, y0 = _mdl_from_module(spf, y0)
    sol = nr_method(mdl, y0)
    np.testing.assert_allclose(sol.y['Vm'], Vm_target, atol=1e-8)


def test_loop_eqn_pow_body_newton_pattern1_jit_module():
    """Pattern 1 end-to-end through ``module_printer(jit=True)``.

    Same pow body as ``test_loop_eqn_pow_body_newton_pattern1``; here
    we verify the compiled JIT module imports and Newton converges.
    With Pattern 1 in place, the diagonal block no longer emits a
    ``_sz_loop_jac_kernel_`` — it compiles as a regular Diag term,
    so the earlier source assertions on the J3 kernel are dropped.
    """
    import os as _os
    import sys as _sys
    import tempfile as _tempfile
    from Solverz import LoopEqn

    n = 3
    Vm_target = np.array([1.0, 2.0, 3.0])
    rhs_value = Vm_target ** 2

    m = Model()
    m.Vm = Var('Vm', np.array([0.8, 2.3, 2.7]))
    m.rhs = Param('rhs', rhs_value)

    i = Idx('i', n)
    body = m.Vm[i] ** 2 - m.rhs[i]
    m.eqn = LoopEqn('sq_eqn', outer_index=i, body=body, model=m)

    spf, y0 = m.create_instance()

    with _tempfile.TemporaryDirectory() as d:
        printer = module_printer(spf, y0, 'phase_j3_pow',
                                 directory=d, jit=True)
        printer.render()

        _sys.path.insert(0, d)
        try:
            import phase_j3_pow
            mdl = phase_j3_pow.mdl
            y0_loaded = phase_j3_pow.y
            sol = nr_method(mdl, y0_loaded)
            np.testing.assert_allclose(sol.y['Vm'], Vm_target, atol=1e-8)
        finally:
            _sys.path.remove(d)
            for mod_name in list(_sys.modules):
                if mod_name.startswith('phase_j3_pow'):
                    del _sys.modules[mod_name]


def test_loop_eqn_sparsity_is_symbolic_not_numerical():
    """The structural sparsity analysis (``compute_loop_jac_sparsity``)
    must be SYMBOLIC — derived from the canonical diff expression's
    tree structure, not from evaluating the kernel at y0.

    We exercise this with a body ``sqrt(x[i]**2 + y[i]**2)``. The
    derivative w.r.t. ``x[k]`` is ``x[i] / sqrt(x[i]**2 + y[i]**2) *
    δ(k, i)`` — a Phase J2 Pattern 1 diagonal whose symbolic sparsity
    must still correctly report the full diagonal even when ``x[i]=0``
    at some rows (the numeric value is zero at those rows but the
    structural position should not be pruned).
    """
    from Solverz.equation.eqn import LoopEqnDiff

    n = 3
    m = Model()
    # Two rows where x[i]=0 (derivative numerically zero at those rows)
    m.x = Var('x', np.array([0.0, 2.0, 0.0]))
    m.y = Var('y', np.array([1.0, 1.0, 1.0]))
    m.rhs = Param('rhs', np.array([1.0, np.sqrt(5.0), 1.0]))
    i = Idx('i', n)
    body = sp.sqrt(m.x[i] ** 2 + m.y[i] ** 2) - m.rhs[i]
    m.eqn = LoopEqn('qq', outer_index=i, body=body, model=m)

    spf, y0 = m.create_instance()
    # Pattern 1 translates both ∂/∂x and ∂/∂y as Diag(...) — no J3.
    assert not any(isinstance(d, LoopEqnDiff)
                   for d in m.eqn.derivatives.values())

    # After FormJac, the JacBlock inherits full-diagonal sparsity.
    # The perturbed Value0 has non-zero diagonal entries because
    # FormJac perturbs Vars away from the ``x=0`` starting values.
    spf.FormJac(y0)
    seen_full_diag = False
    for jbs in spf.jac.blocks_sorted.values():
        for var, jb in jbs.items():
            # The pow body's derivative block is the 3-row diagonal.
            if jb.EqnAddr.stop - jb.EqnAddr.start == n and jb.SpEleSize == n:
                seen_full_diag = True
                np.testing.assert_array_equal(sorted(jb.CooRow), [0, 1, 2])
                np.testing.assert_array_equal(sorted(jb.CooCol), [0, 1, 2])
    assert seen_full_diag, (
        "Pattern 1 should preserve the full 3-row diagonal sparsity even "
        "when some ``x[i]`` entries are numerically zero at y0"
    )


def test_loop_eqn_trig_diag_newton_pattern1():
    """Pattern 1 end-to-end on a body whose per-row diagonal
    derivative is a nonlinear trig expression. Previously the trig
    scalar placed the term ``δ(outer, diff) * <trig_of_outer>`` into
    the Phase J3 LoopEqnDiff fallback; with Pattern 1 the term
    translates to ``Diag(trig_vector)`` and lands on the compiled
    Phase J2 fast path (no LoopEqnDiff).

    Bodies:

        F1[i] = Va[i] * cos(Va[i]) + Vm[i] - r1[i]
        F2[i] = Vm[i] * sin(Vm[i])            - r2[i]
    """
    from Solverz.equation.eqn import LoopEqnDiff

    n = 3
    Va_target = np.array([0.5, 1.0, 1.5])
    Vm_target = np.array([0.8, 1.2, 1.6])
    r1 = Va_target * np.cos(Va_target) + Vm_target
    r2 = Vm_target * np.sin(Vm_target)

    m = Model()
    m.Va = Var('Va', Va_target + np.array([0.1, -0.05, 0.07]))
    m.Vm = Var('Vm', Vm_target + np.array([-0.02, 0.04, -0.03]))
    m.r1 = Param('r1', r1)
    m.r2 = Param('r2', r2)

    i = Idx('i', n)
    body1 = m.Va[i] * cos(m.Va[i]) + m.Vm[i] - m.r1[i]
    body2 = m.Vm[i] * sin(m.Vm[i]) - m.r2[i]
    m.eqn1 = LoopEqn('eqn1', outer_index=i, body=body1, model=m)
    m.eqn2 = LoopEqn('eqn2', outer_index=i, body=body2, model=m)

    spf, y0 = m.create_instance()

    # Pattern 1 must translate every non-zero derivative — no J3.
    for eqn in (m.eqn1, m.eqn2):
        for ed in eqn.derivatives.values():
            assert not isinstance(ed, LoopEqnDiff), (
                f"Pattern 1 should classify trig-scalar diagonal to J2, "
                f"got LoopEqnDiff fallback for {ed.name}"
            )

    mdl, y0 = _mdl_from_module(spf, y0)
    sol = nr_method(mdl, y0)
    # NR default tolerance is 1e-6; allow 1e-5 margin here.
    np.testing.assert_allclose(sol.y['Va'], Va_target, atol=1e-5)
    np.testing.assert_allclose(sol.y['Vm'], Vm_target, atol=1e-5)


def test_loop_eqn_polar_pf_trig_f_side():
    """F-side port of the EPS dyn=False polar power-flow pattern
    (``SolMuseum/ae/eps_network.py:57-75``). Each bus enforces

        P[i] = sum_j Vm[i] Vm[j] (G[i,j] cos(Va[i]-Va[j])
                                  + B[i,j] sin(Va[i]-Va[j]))
        Q[i] = sum_j Vm[i] Vm[j] (G[i,j] sin(Va[i]-Va[j])
                                  - B[i,j] cos(Va[i]-Va[j]))

    **Scope: F-side only.** Verifies ``cos`` / ``sin`` (Solverz's
    ``UniVarFunc`` subclasses) pass through ``_translate_loop_body_njit``
    to ``np.cos`` / ``np.sin`` and the generated callable numerically
    matches numpy's analytical computation. J-side translation of
    bilinear ``Var * Var`` products under trig is a known gap (see
    issue #128) — Newton solve on this pattern is out of scope for
    the current prototype and requires extending
    ``_translate_loop_jac`` to handle 1-D Var references / mixed
    KroneckerDelta terms, which is tracked separately.
    """
    nb = 3
    G_dense = np.array([
        [ 4.5, -1.0, -3.0],
        [-1.0,  3.5, -2.0],
        [-3.0, -2.0,  5.5],
    ])
    B_dense = np.array([
        [ 0.7, -0.2, -0.3],
        [-0.2,  0.6, -0.2],
        [-0.3, -0.2,  0.6],
    ])
    Vm_init = np.array([1.0, 0.98, 0.97])
    Va_init = np.array([0.0, -0.015, -0.030])
    P_offset = np.array([0.5, -0.2, 0.3])
    Q_offset = np.array([0.1, -0.1, 0.05])

    m = Model()
    m.Vm = Var('Vm', Vm_init)
    m.Va = Var('Va', Va_init)
    m.G = Param('G', G_dense, dim=2, sparse=False)
    m.B = Param('B', B_dense, dim=2, sparse=False)
    m.P_inj = Param('P_inj', P_offset)
    m.Q_inj = Param('Q_inj', Q_offset)

    i = Idx('i', nb)
    j = Idx('j', nb)
    body_P = Sum(
        m.Vm[i] * m.Vm[j] * (
            m.G[i, j] * cos(m.Va[i] - m.Va[j])
            + m.B[i, j] * sin(m.Va[i] - m.Va[j])
        ),
        j,
    ) - m.P_inj[i]
    body_Q = Sum(
        m.Vm[i] * m.Vm[j] * (
            m.G[i, j] * sin(m.Va[i] - m.Va[j])
            - m.B[i, j] * cos(m.Va[i] - m.Va[j])
        ),
        j,
    ) - m.Q_inj[i]

    # Build the LoopEqn objects directly without attaching to the
    # Model — the model assembly path will call derive_derivative
    # which currently can't handle the bilinear trig Jacobian.
    eqn_P = LoopEqn('P_eqn', outer_index=i, body=body_P, model=m)
    eqn_Q = LoopEqn('Q_eqn', outer_index=i, body=body_Q, model=m)

    # Generated source must reference np.cos / np.sin.
    src_P = eqn_P.NUM_EQN._loopeqn_source
    assert 'np.cos' in src_P
    assert 'np.sin' in src_P
    src_Q = eqn_Q.NUM_EQN._loopeqn_source
    assert 'np.cos' in src_Q
    assert 'np.sin' in src_Q

    # Call NUM_EQN directly with the Var/Param values and compare
    # against the hand-computed reference.
    expected_P = np.zeros(nb)
    expected_Q = np.zeros(nb)
    for ii in range(nb):
        for jj in range(nb):
            expected_P[ii] += (Vm_init[ii] * Vm_init[jj]
                               * (G_dense[ii, jj]
                                  * np.cos(Va_init[ii] - Va_init[jj])
                                  + B_dense[ii, jj]
                                  * np.sin(Va_init[ii] - Va_init[jj])))
            expected_Q[ii] += (Vm_init[ii] * Vm_init[jj]
                               * (G_dense[ii, jj]
                                  * np.sin(Va_init[ii] - Va_init[jj])
                                  - B_dense[ii, jj]
                                  * np.cos(Va_init[ii] - Va_init[jj])))
    expected_P -= P_offset
    expected_Q -= Q_offset

    # Args are in lex-sorted SYMBOLS order: B, G, P_inj, Va, Vm
    # (for P_eqn) or B, G, Q_inj, Va, Vm (for Q_eqn).
    arg_names = sorted(eqn_P.SYMBOLS.keys())
    arg_values = {
        'B': B_dense, 'G': G_dense,
        'P_inj': P_offset, 'Q_inj': Q_offset,
        'Va': Va_init, 'Vm': Vm_init,
    }
    args_P = [arg_values[n] for n in sorted(eqn_P.SYMBOLS.keys())]
    args_Q = [arg_values[n] for n in sorted(eqn_Q.SYMBOLS.keys())]
    F_P = eqn_P.NUM_EQN(*args_P)
    F_Q = eqn_Q.NUM_EQN(*args_Q)
    np.testing.assert_allclose(F_P, expected_P, atol=1e-12)
    np.testing.assert_allclose(F_Q, expected_Q, atol=1e-12)


def test_loop_eqn_native_rejects_missing_model_attr():
    """If the body references a symbol the model doesn't know about,
    LoopEqn should raise a clear error at construction time pointing
    at the missing attribute.
    """
    from Solverz import LoopEqn

    m = Model()
    m.ux = Var('ux', np.ones(3))
    # m.G NOT defined
    import pytest
    i, j = sp.Idx('i'), sp.Idx('j')

    # Legal IdxVar reference that the model doesn't know about.
    # Create a standalone Var not attached to m.
    stray = Var('stray_coef', np.ones(3))
    body = sp.Sum(stray[j] * m.ux[j], (j, 0, 2))

    with pytest.raises(ValueError, match=r"stray_coef"):
        m.bad_eqn = LoopEqn('bad_eqn', outer_index=i, n_outer=3,
                            body=body, model=m)


def test_canonicalize_kronecker_linear_sum():
    """``canonicalize_kronecker`` must collapse
    ``Sum(δ(k, j) * G[i, j], (j, 0, n-1))`` to ``G[i, k]`` — the
    basic linear-Sum diff pattern.
    """
    from Solverz.equation.loop_jac import canonicalize_kronecker
    import sympy as sp
    from sympy.functions.special.tensor_functions import KroneckerDelta

    i = sp.Idx('i', 5)
    j = sp.Idx('j', 5)
    k = sp.Idx('_sz_loop_dk')
    G = sp.IndexedBase('G')

    raw = sp.Sum(KroneckerDelta(k, j) * G[i, j], (j, 0, 4))
    canonical = canonicalize_kronecker(raw, i, k)
    assert canonical == G[i, k]


def test_canonicalize_kronecker_bare_delta():
    """A bare ``KroneckerDelta(k, outer)`` passes through unchanged —
    no Sum around it, nothing to collapse.
    """
    from Solverz.equation.loop_jac import canonicalize_kronecker
    import sympy as sp
    from sympy.functions.special.tensor_functions import KroneckerDelta

    i = sp.Idx('i', 5)
    k = sp.Idx('_sz_loop_dk')

    raw = KroneckerDelta(k, i)
    canonical = canonicalize_kronecker(raw, i, k)
    assert canonical == KroneckerDelta(k, i)


def test_canonicalize_kronecker_negated_sum():
    """Negation on a Sum: ``-Sum(δ(k,j) * (V_in[i,j] - V_out[i,j]),
    (j, 0, n-1))`` → ``-(V_in[i,k] - V_out[i,k])``. Exercises:

    - Sum over Add linearity splitting into two Sums
    - dummy-matched δ collapse in each sub-Sum
    - Leading ``-1`` propagation through the expression tree
    """
    from Solverz.equation.loop_jac import canonicalize_kronecker
    import sympy as sp
    from sympy.functions.special.tensor_functions import KroneckerDelta

    i = sp.Idx('i', 5)
    j = sp.Idx('j', 5)
    k = sp.Idx('_sz_loop_dk')
    V_in = sp.IndexedBase('V_in')
    V_out = sp.IndexedBase('V_out')

    raw = -sp.Sum((V_in[i, j] - V_out[i, j]) * KroneckerDelta(k, j),
                  (j, 0, 4))
    canonical = canonicalize_kronecker(raw, i, k)
    expected = -(V_in[i, k] - V_out[i, k])
    assert sp.simplify(canonical - expected) == 0


def test_loop_eqn_bilinear_newton_j2():
    """Phase J2 end-to-end: LoopEqn body ``Sum(A[i,j] * x[i] * x[j],
    (j, 0, n-1)) - b[i]`` Newton-solves.

    This is the minimum bilinear body that exercises both new
    classifier shapes at once:

    - ``∂F[i]/∂x[k]`` canonicalizes to
      ``δ(k,i) * Sum(A[i,j]*x[j], j) + A[i,k]*x[i]``
    - First term → ``Diag(Mat_Mul(Para(A), iVar(x)))`` (DiagTermWithSum)
    - Second term → ``Mat_Mul(Diag(iVar(x)), Para(A, dim=2))``
      (RowScale)

    Both Solverz expressions flow through the existing
    ``mutable_mat_analyzer`` → ``diag_term`` / ``row_scale_term``
    decomposition verified by the earlier probe. ``inner_J`` gets
    emitted as a scatter-add kernel; ``J_`` wrapper pre-computes
    ``A @ x`` via ``csc_matvec`` (if ``A`` is sparse) once per
    Newton step and passes it to ``inner_J``. Newton converges to
    the analytic answer.

    Picked a rank-1 ``A`` so every row of ``A @ x`` equals the
    scalar ``sum(x)``, making the analytic solution easy to state:
    choose ``b`` such that ``F[x_target] == 0`` by construction.
    """
    nb = 3
    A_dense = np.array([
        [1.0, 1.0, 1.0],
        [1.0, 1.0, 1.0],
        [1.0, 1.0, 1.0],
    ])
    x_target = np.array([1.0, 2.0, 3.0])
    # F[i] = x_target[i] * sum(x_target) - b[i]; pick b to make F=0 exactly.
    b_value = x_target * (A_dense @ x_target)

    m = Model()
    # Start off the target so Newton has real work to do, but close
    # enough that the bilinear system still converges in a few steps.
    m.x = Var('x', x_target + np.array([0.3, -0.2, 0.1]))
    m.A = Param('A', A_dense, dim=2, sparse=False)
    m.b = Param('b', b_value)

    i = Idx('i', nb)
    j = Idx('j', nb)
    body = Sum(m.A[i, j] * m.x[i] * m.x[j], j) - m.b[i]
    m.eqn = LoopEqn('bilinear', outer_index=i, body=body, model=m)

    spf, y0 = m.create_instance()
    mdl, y0 = _mdl_from_module(spf, y0)
    sol = nr_method(mdl, y0)
    np.testing.assert_allclose(sol.y['x'], x_target, atol=1e-8)


def test_loop_eqn_bilinear_newton_j2_sparse():
    """Phase J2 Newton solve with a SPARSE 2-D Param ``A``. Exercises
    the same DiagTerm + RowScale classification but drives the
    downstream ``mutable_mat_analyzer`` into emitting its
    ``SolCF.csc_matvec`` fast-path precompute for ``Diag(A @ x)``
    (runs once per Newton call in the ``J_`` wrapper, not in
    ``inner_J``).
    """
    from scipy.sparse import csc_array as _csc

    nb = 3
    A_dense = np.array([
        [2.0, 0.0, 1.0],
        [0.0, 3.0, 0.0],
        [1.0, 0.0, 4.0],
    ])
    x_target = np.array([1.5, 2.5, 0.5])
    b_value = x_target * (A_dense @ x_target)

    m = Model()
    m.x = Var('x', x_target + np.array([0.1, -0.2, 0.05]))
    m.A = Param('A', _csc(A_dense), dim=2, sparse=True)
    m.b = Param('b', b_value)

    i = Idx('i', nb)
    j = Idx('j', nb)
    body = Sum(m.A[i, j] * m.x[i] * m.x[j], j) - m.b[i]
    m.eqn = LoopEqn('bilinear', outer_index=i, body=body, model=m)

    spf, y0 = m.create_instance()
    mdl, y0 = _mdl_from_module(spf, y0)
    sol = nr_method(mdl, y0)
    np.testing.assert_allclose(sol.y['x'], x_target, atol=1e-8)


def test_canonicalize_kronecker_bilinear_factor_out_and_collapse():
    """Bilinear body produces a Sum with TWO KroneckerDelta terms:

        Sum(δ(k, i) * G[i, j] * Vm[j]
            + δ(k, j) * G[i, j] * Vm[i], (j, 0, n-1))

    - The ``δ(k, i)`` term: ``i`` is outer, NOT the sum dummy — the
      delta is factored out, leaving the Sum as a template.
    - The ``δ(k, j)`` term: ``j`` is the dummy — collapse via
      substitution, drop the Sum.

    Expected canonical form:

        δ(k, i) * Sum(G[i, j] * Vm[j], (j, 0, n-1)) + G[i, k] * Vm[i]

    This is the key pattern for bilinear ``Var * Var`` bodies (polar
    PF), and the ability to keep the first Sum as a template is
    exactly why we avoid ``.doit()``.
    """
    from Solverz.equation.loop_jac import canonicalize_kronecker
    import sympy as sp
    from sympy.functions.special.tensor_functions import KroneckerDelta

    i = sp.Idx('i', 5)
    j = sp.Idx('j', 5)
    k = sp.Idx('_sz_loop_dk')
    G = sp.IndexedBase('G')
    Vm = sp.IndexedBase('Vm')

    raw = sp.Sum(
        KroneckerDelta(k, i) * G[i, j] * Vm[j]
        + KroneckerDelta(k, j) * G[i, j] * Vm[i],
        (j, 0, 4),
    )
    canonical = canonicalize_kronecker(raw, i, k)

    # The canonicalizer's output is exactly:
    #   δ(k,i) * Sum(G[i,j] * Vm[j], (j,0,4)) + G[i,k] * Vm[i]
    expected = (KroneckerDelta(k, i)
                * sp.Sum(G[i, j] * Vm[j], (j, 0, 4))
                + G[i, k] * Vm[i])
    # Use sp.simplify to normalise ordering (commutative factors).
    assert sp.simplify(canonical - expected) == 0

    # Critical property: the inner ``Sum(G[i,j] * Vm[j], j)`` MUST
    # still be present as a template — it is NOT unrolled into 5
    # explicit terms. This is the whole point of not calling
    # ``.doit()``. Verify by checking the canonical expression still
    # contains a ``Sum`` node.
    assert canonical.has(sp.Sum)


def test_loop_eqn_sparse_walker_merges_multiple_rows():
    """Explicit IndexedBase syntax and a shared column must work together."""
    nb = 3
    G = np.array([[0., 3., 0.], [1., 0., 2.], [0., 0., 0.]])
    B = np.array([[2., 0., 1.], [4., 0., 0.], [0., 0., 0.]])
    x = np.array([1., 2., 3.])
    y = np.array([2., 4., 6.])
    i, j = sp.Idx('i'), sp.Idx('j')
    g, b, u, v = map(sp.IndexedBase, ('G', 'B', 'x', 'y'))
    eq = LoopEqn(
        'balance', outer_index=i, n_outer=nb,
        body=sp.Sum(g[i, j] * u[j] - b[i, j] * v[j], (j, 0, nb - 1)),
        var_map={'G': Param('G', csc_array(G), dim=2, sparse=True),
                 'B': Param('B', csc_array(B), dim=2, sparse=True),
                 'x': Var('x', x), 'y': Var('y', y)},
    )
    np.testing.assert_allclose(eq.NUM_EQN(csc_array(B), csc_array(G), x, y), G @ x - B @ y)
    assert 'while ' in eq.NUM_EQN._loopeqn_source
    assert 'for j in range' not in eq.NUM_EQN._loopeqn_source


def test_loop_eqn_select_mat_n_diff_from_var_size():
    """Regression: ``_LoopJacSelectMat`` column count must match the
    actual target Var size, not ``max(col_map)+1``.

    When a LoopEqn iterates ``n_outer`` pipes (say, 4 pipes) with a
    ``pipe_to_node`` map that references nodes ``{0, 1, 2, 3}`` but
    the target Var has 7 entries (4 pipe endpoints plus 3 isolated
    nodes), the selection matrix must still be ``(4, 7)`` — not
    ``(4, 4)`` — because JacBlock multiplies it against the full
    7-element Var.

    Before the ``n_diff`` passthrough fix, this raised
    ``ValueError: Incompatible matrix derivative size (4, 4) and
    vector variable size (7,)`` in JacBlock.__init__.
    """
    from Solverz import LoopEqn, Rodas, Opt

    n_pipe = 3
    n_node = 7  # 4 pipe endpoints + 3 extra nodes
    # Pipes connect nodes 0→1, 1→2, 2→3 (no cycle). max(pfn)=2,
    # max(ptn)=3 — both < n_node-1=6.
    pfn_v = np.array([0, 1, 2], dtype=int)
    ptn_v = np.array([1, 2, 3], dtype=int)

    m = Model()
    m.Ts = Var('Ts', np.linspace(300., 360., n_node))
    m.pfn = Param('pfn', pfn_v, dtype=int)
    m.ptn = Param('ptn', ptn_v, dtype=int)

    p = Idx('p', n_pipe)
    # Body: Ts[from] - Ts[to] - <pin> per pipe. Derivative w.r.t. Ts
    # has indirect KD(diff, pfn[p]) - KD(diff, ptn[p]).
    m.Tdrop = LoopEqn(
        'Tdrop', outer_index=p,
        body=m.Ts[m.pfn[p]] - m.Ts[m.ptn[p]] - 10.0,
        model=m,
    )
    # Pin the extra nodes plus one loop node to fix the gauge.
    # 3 Tdrop + 4 pins = 7 eqns over 7 vars.
    m.pin_0 = Eqn('pin_0', m.Ts[0] - 300.0)
    m.pin_4 = Eqn('pin_4', m.Ts[4] - 320.0)
    m.pin_5 = Eqn('pin_5', m.Ts[5] - 340.0)
    m.pin_6 = Eqn('pin_6', m.Ts[6] - 360.0)

    # This would have raised in JacBlock with the old code.
    smdl, y0 = m.create_instance()
    assert smdl.vsize == n_node

    # Verify the selection matrix has the right shape by checking the
    # generated J: rendering must succeed and J must be square with
    # correct dimension.
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        module_printer(smdl, y0, name='select_mat_ndiff_test',
                       directory=tmp, jit=False).render()
        import sys
        sys.path.insert(0, tmp)
        import importlib
        mod = importlib.import_module('select_mat_ndiff_test')
        J = mod.mdl.J(mod.y.array, mod.mdl.p)
        assert J.shape == (n_node, n_node), (
            f"J shape {J.shape} != ({n_node}, {n_node})")
        # Columns 4, 5, 6 in the Tdrop rows should be zero — the
        # selection matrix only hits columns 0-3.
        J_dense = J.toarray()
        assert np.all(J_dense[:n_pipe, 4:] == 0)


# ----------------------------------------------------------------------
# Phase J2 translator extensions (#133)
# ----------------------------------------------------------------------


def _force_translate(canonical, outer_idx, diff_idx, n_outer, var_map, n_diff):
    """Thin wrapper around ``loop_jac_to_solverz_expr`` used by the
    Pattern 4 / 1 / 2 / 3 tests — confirms the canonical expression is
    classifiable as Phase J1/J2 (rather than a Phase J3 fallback)."""
    from Solverz.equation.loop_jac import loop_jac_to_solverz_expr
    return loop_jac_to_solverz_expr(
        canonical, outer_idx, diff_idx, n_outer, var_map, n_diff=n_diff,
    )


def test_loop_jac_pattern4_sum_kd_identity_map():
    """#133 Pattern 4 — identity-map Sum-KD collapses to bare 2-D Param.

    Body: ``Sum(V[i, p] * x[map[p]], (p, 0, N-1))``. Differentiating
    w.r.t. ``x[k]`` yields ``Sum(V[i, p] * KD(k, map[p]), ...)`` which
    the canonicalizer cannot pull apart (``map[p]`` isn't the sum
    dummy). With ``map`` the identity permutation, Pattern 4 collapses
    ``dummy := k`` → ``V[i, k]`` — a bare Indexed that
    ``_translate_indexed_param`` handles as ``Para(V, dim=2)``.
    """
    from Solverz import LoopEqn, Model, Param, Var
    from Solverz.equation.loop_jac import canonicalize_kronecker

    n_outer = 3
    n_dummy = 5
    V_val = np.arange(n_outer * n_dummy, dtype=float).reshape(n_outer, n_dummy)
    m = Model()
    m.x = Var('x', np.zeros(n_dummy))
    m.V = Param('V', V_val, dim=2, sparse=False)
    m.map_id = Param('map_id', np.arange(n_dummy, dtype=np.int64), dtype=int)

    i = sp.Idx('i')
    p = sp.Idx('p')
    V_sym = sp.IndexedBase('V')
    x_sym = sp.IndexedBase('x')
    map_sym = sp.IndexedBase('map_id')
    body = sp.Sum(V_sym[i, p] * x_sym[map_sym[p]], (p, 0, n_dummy - 1))

    m.eqn_loop = LoopEqn('eqn_loop',
                         outer_index=i, n_outer=n_outer, body=body,
                         var_map={'x': m.x, 'V': m.V, 'map_id': m.map_id})

    k = sp.Idx('_sz_loop_dk')
    raw = sp.diff(body, x_sym[k])
    canonical = canonicalize_kronecker(raw, i, k)
    # Sanity: the canonical form must still contain the Sum and KD —
    # if the canonicalizer accidentally collapsed it we aren't testing
    # Pattern 4.
    assert canonical.has(sp.Sum), f"canonical unexpectedly eager: {canonical}"
    assert canonical.has(sp.KroneckerDelta), canonical
    translated = _force_translate(
        canonical, i, k, n_outer, m.eqn_loop.var_map, n_diff=n_dummy,
    )
    from Solverz.sym_algebra.symbols import Para
    assert isinstance(translated, Para)
    assert translated.name == 'V'


def test_loop_jac_pattern4_full_loop_eqn_identity():
    """End-to-end: a LoopEqn whose body indexes the Var via an
    identity map reaches Phase J2 (no LoopEqnDiff derivative)."""
    from Solverz import LoopEqn, Model, Param, Var
    from Solverz.equation.eqn import LoopEqnDiff

    n_outer = 4
    n_dummy = 6
    V_val = np.arange(n_outer * n_dummy, dtype=float).reshape(n_outer, n_dummy)
    m = Model()
    m.x = Var('x', np.zeros(n_dummy))
    m.V = Param('V', V_val, dim=2, sparse=False)
    m.map_id = Param('map_id', np.arange(n_dummy, dtype=np.int64), dtype=int)
    i = sp.Idx('i')
    p = sp.Idx('p')
    x_sym = sp.IndexedBase('x')
    V_sym = sp.IndexedBase('V')
    map_sym = sp.IndexedBase('map_id')
    body = sp.Sum(V_sym[i, p] * x_sym[map_sym[p]], (p, 0, n_dummy - 1))
    m.eqn_sliced = LoopEqn('eqn_sliced',
                           outer_index=i, n_outer=n_outer,
                           body=body,
                           var_map={'x': m.x, 'V': m.V, 'map_id': m.map_id})
    m.eqn_sliced.derive_derivative()
    assert m.eqn_sliced.derivatives, "expected a derivative w.r.t. x"
    for ed in m.eqn_sliced.derivatives.values():
        assert not isinstance(ed, LoopEqnDiff), (
            f"Pattern 4 translator should route {ed.name} to Phase J2, "
            f"but got a J3 LoopEqnDiff fallback"
        )


def test_loop_jac_pattern3_identity_indirect_kd_becomes_diag():
    """#133 Pattern 3 (identity case): ``KD(diff, map[outer]) *
    Sum(Param[outer, dummy] * Var[dummy], dummy)`` with ``map``
    identity reduces to the direct-KD DiagTerm, i.e.
    ``Diag(Mat_Mul(Para, iVar))``. No Phase J3 fallback."""
    from Solverz import LoopEqn, Model, Param, Var
    from Solverz.equation.eqn import LoopEqnDiff
    from Solverz.equation.loop_jac import (
        canonicalize_kronecker, loop_jac_to_solverz_expr,
    )
    from Solverz.sym_algebra.functions import Diag, Mat_Mul

    n = 4
    V_val = np.arange(n * n, dtype=float).reshape(n, n) + 1.0
    m = Model()
    m.x = Var('x', np.zeros(n))
    m.y = Var('y', np.ones(n))
    m.V = Param('V', V_val, dim=2, sparse=False)
    m.map_id = Param('map_id', np.arange(n, dtype=np.int64), dtype=int)

    i = sp.Idx('i')
    p = sp.Idx('p')
    x_sym = sp.IndexedBase('x')
    y_sym = sp.IndexedBase('y')
    V_sym = sp.IndexedBase('V')
    map_sym = sp.IndexedBase('map_id')
    # Body: y[map_id[i]] * Sum(V[i, p] * x[p], p) — the y-residual
    # couples through a per-outer scale factor. ∂/∂x[k] =
    # KD(k_unused) * (no) ... actually: to trigger the Sum*KD shape
    # we differentiate the per-outer y indexing. Use:
    # body = Sum(V[i,p]*x[p], p) * y[map_id[i]]
    body = (sp.Sum(V_sym[i, p] * x_sym[p], (p, 0, n - 1))
            * y_sym[map_sym[i]])
    m.eqn_mix = LoopEqn(
        'eqn_mix', outer_index=i, n_outer=n, body=body,
        var_map={'x': m.x, 'y': m.y, 'V': m.V, 'map_id': m.map_id},
    )

    k = sp.Idx('_sz_loop_dk')
    raw = sp.diff(body, y_sym[k])
    canonical = canonicalize_kronecker(raw, i, k)
    # Canonical should be ``Sum(V[i,p]*x[p], p) * KD(k, map_id[i])``.
    assert canonical.has(sp.KroneckerDelta)
    translated = loop_jac_to_solverz_expr(
        canonical, i, k, n, m.eqn_mix.var_map, n_diff=n,
    )
    assert isinstance(translated, Diag), translated

    m.eqn_mix.derive_derivative()
    # The y-derivative (the Pattern 3 target) must land on J2; the
    # x-derivative produces an unrelated bilinear shape which this
    # test doesn't gate.
    ed_y = m.eqn_mix.derivatives['y']
    assert not isinstance(ed_y, LoopEqnDiff), (
        f"Pattern 3 identity indirect-KD must route ∂/∂y to J2; "
        f"got J3 {ed_y}"
    )


def test_loop_jac_pattern4_row_gather_via_param():
    """#133 Pattern 4 — indirect outer via a row-map Param emits
    Mat_Mul(SelectMat, Para). E.g. `V[fht_nsr[i_nsr], p_p]` with
    `fht_nsr` a 1-D int Param of length n_outer. The translator must
    left-multiply V by a row-selection matrix."""
    from Solverz import LoopEqn, Model, Param, Var
    from Solverz.equation.eqn import LoopEqnDiff, _LoopJacSelectMat
    from Solverz.equation.loop_jac import (
        canonicalize_kronecker, loop_jac_to_solverz_expr,
    )
    from Solverz.sym_algebra.functions import Mat_Mul
    from Solverz.sym_algebra.symbols import Para

    n_source_rows = 5
    n_outer = 3
    n_diff = 4
    V_val = np.arange(n_source_rows * n_diff,
                      dtype=float).reshape(n_source_rows, n_diff)
    row_map = np.array([2, 0, 4], dtype=np.int64)
    m = Model()
    m.x = Var('x', np.zeros(n_diff))
    m.V = Param('V', V_val, dim=2, sparse=False)
    m.row_map = Param('row_map', row_map, dtype=int)
    m.map_id = Param('map_id', np.arange(n_diff, dtype=np.int64), dtype=int)

    i = sp.Idx('i')
    p = sp.Idx('p')
    x_sym = sp.IndexedBase('x')
    V_sym = sp.IndexedBase('V')
    row_sym = sp.IndexedBase('row_map')
    map_id_sym = sp.IndexedBase('map_id')
    body = sp.Sum(V_sym[row_sym[i], p] * x_sym[map_id_sym[p]],
                  (p, 0, n_diff - 1))
    m.eqn_rowgather = LoopEqn(
        'eqn_rowgather', outer_index=i, n_outer=n_outer, body=body,
        var_map={'x': m.x, 'V': m.V, 'row_map': m.row_map,
                 'map_id': m.map_id},
    )

    k = sp.Idx('_sz_loop_dk')
    raw = sp.diff(body, x_sym[k])
    canonical = canonicalize_kronecker(raw, i, k)
    translated = loop_jac_to_solverz_expr(
        canonical, i, k, n_outer, m.eqn_rowgather.var_map, n_diff=n_diff,
    )
    assert isinstance(translated, Mat_Mul), translated
    left, right = translated.args
    assert isinstance(left, _LoopJacSelectMat)
    assert isinstance(right, Para) and right.name == 'V'

    m.eqn_rowgather.derive_derivative()
    assert m.eqn_rowgather.derivatives
    for ed in m.eqn_rowgather.derivatives.values():
        assert not isinstance(ed, LoopEqnDiff), ed.name


def test_loop_jac_pattern4_row_slice_via_bare_outer():
    """#133 Pattern 4 — bare outer idx with n_outer < V.shape[0]
    emits a row-slice: `Mat_Mul(_LoopJacSelectMat([0..n_outer-1],
    n_outer, V.shape[0]), Para(V))`. This covers LoopEqns whose outer
    iterates a prefix of V's rows (e.g. non-slack node subset)."""
    from Solverz import LoopEqn, Model, Param, Var
    from Solverz.equation.eqn import _LoopJacSelectMat
    from Solverz.equation.loop_jac import (
        canonicalize_kronecker, loop_jac_to_solverz_expr,
    )
    from Solverz.sym_algebra.functions import Mat_Mul
    from Solverz.sym_algebra.symbols import Para

    n_source_rows = 5
    n_outer = 3  # prefix slice: rows 0..2 of V
    n_diff = 4
    V_val = np.arange(n_source_rows * n_diff,
                      dtype=float).reshape(n_source_rows, n_diff)
    m = Model()
    m.x = Var('x', np.zeros(n_diff))
    m.V = Param('V', V_val, dim=2, sparse=False)
    m.map_id = Param('map_id', np.arange(n_diff, dtype=np.int64), dtype=int)
    i = sp.Idx('i')
    p = sp.Idx('p')
    x_sym = sp.IndexedBase('x')
    V_sym = sp.IndexedBase('V')
    map_id_sym = sp.IndexedBase('map_id')
    body = sp.Sum(V_sym[i, p] * x_sym[map_id_sym[p]], (p, 0, n_diff - 1))
    m.eqn_slice = LoopEqn(
        'eqn_slice', outer_index=i, n_outer=n_outer, body=body,
        var_map={'x': m.x, 'V': m.V, 'map_id': m.map_id},
    )
    k = sp.Idx('_sz_loop_dk')
    raw = sp.diff(body, x_sym[k])
    canonical = canonicalize_kronecker(raw, i, k)
    translated = loop_jac_to_solverz_expr(
        canonical, i, k, n_outer, m.eqn_slice.var_map, n_diff=n_diff,
    )
    assert isinstance(translated, Mat_Mul), translated
    left, right = translated.args
    assert isinstance(left, _LoopJacSelectMat)
    assert isinstance(right, Para) and right.name == 'V'


def test_loop_jac_pattern4_mutable_col_scale_identity_map():
    """#133 Pattern 4 mutable case — identity-map Sum-KD with a
    Var-dependent scalar factor that depends on the diff axis only.

    Body: ``Sum(V[outer, p] * x[map[p]]**2, p)``. Diff w.r.t. ``x[k]``
    yields ``Sum(2 * V[outer, p] * x[map[p]] * KD(k, map[p]), p)``.
    With ``map`` identity, collapse dummy := diff gives
    ``2 * V[outer, diff] * x[map[diff]]``. The matrix is ``Para(V)``,
    the scalar is ``x[map]`` — a Var vector gathered via ``map``,
    depending on diff. Translator must emit
    ``2 * Mat_Mul(Para(V), Diag(iVar(x)[Para(map)]))`` — col-scale.
    """
    from Solverz import LoopEqn, Model, Param, Var
    from Solverz.equation.eqn import LoopEqnDiff
    from Solverz.equation.loop_jac import (
        canonicalize_kronecker, loop_jac_to_solverz_expr,
    )
    from Solverz.sym_algebra.functions import Diag, Mat_Mul
    from Solverz.sym_algebra.symbols import Para

    n = 4
    V_val = np.arange(n * n, dtype=float).reshape(n, n) + 1.0
    m = Model()
    m.x = Var('x', np.ones(n))
    m.V = Param('V', V_val, dim=2, sparse=False)
    m.map_id = Param('map_id', np.arange(n, dtype=np.int64), dtype=int)

    i = sp.Idx('i')
    p = sp.Idx('p')
    x_sym = sp.IndexedBase('x')
    V_sym = sp.IndexedBase('V')
    map_sym = sp.IndexedBase('map_id')
    body = sp.Sum(V_sym[i, p] * x_sym[map_sym[p]]**2, (p, 0, n - 1))
    m.eqn_mut = LoopEqn(
        'eqn_mut', outer_index=i, n_outer=n, body=body,
        var_map={'x': m.x, 'V': m.V, 'map_id': m.map_id},
    )

    k = sp.Idx('_sz_loop_dk')
    raw = sp.diff(body, x_sym[k])
    canonical = canonicalize_kronecker(raw, i, k)
    translated = loop_jac_to_solverz_expr(
        canonical, i, k, n, m.eqn_mut.var_map, n_diff=n,
    )
    # Shape: (const_coeff) * Mat_Mul(Para(V), Diag(vec_of_diff)).
    # sympy may wrap the coeff through Mul — handle both shapes.
    if isinstance(translated, sp.Mul):
        non_num = [a for a in translated.args
                   if not isinstance(a, (sp.Integer, sp.Float, sp.Rational))]
        assert len(non_num) == 1, translated
        inner = non_num[0]
    else:
        inner = translated
    assert isinstance(inner, Mat_Mul), inner
    assert len(inner.args) == 2
    left, right = inner.args
    assert isinstance(left, Para) and left.name == 'V'
    assert isinstance(right, Diag), right

    m.eqn_mut.derive_derivative()
    ed = m.eqn_mut.derivatives['x']
    assert not isinstance(ed, LoopEqnDiff), (
        f"Pattern 4 mutable col-scale must land on J2, got J3 {ed}"
    )


def test_loop_jac_pattern4_mutable_row_gather_col_scale():
    """#133 Pattern 4 mutable case — row-gathered matrix PLUS a
    Var-dependent scalar of diff. Mirrors the fault_heat_network
    ``Sum(Sign(ms[orig[p]]) * KD(k, orig[p]) * V[ns[outer], p], p)``
    shape used in Ts_mixing / Tr_mixing derivatives.
    """
    from Solverz import LoopEqn, Model, Param, Var
    from Solverz.equation.eqn import LoopEqnDiff, _LoopJacSelectMat
    from Solverz.equation.loop_jac import (
        canonicalize_kronecker, loop_jac_to_solverz_expr,
    )
    from Solverz.sym_algebra.functions import Diag, Mat_Mul
    from Solverz.sym_algebra.symbols import Para

    n_source = 5
    n_outer = 3
    n = 4  # dummy range == n_diff; identity map
    V_val = np.arange(n_source * n, dtype=float).reshape(n_source, n)
    ns_val = np.array([2, 0, 4], dtype=np.int64)  # row gather
    m = Model()
    m.ms = Var('ms', np.ones(n))
    m.V = Param('V', V_val, dim=2, sparse=False)
    m.ns = Param('ns', ns_val, dtype=int)
    m.orig = Param('orig', np.arange(n, dtype=np.int64), dtype=int)

    i = sp.Idx('i')
    p = sp.Idx('p')
    ms_sym = sp.IndexedBase('ms')
    V_sym = sp.IndexedBase('V')
    ns_sym = sp.IndexedBase('ns')
    orig_sym = sp.IndexedBase('orig')
    body = sp.Sum(ms_sym[orig_sym[p]]**2 * V_sym[ns_sym[i], p],
                  (p, 0, n - 1))
    m.eqn_mix = LoopEqn(
        'eqn_mix', outer_index=i, n_outer=n_outer, body=body,
        var_map={'ms': m.ms, 'V': m.V, 'ns': m.ns, 'orig': m.orig},
    )

    k = sp.Idx('_sz_loop_dk')
    raw = sp.diff(body, ms_sym[k])
    canonical = canonicalize_kronecker(raw, i, k)
    translated = loop_jac_to_solverz_expr(
        canonical, i, k, n_outer, m.eqn_mix.var_map, n_diff=n,
    )
    # Shape: 2 * Mat_Mul(Mat_Mul(SelectMat_row, Para(V)), Diag(ms_gather))
    inner = translated
    if isinstance(inner, sp.Mul):
        non_num = [a for a in inner.args
                   if not isinstance(a, (sp.Integer, sp.Float, sp.Rational))]
        assert len(non_num) == 1, inner
        inner = non_num[0]
    assert isinstance(inner, Mat_Mul)
    assert len(inner.args) == 2
    left, right = inner.args
    assert isinstance(left, Mat_Mul), left
    assert len(left.args) == 2
    assert isinstance(left.args[0], _LoopJacSelectMat)
    assert isinstance(left.args[1], Para) and left.args[1].name == 'V'
    assert isinstance(right, Diag)

    m.eqn_mix.derive_derivative()
    ed = m.eqn_mix.derivatives['ms']
    assert not isinstance(ed, LoopEqnDiff), (
        f"mutable col-scale + row-gather must land on J2, got J3 {ed}"
    )


def test_loop_jac_pattern4_non_identity_map_select_mat():
    """#133 Pattern 4 non-identity map lands as Mat_Mul(Para, SelectMat).

    Body: ``Sum(V[i, p] * x[map[p]], (p, 0, M-1))`` with ``map`` a
    non-identity injection into ``[0, n_diff)``. Translator must emit
    a constant ``Mat_Mul(Para(V, dim=2), _LoopJacSelectMat(map, M,
    n_diff))`` — the sparsity pattern and numerical values exactly
    match the J3 per-entry kernel, but the block is classified as
    constant and baked into ``_data_`` at module-build time."""
    from Solverz import LoopEqn, Model, Param, Var
    from Solverz.equation.eqn import LoopEqnDiff, _LoopJacSelectMat
    from Solverz.equation.loop_jac import (
        canonicalize_kronecker, loop_jac_to_solverz_expr,
    )
    from Solverz.sym_algebra.functions import Mat_Mul
    from Solverz.sym_algebra.symbols import Para

    n_outer = 3
    n_dummy = 4
    n_diff = 5
    V_val = np.arange(n_outer * n_dummy, dtype=float).reshape(n_outer, n_dummy)
    # map: permutation + padding (values in [0, n_diff), injective)
    permuted = np.array([2, 0, 4, 1], dtype=np.int64)
    m = Model()
    m.x = Var('x', np.zeros(n_diff))
    m.V = Param('V', V_val, dim=2, sparse=False)
    m.map_perm = Param('map_perm', permuted, dtype=int)

    i = sp.Idx('i')
    p = sp.Idx('p')
    x_sym = sp.IndexedBase('x')
    V_sym = sp.IndexedBase('V')
    map_sym = sp.IndexedBase('map_perm')
    body = sp.Sum(V_sym[i, p] * x_sym[map_sym[p]], (p, 0, n_dummy - 1))

    m.eqn_loop = LoopEqn('eqn_loop',
                         outer_index=i, n_outer=n_outer, body=body,
                         var_map={'x': m.x, 'V': m.V, 'map_perm': m.map_perm})

    k = sp.Idx('_sz_loop_dk')
    raw = sp.diff(body, x_sym[k])
    canonical = canonicalize_kronecker(raw, i, k)
    translated = loop_jac_to_solverz_expr(
        canonical, i, k, n_outer, m.eqn_loop.var_map, n_diff=n_diff,
    )
    assert isinstance(translated, Mat_Mul), (
        f"expected Mat_Mul(Para, SelectMat), got {translated!r}"
    )
    assert len(translated.args) == 2
    left, right = translated.args
    assert isinstance(left, Para) and left.name == 'V'
    assert isinstance(right, _LoopJacSelectMat)

    # End-to-end: LoopEqnDiff MUST NOT appear for any derivative.
    m.eqn_loop.derive_derivative()
    assert m.eqn_loop.derivatives, "expected derivative w.r.t. x"
    for ed in m.eqn_loop.derivatives.values():
        assert not isinstance(ed, LoopEqnDiff), (
            f"non-identity Pattern 4 must route {ed.name} to J2, got J3 fallback"
        )



# ----------------------------------------------------------------------
# IndexSet primitive (#129)
# ----------------------------------------------------------------------


def test_index_set_identity_range_attributes():
    """``Set('X', n)`` builds an identity range: ``.is_identity`` is
    True and ``.size`` equals the positional argument. ``.param``
    materialises on demand — it stays unregistered on the model
    unless the body rewriter actually emits a gather through it
    (which happens only when an identity Set is smaller than the
    target it indexes, e.g. a one-element Ref set indexing a 30-bus
    Var)."""
    from Solverz import Set

    s = Set('Bus', 4)
    assert s.is_identity
    assert s.size == 4
    # Materialised ``.param`` carries the expected [0..n) values.
    np.testing.assert_array_equal(s.param.v, np.arange(4))


def test_index_set_explicit_subset_creates_param():
    """An explicit non-identity set materialises a 1-D int Param
    named after the set. Duplicate or negative values raise."""
    import pytest
    from Solverz import Set
    from Solverz.equation.param import ParamBase

    s = Set('PVPQ', np.array([2, 0, 4], dtype=int))
    assert not s.is_identity
    assert isinstance(s.param, ParamBase)
    assert s.size == 3
    np.testing.assert_array_equal(s.param.v, [2, 0, 4])

    with pytest.raises(ValueError, match='duplicate'):
        Set('Bad', [1, 1, 2])
    with pytest.raises(ValueError, match='negative'):
        Set('Neg', [-1, 2])


def test_index_set_subset_loopeqn_end_to_end():
    """End-to-end: a LoopEqn whose outer iterates an explicit subset
    converges through the Newton solver and recovers the pinned
    targets — proving that the Set-based indirect-outer desugaring
    produces a correct F / J pair through ``module_printer`` rendering.
    """
    from Solverz import Set
    import pytest as _pytest  # local alias; file already imports pytest

    n = 6
    subset = np.array([0, 2, 4], dtype=int)
    pin = np.array([1, 3, 5], dtype=int)
    targets = np.array([10.0, 20.0, 30.0, 40.0, 50.0, 60.0])

    m = Model()
    m.x = Var('x', np.zeros(n))
    m.target = Param('target', targets)
    m.Sub = Set('Sub', subset)
    m.Pin = Set('Pin', pin)
    i = m.Sub.idx('i')
    j = m.Pin.idx('j')
    m.eqn_free = LoopEqn('eqn_free', outer_index=i,
                         body=m.x[i] - m.target[i], model=m)
    m.eqn_pin = LoopEqn('eqn_pin', outer_index=j,
                        body=m.x[j] - m.target[j], model=m)

    spf, y0 = m.create_instance()
    mdl, y = _mdl_from_module(spf, y0)
    sol = nr_method(mdl, y)
    np.testing.assert_allclose(sol.y['x'], targets, atol=1e-10)


def test_index_set_outer_kwarg_matches_outer_index():
    """Using ``outer=<IndexSet>`` instead of ``outer_index=<Idx>`` is
    equivalent — both produce the same LoopEqn when the index
    originated from the same set."""
    from Solverz import Set

    n = 4
    m = Model()
    m.x = Var('x', np.zeros(n))
    m.target = Param('target', np.arange(1.0, n + 1))
    m.Sub = Set('Sub', np.array([0, 2], dtype=int))
    i = m.Sub.idx('i')
    eqn_via_outer_index = LoopEqn(
        'e1', outer_index=i, body=m.x[i] - m.target[i], model=m,
    )
    # Reset model so the second LoopEqn doesn't collide
    m2 = Model()
    m2.x = Var('x', np.zeros(n))
    m2.target = Param('target', np.arange(1.0, n + 1))
    m2.Sub = Set('Sub', np.array([0, 2], dtype=int))
    ii = m2.Sub.idx('i')
    eqn_via_outer = LoopEqn(
        'e2', outer=m2.Sub, outer_index=ii,
        body=m2.x[ii] - m2.target[ii], model=m2,
    )
    assert eqn_via_outer_index.n_outer == eqn_via_outer.n_outer == 2


# ---------------------------------------------------------------------
# Issue #149 — a Set-backed outer index composed with a second index map
#
# ``Set.idx('g')`` desugars every access to a gather, so ``m.b[m.back[g]]``
# reaches the code printer as ``b[back[S[g]]]`` — TWO levels of indexing.
# The classifier and the sparsity analyzer both used to require the inner
# index of a map to be a bare ``Idx``, so the block fell back to a dense
# ``n_outer x n_diff`` reservation even though every index is known at
# build time. ``resolve_outer_index_values`` now materialises the whole
# composition, so the pattern is the exact permutation.
# ---------------------------------------------------------------------

_ISSUE149_ROWS = np.array([0, 2, 3, 5, 7, 9, 11, 13], dtype=int)
_ISSUE149_NA = 16
_ISSUE149_N = 8


def _issue149_back():
    back = np.zeros(_ISSUE149_NA, dtype=np.int64)
    back[_ISSUE149_ROWS] = np.arange(_ISSUE149_N)
    return back


def _issue149_model(body_fn, positional=False):
    """Build the coupled model in either the ``Set`` + second-map form
    (the shape issue #149 reports) or the positional form that already
    produced exact sparsity. ``body_fn(m, outer, col)`` receives the
    model, the outer index, and the column index expression."""
    from Solverz import Set

    m = Model()
    m.a = Var('a', np.arange(_ISSUE149_NA, dtype=float) + 1.0)
    m.b = Var('b', np.arange(_ISSUE149_N, dtype=float) + 1.0)
    if positional:
        m.map = Param('map', _ISSUE149_ROWS, dtype=int)
        i = Idx('i', _ISSUE149_N)
        m.c = LoopEqn('c', outer_index=i,
                      body=body_fn(m, m.map[i], i), model=m)
    else:
        m.back = Param('back', _issue149_back(), dtype=int)
        m.S = Set('S', _ISSUE149_ROWS)
        g = m.S.idx('g')
        m.c = LoopEqn('c', outer=m.S, outer_index=g,
                      body=body_fn(m, g, m.back[g]), model=m)
    m.pin = Eqn('pin', m.a - 1.0)
    return m


def _fd_jac(F, y, p, h=1e-6):
    """Central-difference Jacobian. Copies every residual — a rendered
    ``F`` may reuse one output buffer, in which case ``F(y+h) - F(y-h)``
    on the raw returns is identically zero."""
    f0 = np.array(F(y, p), copy=True)
    J = np.zeros((f0.size, y.size))
    for j in range(y.size):
        yp = y.copy(); yp[j] += h
        ym = y.copy(); ym[j] -= h
        J[:, j] = (np.array(F(yp, p), copy=True)
                   - np.array(F(ym, p), copy=True)) / (2 * h)
    return J


def test_issue149_resolve_outer_index_values_composes_maps():
    """``resolve_outer_index_values`` materialises an index expression
    of any nesting depth into the concrete column vector."""
    from Solverz.equation.loop_jac import resolve_outer_index_values

    n = _ISSUE149_N
    back = _issue149_back()
    second = (np.arange(n) + 3) % n
    var_map = {
        'S': Param('S', _ISSUE149_ROWS, dtype=int),
        'back': Param('back', back, dtype=int),
        'back2': Param('back2', second, dtype=int),
    }
    g = sp.Idx('g', n)
    S = sp.IndexedBase('S')
    back_b = sp.IndexedBase('back')
    back2_b = sp.IndexedBase('back2')

    def resolve(expr):
        return resolve_outer_index_values(expr, g, n, var_map)

    np.testing.assert_array_equal(resolve(g), np.arange(n))
    np.testing.assert_array_equal(resolve(g + 2), np.arange(n) + 2)
    np.testing.assert_array_equal(resolve(S[g]), _ISSUE149_ROWS)
    # Two levels — the shape issue #149 reports.
    np.testing.assert_array_equal(resolve(back_b[S[g]]),
                                  back[_ISSUE149_ROWS])
    # Three levels — the recursion is not capped at two.
    np.testing.assert_array_equal(resolve(back2_b[back_b[S[g]]]),
                                  second[back[_ISSUE149_ROWS]])


def test_issue149_resolve_outer_index_values_refuses_unresolvable():
    """The resolver returns ``None`` — never a guess — when the map is
    time-varying, non-integer, addresses out of range, or is rooted at
    something other than the outer index. Every caller then falls back
    to its own conservative path."""
    from Solverz import TimeSeriesParam
    from Solverz.equation.loop_jac import resolve_outer_index_values

    n = _ISSUE149_N
    var_map = {
        'S': Param('S', _ISSUE149_ROWS, dtype=int),
        'frac': Param('frac', np.arange(n) + 0.5),
        'short': Param('short', np.arange(3), dtype=int),
        'ts': TimeSeriesParam('ts', v_series=[0, 1], time_series=[0, 1]),
    }
    g = sp.Idx('g', n)
    other = sp.Idx('other', n)
    S = sp.IndexedBase('S')

    def resolve(expr):
        return resolve_outer_index_values(expr, g, n, var_map)

    assert resolve(other) is None                 # not the outer index
    assert resolve(sp.IndexedBase('frac')[g]) is None
    assert resolve(sp.IndexedBase('ts')[g]) is None
    # ``short`` has 3 entries but ``S[g]`` addresses up to 13.
    assert resolve(sp.IndexedBase('short')[S[g]]) is None
    assert resolve(sp.IndexedBase('missing')[g]) is None


def test_issue149_composed_index_classifies_to_select_mat():
    """``KD(diff, back[S[g]])`` is a permutation and must translate to a
    constant ``_LoopJacSelectMat``, not raise ``NotImplementedError``
    into the dense Phase J3 fallback."""
    from Solverz.equation.eqn import _LoopJacSelectMat
    from Solverz.equation.loop_jac import (
        canonicalize_kronecker, loop_jac_to_solverz_expr,
    )

    m = _issue149_model(lambda mm, row, col: mm.a[row] - mm.b[col])
    le = m.c
    k = sp.Idx('_sz_loop_dk')
    canonical = canonicalize_kronecker(
        sp.diff(le.body, sp.IndexedBase('b')[k]), le.outer_index, k)
    translated = loop_jac_to_solverz_expr(
        canonical, le.outer_index, k, le.n_outer, le.var_map,
        n_diff=_ISSUE149_N)

    select = [a for a in sp.preorder_traversal(translated)
              if isinstance(a, _LoopJacSelectMat)]
    assert len(select) == 1, f'expected one selection matrix, got {translated}'
    cols = [int(c) for c in select[0].args[0].args]
    assert cols == _issue149_back()[_ISSUE149_ROWS].tolist()


def test_issue149_composed_index_sparsity_is_the_permutation():
    """The structural analyzer reserves ``n_outer`` entries, not the
    full ``n_outer x n_diff`` block, and emits no dense-fallback
    warning."""
    import warnings

    from Solverz.equation.loop_jac import (
        canonicalize_kronecker, compute_loop_jac_sparsity,
    )

    # A nonlinear coefficient keeps the block on the Phase J3 kernel, so
    # this exercises the sparsity analyzer rather than the classifier.
    m = _issue149_model(
        lambda mm, row, col: mm.a[row] ** 2 - sin(mm.b[col]))
    le = m.c
    k = sp.Idx('_sz_loop_dk')
    canonical = canonicalize_kronecker(
        sp.diff(le.body, sp.IndexedBase('b')[k]), le.outer_index, k)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        rows, cols = compute_loop_jac_sparsity(
            canonical, le.outer_index, k, le.var_map,
            le.n_outer, _ISSUE149_N)

    assert not [w for w in caught if 'dense fallback' in str(w.message)]
    assert len(rows) == _ISSUE149_N, (
        f'expected the {_ISSUE149_N}-entry permutation, got {len(rows)} '
        f'(dense would be {_ISSUE149_N * _ISSUE149_N})'
    )
    expected = _issue149_back()[_ISSUE149_ROWS]
    got = dict(zip(rows.tolist(), cols.tolist()))
    assert got == {i: int(expected[i]) for i in range(_ISSUE149_N)}


def test_issue149_set_plus_map_matches_positional_end_to_end():
    """The ``Set`` + second-map formulation and the positional one must
    render to the same Jacobian — same nnz, same values."""
    def body(mm, row, col):
        return mm.a[row] - mm.b[col]

    mdl_s, y_s = _mdl_from_module(*_issue149_model(body).create_instance())
    mdl_p, y_p = _mdl_from_module(
        *_issue149_model(body, positional=True).create_instance())

    yv = np.asarray(y_s.array, dtype=float)
    J_s = mdl_s.J(yv, mdl_s.p)
    J_p = mdl_p.J(np.asarray(y_p.array, dtype=float), mdl_p.p)

    exact = _ISSUE149_NA + 2 * _ISSUE149_N   # pin diagonal + both couplings
    assert J_s.nnz == J_p.nnz == exact
    np.testing.assert_allclose(J_s.toarray(), J_p.toarray(), atol=1e-12)


def test_issue149_composed_index_jacobian_matches_finite_difference():
    """Sparsity must be a superset of the true pattern and the stored
    values must be right — a permutation reservation is only correct if
    no true nonzero falls outside it."""
    m = _issue149_model(
        lambda mm, row, col: mm.a[row] ** 2 - sin(mm.b[col]))
    mdl, y = _mdl_from_module(*m.create_instance())
    rng = np.random.default_rng(0)
    yv = np.asarray(y.array, dtype=float) + 0.1 * rng.standard_normal(
        len(y.array))

    J = mdl.J(yv, mdl.p)
    J_fd = _fd_jac(mdl.F, yv, mdl.p)
    np.testing.assert_allclose(J.toarray(), J_fd, atol=1e-6)

    coo = csc_array(J).tocoo()
    covered = np.zeros(J.shape, dtype=bool)
    covered[coo.row, coo.col] = True
    missing = int(((np.abs(J_fd) > 1e-6) & ~covered).sum())
    assert missing == 0, f'{missing} true nonzeros outside the pattern'


def test_issue149_composed_index_newton_matches_positional():
    """Both formulations converge to the same solution."""
    def body(mm, row, col):
        return mm.a[row] ** 2 - sin(mm.b[col]) - 1.0

    mdl_s, y_s = _mdl_from_module(*_issue149_model(body).create_instance())
    mdl_p, y_p = _mdl_from_module(
        *_issue149_model(body, positional=True).create_instance())
    sol_s = nr_method(mdl_s, y_s)
    sol_p = nr_method(mdl_p, y_p)
    np.testing.assert_allclose(np.asarray(sol_s.y.array, dtype=float),
                               np.asarray(sol_p.y.array, dtype=float),
                               atol=1e-10)


def test_loop_eqn_outer_range_shorter_than_var_renders():
    """A LoopEqn whose outer range is shorter than the Var it indexes
    needs a RECTANGULAR identity block. ``_LoopJacEye`` used to emit a
    square ``np.eye(n_outer)`` unconditionally, so ``JacBlock`` rejected
    the ``(n-1, n-1)`` value against an ``n``-long variable."""
    n = 6
    targets = np.arange(1.0, n + 1)

    m = Model()
    m.x = Var('x', np.zeros(n))
    m.target = Param('target', targets)
    i = Idx('i', n - 1)
    m.free = LoopEqn('free', outer_index=i,
                     body=m.x[i] - m.target[i], model=m)
    m.last = Eqn('last', m.x[n - 1] - targets[n - 1])

    mdl, y = _mdl_from_module(*m.create_instance())
    sol = nr_method(mdl, y)
    np.testing.assert_allclose(sol.y['x'], targets, atol=1e-10)


def test_loop_eqn_shifted_outer_index_keeps_exact_sparsity():
    """``m.x[i + 1] - m.x[i]`` over a range one shorter than ``x``. The
    shifted index used to be a special case in the sparsity analyzer;
    it now resolves through the same path as an index map, and the
    pattern must stay the two-band structure rather than widen."""
    n = 8
    m = Model()
    m.x = Var('x', np.zeros(n))
    i = Idx('i', n - 1)
    m.diff = LoopEqn('diff', outer_index=i,
                     body=m.x[i + 1] - m.x[i] - 1.0, model=m)
    m.anchor = Eqn('anchor', m.x[0])

    mdl, y = _mdl_from_module(*m.create_instance())
    J = mdl.J(np.asarray(y.array, dtype=float), mdl.p)
    # (n-1) rows with two entries each, plus the 1-entry anchor row.
    assert J.nnz == 2 * (n - 1) + 1
    sol = nr_method(mdl, y)
    np.testing.assert_allclose(sol.y['x'], np.arange(float(n)), atol=1e-10)


def test_issue149_sum_kd_with_set_backed_row_axis():
    """A `Set`-backed outer index selecting rows of a sparse 2-D Param
    inside a `Sum`, with the summed Var reached through a column map.

    This is the incidence-matrix shape network models use, e.g.
    ``Sum(V_in[NonSlack[i], p] * m[p], p)``. The Sum-KD branch of the
    sparsity analyzer reads the row axis through ``_classify_axis``,
    whose payload is now the resolved index array rather than a Param
    name, so a truth test on it raises
    ``ValueError: The truth value of an array ... is ambiguous``.
    Guards the ``is not None`` test that replaced it.
    """
    from Solverz import Set

    n_node, n_pipe = 6, 9
    rng = np.random.default_rng(3)
    # Each pipe leaves one node and enters another.
    from_node = rng.integers(0, n_node, n_pipe)
    to_node = np.array([(f + 1 + rng.integers(0, n_node - 1)) % n_node
                        for f in from_node])
    V = np.zeros((n_node, n_pipe))
    V[from_node, np.arange(n_pipe)] = -1.0
    V[to_node, np.arange(n_pipe)] = 1.0

    non_slack = np.array([i for i in range(n_node) if i != 0], dtype=int)

    m = Model()
    m.q = Var('q', np.ones(n_pipe))
    m.V = Param('V', csc_array(V), dim=2, sparse=True)
    m.p2n = Param('p2n', to_node.astype(int), dtype=int)   # pipe -> node
    m.NonSlack = Set('NonSlack', non_slack)
    i_ns = m.NonSlack.idx('i_ns')
    p_p = Idx('p_p', n_pipe)

    m.balance = LoopEqn(
        'balance', outer=m.NonSlack, outer_index=i_ns,
        body=Sum(m.V[i_ns, p_p] * m.q[m.p2n[p_p]], p_p) - 1.0, model=m)
    # Square the system: the LoopEqn supplies ``non_slack.size`` rows,
    # the remaining pipes are pinned.
    for extra in range(n_pipe - non_slack.size):
        setattr(m, f'fix{extra}', Eqn(f'fix{extra}', m.q[extra] - 1.0))

    mdl, y = _mdl_from_module(*m.create_instance())
    yv = np.asarray(y.array, dtype=float)
    J = mdl.J(yv, mdl.p)
    J_fd = _fd_jac(mdl.F, yv, mdl.p)
    np.testing.assert_allclose(J.toarray(), J_fd, atol=1e-6)

    coo = csc_array(J).tocoo()
    covered = np.zeros(J.shape, dtype=bool)
    covered[coo.row, coo.col] = True
    missing = int(((np.abs(J_fd) > 1e-6) & ~covered).sum())
    assert missing == 0, f'{missing} true nonzeros outside the pattern'


# --------------------------------------------------------------------------- #
# Issue #151. A ``Set`` whose values form the leading range ``0..k-1`` of a
# larger index space is flagged ``is_identity``. On a sparse 2-D Param the
# body rewriter could not read the Param's first-axis length, dropped the
# gather, and the sparsity analyzer then took every stored row of the Param
# for a ``k``-row block, so ``render()`` failed in ``FormJac``. The same
# clipping defect hit a plain ``Idx`` outer range shorter than the Param.
# --------------------------------------------------------------------------- #

def _issue151_model(outer_kind, linear):
    from Solverz import Set

    n = 5
    A = csc_array(np.eye(n) + np.diag(np.ones(n - 1), 1)
                  + np.diag(np.ones(n - 1), -1))
    m = Model()
    m.x = Var('x', np.full(n, 1.3))
    m.A = Param('A', A, dim=2, sparse=True)
    m.Bus = Set('Bus', n)
    j = m.Bus.idx('j')
    if outer_kind == 'set':
        m.Head = Set('Head', [0, 1, 2])   # == arange(3), a subset of 5 rows
        i = m.Head.idx('i_head151')
    else:
        i = Idx('i_idx151', 3)
    if linear:
        body = Sum(m.A[i, j] * m.x[j], j) - 1.0
    else:
        body = m.x[i] * Sum(m.A[i, j] * m.x[j] ** 2, j) - 1.0
    m.row = LoopEqn('row', outer_index=i, body=body, model=m)
    m.Tail = Set('Tail', [3, 4])
    k = m.Tail.idx('k_tail151')
    m.pin = LoopEqn('pin', outer_index=k, body=m.x[k] - 1.0, model=m)
    return m, A.toarray()


def _issue151_check(outer_kind, linear):
    m, A = _issue151_model(outer_kind, linear)
    spf, y0 = m.create_instance()
    d = spf.EQNs['row'].derivatives['x']
    if hasattr(d, '_sparsity_row'):
        assert int(np.max(d._sparsity_row)) < d.n_outer
    mdl, y = _mdl_from_module(spf, y0)
    yv = np.asarray(y.array, dtype=float)
    J = mdl.J(yv, mdl.p).toarray()
    np.testing.assert_allclose(J, _fd_jac(mdl.F, yv, mdl.p), atol=1e-6)
    from Solverz import Opt
    sol = nr_method(mdl, y, Opt(ite_tol=1e-10))
    assert sol.stats.succeed
    x = np.asarray(sol.y['x'])
    res = A[:3] @ x - 1.0 if linear else x[:3] * (A[:3] @ x ** 2) - 1.0
    np.testing.assert_allclose(res, 0.0, atol=1e-9)
    np.testing.assert_allclose(x[3:], 1.0, atol=1e-10)


def test_issue151_leading_range_set_gathers_sparse_param():
    m, _ = _issue151_model('set', linear=False)
    spf, _ = m.create_instance()
    assert 'A[Head[i_head151], j]' in str(spf.EQNs['row'].body)
    _issue151_check('set', linear=False)


def test_issue151_leading_range_set_linear_body():
    _issue151_check('set', linear=True)


def test_issue151_plain_idx_shorter_than_param_rows():
    _issue151_check('idx', linear=False)


def test_issue151_target_first_axis_len_reads_sparse_shape():
    from Solverz.equation.eqn import _target_first_axis_len
    assert _target_first_axis_len(
        Param('A151', csc_array(np.eye(4)), dim=2, sparse=True)) == 4
    assert _target_first_axis_len(Param('b151', np.zeros(7))) == 7


def test_issue151_plain_idx_shorter_than_param_rows_linear_body():
    """The constant-Param path (Phase J1) must slice the Param to the
    leading ``n_outer`` rows instead of returning the whole matrix."""
    _issue151_check('idx', linear=True)


def _assert_canonical_sane(name, canonical):
    """Delegate to the production invariant check so the test and the
    library can never drift apart. See
    ``Solverz.equation.loop_jac.canonical_problems`` for what the two
    invariants are and why violating either yields a Jacobian that is
    wrong rather than merely over-reserved.
    """
    from Solverz.equation.loop_jac import canonical_problems

    problems = canonical_problems(canonical)
    assert not problems, f"{name}: " + "; ".join(problems)


def _polar_pf_model(nb=6, mismatch_dummy=False):
    """A model with the exact shape of SolUtil's polar power flow.

    Four ``Set``s of three different kinds meet in one model, which is
    what makes this the regression case for the whole ``Set`` /
    ``LoopEqn`` interaction:

    - ``Bus``, an identity set whose size equals the target length, so
      its index stays bare and serves as the ``Sum`` dummy;
    - ``PVPQ`` and ``PQ``, genuine subsets, so their accesses are
      gathered and reach the analyzer as ``PVPQ[i_p]``;
    - ``RefPV`` and ``Ref``, identity sets SHORTER than the target, so
      they are gathered as well.

    Injections are back-solved from a chosen operating point, so the
    Newton solve from a flat start must recover it exactly.

    With ``mismatch_dummy`` the ``Sum`` limits carry a plain
    ``sp.Idx('j', nb)`` while the ``Sum`` bodies keep the ``SetIdx``
    from ``Bus``. The two have the same label and the same bounds and
    compare unequal, which is the state the cookbook CI reaches and
    which every structural test in ``loop_jac`` must tolerate.
    """
    from Solverz import Set

    ref = [0]
    pv = [1, 2]
    pq = list(range(3, nb))
    pv_pq_arr = np.array(pv + pq, dtype=int)
    pq_arr = np.array(pq, dtype=int)
    ref_pv_arr = np.array(ref + pv, dtype=int)
    ref_arr = np.array(ref, dtype=int)

    # Ring plus chords, with shunts so the Jacobian is not singular.
    Y = np.zeros((nb, nb), dtype=complex)
    for a in range(nb):
        b = (a + 1) % nb
        y = 1.0 / complex(0.02 + 0.005 * a, 0.06 + 0.01 * a)
        Y[a, a] += y + 0.01j
        Y[b, b] += y
        Y[a, b] -= y
        Y[b, a] -= y

    Vm_t = np.array([1.04, 1.03, 1.02] + [0.99 - 0.004 * k
                                          for k in range(nb - 3)])
    Va_t = np.array([0.0] + [-0.02 * (k + 1) for k in range(nb - 1)])

    G, B = Y.real, Y.imag
    th = Va_t[:, None] - Va_t[None, :]
    P_t = Vm_t * ((Vm_t[None, :] * (G * np.cos(th) + B * np.sin(th))).sum(1))
    Q_t = Vm_t * ((Vm_t[None, :] * (G * np.sin(th) - B * np.cos(th))).sum(1))

    m = Model()
    m.Vm = Var('Vm', np.ones(nb))
    m.Va = Var('Va', np.zeros(nb))
    m.Gbus = Param('Gbus', csc_array(G), dim=2, sparse=True)
    m.Bbus = Param('Bbus', csc_array(B), dim=2, sparse=True)
    m.Pg = Param('Pg', P_t)
    m.Qg = Param('Qg', Q_t)
    m.Pd = Param('Pd', np.zeros(nb))
    m.Qd = Param('Qd', np.zeros(nb))
    m.Vm_pinned = Param('Vm_pinned', Vm_t[ref_pv_arr])
    m.Va_pinned = Param('Va_pinned', Va_t[ref_arr])

    m.Bus = Set('Bus', nb)
    m.PVPQ = Set('PVPQ', pv_pq_arr)
    m.PQ = Set('PQ', pq_arr)
    m.RefPV = Set('RefPV', ref_pv_arr)
    m.Ref = Set('Ref', ref_arr)

    i_p = m.PVPQ.idx('i_p')
    i_q = m.PQ.idx('i_q')
    j = m.Bus.idx('j')
    # The limit index and the body index are the same object unless the
    # caller asks for the mismatch.
    j_lim = sp.Idx('j', nb) if mismatch_dummy else j

    def walk(idx, P):
        return Sum(m.Vm[j] * P[idx, j] * cos(m.Va[idx] - m.Va[j]),
                   (j_lim, 0, nb - 1))

    def walk_s(idx, P):
        return Sum(m.Vm[j] * P[idx, j] * sin(m.Va[idx] - m.Va[j]),
                   (j_lim, 0, nb - 1))

    body_P = (
        m.Vm[i_p] * walk(i_p, m.Gbus)
        + m.Vm[i_p] * walk_s(i_p, m.Bbus)
        + m.Pd[i_p] - m.Pg[i_p]
    )
    m.P_eqn = LoopEqn('P_eqn', outer_index=i_p, body=body_P, model=m)

    body_Q = (
        m.Vm[i_q] * walk_s(i_q, m.Gbus)
        - m.Vm[i_q] * walk(i_q, m.Bbus)
        + m.Qd[i_q] - m.Qg[i_q]
    )
    m.Q_eqn = LoopEqn('Q_eqn', outer_index=i_q, body=body_Q, model=m)

    i_vp = m.RefPV.idx('i_vp')
    i_vr = m.Ref.idx('i_vr')
    m.Vm_pin = LoopEqn('Vm_pin', outer_index=i_vp,
                       body=m.Vm[i_vp] - m.Vm_pinned[i_vp], model=m)
    m.Va_pin = LoopEqn('Va_pin', outer_index=i_vr,
                       body=m.Va[i_vr] - m.Va_pinned[i_vr], model=m)
    return m, Vm_t, Va_t


def test_loop_eqn_polar_pf_set_jacobian_is_exact():
    """Regression for the ``Set`` / ``SetIdx`` / ``Sum`` interaction that
    broke SolUtil's polar power flow on the cookbook CI.

    The symptom there was a ``dense fallback triggered for 8x9 block``
    warning followed by a Newton divergence to ``max|F| = 6e20`` with no
    NaN anywhere — a finite but WRONG Jacobian, not merely an
    over-reserved one. The cause was a ``KroneckerDelta`` that names a
    ``Sum``'s bound dummy being left outside that ``Sum``, because the
    delta's index and the limit's index had stopped comparing equal.

    Four assertions, ordered so the first one to fail names the defect:

    1. no dense-fallback warning while the derivatives are derived;
    2. every canonical expression passes ``_assert_canonical_sane``;
    3. the assembled ``J`` matches a central-difference Jacobian;
    4. Newton recovers the operating point the injections were built from.
    """
    m, Vm_t, Va_t = _polar_pf_model(nb=6)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        spf, y0 = m.create_instance()
    fallback = [str(w.message) for w in caught
                if 'dense fallback' in str(w.message)]
    assert not fallback, (
        "compute_loop_jac_sparsity gave up on an exactly-classifiable "
        "block: " + " | ".join(fallback)
    )

    for eqn_name in ('P_eqn', 'Q_eqn'):
        eqn = getattr(m, eqn_name)
        for var_name, ed in eqn.derivatives.items():
            canonical = getattr(ed, 'canonical', None)
            if canonical is not None:
                _assert_canonical_sane(f'{eqn_name} d/d{var_name}',
                                       canonical)

    mdl, y = _mdl_from_module(spf, y0, jit=False)

    from Solverz import Vars

    y_probe = Vars(y.a, y.array.copy())
    y_probe['Vm'] = Vm_t + 0.01
    y_probe['Va'] = Va_t + 0.005
    J = np.asarray(mdl.J(y_probe, mdl.p).todense())

    n = y_probe.array.size
    J_fd = np.zeros_like(J)
    h = 1e-6
    for c in range(n):
        yp = Vars(y.a, y_probe.array.copy())
        ym = Vars(y.a, y_probe.array.copy())
        yp.array[c] += h
        ym.array[c] -= h
        # ``F_`` returns a reused output buffer, so both calls must be
        # copied before they are subtracted or the difference cancels.
        Fp = np.array(mdl.F(yp, mdl.p), copy=True)
        Fm = np.array(mdl.F(ym, mdl.p), copy=True)
        J_fd[:, c] = (Fp - Fm) / (2 * h)
    np.testing.assert_allclose(J, J_fd, rtol=2e-5, atol=2e-6)

    sol = nr_method(mdl, y)
    assert sol.stats.succeed, f"Newton failed: {sol.stats}"
    np.testing.assert_allclose(sol.y['Vm'], Vm_t, atol=1e-8)
    np.testing.assert_allclose(sol.y['Va'], Va_t, atol=1e-8)


def test_loop_eqn_polar_pf_survives_a_mismatched_sum_dummy_object():
    """The same model, built so the ``Sum`` limit index and the ``Sum``
    body index are two objects of one label.

    This is the state the cookbook CI reaches, reproduced deliberately
    rather than waited for. ``Set.idx`` returns a ``SetIdx`` carrying
    its set's token as a third argument, so it compares unequal to a
    plain ``sp.Idx`` of the same label and bounds, by design for issue
    161. Every structural test in ``loop_jac`` compares indices by
    label through ``_name_of``, except for a handful that used raw
    SymPy equality; where the two policies disagree,
    ``_canonicalize_sum`` fails to match the ``KroneckerDelta`` against
    the dummy, lifts it out of the ``Sum`` it belongs to, and leaves it
    naming a bound variable. The generated Jacobian is then finite and
    wrong, and Newton diverges without a single NaN.

    The same four assertions as the well-formed case must hold, and the
    Jacobian must still match a central difference.
    """
    m, Vm_t, Va_t = _polar_pf_model(nb=6, mismatch_dummy=True)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        spf, y0 = m.create_instance()
    bad = [str(w.message) for w in caught
           if 'dense fallback' in str(w.message)]
    assert not bad, " | ".join(bad)

    for eqn_name in ('P_eqn', 'Q_eqn'):
        eqn = getattr(m, eqn_name)
        for var_name, ed in eqn.derivatives.items():
            canonical = getattr(ed, 'canonical', None)
            if canonical is not None:
                _assert_canonical_sane(f'{eqn_name} d/d{var_name}',
                                       canonical)

    from Solverz import Vars

    mdl, y = _mdl_from_module(spf, y0, jit=False)
    y_probe = Vars(y.a, y.array.copy())
    y_probe['Vm'] = Vm_t + 0.01
    y_probe['Va'] = Va_t + 0.005
    J = np.asarray(mdl.J(y_probe, mdl.p).todense())

    J_fd = np.zeros_like(J)
    h = 1e-6
    for c in range(y_probe.array.size):
        yp = Vars(y.a, y_probe.array.copy())
        ym = Vars(y.a, y_probe.array.copy())
        yp.array[c] += h
        ym.array[c] -= h
        Fp = np.array(mdl.F(yp, mdl.p), copy=True)
        Fm = np.array(mdl.F(ym, mdl.p), copy=True)
        J_fd[:, c] = (Fp - Fm) / (2 * h)
    np.testing.assert_allclose(J, J_fd, rtol=2e-5, atol=2e-6)

    sol = nr_method(mdl, y)
    assert sol.stats.succeed, f"Newton failed: {sol.stats}"
    np.testing.assert_allclose(sol.y['Vm'], Vm_t, atol=1e-8)
    np.testing.assert_allclose(sol.y['Va'], Va_t, atol=1e-8)


def test_check_canonical_invariants_raises_on_a_lifted_delta():
    """The guard must stop the build on the two states it exists for, and
    stay silent on the shapes a sound canonicalisation legitimately
    produces (issue #177).

    A ``KroneckerDelta`` naming a ``Sum``'s dummy from OUTSIDE that
    ``Sum`` is the shape the cookbook CI produced. It is not a slow
    Jacobian, it is a wrong one, and nothing downstream notices, so this
    is the only place it can be caught. The delta that names the OUTER
    index rather than the dummy is the legitimate pulled-out form and
    must not be reported.
    """
    import pytest
    from sympy.functions.special.tensor_functions import KroneckerDelta

    from Solverz.equation.loop_jac import (UnsoundLoopJacobianError,
                                           canonical_problems,
                                           check_canonical_invariants)

    k = sp.Idx('_sz_loop_dk')
    i = sp.Idx('i', 6)
    j = sp.Idx('j', 6)
    f = sp.IndexedBase('f')

    sound = KroneckerDelta(k, i) * sp.Sum(f[j], (j, 0, 5))
    assert canonical_problems(sound) == []
    assert check_canonical_invariants(sound) == []

    lifted = KroneckerDelta(k, j) * sp.Sum(f[j], (j, 0, 5))
    with pytest.raises(UnsoundLoopJacobianError,
                       match='structurally unsound for eqn x') as info:
        check_canonical_invariants(lifted, 'eqn', 'x')
    assert len(info.value.problems) == 1
    assert 'occurs outside every Sum' in info.value.problems[0]
    assert 'would be wrong' in str(info.value)

    # Two objects of one label. Built the way Set.idx makes reachable:
    # a SetIdx and a plain Idx of the same name and bounds.
    from Solverz.equation.eqn import IndexSet

    j_set = IndexSet('S', 6).idx('j')
    twins = f[j_set] + f[j]
    problems = canonical_problems(twins)
    # The twin index and every Indexed built on it are both reported,
    # which is the pattern the cookbook CI showed: i_p twice and
    # PVPQ[i_p] twice in one expression.
    idx_problem = [x for x in problems if x.startswith("index label 'j'")]
    assert len(idx_problem) == 1
    assert 'SetIdx' in idx_problem[0] and 'Idx(' in idx_problem[0]
    assert any(x.startswith("index label 'f[j]'") for x in problems)
    with pytest.raises(UnsoundLoopJacobianError, match='assembled by label'):
        check_canonical_invariants(twins)


def _sin_walker_module(tmp_path, name, G):
    """Render ``b[i] - sum_j sin(G[i, j] x[j])`` with ``jit=True`` and return
    the generated ``num_func.py`` source. ``sin`` keeps the Jacobian a loop
    kernel that reads ``G[i, k]`` at every nonzero of the block."""
    n = G.shape[0]
    m = Model()
    m.x = Var('x', np.ones(n))
    m.G = Param('G', G, dim=2, sparse=True)
    m.b = Param('b', np.ones(n))
    i, j = sp.Idx('i'), sp.Idx('j')
    xs, Gs, bs = sp.IndexedBase('x'), sp.IndexedBase('G'), sp.IndexedBase('b')
    m.eqn = LoopEqn('eqn', outer_index=i, n_outer=n,
                    body=bs[i] - sp.Sum(sp.sin(Gs[i, j] * xs[j]), (j, 0, n - 1)),
                    var_map={'x': m.x, 'G': m.G, 'b': m.b})
    spf, y0 = m.create_instance()
    module_printer(spf, y0, name, directory=str(tmp_path), jit=True).render()
    return (tmp_path / name / 'num_func.py').read_text()


def _import_and_check_sin_walker(tmp_path, name, G, cached):
    """Import the module of :func:`_sin_walker_module`, check F and J against
    their closed forms at ``x = 1``, and assert that Numba refused to cache
    nothing and wrote an index file for every function named in ``cached``."""
    sys.path.insert(0, str(tmp_path))
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            mod = importlib.import_module(name)
            F = mod.mdl.F(mod.y, mod.mdl.p)
            J = mod.mdl.J(mod.y, mod.mdl.p)
        refusals = [str(w.message) for w in caught if 'Cannot cache' in str(w.message)]
        assert refusals == []
        sinG = csc_array((np.sin(G.data), G.indices, G.indptr), shape=G.shape)
        np.testing.assert_allclose(F, 1.0 - np.asarray(sinG.sum(axis=1)).ravel(), atol=1e-12)
        ref = csc_array((-G.data * np.cos(G.data), G.indices, G.indptr), shape=G.shape)
        assert abs(J - ref).max() < 1e-12
        # every compiled function left an index file in its own cache directory
        num_func = sys.modules[f'{name}.num_func']
        for fn in cached:
            cache_dir = getattr(num_func, fn)._cache._cache_path
            assert any(f.startswith(f'num_func.{fn}-') and f.endswith('.nbi') for f in os.listdir(cache_dir)), fn
    finally:
        sys.path.remove(str(tmp_path))
        for k in [k for k in sys.modules if k.startswith(name)]:
            del sys.modules[k]


def test_loop_eqn_walker_above_one_megabyte_is_cached_by_numba(tmp_path):
    """A CSR array of a sparse walker, or a row / column array of a loop
    Jacobian kernel, that exceeds Numba's limit for frozen global arrays
    reaches the compiled functions as an argument, so Numba caches them
    (issue #162). An array under the limit stays a module-level global even
    when its walker's other arrays are over it (issue #170): here ``indptr``
    holds 20 001 entries, 160 kB, while ``data``, ``indices`` and the
    kernel's row, column and position arrays hold 170 000 entries, 1.36 MB
    each. The kernel reads ``G[i, k]`` at the position of the nonzero, and
    no function searches a row of ``G`` (issue #179)."""
    import re

    from scipy.sparse import random as sp_random, eye as sp_eye

    from Solverz.equation.eqn import numba_freezes

    n = 20000
    rng = np.random.default_rng(0)
    G = csc_array(sp_random(n, n, density=150000 / n ** 2, format='csc', random_state=rng) + sp_eye(n) * 0.5)
    csr = G.tocsr()
    assert not numba_freezes(csr.data.astype(float))
    assert not numba_freezes(csr.indices.astype(np.int64))
    assert numba_freezes(csr.indptr.astype(np.int64))

    name = 'sz_test_big_walker'
    src = _sin_walker_module(tmp_path, name, G)
    walkers = '_sz_csr_G_data, _sz_csr_G_indices'
    assert re.search(rf'def inner_F0\(.*{walkers}\):', src)
    assert re.search(rf'return inner_F\(_F_, .*{walkers}\)', src)
    pos = '_sz_loop_jac_pos_0_0'
    assert re.search(rf'def inner_J\(_data_, .*_sz_loop_jac_row_0, _sz_loop_jac_col_0, {walkers}, {pos}\):', src)
    assert '_sz_csr_G_point' not in src
    assert re.search(rf'_sz_loop_jac_kernel_0\(.*_sz_loop_jac_row_0, _sz_loop_jac_col_0, {walkers}, {pos}\)', src)
    # indptr is read as the module-level global, and no function receives it
    assert '_sz_csr_G_indptr = setting["_sz_csr_G_indptr"]' in src
    assert not [p for _, p in re.findall(r'^def (\w+)\((.*)\):', src, re.M) if '_sz_csr_G_indptr' in p]
    _import_and_check_sin_walker(tmp_path, name, G,
                                 ('inner_F0', 'inner_F', 'inner_J', '_sz_loop_jac_kernel_0'))


def test_loop_eqn_walker_under_the_freeze_limit_stays_a_global(tmp_path):
    """When every array is under Numba's limit, no compiled function receives
    a CSR or a row / column array, as before issue #162. Numba freezes each
    of them into a constant and still caches the function, so passing them
    as arguments bought nothing and slowed F by up to a factor of 1.7 on the
    small power-flow cases (issue #170)."""
    import re

    n = 200
    rng = np.random.default_rng(1)
    dense = np.where(rng.random((n, n)) < 0.05, rng.standard_normal((n, n)), 0.0) + 0.5 * np.eye(n)
    G = csc_array(dense)

    name = 'sz_test_small_walker'
    src = _sin_walker_module(tmp_path, name, G)
    signatures = dict(re.findall(r'^def (\w+)\((.*)\):', src, re.M))
    received = {fn: p for fn, p in signatures.items() if '_sz_csr_' in p or '_sz_loop_jac_' in p}
    assert received == {}
    assert '_sz_csr_G_point' not in signatures
    assert re.search(r'_sz_loop_jac_kernel_0\(.*_sz_loop_jac_row_0, _sz_loop_jac_col_0, _sz_loop_jac_pos_0_0\)', src)
    for key in ('_sz_csr_G_data', '_sz_csr_G_indices', '_sz_csr_G_indptr', '_sz_loop_jac_pos_0_0'):
        assert f'{key} = setting["{key}"]' in src
    _import_and_check_sin_walker(tmp_path, name, G,
                                 ('inner_F0', 'inner_F', 'inner_J', '_sz_loop_jac_kernel_0'))


def test_numba_freeze_limit_matches_numba(tmp_path):
    """``numba_freezes`` repeats a limit that Numba keeps in a local variable,
    so this pins it to the installed Numba. A global array of exactly
    ``_NUMBA_FREEZE_LIMIT`` bytes compiles into a cacheable function, while
    one element more, or a non-contiguous view, makes Numba refuse the
    cache. A Numba release that moves the limit fails here instead of
    silently disabling the cache or costing throughput."""
    from Solverz.equation.eqn import _NUMBA_FREEZE_LIMIT, numba_freezes

    n = _NUMBA_FREEZE_LIMIT // 8
    at, above, strided = np.ones(n), np.ones(n + 1), np.ones(8)[::2]
    assert (numba_freezes(at), numba_freezes(above), numba_freezes(strided)) == (True, False, False)

    name = f'sz_test_freeze_{uuid.uuid4().hex[:8]}'
    (tmp_path / f'{name}.py').write_text(
        'import numpy as np\n'
        'from numba import njit\n'
        f'AT = np.ones({n})\n'
        f'ABOVE = np.ones({n + 1})\n'
        'STRIDED = np.ones(8)[::2]\n'
        '@njit(cache=True)\n'
        'def at():\n'
        '    return AT[0]\n'
        '@njit(cache=True)\n'
        'def above():\n'
        '    return ABOVE[0]\n'
        '@njit(cache=True)\n'
        'def strided():\n'
        '    return STRIDED[0]\n')
    sys.path.insert(0, str(tmp_path))
    try:
        mod = importlib.import_module(name)
        refused = {}
        for fn in ('at', 'above', 'strided'):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                assert getattr(mod, fn)() == 1.0
            refused[fn] = any('Cannot cache' in str(w.message) for w in caught)
        assert refused == {'at': False, 'above': True, 'strided': True}
    finally:
        sys.path.remove(str(tmp_path))
        sys.modules.pop(name, None)


def test_bounded_sparse_sum_pvpq_finite_difference(tmp_path):
    """The same bus-set model must handle flat start and a B-only edge."""
    from Solverz import Set

    m = Model()
    m.Bus = Set('Bus', 4)
    m.PVPQ = Set('PVPQ', [2, 0, 1])
    m.a = Var('a', np.zeros(4))
    g = np.array([[2., 0., -1., 0.], [0., 1., 0., 0.],
                  [-1., 0., 3., 0.], [0., 0., 0., 1.]])
    b = np.array([[0., 0., 1., 0.], [0., 2., 0., -2.],
                  [1., 4., 0., 0.], [0., 0., 0., 0.]])
    m.G = Param('G', csc_array(g), dim=2, sparse=True)
    m.B = Param('B', csc_array(b), dim=2, sparse=True)
    i, j = m.PVPQ.idx('i'), m.Bus.idx('j')
    d = m.a[i] - m.a[j]
    term = m.G[i, j] * cos(d) + m.B[i, j] * sin(d)
    m.P = LoopEqn('P', outer_index=i, body=Sum(term, j), model=m)
    m.pin = LoopEqn('pin', outer_index=Idx('r', 1), body=m.a[3], model=m)
    eqs, y = m.create_instance()
    num = made_numerical(eqs, y, backend='module', directory=str(tmp_path), jit=False)

    def reference(a):
        delta = a[:, None] - a
        power = (g * np.cos(delta) + b * np.sin(delta)).sum(axis=1)
        return np.r_[power[[2, 0, 1]], a[3]]

    for a in (np.zeros(4), np.array([0.15, -0.05, 0.22, 0.09])):
        np.testing.assert_allclose(num.F(a, num.p), reference(a), atol=1e-13)
        h = 1e-6
        jac = np.column_stack([(reference(a + step) - reference(a - step)) / (2*h)
                               for step in np.eye(4) * h])
        np.testing.assert_allclose(num.J(a, num.p).toarray(), jac, atol=1e-8)
