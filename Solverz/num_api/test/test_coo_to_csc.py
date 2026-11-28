"""Tests for fixed-pattern sparse ops: ``CooToCsc``, ``precompute_csc_map``,
``csc_from_map``, ``csr_matvec``, and ``np_custom_function``."""
import subprocess
import sys
import numpy as np
import pytest
import scipy.sparse as sps

from Solverz.num_api.custom_function import (
    CooToCsc,
    precompute_csc_map,
    csc_from_map,
    csr_matvec,
    csc_matvec,
    Saturation,
    In,
    Heaviside,
    switch,
    GreaterThan,
    LessThan,
    And,
    Or,
    Not,
)
import Solverz.num_api.np_custom_function as np_cf


def _check(row, col, shape, data):
    ref = sps.coo_array((data, (row, col)), shape=shape).tocsc()
    conv = CooToCsc(row, col, shape)
    out = conv(data)
    assert out.shape == ref.shape and out.nnz == ref.nnz
    assert np.array_equal(out.indptr, ref.indptr) and np.array_equal(out.indices, ref.indices)
    assert np.allclose(out.data, ref.data)
    assert out.__dict__.get("_has_canonical_format") is True
    assert out.has_canonical_format
    assert not conv.indices.flags.writeable and not conv.indptr.flags.writeable
    return conv


def test_pattern_without_duplicates_is_a_pure_gather():
    rng = np.random.default_rng(0)
    A = sps.random(60, 45, density=0.08, format='coo', random_state=rng)
    perm = rng.permutation(A.nnz)                     # generation order is not the CSC order
    row, col = A.row[perm], A.col[perm]
    conv = _check(row, col, A.shape, rng.standard_normal(row.size))
    assert not conv.has_duplicates and conv.order is not None
    _check(row, col, A.shape, rng.standard_normal(row.size))   # fresh values, same pattern


def test_duplicate_entries_are_summed_like_scipy():
    rng = np.random.default_rng(1)
    row = rng.integers(0, 30, 400)
    col = rng.integers(0, 25, 400)
    conv = _check(row, col, (30, 25), rng.standard_normal(400))
    assert conv.has_duplicates
    _check(row, col, (30, 25), rng.standard_normal(400) + 1j * rng.standard_normal(400))


def test_empty_pattern():
    conv = CooToCsc(np.zeros(0, int), np.zeros(0, int), (4, 3))
    out = conv(np.zeros(0))
    assert out.shape == (4, 3) and out.nnz == 0
    assert out.__dict__.get("_has_canonical_format") is True


def test_precompute_csc_map_and_from_precomputed_roundtrip():
    rng = np.random.default_rng(2)
    row = rng.integers(0, 20, 150)
    col = rng.integers(0, 18, 150)
    data = rng.standard_normal(150)
    indptr, indices, map_idx, has_dups = precompute_csc_map(row, col, (20, 18))
    mat1 = csc_from_map(data, indptr, indices, map_idx, has_dups, (20, 18))
    conv = CooToCsc.from_precomputed(indptr, indices, map_idx, has_dups, (20, 18))
    mat2 = conv(data)
    ref = sps.coo_array((data, (row, col)), shape=(20, 18)).tocsc()
    for mat in (mat1, mat2):
        assert mat.__dict__.get("_has_canonical_format") is True
        assert np.array_equal(mat.indptr, ref.indptr)
        assert np.array_equal(mat.indices, ref.indices)
        assert np.allclose(mat.data, ref.data)
    tup = conv.to_precomputed()
    conv2 = CooToCsc.from_precomputed(*tup)
    assert np.allclose(conv2(data).data, ref.data)


def test_csr_and_csc_matvec_parity_jit_and_numpy():
    rng = np.random.default_rng(3)
    A = sps.random(80, 60, density=0.1, format='csr', random_state=rng)
    Ac = A.tocsc()
    x = rng.standard_normal(60)
    ref = A @ x
    assert np.allclose(csr_matvec(A.indptr, A.indices, A.data, x), ref)
    assert np.allclose(np_cf.csr_matvec(A.indptr, A.indices, A.data, x), ref)
    assert np.allclose(csc_matvec(Ac.data, Ac.indices, Ac.indptr, Ac.shape, x), ref)
    assert np.allclose(np_cf.csc_matvec(Ac.data, Ac.indices, Ac.indptr, Ac.shape, x), ref)
    # complex support on pure-NumPy path
    xc = x + 1j * rng.standard_normal(60)
    assert np.allclose(np_cf.csr_matvec(A.indptr, A.indices, A.data, xc), A @ xc)
    assert np.allclose(np_cf.csc_matvec(Ac.data, Ac.indices, Ac.indptr, Ac.shape, xc), Ac @ xc)


def test_np_custom_function_scalar_and_vector_parity():
    x = np.array([-2.0, -0.5, 0.0, 0.5, 2.0])
    assert np.allclose(np_cf.Saturation(x, -1.0, 1.0), Saturation(x, -1.0, 1.0))
    assert np.allclose(np_cf.Saturation(1.5, -1.0, 1.0), Saturation(1.5, -1.0, 1.0))
    assert np.array_equal(np_cf.In(x, -1.0, 1.0), In(x, -1.0, 1.0))
    assert int(np_cf.In(0.5, -1.0, 1.0)) == int(In(0.5, -1.0, 1.0))
    assert np.allclose(np_cf.Heaviside(x), Heaviside(x))
    flag = np.array([0, 1, 0, 1, 0])
    assert np.allclose(np_cf.switch(x, -x, flag), np.where(flag == 0, x, -x))
    assert np.array_equal(np_cf.GreaterThan(x, 0.0), GreaterThan(x, 0.0))
    assert np.array_equal(np_cf.LessThan(x, 0.0), LessThan(x, 0.0))
    a = np.array([1, 0, 1, 0], dtype=np.int32)
    b = np.array([1, 1, 0, 0], dtype=np.int32)
    assert np.array_equal(np_cf.And(a, b), And(a, b))
    assert np.array_equal(np_cf.Or(a, b), Or(a, b))
    assert np.array_equal(np_cf.Not(a), Not(a))


def test_sparse_ops_and_np_custom_function_do_not_import_numba():
    import ast
    import inspect
    import Solverz.num_api.sparse_ops as sparse_ops

    for mod in (sparse_ops, np_cf):
        tree = ast.parse(inspect.getsource(mod))
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(a.name.split(".")[0] for a in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
                if node.module.endswith("custom_function"):
                    imported.add("custom_function")
        assert "numba" not in imported
        assert "custom_function" not in imported
