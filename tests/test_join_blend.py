"""Unit tests for the blend finalizer — the uniform signed-log-magnitude
geometric mean (parallelization-cleanup §2.3, docs .../architecture/join.md).

Each contributor is one gridded cell's value/weight for a single sounding×column.
``_accumulate`` reduces the contributors into the accumulators and ``_finalize``
collapses them to the blended value, so testing the pair directly exercises the
exact per-cell sign/zero/NaN rule, independent of file I/O. One test per branch.

The rule, per (sounding × column), given weighted contributors (w_i, v_i):
  1. Drop NaN / non-finite contributors (no-data).
  2. If any finite nonzero contributor remains → blend those (drop the 0s):
       same sign → sign · exp(Σ w·ln|v| / Σ w);  mixed signs → NaN.
  3. Else → 0 if any contributor was exactly 0, else (all NaN) → NaN.
"""

import math

import numpy as np
import pytest

from aem_processes.join_process import Join, _finalize


def blend(contribs):
    """Blend a single sounding×column from a list of ``(w, v)`` contributors."""
    acc = [np.zeros(1) for _ in range(5)]
    for w, v in contribs:
        Join._accumulate(
            acc,
            np.array([0], dtype=np.int64),
            np.array([v], dtype=float),
            np.array([w], dtype=float),
        )
    return _finalize(*acc)[0]


E = math.e


# ── The required case list (parallelization-cleanup §2.3) ────────────────────

def test_nonzero_plus_zero_drops_the_zero():
    # e + 0 → e  (the exact 0 is dropped from the geometric mean)
    assert blend([(1.0, E), (1.0, 0.0)]) == pytest.approx(E)


def test_single_zero_with_nonzero_the_zero_is_dropped():
    # the 0's weight must not enter the mean: 0(w=2) + 4(w=1) → 4
    assert blend([(2.0, 0.0), (1.0, 4.0)]) == pytest.approx(4.0)


def test_two_nonzero_geometric_mean():
    # e1 + e2 → geomean: geomean(2, 8) = 4
    assert blend([(1.0, 2.0), (1.0, 8.0)]) == pytest.approx(4.0)


def test_weighted_geometric_mean():
    # weights bias the magnitude: 2^(1/4) · 8^(3/4) = 2^2.5
    assert blend([(1.0, 2.0), (3.0, 8.0)]) == pytest.approx(2.0 ** 2.5)


def test_zero_plus_zero_is_zero():
    # 0 + 0 → 0  (a real measured zero, not no-data)
    assert blend([(1.0, 0.0), (1.0, 0.0)]) == 0.0


def test_nan_plus_value_is_the_value():
    # NaN + v → v  (no-data dropped, weight renormalises onto the survivor)
    assert blend([(1.0, np.nan), (1.0, 5.0)]) == pytest.approx(5.0)


def test_nan_plus_nan_is_nan():
    # NaN + NaN → NaN  (every contributor was no-data)
    assert math.isnan(blend([(1.0, np.nan), (1.0, np.nan)]))


def test_zero_plus_nan_is_zero():
    # 0 + NaN → 0  (NaN dropped; the surviving real 0 wins)
    assert blend([(1.0, 0.0), (1.0, np.nan)]) == 0.0


def test_all_positive_is_plain_log_linear_mean():
    # all-positive → plain log-linear (geometric) weighted mean
    assert blend([(1.0, 10.0), (1.0, 1000.0)]) == pytest.approx(100.0)


def test_all_negative_is_signed_geometric_mean():
    # all-negative → signed geometric mean: -geomean(2, 8) = -4
    assert blend([(1.0, -2.0), (1.0, -8.0)]) == pytest.approx(-4.0)


def test_mixed_sign_is_nan():
    # mixed signs in one cell → NaN (no magnitude mean across a sign change)
    assert math.isnan(blend([(1.0, 2.0), (1.0, -8.0)]))


def test_single_contributor_passes_through():
    # a sole cell's value comes through exactly (the no-overlap case)
    assert blend([(0.3, -7.5)]) == pytest.approx(-7.5)
    assert blend([(0.3, 0.0)]) == 0.0
    assert math.isnan(blend([(0.3, np.nan)]))


def test_inf_is_treated_as_no_data():
    # +inf / -inf are non-finite → dropped like NaN
    assert blend([(1.0, np.inf), (1.0, 5.0)]) == pytest.approx(5.0)
    assert math.isnan(blend([(1.0, np.inf), (1.0, -np.inf)]))


# ── Per-cell independence (mixed-sign detection is per output cell) ──────────

def test_mixed_sign_detection_is_per_cell():
    """Three soundings in one array: all-positive, mixed, all-negative."""
    acc = [np.zeros(3) for _ in range(5)]
    rows = np.array([0, 1, 2], dtype=np.int64)
    # cell A: +2, +2, -2
    Join._accumulate(acc, rows, np.array([2.0, 2.0, -2.0]), np.array([1.0, 1.0, 1.0]))
    # cell B: +8, -8, -8
    Join._accumulate(acc, rows, np.array([8.0, -8.0, -8.0]), np.array([1.0, 1.0, 1.0]))
    out = _finalize(*acc)
    assert out[0] == pytest.approx(4.0)     # positives only → geomean(2,8)
    assert math.isnan(out[1])               # +2 and -8 → mixed → NaN
    assert out[2] == pytest.approx(-4.0)    # negatives only → -geomean(2,8)


# ── The 2-D (layer-table) accumulate path ────────────────────────────────────

def test_layer_table_2d_path_matches_1d_rule():
    """ndim==2 accumulate: one sounding row (n=1), 4 layer columns, two cells."""
    n, L = 1, 4
    acc = [np.zeros((n, L)) for _ in range(5)]
    rows = np.array([0], dtype=np.int64)
    # layer values per cell, shape (m=1, L): [geomean pair, zero+val, nan+val, mixed]
    c1 = np.array([[2.0, 0.0, np.nan, 2.0]])
    c2 = np.array([[8.0, 5.0, 7.0, -8.0]])
    w = np.array([1.0])
    Join._accumulate(acc, rows, c1, w)
    Join._accumulate(acc, rows, c2, w)
    out = _finalize(*acc)[0]
    assert out[0] == pytest.approx(4.0)     # geomean(2, 8)
    assert out[1] == pytest.approx(5.0)     # 0 dropped → 5
    assert out[2] == pytest.approx(7.0)     # NaN dropped → 7
    assert math.isnan(out[3])               # +2, -8 → mixed → NaN
