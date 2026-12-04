"""``linear``'s kernel by rows and shape (``grilly._C.gemv_by_shape``): an option, off by default.

- Off (the default) the switch is rows alone, at ``gemv_rows()`` = 2: nothing changes for anyone who does not ask.
- On, ``kernels.rs::gemv_fits`` picks: never gemv below 512 inputs (a LoRA's B); otherwise gemv for at most 2 rows
  (as by default), for up to 8 rows when there are fewer than 512 outputs (a LoRA's A), and for up to 4 rows when
  there are 65,536 or more (a vocabulary head). The measurements are beside ``gemv_fits``.
  Read from the profiler's events, which name the shader each launch ran.
- Either way the result is within a dot product's error of float64 (``test_gemv.bound_ratio``): the option changes
  which kernel sums, never what the sum must be.
- ``gemv_rows`` refuses more than the shader serves (8), and both setters return the value they replace.
"""

from __future__ import annotations

import numpy as np
import pytest

import grilly
import grilly.nn.functional as F
from grilly import _C, profiler

from test_gemv import bound_ratio, rand


@pytest.fixture
def by_shape():
    old = _C.gemv_by_shape(True)
    yield
    _C.gemv_by_shape(old)


def kernel_of(rows, k, n):
    x, w = rand((rows, k), k + rows), rand((n, k), n)
    with profiler.profile() as prof:
        got = F.linear(grilly.from_numpy(x.copy()), grilly.from_numpy(w.copy())).numpy()
    names = [e.name for e in prof.events if e.kind == "dispatch"]
    assert len(names) == 1, names
    assert bound_ratio(got, x, w) <= 1.0
    return "gemv" if "gemv" in names[0] else "tiled"


def test_off_by_default_and_rows_alone():
    assert _C.gemv_by_shape() is False and _C.gemv_rows() == 2
    assert [kernel_of(r, 1024, 256) for r in (1, 2, 3, 4)] == ["gemv", "gemv", "tiled", "tiled"]
    assert kernel_of(1, 16, 1024) == "gemv"              # a LoRA's B: today's rule, unchanged


@pytest.mark.parametrize("rows,k,n,want", [
    (1, 16, 1024, "tiled"), (4, 16, 1024, "tiled"), (1, 511, 96, "tiled"),      # short inputs: a LoRA's B
    (1, 512, 1024, "gemv"), (2, 1024, 2048, "gemv"), (3, 1024, 2048, "tiled"),  # rows alone, as by default
    (4, 1024, 1024, "tiled"), (4, 2048, 1024, "tiled"),
    (4, 1024, 16, "gemv"), (8, 1024, 16, "gemv"), (4, 2048, 511, "gemv"),        # few outputs: a LoRA's A
    (4, 1024, 65536, "gemv"), (5, 1024, 65536, "tiled"),                         # a vocabulary head
])
def test_on_the_shape_picks(by_shape, rows, k, n, want):
    assert kernel_of(rows, k, n) == want


def test_on_gives_the_same_rows_as_one_row_gemv(by_shape):
    """A row's sum does not depend on how many rows share the launch: 4 rows by gemv equal each row alone."""
    x, w = rand((4, 1024), 7), rand((256, 1024), 8)
    four = F.linear(grilly.from_numpy(x.copy()), grilly.from_numpy(w.copy())).numpy()
    for i in range(4):
        one = F.linear(grilly.from_numpy(x[i:i + 1].copy()), grilly.from_numpy(w.copy())).numpy()
        assert one.tobytes() == four[i:i + 1].tobytes()


def test_the_setters_return_the_old_value_and_refuse_past_the_shader():
    assert _C.gemv_rows(3) == 2 and _C.gemv_rows(2) == 3
    with pytest.raises(Exception):
        _C.gemv_rows(9)
    assert _C.gemv_rows() == 2
    assert _C.gemv_by_shape(True) is False and _C.gemv_by_shape(False) is True
