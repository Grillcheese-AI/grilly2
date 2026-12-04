"""``grilly.infer.lora.fused_lora``: a LoRA layer as two launches, ``u = A(x)`` then ``_C.linear_lora`` (docs/decode.md).

- Off by default; on, a forward outside autograd is 2 dispatches where it was 5, read from the profiler.
- **Bit-exact** against the unfused layer under ``gemv_by_shape``: the epilogue rounds as the unfused layer does (the
  low-rank dot serially from zero, as the tiled kernel sums a K of 16 or less; then the scale; then the add), and
  under that rule ``linear(u, B)`` always runs the tiled kernel. Both base kernels (gemv at 1-2 rows, tiled at 4),
  with and without a bias.
- Without the rule, a short ``u @ B`` may take gemv, whose tree sums in another order: then within a dot product's
  error of float64 (``test_gemv.bound_ratio``'s bound, over the base and the low-rank term).
- Inside autograd the unfused path runs and the gradients reach A and B.
"""

from __future__ import annotations

import numpy as np
import pytest

import grilly
from grilly import _C, nn, profiler
from grilly.infer import lora

from test_gemv import rand


@pytest.fixture
def fused():
    old = lora.fused_lora(True)
    yield
    lora.fused_lora(old)


@pytest.fixture
def by_shape():
    old = _C.gemv_by_shape(True)
    yield
    _C.gemv_by_shape(old)


def layer(n_in, n_out, rank=16, bias=False, seed=0):
    base = nn.Linear(n_in, n_out, bias=bias)
    m = lora.LoRALinear(base, rank, 32.0)
    with grilly.no_grad():
        m.weight.copy_(grilly.from_numpy((rand((n_out, n_in), seed) / np.sqrt(n_in)).astype(np.float32)))
        m.lora_A.weight.copy_(grilly.from_numpy((rand((rank, n_in), seed + 1) / np.sqrt(n_in)).astype(np.float32)))
        m.lora_B.weight.copy_(grilly.from_numpy((rand((n_out, rank), seed + 2) / 4).astype(np.float32)))
        if bias:
            m.bias.copy_(grilly.from_numpy(rand((n_out,), seed + 3).astype(np.float32)))
    return m


def forward(m, x, on):
    old = lora.fused_lora(on)
    try:
        with grilly.no_grad(), profiler.profile() as prof:
            y = m(x).numpy().copy()
    finally:
        lora.fused_lora(old)
    return y, sum(e.kind == "dispatch" for e in prof.events)


def test_off_by_default():
    assert lora.fused_lora() is False


@pytest.mark.parametrize("rows", [1, 2, 4])
@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("n_in,n_out", [(1024, 1024), (1024, 2048), (2048, 1024)])
def test_bit_exact_under_the_shape_rule(by_shape, rows, bias, n_in, n_out):
    m = layer(n_in, n_out, bias=bias)
    x = grilly.from_numpy(rand((rows, n_in), rows + n_in))
    want, n_unfused = forward(m, x, False)
    got, n_fused = forward(m, x, True)
    assert got.tobytes() == want.tobytes()
    assert (n_unfused, n_fused) == (5, 2)


@pytest.mark.parametrize("rows", [1, 2, 4])
def test_within_a_dot_products_error_by_rows_alone(rows):
    m = layer(512, 768, bias=True)
    xn = rand((rows, 512), 3)
    got, _ = forward(m, grilly.from_numpy(xn), True)
    x = xn.astype(np.float64)
    w, a, b = (np.asarray(t.detach().numpy(), np.float64) for t in (m.weight, m.lora_A.weight, m.lora_B.weight))
    bias = np.asarray(m.bias.detach().numpy(), np.float64)
    u = x @ a.T
    want = x @ w.T + bias + m.scaling * (u @ b.T)
    eps = 2.0 ** -24
    bound = (512 * eps * (np.abs(x) @ np.abs(w).T) + np.abs(bias) * eps
             + m.scaling * (512 + 16) * eps * ((np.abs(x) @ np.abs(a).T) @ np.abs(b).T) + 4 * eps * np.abs(want))
    assert float((np.abs(got - want) / bound).max()) <= 1.0


def test_autograd_takes_the_unfused_path(fused):
    m = layer(64, 32, rank=4)
    x = grilly.from_numpy(rand((2, 64), 9))
    m(x).sum().backward()
    assert m.lora_A.weight.grad is not None and m.lora_B.weight.grad is not None


def test_shapes_that_disagree_are_refused():
    x, w, u, b = (grilly.from_numpy(rand(s, 1)) for s in ((2, 8), (4, 8), (2, 3), (4, 2)))
    with pytest.raises(Exception, match="linear_lora"):
        lora.linear_lora(x, w, None, u, b, 1.0)
