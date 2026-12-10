"""GIFNode: the kernel, the composed path and torch give the same float32 bits.

Tolerance: **`==`** everywhere (case (a) of docs/testing.md for kernel against
composed; and torch runs the same composed code, whose every op is correctly
rounded on both sides). The numpy loop is the reference neuron as CubbyLLM
runs it (``cubbyllm/selfimprove/gif.py``)."""

import math

import numpy as np
import pytest
import torch

import grilly
from grilly.snn import GIFNode, functional as SF
from grilly.snn.gif import _steps


class _Composed(GIFNode):
    def _fused(self):
        return False


def _numpy(x, L, decay, threshold, alpha, hold, v=None, theta=None):
    n = x.shape[1:]
    v = np.zeros(n, np.float32) if v is None else v.copy()
    theta = np.full(n, threshold, np.float32) if theta is None else theta.copy()
    out = np.empty_like(x)
    for q in range(len(x)):
        count = np.zeros(n, np.float32)
        for _ in range(hold):
            v = v * decay + x[q]
            lim = L * theta * 2.0
            v = np.clip(v, -lim, lim)
            s = np.clip(np.floor(v / (theta + 1e-6)), 0, L).astype(np.float32)
            v = v - s * theta
            if alpha > 0:
                theta = theta + alpha * s - alpha * (theta - threshold)
            count = count + s
        out[q] = count
    return out, v, theta


def _x(pieces, n, seed, lo=-5.0, hi=25.0):
    return np.random.default_rng(seed).uniform(lo, hi, (pieces, n)).astype(np.float32)


def _np(t):
    return np.asarray(t.tolist(), dtype=np.float32)


@pytest.mark.parametrize("hold,alpha", [(1, 0.01), (1, 0.0), (8, 0.01)])
def test_the_kernel_the_composed_path_and_numpy_agree_bit_for_bit(hold, alpha):
    xs = [_x(40, 512, 1), _x(30, 512, 2)]                 # two calls: the state carries
    fused, comp = GIFNode(hold=hold, alpha=alpha), _Composed(hold=hold, alpha=alpha)
    v = th = None
    top = 0.0
    for x in xs:
        a, b = _np(fused(grilly.tensor(x))), _np(comp(grilly.tensor(x)))
        want, v, th = _numpy(x, 16, fused.decay, 1.0, alpha, hold, v, th)
        assert np.array_equal(a, b) and np.array_equal(a, want)
        top = max(top, float(a.max()))
    assert top >= 16                                      # the drive reaches L
    for got in (fused, comp):
        assert np.array_equal(_np(got.v), v) and np.array_equal(_np(got.theta), th)


def test_the_composed_path_on_torch_is_the_same_bits():
    x = _x(20, 256, 3)
    g, gv, gt = _steps(grilly, grilly.tensor(x), grilly.zeros(256), grilly.full((256,), 1.0), 16,
                       math.exp(-0.1), 1.0, 0.01, 4)
    t, tv, tt = _steps(torch, torch.tensor(x), torch.zeros(256), torch.full((256,), 1.0), 16,
                       math.exp(-0.1), 1.0, 0.01, 4)
    for a, b in ((g, t), (gv, tv), (gt, tt)):
        assert np.array_equal(_np(a), b.numpy())


def test_division_is_torch_s_including_the_special_cases():
    rng = np.random.default_rng(4)
    a = (rng.standard_normal(1 << 16) * 10.0 ** rng.integers(-30, 30, 1 << 16)).astype(np.float32)
    b = (rng.standard_normal(1 << 16) * 10.0 ** rng.integers(-30, 30, 1 << 16)).astype(np.float32)
    sp = np.array([0.0, -0.0, 1.0, -1.0, np.inf, -np.inf, np.nan, 1e-40, 3e38, 1.2e-38], np.float32)
    a = np.concatenate([a, np.repeat(sp, len(sp))])
    b = np.concatenate([b, np.tile(sp, len(sp))])
    got = _np(grilly.tensor(a) / grilly.tensor(b))
    want = (torch.tensor(a) / torch.tensor(b)).numpy()
    same = (got == want) | (np.isnan(got) & np.isnan(want))
    lo, hi = 2.4e-38, 1.7e38                              # the normal range, a margin inside it
    normal = (np.abs(a) > 1.2e-38) & (np.abs(b) > 1.2e-38) & (np.abs(want) > lo) & (np.abs(want) < hi)         & np.isfinite(a) & np.isfinite(b)
    print(f"{normal.sum()} normal quotients, {(~same & normal).sum()} differ; "
          f"{(~same & ~normal).sum()} differ outside (subnormal, flushed by the card)")
    assert (same | ~normal).all()
    special = np.isin(a, sp[sp != 1e-40]) & np.isin(b, sp[sp != 1e-40]) & ~((want != 0) & (np.abs(want) < 1.2e-38))  # no subnormal
    assert same[special].all(), [(x, y, g) for x, y, g, k in zip(a, b, got, same & special | ~special) if not k]


def test_one_step_mode_and_reset():
    x = _x(3, 64, 5)
    m, s = GIFNode(), GIFNode(step_mode="s")
    full = _np(m(grilly.tensor(x)))
    steps = np.stack([_np(s(grilly.tensor(x[q]))) for q in range(3)])
    assert np.array_equal(full, steps)
    SF.reset_net(s)
    assert s.v is None and s.theta is None


def test_an_input_that_wants_a_gradient_is_refused():
    x = grilly.tensor(_x(2, 8, 6), requires_grad=True)
    with pytest.raises(RuntimeError, match="forward only"):
        GIFNode()(x)
