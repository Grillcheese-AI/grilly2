"""F.interpolate (nearest, bilinear) and F.grid_sample.

**Bilinear interpolate and grid_sample: case (b), against torch in
float64, under a derived bound.** Both compute a pixel coordinate in
float32 and blend the pixels around it. Two things separate that from
torch's float64 answer:

- the coordinate itself: a few float32 roundings at the size of the
  coordinate, at most ``D = 8 * u * size`` pixels along an axis
  (``u = 2**-24``). The blend is continuous and piecewise linear in the
  coordinate, with slope at most ``2 * max|v|`` per axis, so this moves
  the result by at most ``(D_y + D_x) * 2 * max|v|``;
- the blend's own arithmetic: under ten roundings of terms no larger than
  ``max|v|``.

So ``|error| <= ((D_y + D_x) * 2 + 10 * u) * max|v|`` for an output, and
the same expression times the summed ``|gy|`` that reaches an element for
a gradient. The tests print the worst ratio to the bound.

A gradient with respect to the grid is *not* continuous where a
coordinate crosses a pixel centre (the bilinear kink), so those tests
keep coordinates 0.05 of a pixel away from every integer; float32 and
float64 then agree on which pixels are read.

**Nearest: bit-exact against torch in float32.** It selects pixels and
computes nothing, and the index rule here is torch's float32 rule. Its
gradient sums the same set of ``gy`` in a different order, so that is
compared under ``2 * n * u * sum|gy|`` (float32 on both sides).
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn.functional as TF

import grilly
import grilly.nn as nn
import grilly.nn.functional as F

U = 2.0 ** -24


def _g(a, grad=False):
    t = grilly.from_numpy(np.ascontiguousarray(a, dtype=np.float32))
    return t.requires_grad_(True) if grad else t


def _ratio(got, ref, bound) -> float:
    err = np.abs(np.asarray(got, np.float64) - np.asarray(ref, np.float64))
    bound = np.broadcast_to(np.asarray(bound, np.float64), err.shape)
    assert np.all(err <= bound), f"error {err.max():.3g} exceeds the bound {bound.flat[np.argmax(err - bound)]:.3g}"
    return float((err / np.maximum(bound, 1e-300)).max())


BILINEAR = [
    ((2, 3, 7, 9), dict(scale_factor=2)),
    ((1, 2, 7, 9), dict(scale_factor=2, align_corners=True)),
    ((1, 4, 16, 12), dict(scale_factor=0.5)),
    ((1, 4, 16, 12), dict(scale_factor=0.25, recompute_scale_factor=True)),
    ((2, 1, 5, 6), dict(size=(13, 4))),
    ((1, 3, 9, 9), dict(size=(1, 1), align_corners=True)),
    ((1, 3, 1, 1), dict(size=(4, 6))),
    ((1, 2, 11, 7), dict(scale_factor=(1.7, 2.3))),
    ((1, 2, 30, 40), dict(scale_factor=(0.37, 0.61))),
    ((1, 1, 6, 6), dict(size=(6, 6))),
]


@pytest.mark.parametrize("shape,kw", BILINEAR, ids=lambda v: str(v))
def test_bilinear_interpolate_forward_and_backward(shape, kw):
    rng = np.random.default_rng(abs(hash(str((shape, kw)))) % 2**32)
    x = rng.standard_normal(shape).astype(np.float32)
    gx = _g(x, True)
    tx = torch.from_numpy(x).double().requires_grad_(True)
    y, r = F.interpolate(gx, mode="bilinear", **kw), TF.interpolate(tx, mode="bilinear", **kw)
    assert tuple(y.shape) == tuple(r.shape)
    g = rng.standard_normal(tuple(r.shape)).astype(np.float32)
    y.backward(_g(g))
    r.backward(torch.from_numpy(g).double())

    h, w = shape[2:]
    oh, ow = r.shape[2:]
    coord = 8 * U * (max(h, oh) + max(w, ow))
    per = (2 * coord + 10 * U)
    fwd = _ratio(y.detach().numpy(), r.detach().numpy(), per * np.abs(x).max())
    # the |gy| reaching each input element: the same backward, on |gy|
    ax = torch.from_numpy(x).double().requires_grad_(True)
    TF.interpolate(ax, mode="bilinear", **kw).backward(torch.from_numpy(np.abs(g)).double())
    # weights are in [0, 1] and each moves by at most `coord`; a window holds
    # at most (2 / scale + 3) outputs per axis
    reach = (2 * oh / h + 3) * (2 * ow / w + 3) * np.abs(g).max()
    bwd = _ratio(gx.grad.numpy(), tx.grad.numpy(), per * reach + 10 * U * ax.grad.numpy())
    print(shape, kw, f"forward {fwd:.3f} backward {bwd:.3f}")


def test_interpolate_backward_window_over_many_sizes():
    # the backward finds, for each input pixel, the outputs that read it; a
    # window one output too narrow would drop a term, an error of order 1
    rng = np.random.default_rng(11)
    for _ in range(60):
        h, w, oh, ow = (int(v) for v in rng.integers(1, 24, 4))
        mode = "bilinear" if rng.random() < 0.7 else "nearest"
        align = bool(rng.random() < 0.4) if mode == "bilinear" else None
        x = rng.standard_normal((1, 2, h, w)).astype(np.float32)
        g = rng.standard_normal((1, 2, oh, ow)).astype(np.float32)
        gx, tx = _g(x, True), torch.from_numpy(x).requires_grad_(True)
        kw = dict(size=(oh, ow), mode=mode, align_corners=align)
        F.interpolate(gx, **kw).backward(_g(g))
        TF.interpolate(tx, **kw).backward(torch.from_numpy(g))
        err = np.abs(gx.grad.numpy() - tx.grad.numpy()).max()
        assert err <= 1e-4 * max(1.0, np.abs(tx.grad.numpy()).max()), (h, w, oh, ow, mode, align, err)


NEAREST = [
    ((2, 3, 7, 9), dict(scale_factor=2)),
    ((1, 2, 11, 7), dict(scale_factor=(1.7, 2.3))),
    ((1, 2, 30, 40), dict(scale_factor=(0.37, 0.61))),
    ((1, 2, 30, 40), dict(scale_factor=(0.37, 0.61), recompute_scale_factor=True)),
    ((1, 4, 16, 12), dict(size=(3, 5))),
    ((1, 1, 5, 5), dict(size=(17, 23))),
    ((1, 1, 1, 1), dict(size=(3, 2))),
]


@pytest.mark.parametrize("shape,kw", NEAREST, ids=lambda v: str(v))
def test_nearest_interpolate_is_bit_exact(shape, kw):
    rng = np.random.default_rng(abs(hash(str((shape, kw)))) % 2**32)
    x = rng.standard_normal(shape).astype(np.float32)
    gx, tx = _g(x, True), torch.from_numpy(x).requires_grad_(True)
    y, r = F.interpolate(gx, **kw), TF.interpolate(tx, **kw)
    assert np.array_equal(y.detach().numpy().view(np.uint32), r.detach().numpy().view(np.uint32))
    g = rng.standard_normal(tuple(r.shape)).astype(np.float32)
    y.backward(_g(g))
    r.backward(torch.from_numpy(g))
    ax = torch.from_numpy(x).requires_grad_(True)
    TF.interpolate(ax, **kw).backward(torch.from_numpy(np.abs(g)))
    n = int(np.ceil(r.shape[2] / shape[2]) * np.ceil(r.shape[3] / shape[3])) + 1
    print(shape, kw, f"backward {_ratio(gx.grad.numpy(), tx.grad.numpy(), 2 * n * U * ax.grad.numpy()):.3f}")


def test_interpolate_arguments():
    x = _g(np.zeros((1, 1, 4, 4)))
    with pytest.raises(ValueError, match="align_corners"):
        F.interpolate(x, scale_factor=2, mode="nearest", align_corners=True)
    with pytest.raises(ValueError):
        F.interpolate(x)
    with pytest.raises(ValueError):
        F.interpolate(x, size=4, scale_factor=2)
    with pytest.raises(Exception, match="bicubic"):
        F.interpolate(x, scale_factor=2, mode="bicubic")
    up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
    assert tuple(up(x).shape) == (1, 1, 8, 8)
    assert repr(nn.Upsample(scale_factor=2.0, mode="nearest")) == repr(torch.nn.Upsample(scale_factor=2.0, mode="nearest"))


def _grid(rng, n, oh, ow, h, w, align, clear=0.05, reach=1.5):
    """A grid whose pixel coordinates stay `clear` of every integer, some of
    them outside the image by up to `reach` pixels."""
    def axis(size):
        whole = rng.integers(-2, size + 1, (n, oh, ow))
        px = whole + rng.uniform(clear, 1 - clear, (n, oh, ow))
        px = np.clip(px, -reach, size - 1 + reach)
        px = np.where(np.abs(px - np.round(px)) < clear, px + 2 * clear, px)
        return (2 * px / (size - 1) - 1) if align else ((2 * px + 1) / size - 1)
    return np.stack([axis(w), axis(h)], axis=-1).astype(np.float32)


GRID = [dict(), dict(align_corners=True), dict(padding_mode="border"),
        dict(padding_mode="border", align_corners=True)]


@pytest.mark.parametrize("kw", GRID, ids=lambda v: str(v))
def test_grid_sample_bilinear_forward_and_grid_gradient(kw):
    rng = np.random.default_rng(abs(hash(str(kw))) % 2**32)
    n, c, h, w, oh, ow = 2, 3, 9, 12, 7, 10
    align = kw.get("align_corners", False)
    x = rng.standard_normal((n, c, h, w)).astype(np.float32)
    grid = _grid(rng, n, oh, ow, h, w, align)
    gg = _g(grid, True)
    tg = torch.from_numpy(grid).double().requires_grad_(True)
    tk = {"align_corners": False, **kw}
    y, r = F.grid_sample(_g(x), gg, **kw), TF.grid_sample(torch.from_numpy(x).double(), tg, **tk)
    g = rng.standard_normal(tuple(r.shape)).astype(np.float32)
    y.backward(_g(g))
    r.backward(torch.from_numpy(g).double())

    vmax = np.abs(x).max()
    coord = 8 * U * (h + w)
    fwd = _ratio(y.detach().numpy(), r.detach().numpy(), (2 * coord + 10 * U) * vmax)
    # d/dx is slope * sum_c gy * (pixel differences blended by the y weights):
    # each weight moves by at most `coord`, the differences are at most 2 vmax
    slope = np.array([w, h], np.float64) / 2
    reach = np.abs(g).sum(axis=1)[..., None]            # (n, oh, ow, 1)
    bound = slope * reach * vmax * (4 * coord + 2 * (c + 8) * U)
    bwd = _ratio(gg.grad.numpy(), tg.grad.numpy(), bound)
    print(kw, f"forward {fwd:.3f} grid gradient {bwd:.3f}")


@pytest.mark.parametrize("kw", GRID, ids=lambda v: str(v))
def test_grid_sample_nearest_is_bit_exact(kw):
    rng = np.random.default_rng(abs(hash(str(kw))) % 2**32)
    n, c, h, w, oh, ow = 2, 3, 9, 12, 7, 10
    x = rng.standard_normal((n, c, h, w)).astype(np.float32)
    # coordinates 0.1 away from every half, so rounding is the same in float32 and float64
    grid = _grid(rng, n, oh, ow, h, w, kw.get("align_corners", False), clear=0.1)
    half = 0.5 * (2 / np.array([w, h]) if not kw.get("align_corners") else 2 / np.array([w - 1, h - 1]))
    grid = (grid + half).astype(np.float32)             # shift the clear zone from integers to halves
    gg = _g(grid, True)
    y = F.grid_sample(_g(x), gg, mode="nearest", **kw)
    r = TF.grid_sample(torch.from_numpy(x), torch.from_numpy(grid), mode="nearest", **{"align_corners": False, **kw})
    assert np.array_equal(y.detach().numpy().view(np.uint32), r.numpy().view(np.uint32))
    y.backward(_g(np.ones(tuple(y.shape))))
    assert not gg.grad.numpy().any()                    # nearest has no gradient to the grid


def test_identity_grid_returns_the_input():
    # align_corners=True puts grid points exactly on pixel centres
    rng = np.random.default_rng(5)
    x = rng.standard_normal((1, 2, 5, 9)).astype(np.float32)
    ys, xs = np.meshgrid(np.arange(5), np.arange(9), indexing="ij")
    grid = np.stack([2 * xs / 8 - 1, 2 * ys / 4 - 1], axis=-1)[None].astype(np.float32)
    y = F.grid_sample(_g(x), _g(grid), align_corners=True).numpy()
    assert np.abs(y - x).max() <= 20 * U * np.abs(x).max()


def test_grid_sample_input_gradient_is_refused_not_zero():
    x = _g(np.ones((1, 1, 4, 4)), True)
    grid = _g(np.zeros((1, 2, 2, 2)))
    y = F.grid_sample(x, grid)
    with pytest.raises(Exception, match="gradient with respect to input"):
        y.sum().backward()
    with pytest.raises(Exception, match="grid"):
        F.grid_sample(_g(np.ones((1, 1, 4, 4))), _g(np.zeros((2, 2, 2, 2))))
    with pytest.raises(Exception, match="reflection"):
        F.grid_sample(_g(np.ones((1, 1, 4, 4))), grid, padding_mode="reflection")


def test_backward_warp_by_a_flow_field_trains_the_flow():
    # RIFE's warp: a pixel grid plus a flow, sampled with border padding.
    # The image is a smooth ramp moved by (1.5, -0.75) pixels; gradient
    # descent on the flow must recover that motion from the photometric loss.
    h, w = 12, 16
    ys, xs = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")
    def image(dx, dy):
        return (np.sin((xs + dx) * 0.4) + np.cos((ys + dy) * 0.5))[None, None].astype(np.float32)
    src, dst = _g(image(0.0, 0.0)), _g(image(1.5, -0.75))
    base = _g(np.stack([xs, ys], axis=-1)[None])
    scale = _g(np.array([2.0 / (w - 1), 2.0 / (h - 1)], np.float32))
    flow = grilly.zeros(1, 1, 1, 2, requires_grad=True)
    opt = grilly.optim.Adam([flow], lr=0.1)
    for _ in range(150):
        opt.zero_grad()
        grid = (base + flow) * scale - 1.0
        loss = F.mse_loss(F.grid_sample(src, grid, padding_mode="border", align_corners=True), dst)
        loss.backward()
        opt.step()
    assert np.abs(flow.detach().numpy().reshape(2) - [1.5, -0.75]).max() < 0.1, flow.detach().numpy()
