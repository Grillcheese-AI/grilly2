"""conv2d, conv_transpose2d, and the small ops a video network needs around
them: pixel_shuffle, leaky_relu, prelu.

**Convolutions: case (b), against torch in float64, under a derived bound.**
Every value a convolution kernel produces, forward or backward, is a sum
of products accumulated one term at a time with fma, one rounding per
term. So its error against the exact sum is at most ``n * u * sum|terms|``
(``u = 2**-24``, ``n`` the number of terms, ``n * u`` far below 1). The
weight gradient sums in 64 strided slices and then a tree, which is
inside the same bound. ``sum|terms|`` is the op itself applied to absolute
values, computed in float64 by torch: every gradient here is bilinear, so
it is the same autograd call with ``|a|`` and ``|b|`` in place of ``a`` and
``b``. The tests assert the error is within that bound everywhere and
print the worst ratio to it, so a regression shows as a ratio, not as a
missed epsilon.

**The tiled kernels against the direct ones: bit-exact, case (a).** Each
tiled kernel (convolution and transposed convolution, in three tile
shapes) sums each output over the same taps in the same order as its
direct kernel, one fma a term. A tiled kernel multiplies a tap outside
the image by zero where the direct one skips it, which changes nothing.
So ``to_bits`` must agree.

**The fused convolution against the separate ops: bit-exact, case (a).**
``conv2d_fused`` applies ``* scale``, ``+ residual`` and ``leaky_relu`` in
the convolution kernel, each rounded on its own, so it is the same
arithmetic as the four ops run one after another.

**pixel_shuffle / pixel_unshuffle: bit-exact.** They move data and compute
nothing.

**leaky_relu / prelu: bit-exact against torch in float32.** Each output is
``x`` or one float32 product ``x * slope``, correctly rounded on both
sides; the same holds for the gradients.
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest
import torch
import torch.nn.functional as TF

import grilly
import grilly.nn as nn
import grilly.nn.functional as F

U = 2.0 ** -24


def _g(a: np.ndarray, grad: bool = False):
    t = grilly.from_numpy(np.ascontiguousarray(a, dtype=np.float32))
    if grad:
        t.requires_grad_(True)
    return t


def _d(a: np.ndarray, grad: bool = False):
    return torch.from_numpy(np.asarray(a, dtype=np.float64)).requires_grad_(grad)


def _check(name: str, got: np.ndarray, ref, bound, terms: int, worst: dict) -> None:
    ref = ref.detach().numpy()
    bound = terms * U * bound.detach().numpy()
    assert got.shape == ref.shape, (name, got.shape, ref.shape)
    err = np.abs(got.astype(np.float64) - ref)
    # where the bound is 0 every term is 0, and the result must be exactly 0
    assert np.all(err <= bound), f"{name}: error {err.max():.3g} exceeds the bound at {np.argmax(err - bound)}"
    nz = bound > 0
    worst[name] = max(worst.get(name, 0.0), float((err[nz] / bound[nz]).max()) if nz.any() else 0.0)


# (N, C, H, W), K, (KH, KW), stride, padding, dilation, groups, bias
CONV_CASES = [
    ((2, 3, 9, 11), 4, (3, 3), 1, 1, 1, 1, True),
    ((1, 4, 12, 10), 6, (3, 3), 2, 1, 1, 2, True),
    ((2, 6, 13, 9), 6, (3, 3), 1, 2, 2, 6, False),        # depthwise, dilated
    ((1, 5, 8, 8), 7, (1, 1), 1, 0, 1, 1, True),          # pointwise
    ((1, 4, 10, 15), 8, (2, 5), (2, 3), (1, 2), (2, 1), 2, True),
    ((3, 2, 7, 7), 3, (4, 4), 2, 1, 1, 1, False),
    ((1, 16, 20, 24), 16, (3, 3), 1, 1, 1, 1, True),
]


@pytest.mark.parametrize("case", CONV_CASES, ids=lambda c: f"{c[0]}-k{c[1]}-{c[2]}-s{c[3]}-g{c[6]}")
def test_conv2d_forward_and_backward(case):
    xs, k, ks, stride, padding, dilation, groups, has_bias = case
    rng = np.random.default_rng(abs(hash(str(case))) % 2**32)
    x = rng.standard_normal(xs).astype(np.float32)
    w = rng.standard_normal((k, xs[1] // groups, *ks)).astype(np.float32)
    b = rng.standard_normal(k).astype(np.float32) if has_bias else None
    kw = dict(stride=stride, padding=padding, dilation=dilation, groups=groups)

    gx, gw = _g(x, True), _g(w, True)
    gb = _g(b, True) if has_bias else None
    y = F.conv2d(gx, gw, gb, **kw)
    gy = rng.standard_normal(tuple(y.shape)).astype(np.float32)
    y.backward(_g(gy))

    dx, dw = _d(x, True), _d(w, True)
    db = _d(b, True) if has_bias else None
    ry = TF.conv2d(dx, dw, db, **kw)
    ry.backward(_d(gy))
    ax, aw = _d(np.abs(x), True), _d(np.abs(w), True)
    ab = _d(np.abs(b)) if has_bias else None
    by = TF.conv2d(ax, aw, ab, **kw)
    by.backward(_d(np.abs(gy)))

    n, c = xs[0], xs[1]
    oh, ow = y.shape[2], y.shape[3]
    worst: dict = {}
    _check("y", y.detach().numpy(), ry, by, (c // groups) * ks[0] * ks[1] + 1, worst)
    _check("dx", gx.grad.numpy(), dx.grad, ax.grad, (k // groups) * ks[0] * ks[1], worst)
    _check("dw", gw.grad.numpy(), dw.grad, aw.grad, n * oh * ow, worst)
    if has_bias:
        _check("db", gb.grad.numpy(), db.grad, torch.from_numpy(np.abs(gy).sum(axis=(0, 2, 3))),
               n * oh * ow, worst)
    print(case, {k: f"{v:.3f}" for k, v in worst.items()})


# (N, Cin, H, W), Cout, (KH, KW), stride, padding, output_padding, groups, dilation, bias
TRANSPOSE_CASES = [
    ((2, 4, 6, 7), 3, (4, 4), 2, 1, 0, 1, 1, True),       # the RIFE upsampling block
    ((1, 6, 5, 5), 4, (3, 3), 2, 1, 1, 2, 1, True),
    ((1, 3, 4, 6), 3, (3, 3), 1, 0, 0, 3, 2, False),
    ((2, 2, 3, 4), 5, (2, 3), (3, 2), (0, 1), (2, 1), 1, 1, True),
]


@pytest.mark.parametrize("case", TRANSPOSE_CASES, ids=lambda c: f"{c[0]}-o{c[1]}-{c[2]}-s{c[3]}-g{c[6]}")
def test_conv_transpose2d_forward_and_backward(case):
    xs, cout, ks, stride, padding, opad, groups, dilation, has_bias = case
    rng = np.random.default_rng(abs(hash(str(case))) % 2**32)
    x = rng.standard_normal(xs).astype(np.float32)
    w = rng.standard_normal((xs[1], cout // groups, *ks)).astype(np.float32)
    b = rng.standard_normal(cout).astype(np.float32) if has_bias else None
    kw = dict(stride=stride, padding=padding, output_padding=opad, groups=groups, dilation=dilation)

    gx, gw = _g(x, True), _g(w, True)
    gb = _g(b, True) if has_bias else None
    y = F.conv_transpose2d(gx, gw, gb, **kw)
    gy = rng.standard_normal(tuple(y.shape)).astype(np.float32)
    y.backward(_g(gy))

    dx, dw = _d(x, True), _d(w, True)
    db = _d(b, True) if has_bias else None
    ry = TF.conv_transpose2d(dx, dw, db, **kw)
    ry.backward(_d(gy))
    ax, aw = _d(np.abs(x), True), _d(np.abs(w), True)
    ab = _d(np.abs(b)) if has_bias else None
    by = TF.conv_transpose2d(ax, aw, ab, **kw)
    by.backward(_d(np.abs(gy)))

    n, cin = xs[0], xs[1]
    worst: dict = {}
    _check("y", y.detach().numpy(), ry, by, (cin // groups) * ks[0] * ks[1] + 1, worst)
    _check("dx", gx.grad.numpy(), dx.grad, ax.grad, (cout // groups) * ks[0] * ks[1], worst)
    _check("dw", gw.grad.numpy(), dw.grad, aw.grad, n * xs[2] * xs[3], worst)
    if has_bias:
        _check("db", gb.grad.numpy(), db.grad, torch.from_numpy(np.abs(gy).sum(axis=(0, 2, 3))),
               n * y.shape[2] * y.shape[3], worst)
    print(case, {k: f"{v:.3f}" for k, v in worst.items()})


TILED_CASES = [
    ((1, 16, 20, 24), 16, (3, 3), 1, 1, 1, 1, True),
    ((2, 5, 9, 7), 70, (3, 3), 2, 1, 1, 1, False),        # ragged pixel tile, K over one tile
    ((1, 32, 13, 11), 48, (3, 3), 1, 1, 1, 2, True),      # two groups of 24 channels
    ((3, 3, 17, 19), 130, (5, 3), (2, 1), (2, 0), (1, 2), 1, True),
    ((1, 64, 8, 8), 64, (1, 1), 1, 0, 1, 1, False),       # exactly one tile
    ((1, 2, 3, 3), 4, (3, 3), 1, 1, 1, 1, True),          # under one tile every way
    ((1, 8, 6, 6), 8, (3, 3), 1, 1, 1, 8, True),          # depthwise: 1 channel per group
    ((2, 5, 19, 17), 9, (3, 3), 2, 1, 1, 1, True),        # the 256 x 16 tile, ragged
    ((1, 12, 33, 21), 24, (3, 3), 1, 1, 1, 1, False),     # the 128 x 32 tile
    ((1, 3, 40, 30), 4, (3, 3), 2, 1, 1, 1, True),        # 4 of a tile's 16 channels
]


@pytest.mark.parametrize("case", TILED_CASES, ids=lambda c: f"{c[0]}-k{c[1]}-{c[2]}-s{c[3]}-g{c[6]}")
def test_tiled_kernel_matches_direct_bit_for_bit(case):
    from grilly import _C

    xs, k, ks, stride, padding, dilation, groups, has_bias = case
    rng = np.random.default_rng(abs(hash(str(case))) % 2**32)
    x = _g(rng.standard_normal(xs))
    w = _g(rng.standard_normal((k, xs[1] // groups, *ks)))
    b = _g(rng.standard_normal(k))._t if has_bias else None
    args = (x._t, w._t, b, F._pair("s", stride), F._pair("p", padding), F._pair("d", dilation), groups)
    direct = grilly.Tensor._wrap(_C.conv2d(*args, "direct")).numpy()
    tiled = grilly.Tensor._wrap(_C.conv2d(*args, "tiled")).numpy()
    auto = grilly.Tensor._wrap(_C.conv2d(*args)).numpy()
    assert np.array_equal(direct.view(np.uint32), tiled.view(np.uint32))
    assert np.array_equal(direct.view(np.uint32), auto.view(np.uint32))


# (N, Cin, H, W), Cout, (KH, KW), stride, padding, output_padding, groups, bias
TILED_TRANSPOSE_CASES = [
    ((2, 4, 6, 7), 3, (4, 4), 2, 1, 0, 1, True),
    ((1, 32, 9, 11), 52, (4, 4), 2, 1, 0, 1, True),       # RIFE's last layer: the 64 x 64 tile
    ((1, 16, 12, 10), 4, (4, 4), 2, 1, 0, 1, True),       # its encoder's: the 256 x 16 tile
    ((1, 6, 5, 5), 4, (3, 3), 2, 1, 1, 2, False),         # groups; classes with 1 and 2 taps
    ((2, 20, 7, 9), 24, (3, 3), 1, 1, 0, 1, True),        # stride 1: one class, the 128 x 32 tile
    ((1, 8, 5, 6), 40, (2, 3), (3, 2), (0, 1), (2, 1), 1, True),
    ((1, 8, 4, 4), 8, (2, 2), 3, 0, 1, 1, True),          # stride 3, kernel 2: classes with no tap
    ((1, 70, 3, 3), 70, (3, 3), 2, 1, 1, 1, False),       # over one channel tile
]


@pytest.mark.parametrize("case", TILED_TRANSPOSE_CASES, ids=lambda c: f"{c[0]}-o{c[1]}-{c[2]}-s{c[3]}-g{c[6]}")
def test_tiled_transposed_kernel_matches_direct_bit_for_bit(case):
    from grilly import _C

    xs, cout, ks, stride, padding, opad, groups, has_bias = case
    rng = np.random.default_rng(abs(hash(str(case))) % 2**32)
    x = _g(rng.standard_normal(xs))
    w = _g(rng.standard_normal((xs[1], cout // groups, *ks)))
    b = _g(rng.standard_normal(cout))._t if has_bias else None
    args = (x._t, w._t, b, F._pair("s", stride), F._pair("p", padding), F._pair("o", opad), groups, [1, 1])
    direct = grilly.Tensor._wrap(_C.conv_transpose2d(*args, "direct")).numpy()
    tiled = grilly.Tensor._wrap(_C.conv_transpose2d(*args, "tiled")).numpy()
    auto = grilly.Tensor._wrap(_C.conv_transpose2d(*args)).numpy()
    assert np.array_equal(direct.view(np.uint32), tiled.view(np.uint32))
    assert np.array_equal(direct.view(np.uint32), auto.view(np.uint32))


# (N, C, H, W), K, bias: 3x3, stride 1, padding 1, the patch kernel's shape
# Layers the 32x8x32 tile would cover in fewer than 24 workgroups take the
# 16x4x16 tile (conv.rs, MIN_WIDE_PATCH_GROUPS); both must give direct's bits.
PATCH_CASES = [
    # small tiles
    ((1, 28, 37, 66), 16, True),         # 28 channels in, odd sizes
    ((1, 32, 20, 40), 32, True),
    ((2, 20, 9, 13), 48, True),          # C not a multiple of 8, ragged tiles
    ((1, 64, 17, 30), 64, False),
    ((1, 8, 33, 70), 24, True),          # K not a multiple of 16
    ((1, 192, 9, 15), 192, True),        # RIFE's coarsest block
    ((3, 5, 4, 3), 7, True),             # smaller than one tile every way
    # wide tiles
    ((1, 21, 45, 100), 40, True),        # C not a multiple of 8, K not of 32, ragged tiles
    ((2, 16, 30, 70), 36, False),        # two images
    ((1, 64, 68, 120), 64, True),        # RIFE's third block
]


@pytest.mark.parametrize("case", PATCH_CASES, ids=lambda c: f"{c[0]}-k{c[1]}")
def test_patch_kernel_matches_direct_bit_for_bit(case):
    from grilly import _C

    xs, k, has_bias = case
    rng = np.random.default_rng(abs(hash(str(case))) % 2**32)
    x = _g(rng.standard_normal(xs))
    w = _g(rng.standard_normal((k, xs[1], 3, 3)))
    b = _g(rng.standard_normal(k))._t if has_bias else None
    args = (x._t, w._t, b, [1, 1], [1, 1], [1, 1], 1)
    direct = grilly.Tensor._wrap(_C.conv2d(*args, "direct")).numpy()
    patch = grilly.Tensor._wrap(_C.conv2d(*args, "patch")).numpy()
    assert np.array_equal(direct.view(np.uint32), patch.view(np.uint32))
    with pytest.raises(Exception, match="patch kernel"):
        _C.conv2d(x._t, w._t, b, [2, 2], [1, 1], [1, 1], 1, "patch")


# (N, Cin, H, W), Cout, bias: 4x4, stride 2, padding 1, the transposed patch kernel's shape
TRANSPOSE_PATCH_CASES = [
    ((1, 32, 9, 20), 52, True),          # RIFE's last layer, ragged channel tile
    ((2, 12, 5, 7), 20, False),          # K not a multiple of 8, ragged tiles
    ((1, 64, 17, 30), 52, True),
    ((1, 16, 8, 16), 4, True),           # the encoder's: 4 written channels
    ((1, 3, 2, 3), 33, True),            # smaller than one tile every way
]


@pytest.mark.parametrize("case", TRANSPOSE_PATCH_CASES, ids=lambda c: f"{c[0]}-o{c[1]}")
def test_transposed_patch_kernel_matches_direct_bit_for_bit(case):
    from grilly import _C

    xs, cout, has_bias = case
    rng = np.random.default_rng(abs(hash(str(case))) % 2**32)
    x = _g(rng.standard_normal(xs))
    w = _g(rng.standard_normal((xs[1], cout, 4, 4)))
    b = _g(rng.standard_normal(cout))._t if has_bias else None
    args = (x._t, w._t, b, [2, 2], [1, 1], [0, 0], 1, [1, 1])
    direct = grilly.Tensor._wrap(_C.conv_transpose2d(*args, "direct")).numpy()
    for algo in ("patch", "tiled", "auto"):
        got = grilly.Tensor._wrap(_C.conv_transpose2d(*args, algo)).numpy()
        assert np.array_equal(direct.view(np.uint32), got.view(np.uint32)), algo
    with pytest.raises(Exception, match="patch kernel"):
        _C.conv_transpose2d(x._t, w._t, b, [2, 2], [1, 1], [1, 1], 1, [1, 1], "patch")


def test_patch_kernel_epilogue_equals_the_separate_ops():
    # large enough for the automatic choice to take the patch kernel
    from grilly import _C

    rng = np.random.default_rng(12)
    x = _g(rng.standard_normal((1, 32, 80, 256)))
    w = _g(rng.standard_normal((32, 32, 3, 3)) * 0.1)
    b, beta = _g(rng.standard_normal(32)), _g(rng.standard_normal((1, 32, 1, 1)))
    with grilly.no_grad():
        fused = grilly.Tensor._wrap(_C.conv2d_fused(
            x._t, w._t, b._t, [1, 1], [1, 1], [1, 1], 1, beta._t, x._t, 0.2)).numpy()
        plain = grilly.Tensor._wrap(_C.conv2d(x._t, w._t, b._t, [1, 1], [1, 1], [1, 1], 1, "direct"))
        want = F.leaky_relu(plain * beta + x, 0.2).numpy()
    assert np.array_equal(fused.view(np.uint32), want.view(np.uint32))


def test_tiled_transposed_kernel_needs_dilation_one():
    from grilly import _C

    x, w = _g(np.ones((1, 8, 4, 4))), _g(np.ones((8, 8, 3, 3)))
    args = (x._t, w._t, None, [1, 1], [0, 0], [0, 0], 1, [2, 2])
    with pytest.raises(Exception, match="tiled kernel cannot run"):
        _C.conv_transpose2d(*args, "tiled")
    assert tuple(grilly.Tensor._wrap(_C.conv_transpose2d(*args)).shape) == (1, 8, 8, 8)     # auto: direct


@pytest.mark.parametrize("xs,k,groups", [((1, 8, 9, 11), 8, 1), ((2, 24, 17, 15), 24, 1), ((1, 40, 20, 20), 40, 1),
                                          ((1, 6, 5, 5), 3, 1), ((1, 8, 7, 7), 8, 8)])
def test_fused_convolution_equals_the_separate_ops(xs, k, groups):
    from grilly import _C

    rng = np.random.default_rng(k)
    x = _g(rng.standard_normal(xs))
    w = _g(rng.standard_normal((k, xs[1] // groups, 3, 3)) * 0.2)
    b = _g(rng.standard_normal(k))
    beta = _g(rng.standard_normal((1, k, 1, 1)))
    res = _g(rng.standard_normal((xs[0], k, *xs[2:])))
    conv = F.conv2d(x, w, b, padding=1, groups=groups)

    def fused(scale=None, residual=None, slope=None, bias=b):
        return grilly.Tensor._wrap(_C.conv2d_fused(
            x._t, w._t, None if bias is None else bias._t, [1, 1], [1, 1], [1, 1], groups,
            None if scale is None else scale._t, None if residual is None else residual._t, slope)).numpy()

    def same(got, want):
        assert np.array_equal(got.view(np.uint32), want.numpy().view(np.uint32))

    same(fused(), conv)
    same(fused(slope=0.2), F.leaky_relu(conv, 0.2))
    same(fused(scale=beta), conv * beta)
    same(fused(residual=res), conv + res)
    same(fused(beta, res, 0.2), F.leaky_relu(conv * beta + res, 0.2))
    same(fused(beta, res, 0.2, bias=None), F.leaky_relu(F.conv2d(x, w, None, padding=1, groups=groups) * beta + res, 0.2))


def test_fused_convolution_is_for_inference():
    from grilly import _C

    x, w = _g(np.ones((1, 4, 5, 5))), _g(np.ones((4, 4, 3, 3)), True)
    args = (x._t, w._t, None, [1, 1], [1, 1], [1, 1], 1)
    with pytest.raises(Exception, match="requires grad"):
        _C.conv2d_fused(*args)
    with grilly.no_grad():
        assert tuple(grilly.Tensor._wrap(_C.conv2d_fused(*args)).shape) == (1, 4, 5, 5)
        with pytest.raises(Exception, match="scale"):
            _C.conv2d_fused(*args, _g(np.ones(3))._t)
        with pytest.raises(Exception, match="residual"):
            _C.conv2d_fused(*args, None, _g(np.ones((1, 4, 5, 4)))._t)


def test_conv2d_unbatched_and_padding_strings():
    rng = np.random.default_rng(1)
    x = rng.standard_normal((3, 8, 9)).astype(np.float32)
    w = rng.standard_normal((5, 3, 3, 3)).astype(np.float32)
    for padding, rp in [("same", 1), ("valid", 0), ((1, 0), (1, 0))]:
        y = F.conv2d(_g(x), _g(w), padding=padding).numpy()
        r = TF.conv2d(_d(x)[None], _d(w), padding=rp)[0].numpy()
        assert y.shape == r.shape
        assert np.abs(y - r).max() < 27 * U * np.abs(r).max() * 50
    with pytest.raises(Exception, match="same"):
        F.conv2d(_g(x), _g(w), padding="same", stride=2)


def test_conv2d_rejects_mismatched_shapes():
    x = _g(np.zeros((1, 4, 5, 5)))
    with pytest.raises(Exception, match="groups"):
        F.conv2d(x, _g(np.zeros((2, 3, 3, 3))))
    with pytest.raises(Exception, match="larger than the padded input"):
        F.conv2d(x, _g(np.zeros((2, 4, 7, 7))))
    with pytest.raises(Exception, match="bias"):
        F.conv2d(x, _g(np.zeros((2, 4, 3, 3))), _g(np.zeros(3)))
    with pytest.raises(Exception, match="output_padding"):
        F.conv_transpose2d(x, _g(np.zeros((4, 2, 3, 3))), stride=2, output_padding=2)


@pytest.mark.parametrize("cls,kwargs,shape", [
    ("Conv2d", dict(in_channels=4, out_channels=6, kernel_size=3, stride=2, padding=1, groups=2), (2, 4, 9, 10)),
    ("ConvTranspose2d", dict(in_channels=4, out_channels=6, kernel_size=4, stride=2, padding=1), (2, 4, 5, 6)),
])
def test_modules_match_torch_with_the_same_weights(cls, kwargs, shape):
    ours, theirs = getattr(nn, cls)(**kwargs), getattr(torch.nn, cls)(**kwargs)
    assert tuple(ours.weight.shape) == tuple(theirs.weight.shape)
    assert tuple(ours.bias.shape) == tuple(theirs.bias.shape)
    assert repr(ours) == repr(theirs)
    with torch.no_grad():
        theirs.weight.copy_(torch.from_numpy(ours.weight.detach().numpy()))
        theirs.bias.copy_(torch.from_numpy(ours.bias.detach().numpy()))
    x = np.random.default_rng(2).standard_normal(shape).astype(np.float32)
    y, r = ours(_g(x)).detach().numpy(), theirs(torch.from_numpy(x)).detach().numpy()
    assert y.shape == r.shape
    # float32 on both sides: the derived bound, twice (one per implementation)
    terms = ours.weight.shape[1] * 9 + 1 if cls == "Conv2d" else 16 * 4 + 1
    a = TF.conv2d if cls == "Conv2d" else TF.conv_transpose2d
    absw = torch.from_numpy(np.abs(ours.weight.detach().numpy())).double()
    extra = {k: v for k, v in kwargs.items() if k in ("stride", "padding", "groups")}
    bound = a(torch.from_numpy(np.abs(x)).double(), absw, torch.from_numpy(np.abs(ours.bias.detach().numpy())).double(),
              **extra).numpy()
    assert np.all(np.abs(y.astype(np.float64) - r) <= 2 * terms * U * bound)


def test_conv2d_module_initialises_like_torch():
    m = nn.Conv2d(8, 4, 3)
    bound = 1 / np.sqrt(8 * 9)
    w, b = m.weight.detach().numpy(), m.bias.detach().numpy()
    assert np.abs(w).max() <= bound and np.abs(b).max() <= bound
    assert np.abs(w).max() > 0.8 * bound           # filled, not left at zero


@pytest.mark.parametrize("r,shape", [(2, (2, 12, 5, 7)), (3, (9, 4, 3)), (2, (2, 3, 8, 6, 4))])
def test_pixel_shuffle_is_exact_and_inverts(r, shape):
    x = np.random.default_rng(3).standard_normal(shape).astype(np.float32)
    y = F.pixel_shuffle(_g(x), r)
    assert np.array_equal(y.numpy(), TF.pixel_shuffle(torch.from_numpy(x), r).numpy())
    back = F.pixel_unshuffle(y, r)
    assert np.array_equal(back.numpy(), x)
    assert np.array_equal(back.numpy(), TF.pixel_unshuffle(torch.from_numpy(y.numpy()), r).numpy())
    m = nn.PixelShuffle(r)
    assert repr(m) == repr(torch.nn.PixelShuffle(r))


def test_pixel_shuffle_gradient_is_the_inverse_shuffle():
    x = _g(np.random.default_rng(4).standard_normal((1, 8, 3, 4)), True)
    g = np.random.default_rng(5).standard_normal((1, 2, 6, 8)).astype(np.float32)
    F.pixel_shuffle(x, 2).backward(_g(g))
    assert np.array_equal(x.grad.numpy(), TF.pixel_unshuffle(torch.from_numpy(g), 2).numpy())


def test_leaky_relu_and_prelu_are_bit_exact():
    rng = np.random.default_rng(6)
    x = rng.standard_normal((2, 3, 4, 5)).astype(np.float32)
    # signed zeros; not subnormals, which the GPU flushes to zero in every op
    x[0, 0, 0, :2] = [0.0, -0.0]
    g = rng.standard_normal(x.shape).astype(np.float32)
    for slope in (0.01, 0.2):
        gx, tx = _g(x, True), torch.from_numpy(x).requires_grad_(True)
        y, r = F.leaky_relu(gx, slope), TF.leaky_relu(tx, slope)
        assert np.array_equal(y.detach().numpy().view(np.uint32), r.detach().numpy().view(np.uint32))
        y.backward(_g(g))
        r.backward(torch.from_numpy(g))
        assert np.array_equal(gx.grad.numpy().view(np.uint32), tx.grad.numpy().view(np.uint32))
    for nw in (1, 3):
        w = rng.uniform(0.0, 0.5, nw).astype(np.float32)
        gx, gw = _g(x, True), _g(w, True)
        tx, tw = torch.from_numpy(x).requires_grad_(True), torch.from_numpy(w).requires_grad_(True)
        y, r = F.prelu(gx, gw), TF.prelu(tx, tw)
        assert np.array_equal(y.detach().numpy().view(np.uint32), r.detach().numpy().view(np.uint32))
        y.backward(_g(g))
        r.backward(torch.from_numpy(g))
        assert np.array_equal(gx.grad.numpy().view(np.uint32), tx.grad.numpy().view(np.uint32))
        # the weight gradient is a sum, whose order differs from torch's
        assert np.allclose(gw.grad.numpy(), tw.grad.numpy(), rtol=1e-5, atol=1e-5)
    m = nn.PReLU(3)
    assert np.all(m.weight.detach().numpy() == np.float32(0.25))
    assert repr(nn.LeakyReLU(0.2)) == repr(torch.nn.LeakyReLU(0.2))


def test_a_small_upsampling_block_trains():
    # conv, leaky_relu, transposed conv, pixel_shuffle chained, through an
    # optimizer: loss must fall (a smoke test that the gradients compose)
    grilly.manual_seed(0)
    net = nn.Sequential(nn.Conv2d(3, 8, 3, padding=1), nn.LeakyReLU(0.2),
                        nn.ConvTranspose2d(8, 8, 4, stride=2, padding=1), nn.PReLU(8),
                        nn.Conv2d(8, 12, 3, padding=1), nn.PixelShuffle(2))
    opt = grilly.optim.Adam(net.parameters(), lr=1e-2)
    rng = np.random.default_rng(7)
    x = _g(rng.standard_normal((2, 3, 6, 6)))
    target = _g(rng.standard_normal((2, 3, 24, 24)) * 0.1)
    losses = []
    for _ in range(30):
        opt.zero_grad()
        loss = F.mse_loss(net(x), target)
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert losses[-1] < 0.5 * losses[0], losses[::5]


def test_combinations_cover_every_parameter():
    # the cases above exercise each knob at a non-default value at least once
    seen = {name: set() for name in ("stride", "padding", "dilation", "groups")}
    for _, _, _, s, p, d, g, _ in CONV_CASES:
        for name, v in zip(seen, (s, p, d, g)):
            seen[name].add(str(v))
    assert all(len(v) > 1 for v in seen.values()), seen
    assert list(itertools.chain(*[[c[2]] for c in CONV_CASES]))
