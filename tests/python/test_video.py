"""``grilly.video``: 4:2:0 YUV (NV12, P010) to and from RGB on the GPU.

The reference is numpy in float64, with the same formulas: the range
levels, the matrix weights (BT.601, 709, 2020), nearest chroma on the way
in, and the 2x2 mean on the way out. This is case (b) in docs/testing.md,
a float32 kernel against a float64 reference, with bounds that follow
from the op:

- **YUV -> RGB: atol 2e-6.** Each output is at most three float32
  products and sums of values within about 2 of zero, from coefficients
  rounded once to float32. That is a few float32 ULPs at 1.0 (2^-23 is
  1.2e-7). The worst measured ratio to the bound is printed.
- **RGB -> YUV: codes within 1, exact for at least 99.9%.** A code is
  rint() of a value near an integer + 0.5 that float32 and float64 can put
  on opposite sides; nothing else moves a code. The share of codes off by
  one is printed.
"""

from __future__ import annotations

import numpy as np
import pytest

import grilly
from grilly import video

MATRICES = {"bt601": (0.299, 0.114), "bt709": (0.2126, 0.0722), "bt2020": (0.2627, 0.0593)}
SAMPLE = {"nv12": np.uint8, "p010": np.uint16}
BITS = {"nv12": 8, "p010": 10}
H, W = 36, 50                # even, and W*H/2 chroma bytes not a multiple of 4


def levels(fmt, full):
    m = 2.0 ** (BITS[fmt] - 8)
    if full:
        top = 2.0 ** BITS[fmt] - 1
        return 0.0, 1.0 / top, 2.0 ** (BITS[fmt] - 1), 1.0 / top
    return 16 * m, 1 / (219 * m), 128 * m, 1 / (224 * m)


def random_planes(fmt, full, seed):
    rng = np.random.default_rng(seed)
    top = 2 ** BITS[fmt] - 1
    y = rng.integers(0, top + 1, (H, W))
    uv = rng.integers(0, top + 1, (H // 2, W))
    shift = 6 if fmt == "p010" else 0
    return (y << shift).astype(SAMPLE[fmt]), (uv << shift).astype(SAMPLE[fmt])


def ref_to_rgb(y, uv, fmt, matrix, full):
    shift = 6 if fmt == "p010" else 0
    yb, ys, cb_, cs = levels(fmt, full)
    kr, kb = MATRICES[matrix]
    kg = 1 - kr - kb
    Y = ((y.astype(np.int64) >> shift) - yb) * ys
    pairs = (uv.astype(np.int64) >> shift).reshape(H // 2, W // 2, 2)
    U = np.repeat(np.repeat((pairs[..., 0] - cb_) * cs, 2, 0), 2, 1)
    V = np.repeat(np.repeat((pairs[..., 1] - cb_) * cs, 2, 0), 2, 1)
    r = Y + 2 * (1 - kr) * V
    g = Y - 2 * kb * (1 - kb) / kg * U - 2 * kr * (1 - kr) / kg * V
    b = Y + 2 * (1 - kb) * U
    return np.clip(np.stack([r, g, b]), 0, 1)


def ref_to_yuv(rgb, fmt, matrix, full):
    yb, ys, cb_, cs = levels(fmt, full)
    kr, kb = MATRICES[matrix]
    kg = 1 - kr - kb
    top = 2 ** BITS[fmt] - 1
    shift = 6 if fmt == "p010" else 0
    r, g, b = rgb
    Y = kr * r + kg * g + kb * b
    y = np.clip(np.rint(Y / ys + yb), 0, top)
    mean = rgb.reshape(3, H // 2, 2, W // 2, 2).mean(axis=(2, 4))
    mY = kr * mean[0] + kg * mean[1] + kb * mean[2]
    U = (mean[2] - mY) / (2 * (1 - kb))
    V = (mean[0] - mY) / (2 * (1 - kr))
    uv = np.stack([U, V], -1).reshape(H // 2, W)
    uv = np.clip(np.rint(uv / cs + cb_), 0, top)
    return (y.astype(np.int64) << shift), (uv.astype(np.int64) << shift)


CASES = [(f, m, full) for f in ("nv12", "p010") for m in MATRICES for full in (False, True)]


@pytest.mark.parametrize("fmt,matrix,full", CASES)
def test_yuv_to_rgb_matches_float64(fmt, matrix, full):
    y, uv = random_planes(fmt, full, seed=CASES.index((fmt, matrix, full)))
    got = video.yuv420_to_rgb(y, uv, format=fmt, matrix=matrix, full_range=full)
    assert tuple(got.shape) == (3, H, W) and got.dtype == grilly.float32
    want = ref_to_rgb(y, uv, fmt, matrix, full)
    err = np.abs(got.numpy().astype(np.float64) - want).max()
    print(f"{fmt} {matrix} full={full}: worst {err:.2e}, {err / 2e-6:.2f} of the bound")
    assert err <= 2e-6


@pytest.mark.parametrize("fmt,matrix,full", CASES)
def test_rgb_to_yuv_matches_float64(fmt, matrix, full):
    rng = np.random.default_rng(7)
    rgb = rng.random((3, H, W), dtype=np.float32)
    y, uv = video.rgb_to_yuv420(grilly.from_numpy(rgb), format=fmt, matrix=matrix, full_range=full)
    assert y.dtype == SAMPLE[fmt] and y.shape == (H, W) and uv.shape == (H // 2, W)
    want_y, want_uv = ref_to_yuv(rgb.astype(np.float64), fmt, matrix, full)
    step = 64 if fmt == "p010" else 1
    for got, want in ((y, want_y), (uv, want_uv)):
        diff = np.abs(got.astype(np.int64) - want) // step
        off = np.count_nonzero(diff) / diff.size
        print(f"{fmt} {matrix} full={full}: {off:.4%} of codes off by one")
        assert diff.max() <= 1 and off <= 1e-3


@pytest.mark.parametrize("fmt", ["nv12", "p010"])
def test_a_frame_survives_the_round_trip(fmt):
    """RGB -> YUV -> RGB lands within the code step. Inputs are
    piecewise constant on 2x2 blocks, so 4:2:0 loses no chroma, and the
    range is limited, so nothing clips."""
    rng = np.random.default_rng(3)
    blocks = rng.uniform(0.1, 0.9, (3, H // 2, W // 2)).astype(np.float32)
    rgb = np.repeat(np.repeat(blocks, 2, 1), 2, 2)
    y, uv = video.rgb_to_yuv420(grilly.from_numpy(rgb), format=fmt)
    back = video.yuv420_to_rgb(y, uv, format=fmt).numpy()
    step = 1 / (219 * 2 ** (BITS[fmt] - 8))
    assert np.abs(back - rgb).max() <= 2 * step


def test_bad_inputs_raise():
    y = np.zeros((4, 6), np.uint8)
    with pytest.raises(ValueError, match="even"):
        video.nv12_to_rgb(np.zeros((3, 6), np.uint8), np.zeros(9, np.uint8))
    with pytest.raises(ValueError, match="samples"):
        video.nv12_to_rgb(y, np.zeros(5, np.uint8))
    with pytest.raises(TypeError, match="uint8"):
        video.nv12_to_rgb(y.astype(np.uint16), np.zeros(12, np.uint16))
    with pytest.raises(ValueError, match="matrix"):
        video.nv12_to_rgb(y, np.zeros(12, np.uint8), matrix="srgb")
    with pytest.raises(ValueError, match="format"):
        video.yuv420_to_rgb(y, np.zeros(12, np.uint8), format="yuy2")


def test_the_ring_keeps_the_newest_frames_oldest_first():
    ring = video.FrameRing(3)
    frames = [grilly.full((3, 2, 2), float(i)) for i in range(5)]
    for f in frames:
        ring.push(f)
    assert len(ring) == 3 and ring.full
    assert [float(f.sum()) / 12 for f in ring] == [2.0, 3.0, 4.0]
    assert float(ring[-1].sum()) / 12 == 4.0
    assert tuple(ring.stack().shape) == (3, 3, 2, 2)
    with pytest.raises(ValueError, match="differs"):
        ring.push(grilly.zeros(3, 4, 4))
    ring.clear()
    assert len(ring) == 0 and not ring.full


def test_a_file_round_trips_through_pyav(tmp_path):
    pytest.importorskip("av")
    rng = np.random.default_rng(5)
    h, w = 64, 96
    base = rng.uniform(0.2, 0.8, (3, h // 8, w // 8)).astype(np.float32)
    frames = [grilly.from_numpy(np.repeat(np.repeat(base + 0.01 * i, 8, 1), 8, 2)) for i in range(6)]
    path = tmp_path / "clip.mp4"
    assert video.encode(frames, path, fps=24, options={"crf": "0"}) == 6
    back = list(video.decode(path, matrix="bt709"))
    assert len(back) == 6 and tuple(back[0].shape) == (3, h, w)
    # lossless x264 (crf 0) over flat 8x8 blocks: what is left is the 8-bit
    # code step plus the 4:2:0 round trip
    assert np.abs(back[3].numpy() - frames[3].numpy()).max() < 0.02
