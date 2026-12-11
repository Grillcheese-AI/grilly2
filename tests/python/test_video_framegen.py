"""``grilly.video`` frame generation: motion search, warp, and the stream.

**Tolerance: none, by construction.** The frames are a textured image and
the same image moved by a whole, even number of pixels (``np.roll``). The
texture is blurred noise: band-limited like real video, so the
half-resolution search level still sees it (white noise averages away
there). That makes every result checkable exactly:

- the search must find the true symmetric vector, half the shift;
- at t = 0.5 both warped samples land on whole pixels and are the same
  pixel of the source, so the in-between frame is the source moved by half
  the shift, bit for bit (the kernel writes its blends as
  ``lo + f * (hi - lo)``, which is exact when ``hi == lo`` or ``f == 0``).

Blocks within reach of the edge are left out. ``np.roll`` wraps, the
kernels clamp, and the two disagree there by design.
"""

from __future__ import annotations

import time

import numpy as np
import pytest

import grilly
from grilly import video

H, W, BLOCK = 160, 256, 16


def textured(seed=0, h=H, w=W, sigma=1.5):
    """Noise blurred by a Gaussian (sigma in pixels), wrapping at the edges."""
    rng = np.random.default_rng(seed)
    x = rng.random((3, h, w))
    k = np.exp(-0.5 * (np.arange(-4, 5) / sigma) ** 2)
    k /= k.sum()
    for axis in (1, 2):
        x = sum(w_ * np.roll(x, s_, axis=axis) for s_, w_ in zip(range(-4, 5), k))
    return x.astype(np.float32)


def moved(img, dx, dy):
    """``img`` moved right by ``dx`` and down by ``dy`` (wrapping)."""
    return np.roll(img, shift=(dy, dx), axis=(1, 2))


def margins(dx, dy):
    """Blocks per axis that the wrap at the edge can reach: the block
    itself, plus the half-shift each search looks out by."""
    return 1 + -(-abs(dx // 2) // BLOCK) + 1, 1 + -(-abs(dy // 2) // BLOCK) + 1


def interior(a, mx, my):
    return a[..., my:a.shape[-2] - my, mx:a.shape[-1] - mx]


@pytest.mark.parametrize("dx,dy", [(6, -4), (0, 0), (-10, 2), (40, 24), (-36, -44)])
def test_motion_finds_the_shift_exactly(dx, dy):
    a = textured()
    b = moved(a, dx, dy)
    vectors, cost = video.motion(grilly.from_numpy(a), grilly.from_numpy(b), block=BLOCK)
    v = vectors.numpy()
    assert v.shape == (H // BLOCK, W // BLOCK, 2) and v.dtype == np.int32
    mx, my = margins(dx, dy)
    inner = interior(np.moveaxis(v, -1, 0), mx, my).reshape(2, -1).T
    assert inner.size and (inner == [dx // 2, dy // 2]).all(), np.unique(inner, axis=0)
    assert float(interior(cost.numpy(), mx, my).max()) == 0.0


@pytest.mark.parametrize("dx,dy", [(6, -4), (40, 24)])
def test_the_halfway_frame_is_the_half_shift_bit_for_bit(dx, dy):
    a = textured(1)
    b = moved(a, dx, dy)
    mid = video.interpolate(grilly.from_numpy(a), grilly.from_numpy(b), 0.5).numpy()
    want = moved(a, dx // 2, dy // 2)
    mx, my = margins(dx, dy)
    mx, my = BLOCK * (mx + 1), BLOCK * (my + 1)        # and the blend between block centres
    assert np.array_equal(interior(mid, mx, my), interior(want, mx, my))


def test_the_ends_are_the_inputs():
    a = textured(2)
    b = moved(a, 8, 6)
    ga, gb = grilly.from_numpy(a), grilly.from_numpy(b)
    vectors, _ = video.motion(ga, gb)
    for t, want in ((0.0, a), (1.0, b)):
        got = video.interpolate(ga, gb, t, vectors=vectors).numpy()
        assert np.array_equal(interior(got, 48, 48), interior(want, 48, 48))


def test_still_frames_stay_still():
    a = textured(3)
    g = grilly.from_numpy(a)
    vectors, cost = video.motion(g, g)
    assert not vectors.numpy().any() and float(cost.numpy().max()) == 0.0
    assert np.array_equal(video.interpolate(g, g, 0.37).numpy(), a)


def test_the_generator_doubles_the_stream_in_order():
    frames = [grilly.from_numpy(moved(textured(4), 4 * i, 0)) for i in range(5)]
    out = list(video.generate(frames, factor=3))
    assert len(out) == 3 * (len(frames) - 1) + 1
    for i, f in enumerate(frames):
        assert np.array_equal(out[3 * i].numpy(), f.numpy())     # originals at every third slot
    gen = video.FrameGenerator(2)
    assert gen.push(frames[0]) == []
    assert len(gen.push(frames[1])) == 2
    assert len(gen.push(grilly.zeros(3, 64, 64))) == 1           # a size change starts over
    assert len(gen.flush()) == 1 and gen.flush() == []


def test_bad_inputs_raise():
    a = grilly.from_numpy(textured())
    with pytest.raises(Exception, match="even"):
        video.motion(a, a, block=7)
    with pytest.raises(Exception, match="differ"):
        video.motion(a, grilly.from_numpy(textured(h=64)))
    with pytest.raises(Exception, match="radius"):
        video.motion(a, a, radius=0)
    with pytest.raises(Exception, match=r"\[0, 1\]"):
        video.interpolate(a, a, 1.5)
    with pytest.raises(ValueError, match=r"\(3, H, W\)"):
        video.motion(grilly.zeros(4, 32, 32), grilly.zeros(4, 32, 32))


def test_1080p_timing_is_reported():
    """Not a pass/fail bound (CI is a software driver): prints what one
    generated 1080p frame costs on this device, search and warp."""
    a = textured(5, 1080, 1920)
    ga, gb = grilly.from_numpy(a), grilly.from_numpy(moved(a, 12, 6))
    video.interpolate(ga, gb).numpy()                             # build the pipelines
    times = []
    for _ in range(5):
        start = time.perf_counter()
        video.interpolate(ga, gb).numpy()
        times.append(time.perf_counter() - start)
    print(f"1080p interpolated frame: {sorted(times)[2] * 1e3:.1f} ms (median of 5, incl. read-back)")


# -- the player (python -m grilly.video) ------------------------------------
#
# Tolerance: bit-exact (case a, grilly against grilly). The player's
# original frames must be exactly what the module's own conversions give
# for the decoded planes; the generated ones are checked above.


def _clip(tmp_path, n=6, fps=30):
    pytest.importorskip("av")
    rng = np.random.default_rng(7)
    frames = [grilly.from_numpy(rng.random((3, 64, 96), dtype=np.float32)) for _ in range(n)]
    path = tmp_path / "clip.mp4"
    video.encode(frames, path, fps=fps)
    return path


def test_player_doubles_the_rate_and_passes_originals_through(tmp_path):
    from fractions import Fraction
    from grilly.video import player

    path = _clip(tmp_path)
    got = []
    n = player.play(path, factor=2, sink=lambda d, w, h, r: got.append((d, w, h, r)))
    assert n == len(got) == 2 * 6 - 1
    assert {(w, h, r) for _, w, h, r in got} == {(96, 64, Fraction(60))}
    assert all(len(d) == 96 * 64 * 3 // 2 for d, *_ in got)

    sources = list(player._source(path, 0))
    for k, (y, uv, *_rest) in enumerate(sources):
        ey, euv = video.rgb_to_nv12(video.nv12_to_rgb(y, uv, matrix="bt601"), matrix="bt601")
        assert got[2 * k][0] == ey.tobytes() + euv.tobytes(), f"original frame {k}"


def test_player_writes_a_file(tmp_path):
    av = pytest.importorskip("av")
    from grilly.video import player

    out = tmp_path / "out.mp4"
    assert player.main([str(_clip(tmp_path)), "--factor", "3", "--out", str(out)]) == 0
    with av.open(str(out)) as c:
        s = c.streams.video[0]
        assert s.average_rate == 90
        assert sum(1 for _ in c.decode(s)) == 3 * 6 - 2
