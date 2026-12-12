"""``grilly.video.rife``: the RIFE v4.26 network.

**Against torch: case (b), a measured tolerance with its reason.** The
network is ``rife.define``, one source written against the torch API. The
tests build it over grilly and over torch with identical weights and
compare the frames. Between them lie about sixty convolutions, each within
its own float32 bound of torch's (tests/python/test_conv.py), four
warps and fourteen resizes; the differences compound through the layers,
so no per-op bound applies to the output. Measured: the worst pixel
differs by 2e-6 to 6e-6 with the released weights, on frames in [0, 1].
The tests allow **1e-4**. That is 1/40 of one 8-bit code, so a pass means
the two frameworks would write the same video file; a wrong layer, weight
name or resize rule shows up at 1e-2 or more.

**The fused path against the plain network: bit-exact, case (a).**
``Rife(fused=True)`` runs the same network through kernels that fold its
elementwise work into fewer passes (``conv2d_fused`` and the three
g2-rife-* kernels). They repeat the plain network's arithmetic step for
step, so the frame must be the same bits: ``to_bits``, no tolerance.

The released weights are not in the repository. Tests that need them skip
unless the converted file is where ``rife.default_weights()`` looks
(``tools/fetch_rife.py`` puts it there).
"""

from __future__ import annotations

import numpy as np
import pytest

import grilly
from grilly import video
from grilly.video import rife

torch = pytest.importorskip("torch")

TOL = 1e-4
WEIGHTS = rife.default_weights()
needs_weights = pytest.mark.skipif(not WEIGHTS.is_file(), reason=f"no RIFE weights at {WEIGHTS}")


def _pair(h, w, dx=6, dy=4, seed=0):
    """A smooth textured frame, the same frame moved by (dx, dy), and the
    true frame halfway between them."""
    rng = np.random.default_rng(seed)
    coarse = torch.from_numpy(rng.random((1, 3, h // 8 + 4, w // 8 + 4)).astype(np.float32))
    big = torch.nn.functional.interpolate(coarse, scale_factor=8, mode="bicubic")[0].clamp(0, 1).numpy()

    def cut(oy, ox):
        return np.ascontiguousarray(big[:, oy:oy + h, ox:ox + w])

    return cut(12, 12), cut(12 - dy, 12 - dx), cut(12 - dy // 2, 12 - dx // 2)


def psnr(u, v) -> float:
    return float(-10 * np.log10(np.mean((u - v) ** 2)))


def _both(state):
    """The network over grilly and over torch, holding the same weights."""
    ours, ref = rife.define(grilly)(), rife.define(torch)()
    ref.load_state_dict(state, strict=True)
    ours.load_state_dict({k: grilly.from_numpy(v.numpy().copy()) for k, v in state.items()}, strict=True)
    return ours.eval(), ref.eval()


def _run(ours, ref, a, b, t, scale):
    with grilly.no_grad():
        y = ours(grilly.from_numpy(a[None]), grilly.from_numpy(b[None]), t, scale).numpy()[0]
    with torch.no_grad():
        r = ref(torch.from_numpy(a[None]), torch.from_numpy(b[None]), t, scale).numpy()[0]
    return y, r


@pytest.mark.parametrize("scale,size,t", [(1.0, (64, 128), 0.5), (1.0, (128, 64), 0.3), (0.5, (128, 128), 0.5)])
def test_network_matches_torch_with_random_weights(scale, size, t):
    # no released weights needed: torch's initialisation, shrunk so the
    # random flows stay within the frame
    torch.manual_seed(0)
    ref = rife.define(torch)()
    with torch.no_grad():
        for name, p in ref.named_parameters():
            if not name.endswith("beta"):
                p.mul_(0.3)
    ours, ref = _both(ref.state_dict())
    a, b, _ = _pair(*size)
    y, r = _run(ours, ref, a, b, t, scale)
    worst = np.abs(y - r).max()
    print(f"scale {scale}, {size}, t {t}: worst |grilly - torch| = {worst:.2e} (tolerance {TOL:.0e})")
    assert y.shape == r.shape == (3, *size)
    assert np.abs(r - (a + b) / 2).max() > 1e-2, "the random network must do something for this to test anything"
    assert worst <= TOL


def _random_net(seed=0):
    """The network over grilly with torch's initialisation, shrunk so the
    random flows stay within the frame."""
    torch.manual_seed(seed)
    ref = rife.define(torch)()
    with torch.no_grad():
        for name, p in ref.named_parameters():
            if not name.endswith("beta"):
                p.mul_(0.3)
            else:
                p.uniform_(0.5, 1.5)        # the checkpoint's betas are not all one
    return _both(ref.state_dict())[0]


@pytest.mark.parametrize("size,scale,t,batch", [
    ((64, 128), 1.0, 0.5, None),
    ((128, 128), 0.5, 0.3, None),
    ((100, 150), 1.0, 0.5, None),       # padded to 128 x 192
    ((72, 200), 0.5, 0.75, 2),          # padded, and a batch
    ((256, 256), 0.25, 0.5, None),
])
def test_fused_path_gives_the_plain_networks_bits(size, scale, t, batch):
    net = _random_net()
    fast, plain = rife.Rife(net, fused=True), rife.Rife(net, fused=False)
    rng = np.random.default_rng(3)
    shape = (3, *size) if batch is None else (batch, 3, *size)
    a, b = grilly.from_numpy(rng.random(shape, dtype=np.float32)), grilly.from_numpy(rng.random(shape, dtype=np.float32))
    y, r = fast(a, b, t, scale=scale).numpy(), plain(a, b, t, scale=scale).numpy()
    assert y.shape == r.shape == shape
    assert np.abs(r - (a.numpy() + b.numpy()) / 2).max() > 1e-2, "the network must do something"
    assert np.array_equal(y.view(np.uint32), r.view(np.uint32))


def test_each_frame_of_a_stream_is_prepared_once():
    model = rife.Rife(_random_net())
    encoded = []
    encode = model._encode
    model._encode = lambda x: (encoded.append(1), encode(x))[1]
    rng = np.random.default_rng(4)
    frames = [grilly.from_numpy(rng.random((3, 64, 64), dtype=np.float32)) for _ in range(4)]
    outs = [model(a, b).numpy() for a, b in zip(frames, frames[1:])]
    assert len(encoded) == 4                     # not 6: each frame once
    model(frames[2], frames[3], 0.25)
    assert len(encoded) == 4                     # another time between a known pair
    # the cached features give the same frames as a model that has seen nothing
    fresh = rife.Rife(model.net)
    assert np.array_equal(outs[2], fresh(frames[2], frames[3]).numpy())
    # a frame changed in place is prepared again
    with grilly.no_grad():
        frames[3].mul_(0.5)
    changed = model(frames[2], frames[3]).numpy()
    assert len(encoded) == 5
    assert np.array_equal(changed, rife.Rife(model.net)(frames[2], frames[3]).numpy())
    assert not np.array_equal(changed, outs[2])


def test_still_pixels_are_copied_and_the_rest_is_the_networks():
    # the left half of the frame does not change; the right half moves
    net = _random_net()
    a, moved, _ = _pair(128, 128)
    b = a.copy()
    b[:, :, 64:] = moved[:, :, 64:]
    ga, gb = grilly.from_numpy(a), grilly.from_numpy(b)
    same = (a == b).all(axis=0)
    assert same[:, :64].all() and not same[:, 64:].all()

    plain = rife.Rife(net)(ga, gb).numpy()
    # a threshold no flow reaches: every pixel identical in both frames is copied
    kept = rife.Rife(net, still=1e30)(ga, gb).numpy()
    assert np.array_equal(kept[:, same], a[:, same])
    assert np.array_equal(kept[:, ~same].view(np.uint32), plain[:, ~same].view(np.uint32))
    # the network alone resamples those pixels, which is what the rule is for
    assert not np.array_equal(plain[:, same], a[:, same])
    # a threshold every flow exceeds copies nothing: the network as published
    barely = rife.Rife(net, still=1e-30)(ga, gb).numpy()
    assert np.array_equal(barely.view(np.uint32), plain.view(np.uint32))
    with pytest.raises(ValueError, match="fused"):
        rife.Rife(net, fused=False, still=1.0)


def test_scale_must_be_one_the_network_is_exact_for():
    net = rife.define(grilly)()
    with pytest.raises(ValueError, match="scale must be one of"):
        rife.Rife(net, scale=0.75)
    with pytest.raises(ValueError, match="scale must be one of"):
        rife.Rife(net)(grilly.zeros(3, 64, 64), grilly.zeros(3, 64, 64), scale=3.0)
    with pytest.raises(ValueError, match="differ in shape"):
        rife.Rife(net)(grilly.zeros(3, 64, 64), grilly.zeros(3, 64, 128))


def test_state_dict_names_are_the_checkpoints():
    names = set(rife.define(grilly)().state_dict())
    assert {"encode.cnn0.weight", "encode.cnn3.bias", "block0.conv0.0.0.weight", "block0.conv0.1.0.bias",
            "block4.convblock.7.conv.weight", "block4.convblock.7.beta", "block2.lastconv.0.weight"} <= names
    assert len(names) == 5 * 30 + 8          # five blocks and the encoder


def test_frame_size_must_fit_the_scale():
    net = rife.define(grilly)()
    x = grilly.zeros(1, 3, 96, 128)
    with pytest.raises(ValueError, match="multiple of 64"):
        net(x, x)
    with pytest.raises(ValueError, match="multiple of 128"):
        net(grilly.zeros(1, 3, 64, 128), grilly.zeros(1, 3, 64, 128), 0.5, 0.5)


def test_wrapper_pads_and_crops_any_size():
    net = rife.define(grilly)()
    model = rife.Rife(net, fused=False)
    a, b, _ = _pair(72, 100)
    out = model(grilly.from_numpy(a), grilly.from_numpy(b))
    assert tuple(out.shape) == (3, 72, 100)
    # the same as padding by hand with zeros below and to the right
    pa, pb = np.zeros((1, 3, 128, 128), np.float32), np.zeros((1, 3, 128, 128), np.float32)
    pa[0, :, :72, :100], pb[0, :, :72, :100] = a, b
    with grilly.no_grad():
        by_hand = net(grilly.from_numpy(pa), grilly.from_numpy(pb)).numpy()[0, :, :72, :100]
    assert np.array_equal(out.numpy(), by_hand)
    batch = model(grilly.from_numpy(np.stack([a, a])), grilly.from_numpy(np.stack([b, b])), 0.25)
    assert tuple(batch.shape) == (2, 3, 72, 100)


def test_both_releases_names_load(tmp_path):
    # the same weights are published with blocks named block0. and blocks.0.
    from safetensors.numpy import save_file

    net = _random_net()
    state = {k: v.detach().numpy() for k, v in net.state_dict().items()}
    assert rife._checkpoint_name("blocks.3.convblock.5.beta") == "block3.convblock.5.beta"
    assert rife._checkpoint_name("encode.cnn0.weight") == "encode.cnn0.weight"
    renamed = {(f"blocks.{k[5]}.{k[7:]}" if k.startswith("block") else k): v for k, v in state.items()}
    assert any(k.startswith("blocks.") for k in renamed)
    save_file(state, str(tmp_path / "authors.safetensors"))
    save_file(renamed, str(tmp_path / "other.safetensors"))
    a, b, _ = _pair(64, 64)
    ga, gb = grilly.from_numpy(a), grilly.from_numpy(b)
    first = rife.load(tmp_path / "authors.safetensors")(ga, gb).numpy()
    second = rife.load(tmp_path / "other.safetensors")(ga, gb).numpy()
    assert np.array_equal(first.view(np.uint32), second.view(np.uint32))


def test_load_reports_missing_weights(tmp_path):
    with pytest.raises(FileNotFoundError, match="fetch_rife"):
        rife.load(tmp_path / "nothing.safetensors")
    with pytest.raises(ValueError, match="method"):
        video.interpolate(grilly.zeros(3, 8, 8), grilly.zeros(3, 8, 8), method="magic")
    with pytest.raises(ValueError, match="only used with"):
        video.interpolate(grilly.zeros(3, 8, 8), grilly.zeros(3, 8, 8), model=object())


@needs_weights
@pytest.mark.parametrize("scale,size", [(1.0, (128, 192)), (0.5, (256, 384))])
def test_released_weights_match_torch_and_find_the_middle_frame(scale, size):
    from safetensors.torch import load_file

    # either release of the weights: the authors' names, or blocks.N for blockN
    state = {rife._checkpoint_name(k): v for k, v in load_file(str(WEIGHTS)).items()}
    state = {k: v for k, v in state.items() if not k.startswith(("teacher.", "caltime."))}
    ours, ref = _both(state)
    a, b, middle = _pair(*size)
    y, r = _run(ours, ref, a, b, 0.5, scale)
    worst = np.abs(y - r).max()
    print(f"scale {scale}, {size}: worst |grilly - torch| = {worst:.2e}; PSNR to the true middle frame "
          f"{psnr(y, middle):.1f} dB (averaging the two frames: {psnr((a + b) / 2, middle):.1f} dB)")
    assert worst <= TOL
    # the frame moved by (6, 4); the generated one must be the half-moved frame
    assert psnr(y, middle) > 35 and psnr((a + b) / 2, middle) < 25
    # and the fused path, as loaded by default, is that same frame
    fused = rife.Rife(ours)(grilly.from_numpy(a), grilly.from_numpy(b), 0.5, scale=scale).numpy()
    assert np.array_equal(fused.view(np.uint32), y.view(np.uint32))


@needs_weights
def test_interpolate_and_generator_use_the_network():
    model = rife.load()
    a, b, middle = _pair(128, 192)
    ga, gb = grilly.from_numpy(a), grilly.from_numpy(b)
    y = video.interpolate(ga, gb, method="rife", model=model).numpy()
    assert psnr(y, middle) > 35
    gen = video.FrameGenerator(3, method="rife", model=model)
    assert gen.push(ga) == []
    out = gen.push(gb)
    assert len(out) == 3 and np.array_equal(out[0].numpy(), a)
    assert np.array_equal(out[1].numpy(), model(ga, gb, 1 / 3).numpy())
    assert [tuple(f.shape) for f in gen.flush()] == [(3, 128, 192)]
