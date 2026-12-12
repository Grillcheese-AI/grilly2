"""RIFE v4.26: a learned in-between frame from two frames.

RIFE (Huang et al., ECCV 2022; https://github.com/hzwer/Practical-RIFE,
MIT) estimates the two optical flows from the wanted moment to each
neighbour and a blend mask, coarse to fine over five blocks, then warps
both neighbours along the flows and blends them. Unlike block matching
(:func:`grilly.video.motion`) it handles non-rigid motion, blur and
occlusion, and any ``t`` in (0, 1) comes from one pass.

    from grilly import video

    rife = video.rife.load()                    # the converted v4.26 weights
    mid = rife(a, b)                            # (3, H, W) at t = 0.5
    third = rife(a, b, 1 / 3)

The weights are the authors' ``flownet.pkl`` converted to safetensors;
``tools/convert_rife.py`` does that once (docs/video.md). They are not
part of this package.

:func:`define` holds the network, written once against the torch API.
Here it is instantiated over grilly. The tests instantiate the same
source over torch with the same weights and compare the frames, so the
definition is checked against the framework it was written for.
"""

from __future__ import annotations

import os as _os
from pathlib import Path as _Path

import numpy as _np

__all__ = ["define", "load", "Rife", "default_weights"]

# Parameters the checkpoint carries for training only (a teacher block and
# a timestep estimator); inference never reads them.
_TRAINING_ONLY = ("teacher.", "caltime.")


def define(torch):
    """The v4.26 flow network, ``IFNet``, as a class over the torch-API
    namespace ``torch`` (grilly, or torch itself). Module names match the
    authors' checkpoint, so its state dict loads by name."""
    nn, F = torch.nn, torch.nn.functional

    def conv(in_planes, out_planes, kernel_size=3, stride=1, padding=1):
        return nn.Sequential(nn.Conv2d(in_planes, out_planes, kernel_size, stride, padding), nn.LeakyReLU(0.2))

    class Head(nn.Module):
        """Four feature channels per frame, at full resolution."""

        def __init__(self):
            super().__init__()
            self.cnn0 = nn.Conv2d(3, 16, 3, 2, 1)
            self.cnn1 = nn.Conv2d(16, 16, 3, 1, 1)
            self.cnn2 = nn.Conv2d(16, 16, 3, 1, 1)
            self.cnn3 = nn.ConvTranspose2d(16, 4, 4, 2, 1)
            self.relu = nn.LeakyReLU(0.2)

        def forward(self, x):
            x = self.relu(self.cnn0(x))
            x = self.relu(self.cnn1(x))
            x = self.relu(self.cnn2(x))
            return self.cnn3(x)

    class ResConv(nn.Module):
        def __init__(self, c):
            super().__init__()
            self.conv = nn.Conv2d(c, c, 3, 1, 1)
            self.beta = nn.Parameter(torch.ones((1, c, 1, 1)))
            self.relu = nn.LeakyReLU(0.2)

        def forward(self, x):
            return self.relu(self.conv(x) * self.beta + x)

    class IFBlock(nn.Module):
        """One refinement step at 1/scale resolution: a flow update (4
        channels), a mask (1) and features for the next block (8)."""

        def __init__(self, in_planes, c):
            super().__init__()
            self.conv0 = nn.Sequential(conv(in_planes, c // 2, 3, 2, 1), conv(c // 2, c, 3, 2, 1))
            self.convblock = nn.Sequential(*[ResConv(c) for _ in range(8)])
            self.lastconv = nn.Sequential(nn.ConvTranspose2d(c, 4 * 13, 4, 2, 1), nn.PixelShuffle(2))

        def forward(self, x, flow, scale):
            x = F.interpolate(x, scale_factor=1.0 / scale, mode="bilinear", align_corners=False)
            if flow is not None:
                flow = F.interpolate(flow, scale_factor=1.0 / scale, mode="bilinear", align_corners=False) * (1.0 / scale)
                x = torch.cat((x, flow), 1)
            tmp = self.lastconv(self.convblock(self.conv0(x)))
            tmp = F.interpolate(tmp, scale_factor=scale, mode="bilinear", align_corners=False)
            return tmp[:, :4] * scale, tmp[:, 4:5], tmp[:, 5:]

    class IFNet(nn.Module):
        #: block i works at 1 / (SCALES[i] / scale) of the frame, and its
        #: first two convolutions and last two upsamplings are 4x more
        SCALES = (16, 8, 4, 2, 1)

        def __init__(self):
            super().__init__()
            self.block0 = IFBlock(7 + 8, c=192)
            self.block1 = IFBlock(8 + 4 + 8 + 8, c=128)
            self.block2 = IFBlock(8 + 4 + 8 + 8, c=96)
            self.block3 = IFBlock(8 + 4 + 8 + 8, c=64)
            self.block4 = IFBlock(8 + 4 + 8 + 8, c=32)
            self.encode = Head()
            self._grids = {}

        def _warp(self, image, flow):
            """``image`` sampled at each pixel's position plus ``flow``."""
            h, w = flow.shape[2], flow.shape[3]
            if (h, w) not in self._grids:
                xs = _np.broadcast_to(_np.linspace(-1.0, 1.0, w, dtype=_np.float32)[None, :], (h, w))
                ys = _np.broadcast_to(_np.linspace(-1.0, 1.0, h, dtype=_np.float32)[:, None], (h, w))
                base = torch.from_numpy(_np.ascontiguousarray(_np.stack([xs, ys])[None]))
                per_pixel = _np.array([2.0 / (w - 1.0), 2.0 / (h - 1.0)], _np.float32).reshape(1, 2, 1, 1)
                self._grids[(h, w)] = (base, torch.from_numpy(per_pixel))
            base, per_pixel = self._grids[(h, w)]
            grid = (base + flow * per_pixel).permute(0, 2, 3, 1)
            return F.grid_sample(image, grid, mode="bilinear", padding_mode="border", align_corners=True)

        def forward(self, img0, img1, timestep=0.5, scale=1.0):
            """The frame at ``timestep`` between ``img0`` and ``img1``, both
            (N, 3, H, W) in [0, 1] with H and W multiples of ``64 / scale``.
            ``scale`` below 1 estimates the flow at that fraction of the
            resolution (0.5 is usual for 4K, and faster at any size)."""
            n, _, h, w = img0.shape
            step = int(round(64 / scale))
            if h % step or w % step:
                raise ValueError(f"frame size {w}x{h} must be a multiple of {step} at scale {scale}")
            t = torch.full((n, 1, h, w), float(timestep))
            f0, f1 = self.encode(img0), self.encode(img1)
            blocks = (self.block0, self.block1, self.block2, self.block3, self.block4)
            flow = mask = feat = None
            warped0, warped1 = img0, img1
            for block, s in zip(blocks, self.SCALES):
                if flow is None:
                    flow, mask, feat = block(torch.cat((img0, img1, f0, f1, t), 1), None, s / scale)
                else:
                    wf0, wf1 = self._warp(f0, flow[:, :2]), self._warp(f1, flow[:, 2:4])
                    x = torch.cat((warped0, warped1, wf0, wf1, t, mask, feat), 1)
                    delta, mask, feat = block(x, flow, s / scale)
                    flow = flow + delta
                warped0, warped1 = self._warp(img0, flow[:, :2]), self._warp(img1, flow[:, 2:4])
            mask = torch.sigmoid(mask)
            return warped0 * mask + warped1 * (1 - mask)

    return IFNet


def default_weights() -> _Path:
    """Where :func:`load` looks when given no path: ``$GRILLY_RIFE_WEIGHTS``,
    else ``rife/rife-v4.26.safetensors`` under ``$GRILLY_CACHE`` or
    ``~/.cache/grilly``."""
    env = _os.environ.get("GRILLY_RIFE_WEIGHTS")
    if env:
        return _Path(env)
    cache = _os.environ.get("GRILLY_CACHE")
    root = _Path(cache) if cache else _Path.home() / ".cache" / "grilly"
    return root / "rife" / "rife-v4.26.safetensors"


class Rife:
    """A loaded RIFE network. Call it with two frames.

    With ``fused=True`` (the default) the network runs through kernels
    that fold its elementwise work into the convolutions and into three
    passes per block (see crates/grilly-video/src/rife.rs). The frame is
    the plain network's, bit for bit; it only arrives sooner.
    ``fused=False`` runs ``define``'s network as written.

    The padded copy and encoder features of the two most recent frames are
    kept, so a stream pays for each frame once, not once per pair.
    """

    #: flow scales the network's size arithmetic is exact for
    SCALES = (0.25, 0.5, 1.0, 2.0, 4.0)

    def __init__(self, net, *, scale: float = 1.0, fused: bool = True):
        self.net, self.fused = net, bool(fused)
        self.scale = self._check_scale(scale)
        self._frames: dict = {}       # id(frame) -> (frame, version, step, padded, features)
        self._bases: dict = {}        # (h, w) -> (base_x, base_y, ppx, ppy)

    @classmethod
    def _check_scale(cls, scale) -> float:
        scale = float(scale)
        if scale not in cls.SCALES:
            raise ValueError(f"scale must be one of {cls.SCALES}, got {scale}")
        return scale

    def __call__(self, a, b, t: float = 0.5, *, scale: float | None = None):
        """The frame at time ``t`` between ``a`` (0) and ``b`` (1): (3, H, W)
        or (N, 3, H, W) float32 in [0, 1], any size. Frames are padded to
        the network's size multiple and the result cropped back."""
        import grilly as g

        scale = self.scale if scale is None else self._check_scale(scale)
        step = int(round(64 / scale))
        with g.no_grad():
            pa, single, (h, w) = self._prepared(a, "a", step)
            pb, single_b, size_b = self._prepared(b, "b", step)
            if single != single_b or size_b != (h, w) or tuple(pa[0].shape) != tuple(pb[0].shape):
                raise ValueError("frames differ in shape")
            if self.fused:
                out = self._fused(pa, pb, float(t), scale, h, w)
            else:
                out = self.net(pa[0], pb[0], t, scale)
                if tuple(out.shape[2:]) != (h, w):
                    out = out[:, :, :h, :w]
        return out[0] if single else out

    # -- per-frame work, kept for the next pair --------------------------

    def _prepared(self, frame, what: str, step: int):
        """((padded frame, its encoder features or None), was it unbatched,
        (height, width)) for ``frame``, from the cache when it has been
        seen."""
        import grilly as g

        version = getattr(frame, "_version", None)
        hit = self._frames.get(id(frame))
        if hit is not None and hit[0] is frame and hit[1] == version and hit[2] == step:
            return hit[3], hit[4], hit[5]
        x = g.video._frames(frame, what)
        single = x.dim() == 3
        if single:
            x = x.unsqueeze(0)
        h, w = x.shape[2], x.shape[3]
        ph, pw = -h % step, -w % step
        if ph or pw:
            x = _pad(x, ph, pw)
        prepared = (x, self._encode(x) if self.fused else None)
        while len(self._frames) >= 2:
            self._frames.pop(next(iter(self._frames)))
        self._frames[id(frame)] = (frame, version, step, prepared, single, (h, w))
        return prepared, single, (h, w)

    def _conv(self, x, conv, *, beta=None, residual=None, slope=0.2):
        """``conv`` with what follows it folded in (``_C.conv2d_fused``)."""
        from grilly import Tensor, _C

        return Tensor._wrap(_C.conv2d_fused(
            x._t, conv.weight._t, conv.bias._t, list(conv.stride), list(conv.padding), list(conv.dilation),
            conv.groups, None if beta is None else beta._t, None if residual is None else residual._t, slope))

    def _encode(self, x):
        from grilly.nn import functional as F

        e = self.net.encode
        x = self._conv(self._conv(self._conv(x, e.cnn0), e.cnn1), e.cnn2)
        return F.conv_transpose2d(x, e.cnn3.weight, e.cnn3.bias, 2, 1)

    def _base(self, h: int, w: int):
        import grilly as g

        if (h, w) not in self._bases:
            per_pixel = _np.array([2.0 / (w - 1.0), 2.0 / (h - 1.0)], _np.float32)
            self._bases = {(h, w): (g.from_numpy(_np.linspace(-1.0, 1.0, w, dtype=_np.float32)),
                                    g.from_numpy(_np.linspace(-1.0, 1.0, h, dtype=_np.float32)),
                                    float(per_pixel[0]), float(per_pixel[1]))}
        return self._bases[(h, w)]

    def _fused(self, pa, pb, t: float, scale: float, out_h: int, out_w: int):
        import math

        from grilly import Tensor, _C
        from grilly.nn import functional as F

        (img0, f0), (img1, f1) = pa, pb
        n, _, h, w = img0.shape
        base_x, base_y, ppx, ppy = self._base(h, w)
        src = _C.RifeSources(img0._t, img1._t, f0._t, f1._t, base_x._t, base_y._t, ppx, ppy)
        net, state = self.net, None
        for block, s in zip((net.block0, net.block1, net.block2, net.block3, net.block4), net.SCALES):
            s = s / scale
            hs, ws = math.floor(h * (1.0 / s)), math.floor(w * (1.0 / s))
            x = Tensor._wrap(_C.video_rife_assemble(src, state, hs, ws, s, t))
            for layer in block.conv0:
                x = self._conv(x, layer[0])
            for res in block.convblock:
                x = self._conv(x, res.conv, beta=res.beta, residual=x)
            last = block.lastconv[0]
            raw = F.conv_transpose2d(x, last.weight, last.bias, 2, 1)
            state = _C.video_rife_update(raw._t, state, h, w, s)
        return Tensor._wrap(_C.video_rife_blend(src, state, out_h, out_w))


def _pad(x, ph: int, pw: int):
    """Zeros below and to the right, as the reference implementation pads."""
    import grilly as g

    n, c, h, w = x.shape
    if ph:
        x = g.cat((x, g.zeros(n, c, ph, w)), 2)
    if pw:
        x = g.cat((x, g.zeros(n, c, h + ph, pw)), 3)
    return x


def load(weights=None, *, scale: float = 1.0, fused: bool = True) -> Rife:
    """Load RIFE v4.26 from a safetensors file (default:
    :func:`default_weights`). ``scale`` is the model's default flow scale:
    0.5 estimates the flow at half resolution, which is faster and the
    usual choice from 1080p up. ``fused`` is :class:`Rife`'s."""
    import grilly as g
    from grilly.infer.safetensors import load_file

    path = _Path(weights) if weights is not None else default_weights()
    if not path.is_file():
        raise FileNotFoundError(
            f"RIFE weights not found at {path}. Convert the authors' checkpoint once with "
            "tools/convert_rife.py (see docs/video.md), or pass the path of a converted file.")
    state = {k: v for k, v in load_file(str(path)).items() if not k.startswith(_TRAINING_ONLY)}
    net = define(g)()
    net.load_state_dict(state, strict=True)
    net.eval()
    for p in net.parameters():
        p.requires_grad_(False)
    return Rife(net, scale=scale, fused=fused)
