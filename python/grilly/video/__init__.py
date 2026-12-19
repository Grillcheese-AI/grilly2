"""``grilly.video``: video frames on the GPU.

Hardware video decoders emit 4:2:0 YUV, not RGB: a full-resolution luma
plane and a half-resolution plane of interleaved chroma. NV12 has 8-bit
samples; P010 has 10-bit samples stored in the top bits of 16. Image models
take planar RGB. This module converts between the two on the GPU, keeps a
ring of recent frames for models that look at several frames, and (with
PyAV installed) decodes and encodes files:

    from grilly import video

    for rgb in video.decode("clip.mp4"):        # (3, H, W) float32 in [0, 1]
        ...                                     # any model written against the torch API
    y, uv = video.rgb_to_nv12(rgb)              # numpy planes, ready for an encoder

Frames are (3, H, W) float32 tensors in [0, 1], torch's image layout.
Planes are numpy arrays: luma (H, W) and chroma (H/2, W), where each
chroma row is W/2 (U, V) pairs. Their dtype is uint8 for NV12 and uint16
for P010. Width and height must be even.

``matrix`` is the YCbCr matrix: ``"bt601"`` (SD), ``"bt709"`` (HD, the
default) or ``"bt2020"`` (UHD/HDR). ``full_range=False`` means video's
limited range (16-235 at 8 bits); ``True`` means full range (0-255).
Chroma is nearest on the way in and the 2x2 mean on the way out (see
docs/video.md).

A domain module, outside the torch API, like ``grilly.vsa``.
"""

from __future__ import annotations

import builtins as _builtins
from collections import deque as _deque

import numpy as _np

import grilly as _g
from .. import Tensor, _C, _require_tensor

__all__ = [
    "yuv420_to_rgb", "nv12_to_rgb", "p010_to_rgb",
    "rgb_to_yuv420", "rgb_to_nv12", "rgb_to_p010",
    "bgra_to_rgb", "rgb_to_bgra",
    "FrameRing", "HardwareDecoder", "decode", "encode",
    "motion", "interpolate", "FrameGenerator", "generate", "rife",
]

_SAMPLE = {"nv12": _np.uint8, "p010": _np.uint16}


def _words(plane: _np.ndarray, samples: int, fmt: str, what: str) -> Tensor:
    """A numpy plane as int32 words on the GPU, padded to a whole word."""
    plane = _np.ascontiguousarray(plane)
    if plane.dtype != _SAMPLE[fmt]:
        raise TypeError(f"{what}: {fmt} samples are {_np.dtype(_SAMPLE[fmt])}, got {plane.dtype}")
    if plane.size != samples:
        raise ValueError(f"{what}: expected {samples} samples for this frame size, got {plane.size}")
    raw = plane.reshape(-1).view(_np.uint8)
    pad = (-raw.size) % 4
    if pad:
        raw = _np.concatenate([raw, _np.zeros(pad, _np.uint8)])
    return _g.from_numpy(raw.view("<i4").copy())


def _plane(t: Tensor, shape: tuple, fmt: str) -> _np.ndarray:
    samples = shape[0] * shape[1]
    raw = t.numpy().astype("<i4", copy=False).view(_np.uint8)
    width = _np.dtype(_SAMPLE[fmt]).itemsize
    return raw[: samples * width].view(_SAMPLE[fmt]).reshape(shape).copy()


def _check_format(fmt: str) -> str:
    if fmt not in _SAMPLE:
        raise ValueError(f"format must be 'nv12' or 'p010', got {fmt!r}")
    return fmt


def yuv420_to_rgb(y: _np.ndarray, uv: _np.ndarray, *, format: str = "nv12",
                  matrix: str = "bt709", full_range: bool = False) -> Tensor:
    """A (3, H, W) RGB frame in [0, 1] from a luma plane ``y`` (H, W) and
    a chroma plane ``uv`` of H*W/2 samples."""
    fmt = _check_format(format)
    y = _np.asarray(y)
    if y.ndim != 2:
        raise ValueError(f"y: expected an (H, W) plane, got shape {y.shape}")
    h, w = y.shape
    if h % 2 or w % 2 or not h or not w:
        raise ValueError(f"4:2:0 frames need an even, non-zero width and height, got {w}x{h}")
    yt = _words(y, h * w, fmt, "y")
    ct = _words(_np.asarray(uv), h * w // 2, fmt, "uv")
    return Tensor._wrap(_C.yuv420_to_rgb(yt._t, ct._t, w, h, fmt, matrix, _builtins.bool(full_range)))


def nv12_to_rgb(y: _np.ndarray, uv: _np.ndarray, **kwargs) -> Tensor:
    """:func:`yuv420_to_rgb` for 8-bit NV12 planes."""
    return yuv420_to_rgb(y, uv, format="nv12", **kwargs)


def p010_to_rgb(y: _np.ndarray, uv: _np.ndarray, **kwargs) -> Tensor:
    """:func:`yuv420_to_rgb` for 10-bit P010 planes (uint16, data in the top 10 bits)."""
    return yuv420_to_rgb(y, uv, format="p010", **kwargs)


def rgb_to_yuv420(rgb: Tensor, *, format: str = "nv12", matrix: str = "bt709",
                  full_range: bool = False) -> tuple[_np.ndarray, _np.ndarray]:
    """The luma (H, W) and chroma (H/2, W) planes of a (3, H, W) RGB frame.
    Values outside [0, 1] are clamped to the code range."""
    fmt = _check_format(format)
    rgb = _require_tensor("rgb", rgb)
    if rgb.dim() != 3 or rgb.shape[0] != 3:
        raise ValueError(f"rgb: expected a (3, H, W) frame, got shape {tuple(rgb.shape)}")
    if rgb.dtype != _g.float32:
        rgb = rgb.float()
    h, w = rgb.shape[1], rgb.shape[2]
    yt, ct = _C.rgb_to_yuv420(rgb.detach().contiguous()._t, fmt, matrix, _builtins.bool(full_range))
    return _plane(Tensor._wrap(yt), (h, w), fmt), _plane(Tensor._wrap(ct), (h // 2, w), fmt)


def rgb_to_nv12(rgb: Tensor, **kwargs) -> tuple[_np.ndarray, _np.ndarray]:
    """:func:`rgb_to_yuv420` to 8-bit NV12 planes."""
    return rgb_to_yuv420(rgb, format="nv12", **kwargs)


def rgb_to_p010(rgb: Tensor, **kwargs) -> tuple[_np.ndarray, _np.ndarray]:
    """:func:`rgb_to_yuv420` to 10-bit P010 planes."""
    return rgb_to_yuv420(rgb, format="p010", **kwargs)


def bgra_to_rgb(image: _np.ndarray, *, pad_to: tuple[int, int] | None = None) -> Tensor:
    """A (3, H, W) RGB frame in [0, 1] from a screen frame: ``image`` is
    (H, W, 4) uint8 in BGRA order, as Windows captures windows and as most
    screen-grab libraries return them. ``pad_to=(height, width)`` makes the
    frame that size with the image in the top-left corner and zeros
    elsewhere (a network's size multiple)."""
    image = _np.ascontiguousarray(image)
    if image.dtype != _np.uint8 or image.ndim != 3 or image.shape[2] != 4:
        raise ValueError(f"image: expected (H, W, 4) uint8 in BGRA order, got {image.dtype} {image.shape}")
    h, w = image.shape[:2]
    oh, ow = (h, w) if pad_to is None else pad_to
    words = _g.from_numpy(image.view("<u4").reshape(h, w).view("<i4").copy())
    return Tensor._wrap(_C.video_bgra_to_rgb(words._t, w, h, w, int(ow), int(oh)))


def rgb_to_bgra(rgb: Tensor, *, size: tuple[int, int] | None = None) -> _np.ndarray:
    """A (3, H, W) RGB frame as an (H, W, 4) uint8 BGRA image, alpha 255.
    Values are clamped to [0, 1]. ``size=(height, width)`` takes only the
    top-left of the frame, undoing ``bgra_to_rgb(pad_to=...)``."""
    rgb = _frame(rgb, "rgb")
    h, w = (rgb.shape[1], rgb.shape[2]) if size is None else size
    words = Tensor._wrap(_C.video_rgb_to_bgra(rgb._t, int(w), int(h))).numpy()
    return words.astype("<i4", copy=False).view(_np.uint8).reshape(int(h), int(w), 4).copy()


class FrameRing:
    """The last ``capacity`` frames, oldest first, for models that read a
    window of frames (frame interpolation, temporal denoising).

        ring = FrameRing(3)
        for frame in video.decode(path):
            ring.push(frame)
            if ring.full:
                window = ring.stack()       # (3, 3, H, W): oldest .. newest

    Frames stay on the GPU; pushing past capacity drops the oldest.
    """

    def __init__(self, capacity: int):
        if capacity < 1:
            raise ValueError(f"capacity must be at least 1, got {capacity}")
        self._frames: _deque = _deque(maxlen=capacity)

    @property
    def capacity(self) -> int:
        return self._frames.maxlen

    @property
    def full(self) -> bool:
        return len(self._frames) == self._frames.maxlen

    def push(self, frame: Tensor) -> None:
        frame = _require_tensor("frame", frame)
        if self._frames and tuple(frame.shape) != tuple(self._frames[-1].shape):
            raise ValueError(f"frame shape {tuple(frame.shape)} differs from the ring's "
                             f"{tuple(self._frames[-1].shape)}; clear() it when the size changes")
        self._frames.append(frame)

    def clear(self) -> None:
        self._frames.clear()

    def __len__(self) -> int:
        return len(self._frames)

    def __getitem__(self, i: int) -> Tensor:
        return self._frames[i]          # -1 is the newest

    def __iter__(self):
        return iter(self._frames)

    def stack(self) -> Tensor:
        """The frames as one (n, *frame) tensor, oldest first."""
        if not self._frames:
            raise ValueError("the ring is empty")
        return _g.stack(list(self._frames))


def _av():
    try:
        import av
    except ImportError:  # pragma: no cover - depends on the environment
        raise ImportError("decode() and encode() need PyAV: pip install grilly2[video]") from None
    return av


class HardwareDecoder:
    """An H.264 MP4 file decoded by the GPU's video decode engine.

    Opening refuses, with the reason (``RuntimeError``), what this path does
    not read: another container or codec (MKV, WebM, MPEG-4 Part 2, H.265),
    a profile other than Baseline, Main or High, 4:2:2 or 10-bit, interlaced
    pictures, a size the card cannot take, or a device with no H.264 decode
    queue. The caller decides what to fall back to.

    ``matrix=None`` and ``full_range=None`` take the stream's own colour
    description (its VUI), else BT.709 from 720 lines up, BT.601 below, and
    limited range. ``every=n`` converts every n-th frame in display order
    from frame ``first`` (each one is still decoded: later frames refer to
    it); the indices given are display indices from 0.
    """

    def __init__(self, path, *, matrix: str | None = None, full_range: bool | None = None,
                 every: int = 1, first: int = 0):
        self._d = _C.VideoDecoder(str(path), matrix, full_range, int(every), int(first))

    @property
    def size(self) -> tuple[int, int]:
        """(width, height) of the frames shown."""
        return self._d.size

    @property
    def frames(self) -> int:
        return self._d.frames

    @property
    def fps(self) -> float:
        return self._d.fps

    @property
    def colour(self) -> tuple[str, bool]:
        """(matrix, full_range) the frames are converted with."""
        return self._d.colour

    def __iter__(self):
        """(rgb, seconds, index) for each frame converted, in display order."""
        while (f := self._d.next_frame()) is not None:
            rgb, seconds, index = f
            yield Tensor._wrap(rgb), seconds, index

    def planes(self):
        """(luma, chroma, seconds, index) as decoded: numpy NV12 planes
        (H, W) and (H/2, W) uint8, before any conversion."""
        w, h = self.size
        while (p := self._d.next_planes()) is not None:
            y, uv, seconds, index = p
            yield (_plane(Tensor._wrap(y), (h, w), "nv12"), _plane(Tensor._wrap(uv), (h // 2, w), "nv12"),
                   seconds, index)


def decode(path, *, matrix: str | None = None, full_range: bool | None = None, stream: int = 0,
           backend: str = "pyav"):
    """Yield the frames of a video file as (3, H, W) RGB tensors.

    ``backend="pyav"``: PyAV decodes on the host and converts to NV12 there,
    then the GPU converts to RGB. ``matrix=None`` picks BT.709 for frames
    720 lines or taller and BT.601 below, which is what most files without
    a tag mean; ``full_range=None`` means limited.

    ``backend="vulkan"``: the GPU's video decode engine decodes H.264 MP4
    files, and the frames never visit the host (``HardwareDecoder``, which
    also gives presentation times). A file it does not read raises
    ``RuntimeError`` with the reason; nothing falls back silently.
    """
    if backend == "vulkan":
        if stream != 0:
            raise ValueError("backend='vulkan' reads the first video track only")
        for rgb, _, _ in HardwareDecoder(path, matrix=matrix, full_range=full_range):
            yield rgb
        return
    if backend != "pyav":
        raise ValueError(f"backend must be 'pyav' or 'vulkan', got {backend!r}")
    full_range = bool(full_range)
    av = _av()
    with av.open(str(path)) as container:
        for frame in container.decode(video=stream):
            h = frame.height
            planes = frame.to_ndarray(format="nv12")           # (H * 3/2, W) uint8
            m = matrix or ("bt709" if h >= 720 else "bt601")
            yield nv12_to_rgb(planes[:h], planes[h:], matrix=m, full_range=full_range)


def encode(frames, path, *, fps: int = 30, codec: str = "libx264", matrix: str = "bt709",
           full_range: bool = False, options: dict | None = None) -> int:
    """Write (3, H, W) RGB frames to a video file; returns the frame count.

    Frames go to NV12 on the GPU, then to PyAV's encoder. The file is not
    tagged with ``matrix``, so pass the one players assume for its size
    (BT.709 for HD) unless the player is told otherwise.
    """
    av = _av()
    count = 0
    with av.open(str(path), mode="w") as container:
        out = None
        for frame in frames:
            y, uv = rgb_to_nv12(frame, matrix=matrix, full_range=full_range)
            if out is None:
                out = container.add_stream(codec, rate=fps, options=options or {})
                out.width, out.height, out.pix_fmt = y.shape[1], y.shape[0], "yuv420p"
            vf = av.VideoFrame.from_ndarray(_np.concatenate([y, uv]), format="nv12")
            for packet in out.encode(vf):
                container.mux(packet)
            count += 1
        if out is not None:
            for packet in out.encode():
                container.mux(packet)
    return count


# -- frame generation -------------------------------------------------------


def _frame(t, what: str) -> Tensor:
    t = _require_tensor(what, t)
    if t.dim() != 3 or t.shape[0] != 3:
        raise ValueError(f"{what}: expected a (3, H, W) frame, got shape {tuple(t.shape)}")
    return (t if t.dtype == _g.float32 else t.float()).detach().contiguous()


def _frames(t, what: str) -> Tensor:
    """A (3, H, W) frame or an (N, 3, H, W) batch of them, as float32."""
    t = _require_tensor(what, t)
    if t.dim() not in (3, 4) or t.shape[-3] != 3:
        raise ValueError(f"{what}: expected a (3, H, W) frame or an (N, 3, H, W) batch, got shape {tuple(t.shape)}")
    return (t if t.dtype == _g.float32 else t.float()).detach().contiguous()


def motion(a: Tensor, b: Tensor, *, block: int = 16, radius: int = 24) -> tuple[Tensor, Tensor]:
    """The motion between frames ``a`` and ``b``, by block matching.

    Returns ``(vectors, cost)``. ``vectors`` is (H/block, W/block, 2)
    int32 (x, y): each block's content sits at ``p - d`` in ``a`` and
    ``p + d`` in ``b``, so the motion from ``a`` to ``b`` is ``2 d``.
    ``cost`` is each block's mean absolute luma difference at that vector
    (0 is a perfect match; a high cost means the block found nothing).
    ``radius`` bounds the search, in half-resolution pixels: motion up to
    about ``2 * radius`` pixels each way between the frames is found.
    """
    v, c = _C.video_motion(_frame(a, "a")._t, _frame(b, "b")._t, int(block), int(radius))
    return Tensor._wrap(v), Tensor._wrap(c)


_METHODS = ("motion", "rife")
_rife_model = None


def _model(method: str, model):
    """The network for ``method="rife"``: ``model``, or the default weights,
    loaded once."""
    global _rife_model
    if method not in _METHODS:
        raise ValueError(f"method must be one of {_METHODS}, got {method!r}")
    if method == "motion":
        if model is not None:
            raise ValueError("model is only used with method='rife'")
        return None
    if model is None:
        if _rife_model is None:
            _rife_model = rife.load()
        model = _rife_model
    return model


def interpolate(a: Tensor, b: Tensor, t: float = 0.5, *, method: str = "motion", model=None,
                vectors: Tensor | None = None, block: int = 16, radius: int = 24,
                occlusion: float = 0.3) -> Tensor:
    """The frame at time ``t`` between ``a`` (0) and ``b`` (1).

    ``method="motion"`` (the default) is block matching. Both frames are
    warped along the motion (from :func:`motion`, or ``vectors`` if given)
    and blended. Where the warped frames disagree by more than
    ``occlusion`` (summed over RGB), the pixel is hidden in one of them and
    takes the frame nearer in time. Pass ``vectors`` to make several frames
    between one pair (``t`` = 1/3, 2/3) with one search.

    ``method="rife"`` is the learned network (:mod:`grilly.video.rife`):
    slower, and much better on anything block matching does badly. It uses
    ``model`` (from ``video.rife.load``) or the default weights.
    """
    model = _model(method, model)
    if model is not None:
        return model(a, b, t)
    a, b = _frame(a, "a"), _frame(b, "b")
    if vectors is None:
        vectors, _ = motion(a, b, block=block, radius=radius)
    return Tensor._wrap(_C.video_interpolate(a._t, b._t, _require_tensor("vectors", vectors)._t,
                                             float(t), int(block), float(occlusion)))


class FrameGenerator:
    """Multiplies a stream's frame rate by ``factor``, one frame behind.

        gen = FrameGenerator(2)                 # 30 fps in, 60 out
        for frame in video.decode(path):
            for out in gen.push(frame):         # nothing for the first frame
                show(out)
        for out in gen.flush():                 # the last frame
            show(out)

    Each pushed frame releases the previous one, followed by ``factor - 1``
    frames generated between it and the new one. The motion search runs
    once per pair. A frame of a different size starts over, as at a cut.
    ``method`` and ``model`` are :func:`interpolate`'s.
    """

    def __init__(self, factor: int = 2, *, method: str = "motion", model=None, block: int = 16,
                 radius: int = 24, occlusion: float = 0.3):
        if factor < 1:
            raise ValueError(f"factor must be at least 1, got {factor}")
        self.factor, self.block, self.radius, self.occlusion = factor, block, radius, occlusion
        self.method, self.model = method, _model(method, model)
        self._prev: Tensor | None = None

    def push(self, frame: Tensor) -> list[Tensor]:
        frame = _frame(frame, "frame")
        prev, self._prev = self._prev, frame
        if prev is None:
            return []
        if tuple(prev.shape) != tuple(frame.shape):
            return [prev]
        out = [prev]
        if self.factor > 1 and self.model is not None:
            out.extend(self.model(prev, frame, k / self.factor) for k in range(1, self.factor))
        elif self.factor > 1:
            vectors, _ = motion(prev, frame, block=self.block, radius=self.radius)
            for k in range(1, self.factor):
                out.append(interpolate(prev, frame, k / self.factor, vectors=vectors,
                                       block=self.block, occlusion=self.occlusion))
        return out

    def flush(self) -> list[Tensor]:
        prev, self._prev = self._prev, None
        return [] if prev is None else [prev]


def generate(frames, factor: int = 2, **kwargs):
    """Yield ``frames`` at ``factor`` times the rate (see :class:`FrameGenerator`)."""
    gen = FrameGenerator(factor, **kwargs)
    for frame in frames:
        yield from gen.push(frame)
    yield from gen.flush()


from . import rife  # noqa: E402  (after the helpers it uses)
