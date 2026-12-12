"""Play or write a video at a multiple of its frame rate.

    python -m grilly.video clip.mp4                 # 2x, shown in ffplay
    python -m grilly.video clip.mp4 --factor 4      # 4x
    python -m grilly.video clip.mp4 --out clip60.mp4

Frames are decoded by PyAV, converted to RGB, interpolated and converted
back to NV12 on the GPU. Only the NV12 planes come back to the host
(1.5 bytes a pixel), and ffplay shows them from a pipe. Audio is not
carried; this is for looking at the generated frames.
"""

from __future__ import annotations

import argparse
import fractions
import shutil
import subprocess
import sys
import time

import numpy as _np

from . import FrameGenerator, _av, nv12_to_rgb, rgb_to_nv12


def _source(path, stream: int):
    """Yield (y, uv, width, height, rate) for each decoded frame."""
    av = _av()
    with av.open(str(path)) as container:
        vs = container.streams.video[stream]
        vs.thread_type = "AUTO"
        rate = vs.average_rate or vs.guessed_rate or fractions.Fraction(30)
        for frame in container.decode(vs):
            w, h = frame.width & ~1, frame.height & ~1       # 4:2:0 needs even sizes
            planes = frame.to_ndarray(format="nv12")
            y = planes[:h, :w]
            uv = planes[frame.height: frame.height + h // 2, :w]
            yield _np.ascontiguousarray(y), _np.ascontiguousarray(uv), w, h, fractions.Fraction(rate)


class _Stats:
    def __init__(self, every: float = 2.0):
        self.every, self.start, self.mark, self.frames, self.shown = every, time.perf_counter(), 0.0, 0, 0

    def tick(self, out_frames: int) -> None:
        self.frames += out_frames
        now = time.perf_counter() - self.start
        if now - self.mark >= self.every:
            self.mark = now
            print(f"\r{self.frames} frames out, {self.frames / now:.1f} fps", end="", file=sys.stderr, flush=True)


def play(path, *, factor: int = 2, out=None, sink=None, method: str = "motion", model=None,
         block: int = 16, radius: int = 24, occlusion: float = 0.3, matrix: str | None = None,
         stream: int = 0, limit: int | None = None) -> int:
    """Interpolate ``path`` to ``factor`` times its frame rate.

    With ``out``, writes an H.264 file there. Otherwise each output frame's
    NV12 bytes go to ``sink(bytes, width, height, rate)``; :func:`main`
    passes an ffplay pipe. ``limit`` stops after that many input frames.
    Returns the number of frames produced.
    """
    gen = FrameGenerator(factor, method=method, model=model, block=block, radius=radius, occlusion=occlusion)
    av = _av() if out is not None else None
    container = ostream = None
    stats, count = _Stats(), 0

    def emit(frames, w, h, rate, m):
        nonlocal container, ostream, count
        for rgb in frames:
            y, uv = rgb_to_nv12(rgb, matrix=m)
            if out is not None:
                if container is None:
                    container = av.open(str(out), mode="w")
                    ostream = container.add_stream("libx264", rate=rate * factor)
                    ostream.width, ostream.height, ostream.pix_fmt = w, h, "yuv420p"
                vf = av.VideoFrame.from_ndarray(_np.concatenate([y, uv]), format="nv12")
                for packet in ostream.encode(vf):
                    container.mux(packet)
            else:
                sink(y.tobytes() + uv.tobytes(), w, h, rate * factor)
            count += 1
        stats.tick(len(frames))

    try:
        last = None
        for i, (y, uv, w, h, rate) in enumerate(_source(path, stream)):
            if limit is not None and i >= limit:
                break
            m = matrix or ("bt709" if h >= 720 else "bt601")
            last = (w, h, rate, m)
            emit(gen.push(nv12_to_rgb(y, uv, matrix=m)), w, h, rate, m)
        if last is not None:
            emit(gen.flush(), *last)
    finally:
        if container is not None:
            for packet in ostream.encode():
                container.mux(packet)
            container.close()
        if stats.frames:
            print(file=sys.stderr)
    return count


class _FFplay:
    """A sink that pipes raw NV12 frames into ffplay, started on the first frame."""

    def __init__(self, title: str):
        self.title, self.proc = title, None

    def __call__(self, data: bytes, w: int, h: int, rate) -> None:
        if self.proc is None:
            exe = shutil.which("ffplay")
            if exe is None:
                raise SystemExit("ffplay was not found on PATH; install FFmpeg, or use --out FILE")
            self.proc = subprocess.Popen(
                [exe, "-hide_banner", "-loglevel", "error", "-window_title", self.title,
                 "-f", "rawvideo", "-pixel_format", "nv12", "-video_size", f"{w}x{h}",
                 "-framerate", f"{rate.numerator}/{rate.denominator}", "-i", "-"],
                stdin=subprocess.PIPE)
        self.proc.stdin.write(data)

    def close(self) -> None:
        if self.proc is not None:
            try:
                self.proc.stdin.close()
            except OSError:
                pass
            self.proc.wait()


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m grilly.video",
                                description="Play or write a video at a multiple of its frame rate, "
                                            "with frames generated on the GPU.")
    p.add_argument("path", help="input video file")
    p.add_argument("--factor", type=int, default=2, help="frame-rate multiple (default 2)")
    p.add_argument("--out", help="write an H.264 file instead of playing")
    p.add_argument("--method", choices=["motion", "rife"], default="motion",
                   help="motion: block matching (default, fastest); rife: the learned network")
    p.add_argument("--weights", help="RIFE weights (safetensors); default: grilly's cache")
    p.add_argument("--scale", type=float, default=1.0,
                   help="RIFE flow scale: 0.5 estimates motion at half resolution, faster (default 1.0)")
    p.add_argument("--radius", type=int, default=24,
                   help="motion search radius in half-resolution pixels (default 24)")
    p.add_argument("--block", type=int, default=16, help="motion block size (default 16)")
    p.add_argument("--occlusion", type=float, default=0.3, help="occlusion threshold (default 0.3)")
    p.add_argument("--matrix", choices=["bt601", "bt709", "bt2020"],
                   help="YCbCr matrix (default: BT.709 for 720 lines or more, else BT.601)")
    p.add_argument("--limit", type=int, help="stop after this many input frames")
    a = p.parse_args(argv)

    model = None
    if a.method == "rife":
        from . import rife
        model = rife.load(a.weights, scale=a.scale)
    kwargs = dict(factor=a.factor, method=a.method, model=model, block=a.block, radius=a.radius,
                  occlusion=a.occlusion, matrix=a.matrix, limit=a.limit)
    if a.out:
        n = play(a.path, out=a.out, **kwargs)
        print(f"wrote {n} frames to {a.out}", file=sys.stderr)
        return 0
    sink = _FFplay(f"grilly x{a.factor}: {a.path}")
    try:
        play(a.path, sink=sink, **kwargs)
    except (BrokenPipeError, OSError) as e:
        if sink.proc is None or sink.proc.poll() is None:
            raise
        _ = e                                          # the window was closed
    finally:
        sink.close()
    return 0
