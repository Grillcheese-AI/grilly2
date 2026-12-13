"""``grilly.video.decode(path, backend="vulkan")``: H.264 on the GPU's video
decode engine, against ffmpeg and OpenCV.

Clips are made with the ``ffmpeg`` on PATH (libx264); a test is skipped,
saying so, without ffmpeg, without OpenCV where it is the reference, or on
a device with no H.264 decode queue.

- **Planes: exact.** H.264 decoding is integer arithmetic, so every luma
  and chroma sample equals ffmpeg's yuv420p output, in the same order.
- **RGB against OpenCV: mean within 1.0 and max within 4 levels (of 255).**
  OpenCV converts with swscale (BT.601, limited range, chroma repeated at
  the same size), the same formula as g2-yuv420-to-rgb in float32; the two
  differ only by swscale's fixed-point rounding. The clip is told BT.601,
  since OpenCV uses it whatever the frame's size. The measured mean and max
  are printed.
- **Refusals name the reason** (MPEG-4 Part 2, H.265, MKV).
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pytest

from grilly import video

DIR = Path(tempfile.gettempdir()) / "grilly-h264-tests"


def make(name: str, size: str, frames: int, args: list[str], ext: str = "mp4") -> Path:
    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg not on PATH")
    DIR.mkdir(exist_ok=True)
    out = DIR / f"py_{name}.{ext}"
    src = f"testsrc2=size={size}:rate=30,noise=alls=12:allf=t"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", src, "-frames:v", str(frames),
                    "-pix_fmt", "yuv420p", *args, str(out)], check=True)
    return out


def hardware(path: Path, **kwargs) -> video.HardwareDecoder:
    try:
        return video.HardwareDecoder(path, **kwargs)
    except RuntimeError as e:
        if "no H.264 video decode queue" in str(e):
            pytest.skip(str(e))
        raise


def ffmpeg_yuv(path: Path, w: int, h: int) -> list[np.ndarray]:
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"],
                         check=True, capture_output=True).stdout
    n = w * h * 3 // 2
    assert len(raw) % n == 0
    return [np.frombuffer(raw[i:i + n], np.uint8) for i in range(0, len(raw), n)]


@pytest.mark.parametrize("name,size,args", [
    ("main_b", "640x360", ["-c:v", "libx264", "-profile:v", "main", "-bf", "2"]),
    ("high_1080", "1920x1080", ["-c:v", "libx264", "-profile:v", "high", "-g", "8"]),
])
def test_planes_equal_ffmpeg(name, size, args):
    clip = make(name, size, 24, args)
    dec = hardware(clip)
    w, h = dec.size
    want = ffmpeg_yuv(clip, w, h)
    got = 0
    for y, uv, seconds, index in dec.planes():
        ref = want[index]
        assert np.array_equal(y.reshape(-1), ref[:w * h]), f"frame {index}: luma"
        u, v = ref[w * h:w * h * 5 // 4], ref[w * h * 5 // 4:]
        assert np.array_equal(uv.reshape(-1)[0::2], u) and np.array_equal(uv.reshape(-1)[1::2], v), \
            f"frame {index}: chroma"
        assert abs(seconds - index / 30) < 1e-6
        got += 1
    assert got == len(want) == dec.frames


def test_rgb_against_opencv():
    cv2 = pytest.importorskip("cv2")
    clip = make("cv", "640x360", 30, ["-c:v", "libx264", "-bf", "2"])
    cap = cv2.VideoCapture(str(clip))
    ours = list(video.decode(clip, backend="vulkan", matrix="bt601"))
    worst_mean, worst_max, n = 0.0, 0, 0
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        ref = bgr[:, :, ::-1].astype(np.int32)                          # (H, W, RGB)
        mine = np.rint(ours[n].numpy().transpose(1, 2, 0) * 255).astype(np.int32)
        d = np.abs(mine - ref)
        worst_mean, worst_max = max(worst_mean, float(d.mean())), max(worst_max, int(d.max()))
        n += 1
    print(f"RGB against OpenCV over {n} frames: worst mean {worst_mean:.3f}, worst max {worst_max}")
    assert n == len(ours) == 30
    assert worst_mean <= 1.0 and worst_max <= 4


@pytest.mark.parametrize("matrix,kr,kb", [("bt601", 0.299, 0.114), ("bt709", 0.2126, 0.0722)])
def test_rgb_is_the_formula(matrix, kr, kb):
    """The card's RGB from its own planes is the exact limited-range formula (float64, chroma repeated over its 2x2
    block): within one level after rounding, and almost every sample equal. (OpenCV's swscale sits about one level
    below this formula, so the OpenCV test above is the looser of the two.)"""
    clip = make("formula", "640x360", 10, ["-c:v", "libx264", "-bf", "2"])
    d = hardware(clip, matrix=matrix, full_range=False)
    rgb = [t.numpy() for t, _, _ in d]
    planes = list(hardware(clip).planes())
    kg = 1 - kr - kb
    worst, equal = 0.0, []
    for x, (y, uv, _, _) in zip(rgb, planes):
        u = np.repeat(np.repeat(uv[:, 0::2], 2, 0), 2, 1).astype(np.float64) - 128.0
        v = np.repeat(np.repeat(uv[:, 1::2], 2, 0), 2, 1).astype(np.float64) - 128.0
        yy, cb, cr = (y.astype(np.float64) - 16.0) * 255 / 219, u * 255 / 224, v * 255 / 224
        want = np.stack([yy + 2 * (1 - kr) * cr, yy - 2 * kb * (1 - kb) / kg * cb - 2 * kr * (1 - kr) / kg * cr,
                         yy + 2 * (1 - kb) * cb]) / 255
        worst = max(worst, float(np.abs(np.clip(want, 0, 1) - np.clip(x, 0, 1)).max()) * 255)
        equal.append(float((np.rint(np.clip(want, 0, 1) * 255) == np.rint(np.clip(x, 0, 1) * 255)).mean()))
    print(f"{matrix}: largest difference {worst:.4f} levels, samples equal after rounding {min(equal):.5f}")
    assert len(rgb) == len(planes) == 10
    assert worst < 0.01 and min(equal) > 0.999


def test_colour_from_the_stream():
    clip = make("tagged", "320x240", 4, ["-c:v", "libx264", "-colorspace", "bt709", "-color_primaries", "bt709",
                                         "-color_trc", "bt709", "-color_range", "pc"])
    assert hardware(clip).colour == ("bt709", True)
    assert hardware(make("untagged", "320x240", 4, ["-c:v", "libx264"])).colour == ("bt601", False)


@pytest.mark.parametrize("name,args,ext,reason", [
    ("mpeg4", ["-c:v", "mpeg4"], "mp4", "MPEG-4 Part 2"),
    ("hevc", ["-c:v", "libx265", "-tag:v", "hvc1"], "mp4", "H.265"),
    ("mkv", ["-c:v", "libx264"], "mkv", "Matroska"),
])
def test_refused_by_name(name, args, ext, reason):
    try:
        clip = make(name, "320x240", 4, args, ext)
    except subprocess.CalledProcessError:
        pytest.skip(f"this ffmpeg cannot write {name}")
    with pytest.raises(RuntimeError, match=reason):
        video.HardwareDecoder(clip)


def test_backend_names_are_checked():
    with pytest.raises(ValueError, match="backend"):
        next(video.decode("x.mp4", backend="cuda"))
