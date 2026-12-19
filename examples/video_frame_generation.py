"""Double a video's frame rate with frames generated on the GPU.

    pip install "grilly2[video]"
    python examples/video_frame_generation.py

Writes a short 30 fps test clip, decodes it to (3, H, W) RGB tensors,
generates the in-between frames by motion compensation, and encodes the
60 fps result. For a real file: `python -m grilly.video clip.mp4 --out
clip_60fps.mp4`, or leave out `--out` to watch it (needs FFmpeg's ffplay).
"""

import numpy as np

import grilly
from grilly import video


def moving_square(n=60, h=256, w=256):
    """n frames of a white square crossing a black frame, left to right."""
    for i in range(n):
        frame = np.zeros((3, h, w), np.float32)
        frame[:, 96:160, 10 + 3 * i:74 + 3 * i] = 1.0
        yield grilly.from_numpy(frame)


print("wrote", video.encode(moving_square(), "clip_30fps.mp4", fps=30), "frames at 30 fps")

first = next(video.decode("clip_30fps.mp4"))
print("decoded frames are", tuple(first.shape), first.dtype)

frames_60 = video.generate(video.decode("clip_30fps.mp4"), factor=2)
print("wrote", video.encode(frames_60, "clip_60fps.mp4", fps=60), "frames at 60 fps")
