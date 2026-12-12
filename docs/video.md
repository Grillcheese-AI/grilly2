# Video

`grilly.video` puts video frames on the GPU for models written against the
torch API: super-resolution, denoising and frame generation. It is a domain
module, outside the core, like `grilly.vsa`.

The longer goal is to run such a model on what a player shows, in real
time, on a consumer AMD card under Windows. That is a pipeline in four
stages, in this order:

| stage | what | status |
|---|---|---|
| 1 | frames on the GPU: 4:2:0 YUV to and from RGB tensors, a frame ring, file decode and encode | **done** |
| 2 | frame generation: an in-between frame from two neighbours | **motion-compensated done**; learned planned ([below](#stage-2-frame-generation)) |
| 3 | the D3D11 → Vulkan bridge: a player's frames into grilly without a CPU copy | planned |
| 4 | capture from players: hooks in a player or browser process | last, and not in this repository |

## Stage 1: frames on the GPU

```python
from grilly import video

ring = video.FrameRing(2)
for rgb in video.decode("clip.mp4"):          # (3, H, W) float32 in [0, 1]
    ring.push(rgb)
    ...
y, uv = video.rgb_to_nv12(rgb)                # numpy planes for an encoder
video.encode(frames, "out.mp4", fps=60)       # frames: any iterable of RGB tensors
```

| function | from | to |
|---|---|---|
| `nv12_to_rgb(y, uv)`, `p010_to_rgb(y, uv)`, `yuv420_to_rgb(..., format=)` | numpy planes | (3, H, W) tensor |
| `rgb_to_nv12(rgb)`, `rgb_to_p010(rgb)`, `rgb_to_yuv420(..., format=)` | (3, H, W) tensor | numpy planes |
| `FrameRing(n)` | frames | the last `n`, oldest first; `stack()` gives (n, 3, H, W) |
| `decode(path)`, `encode(frames, path, fps=)` | a file | frames, and back (needs `pip install grilly2[video]`) |

These are the conventions, and the decisions behind them:

- **Planes.** Planes are those of a hardware decoder. Luma is (H, W).
  Chroma is (H/2, W): each row holds W/2 interleaved (U, V) pairs. NV12 is
  uint8. P010 is uint16, with the 10 significant bits at the top. Width
  and height must be even.
- **Matrix and range.** `matrix` is `"bt601"`, `"bt709"` (the default) or
  `"bt2020"`. `full_range=False` is video's limited range: 16–235 for luma
  and 16–240 for chroma, at 8 bits. `decode` guesses the matrix from the
  frame height (BT.709 from 720 lines up), as players do for untagged
  files.
- **Chroma siting.** Chroma is taken nearest on the way in, from the 2×2
  block the pixel is in. It is the block's mean on the way out. That
  round-trips exactly, but it is not a resampling filter. A model that
  cares about chroma siting should take the planes as they come.
- **On the GPU.** Planes travel to the GPU as int32 words, grilly's 32-bit
  integer type. Kernels `g2-yuv420-to-rgb` and `g2-rgb-to-yuv420` do the
  conversion. The second runs one thread per output word, so no two
  threads write the same word.
- **Measured** (`tests/python/test_video.py`, against float64). YUV → RGB
  is within 0.10 of its 2e-6 bound. RGB → YUV codes match the reference
  exactly in every case tested.

**Not here yet: the ops real video models need.** Real-ESRGAN, RIFE, and
the like are made of `conv2d`, `pixel_shuffle`, `interpolate` and
`grid_sample`. grilly has none of them yet. They will be grilly's own Vulkan kernels, under
torch's names in grilly's torch-API layer (`grilly-torch`), not PyTorch. They
come before any learned video model can run.

## Stage 2: frame generation

The task is to make the frames between two decoded ones, turning 24 or
30 fps into 48 or 60 (or more), fast enough to keep up with playback.
Playback is not interactive, so the pipeline runs one frame behind: when
frame n arrives, it shows frame n − 1 and the frames between n − 1 and n.

```python
for out in video.generate(video.decode("clip.mp4"), factor=2):   # 30 fps in, 60 out
    ...
gen = video.FrameGenerator(2)            # or frame by frame, for a live source
shown = gen.push(frame)                  # [previous, generated]; [] for the first
mid = video.interpolate(a, b, 0.5)       # one frame, at any t in [0, 1]
vectors, cost = video.motion(a, b)       # the motion field itself
```

### Motion-compensated (done)

Kernels only, no model:

1. **Coarse search** (`g2-mc-search`, one-sided). It runs on half-resolution
   luma. Each 16-pixel block finds the whole-pixel motion m that best
   matches A at p with B at p + m, by SAD, within `radius` (default 24, or
   about ±48 px between frames).
2. **Fine search** (the same kernel, symmetric). This runs at full
   resolution, within ±2 of the coarse answer. It finds d such that A at
   p − d matches B at p + d. That is a vector for the in-between frame
   itself, so no output pixel is left without one. A half-resolution m is
   exactly a full-resolution d, which is why the coarse level searches
   one-sided: a symmetric search there would need half pixels whenever
   the motion is odd.
3. **Smoothing** (`g2-mc-smooth`). A 3×3 median over the field replaces
   blocks that matched noise.
4. **Warp** (`g2-mc-warp`). Vectors are bilinear between block centres.
   Each output pixel blends A at p − t·2d with B at p + (1 − t)·2d. Where
   the two disagree by more than `occlusion` (summed over RGB), the pixel
   is uncovered in one frame, and it takes the frame nearer in time.

Ties in the search go to the smaller motion, then the lower candidate, so
the field never depends on thread timing. The tests
(`tests/python/test_video_framegen.py`) move a band-limited texture by
known whole-pixel amounts, from 0 up to (−36, −44). Inside the frame, the
field must be exactly the true vector at zero cost, and the halfway frame
must equal the source moved by half, bit for bit. t = 0 and t = 1 must
return the inputs.

On the RX 6750 XT at 1080p, timed on the GPU with no read-back:

| | time per generated frame |
|---|---:|
| motion search, `radius` 12 to 24 | 2.7–10.4 ms |
| warp | 0.2 ms |
| reading the frame back to the host as float32 RGB | 18.4 ms |

The GPU work fits easily in the 33 ms that 30 → 60 fps allows. The
read-back does not belong in a real-time path: stage 3 keeps frames on the
GPU from the decoder to the screen. The run-to-run spread in the search is
the card's clock state; quote the range.

What it does badly is what block matching always does badly. Fast
non-rigid motion, motion blur, thin structures, and large occlusions show
as blocky or ghosted patches. Repeated texture (fences, grilles) can lock
onto the wrong period. Scene cuts produce one bad in-between frame. A
caller that knows about the cut can `push` a frame of a different size,
or simply skip generation, at the cut.

### Watching it

```sh
pip install grilly2[video]             # PyAV
python -m grilly.video clip.mp4                    # 2x, in an ffplay window
python -m grilly.video clip.mp4 --factor 4         # 4x
python -m grilly.video clip.mp4 --out clip60.mp4   # write H.264 instead
```

Playing needs `ffplay` (part of FFmpeg) on `PATH`. Frames go NV12 → RGB →
interpolated → NV12 on the GPU, and only the NV12 bytes (1.5 a pixel)
come back to the host, then through a pipe to ffplay. There is no audio.
On the RX 6750 XT, a 1080p30 clip produces 154 frames a second this way,
decoding included: 2.5 times what 60 fps playback needs. `--radius`,
`--block` and `--occlusion` set the same parameters as the API.

### Learned (next)

A RIFE-style network predicts optical flow and a fusion mask, and handles
exactly the cases above better. It also gives the next stage's
super-resolution its building blocks. It needs these ops, written as
grilly Vulkan kernels like every other grilly op, with forward, backward,
and tests against torch:

- `conv2d`, and `conv_transpose2d` for the decoder half;
- `grid_sample` (bilinear, border padding), for warping by a flow field;
- `interpolate` (bilinear, and nearest), and `pixel_shuffle`;
- `leaky_relu` and `prelu`, if they are not already covered by the
  elementwise kernels;
- a loader for the network's weights.

Once those exist, `video.interpolate(..., method="learned")` can sit
behind the same API, and the motion-compensated path stays as the fast
fallback.

## Stage 3: the D3D11 → Vulkan bridge

Windows players present through Direct3D 11. The decoder's frames are
D3D11 textures, NV12 or P010, and video processing and composition happen
in D3D11. To get those frames into grilly without a round trip through
host memory, the plan has five parts:

1. **Share from D3D11.** The D3D11 side creates a texture with
   `D3D11_RESOURCE_MISC_SHARED_NTHANDLE`, plus a shared `ID3D11Fence`. It
   exports both as NT handles (`IDXGIResource1::CreateSharedHandle`,
   `ID3D11Fence::CreateSharedHandle`).
2. **Import into Vulkan.** grilly-sys imports the texture through
   `VK_KHR_external_memory_win32` (`VK_EXTERNAL_MEMORY_HANDLE_TYPE_D3D11_TEXTURE_BIT`),
   with a dedicated allocation (`VkMemoryDedicatedAllocateInfo`). It
   imports the fence as a timeline semaphore through
   `VK_KHR_external_semaphore_win32`.
3. **Synchronise each frame.** Per frame, D3D11 copies the frame into the
   shared texture and signals n. grilly waits for n, runs, and signals
   n + 1. D3D11 waits for n + 1 on the GPU and reads the result back. The
   CPU never blocks on any of it.
4. **Match the adapter.** grilly must open the same adapter as the
   player. Vulkan reports it as `VkPhysicalDeviceIDProperties::deviceLUID`,
   DXGI as the adapter's LUID. On a machine with an integrated GPU and a
   discrete one, the import fails unless the two match.
5. **NV12 as an image.** An NV12 texture imports as
   `VK_FORMAT_G8_B8R8_2PLANE_420_UNORM`, a multi-planar image. Taking the
   frame after the video processor, as BGRA8 or RGB10A2, avoids that
   format at first, at the cost of scaling and colour conversion already
   having been applied.

This needs new pieces in grilly's GPU layer, all Windows-only. CI has no
D3D11, so this stage is tested on the development machine:

- **Interop extensions.** Today grilly creates its instance and device
  without the external-memory and external-semaphore extensions.
- **Images, not buffers.** grilly's kernels read storage buffers. An
  imported texture is a `VkImage` with optimal tiling, so it is not a
  tensor's memory. One GPU-side copy (`vkCmdCopyImageToBuffer`), or a
  kernel that reads the image and writes a tensor, is the realistic
  minimum. "Zero-copy" means no CPU copy, not none at all.
- **Semaphores on submit.** A batch has to wait on and signal an
  imported semaphore. `grilly.graphed` replays recorded commands, and
  its submit would carry them.

## Stage 4: capture from players

To capture from players, code has to run inside each player process,
hooking `IDXGISwapChain1::Present1` or `ID3D11VideoContext::VideoProcessorBlt`.
That code is not a tensor framework, and it does not belong in this
repository. These limits are known now:

- **AppInit_DLLs.** Windows disables AppInit_DLLs when Secure Boot is on.
- **Chromium browsers.** Chrome and Edge block unsigned DLLs injected into
  their processes. Their video also composes through DirectComposition
  overlays that `Present1` never sees.
- **Protected content.** DRM video (PlayReady hardware DRM, as Netflix
  uses) never reaches a surface a hook can read.

To experiment before any of that, run a player that cooperates. mpv
(`--vo=gpu-next`) exposes its video through user shaders, and a player can
also be fed from `grilly.video.decode`. Either is enough to tune a model
on real content.
