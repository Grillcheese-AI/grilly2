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
| 2 | frame generation: an in-between frame from two neighbours | planned ([below](#stage-2-frame-generation)) |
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
`grid_sample`. grilly has none of them. Those are torch names, so they
belong in the torch layer, not in this module. They come before any
learned video model can run.

## Stage 2: frame generation

The task is to make the frame between two decoded ones, turning 24 or
30 fps into 48 or 60, fast enough to keep up with playback. Playback is not
interactive, so the pipeline can run one frame behind: it shows frame
t − 1, interpolates toward t, and the added latency is one frame.

There are two ways to do it:

- **Motion-compensated, no model.** Block matching estimates motion
  between the two frames, a vector-field smoothing pass cleans it up,
  and a bidirectional warp blends the two frames with an occlusion
  mask. These are kernels only: no learned weights, and none of the
  missing torch ops. This is how players and TVs have done it for years.
  It handles pans and steady motion well, and breaks up on fast,
  non-rigid motion.
- **Learned (RIFE-style).** A small network predicts flow and a fusion
  mask. The quality is better, and it is what AMD's and NVIDIA's frame
  generation build on. It needs `conv2d`, `interpolate` and `grid_sample`
  first, plus a weight loader for its checkpoint.

The motion-compensated path is the one that can be built now. The learned
path needs the torch ops listed above first.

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
