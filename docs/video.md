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
| 2 | frame generation: an in-between frame from two neighbours | **done**: motion-compensated, and learned (RIFE) ([below](#stage-2-frame-generation)) |
| 3 | the D3D11 → Vulkan bridge: a window's frames into grilly without a CPU copy | planned; `grilly-live` crosses through system memory meanwhile |
| 4 | any window, system-wide: capture it, generate, show an overlay | **done**: [`grilly-live`](live.md), by capture, not hooks |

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
python -m grilly.video clip.mp4 --method rife --scale 0.5   # the learned network (below)
```

Playing needs `ffplay` (part of FFmpeg) on `PATH`. Frames go NV12 → RGB →
interpolated → NV12 on the GPU, and only the NV12 bytes (1.5 a pixel)
come back to the host, then through a pipe to ffplay. There is no audio.
On the RX 6750 XT, a 1080p30 clip produces 154 frames a second this way,
decoding included: 2.5 times what 60 fps playback needs. `--radius`,
`--block` and `--occlusion` set the same parameters as the API.

### Learned: RIFE

`grilly.video.rife` is RIFE v4.26 (Huang et al., ECCV 2022;
[Practical-RIFE](https://github.com/hzwer/Practical-RIFE), MIT). It
predicts the two optical flows from the wanted moment to each neighbour
and a blend mask, coarse to fine over five blocks, then warps both frames
and blends them. It handles what block matching does badly: non-rigid
motion, blur, occlusion. Any `t` in (0, 1) comes from one pass.

```python
from grilly import video

rife = video.rife.load(scale=0.5)               # the converted weights
mid = rife(a, b)                                # (3, H, W), t = 0.5
frames = video.generate(video.decode("clip.mp4"), 2, method="rife", model=rife)
```

```sh
python -m grilly.video clip.mp4 --method rife --scale 0.5
```

**Weights.** They are not in this repository or the package.
`tools/fetch_rife.py` downloads them once into grilly's cache
(`~/.cache/grilly/rife/`, or `$GRILLY_CACHE`, or the file
`$GRILLY_RIFE_WEIGHTS` names):

```sh
pip install huggingface_hub
python tools/fetch_rife.py
```

By default it takes `rife_v4.26.safetensors` from the Hugging Face
repository `Comfy-Org/Frame-Interpolation` and checks its sha256: already
safetensors, so nothing is unpickled and torch is not needed. `--source
authors` takes the authors' own archive (`hzwer/RIFE`) instead, a torch
pickle, read with `torch.load(weights_only=True)`, which cannot run code
from the file. The two hold the same numbers bit for bit; they name the
network's blocks differently (`blocks.0.` and `block0.`), and grilly
reads both.

**`scale`** is the resolution the flow is estimated at, as a fraction of
the frame: 1.0, 0.5 or 0.25 (also 2.0 and 4.0 for small frames). The
warp and the blend are always at full resolution. 0.5 is the usual
setting from 1080p up, and what real time at 1080p needs on this card.

**How it runs.** `rife.define` is the network written once against the
torch API. That one source builds over grilly, where it runs, and over
torch, where the tests check it: with the same weights the two give the
same frame to 6e-6. Run as written, though, most of a frame goes to the
full-resolution elementwise work between blocks, so `Rife` by default
runs a fused path instead:

- each convolution applies the scale, residual add and `leaky_relu` that
  follow it in the same kernel (`conv2d_fused`);
- three kernels carry the state between blocks (`g2-rife-assemble`,
  `g2-rife-update`, `g2-rife-blend`). A resized pixel reads at most four
  full-resolution pixels, so the warped, concatenated 24-channel tensors
  the plain network forms are computed at just those and never built;
- the padded copy and encoder features of the two most recent frames are
  kept, so a stream encodes each frame once.

The fused path repeats the plain network's arithmetic step for step. Its
frame is the plain network's **bit for bit**, and the tests hold it to
that (`tests/python/test_video_rife.py`). `rife.load(fused=False)` runs
the network as written.

On the RX 6750 XT, per generated frame, frames arriving as a stream:

| | flow at 1/2 scale | flow at full scale |
|---|---:|---:|
| 1920×1080, as written | 85 ms | 146 ms |
| 1920×1080, fused | 21.1 ms | 35.7 ms |
| 1280×720, fused | 12.3 ms | 19.1 ms |

And through the player, decoding and conversion included, frames out per
second from a 30 fps clip (60 is real time):

| | RIFE, 1/2 scale | RIFE, full scale | motion compensation |
|---|---:|---:|---:|
| 1920×1080 | 72 | 47 | 164 |
| 1280×720 | 129 | 82 | 313 |

**Tried and not adopted: half precision.** The usual advice for this
card is a channel-packed FP16 convolution: four channels to an
`f16vec4`, a direct 3x3 loop, two pixels per invocation. That shader was
compiled as proposed and timed against the float32 tiled kernel on this
network's layers (RX 6750 XT, per layer):

| layer (3×3, C → C) | float32 tiled | FP16 packed, direct |
|---|---:|---:|
| 16 channels at 960×576 | 1.23 ms | 1.57 ms |
| 32 channels at 240×144 | 0.18 ms | 0.65 ms |
| 64 channels at 120×72 | 0.18 ms | 0.65 ms |
| 96 channels at 60×36 | 0.17 ms | 0.18 ms |
| 128 channels at 30×18 | 0.16 ms | 0.14 ms |
| 192 channels at 15×9 | 0.23 ms | 0.13 ms |
| 64 channels at 480×270 | 1.91 ms | 20.1 ms |

Half precision halves the bytes a direct convolution moves, but not how
often it moves them: every output still fetches its own inputs and
weights from VRAM, where a tile fetches each once and shares it. It
loses wherever the time is. It wins on the two smallest layers, where a
tile's chunks run one after another with most of the GPU idle; a kernel
of that shape for those layers is worth about a millisecond a frame.
Whether 16-bit *tiles* would beat 32-bit ones is not measured.

**Limits.**

- Inference only. Training RIFE needs `grid_sample`'s gradient with
  respect to its input (the network warps its own encoder features),
  which grilly does not have yet.
- `scale` must be a power of two from 0.25 to 4; the network's size
  arithmetic is exact only for those. Frames are padded with zeros to a
  multiple of `64 / scale` and cropped back, as the reference does (it
  pads to 128; 64 is what the network needs).
- A scene cut still produces one wrong in-between frame; skip generation
  at the cut.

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
   with a dedicated allocation (`VkMemoryDedicatedAllocateInfo`), after
   asking `vkGetPhysicalDeviceImageFormatProperties2` whether the format
   is importable from that handle type at all. It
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

## Stage 4: any window

[`grilly-live`](live.md) does this: it captures a window with Windows'
capture API, generates between the frames it captures, and shows the
result in a click-through overlay on top. It is a separate crate
(`crates/grilly-live`) over this module.

It captures rather than hooks. Running code inside each player, on
`IDXGISwapChain1::Present1` or `ID3D11VideoContext::VideoProcessorBlt`,
was the other way, and it does not survive contact with the programs
people actually watch video in:

- **AppInit_DLLs.** Windows disables AppInit_DLLs when Secure Boot is on.
- **Chromium browsers.** Chrome and Edge block unsigned DLLs injected into
  their processes. Their video also composes through DirectComposition
  overlays that `Present1` never sees.
- **Protected content.** DRM video (PlayReady hardware DRM, as Netflix
  uses) never reaches a surface a hook can read. It is black to capture
  too, and stays that way.

For tuning a model on real content, a player that cooperates is still the
simplest source: mpv
(`--vo=gpu-next`) exposes its video through user shaders, and a player can
also be fed from `grilly.video.decode`. Either is enough to tune a model
on real content.
