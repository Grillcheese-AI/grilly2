# Video

`grilly.video` puts video frames on the GPU for models written against the
torch API: super-resolution, denoising and frame generation. It is a domain
module, outside the core, like `grilly.vsa`.

The longer goal is to run such a model on what a player shows, in real
time, on a consumer AMD card under Windows. That is a pipeline in four
stages, in this order:

| stage | what | status |
|---|---|---|
| 1 | frames on the GPU: 4:2:0 YUV to and from RGB tensors, a frame ring, file decode and encode | **done**; H.264 decoded on the card itself ([below](#decoding-on-the-card)) |
| 2 | frame generation: an in-between frame from two neighbours | **done**: motion-compensated, and learned (RIFE) ([below](#stage-2-frame-generation)) |
| 3 | the D3D11 → Vulkan bridge: a window's frames into grilly without a CPU copy | **done** for BGRA8 textures (`grilly_core::SharedTexture`), used by `grilly-live`; NV12/P010 decoder textures not yet |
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
| `decode(path, backend="vulkan")`, `HardwareDecoder(path)` | an H.264 MP4 | frames decoded by the GPU's video engine, never on the host ([below](#decoding-on-the-card)) |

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

### Decoding on the card

```python
for rgb in video.decode("clip.mp4", backend="vulkan"):      # (3, H, W) float32, decoded by the GPU
    ...
d = video.HardwareDecoder("clip.mp4", every=5, first=4)      # every 5th frame from the 5th
for rgb, seconds, index in d:                                # with its presentation time and display index
    ...
```

The file goes to the GPU compressed. Its frames are decoded by the card's
video engine through Vulkan Video and become RGB tensors there. Only the
container and the stream's headers are read on the host. No FFmpeg,
PyAV or OpenCV is involved. Rust: `grilly_video::decode::H264Decoder`.

- **What it reads:** H.264 in MP4 (`avc1`/`avc3`, progressive ISO BMFF),
  Baseline, Main and High, 8-bit 4:2:0, progressive frames. It refuses,
  with the reason (`RuntimeError`), what it does not read:
  - MKV and WebM, fragmented MP4, and other codecs ("'mp4v' (MPEG-4 Part
    2)", "'hvc1' (H.265)");
  - High 10 and 4:2:2 (profile_idc 110, 122, 244);
  - interlaced or MBAFF pictures, FMO and data partitioning;
  - a size or level the card does not take;
  - a device with no H.264 decode queue.

  Nothing falls back silently.
- **The parts:**
  - `grilly_video::mp4`: sample sizes, offsets and times from `stbl`,
    with `avcC`'s parameter sets.
  - `grilly_video::h264`: emulation prevention, exp-Golomb, SPS, PPS and
    slice headers.
  - The decoded picture buffer on the host: picture order count types
    0, 1 and 2, gaps in frame_num, sliding-window and MMCO marking, and
    bumping into display order.
  - `gc_video.cpp`: the video session on the decode queue, a decode
    submit per picture, then a copy of its visible planes on the compute
    queue, chained by a timeline semaphore.
  - The NV12 planes go through `g2-yuv420-to-rgb`, as above.
- **Colour:** the stream's VUI (matrix and range), else BT.709 from 720
  lines up and BT.601 below, limited range. `matrix=` and `full_range=`
  override it.
- **The DPB on AMD:** the RX 6750 XT (driver 2.0.353) keeps decode output
  apart from the DPB (`DPB_AND_OUTPUT_DISTINCT`), so a picture is decoded
  into an output image and reconstructed into its DPB slot. The DPB is one
  image with a layer per slot. Its view covers every layer, with the slot
  in `baseArrayLayer`: the driver decodes into layer 0 of a one-layer
  view, whatever that view's base layer. One-layer views made the third
  frame of every clip wrong.
- **Tested** (`crates/grilly-video/tests/h264_order.rs`, `h264_decode.rs`,
  `tests/python/test_video_decode.py`): clips made with ffmpeg's libx264.
  - The coverage: Baseline/CAVLC, Main with B frames and cropping, High
    with B-pyramid and 4 references, `cqm=jvt` scaling matrices, and
    1080 lines with an IDR every 5 frames.
  - Display order equals ffprobe's.
  - Every luma and chroma sample equals ffmpeg's yuv420p output. The test
    is exact equality: H.264 decoding is integer arithmetic.
  - RGB is the exact BT.601/709 formula to the last bit (within 1 level
    after rounding).
  - Against OpenCV (swscale) the worst max is 3 levels. Its mean is about
    1 level, because swscale's fixed-point conversion sits up to one level
    below the formula; at luma 39, for instance, it gives 26 where the
    formula gives 26.8.
- **Measured** (RX 6750 XT, frames decoded and their planes copied out,
  nothing to the host; the CPU share is one core's):

  | clip | frames a second | CPU |
  |---|---|---|
  | 640x360 (Main) | 561 | 7% |
  | 1280x720 (High) | 372 | 4% |
  | 1920x1080 (High) | 273 | 1% |
  | 1080x1920 (High) | 230 | 4% |
  | 4096x1974 (High) | 91 | 1% |

  Each picture is decoded and copied, and the host waits for it before
  the next one. Keeping two or three in flight would raise these figures
  and is not done yet.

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
setting from 1080p up; on this card 1.0 also keeps up with 1080p at 30
fps, with little to spare.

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
| 1920×1080, fused | 17.6 ms | 27.0 ms |
| 1280×720, fused | 11.3 ms | 14.9 ms |

And through the player, decoding and conversion included, frames out per
second from a 30 fps clip (60 is real time):

| | RIFE, 1/2 scale | RIFE, full scale | motion compensation |
|---|---:|---:|---:|
| 1920×1080 | 83 | 60 | 164 |
| 1280×720 | 143 | 113 | 313 |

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

Half precision inside a tile was measured later, against the 3x3 patch
kernel (`g2-conv2d-3x3`: an input patch in shared memory, read by all
nine taps) that now runs RIFE's residual convolutions. The patch and the
weights went to shared memory as float16, the multiply-adds became
`f16vec4` FMAs over each chunk of 8 channels x 9 taps, and each chunk's
sum was added to a float32 accumulator. Two float32 changes were timed
beside it: the next chunk prefetched into registers during the current
one, and two output rows per invocation, so each weight read feeds
twice the multiply-adds. The eight residual convolutions of each block,
1920x1088 at full scale, in ms:

| block (channels at size) | float32 patch | half math | prefetch | two rows |
|---|---:|---:|---:|---:|
| 0 (192 at 30×17) | 1.60 | 1.57 | 1.58 | 1.60 |
| 1 (128 at 60×34) | 1.35 | 1.14 | 1.18 | 2.10 |
| 2 (96 at 120×68) | 1.99 | 2.43 | 2.58 | 2.51 |
| 3 (64 at 240×136) | 2.96 | 3.97 | 4.14 | 3.31 |
| 4 (32 at 480×272) | 2.74 | 3.90 | 4.25 | 3.03 |
| whole frame | 24.9 | 27.0 | 27.8 | 26.7 |

All three lose where the time is. The float32 kernel already runs the
two large blocks at 6.5 to 7 TFLOPS, about half this card's float32
peak, and each variant holds more registers per invocation, fewer
workgroups fit on a compute unit, and the large layers slow down. Half
math wins only on the small layers, where the GPU is under-filled
anyway. None is kept.

What does help the small layers is a smaller tile of the same kernel:
16 x 4 pixels by 16 channels (`g2-conv2d-3x3-small`), taken by any 3x3
layer the 32 x 8 x 32 tile would cover in fewer than 24 workgroups. On
such layers it beats both the wide tile and the tiled kernel by 20 to
30% (192 channels at 30×17: 1.35 ms for eight, against 1.65 tiled and
1.90 wide); from 30 workgroups up the wide tile wins. In RIFE that is
the coarsest block: 1.60 ms to 1.38, and a frame at 1080p, full scale,
from 24.9 ms to 24.5 (stage by stage, without the encoder). A tile of 8 x 4 pixels by 16 channels, and one
of 8 x 4 by 32, were slower than both.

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

Done for BGRA8, which is what Windows captures and displays.
`grilly_core::SharedTexture` is a Direct3D 11 texture imported into
grilly's Vulkan device: `Device::import_d3d11_texture` takes the NT
handle of a texture created with
`D3D11_RESOURCE_MISC_SHARED_NTHANDLE | D3D11_RESOURCE_MISC_SHARED_KEYEDMUTEX`,
and `read_into` / `write_from` record whole-image copies to and from an
int32 tensor (one word per pixel, which `bgra_to_rgb` reads).

How it is built, in grilly-sys:

- **Extensions.** The device enables `VK_KHR_external_memory_win32` and
  `VK_KHR_win32_keyed_mutex` where the driver offers them;
  `Device::d3d11_supported` says whether it did.
- **Import.** `vkGetPhysicalDeviceImageFormatProperties2` is asked first
  whether a BGRA8 optimal-tiling image can be imported from a
  `VK_EXTERNAL_MEMORY_HANDLE_TYPE_D3D11_TEXTURE_BIT` handle. The image is
  then bound to the imported memory as a dedicated allocation
  (`VkMemoryDedicatedAllocateInfo`), which a whole Direct3D texture
  requires. It is moved out of the undefined layout once, at import, to
  `VK_IMAGE_LAYOUT_GENERAL`, and stays there, so no later transition can
  discard what Direct3D wrote.
- **Images, not buffers.** Kernels read storage buffers, and an imported
  texture has optimal tiling, so each crossing is one GPU-side copy
  (`vkCmdCopyImageToBuffer` / `vkCmdCopyBufferToImage`). "Zero-copy"
  means no CPU copy, not none at all.
- **Synchronisation.** Each copy names the keyed-mutex keys this side
  acquires and releases with. A batch that touches shared textures
  carries `VkWin32KeyedMutexAcquireReleaseInfoKHR` on its submission: it
  takes the mutexes when submitted (waiting up to five seconds for
  Direct3D) and gives them back when it has run. That is simpler than a
  shared fence and timeline semaphore, and is all a copy in each
  direction needs.

Tested by a round trip (`cargo test -p grilly-live a_shared_texture`):
Direct3D writes a texture and Vulkan must read those bytes, Vulkan
writes it and Direct3D must read those, at an odd size; it is clean
under the Vulkan validation layer. What `grilly-live` gains by it is in
[live.md](live.md#what-it-costs).

Not done: decoder textures (NV12, P010) as images of their own, which
would let a player's video frames in before Direct3D's video processor
converts them; and matching the adapter by LUID on a machine with two
GPUs (grilly opens the first discrete one, Direct3D the default).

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
