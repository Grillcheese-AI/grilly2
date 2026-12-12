# grilly-live: frame generation for any window

`grilly-live` watches one window on a Windows desktop, generates the
frames between the ones that window shows, and displays the result on top
of it at a multiple of the frame rate. It works on any window: a video
player, a browser, a game in a window. Nothing is injected into the
program being watched.

```sh
cargo build --release -p grilly-live

grilly-live --follow                          # whatever window is in front, switching with it
grilly-live --title "YouTube"                 # the first window whose title contains this
grilly-live --foreground 5                    # whatever is in front in 5 seconds
grilly-live --title mpv --method rife --scale 0.5
```

Ctrl+Alt+G, Ctrl+C, or closing the watched window stops it.
`grilly-live --help` lists every option.

It is the Windows program on top of [`grilly.video`](video.md): the same
block matching and the same RIFE network, called from Rust, with no
Python involved. RIFE needs its weights fetched once
(`tools/fetch_rife.py`, see [video.md](video.md#learned-rife)).

## How it works

**Capture.** The window is captured with Windows' own capture API
(Windows.Graphics.Capture), the one screen recorders use. It hands over
each frame the window composes as a Direct3D 11 texture, with the time it
was composed. Because the watched program is not touched, this works
where hooks do not: browsers refuse injected code, and Secure Boot
disables the usual way of injecting it. It also means the capture API's
rules hold: **protected video is black**. A stream played with hardware
DRM (most paid streaming in a browser) is delivered to the screen on a
path capture cannot see, by design, and `grilly-live` does nothing about
that.

**Generation.** Each captured frame is converted to an RGB tensor on the
GPU and paired with the one before it. `--method motion` (the default)
is block matching: fast, and exact wherever nothing moves. `--method
rife` is the learned network, better on everything block matching does
badly. With `--factor 2` one frame is generated per pair; `--factor 3`
makes two.

**The overlay.** The result is shown in a borderless window placed
exactly over the watched one and kept on top of it. The overlay is
click-through: clicks, keys and the wheel all go to the window
underneath, which keeps running normally and never knows. The overlay is
shown only while the watched window is in front and frames are being
generated; otherwise it hides and the real window is what is seen.

**Pacing.** Nothing says what frame rate the content in a window has, so
it is estimated from when frames arrive. Frames reach a display on its
refresh ticks, so the gaps between them are uneven even for a steady
source: 24 fps on a 60 Hz display arrives 2 and 3 ticks apart, and one
player's 30 fps on a 75 Hz display was measured at 2, 2, 2, 4. The
estimate is therefore the **mean** gap over the last 16 arrivals; a
typical gap would be a rate the source never had. Output frames are then
spaced evenly at that interval divided by the factor, one behind the
other, however long each took to compute.

Even spacing needs some lead, since a pair that arrives soon after the
last one waits for its turn. But lead that no pair uses is only delay,
and an estimate a little high, or a burst of frames, leaves some that
nothing else removes. So the schedule keeps the smallest lead any pair
had in the last half second; while that is above zero, outputs come up
to a tenth of a spacing early until it is gone. On a 30 fps player at
1080p this took the first output of a pair from a median 46 ms after it
was ready to 17 ms with RIFE, and from 83 ms to 20 ms with block
matching, with no frame shown late.

- A gap of more than a quarter second, or several times the usual one,
  is a pause or a seek: nothing is generated across it.
- A source already changing as fast as the display can show twice over
  (60 fps on a 60 Hz display) is left alone, and the overlay hides.
- If generating takes more than 85% of the source's frame time for most
  of a second, it cannot keep up: frames would be skipped, shown late,
  and the GPU would never rest. `grilly-live` says so. With RIFE above
  `--scale 0.5` it halves the flow scale and carries on generating
  (scale 1 costs about half as much again as 0.5); otherwise it stops
  generating and shows the window as it is. Either way it goes back to
  the setting asked for when the window changes size, or after 30
  seconds, and measures it again. With `--keep-generating` it never
  stops: where nothing lower is left it says so once and carries on,
  and some frames come late or are dropped. That suits a GPU shared
  with other work for a while, where the overload passes.

**Following the window in front.** With `--follow` there is no fixed
window: whatever is in front is watched, and when another window comes
to the front and stays there for 0.3 s (Alt+Tab passes others on the
way) the capture moves to it. Frames of the old window still queued are
dropped, nothing about its frame rate carries over, and the overlay
hides until frames are being generated for the new one. The desktop and
the taskbar are never followed, and a closed window is not a reason to
stop.

**Protected video steps aside.** Protected video comes back black from
capture (see above), and shown in the overlay those black frames would
hide the real picture. So each captured frame is checked for how much of
it is black (a sample of one pixel in sixteen, on the GPU). When at
least 80% of it is black for three frames in a row, nothing is generated
and the overlay hides at once, so the window is seen as it is; three
frames with a picture bring it back. A black scene in ordinary video
does the same, and loses nothing: there is nothing to generate in it.

**Static content stays untouched.** A window is mostly text and
interface that is not moving. Block matching leaves it exactly as it is.
RIFE on its own would resample it by a fraction of a pixel and make it
shimmer against the source frames, so under `grilly-live` any pixel that
is identical in both frames, and that the network's own flow moves only
a little, is copied instead (`rife::Model::still`). How little depends
on the flow scale: the coarser the flow, the more motion the network
gives text that has none. Measured on page text beside a playing video,
1 pixel leaves static text alone at scale 1; at scale 0.5 it left 6% of
the static pixels warped, the strokes visibly broken in every generated
frame, and it takes 4. `grilly-live` uses 1 at scale 1, 4 at 0.5 and 8
at 0.25.

Scrolling text is a limit of the network rather than of this: at scale
0.5 a slow scroll comes out wavy (10% of the pixels of a 4-pixel scroll
off by more than 24 of 255), at scale 1 it is close to right (0.4%). Text
that changes, a clock or subtitles, is a blend of the old and the new.

Three threads do this: the main thread owns the overlay and follows the
watched window; a worker captures and generates; a presenter shows each
frame when it is due. The summary at the end says whether frames
crossed in shared textures or through system memory.

## What it costs

**Frames never visit system memory** where the driver can share
textures between Direct3D and Vulkan (`VK_KHR_external_memory_win32` and
`VK_KHR_win32_keyed_mutex`; AMD's driver has both). Every frame on its way
to the screen, captured or generated, lives in a texture both devices use
in place:

1. Direct3D copies the captured frame into a shared texture, on the GPU.
2. grilly copies it from there into a tensor, generates, and copies each
   generated frame into a shared texture of its own, on the GPU.
3. The presenter copies the shared texture into the overlay's swap
   chain, on the GPU.

The two devices take turns on each texture through its keyed mutex, so
neither reads a texture the other is still writing. The textures are
recycled; one is free when the presenter has shown it. Where the driver
cannot share, frames cross through system memory instead, as they did
before (`--via-memory` forces that, for comparing the two).

All of the work for one captured frame, on an RX 6750 XT with nothing
else using it, a 30 fps clip in a player window on a 75 Hz display. The
source's frame time is 33 ms:

| window | block matching | RIFE, flow at 1/2 scale | RIFE, full scale |
|---|---:|---:|---:|
| 962×572 | 2.1 ms | 10.3 ms | |
| 1282×752 | 3.3 ms | 13.2 ms | 20.8 ms |
| 1602×932 | 5.0 ms | 17.2 ms | |

Through system memory the same frames took 6.0 and 15.9 ms at 1282×752,
and 21.6 ms for RIFE at 1602×932: the crossings cost about 3 ms a frame
at that size. Every row holds real time, with at most 1 frame in 470
shown more than 5 ms late. **Another program using the GPU changes these
numbers a great deal**: measured while a second compute job was running
on the card, the 1282×752 row (through system memory) was 12.9 and 25.8
ms.

## Limits

- **Protected video cannot be generated.** It is black to capture, as
  above; `grilly-live` notices and leaves the window alone, so it plays
  normally at its own rate.
- **Picture runs behind sound.** A frame can only be generated once the
  next one has arrived, so the picture is about one source frame plus the
  generation time behind. Measured on a 30 fps player at 1080p, from the
  time a frame would have been on screen to the time it is shown: about
  50 ms with RIFE at `--scale 1`, 32 ms with block matching. The sound is
  not delayed to match.
- **The whole window is interpolated**, interface included. Static parts
  are untouched, but a scrolling page or an animated control gets
  in-between frames like the video does.
- **The output rate is a multiple of the source's, not the display's.**
  30 fps doubled is 60 fps, which a 60 Hz or 120 Hz display shows evenly
  and a 75 Hz display does not. Generating at the display's own rate
  (2.5 frames per source frame on 75 Hz) needs arbitrary in-between
  times per refresh; both generators can do that, the pacing does not
  yet.
- **Block matching garbles what it cannot match**: noise that changes
  every frame, for instance. RIFE does not.
- **Only while in front.** The overlay is topmost, so it hides whenever
  the watched window is not the foreground window (`--always-show`
  overrides that). `--follow` makes that the point: it watches whatever
  is in front.
- **One window, one display.** The watched window's display is assumed to
  be the primary one when reading the refresh rate.
- Windows 10 2004 or later. On Windows 10 the capture API draws a border
  around a captured window; Windows 11 lets it be turned off, and
  `grilly-live` does.

## Checking it works

`--mark` stamps a square in the top-left corner of every frame shown:
magenta on generated frames, green on source frames. If the corner
flickers between the two, the overlay is what is on screen and the
frames are alternating as they should. `--no-overlay` captures and
generates without showing anything, for measuring. The line printed each
second, and the summary at the end, give the source's rate, the rate
shown, and how many frames were late or dropped.

Setting `GRILLY_LIVE_TRACE=1` prints, for every captured frame, the time
since the last one; how long the read-back, the generation and the
hand-over took; how many frames were waiting to be shown; when the frame
was read relative to its capture timestamp (negative: the timestamp is
when the frame is composed for the display, a refresh or so ahead); and
how long after it was ready the pair's first output is due.

The Windows side has no automated test: CI has no desktop to capture.
The pacing, the overload rule and the generator pipeline are plain Rust
and are tested (`cargo test -p grilly-live`); the rest was checked by
hand as described here.
