# Changelog

`grilly2` on PyPI, `import grilly` in code. Each version lists what changed since the one before it on PyPI.

## 0.2.0 — 2026-12-15

**New**

- `grilly.video`: decoder frames on the GPU (NV12, P010 to and from RGB), and real-time frame generation, both
  motion-compensated and learned with RIFE v4.26 (`grilly.video.rife`) (#7, #9).
- H.264 decoding on the card (Vulkan Video), with grilly's own MP4 reader and parser (#12).
- `conv2d`, `conv_transpose2d`, `interpolate` and `grid_sample`, the ops learned frame generation needs (#8).
- grilly-live: frame generation for any window, by capture and overlay (#10).
- `grilly.snn.GIFNode`: a GIF neuron run over a whole sequence in one dispatch (#13).
- A correctly rounded elementwise divide (#13).
- Docs: getting started, the API reference and examples, with a test that runs the examples (#11).

**Generation**

- One prompt, many samples: when every row of a batch is the same prompt with no padding, `generate` prefills
  that prompt once and copies its cache and logits to each row, so the prompt is not run once per row.
  - On by default: `GenerationConfig.share_prefill`. Set it to `False` to prefill every row.
  - It is skipped when any module holds per-row state. `LoRALinear.holds_rows` reports such state, for
    example an evolution-strategies population.
  - Seeded samples are the same either way. The logits match those of a per-row prefill to within float32
    rounding (tested against torch's float32 error).
  - On a 450M model with a 32-row sampled decode and prompts of 33 to 130 tokens, the prefill plus the first
    token went from 0.45–1.8 s to 0.09–0.12 s (an AMD RX 6750 XT).

## 0.1.0

The first release on PyPI.
