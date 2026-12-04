# Decode options

A decode step is many small launches over the same shapes, step after step. These
options make that faster. Each one is off by default, and off it changes nothing.
They were found with `grilly.profiler` (docs/profile.md), reading a 450M recurrent
model's step on an RX 6750 XT.

## 1. `linear`'s kernel by rows and shape: `grilly._C.gemv_by_shape(True)`

`linear` has two kernels. `g2-gemv` gives one workgroup to each output feature and
reads the weight once for every row. `g2-linear` tiles 16x16. By default the switch
is on rows alone: gemv for at most `grilly._C.gemv_rows()` rows (2), measured for one
decode row. Three things are left on the table:

- **A short input** (a LoRA's B, whose input is its rank) is worse on gemv at every
  row count, one row included. Below 512 inputs, most of a workgroup's 64 threads
  have nothing to sum: (1024, 16) runs at 0.36x of the tiled kernel's speed.
- **A short output** (a LoRA's A, 16 outputs) is worse on the tiled kernel past 2 rows.
  Its grid is a single workgroup.
- **A vocabulary head** is still faster on gemv at 4 rows.

With `gemv_by_shape(True)`, `kernels.rs::gemv_fits` decides:

| inputs | outputs | gemv up to |
|---|---|---|
| fewer than 512 | any | never |
| 512 or more | fewer than 512 | 8 rows |
| 512 or more | 65,536 or more | 4 rows |
| 512 or more | the rest | 2 rows (as by default) |

The last row is not what a benchmark suggests. In isolation, gemv beats the tiled
kernel at 4 rows for every weight of the model it was measured on, even with the
weights out of the card's cache. Inside that model's decode step the same launches ran
2-3x slower than in isolation, and slower than the tiled kernel, so the step got slower.
The cause is not known. The rule follows the step: on a 450M recurrent model's step
(rows 1 and 4) the card's time went from 21.0 to 19.3 ms and from 34.9 to 30.3 ms.

What changes is which kernel sums. Both stay within a dot product's error of float64
(`tests/python/test_gemv_by_shape.py`), but they sum in different orders, so the last
bits of a result can differ from the default rule's. A model that must give the same
tokens checks them itself.

`gemv_rows(n)` sets the row-only switch (0 to 8, the shader's `MAX_M`). It is for
measuring; the by-shape rule ignores it.

## 2. The one-token step replayed: `generate(..., graph_steps=True)`

A decode step is the host recording its commands, then the card running them, one after
the other. On a 450M model with a LoRA on every projection, the host recorded 1,810
commands a step, about 11 ms of a 32 ms step, while the card waited for them.

`graph_steps=True` records the model's one-token step on its second call
(`grilly.graphed`, docs/capture.md) and replays it every token after. The drawn ids are
copied into the buffer the capture read. Sampling, logits processors and the read-back
of the ids stay outside the recording and run as before.

Replay was chosen over a submit that does not wait. Both would hide the host's time.
Replay was already in grilly and is bit-exact (docs/capture.md), and it cuts the host's
cost itself: about 2 us a command replayed against about 6 us recorded from Python. A
submit that does not wait would need several batches in flight, each with its own
descriptor pools, staging and deferred releases, in the shim, where reclaiming one of
those too early once returned garbage (v1 `49a1a89`).

**What a model needs:** `supports_graph_steps = True`, and `make_cache(batch, max_length,
graph=True)` giving a cache whose one-token step decides nothing on the host.
CubbyForCausalLM keeps its position on the device as well, as a float32 counter. From it
come the ring slot (`pos % window`, exact for integral operands), the rotary row (an
`index_select` of the row `narrow` took) and the context mean's divisor. The rotary
tables are grown once to `max_length`. So the logits are bit-identical to the eager
step's, and greedy and seeded sampled tokens are identical
(`tests/python/test_cubby_graph.py`).

**Refused:** memory layers (their aging is decided on the host) and padded or compacting
batches.

On the 450M's talk seat (64 sampled tokens; the CPU shared with another job, so the eager
arm is the slower for it): 1 row 39.1 to 24.6 ms a step; 4 rows 53.1 to 37.4 ms; with
the kernel option of section 1 as well, 23.9 and 32.3 ms.

## 3. A LoRA layer in two launches: `grilly.infer.lora.fused_lora(True)`

An unfused `LoRALinear` is five launches: the base product, A, B, the scale and the
add. With `fused_lora(True)`, outside autograd, it is two: `u = A(x)`, then
`linear_lora(x, W, b, u, B, scale)`. That second launch runs the kernel `linear` would
take for the base (`g2-gemv-lora` or `g2-linear-lora`), with the low-rank dot, its scale
and the add in the epilogue. The op is generic: any linear layer plus a low-rank term
whose input is given.

**Summation order.** The epilogue sums the rank-r dot serially from zero with fma, as the
tiled kernel sums a K of 16 or less. It then multiplies by the scale and adds, with
`precise` so the compiler does not contract the two into one fma. So it rounds as the
unfused layer does, and it is bit-identical to that layer wherever the layer's `B(u)`
runs the tiled kernel. Under `gemv_by_shape` it always does, because a short input never
takes gemv (`tests/python/test_lora_fused.py`, both base kernels, with and without a
bias). By rows alone, a 1-row `B(u)` takes gemv, whose tree sums in another order. The
results then agree within a dot product's error of float64, not bit for bit.

Merging the adapter into the base weight would make it one launch. It is not done here:
it changes the model's numbers.

On the 450M's talk seat (64 tokens, a median of 5 decodes, one prompt; the CPU shared):

| step, ms | off | kernel (1) | replay (2) | fused (3) | all |
|---|---|---|---|---|---|
| 1 row | 37.5 | 36.9 | 23.4 | 30.9 | 21.0 |
| 4 rows | 53.4 | 47.8 | 36.8 | 44.4 | 30.2 |

Greedy and seeded sampled tokens were the same as off in every arm.

