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
