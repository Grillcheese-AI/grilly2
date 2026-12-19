"""Record a recurrent step's GPU commands once and replay them.

    python examples/graphed_step.py

`grilly.graphed` is the Vulkan analogue of CUDA graphs. A decode step runs
the same commands over the same buffers every token; replaying them skips
the Python that decides what to launch. The arithmetic is unchanged, so the
result is bit-for-bit the eager one. Rules for what a step may do are in
docs/capture.md: no reading values back to the host inside it, and its
outputs are reused (clone them to keep them past the next call).
"""

import grilly

grilly.manual_seed(0)
cell = grilly.nn.Linear(512, 512)


def step(x, h):
    return grilly.tanh(cell(x) + cell(h))


fast_step = grilly.graphed(step)   # records on the second call with a shape

inputs = [grilly.randn(1, 512) for _ in range(100)]
with grilly.no_grad():
    results = []
    for f in (step, fast_step):
        h = grilly.zeros(1, 512)
        for x in inputs:
            h = f(x, h)            # fast_step: every call after the second replays
        results.append(h.numpy())

print("graphed == eager, bit for bit:", (results[0] == results[1]).all())
assert (results[0] == results[1]).all()
