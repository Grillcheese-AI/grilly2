"""Vector symbolic architectures: bind, bundle and query on the GPU.

    python examples/vsa_bind.py

`grilly.vsa` holds sparse block codes (IBM NVSA): each code is `k` blocks
of `l` positions with one position hot per block. Binding is per-block
circular convolution and is exactly invertible. torch has no names for
these, so they live in their own module rather than in the torch API.
"""

import grilly
from grilly import vsa

k, l = 80, 128
grilly.manual_seed(0)

# a record {colour: red, shape: square} as one vector
colour, shape = vsa.random_discrete(k, l), vsa.random_discrete(k, l)
red, square = vsa.random_discrete(k, l), vsa.random_discrete(k, l)
record = vsa.bundle(grilly.stack([vsa.bind(colour, red), vsa.bind(shape, square)]))

# ask the record for its colour, and clean up against the known fillers
fillers = grilly.stack([red, square])
answer = vsa.unbind(record, colour)
scores = vsa.similarity_batch(answer, fillers)
print("similarity to red, square:", scores.tolist())
assert scores.argmax().item() == 0

# with nothing bundled, unbinding recovers the filler exactly
assert vsa.similarity(vsa.unbind(vsa.bind(colour, red), colour), red) == 1.0
