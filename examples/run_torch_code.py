"""Run code that says `import torch`, unchanged, on grilly.

    python examples/run_torch_code.py

`import grilly.torch_alias` makes every later `import torch` (and
`import torch.nn`, `torch.nn.functional`, ...) resolve to grilly. Import it
before anything imports torch. For a test suite, the same thing is a pytest
plugin: `python -m pytest -p grilly.torch_alias`.
"""

import grilly.torch_alias  # noqa: F401  - must come first

import torch
import torch.nn as nn
import torch.nn.functional as F

# The usual device selection. grilly reports no CUDA, and treats "cpu" as an
# alias for its Vulkan device, so this line puts the work on the GPU.
device = "cuda" if torch.cuda.is_available() else "cpu"

layer = nn.Linear(16, 4).to(device)
probs = F.softmax(layer(torch.randn(2, 16, device=device)), dim=-1)

print(torch.__name__)           # grilly
print(probs.device)             # vulkan:0
print(probs.sum(dim=-1))        # tensor([1.0000, 1.0000], grad_fn=<SumBackward1>)
