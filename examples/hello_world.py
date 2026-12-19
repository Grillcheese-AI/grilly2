"""Hello world: a tensor, an op on the GPU, and a gradient.

    python examples/hello_world.py

grilly has torch's names, argument order and semantics, so the usual way
in is to import it under torch's name.
"""

import grilly as torch

x = torch.tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
y = (x @ x.T).relu().sum()      # runs on the Vulkan device
y.backward()

print(x.device)                 # vulkan:0
print(y.item())                 # 52.0
print(x.grad)                   # tensor([[8.0000, 12.0000],
                                #         [8.0000, 12.0000]])
