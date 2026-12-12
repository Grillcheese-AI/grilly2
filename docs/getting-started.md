# Getting started

grilly is the torch API on Vulkan. If you have written torch code, you
already know how to use it: the names, argument order and semantics are
torch's. This guide goes from installing to training a model and generating
text, and ends with the places grilly differs from torch.

Every Python block here is run by `tests/python/test_docs.py`, in order, so
the examples stay correct.

## 1. Install

```sh
pip install grilly2
```

You need Python 3.10 or newer on Windows or Linux (x86-64), and a GPU driver
with Vulkan 1.2, which every current AMD, Intel and NVIDIA driver provides.
No CUDA, ROCm, Vulkan SDK or compiler is needed to use grilly.

The distribution is called `grilly2` and the import is `grilly`. If grilly v1
(the `grilly` distribution) is installed, `pip uninstall grilly` first: both
install a `grilly` package, and pip lets one overwrite the other without a
word.

Check the install:

```sh
grilly-doctor
```

It prints the interpreter, the install, the GPU it found, and the result of
running a kernel, and ends with `grilly is working on this machine.` If it
reports a problem, paste its whole output into an issue.

Optional extras:

| extra | adds | for |
|---|---|---|
| `grilly2[huggingface]` | `tokenizers`, `safetensors`, `jinja2` | `grilly.huggingface`: `AutoTokenizer`, `from_pretrained`, chat templates |
| `grilly2[video]` | `av` (PyAV) | `grilly.video.decode` / `encode` |

## 2. Hello world

```python
import grilly as torch

x = torch.tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
y = (x @ x.T).relu().sum()      # runs on the GPU
y.backward()

print(y.item())                 # 52.0
print(x.grad)                   # tensor([[8.0000, 12.0000],
                                #         [8.0000, 12.0000]])
```

`import grilly as torch` is the intended style: code written against torch
then reads, and mostly runs, unchanged.

## 3. Tensors

```python
import numpy as np
import grilly as torch

a = torch.arange(6).reshape(2, 3)          # int64, like torch
b = torch.zeros(2, 3)                      # float32
c = torch.randn(2, 3, requires_grad=True)

print(a.dtype, b.dtype, a.device)          # grilly.int64 grilly.float32 vulkan:0
print(a[0, 1:], (a * 2).sum(dim=1))        # tensor([1, 2]) tensor([ 6, 24])

host = np.ones((2, 3), np.float32)
d = torch.from_numpy(host)                 # a copy on the GPU (see below)
print(d.numpy().sum(), d.tolist())         # back to the host
```

What to know:

- **dtypes:** `float32`, `int64`, `int32` and `bool` exist. Others
  (`float16`, `bfloat16`, `float64`, `int8`, ...) are defined, so code that
  names them imports, but making a tensor of one raises
  `NotImplementedError`.
- **One device.** Every tensor lives on the Vulkan GPU, `vulkan:0`. `"cpu"`
  is accepted anywhere a device is, as an alias for it, so the common
  `"cuda" if torch.cuda.is_available() else "cpu"` puts work on the GPU.
  `torch.cuda.is_available()` is `False`, and `"cuda"` raises.
- **`from_numpy` copies.** In torch the tensor shares the array's memory;
  here the data has to cross to the GPU, so later writes to the array are
  not seen by the tensor.
- **`.numpy()`, `.item()`, `.tolist()`** read back from the GPU, and wait
  for any queued work. Inside a loop they are the expensive part.

## 4. Autograd

```python
import grilly as torch

w = torch.ones(3, requires_grad=True)
loss = (w * w).sum()
loss.backward()
print(w.grad)                              # tensor([2.0000, 2.0000, 2.0000])

with torch.no_grad():                      # no graph is recorded inside
    w.sub_(0.1 * w.grad)                   # an in-place update
print(w, w.is_leaf)                        # tensor([0.8000, 0.8000, 0.8000], requires_grad=True) True
```

`no_grad`, `enable_grad`, `set_grad_enabled`, `detach` and `requires_grad_`
behave as in torch. So does gradient checkpointing,
`torch.utils.checkpoint.checkpoint`, in its non-reentrant form: pass
`use_reentrant=False`.

Update parameters in place with the methods (`w.sub_(...)`,
`w.add_(...)`, `w.mul_(...)`). `w -= ...` is not in place in grilly yet: it
makes a new tensor and leaves `w` naming one that no longer requires grad.

## 5. Train a model

A complete training run, as it would be written for torch. Two interleaved
spirals, an MLP, cross-entropy and Adam:

```python
import numpy as np
import grilly as torch
import grilly.nn as nn
import grilly.nn.functional as F

torch.manual_seed(0)
rng = np.random.default_rng(0)

n = 512
t = rng.uniform(0.25, 3 * np.pi, n)
labels = rng.integers(0, 2, n)
angle = t + np.pi * labels
points = np.stack([t * np.cos(angle), t * np.sin(angle)], axis=1) / (3 * np.pi)

x = torch.from_numpy(points.astype(np.float32))
y = torch.from_numpy(labels.astype(np.int64))

model = nn.Sequential(nn.Linear(2, 64), nn.GELU(),
                      nn.Linear(64, 64), nn.GELU(),
                      nn.Linear(64, 2))
optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)

for step in range(300):
    optimizer.zero_grad()
    loss = F.cross_entropy(model(x), y)
    loss.backward()
    optimizer.step()

with torch.no_grad():
    accuracy = (model(x).argmax(dim=1) == y).float().mean().item()
print(f"loss {loss.item():.4f}, accuracy {accuracy:.1%}")   # accuracy 100.0%
```

Your own modules subclass `nn.Module` exactly as in torch:

```python
class MLP(nn.Module):
    def __init__(self, d_in, d_hidden, d_out):
        super().__init__()
        self.fc1 = nn.Linear(d_in, d_hidden)
        self.fc2 = nn.Linear(d_hidden, d_out)

    def forward(self, x):
        return self.fc2(F.relu(self.fc1(x)))

net = MLP(4, 8, 3)
print(net(torch.randn(5, 4)).shape)        # grilly.Size([5, 3])
```

The modules, losses and optimizers that exist are listed in
[api.md](api.md). There is no `DataLoader` and no learning-rate scheduler
yet: batch with tensor slicing, and set `optimizer.param_groups[0]["lr"]`
yourself.

## 6. Save and load weights

`torch.save` and `torch.load` are not implemented. A `state_dict` is a dict
of tensors, so save it through numpy:

```python
np.savez("mlp.npz", **{k: v.detach().numpy() for k, v in net.state_dict().items()})

restored = MLP(4, 8, 3)
restored.load_state_dict({k: torch.from_numpy(v) for k, v in np.load("mlp.npz").items()})
probe = torch.randn(2, 4)
print(torch.equal(net(probe), restored(probe)))   # True
```

Checkpoints in the safetensors format load with
`grilly.infer.safetensors.load_file`, which has `safetensors.torch`'s API.

## 7. Run existing torch code

Three ways, from least to most automatic:

1. **Change the import.** `import grilly as torch`, and
   `import grilly.nn as nn` where the code imports `torch.nn`.
2. **Alias the module.** `import grilly.torch_alias` before anything imports
   torch makes every later `import torch`, `import torch.nn.functional`, and
   so on resolve to grilly, with no edits to the code itself:

   ```python
   import grilly.torch_alias                 # first, before torch is imported

   import torch
   import torch.nn.functional as F

   print(torch.__name__)                     # grilly
   print(F.softmax(torch.randn(2, 4), dim=-1).sum(dim=-1))
   ```

3. **Run a test suite on grilly.** The alias is also a pytest plugin:

   ```sh
   python -m pytest -p grilly.torch_alias
   ```

What grilly does not have fails loudly: a missing module fails to import, a
missing function raises `AttributeError`, an unsupported argument raises
`NotImplementedError`. Nothing silently falls back to something different.

To see in advance how much of a codebase's torch usage grilly covers, run
`tools/torch_surface.py` from a grilly checkout:

```sh
python tools/torch_surface.py path/to/project --grilly
```

It lists every torch symbol the project uses, marks each one `ok` or `--`,
and ends with a count such as `93 distinct torch symbols; 70 resolve in
grilly`.

## 8. Generate text

With the `huggingface` extra, transformers' own code runs with the imports
changed. The first run downloads the model (about 1 GB):

<!-- not run: downloads a model; examples/generate_text.py is run when the model is cached -->
```python
from grilly.huggingface import AutoModelForCausalLM, AutoTokenizer   # transformers' API
from grilly.infer.quantization import Int8WeightOnlyConfig           # torchao's API

model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct",
                                             quantization_config=Int8WeightOnlyConfig())
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
ids = tokenizer.apply_chat_template([{"role": "user", "content": "Why is the sky blue?"}],
                                    add_generation_prompt=True, return_tensors="pt")
out = model.generate(ids, max_new_tokens=64, do_sample=True, temperature=0.7, top_p=0.8)
print(tokenizer.decode(out[0, ids.shape[1]:].tolist()))
```

`generate()` takes Hugging Face's arguments: `max_new_tokens`, `do_sample`,
`temperature`, `top_k`, `top_p`, `repetition_penalty`, `eos_token_id`, a
`streamer`, `logits_processor`. Sampling runs on the GPU; only the chosen
token ids come back to the host. Beam search is not implemented.

Hugging Face is not required. `grilly.huggingface` is a thin adapter over
`grilly.infer`, which loads safetensors, quantizes and generates on its own;
[examples/generate_without_huggingface.py](../examples/generate_without_huggingface.py)
does the same run without importing the adapter. The architectures that
load today are the Llama family (Llama, Qwen2, Qwen3) and LFM2;
[huggingface.md](huggingface.md) has the details.

## 9. Make a decode step faster

A decode step issues the same GPU commands every token, and in Python the
cost of deciding what to launch can exceed the GPU time. `grilly.graphed`
records a step once and replays it:

```python
import grilly

cell = grilly.nn.Linear(256, 256)

@grilly.graphed                      # records on the second call with a shape
def step(x, h):
    return grilly.tanh(cell(x) + cell(h))

with grilly.no_grad():
    h = grilly.zeros(1, 256)
    for _ in range(50):
        h = step(grilly.randn(1, 256), h)   # every later call replays
print(h.shape)
```

A replay is bit-for-bit the eager result. A step must not read values back
to the host (`.item()`, `int(t)`, `if t > 0`) and its outputs are reused
between calls; [capture.md](capture.md) has the rules and the measurements.

## 10. How grilly differs from torch

| | torch | grilly |
|---|---|---|
| devices | CPU, CUDA, MPS, ... | one Vulkan GPU; `"cpu"` is an alias for it |
| dtypes | all | `float32`, `int64`, `int32`, `bool` |
| `from_numpy` | shares memory | copies to the GPU |
| random numbers | torch's streams | seeded and reproducible within grilly, but not torch's values |
| `torch.save` / `load` | yes | not yet: go through numpy, or load safetensors |
| `DataLoader`, `lr_scheduler` | yes | not yet |
| `torch.compile` | inductor | grilly's own capture and fusion, forward only ([fusion.md](fusion.md)) |
| missing features | — | raise `NotImplementedError` or `AttributeError`, never a silent difference |

## 11. Troubleshooting

- **`ImportError` on `import grilly`.** Run `grilly-doctor`. The two usual
  causes are grilly v1 installed alongside (fix: `pip uninstall -y grilly
  grilly2 && pip install grilly2`) and a missing Vulkan loader (fix: install
  or update the GPU driver; on Linux also `libvulkan1` or `vulkan-loader`).
- **The wrong GPU.** grilly prefers a discrete GPU. `VK_GPU_INDEX=1` picks
  another device by index; `GRILLY_VERBOSE=1` prints the devices it saw.
- **No GPU at all** (a server, CI). A software Vulkan driver works:
  install Mesa's lavapipe and set `ALLOW_CPU_VULKAN=1`. It is correct and
  slow.
- **A hang or `VK_ERROR_DEVICE_LOST`.** Windows resets the GPU when one
  dispatch runs longer than about 2 s. `GRILLY_LAUNCH_BLOCKING=1` waits after
  every kernel, like `CUDA_LAUNCH_BLOCKING`, so the error points at the op
  that caused it. Please report it with the doctor's output.
- **`NotImplementedError`.** The feature is not in grilly yet; the message
  names it. [api.md](api.md) lists what exists.
