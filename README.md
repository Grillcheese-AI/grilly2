# grilly2

The torch API on Vulkan, for the GPUs torch will not train on — consumer AMD and
Intel cards, and Windows. Early work; `docs/boundary.md` covers how the core
talks to the GPU, and `docs/testing.md` how every op is checked.

The torch API on Vulkan, for the GPUs torch will not train on: consumer AMD
and Intel cards, and Windows.

grilly trains and runs models with torch's names, argument order and
semantics, on any GPU with a Vulkan 1.2 driver. No CUDA, no ROCm, nothing to
compile. It is early (alpha): what exists matches torch, and what does not
exist yet raises an error that says so rather than behaving differently.

```python
import grilly as torch

x = torch.tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
y = (x @ x.T).relu().sum()      # runs on the GPU
y.backward()

print(y.item())                 # 52.0
print(x.grad)                   # tensor([[8.0000, 12.0000],
                                #         [8.0000, 12.0000]])
```

It prints which interpreter, which install and which device, then runs a real
kernel. Paste all of it into a bug report. It never raises — a diagnostic that
crashes on a broken install has diagnosed nothing.

### On Google Colab

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Grillcheese-AI/grilly2/blob/main/notebooks/colab.ipynb)

Open the notebook with the badge, pick a T4 GPU runtime, and run all. It sets up
Vulkan on Colab's NVIDIA driver (which Colab mounts but does not register),
checks grilly against torch on CUDA, and generates text with an int8 model. To
try an unreleased branch, set `BUILD_FROM_SOURCE = True` and `GRILLY_REF` in its
first cell; the build took 1.2 minutes on a T4 runtime.

**On NVIDIA, 0.1.0 cannot run attention**: its flash-attention kernels need more
shared memory than NVIDIA's driver allows. The source is fixed, so build from
source until a newer release. `docs/colab.md` covers the settings, timings,
what is known not to work on NVIDIA yet, and how to debug a failure.

## Building from source

```sh
pip install grilly2
grilly-doctor
```

Python 3.10 or newer, on Windows or Linux (x86-64), with a current GPU
driver. `grilly-doctor` prints the interpreter, the install and the GPU,
runs a kernel, and ends with `grilly is working on this machine.` If it
reports a problem, paste its whole output into an issue. It never raises.

**The package is `grilly2`; the import is `grilly`.** `grilly` on PyPI is
v1, a different project, and both install a top-level `grilly` package: pip
lets one silently overwrite the other. If v1 is installed,
`pip uninstall grilly` first.

| variable | effect |
|---|---|
| `VMA_INCLUDE_DIR` | VulkanMemoryAllocator include directory; default is the submodule |
| `GRILLY_SHADER_DIR` | an extra SPIR-V directory, loaded after the kernels baked into the binary, so a kernel can be replaced without a rebuild |
| `GRILLY_PYTHON` | interpreter with torch and numpy, used by the op tests as the reference; default `python` |
| `GRILLY_VERBOSE` | set to 1 to print the device bring-up log |
| `GRILLY_LAUNCH_BLOCKING` | set to 1 to submit and wait after every kernel launch (as `CUDA_LAUNCH_BLOCKING`), for diagnosis |
| `ALLOW_CPU_VULKAN` | set to 1 to accept a software Vulkan device (Mesa lavapipe / llvmpipe) when no GPU is present; how CI runs the kernels |
| `VK_GPU_INDEX` | pick a Vulkan device by index, overriding the default (discrete first, then NVIDIA, then AMD) |

The GPU tests need a Vulkan 1.2 device. The op tests compare every op against
torch on CPU, so they also need torch installed for `GRILLY_PYTHON`.

CI (`.github/workflows/ci.yml`) has no GPU, so it builds both wheels and runs
both suites on lavapipe, a software Vulkan driver. That checks the numbers,
not the speed: timing, memory placement and the fence timeout still need real
hardware. The Colab notebook runs both suites on an NVIDIA GPU, with nothing
skipped (`docs/colab.md`). Releases (`release.yml`) build a Windows and a Linux
(`manylinux_2_34`) abi3 wheel and an sdist, and publish to PyPI on a `v*` tag.

## What it does

**Train.** Tensors, autograd, `nn`, `optim`, losses, gradient
checkpointing, attention (`scaled_dot_product_attention` and
`flex_attention`), `torch.compile`. A complete training loop is torch's,
with the import changed:
[examples/train_classifier.py](https://github.com/Grillcheese-AI/grilly2/blob/main/examples/train_classifier.py).

**Run torch code unchanged.** `import grilly.torch_alias` before anything
imports torch, and `import torch` resolves to grilly. `python -m pytest -p
grilly.torch_alias` runs a torch test suite on grilly.

**Generate text** from a Hugging Face checkpoint, quantized, with
transformers' own code:

<!-- not run: downloads a model; examples/generate_text.py runs when it is cached -->
```python
from grilly.huggingface import AutoModelForCausalLM, AutoTokenizer   # transformers' API
from grilly.infer.quantization import Int8WeightOnlyConfig           # torchao's API

model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct",
                                             quantization_config=Int8WeightOnlyConfig())
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
ids = tokenizer.apply_chat_template([{"role": "user", "content": "Why is the sky blue?"}],
                                    add_generation_prompt=True, return_tensors="pt")
print(tokenizer.decode(model.generate(ids, max_new_tokens=128)[0]))
```

On an RX 6750 XT that decodes at **142–168 tokens/s** (int8, sampled) in
about 1.3 GiB of VRAM, and greedy output is identical to transformers'. The
range is run to run: a 64-token decode takes about 0.4 s, so the card's clock
state decides the number. `python tools/generate.py --max-new-tokens 64` is
that measurement.

Underneath is `grilly.infer`: safetensors loading, int8 and int4 weight-only
quantization (dequantized inside the matmul kernel), a KV cache, GPU
sampling and a `generate()` with Hugging Face's signature. It does not need
Hugging Face at all;
[examples/generate_without_huggingface.py](https://github.com/Grillcheese-AI/grilly2/blob/main/examples/generate_without_huggingface.py)
loads, quantizes and generates without the adapter.

**Replay a decode step.** `grilly.graphed` records a step's GPU commands
once and replays them, like a CUDA graph. It removes the host cost of
deciding what to launch, and is bit-exact with running it eagerly. On a
recurrent model's decode step that took 198 tokens/s to 326, and 58 to 79
on a model four times the size, where the GPU time dominates
([capture.md](https://github.com/Grillcheese-AI/grilly2/blob/main/docs/capture.md)).

**Beyond torch.** Anything torch has no name for lives in its own module:

- `grilly.vsa`: vector symbolic architectures, sparse block codes (IBM
  NVSA) and packed binary hypervectors;
- `grilly.snn`: spiking neurons, surrogate gradients and plasticity rules,
  with SpikingJelly's API;
- `grilly.learning`: evolution strategies and other rules that are not
  gradient descent;
- `grilly.video`: decoder frames (NV12, P010) as RGB tensors and back, and
  frame generation by motion compensation (3–11 ms per 1080p frame) or with
  RIFE v4.26, a learned network (18 ms at half-scale flow, 27 ms at full
  scale);
- `grilly-live` (Windows): frame generation for any window on the desktop,
  shown in a click-through overlay on top of it.

```python
from grilly import vsa

role, filler = vsa.random_discrete(80, 128), vsa.random_discrete(80, 128)
bound = vsa.bind(role, filler)                 # per-block circular convolution
assert vsa.similarity(vsa.unbind(bound, role), filler) == 1.0
```

## Documentation

- [Getting started](https://github.com/Grillcheese-AI/grilly2/blob/main/docs/getting-started.md):
  install, tensors, autograd, training, running torch code, generating text,
  and how grilly differs from torch.
- [API reference](https://github.com/Grillcheese-AI/grilly2/blob/main/docs/api.md):
  everything that exists, the differences from torch, and what is not
  implemented yet.
- [Examples](https://github.com/Grillcheese-AI/grilly2/tree/main/examples),
  each runnable as `python examples/NAME.py`:

  | | |
  |---|---|
  | `hello_world.py` | a tensor, an op, a gradient |
  | `train_classifier.py` | a full training loop, and saving the weights |
  | `run_torch_code.py` | `import torch` code running on grilly unchanged |
  | `generate_text.py` | a Hugging Face model, int8, chat |
  | `generate_without_huggingface.py` | the same with no adapter: safetensors, quantize, generate |
  | `graphed_step.py` | record and replay a recurrent step |
  | `vsa_bind.py` | bind, bundle and query block codes |
  | `video_frame_generation.py` | double a clip's frame rate |

The Python blocks in this README, the getting-started guide and the API
reference, and the examples, are run by `tests/python/test_docs.py`.

Design notes and measurements, for working on grilly: how the core talks to
the GPU ([boundary](https://github.com/Grillcheese-AI/grilly2/blob/main/docs/boundary.md)),
[autograd](https://github.com/Grillcheese-AI/grilly2/blob/main/docs/autograd.md),
[devices](https://github.com/Grillcheese-AI/grilly2/blob/main/docs/devices.md),
[kernels](https://github.com/Grillcheese-AI/grilly2/blob/main/docs/kernels.md),
[fusion](https://github.com/Grillcheese-AI/grilly2/blob/main/docs/fusion.md),
[capture and replay](https://github.com/Grillcheese-AI/grilly2/blob/main/docs/capture.md),
[submission and batching](https://github.com/Grillcheese-AI/grilly2/blob/main/docs/submission.md),
[flex_attention](https://github.com/Grillcheese-AI/grilly2/blob/main/docs/flex-attention.md),
[inference](https://github.com/Grillcheese-AI/grilly2/blob/main/docs/inference.md),
[the Hugging Face adapter](https://github.com/Grillcheese-AI/grilly2/blob/main/docs/huggingface.md),
[video](https://github.com/Grillcheese-AI/grilly2/blob/main/docs/video.md),
[grilly-live](https://github.com/Grillcheese-AI/grilly2/blob/main/docs/live.md).

## Building from source

Needed only to work on grilly itself, or to build `grilly-live`.

Requirements: Rust (stable; the MSVC toolchain on Windows), the LunarG
Vulkan SDK with `VULKAN_SDK` set (it provides `glslc`), and a C++17
compiler.

```sh
git clone --recursive https://github.com/Grillcheese-AI/grilly2
cd grilly2
python -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install maturin
maturin develop --release --extras test,huggingface
python -m pytest                       # the Python suite
cargo test                             # the Rust suite
```

`--recursive` fetches VulkanMemoryAllocator, the one external dependency;
`git submodule update --init --recursive` does it after the fact. Nothing
else is needed: no CMake, and no grilly v1 checkout. The Vulkan layer is in
`crates/grilly-sys/vulkan/`, and every kernel is compiled from
`crates/grilly-core/shaders/` at build time and baked into the binary, so a
built extension works wherever it is installed.

The `test` extra installs the references the tests compare against, pinned
to the versions CI uses (torch 2.10.0, transformers 5.5.1). Activate the
environment before `cargo test`: the Rust op tests run torch through
`python` (or `$GRILLY_PYTHON`). Both suites need a Vulkan 1.2 device.

`grilly-live` is a Rust program, not part of the Python package:

```sh
cargo build --release -p grilly-live
target/release/grilly-live --title "YouTube" --method rife --scale 0.5
```

`--help` lists its options, and [docs/live.md](https://github.com/Grillcheese-AI/grilly2/blob/main/docs/live.md)
covers how it works, what it costs and what it cannot do (protected video
stays black).

Environment variables:

| variable | effect |
|---|---|
| `VMA_INCLUDE_DIR` | VulkanMemoryAllocator's include directory; default is the submodule |
| `GRILLY_SHADER_DIR` | an extra SPIR-V directory, loaded after the built-in kernels, so a kernel can be replaced without a rebuild |
| `GRILLY_PYTHON` | the interpreter, with torch and numpy, that the Rust op tests use as the reference; default `python` |
| `GRILLY_VERBOSE` | set to 1 to print the device bring-up log |
| `GRILLY_LAUNCH_BLOCKING` | set to 1 to wait after every kernel launch (as `CUDA_LAUNCH_BLOCKING`), for diagnosis |
| `ALLOW_CPU_VULKAN` | set to 1 to accept a software Vulkan device (Mesa lavapipe) when no GPU is present; how CI runs the kernels |
| `VK_GPU_INDEX` | pick a Vulkan device by index, overriding the default (discrete first, then NVIDIA, then AMD) |

CI (`.github/workflows/ci.yml`) has no GPU, so it builds the wheels and runs
both suites on lavapipe, a software Vulkan driver. That checks the numbers,
not the speed: timing, memory placement and the fence timeout need real
hardware. Releases (`release.yml`) build a Windows and a Linux
(`manylinux_2_34`) abi3 wheel and an sdist, and publish to PyPI when a `v*`
tag matching the version in `pyproject.toml` is pushed.

## Coming from grilly v1

grilly2 replaces v1 under the **same import name and a different
distribution**: `pip install grilly2`, `import grilly`. Uninstall v1 first
(`pip uninstall grilly`); if an install is already confused, `grilly-doctor`
detects it and says how to fix it.

v1's import paths still work, through aliases that keep v1's signatures and
name where each thing moved. v1's parallel framework (its own autograd,
`nn` and optimizers) is not reimplemented, because the torch API replaces
it; those names raise and say what to use instead.
[docs/v1-migration.md](https://github.com/Grillcheese-AI/grilly2/blob/main/docs/v1-migration.md)
is the table.

## License

MIT.
