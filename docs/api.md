# API reference

grilly implements a subset of torch's API with torch's names, argument
order and semantics. **Unless a note here says otherwise, a name behaves as
it does in torch, and torch's documentation is its documentation.** This
page lists what exists, the places grilly differs, and the modules that go
beyond torch.

Anything torch has that is not listed here is not implemented: it raises
`AttributeError`, fails to import, or raises `NotImplementedError` naming
the missing piece.

`tests/python/test_docs.py` checks this page against the code: every
`grilly.…` name written here must exist, and every public name of the
torch-shaped modules must appear here. Its Python blocks are run too.

- [Tensors](#tensors) · [Creating tensors](#creating-tensors) · [Operations](#operations) · [Randomness](#randomness) · [Autograd](#autograd) · [Compilation and replay](#compilation-and-replay)
- [`grilly.nn`](#grillynn) · [`grilly.nn.functional`](#grillynnfunctional) · [`grilly.nn.init`](#grillynninit) · [`grilly.nn.utils`](#grillynnutils) · [`flex_attention`](#grillynnattentionflex_attention)
- [`grilly.optim`](#grillyoptim) · [`grilly.utils.checkpoint`](#grillyutilscheckpoint) · [`grilly.cuda`, `grilly.compiler`](#grillycuda-and-grillycompiler)
- [Inference: `grilly.infer`](#inference-grillyinfer) · [`grilly.huggingface`](#grillyhuggingface)
- [Beyond torch](#beyond-torch): [`grilly.vsa`](#grillyvsa) · [`grilly.snn`](#grillysnn) · [`grilly.learning`](#grillylearning) · [`grilly.video`](#grillyvideo)
- [Command-line tools](#command-line-tools) · [Environment variables](#environment-variables) · [Not implemented yet](#not-implemented-yet)

## Tensors

`grilly.Tensor` is torch's `Tensor`, always on the one Vulkan device.

| dtype | aliases | notes |
|---|---|---|
| `grilly.float32` | `float` | the default for floating-point data |
| `grilly.int64` | `long` | the default for integer data and indices |
| `grilly.int32` | `int` | |
| `grilly.bool` | | comparisons and masks |

`grilly.float64`, `float16`, `bfloat16`, `int16`, `int8` and `uint8` (and
their aliases `double`, `half`, `short`) exist so code that names them
imports; making a tensor of one raises `NotImplementedError`.

`grilly.device` is torch's `device`. Every tensor's device is
`device(type='vulkan', index=0)`. `"cpu"` is accepted wherever a device is,
as an alias for it, so `x.to("cpu")`, `x.cpu()` and `module.to("cpu")`
return what they were given. `with grilly.device("meta"):` builds tensors
that have a shape and no memory, to construct a model whose weights a
checkpoint is about to replace. Other device types raise. See
[devices.md](devices.md).

`grilly.Size` is torch's `Size`, a tuple.

**Attributes:** `shape`, `dtype`, `device`, `ndim`, `T`, `data`, `grad`,
`grad_fn`, `requires_grad`, `is_leaf`, `is_cuda` (always `False`),
`is_meta`, `itemsize`, `nbytes`.

**Size and conversion:** `size`, `dim`, `numel`, `element_size`,
`is_floating_point`, `item`, `tolist`, `numpy`, `to`, `cpu`, `cuda`
(raises: there is no CUDA device), `type_as`, `float`, `double`, `half`,
`long`, `int`, `bool`, `clone`, `detach`, `contiguous`.

`numpy()`, `item()` and `tolist()` copy from the GPU and wait for queued
work. `numpy()` returns a new array, not a view.

**Shape:** `view`, `view_as`, `reshape`, `reshape_as`, `flatten`,
`squeeze`, `unsqueeze`, `permute`, `transpose`, `swapaxes`, `t`, `expand`,
`expand_as`, `narrow`, `select`, `chunk`, `split`, indexing and slicing
(`x[i]`, `x[1:, ::2]`, `x[mask]`, `x[index_tensor]`, and assignment to
them).

**In place:** `add_`, `sub_`, `subtract_`, `mul_`, `multiply_`, `div_`,
`divide_`, `copy_`, `fill_`, `zero_`, `index_add_`, `index_copy_`,
`index_fill_`, `scatter_`, `normal_`, `uniform_`, `requires_grad_`.

The augmented operators `+=`, `-=`, `*=`, `/=` are **not** in place yet:
`x -= y` binds `x` to a new tensor. On a parameter that matters, because
the new tensor does not require grad; use `x.sub_(y)`.

Every function in [Operations](#operations) is also a method where torch
has it as one (`x.sum(dim=1)`, `x.argmax()`, `x.masked_fill(m, 0)`, ...),
including `backward`, `multinomial`, `index_add`, `index_copy` and
`index_fill`. Python operators map to them: `+ - * / // % ** @`, unary
`-`, `abs()`, comparisons, and `& | ^ ~` on integer and bool tensors.

## Creating tensors

| function | notes |
|---|---|
| `tensor(data, *, dtype=None, device=None, requires_grad=False)` | copies nested lists, scalars, arrays or tensors |
| `from_numpy(ndarray)` | **copies** to the GPU: later writes to the array are not seen |
| `zeros`, `ones`, `empty`, `full(size, fill_value)` | |
| `zeros_like`, `ones_like`, `empty_like`, `full_like` | |
| `arange(start=0, end=None, step=1)` | int64 when every argument is an int, else float32 |
| `rand`, `randn`, `randint`, `rand_like`, `randn_like` | see [Randomness](#randomness) |
| `is_tensor(obj)` | |

```python
import grilly

a = grilly.tensor([[1.0, 2.0], [3.0, 4.0]])
b = grilly.full((2, 2), 0.5)
print(grilly.arange(4).dtype, (a * b).tolist())   # grilly.int64 [[0.5, 1.0], [1.5, 2.0]]
```

## Operations

All in the `grilly` namespace, as in torch's.

**Elementwise math:** `add(input, other, *, alpha=1)`, `sub`, `subtract`,
`mul`, `multiply`, `div(input, other, *, rounding_mode=None)`, `divide`,
`true_divide`, `floor_divide`, `remainder`, `fmod`, `pow`, `neg`,
`negative`, `abs`, `sign`, `sqrt`, `rsqrt`, `square`, `exp`, `log`, `sin`,
`cos`, `tanh`, `sigmoid`, `relu`, `clamp(input, min=None, max=None)`,
`clip`, `clamp_min`, `clamp_max`, `maximum`, `minimum`, `floor`, `ceil`,
`trunc`, `round(input, *, decimals=0)` (halves to even, as torch).

Add, subtract and multiply are correctly rounded and match numpy bit for
bit; division is within 2 ULP ([kernels.md](kernels.md)).

**Comparison:** `eq`, `ne`, `not_equal`, `lt`, `less`, `le`, `less_equal`,
`gt`, `greater`, `ge`, `greater_equal`, `equal` (a Python bool),
`allclose`, `isnan`, `isinf`, `isfinite`, `where(condition, input, other)`,
`masked_fill(input, mask, value)`.

**Logical and bitwise:** `logical_and`, `logical_or`, `logical_xor`,
`logical_not`, `bitwise_and`, `bitwise_or`, `bitwise_xor`, `bitwise_not`.

**Reductions:** `sum(input, dim=None, keepdim=False, *, dtype=None)`,
`mean`, `amax`, `amin`, `max` and `min` (with `dim`, they return
`(values, indices)` like torch), `argmax`, `argmin` (NaN counts as the
largest), `all`, `any`, `cumsum`, `logcumsumexp`, `softmax(input, dim)`,
`log_softmax(input, dim)`.

**Sorting and selection:** `sort(input, dim=-1, descending=False,
stable=False)`, `argsort`, `topk(input, k, dim=-1, largest=True,
sorted=True)`. `sort` keeps equal values in their original order.

**Indexing and scatter:** `gather(input, dim, index)`,
`index_select(input, dim, index)`, `scatter(input, dim, index, src=None, *,
value=None, reduce=None)`.

**Joining and reshaping:** `cat(tensors, dim=0)`, `concat`,
`concatenate`, `stack`, `chunk`, `split`, `flatten`, `squeeze`,
`unsqueeze`, `permute`, `transpose`, `swapaxes`, `swapdims`, `t`,
`expand`, `narrow`, `select`, `contiguous`.

**Linear algebra:** `matmul`, `mm`, `bmm`, `outer`, `ger`,
`einsum(equation, *operands)`. `einsum` handles any number of operands,
contracted left to right, including `...`; a label repeated within one
operand (a diagonal, `"ii->i"`) is not implemented yet.

**Type promotion:** `result_type(*operands)` follows torch's rules
(dimensioned tensors, then 0-d tensors, then Python scalars).

**Determinism:** `use_deterministic_algorithms(mode, *, warn_only=False)`
and `are_deterministic_algorithms_enabled()`. When on, ops that would sum
with atomics in hardware order (embedding and gather backward) use
fixed-order kernels instead.

## Randomness

`manual_seed(seed)`, `seed()`, `initial_seed()`, `default_generator`, and
`Generator(device=None)` with `manual_seed`, `seed`, `initial_seed`,
`get_state` and `set_state`. Factories take `generator=`.

The same seed gives the same numbers on every run and every machine.
They are **not** torch's numbers: a seeded torch script and the
same script on grilly draw different values.

## Autograd

`Tensor.backward(gradient=None, retain_graph=None, create_graph=False,
inputs=None)`, `.grad`, `.grad_fn`, `.requires_grad_()`, `.detach()`, and
the grad-mode controls `no_grad`, `enable_grad`, `set_grad_enabled(mode)`,
`is_grad_enabled()`, also available as `grilly.autograd.no_grad` and so on.

```python
import grilly

w = grilly.randn(3, requires_grad=True)
with grilly.no_grad():
    frozen = w * 2                       # no graph recorded
loss = (w * w).sum()
loss.backward()
print(frozen.requires_grad, grilly.allclose(w.grad, 2 * w))   # False True
```

Design and the list of derivative rules: [autograd.md](autograd.md).

## Compilation and replay

| | |
|---|---|
| `grilly.compile(model=None, *, fullgraph=False, dynamic=None, backend="inductor", mode=None, options=None, disable=False)` | `torch.compile`: bare, as a decorator, or on an `nn.Module`. It fuses chains of float32 elementwise ops in the forward pass into one kernel each; gradients are computed as without it. `backend="eager"` or `"aot_eager"` turns fusion off, and an unknown backend raises; `fullgraph`, `dynamic`, `mode` and `options` are accepted and have no effect. [fusion.md](fusion.md) |
| `grilly.graphed(fn=None, *, max_graphs=8, enabled=True)` | not in torch: records `fn`'s GPU commands per shape signature on the second call and replays them after, like a CUDA graph. Bit-exact with eager. [capture.md](capture.md) |

## `grilly.nn`

Modules: `Module`, `Sequential`, `ModuleList`, `ModuleDict`, `Parameter`,
`Identity`, `Linear`, `Embedding`, `Conv2d`, `ConvTranspose2d`,
`LayerNorm`, `RMSNorm`, `Dropout`, `ReLU`, `LeakyReLU`, `PReLU`, `GELU`,
`SiLU`, `Sigmoid`, `Tanh`, `Softmax`, `Upsample`, `PixelShuffle`,
`PixelUnshuffle`.

`Module` has torch's interface: `forward`, `__call__`, `parameters`,
`named_parameters`, `buffers`, `children`, `modules`, `named_modules`,
`state_dict`, `load_state_dict(state_dict, strict=True, assign=False)`,
`register_buffer`, `register_parameter`, `train`, `eval`, `to`,
`zero_grad`, `apply`, `requires_grad_`.

Initialization matches torch's defaults in distribution and scale (Kaiming
uniform for `Linear` and `Conv2d`, N(0, 1) for `Embedding`), not in the
exact values, which come from grilly's generator.

## `grilly.nn.functional`

| group | functions |
|---|---|
| linear and embedding | `linear(input, weight, bias=None)`, `embedding(input, weight, padding_idx=None, ...)` |
| convolution and resampling | `conv2d`, `conv_transpose2d`, `interpolate(input, size=None, scale_factor=None, mode="nearest")` (`"nearest"`, `"bilinear"`), `grid_sample(input, grid, mode="bilinear", padding_mode="zeros", align_corners=None)`, `pixel_shuffle`, `pixel_unshuffle` |
| activations | `relu`, `leaky_relu`, `prelu`, `gelu(input, approximate="none")`, `silu`, `sigmoid`, `tanh`, `softmax`, `log_softmax` |
| normalization | `layer_norm`, `normalize(input, p=2.0, dim=1, eps=1e-12)`, `cosine_similarity` |
| attention | `scaled_dot_product_attention(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, enable_gqa=False)` |
| losses | `cross_entropy(input, target, weight=None, ignore_index=-100, reduction="mean", label_smoothing=0.0)` (class-index targets), `nll_loss`, `mse_loss` |
| regularization | `dropout(input, p=0.5, training=True)` |

`grid_sample` has no gradient with respect to `input` yet.
`scaled_dot_product_attention` without dropout or a float mask, and with
head dimensions up to 128, runs fused kernels that skip masked-out tiles
and never write the score matrix to memory; otherwise it computes the
scores as torch's math backend does.

```python
import grilly
import grilly.nn.functional as F

q = k = v = grilly.randn(1, 4, 128, 64)          # (batch, heads, sequence, head_dim)
out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
loss = F.cross_entropy(grilly.randn(8, 10), grilly.randint(0, 10, (8,)))
print(out.shape, loss.shape)                      # grilly.Size([1, 4, 128, 64]) grilly.Size([])
```

## `grilly.nn.init`

In-place initializers, run under `no_grad`, with torch's formulas:
`calculate_gain`, `constant_`, `zeros_`, `ones_`, `uniform_`, `normal_`,
`xavier_uniform_`, `xavier_normal_`, `kaiming_uniform_`,
`kaiming_normal_`. Each random one takes `generator=`.

## `grilly.nn.utils`

`clip_grad_norm_(parameters, max_norm, norm_type=2.0,
error_if_nonfinite=False)` and `clip_grad_value_(parameters, clip_value)`.

## `grilly.nn.attention.flex_attention`

torch's `flex_attention`: `flex_attention(query, key, value,
score_mod=None, block_mask=None, scale=None, enable_gqa=False,
return_lse=False)`, `create_block_mask(mask_mod, B, H, Q_LEN, KV_LEN)`,
`create_mask`, `BlockMask`, `and_masks`, `or_masks`, `noop_mask`,
`AuxRequest`, `AuxOutput`. `score_mod` and `mask_mod` are Python functions
of `(b, h, q_idx, kv_idx)`, as in torch. See
[flex-attention.md](flex-attention.md).

## `grilly.optim`

`SGD(params, lr=0.001, momentum=0, dampening=0, weight_decay=0,
nesterov=False, *, maximize=False)`, `Adam(params, lr=0.001, betas=(0.9,
0.999), eps=1e-08, weight_decay=0, amsgrad=False, *, maximize=False,
decoupled_weight_decay=False)`, `AdamW(params, lr=0.001, ...,
weight_decay=0.01)`, and their base class `Optimizer`, with
`param_groups`, `state`, `zero_grad(set_to_none=True)`, `step()`,
`add_param_group`, `state_dict` and `load_state_dict`. The update runs on
the GPU. `foreach`, `fused`, `capturable` and `differentiable` are accepted
for compatibility.

## `grilly.utils.checkpoint`

`checkpoint(function, *args, use_reentrant=False, ...)` recomputes
`function` in backward instead of keeping its activations. Only the
non-reentrant form exists, so `use_reentrant=False` must be passed (torch
2.10 treats an omitted value as `True`). `CheckpointError` is raised when
the recomputation does not reproduce the forward pass.

## `grilly.cuda` and `grilly.compiler`

`grilly.cuda` lets device-selection code run: `is_available()` is `False`,
`device_count()` is 0, `is_initialized()` is `False`, and `manual_seed` /
`manual_seed_all` are ignored, as torch does without CUDA.

`grilly.compiler` is `torch.compiler`: `disable(fn=None)`,
`is_compiling()`, `reset()`.

## Inference: `grilly.infer`

The machinery for running models. None of it needs Hugging Face; the
adapter in [`grilly.huggingface`](#grillyhuggingface) sits on top. Design
and measurements: [inference.md](inference.md).

**`grilly.infer.safetensors`** has `safetensors.torch`'s API:

| | |
|---|---|
| `load_file(filename, device="cpu")` | every tensor in the file, as a dict, uploaded to the GPU |
| `load(data)` | the same from bytes in memory |
| `safe_open(filename, framework, device="cpu")` | lazy access: `keys()`, `metadata()`, `get_tensor(name)`; a context manager |
| `load_model(model, filename, strict=True)` | `load_state_dict` from a file; returns `(missing, unexpected)` |
| `stream_into(model, filename, strict=True, convert=None)` | load one tensor at a time, so the peak is one tensor, not the file |
| `SafetensorError` | a malformed file or a missing tensor |

F32 loads as is; F16 and BF16 are widened to float32; integer tensors keep
their type.

**`grilly.infer.quantization`** has torchao's API, weight-only:

| | |
|---|---|
| `quantize_(model, config, filter_fn=..., device=None)` | quantize every `nn.Linear` weight in place |
| `load_quantized_(model, filename, config, filter_fn=..., strict=True)` | quantize each weight as it is read from a safetensors file, so the float32 model never exists in memory |
| `Int8WeightOnlyConfig(group_size=None, granularity=PerRow())` | int8, one scale per output row |
| `Int4WeightOnlyConfig(group_size=128)` | int4, group-wise and asymmetric |
| `PerRow`, `Int8Tensor`, `Int4Tensor`, `QuantizedTensor` | the granularity and the quantized weight types |

Matmuls dequantize inside the shader; no float copy of a weight is made.

**`grilly.infer.models`**: `LlamaConfig` / `LlamaForCausalLM` (Llama,
Qwen2, Qwen3), `Lfm2Config` / `Lfm2ForCausalLM` (LFM2), and
`CubbyConfig` / `CubbyForCausalLM` / `CubbyState`. Parameter names are
Hugging Face's, so checkpoints load with no renaming. `tie_weights()` ties
the output layer to the embedding.

**`grilly.infer.generation`**: `GenerationMixin.generate(inputs=None,
generation_config=None, logits_processor=None, ..., **kwargs)` with Hugging
Face's signature and defaults (`max_length=20`, `max_new_tokens`,
`do_sample`, `temperature`, `top_k=50`, `top_p`, `repetition_penalty`,
`eos_token_id`, `pad_token_id`, `streamer`, `prefix_allowed_tokens_fn`);
`GenerationConfig`; `CausalLMOutput`. The models above inherit it.
Prompts of unequal length go in left-padded, as transformers expects. Beam
search is refused by name.

**`grilly.infer.sampling`**: `next_token(logits, input_ids=None, *,
do_sample=False, temperature=1.0, top_k=50, top_p=1.0,
repetition_penalty=1.0, generator=None)`, `probabilities`,
`processed_logits`. Sampling happens on the GPU.

**`grilly.infer.logits_process`**: transformers' `LogitsProcessor`,
`LogitsProcessorList`, `SuppressTokensLogitsProcessor`,
`PrefixConstrainedLogitsProcessor`, and `AllowedTokensLogitsProcessor`.

**`grilly.infer.cache`**: `KVCache(num_layers, batch_size, num_kv_heads,
head_dim, max_length)`, which stays on the GPU and keeps its fill level in
a device-side cursor, so a decode step that uses it can be replayed with
`graphed`; `PaddedKVCache` for a left-padded batch.

**`grilly.infer.lora`**: `LoRALinear(base, rank, alpha)`,
`apply_lora_(model, rank, alpha, targets)`, `lora_parameters(model)`.
**`grilly.infer.gptq`**: `gptq_quantize`, `rtn_quantize`,
`quantize_group_int4`, for int4 weights calibrated against activations.

## `grilly.huggingface`

transformers' entry points over `grilly.infer`; needs
`pip install "grilly2[huggingface]"`.

| | |
|---|---|
| `AutoModelForCausalLM.from_pretrained(name_or_path, *, quantization_config=None, revision=None, cache_dir=None, local_files_only=False, token=None, ...)` | a Hub repository id or a local directory; the model is built on the meta device and loaded (and quantized) tensor by tensor. `AutoModel` is the same |
| `AutoTokenizer.from_pretrained(...)` | Hugging Face `tokenizers`, with `encode`, `decode`, `batch_decode`, `__call__` and `apply_chat_template` |
| `AutoConfig.from_pretrained(...)` | the grilly config for a `config.json` |
| `from_pretrained`, `config_from_dict`, `model_class_for` | the functions behind them |
| `load_lora_adapter(model, directory)` | apply a peft adapter, unmerged |

`from_pretrained` refuses arguments it cannot honour
(`trust_remote_code=True`, a `device_map` that splits the model) instead of
ignoring them. Details:
[huggingface.md](huggingface.md).

## Beyond torch

Anything torch has no name for lives in its own module, where domain
vocabulary is allowed.

### `grilly.vsa`

Sparse block codes (IBM NVSA): a code is `(k, l)`, `k` blocks of `l`
positions, one hot per block in the discrete case.

| | |
|---|---|
| `random_discrete(k, l, *, generator=None, n=None)`, `random_continuous` | random codes; `n` makes a batch |
| `codebook(n, k, l, *, orthogonal=False)` | `n` codes as `(n, k, l)` |
| `bind(a, b)`, `unbind(composite, key)` | per-block circular convolution and correlation; `unbind(bind(x, key), key) == x` |
| `bundle(vectors, normalize=True)` | superposition |
| `similarity(a, b)`, `similarity_batch(query, codebook)` | `sum(a * b) / k` |
| `cyclic_shift(a, n)`, `discretize(a)`, `zero(k, l)` | permutation, cleanup, the identity |
| `to_flat(a)`, `from_flat(v, k)` | between `(..., k, l)` and `(..., k * l)` |

```python
from grilly import vsa

role, filler = vsa.random_discrete(80, 128), vsa.random_discrete(80, 128)
bound = vsa.bind(role, filler)
print(vsa.similarity(vsa.unbind(bound, role), filler))   # 1.0
```

`grilly.vsa.packed` holds binary hypervectors packed 32 bits to an int32
word: `random(dim)`, `bind` (XOR), `unbind`, `bundle` (majority),
`permute`, `similarity` (1 identical, 0.5 unrelated), `similarity_batch`,
`topk`, `from_bits`, `to_bits`, `words_for`. Block codes and packed vectors
are different algebras over different dtypes and do not accept each
other's vectors. Also: `grilly.vsa.resonator`, `grilly.vsa.holographic`,
`grilly.vsa.hashing`, `grilly.vsa.bipolar`.

### `grilly.snn`

Spiking networks, in the style of SpikingJelly: neurons `IFNode`,
`LIFNode`, `ParametricLIFNode`, `BaseNode`, `GatedLIFCell`; surrogate
gradients `ATan`, `Sigmoid`, `FastSigmoid`; `reset_net`, `set_step_mode`,
`multi_step_forward`; plasticity `STDPLearner`, `hebbian_update`,
`oja_update`; encoding `continuous_to_spikes`, `spikes_to_continuous`,
`theta_gamma_encoding`, `place_cell`, `time_cell`; `DentateGyrus`.

### `grilly.learning`

Learning rules that are not gradient descent: `EvolutionStrategy` (a
forward-only optimizer shaped like a torch one), `population_linear`,
`population_lora`, the EWC and Fisher helpers (`fisher_info`,
`fisher_normalize`, `ewc_penalty`, `natural_gradient`), NLMS
(`nlms_predict`, `nlms_update`, `nlms_ensemble`, `nlms_metrics`) and
whitening (`whitening_transform`, `whitening_batch_stats`,
`whitening_apply`).

### `grilly.video`

Video frames on the GPU as `(3, H, W)` float32 RGB in [0, 1]. File
decoding and encoding need `pip install "grilly2[video]"`.

| | |
|---|---|
| `decode(path, *, matrix=None, full_range=False, stream=0)` | yields the frames of a file |
| `encode(frames, path, *, fps=30, codec="libx264", ...)` | writes frames; returns the count |
| `generate(frames, factor=2, **kwargs)` | yields the frames at `factor` times the rate |
| `FrameGenerator(factor=2, *, method="motion", model=None)` | the same as a stateful object, one frame behind |
| `interpolate(a, b, t=0.5, *, method="motion", model=None)` | one in-between frame |
| `motion(a, b, *, block=16, radius=24)` | block-matching motion vectors |
| `nv12_to_rgb`, `p010_to_rgb`, `yuv420_to_rgb`, `rgb_to_nv12`, `rgb_to_p010`, `rgb_to_yuv420` | a hardware decoder's 4:2:0 planes and back |
| `bgra_to_rgb`, `rgb_to_bgra`, `FrameRing` | screen frames, and a ring of recent frames |

`grilly.video.rife.load(weights=None, *, scale=1.0)` loads RIFE v4.26, a
learned frame interpolator; pass it as `model=` with `method="rife"`. Its
weights are not bundled: [video.md](video.md) says how to get them.

## Command-line tools

| command | |
|---|---|
| `grilly-doctor` (or `python -m grilly.doctor`) | checks the install and the GPU; never raises |
| `python -m pytest -p grilly.torch_alias` | runs a torch test suite on grilly; `import grilly.torch_alias` does the same in a script |
| `python -m grilly.video FILE [--factor N] [--method motion\|rife] [--scale S] [--out OUT]` | plays a video at a multiple of its frame rate (needs FFmpeg's `ffplay`), or writes it with `--out` |
| `grilly-live` | Windows, built from source: frame generation for any window ([live.md](live.md)) |
| `python tools/torch_surface.py PATH --grilly` | which torch symbols a codebase uses, and which grilly has |
| `python tools/generate.py` | the inference acceptance run: Qwen2.5-0.5B, int8, sampled, with timings |

## Environment variables

| variable | effect |
|---|---|
| `VK_GPU_INDEX` | use the Vulkan device with this index (default: a discrete GPU first) |
| `ALLOW_CPU_VULKAN=1` | accept a software Vulkan driver (Mesa lavapipe) when there is no GPU |
| `GRILLY_LAUNCH_BLOCKING=1` | wait after every kernel, like `CUDA_LAUNCH_BLOCKING`, to locate an error |
| `GRILLY_VERBOSE=1` | print the device bring-up log |
| `GRILLY_SHADER_DIR` | an extra directory of SPIR-V kernels, loaded over the built-in ones |
| `GRILLY_RIFE_WEIGHTS` | where `grilly.video.rife.load()` looks for its weights |

## Not implemented yet

Notable gaps, so you can plan around them:

- dtypes other than float32, int64, int32 and bool (no half precision);
- `torch.save` / `torch.load` (save a `state_dict` through numpy);
- `torch.utils.data` (`Dataset`, `DataLoader`) and `torch.optim.lr_scheduler`;
- `nn.Conv1d`, recurrent modules (`nn.GRU`, `nn.LSTM`), batch and group
  normalization;
- in-place augmented assignment (`x += y`) on tensors;
- more than one device, and host-memory tensors;
- beam search in `generate`;
- `torch.index_add`, `index_copy` and `index_fill` as functions (the tensor
  methods exist).
