"""Load a safetensors checkpoint, quantize it and generate, with no adapter.

    python examples/generate_without_huggingface.py [MODEL_DIR]

MODEL_DIR holds Qwen2.5-0.5B-Instruct's `model.safetensors` and
`tokenizer.json`; by default they are taken from the Hugging Face cache
(run examples/generate_text.py once to fill it). `grilly.huggingface` is
never imported: the model, the loader, the quantizer and `generate` are
grilly's own machinery, and the tokenizer is Hugging Face's `tokenizers`.
"""

import sys

import grilly
from grilly.infer.models import LlamaConfig, LlamaForCausalLM
from grilly.infer.quantization import Int8WeightOnlyConfig, load_quantized_, quantize_
from tokenizers import Tokenizer


def model_dir() -> str:
    if len(sys.argv) > 1:
        return sys.argv[1]
    from huggingface_hub import snapshot_download     # only to find the cached files
    return snapshot_download("Qwen/Qwen2.5-0.5B-Instruct", local_files_only=True)


path = model_dir()

# Qwen2.5-0.5B's config.json, written out (reading config.json is the adapter's job)
config = LlamaConfig(vocab_size=151936, hidden_size=896, intermediate_size=4864,
                     num_hidden_layers=24, num_attention_heads=14, num_key_value_heads=2,
                     rope_theta=1000000.0, qkv_bias=True, tie_word_embeddings=True)

with grilly.device("meta"):              # build without allocating the weights
    model = LlamaForCausalLM(config)
load_quantized_(model, f"{path}/model.safetensors", Int8WeightOnlyConfig(), strict=False)
model.tie_weights()                      # the output layer shares the embedding...
quantize_(model, Int8WeightOnlyConfig())  # ...so quantize it as well

tokenizer = Tokenizer.from_file(f"{path}/tokenizer.json")
prompt = "<|im_start|>user\nWhy is the sky blue?<|im_end|>\n<|im_start|>assistant\n"
ids = grilly.tensor([tokenizer.encode(prompt).ids])

grilly.manual_seed(0)
out = model.generate(ids, max_new_tokens=64, do_sample=True, temperature=0.7, top_p=0.8,
                     eos_token_id=151645)   # <|im_end|>
print(tokenizer.decode(out[0, ids.shape[1]:].tolist()))

assert "grilly.huggingface" not in sys.modules
