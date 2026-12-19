"""Chat with a Hugging Face model, quantized to int8, on the GPU.

    pip install "grilly2[huggingface]"
    python examples/generate_text.py

The first run downloads Qwen2.5-0.5B-Instruct (about 1 GB) into the
Hugging Face cache. The code is transformers' and torchao's; only the
imports differ.
"""

from grilly.huggingface import AutoModelForCausalLM, AutoTokenizer   # transformers' API
from grilly.infer.quantization import Int8WeightOnlyConfig           # torchao's API

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"

model = AutoModelForCausalLM.from_pretrained(MODEL, quantization_config=Int8WeightOnlyConfig())
tokenizer = AutoTokenizer.from_pretrained(MODEL)

ids = tokenizer.apply_chat_template([{"role": "user", "content": "Why is the sky blue?"}],
                                    add_generation_prompt=True, return_tensors="pt")
out = model.generate(ids, max_new_tokens=64, do_sample=True, temperature=0.7, top_p=0.8)
print(tokenizer.decode(out[0, ids.shape[1]:].tolist(), skip_special_tokens=True))
