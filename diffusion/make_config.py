"""Login-node step: build a masked-diffusion (LLaDA) model directory matched to an AR Qwen2 one.

    python diffusion/make_config.py model_configs/qwen2_100M model_configs/llada_100M

The model code is LLaDA's (https://huggingface.co/GSAI-ML/LLaDA-8B-Base). The shape, the
tokenizer, and the vocabulary come from the AR directory, so the two models differ only in
attention direction and training objective. The first unused reserved token becomes [MASK].
"""
import json
import sys
from pathlib import Path

from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

LLADA_REPO = "GSAI-ML/LLaDA-8B-Base"

ar_dir, out_dir = map(Path, sys.argv[1:3])
for name in ("configuration_llada.py", "modeling_llada.py", "config.json"):
    hf_hub_download(LLADA_REPO, name, local_dir=out_dir)

tokenizer = AutoTokenizer.from_pretrained(ar_dir)
tokenizer.mask_token = "<special_token_0>"
tokenizer.save_pretrained(out_dir)

ar = json.loads((ar_dir / "config.json").read_text())
config = json.loads((out_dir / "config.json").read_text())
config.update(
    d_model=ar["hidden_size"],
    n_layers=ar["num_hidden_layers"],
    n_heads=ar["num_attention_heads"],
    n_kv_heads=ar["num_key_value_heads"],
    mlp_hidden_size=ar["intermediate_size"],
    max_sequence_length=ar["max_position_embeddings"],
    rope_theta=ar["rope_theta"],
    rms_norm_eps=ar["rms_norm_eps"],
    weight_tying=ar["tie_word_embeddings"],
    include_qkv_bias=True,  # Qwen2 attention always has q, k, v biases.
    init_fn="normal",
    init_std=ar["initializer_range"],
    vocab_size=ar["vocab_size"],
    embedding_size=ar["vocab_size"],
    mask_token_id=tokenizer.mask_token_id,
    eos_token_id=tokenizer.eos_token_id,
    pad_token_id=tokenizer.pad_token_id,
)
(out_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n")
print(f"[make_config] {out_dir}: mask token id {tokenizer.mask_token_id}")
