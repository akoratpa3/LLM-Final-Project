"""Login-node step: build a Mamba-2 model directory matched to an AR Qwen2 one.

    python mamba/make_config.py model_configs/qwen2_100M model_configs/mamba2_100M

The width, tokenizer, and vocabulary come from the AR directory. Mamba-2 blocks have no MLP, so
the layer count is chosen to match the AR parameter count as closely as possible, and the input
and output embeddings are tied as in the AR model. The model is
the transformers implementation of Mamba-2 (https://arxiv.org/abs/2405.21060).
"""
import sys
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, Mamba2Config


def count_parameters(config):
    with torch.device("meta"):
        return sum(p.numel() for p in AutoModelForCausalLM.from_config(config).parameters())


ar_dir, out_dir = map(Path, sys.argv[1:3])
ar = AutoConfig.from_pretrained(ar_dir)
tokenizer = AutoTokenizer.from_pretrained(ar_dir)
target = count_parameters(ar)


def mamba_config(num_layers):
    head_dim = 64
    return Mamba2Config(
        vocab_size=ar.vocab_size,
        hidden_size=ar.hidden_size,
        num_hidden_layers=num_layers,
        expand=2,
        head_dim=head_dim,
        num_heads=2 * ar.hidden_size // head_dim,
        state_size=128,
        n_groups=1,
        # Tied like the AR model. transformers 4.55 declares no tied-weight keys for Mamba-2, so
        # safetensors refuses to save it; training passes save_safetensors=false instead.
        tie_word_embeddings=ar.tie_word_embeddings,
        initializer_range=ar.initializer_range,
        bos_token_id=ar.bos_token_id,
        eos_token_id=ar.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    )


num_layers = min(range(1, 4 * ar.num_hidden_layers),
                 key=lambda n: abs(count_parameters(mamba_config(n)) - target))
config = mamba_config(num_layers)
config.architectures = ["Mamba2ForCausalLM"]  # LLaMA-Factory reads this field.
config.save_pretrained(out_dir)
tokenizer.save_pretrained(out_dir)
print(f"[make_config] {out_dir}: {num_layers} layers, {count_parameters(config) / 1e6:.1f}M "
      f"parameters (AR {target / 1e6:.1f}M)")
