"""One transformer for both generation styles: autoregressive (AR) and masked diffusion (MDLM).

The architecture is the paper's Qwen2 100M model (model_configs/qwen2_100M/config.json): 12 layers,
hidden 768, 12 query / 2 key-value heads, RoPE, RMSNorm, SwiGLU, tied embeddings. The only
difference between the two styles is the attention pattern:
    AR    causal (each token sees only earlier tokens), trained with next-token prediction
    MDLM  bidirectional (each token sees the whole sequence), trained to fill in masked tokens

Parameter names mirror Hugging Face's Qwen2ForCausalLM exactly, so an AR checkpoint saved here loads
as a normal Qwen2 model in transformers and vLLM (eval/evaluate.py and eval/passk.py work unchanged).
tests in pretrain/selftest.py check that this model's AR logits equal transformers' Qwen2.
"""
import json
import math
import shutil
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
BASE_CONFIG = ROOT / "model_configs" / "qwen2_100M"
TOKENIZER_FILES = ["tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"]
MASK_TOKEN = "<special_token_0>"  # unused slot in the paper's tokenizer, repurposed as [MASK] for MDLM
STYLE_FILE = "generation_style.json"


class RMSNorm(nn.Module):
    def __init__(self, dim, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.variance_epsilon = eps

    def forward(self, x):
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.variance_epsilon)
        return self.weight * x.to(dtype)


def rotate_half(x):
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


class Attention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.n_heads = cfg["num_attention_heads"]
        self.n_kv = cfg["num_key_value_heads"]
        self.head_dim = cfg["hidden_size"] // self.n_heads
        h = cfg["hidden_size"]
        self.q_proj = nn.Linear(h, self.n_heads * self.head_dim, bias=True)
        self.k_proj = nn.Linear(h, self.n_kv * self.head_dim, bias=True)
        self.v_proj = nn.Linear(h, self.n_kv * self.head_dim, bias=True)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, h, bias=False)

    def forward(self, x, cos, sin, causal, key_mask):
        b, l, _ = x.shape
        q = self.q_proj(x).view(b, l, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(b, l, self.n_kv, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(b, l, self.n_kv, self.head_dim).transpose(1, 2)
        q = q * cos + rotate_half(q) * sin
        k = k * cos + rotate_half(k) * sin
        rep = self.n_heads // self.n_kv
        k = k.repeat_interleave(rep, dim=1)
        v = v.repeat_interleave(rep, dim=1)
        mask = None
        if key_mask is not None:  # (b, l) True = real token; padding keys are never attended to
            mask = key_mask[:, None, None, :]
            if causal:
                mask = mask & torch.ones(l, l, dtype=torch.bool, device=x.device).tril()[None, None]
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=causal and mask is None)
        return self.o_proj(out.transpose(1, 2).reshape(b, l, -1))


class MLP(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        h, i = cfg["hidden_size"], cfg["intermediate_size"]
        self.gate_proj = nn.Linear(h, i, bias=False)
        self.up_proj = nn.Linear(h, i, bias=False)
        self.down_proj = nn.Linear(i, h, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Layer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.self_attn = Attention(cfg)
        self.mlp = MLP(cfg)
        self.input_layernorm = RMSNorm(cfg["hidden_size"], cfg["rms_norm_eps"])
        self.post_attention_layernorm = RMSNorm(cfg["hidden_size"], cfg["rms_norm_eps"])

    def forward(self, x, cos, sin, causal, key_mask):
        x = x + self.self_attn(self.input_layernorm(x), cos, sin, causal, key_mask)
        return x + self.mlp(self.post_attention_layernorm(x))


class Backbone(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.embed_tokens = nn.Embedding(cfg["vocab_size"], cfg["hidden_size"])
        self.layers = nn.ModuleList(Layer(cfg) for _ in range(cfg["num_hidden_layers"]))
        self.norm = RMSNorm(cfg["hidden_size"], cfg["rms_norm_eps"])


class Transformer(nn.Module):
    """style="ar" -> causal attention; style="mdlm" -> bidirectional attention."""

    def __init__(self, cfg, style):
        super().__init__()
        assert style in ("ar", "mdlm"), style
        self.cfg, self.style = cfg, style
        self.model = Backbone(cfg)
        self.lm_head = nn.Linear(cfg["hidden_size"], cfg["vocab_size"], bias=False)
        self.lm_head.weight = self.model.embed_tokens.weight  # tie_word_embeddings
        head_dim = cfg["hidden_size"] // cfg["num_attention_heads"]
        inv_freq = 1.0 / (cfg["rope_theta"] ** (torch.arange(0, head_dim, 2, dtype=torch.float) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.gradient_checkpointing = False
        self.apply(self._init)

    def _init(self, m):  # same as transformers' Qwen2 init (initializer_range 0.02)
        std = self.cfg["initializer_range"]
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=std)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=std)

    def forward(self, input_ids, key_mask=None, position_ids=None):
        b, l = input_ids.shape
        if position_ids is None:
            position_ids = torch.arange(l, device=input_ids.device)[None].expand(b, l)
        freqs = position_ids[..., None].float() * self.inv_freq[None, None]
        emb = torch.cat((freqs, freqs), dim=-1)
        x = self.model.embed_tokens(input_ids)
        cos, sin = emb.cos()[:, None].to(x.dtype), emb.sin()[:, None].to(x.dtype)
        causal = self.style == "ar"
        for layer in self.model.layers:
            if self.gradient_checkpointing and self.training:
                x = torch.utils.checkpoint.checkpoint(layer, x, cos, sin, causal, key_mask, use_reentrant=False)
            else:
                x = layer(x, cos, sin, causal, key_mask)
        return self.lm_head(self.model.norm(x))


def load_config(path=BASE_CONFIG):
    return json.loads((Path(path) / "config.json").read_text())


def num_params(model):
    return sum(p.numel() for p in model.parameters())


def save_pretrained(model, out_dir, extra=None):
    """Save in Hugging Face Qwen2 layout (config.json + model.safetensors + tokenizer)."""
    from safetensors.torch import save_file

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().to("cpu").contiguous() for k, v in model.state_dict().items() if k != "lm_head.weight"}
    save_file(state, out_dir / "model.safetensors", metadata={"format": "pt"})
    cfg = dict(model.cfg, torch_dtype="float32")
    if model.style == "mdlm":
        # Not a causal LM: stop transformers/vLLM from loading it as one by accident.
        cfg["architectures"] = ["MDLMBidirectionalQwen2"]
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2))
    for name in TOKENIZER_FILES:
        shutil.copy(BASE_CONFIG / name, out_dir / name)
    if model.style == "ar":  # same special-token ids as the released checkpoints' generation_config.json
        gen_cfg = {"bos_token_id": cfg["bos_token_id"], "eos_token_id": cfg["eos_token_id"], "pad_token_id": 1}
        (out_dir / "generation_config.json").write_text(json.dumps(gen_cfg, indent=2))
    style = {"style": model.style, "mask_token": MASK_TOKEN, **(extra or {})}
    (out_dir / STYLE_FILE).write_text(json.dumps(style, indent=2))


def load_pretrained(path, device="cpu"):
    """Load a checkpoint written by save_pretrained (AR or MDLM)."""
    from safetensors.torch import load_file

    path = Path(path)
    cfg = json.loads((path / "config.json").read_text())
    style = json.loads((path / STYLE_FILE).read_text())["style"] if (path / STYLE_FILE).exists() else "ar"
    model = Transformer(cfg, style)
    state = load_file(path / "model.safetensors", device="cpu")
    missing, unexpected = model.load_state_dict(state, strict=False)
    missing = [k for k in missing if k != "lm_head.weight"]
    if missing or unexpected:
        raise RuntimeError(f"checkpoint mismatch: missing={missing} unexpected={unexpected}")
    model.lm_head.weight = model.model.embed_tokens.weight
    return model.to(device)


def cosine_with_min_lr(step, total, warmup, lr, min_lr):
    """Same schedule as transformers' cosine_with_min_lr (linear warmup, cosine decay to min_lr)."""
    if step < warmup:
        return lr * step / max(1, warmup)
    progress = (step - warmup) / max(1, total - warmup)
    return min_lr + (lr - min_lr) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
