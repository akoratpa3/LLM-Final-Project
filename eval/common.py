"""Shared configuration, prompt construction, generation, and scoring."""
import json
import os
import re
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from utils.text_preprocess import _split_solution, compose_text  # noqa: E402

CKPT_DIR = ROOT / "ckpt"
# Two test sets, chosen with the TEST_SET environment variable (default: the original one):
#   TEST_SET=first100  test_set_final.jsonl   first 100 problems per op   -> results/generations/
#   TEST_SET=random    test_set_random.jsonl  random 100 per op (seed 0)  -> results/generations_random/
# See eval/build_random_test_set.py for why the second one exists. Results never mix between them.
TEST_SETS = {"first100": "test_set_final.jsonl", "random": "test_set_random.jsonl"}
TEST_SET_NAME = os.environ.get("TEST_SET", "first100")
if TEST_SET_NAME not in TEST_SETS:
    raise SystemExit(f"TEST_SET must be one of {sorted(TEST_SETS)}, got {TEST_SET_NAME!r}")
TEST_SET_PATH = ROOT / TEST_SETS[TEST_SET_NAME]
GEN_DIR = ROOT / "results" / ("generations" if TEST_SET_NAME == "first100" else f"generations_{TEST_SET_NAME}")

PRETRAIN_REPO = "Interplay-LM-Reasoning/extrapolation_rl"
PRETRAIN = "id2-10_0.2easy_0.3medium_0.5hard"
# Run name -> checkpoint subfolder inside PRETRAIN_REPO.
CHECKPOINTS = {
    "ar-100m_base": f"{PRETRAIN}/base",
    "ar-100m_rl-op7-10": f"{PRETRAIN}/rl/op7-10_uniform",
    "ar-100m_rl-op9-12": f"{PRETRAIN}/rl/op9-12_uniform",
    "ar-100m_rl-op11-14": f"{PRETRAIN}/rl/op11-14_uniform",
    "ar-100m_rl-op17-20": f"{PRETRAIN}/rl/op17-20_uniform",
}
BANDS = {
    "ID (2-10)": range(2, 11),
    "edge (11-14)": range(11, 15),
    "hard (15-20)": range(15, 21),
}


def make_prompt(example):
    """Question prefix in the authors' format, ending at the solution tag."""
    return compose_text(example).split("<solution>")[0] + "<solution>"


def load_test_set():
    with open(TEST_SET_PATH) as f:
        return [json.loads(line) for line in f]


def gold_answer(solution):
    return _split_solution(solution)[1] or None


def pred_answer(text):
    match = re.search(r"<answer>\s*(-?[\d\.]+)", text)
    if match:
        return match.group(1).rstrip(".")
    numbers = re.findall(r"-?\d+(?:\.\d+)?", text)
    return numbers[-1] if numbers else None


LLADA_CODE_DIR = ROOT / "model_configs" / "llada_100M"


def resolve_checkpoint(path):
    """Map a verl run directory to the merged model of its latest step; keep other paths."""
    tracker = Path(path) / "latest_checkpointed_iteration.txt"
    if not tracker.exists():
        return Path(path)
    return Path(path) / f"global_step_{tracker.read_text().strip()}" / "actor" / "huggingface"


def load_model(path):
    """Load a checkpoint in float32 and return it with the matching decoder.

    float32 is used because bfloat16 lowered AR accuracy in early tests. LLaDA checkpoints are
    loaded with the model code in LLADA_CODE_DIR, since a checkpoint may not carry that code.
    """
    config = json.loads((Path(path) / "config.json").read_text())
    if config.get("model_type") == "llada":
        from transformers.dynamic_module_utils import get_class_from_dynamic_module
        model_class = get_class_from_dynamic_module("modeling_llada.LLaDAModelLM",
                                                    str(LLADA_CODE_DIR))
        decode = decode_diffusion
    else:
        from transformers import AutoModelForCausalLM as model_class
        decode = decode_ar
    model = model_class.from_pretrained(path, torch_dtype=torch.float32)
    device = "cuda" if torch.cuda.is_available() else "cpu"  # CPU only for local rehearsals.
    return model.to(device).eval(), decode


def decode_ar(model, tok, enc, max_new_tokens=1536, temperature=0.0):
    """Left-to-right decoding up to the closing answer tag; greedy when temperature is 0."""
    sampling = {"do_sample": True, "temperature": temperature, "top_k": 0, "top_p": 1.0}
    out = model.generate(**enc, max_new_tokens=max_new_tokens, use_cache=True,
                         pad_token_id=tok.pad_token_id, stop_strings=["</answer>"], tokenizer=tok,
                         **(sampling if temperature > 0 else {"do_sample": False}))
    return out[:, enc["input_ids"].shape[1]:]


def decode_diffusion(model, tok, enc, max_new_tokens=768, block_length=32, temperature=0.0,
                     tokens_per_step=1, return_order=False):
    """Masked-diffusion decoding with LLaDA's low-confidence remasking.

    The response starts fully masked and is filled block by block from left to right
    (semi-autoregressive); within a block, each step unmasks the tokens_per_step most confident
    predictions. Predictions are greedy when temperature is 0 and Gumbel-max samples otherwise.
    Decoding stops once every response contains the closing answer tag, and positions left
    undecoded are returned as padding. The default 768-token budget covers the longest gold
    response in the test set (560 tokens); unlike AR decoding, every step attends over the whole
    budget, so a larger one slows all steps. With return_order, the step at which each response
    position was unmasked (-1 if never) is returned as well.
    Adapted from https://github.com/ML-GSAI/LLaDA/blob/main/generate.py
    """
    assert max_new_tokens % block_length == 0 and block_length % tokens_per_step == 0
    mask_id = model.config.mask_token_id
    (stop_id,) = tok("</answer>", add_special_tokens=False)["input_ids"]
    batch_size, prompt_length = enc["input_ids"].shape
    response = torch.full((batch_size, max_new_tokens), mask_id, device=enc["input_ids"].device)
    tokens = torch.cat([enc["input_ids"], response], dim=1)
    attention_mask = torch.cat([enc["attention_mask"], torch.ones_like(response)], dim=1)
    order = torch.full_like(tokens, -1)
    step = 0
    for block_end in range(prompt_length + block_length, tokens.shape[1] + 1, block_length):
        block = slice(block_end - block_length, block_end)
        for _ in range(block_length // tokens_per_step):
            # Only the current block can be unmasked, so only its logits are needed.
            logits = model(input_ids=tokens, attention_mask=attention_mask).logits[:, block].float()
            noisy = logits
            if temperature > 0:
                # The reference draws Gumbel noise in float64, since lower precision degrades samples.
                uniform = torch.rand_like(logits, dtype=torch.float64)
                noisy = logits.double() / temperature - torch.log(-torch.log(uniform))
            prediction = noisy.argmax(dim=-1)
            confidence = logits.softmax(dim=-1).gather(-1, prediction[..., None]).squeeze(-1)
            confidence = confidence.masked_fill(tokens[:, block] != mask_id, -1.0)
            position = confidence.topk(tokens_per_step, dim=1).indices
            tokens[:, block].scatter_(1, position, prediction.gather(1, position))
            order[:, block].scatter_(1, position, step)
            step += 1
        if (tokens[:, prompt_length:block_end] == stop_id).any(dim=1).all():
            break
    response = tokens[:, prompt_length:]
    response = response.masked_fill(response == mask_id, tok.pad_token_id)
    return (response, order[:, prompt_length:]) if return_order else response


@torch.no_grad()
def generate(model, decode, tok, test_set, run_name, batch_size=32):
    """Decode every problem with the given decoder and write one JSON line per generation."""
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    GEN_DIR.mkdir(parents=True, exist_ok=True)
    out_path = GEN_DIR / f"{run_name}.jsonl"
    with open(out_path, "w") as f:
        for i in range(0, len(test_set), batch_size):
            batch = test_set[i : i + batch_size]
            enc = tok([make_prompt(e) for e in batch], return_tensors="pt", padding=True,
                      return_token_type_ids=False).to(model.device)
            texts = tok.batch_decode(decode(model, tok, enc), skip_special_tokens=False)
            for e, text in zip(batch, texts):
                f.write(json.dumps({"id": e["id"], "op": e["op"], "model": run_name,
                                    "sample_idx": 0,
                                    "gen_solution_answer": "<solution>" + text}) + "\n")
            print(f"{min(i + batch_size, len(test_set))}/{len(test_set)}", flush=True)
    return out_path


def score(test_set, gen_path):
    """Return accuracy per operation band, skipping bands with no problems."""
    with open(gen_path) as f:
        gens = [json.loads(line) for line in f]
    assert len(gens) == len(test_set), f"{gen_path} has {len(gens)} of {len(test_set)} rows"
    rows = [(e["op"], pred_answer(g["gen_solution_answer"]) == gold_answer(e["solution"]))
            for e, g in zip(test_set, gens)]
    accuracy = {}
    for band, ops in BANDS.items():
        hits = [ok for op, ok in rows if op in ops]
        if hits:
            accuracy[band] = {"correct": sum(hits), "total": len(hits),
                              "accuracy": sum(hits) / len(hits)}
    return accuracy
