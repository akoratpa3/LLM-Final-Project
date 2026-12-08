"""Quick correctness checks for pretrain/ (CPU, ~20 s). Every line should say OK.

    python pretrain/selftest.py

1. Our AR model gives the same logits as transformers' Qwen2ForCausalLM with the same weights,
   so AR checkpoints evaluate identically in eval/evaluate.py and eval/passk.py (vLLM).
2. Save/load roundtrip is exact.
3. MDLM attention is bidirectional; AR attention is causal.
4. Left padding + position ids do not change MDLM outputs (the sampler batches prompts this way).
5. The MDLM sampler reproduces an oracle model's output exactly, for several steps-per-block settings,
   with problems finishing in different blocks.
7. diffu-GRPO's reward is the AR GRPO reward: same answer extraction as verl (checked against verl's own
   function, read from verl/dataset.py) and no credit for numbers outside the <answer> tag.
6. The recorded decoding order is right: an oracle most confident about EARLIER positions commits left to
   right; one most confident about LATER positions commits right to left inside each block.
"""
import sys
import tempfile
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pretrain.mdlm_sample import generate  # noqa: E402
from pretrain.model import Transformer, load_config, load_pretrained, save_pretrained  # noqa: E402

failures = 0


def check(ok, label, detail=""):
    global failures
    failures += 0 if ok else 1
    print(f"{'OK  ' if ok else 'FAIL'}  {label}{(' : ' + detail) if detail else ''}")


def model_checks():
    from transformers import AutoModelForCausalLM

    torch.manual_seed(0)
    cfg = load_config()
    ar = Transformer(cfg, "ar").eval()
    ids = torch.randint(10, 2196, (2, 48))
    with tempfile.TemporaryDirectory() as d, torch.no_grad():
        save_pretrained(ar, d)
        hf = AutoModelForCausalLM.from_pretrained(d, torch_dtype=torch.float32, attn_implementation="sdpa").eval()
        diff = (ar(ids) - hf(ids).logits).abs().max().item()
        check(diff < 1e-4, "AR == transformers Qwen2", f"max |diff| {diff:.1e}")
        diff = (load_pretrained(d)(ids) - ar(ids)).abs().max().item()
        check(diff == 0, "save/load roundtrip", f"max |diff| {diff:.1e}")
    mdlm = Transformer(cfg, "mdlm").eval()
    mdlm.load_state_dict(ar.state_dict())
    x = ids[:1, :20]
    x2 = x.clone()
    x2[0, -1] = (x2[0, -1] + 1) % 2000 + 10
    with torch.no_grad():
        check((mdlm(x2)[0, 0] - mdlm(x)[0, 0]).abs().max() > 0, "MDLM is bidirectional (sees later tokens)")
        check((ar(x2)[0, 0] - ar(x)[0, 0]).abs().max() == 0, "AR is causal (does not see later tokens)")
        pad = torch.cat([torch.ones(1, 5, dtype=torch.long), x], 1)
        km = torch.cat([torch.zeros(1, 5, dtype=torch.bool), torch.ones(1, 20, dtype=torch.bool)], 1)
        pos = (torch.arange(25) - 5).clamp(min=0)[None]
        diff = (mdlm(x) - mdlm(pad, key_mask=km, position_ids=pos)[:, 5:]).abs().max().item()
        check(diff < 1e-4, "MDLM left padding is invisible", f"max |diff| {diff:.1e}")


class Oracle(torch.nn.Module):
    """Predicts TARGET[p] at absolute position p (more confident earlier), and </answer> at a per-row stop
    position. Rows are identified by their padding length because finished rows leave the batch."""

    V, TARGET = 50, [10 + (p * 7) % 30 for p in range(300)]

    def __init__(self, stop_by_pads, later_first=False):
        super().__init__()
        self.w = torch.nn.Parameter(torch.zeros(1))
        self.stop = stop_by_pads
        self.sign = 1.0 if later_first else -1.0

    def forward(self, x, key_mask=None, position_ids=None):
        b, l = x.shape
        logits = torch.full((b, l, self.V), -5.0)
        for i in range(b):
            stop = self.stop[int((~key_mask[i]).sum())]
            for j in range(l):
                p = int(position_ids[i, j])
                logits[i, j, 9 if p == stop else self.TARGET[p]] = 5.0 + self.sign * 0.01 * p
        return logits


def sampler_checks():
    t = Oracle.TARGET
    prompts, stops = [t[:5], t[:12], t[:3]], [45, 82, 13]
    oracle = Oracle({12 - len(p): s for p, s in zip(prompts, stops)})
    for spb in (1, 4, 16):
        out = generate(oracle, prompts, mask_id=49, gen_length=128, block_length=16, steps_per_block=spb)
        ok = all(o == t[len(p): s] + [9] for p, s, o in zip(prompts, stops, out))
        check(ok, f"MDLM sampler matches oracle (steps/block {spb})", f"lengths {[len(o) for o in out]}")
    for later_first in (False, True):
        o = Oracle({12 - len(p): s for p, s in zip(prompts, stops)}, later_first=later_first)
        out, orders = generate(o, prompts, mask_id=49, gen_length=128, block_length=16, steps_per_block=16,
                               return_order=True)
        same = all(x == t[len(p): s] + [9] for p, s, x in zip(prompts, stops, out))
        ok = same and all(len(od) == len(x) for od, x in zip(orders, out))
        for od in orders:
            for b in range(0, len(od), 16):
                blk = od[b: b + 16]
                full = len(blk) == 16
                ok &= (blk == sorted(blk, reverse=later_first)) if full else True  # inside a block
                if b:
                    ok &= min(blk) > max(od[b - 16: b])  # blocks themselves go left to right
        check(ok, f"decoding order recorded ({'later' if later_first else 'earlier'} positions first)")
    never = Oracle({12 - len(p): 10**9 for p in prompts})
    out = generate(never, prompts, mask_id=49, gen_length=64, block_length=16, steps_per_block=8)
    check(all(len(o) == 64 for o in out), "MDLM sampler stops at gen_length without </answer>")


def reward_checks():
    from pretrain.diffu_grpo import answer_reward, verl_extract_answer, verl_gold

    cases = [" The total is 7. <answer> 7 </answer>", " lots of numbers 3 4 5 <answer> 5 </answer>",
             " no tag, last number is 7", " <answer> 7", " Answer: 7.", " <answer> 7. </answer>", "", " <answer></answer>"]
    expected = [1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0]
    got = [answer_reward(c, "7") for c in cases]
    check(got == expected, "diffu-GRPO reward = AR GRPO rule (only the tagged answer counts)", f"{got}")
    check(verl_gold({"solution": "Define A = 3. ... Answer: 7."}) == "7", "diffu-GRPO gold answer = verl's")
    # verl's own function, taken straight from verl/dataset.py (importing verl would need its training stack)
    import ast
    import re
    src = (Path(__file__).resolve().parent.parent / "verl" / "dataset.py").read_text()
    fn = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "extract_answer_flexible")
    scope = {"re": re}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), "verl/dataset.py", "exec"), scope)
    extract_answer_flexible = scope["extract_answer_flexible"]
    same = all(verl_extract_answer(c) == extract_answer_flexible(c) for c in cases + [
        "x <answer>12\nmore", "ANSWER: 4 <x>", "<answer> -3.5 </answer> tail", "Answer:\n9", "a <ANSWER> 2 </ANSWER>"])
    check(same, "diffu-GRPO answer extraction == verl's original")


if __name__ == "__main__":
    model_checks()
    sampler_checks()
    reward_checks()
    print("\nAll checks passed." if failures == 0 else f"\n{failures} check(s) failed.")
    sys.exit(1 if failures else 0)
