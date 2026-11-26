"""Generate with a masked diffusion model (MDLM), LLaDA-style semi-autoregressive block decoding.

The answer is produced in blocks of --block-length tokens, left to right. Each block starts fully
masked and is filled in over --steps-per-block denoising steps: at every step the model predicts all
masked positions in the block (seeing the prompt, the finished blocks and the block itself), and the
predictions it is most confident about are committed ("low-confidence remasking": the rest stay masked).
steps-per-block == block-length commits one token per step (most accurate, slowest).

Problems stop as soon as </answer> (or [EOS]) has been generated and are dropped from the batch.

With return_order=True it also returns, for every generated token, the denoising step at which it was
committed (0, 1, 2, ... counted across blocks). That is the decoding order used by eval/reasoning_style.py
to measure whether the model writes left to right like AR or fills in later tokens (e.g. the answer) first.
Within a block the order is the model's own choice; across blocks it is left to right by construction,
so use one block (--block-length = --gen-length) to let the model choose the order freely.
"""
import torch

PAD_ID, EOS_ID, ANSWER_END_ID = 1, 3, 9


def _transfer_counts(block_length, steps):
    base, extra = divmod(block_length, steps)
    return [base + (1 if i < extra else 0) for i in range(steps)]


@torch.no_grad()
def generate(model, prompts, mask_id, gen_length=1536, block_length=32, steps_per_block=32,
             temperature=0.0, seed=0, stop_ids=(ANSWER_END_ID, EOS_ID), return_order=False):
    """prompts: list of token-id lists. Returns one list of generated ids per prompt (stop token included),
    and with return_order=True also the commit step of each of those tokens."""
    assert gen_length % block_length == 0 and 1 <= steps_per_block <= block_length
    device = next(model.parameters()).device
    gen = torch.Generator(device=device).manual_seed(seed)
    n = len(prompts)
    plen = max(len(p) for p in prompts)
    x = torch.full((n, plen), PAD_ID, dtype=torch.long, device=device)
    for i, p in enumerate(prompts):  # left padding
        x[i, plen - len(p):] = torch.tensor(p, device=device)
    pads = torch.tensor([plen - len(p) for p in prompts], device=device)
    rows = list(range(n))  # original index of each row still generating
    outputs, orders = [None] * n, [None] * n
    order = torch.empty((n, 0), dtype=torch.long, device=device)  # commit step of each generated position
    step_no = 0
    stop = torch.tensor(stop_ids, device=device)
    banned = [PAD_ID, mask_id]
    counts = _transfer_counts(block_length, steps_per_block)

    for _ in range(gen_length // block_length):
        x = torch.cat([x, torch.full((len(rows), block_length), mask_id, dtype=torch.long, device=device)], 1)
        order = torch.cat([order, torch.full((len(rows), block_length), -1, dtype=torch.long, device=device)], 1)
        length = x.shape[1]
        key_mask = torch.arange(length, device=device)[None] >= pads[:, None]
        pos = (torch.arange(length, device=device)[None] - pads[:, None]).clamp(min=0)
        for k in counts:
            logits = model(x, key_mask=key_mask, position_ids=pos)[:, -block_length:].float()
            logits[..., banned] = float("-inf")
            probs = logits.softmax(-1)
            if temperature > 0:
                sample_probs = (logits / temperature).softmax(-1)
                x0 = torch.multinomial(sample_probs.flatten(0, 1), 1, generator=gen).view(len(rows), block_length)
            else:
                x0 = probs.argmax(-1)
            conf = probs.gather(-1, x0[..., None]).squeeze(-1)
            still_masked = x[:, -block_length:] == mask_id
            conf = conf.masked_fill(~still_masked, float("-inf"))
            pick = conf.topk(k, dim=-1).indices
            block = x[:, -block_length:]
            block.scatter_(1, pick, x0.gather(1, pick))
            x[:, -block_length:] = block
            order[:, -block_length:].scatter_(1, pick, step_no)
            step_no += 1
        generated = x[:, plen:]
        done = torch.isin(generated, stop).any(1)
        if done.any() or x.shape[1] - plen >= gen_length:
            keep = []
            for r in range(len(rows)):
                if done[r] or x.shape[1] - plen >= gen_length:
                    ids = generated[r].tolist()
                    cut = next((j for j, t in enumerate(ids) if t in stop_ids), len(ids) - 1)
                    outputs[rows[r]] = ids[: cut + 1]
                    orders[rows[r]] = order[r, : cut + 1].tolist()
                else:
                    keep.append(r)
            if not keep:
                break
            idx = torch.tensor(keep, device=device)
            x, pads, rows, order = x[idx], pads[idx], [rows[r] for r in keep], order[idx]
    return (outputs, orders) if return_order else outputs
