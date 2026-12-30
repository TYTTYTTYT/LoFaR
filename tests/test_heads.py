"""Head analysis checks (lofar/heads), one GPU:
  1. the block-streaming mask equals Block-Sparse-Attention's reference (block_sparse_tests/.../utils.py generate_streaming_mask:
     query block i sees key blocks [i + 1 - local, i + 1) and the first `sink` blocks, causal inside), and the masks of mass.py
  2. FlexAttention's log-sum-exp is a natural logarithm (against a dense softmax), so mass = exp(lse_region - lse_causal)
  3. HeadModel against the engine (plain RoPE): per-token NLL of a held-out PG-19 window
  4. DuoAttention: gates at 1 give the teacher bit for bit, gates at 0 the pure streaming forward; one training step reaches every gate
  5. the BookSum data: lengths, labels, the needles in order
  CUDA_VISIBLE_DEVICES=N PYTHONPATH=. python tests/test_heads.py --model qwen3-4b [--T 4096]"""
import argparse
import gc

import torch
from torch.nn.attention.flex_attention import create_mask

from lofar.heads import model as hmod


def reference_streaming(T, sink_blocks, local_blocks, block=128):
    nb = (T + block - 1) // block
    allowed = torch.zeros(nb, nb, dtype=torch.bool)
    for i in range(nb):
        allowed[i, max(i + 1 - local_blocks, 0):i + 1] = True
        allowed[i, :sink_blocks] = True
    tok = allowed.repeat_interleave(block, 0).repeat_interleave(block, 1)[:T, :T]
    return tok & torch.ones(T, T, dtype=torch.bool).tril()


def check_masks(device):
    T = 1000
    for sb, lb in ((1, 2), (1, 3), (2, 1)):
        m = create_mask(hmod.block_streaming(sb, lb), 1, 1, T, T, device=device)[0, 0].cpu()
        assert torch.equal(m, reference_streaming(T, sb, lb)), (sb, lb)
    q, k = torch.arange(T)[:, None], torch.arange(T)[None]
    for d in (0, 5, 300):
        assert torch.equal(create_mask(hmod.within(d), 1, 1, T, T, device=device)[0, 0].cpu(), (k <= q) & (q - k <= d))
    assert torch.equal(create_mask(hmod.sink(7), 1, 1, T, T, device=device)[0, 0].cpu(), (k <= q) & (k < 7))
    assert torch.equal(create_mask(hmod.streaming(4, 16), 1, 1, T, T, device=device)[0, 0].cpu(), (k <= q) & ((k < 4) | (q - k < 16)))
    print("[masks] block streaming = Block-Sparse-Attention's reference; within, sink, token streaming as defined")


def check_lse(device):
    torch.manual_seed(0)
    T, H, Hk, d = 384, 4, 2, 64
    q, k, v = (torch.randn(1, h, T, d, device=device, dtype=hmod.BF) for h in (H, Hk, Hk))
    bm = torch.nn.attention.flex_attention.create_block_mask(hmod.within(100), None, None, T, T, device=device)
    _, lse = hmod._flex(q, k, v, block_mask=bm, scale=d ** -0.5, enable_gqa=True, return_lse=True)
    s = (q.float() @ k.float().repeat_interleave(H // Hk, 1).transpose(-1, -2)) * d ** -0.5
    i, j = torch.arange(T, device=device)[:, None], torch.arange(T, device=device)[None]
    ref = s.masked_fill(~((j <= i) & (i - j <= 100)), float("-inf")).logsumexp(-1)
    err = (lse.float() - ref).abs().max().item()
    assert err < 2e-2, err
    print(f"[lse] natural log-sum-exp, max |error| {err:.2e}")


def engine_nll(model, ids):
    from lofar.eval import teacher
    eng, method, tok, g = teacher.load(dict(model=model, method="plain", options={}, arena_gb=8), len(ids) + 4096)
    x = g.forward(ids, nll=True).float().cpu()
    del eng, method, g
    gc.collect()
    torch.cuda.empty_cache()
    return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen3-4b")
    ap.add_argument("--T", type=int, default=4096)
    a = ap.parse_args()
    dev = "cuda"
    check_masks(dev)
    check_lse(dev)

    from transformers import AutoTokenizer

    from lofar.eval.benchmarks.perplexity import HELDOUT16, stream_ids
    from lofar.model.registry import entry
    from lofar.model.spec import snapshot
    tok = AutoTokenizer.from_pretrained(snapshot(entry(a.model).repo))
    ids = stream_ids(tok, a.T, 0, n_books=1, books=HELDOUT16)
    ref = engine_nll(a.model, ids)

    hm = hmod.HeadModel(a.model, dev)
    ours = hm.nll(ids).cpu()
    n = min(len(ref), len(ours))
    ref, ours = ref[-n:], ours[-n:]
    dm, da = (ours.mean() - ref.mean()).item(), (ours - ref).abs().mean().item()
    print(f"[nll] {a.model} T {a.T}: engine {ref.mean():.4f}, HeadModel {ours.mean():.4f} (mean diff {dm:+.4f}, mean |diff| {da:.4f}, "
          f"max |diff| {(ours - ref).abs().max():.3f})")
    assert abs(dm) < 0.01 and da < 0.05, (dm, da)

    from lofar.heads.duo import Duo
    from lofar.heads.duo_data import MultiPasskey
    duo = Duo(hm)
    mask = torch.zeros(len(ids), dtype=torch.bool, device=dev)
    mask[-512:] = True
    ht, hs = duo.hidden(ids, mask)
    assert torch.equal(ht, hs.detach()), (ht - hs).abs().max()
    with torch.no_grad():
        duo.gates.zero_()
        _, hs0 = duo.hidden(ids, mask)
        h_stream = hm.final_norm(hm.forward(ids, attend=lambda li, q, k, v: hm.attention(q, k, v, duo.kind, *duo.args))[mask]).float()
    e0 = (hs0 - h_stream).abs().max().item()
    print(f"[duo] gates 1: student = teacher bit for bit; gates 0: student vs streaming forward max |diff| {e0:.3g}")
    assert e0 < 1e-2 * h_stream.abs().max().item(), e0

    data = MultiPasskey(tok, context_length_min=1000, context_length_max=a.T, context_lengths_num_intervals=5)
    s = data[4]
    lab = [t for t in s["labels"] if t != -100]
    qa = tok.decode(lab)
    assert len(s["input_ids"]) % 16 == 0 and len(s["input_ids"]) <= a.T and qa.count("Passkey: ") == 10, qa[:300]
    body = tok.decode(s["input_ids"][: len(s["input_ids"]) - len(lab)])
    order = [body.find(f"it's the {o} passkey") for o in ("first", "second", "third", "tenth")]
    assert all(x >= 0 for x in order) and order == sorted(order), order
    print(f"[data] {len(data)} lengths, sample of {len(s['input_ids'])} tokens, {len(lab)} label tokens, needles in order")

    duo = Duo(hm)
    duo.gates.data.fill_(0.5)
    distill, reg = duo.losses(s["input_ids"], s["labels"])
    (distill + 0.05 * reg).backward()
    g = duo.gates.grad
    print(f"[duo] one step: distill {distill.item():.4f}, reg {reg.item():.3f}, gates with a gradient {(g != 0).sum().item()}/{g.numel()}, "
          f"peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB")
    assert (g != 0).float().mean() > 0.9
    print("all head-analysis checks passed")


if __name__ == "__main__":
    main()
