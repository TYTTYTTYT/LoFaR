"""Check of lofar/heads/needle.py, one GPU: the dense last-row masses of RowAttend against FlexAttention's log-sum-exps
(mass = exp(lse_region - lse_causal), the quantity of mass.py) on a passkey prompt, the regions summing to one, and the control
prompt differing from the needle prompt on the needle's span only.
  CUDA_VISIBLE_DEVICES=N PYTHONPATH=. python tests/test_needle.py --model qwen3-4b [--T 8192]"""
import argparse

import torch

from lofar.heads import needle
from lofar.heads.model import HeadModel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen3-4b")
    ap.add_argument("--T", type=int, default=8192)
    a = ap.parse_args()
    from transformers import AutoTokenizer

    from lofar.model.spec import snapshot
    hm = HeadModel(a.model, "cuda")
    tok = AutoTokenizer.from_pretrained(snapshot(hm.entry.repo))
    ids, none, (s0, s1), digit = needle.prompts(tok, a.T, a.T // 2, 71432, 0, 0)
    diff = [i for i, (x, y) in enumerate(zip(ids, none)) if x != y]
    assert len(ids) == len(none) == a.T and diff and s0 <= diff[0] and diff[-1] < s1, (len(ids), diff[:3], s0, s1)
    print(f"[prompts] T {a.T}, needle span {s0}-{s1}: {tok.decode(ids[s0:s1])!r}; control {tok.decode(none[s0:s1])!r}; "
          f"query token {tok.decode(ids[-1:])!r}, first digit {tok.decode([digit])!r}")
    acc = needle.RowAttend(hm, [(0, 1), (0, needle.SINK), (s0, s1), (a.T - needle.RECENT, a.T)])
    ref = []

    def attend(li, q, k, v):
        out = acc(li, q, k, v)
        _, lse = hm.attention(q, k, v, lse=True)
        r = [torch.exp(hm.attention(q, k, v, kind, arg, lse=True)[1][0, :, -1].float() - lse[0, :, -1].float())
             for kind, arg in (("sink", 1), ("sink", needle.SINK), ("within", needle.RECENT - 1))]
        ref.append(torch.stack(r, -1))
        return out

    with torch.no_grad():
        hm.forward(ids, attend=attend)
        m, z = needle.row_masses(hm, ids, (s0, s1))
    ref = torch.stack(ref)                                                  # (layers, H, 3): sink_1, sink_128, recent_128
    err = (acc.mass[..., [0, 1, 3]] - ref).abs().max().item()
    tot = (m[..., 1:].sum(-1) - 1).abs().max().item()
    print(f"[row] dense row against FlexAttention: max |mass difference| {err:.2e}; sink + needle + recent + rest - 1: {tot:.1e}; "
          f"needle mass max over heads {m[..., 2].max():.3f}; prediction {tok.decode([int(z.argmax())])!r}")
    assert err < 2e-2 and tot < 1e-3 and int(z.argmax()) == digit, (err, tot)
    print("needle checks passed")


if __name__ == "__main__":
    main()
