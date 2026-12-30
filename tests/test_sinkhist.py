"""Check of mass.HistAttend, one GPU: one PG-19 window, the per-query accumulators against each other and against MassAttend's mean
(the same FlexAttention log-sum-exps restricted to the same queries), the dense rows against FlexAttention.
  CUDA_VISIBLE_DEVICES=N PYTHONPATH=. python tests/test_sinkhist.py --model qwen3-4b [--T 8192]"""
import argparse

import torch

from lofar.heads import mass
from lofar.heads.model import HeadModel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen3-4b")
    ap.add_argument("--T", type=int, default=8192)
    a = ap.parse_args()
    from transformers import AutoTokenizer

    from lofar.eval.benchmarks.perplexity import HELDOUT16, stream_ids
    from lofar.model.spec import snapshot
    hm = HeadModel(a.model, "cuda")
    tok = AutoTokenizer.from_pretrained(snapshot(hm.entry.repo))
    ids = stream_ids(tok, a.T, 0, n_books=1, books=HELDOUT16)
    acc, ref = mass.HistAttend(hm, dense=64), []

    def attend(li, q, k, v):
        out = acc(li, q, k, v)
        _, lse = hm.attention(q, k, v, lse=True)
        _, ls = hm.attention(q, k, v, "sink", 128, lse=True)
        ref.append(torch.exp(ls[0, :, mass.HIST_FROM:].float() - lse[0, :, mass.HIST_FROM:].float()).clamp(0, 1).double().mean(-1))
        return out

    with torch.no_grad():
        hm.forward(ids, attend=attend)
    A, n = acc.acc, a.T - mass.HIST_FROM
    ref = torch.stack(ref)
    assert acc.n == n and (A["hist"].sum(-1) == n).all() and (A["count"].sum(-1) == n).all() and (A["d_count"].sum(-1) == 64).all()
    assert (A["d_dist"].sum(-1) == A["d_count"]).all()
    mean = A["sum"] / n
    e_mean = (mean - ref).abs().max().item()
    e_tot = (mean + A["dest"].sum((-1, -2)) / n - 1).abs().max().item()
    centre = (A["hist"] * (torch.arange(mass.HIST_BINS, device=mean.device) + 0.5) / mass.HIST_BINS).sum(-1) / n
    e_hist = (centre - mean).abs().max().item()
    share = A["d_share"].sum(-1) / 64
    neff = torch.exp(A["d_lneff"].sum(-1) / 64)
    print(f"[sink hist] {a.model} T {a.T}: {n} queries; mean against the reference {e_mean:.1e}; sink + destinations - 1 {e_tot:.1e}; "
          f"histogram mean against the mean {e_hist:.1e}; dense rows against FlexAttention {acc.err:.1e}; heads above 0.5: "
          f"{int((mean > 0.5).sum())}; off-sink queries {A['count'][..., 1].sum().item() / A['count'].sum().item():.3f}; "
          f"top share {share.min():.3f}-{share.max():.3f}, n_eff {neff.min():.1f}-{neff.max():.0f}")
    assert e_mean < 1e-5 and e_tot < 2e-2 and e_hist <= 0.5 / mass.HIST_BINS + 1e-9 and acc.err < 2e-2, (e_mean, e_tot, e_hist, acc.err)
    assert 0 <= share.min() and share.max() <= 1 + 1e-4 and neff.min() >= 1 - 1e-3
    print("sink hist checks passed")


if __name__ == "__main__":
    main()
