"""Static heads: is the distance profile of their fixed attention pattern fitted from data, or does RoPE already give it?

Some heads attend almost by position alone, and their attention can be replaced by a fixed pattern that no longer reads the
query-key product (Li et al., 2026).  The pattern is P_hat = row-softmax(alpha[j] + rho[i - j]), an absolute-position term alpha
and a relative-distance term rho, both fitted to the mean attention of the head by a convex maximum-likelihood problem.

Our analysis gives the same distance term in closed form, with nothing fitted:

    rho(D) = scale * Re sum_p C_p exp(i theta_p D),      C_p = mean_m zq_p(m) * conj(mean_n zk_p(n)),

where zq_p, zk_p are the un-rotated query and key of rotary plane p as complex numbers and theta_p is its angle, i.e. the score
of Section 3 with the query and the key replaced by their means over positions.  This script compares the two on the same heads:

  stats  the per-head statistics on PG-19 windows (the tuning books): the variance of the attention across inputs that selects the
         heads, the sufficient statistics of the fit (the column sums c and the diagonal sums d of the mean attention), and C.
  ppl    perplexity on held-out PG-19 windows with the selected heads replaced, one condition at a time:
           none    unmodified, through the same explicit attention path, so the numbers are comparable
           fitted  alpha and rho both fitted              (the pattern of Li et al.)
           closed  rho from the closed form, alpha fitted for it

The three conditions are the three rows of the paper's table; --rates gives its columns, the share of all heads replaced.

  CUDA_VISIBLE_DEVICES=0 python tools/static_prior/static_prior.py stats --model qwen3-8b
  CUDA_VISIBLE_DEVICES=0 python tools/static_prior/static_prior.py ppl   --model qwen3-8b
  python tools/static_prior/table.py                      # the table of the paper from the two models' results

Results go to $LOFAR_OUT/static_prior (default <repo>/outputs/static_prior).  The protocol is the training-free replacement of
Li et al.: windows of 512 tokens, 64 of them for the statistics, 128 held-out ones for the perplexity.  A run takes about half an
hour per model on one 80 GiB GPU, most of it in the fit.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from lofar.paths import OUTPUTS  # noqa: E402

CONDS = ["none", "fitted", "closed"]


def windows(tok, T, n, held):
    """n windows of T tokens, each beginning with BOS so that the attention sink sits at position 0 in every one of them:
    contiguous, non-overlapping chunks of the PG-19 books, the tuning books for the statistics and the held-out ones for the
    perplexity."""
    import pandas as pd
    from lofar.eval.benchmarks import perplexity as pp
    books = pp.HELDOUT16 if held else pp.XLONG
    nb = len(pd.read_parquet(books))
    per = -(-n // nb)                                                # windows per book
    bos = [tok.bos_token_id] if tok.bos_token_id is not None else []
    body = T - len(bos)
    out = []
    for b in range(nb):
        s = pp.stream_ids(tok, body * per + len(bos), b, n_books=1, books=books)[len(bos):]
        out += [bos + s[k * body:(k + 1) * body] for k in range(per)]
    assert all(len(w) == T for w in out[:n]), "short window"
    return out[:n]


def causal(T, device):
    i = torch.arange(T, device=device)
    return i[:, None] >= i[None, :]                                  # True where a key may be attended


# ---- 1. the statistics the heads are selected and the pattern is fitted from -----------------------------------------------------
class Capture:
    """attend hook: the ordinary attention, computed explicitly, with per-head statistics accumulated on the way."""

    def __init__(self, hm, T, accum="cuda"):
        a = hm.a
        self.hm, self.T, self.P = hm, T, a.d // 2
        self.mask = ~causal(T, hm.device)                            # True where masked out
        self.sumP = torch.zeros(a.layers, a.H, T, T, dtype=torch.float32, device=accum)
        self.sumP2 = torch.zeros(a.layers, a.H, dtype=torch.float64, device=accum)
        self.sumC = torch.zeros(a.layers, a.H, self.P, dtype=torch.complex64)
        self.n = 0
        ang = torch.arange(T, device=hm.device, dtype=torch.float32)[:, None] * hm.inv[None].float()
        self.unrot = torch.polar(torch.ones_like(ang), -ang)         # exp(-i theta_p m), (T, planes)

    def __call__(self, li, q, k, v):
        hm, T, P = self.hm, self.T, self.P
        H, Hk = q.shape[1], k.shape[1]
        kk, vv = (t[0].repeat_interleave(H // Hk, 0) for t in (k, v))
        w = (q[0].float() @ kk.float().transpose(-1, -2)) * hm.scale            # (H, T, T) fp32
        w.masked_fill_(self.mask, float("-inf"))
        w.sub_(w.amax(-1, keepdim=True)).exp_()                                 # in-place softmax: one (H, T, T) tensor
        w.div_(w.sum(-1, keepdim=True))
        out = (w.to(vv.dtype) @ vv)[None]
        self.sumP[li] += w.to(self.sumP.device)
        self.sumP2[li] += (w * w).sum((-1, -2), dtype=torch.float64).to(self.sumP2.device)
        qf, kf = q[0].float(), kk.float()
        zq = torch.complex(qf[..., :P], qf[..., P:]) * self.unrot[None]
        zk = torch.complex(kf[..., :P], kf[..., P:]) * self.unrot[None]
        self.sumC[li] += (zq.mean(1) * zk.mean(1).conj()).cpu()
        if li == self.hm.a.layers - 1:
            self.n += 1
        return out


def cmd_stats(a):
    from transformers import AutoTokenizer
    from lofar.heads.model import HeadModel
    from lofar.model.spec import snapshot
    hm = HeadModel(a.model)
    tok = AutoTokenizer.from_pretrained(snapshot(hm.entry.repo))
    cap = Capture(hm, a.T, a.accum)
    t0 = time.time()
    with torch.no_grad():
        for w, ids in enumerate(windows(tok, a.T, a.n, held=False)):
            hm.forward(ids, attend=cap)
            if (w + 1) % 8 == 0 or w + 1 == a.n:
                print(f"[stats] {a.model} window {w + 1}/{a.n}  {time.time() - t0:.0f}s "
                      f"({torch.cuda.max_memory_allocated() / 2**30:.0f} GiB peak)", flush=True)
    n, T = cap.n, a.T
    L, H = cap.sumP.shape[:2]
    Pbar = cap.sumP.div_(n)                                                    # (L, H, T, T), in place: no second copy
    # the heads are ranked by the variance of the attention across inputs at every position, averaged over the whole T x T matrix
    sq = torch.empty(L, H, dtype=torch.float64, device=Pbar.device)
    for li in range(L):
        sq[li] = (Pbar[li] ** 2).sum((-1, -2), dtype=torch.float64)
    var = ((cap.sumP2 - n * sq) / max(n - 1, 1) / T ** 2).clamp_(min=0)        # unbiased, as their estimator
    c = Pbar.sum(-2)                                                           # (L, H, T) column sums of the mean attention
    idx = torch.arange(T, device=Pbar.device)
    dist = (idx[:, None] - idx[None, :]).clamp(min=0).reshape(-1)
    d = torch.zeros(L, H, T, device=Pbar.device, dtype=Pbar.dtype)
    for li in range(L):                                                        # diagonal sums, one layer at a time
        d[li].index_add_(-1, dist, Pbar[li].reshape(H, -1))
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    np.savez(a.out, var=var.cpu().numpy(), c=c.cpu().numpy(), d=d.cpu().numpy(), C=(cap.sumC / n).numpy(),
             inv=hm.inv.float().cpu().numpy(), scale=hm.scale, T=T, n=n)
    print(f"saved {a.out}: var {tuple(var.shape)}, c {tuple(c.shape)}, d {tuple(d.shape)}", flush=True)


# ---- 2. the two distance profiles -------------------------------------------------------------------------------------------
def fit_alpha_rho(c, d, mask, steps=400, lr=0.05, rho0=None, fit_rho=True, chunk=64):
    """The convex maximum-likelihood fit of P_hat = row-softmax(alpha[j] + rho[i - j]) from the sufficient statistics alone, with
    the objective, the initialisation and the Adam settings of Li et al. (2026):

        CE(alpha, rho) = ( sum_i logZ_i - <c, alpha> - <d, rho> ) / T,    logZ_i = logsumexp_{j <= i}(alpha[j] + rho[i - j]).

    Its gradients are the expected sufficient statistics minus the observed ones, so we write them out instead of letting autograd
    differentiate through the (N, T, T) gather: that is fifteen times faster at T = 4096 and gives the same fit.

        dCE/dalpha[j] = sum_i P_hat[i, j] - c[j],    dCE/drho[D] = sum_{i - j = D} P_hat[i, j] - d[D].

    With fit_rho=False, rho stays at rho0 and only alpha is fitted, which is the fair way to give the closed-form rho the same
    absolute-position term.  In chunks of heads: the (N, T, T) logits of the whole selection do not fit at once."""
    N, T = c.shape
    dev = c.device
    idx = torch.arange(T, device=dev)
    dist = (idx.view(-1, 1) - idx.view(1, -1)).clamp(min=0)
    flat = dist.reshape(-1)
    neg = torch.where(mask, torch.zeros((), device=dev), torch.full((), float("-inf"), device=dev))
    dcnt = (T - idx).clamp_min(1).float()
    A, R, losses = [], [], []
    for i in range(0, N, chunk):
        cc, dd = c[i:i + chunk], d[i:i + chunk]
        n = cc.shape[0]
        alpha = torch.zeros(n, T, device=dev)
        rho = ((dd / dcnt).clamp_min(1e-9).log() if rho0 is None else rho0[i:i + chunk]).clone()
        ps = [alpha, rho] if fit_rho else [alpha]
        for t in ps:
            t.grad = torch.zeros_like(t)
        opt = torch.optim.Adam(ps, lr=lr)
        for _ in range(steps):
            L = alpha[:, None, :] + rho[:, dist] + neg
            z = torch.logsumexp(L, dim=-1, keepdim=True)
            L.sub_(z).exp_()                                           # P_hat, in place
            loss = ((z.squeeze(-1).sum(-1) - (cc * alpha).sum(-1) - (dd * rho).sum(-1)) / T).mean()
            alpha.grad.copy_((L.sum(-2) - cc) / T / n)
            if fit_rho:
                g = torch.zeros_like(rho)
                g.index_add_(-1, flat, L.reshape(n, -1))
                rho.grad.copy_((g - dd) / T / n)
            opt.step()
        A.append(alpha); R.append(rho); losses.append(float(loss))
    return torch.cat(A), torch.cat(R), float(np.mean(losses))


def rho_closed_form(C, inv, scale, T, device):
    """rho(D) = scale * Re sum_p C_p exp(i theta_p D), the closed form of the analysis.  C: (N, planes) complex."""
    D = torch.arange(T, device=device, dtype=torch.float32)
    ph = torch.polar(torch.ones(T, len(inv), device=device), D[:, None] * inv[None].to(device))   # (T, planes)
    return (scale * (C.to(device)[:, None, :] * ph[None]).sum(-1).real)                           # (N, T)


# ---- 3. perplexity with the selected heads replaced ---------------------------------------------------------------------------
class Freeze:
    """attend hook: explicit attention; in the selected heads the logits are replaced by alpha[j] + rho[i - j]."""

    def __init__(self, hm, T, sel, prior):
        self.hm, self.T = hm, T
        self.mask = ~causal(T, hm.device)
        self.sel, self.prior = sel, prior                        # prior: {(layer, head): (alpha, rho)}, None for no replacement
        idx = torch.arange(T, device=hm.device)
        self.dist = (idx[:, None] - idx[None, :]).clamp(min=0)

    def __call__(self, li, q, k, v):
        hm = self.hm
        H, Hk = q.shape[1], k.shape[1]
        kk, vv = (t[0].repeat_interleave(H // Hk, 0) for t in (k, v))
        w = (q[0].float() @ kk.float().transpose(-1, -2)) * hm.scale
        if self.prior is not None:
            for h in torch.nonzero(self.sel[li]).flatten().tolist():
                al, rh = self.prior[(li, h)]
                w[h] = (al[None, :] if al is not None else 0) + rh[self.dist]
        w.masked_fill_(self.mask, float("-inf"))
        w.sub_(w.amax(-1, keepdim=True)).exp_()
        w.div_(w.sum(-1, keepdim=True))
        return (w.to(vv.dtype) @ vv)[None]


def cmd_ppl(a):
    from transformers import AutoTokenizer
    from lofar.heads.model import HeadModel
    from lofar.model.spec import snapshot
    z = np.load(a.stats)
    T = int(z["T"])
    assert T == a.T, f"the statistics are for T = {T}"
    hm = HeadModel(a.model)
    tok = AutoTokenizer.from_pretrained(snapshot(hm.entry.repo))
    dev = hm.device
    var = torch.as_tensor(z["var"])
    L, H = var.shape
    top = max(a.rates)
    flat = torch.argsort(var.flatten())[:int(top * L * H)]            # the globally lowest-variance heads, as their selection
    sel = torch.zeros(L * H, dtype=torch.bool)
    sel[flat] = True
    sel = sel.view(L, H)
    pairs = [(int(i // H), int(i % H)) for i in flat.tolist()]
    print(f"selected {len(pairs)} of {L * H} heads ({top:.0%}), layers {sorted(set(p[0] for p in pairs))[:6]}...", flush=True)

    mask = causal(T, dev)
    c = torch.as_tensor(z["c"], device=dev)[sel]
    d = torch.as_tensor(z["d"], device=dev)[sel]
    C = torch.as_tensor(z["C"])[sel]
    rho_ours = rho_closed_form(C, torch.as_tensor(z["inv"]), float(z["scale"]), T, dev)
    priors = {}
    t0 = time.time()
    for name in ("fitted", "closed"):
        if name not in a.conds:
            continue
        if name == "fitted":
            al, rh, loss = fit_alpha_rho(c, d, mask, steps=a.steps)
        else:
            al, rh, loss = fit_alpha_rho(c, d, mask, steps=a.steps, rho0=rho_ours, fit_rho=False)
        priors[name] = {(li, h): (al[i], rh[i]) for i, (li, h) in enumerate(pairs)}
        print(f"[fit] {name}: cross-entropy to the mean attention {loss:.4f}  {time.time() - t0:.0f}s", flush=True)

    res = json.load(open(a.out)) if os.path.exists(a.out) else {}
    ids_all = windows(tok, T + 1, a.n, held=True)                     # one token more: the perplexity of T targets
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with torch.no_grad():
        for rate in a.rates:
            keep = pairs[:int(rate * L * H)]                          # a prefix of the ranking: one fit serves every rate
            sel_r = torch.zeros(L, H, dtype=torch.bool)
            for li, h in keep:
                sel_r[li, h] = True
            for name in a.conds:
                key = name if name == "none" else f"{name}@{rate:g}"
                if key in res and not a.redo:
                    print(f"[ppl] {key}: done already ({res[key]['ppl']:.3f})", flush=True)
                    continue
                hook = Freeze(hm, T, sel_r, None if name == "none" else priors[name])
                nll = []
                for ids in ids_all:
                    h = hm.forward(ids[:-1], attend=hook)
                    tgt = torch.as_tensor(ids[1:], device=dev)
                    nll.append(torch.cat([F.cross_entropy(hm.logits(h[i:i + 2048]).float(), tgt[i:i + 2048], reduction="none")
                                          for i in range(0, h.shape[0], 2048)]).mean().item())
                res[key] = {"ppl": float(np.exp(np.mean(nll))), "nll": float(np.mean(nll)), "windows": len(nll),
                            "heads": int(sel_r.sum()), "rate": rate}
                print(f"[ppl] {key}: {res[key]['ppl']:.3f}  ({int(sel_r.sum())} heads, {time.time() - t0:.0f}s)", flush=True)
                json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps(res, indent=1), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=["stats", "ppl"])
    ap.add_argument("--model", default="qwen3-8b", help="a dense model of the registry (the paper: qwen3-8b, llama3-8b-instruct)")
    ap.add_argument("--out", help="default: $LOFAR_OUT/static_prior/<stats|ppl>_<model>.<npz|json>")
    ap.add_argument("--stats", help="ppl: the npz of the stats command (default: the same folder)")
    ap.add_argument("--T", type=int, default=512, help="context of the selection and of the perplexity")
    ap.add_argument("--n", type=int, help="windows (default: 64 for stats, 128 for ppl)")
    ap.add_argument("--rates", default="0.01,0.02,0.05,0.1", help="shares of all heads replaced: the columns of the table")
    ap.add_argument("--steps", type=int, default=400, help="Adam steps of the fit")
    ap.add_argument("--accum", default="cuda", help="stats: where the (layers, heads, T, T) accumulator lives")
    ap.add_argument("--conds", default=",".join(CONDS))
    ap.add_argument("--redo", action="store_true", help="recompute cells that the result file already holds")
    a = ap.parse_args()
    a.conds = a.conds.split(",")
    a.rates = sorted(float(x) for x in a.rates.split(","))
    a.n = a.n or (64 if a.cmd == "stats" else 128)
    root = os.path.join(OUTPUTS, "static_prior")
    a.out = a.out or os.path.join(root, f"{a.cmd}_{a.model.replace('/', '_')}.{'npz' if a.cmd == 'stats' else 'json'}")
    a.stats = a.stats or os.path.join(root, f"stats_{a.model.replace('/', '_')}.npz")
    {"stats": cmd_stats, "ppl": cmd_ppl}[a.cmd](a)
