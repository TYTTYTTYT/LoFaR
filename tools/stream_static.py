"""Do streaming heads place their attention on nearby tokens by position alone, through the fast RoPE bands?
The unmodified model inside its training window, held-out PG-19 windows; heads grouped by their DuoAttention gate (per query head,
$LOFAR_OUT/heads/<model>/duoq).

  stats     per head, the logits of the nearest NEAR keys of every query, s(m, m - d) for d < NEAR, split by band group (fast: period
            under 256 tokens; slow: plane >= the model's first slow plane; mid between):
              lag_g        the mean over queries of each group's part, per lag d and window  -> the static profile r(d) = sum_g
              r2_lag       Var_d r(d) / Var_{m,d} s: the share of the near logits' variance that the lag alone explains
              tv           the mean over queries of the total variation between a query's attention over its nearest NEAR keys
                           (renormalised) and the mean such attention of the window: 0 = every query looks at the same lags
              pbar         that mean attention per lag and window
              near_mass    the share of a query's whole attention that falls on its nearest NEAR keys
              C            mu_q conj(mu_k) per plane and window (complex), the means of the un-rotated queries and keys: the
                           closed form of the static profile, r_an(d) = scale Re sum_j C_j exp(i theta_j d)
  scramble  perplexity when the chosen band group of every key gets a random phase (one per key and plane) in the chosen heads only:
            all heads, the streaming or the retrieval half, the heads with gate 0 or gate 1, random heads with the same number
            per layer as each of those, and layer-balanced sets (in every layer equally many heads from the two ends of the gates).

  CUDA_VISIBLE_DEVICES=N python tools/stream_static.py stats --model qwen3-8b [--out FILE]
  CUDA_VISIBLE_DEVICES=N python tools/stream_static.py scramble --model qwen3-8b [--out FILE]
Output: $LOFAR_OUT/stream_static/stats_<model>.npz and scramble_<model>.json unless --out is given; scramble adds to an existing file."""
import argparse, json, math, os, sys, time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lofar.paths import OUTPUTS  # noqa: E402

BF = torch.bfloat16
NEAR = 256
SLOW = {"qwen3-8b": 38, "qwen3-4b": 38, "llama3-8b-instruct": 33}       # first slow plane of the paper's analysis section


def groups(hm, model):
    """(planes,) int64: 0 fast (period under NEAR tokens), 1 mid, 2 slow."""
    period = 2 * math.pi / hm.inv.float().cpu().numpy()
    j = np.arange(len(period))
    return torch.as_tensor(np.where(period < NEAR, 0, np.where(j >= SLOW[model], 2, 1)), device=hm.device)


def windows(tok, T, n):
    from lofar.eval.benchmarks import perplexity as pp
    return [pp.stream_ids(tok, T, i, n_books=1, books=pp.HELDOUT16)[:T] for i in range(n)]


class Stats:
    def __init__(self, hm, grp, T):
        a = hm.a
        self.hm, self.T, self.P = hm, T, a.d // 2
        self.onehot = F.one_hot(grp, 3).float()                           # (planes, 3)
        cos, sin = hm.rope(T)
        ang = torch.arange(T, device=hm.device, dtype=torch.float32)[:, None] * hm.inv[None].float()
        self.unrot = torch.polar(torch.ones_like(ang), -ang)              # exp(-i theta_j p), (T, planes)
        self.rec = {k: [] for k in ("lag", "r2", "tv", "pbar", "near", "C")}

    def __call__(self, li, q, k, v):
        hm, T, P = self.hm, self.T, self.P
        out, lse = hm.attention(q, k, v, lse=True)
        H, Hk = q.shape[1], k.shape[1]
        qf, kf = q[0].float(), k[0].float().repeat_interleave(H // Hk, 0)  # (H, T, d)
        m0 = NEAR - 1                                                      # queries m0 .. T - 1 have all NEAR lags
        S = torch.empty(3, H, T - m0, NEAR, device=q.device)
        for d in range(NEAR):
            pr = qf[:, m0:] * kf[:, m0 - d:T - d]
            S[:, :, :, d] = ((pr[..., :P] + pr[..., P:]) @ self.onehot).permute(2, 0, 1) * hm.scale
        tot = S.sum(0)                                                     # (H, T', NEAR)
        lag = S.mean(2)                                                    # (3, H, NEAR)
        r = lag.sum(0)
        var = tot.var(dim=(1, 2), unbiased=False)
        self.rec["lag"].append(lag.cpu())
        self.rec["r2"].append((r.var(1, unbiased=False) / var.clamp(min=1e-12)).cpu())
        p = torch.softmax(tot, -1)
        pbar = p.mean(1)
        self.rec["pbar"].append(pbar.cpu())
        self.rec["tv"].append((0.5 * (p - pbar[:, None]).abs().sum(-1).mean(1)).cpu())
        self.rec["near"].append(torch.exp(torch.logsumexp(tot, -1) - lse[0][:, m0:].float()).mean(1).cpu())
        zq = torch.complex(qf[..., :P], qf[..., P:]) * self.unrot[None]
        zk = torch.complex(kf[..., :P], kf[..., P:]) * self.unrot[None]
        self.rec["C"].append((zq[:, m0:].mean(1) * zk.mean(1).conj()).cpu())
        return out


def cmd_stats(a):
    from transformers import AutoTokenizer
    from lofar.heads.model import HeadModel
    from lofar.model.spec import snapshot
    hm = HeadModel(a.model)
    tok = AutoTokenizer.from_pretrained(snapshot(hm.entry.repo))
    grp = groups(hm, a.model)
    out = {k: [] for k in ("lag", "r2", "tv", "pbar", "near", "C")}
    t0 = time.time()
    with torch.no_grad():
        for w, ids in enumerate(windows(tok, a.T, a.n)):
            st = Stats(hm, grp, a.T)
            hm.forward(ids, attend=st)
            for k in out:
                out[k].append(torch.stack(st.rec[k]).numpy())             # (layers, ...)
            print(f"[stats] {a.model} window {w + 1}/{a.n}: {time.time() - t0:.0f}s", flush=True)
    np.savez(a.out, group=grp.cpu().numpy(), inv=hm.inv.float().cpu().numpy(), scale=hm.scale, T=a.T, near_keys=NEAR,
             **{k: np.stack(v) for k, v in out.items()})                    # (windows, layers, ...)
    print("saved", a.out, flush=True)


class Scramble:
    """Attention with a random phase on the chosen planes of every key, in the heads of `sel` (layers, H) only."""

    def __init__(self, hm, sel, planes, T, seed=0):
        self.hm, self.sel, self.planes, self.P = hm, sel, planes, hm.a.d // 2
        g = torch.Generator(device="cpu").manual_seed(seed)
        phi = (torch.rand(T, len(planes), generator=g) * 2 * math.pi).to(hm.device)
        self.cos, self.sin = phi.cos(), phi.sin()

    def __call__(self, li, q, k, v):
        hm, sel = self.hm, self.sel[li]
        if not bool(sel.any()):
            return hm.attention(q, k, v)
        k2 = k.float().clone()
        x1, x2 = k2[..., self.planes], k2[..., self.P + self.planes]
        k2[..., self.planes] = x1 * self.cos - x2 * self.sin
        k2[..., self.P + self.planes] = x2 * self.cos + x1 * self.sin
        scr = hm.attention(q, k2.to(BF), v)
        if bool(sel.all()):
            return scr
        return torch.where(sel.view(1, -1, 1, 1), scr, hm.attention(q, k, v))


def matched(sel, rng):
    """Random heads with the same number per layer as `sel`."""
    out = np.zeros_like(sel)
    for l in range(sel.shape[0]):
        out[l, rng.choice(sel.shape[1], int(sel[l].sum()), replace=False)] = True
    return out


def cmd_scramble(a):
    from transformers import AutoTokenizer
    from lofar.heads import duo
    from lofar.heads.model import HeadModel
    from lofar.model.spec import snapshot
    hm = HeadModel(a.model)
    tok = AutoTokenizer.from_pretrained(snapshot(hm.entry.repo))
    grp = groups(hm, a.model)
    g = duo.load(os.path.join(OUTPUTS, "heads", a.model, "duoq"))
    half = duo.sparsify(g, 0.5).astype(bool)
    g0, g1 = g <= 1e-6, g >= 0.9999
    rng = np.random.default_rng(0)
    sets = [("none", np.zeros_like(half)), ("all", np.ones_like(half)), ("streaming half", ~half), ("retrieval half", half),
            ("gate 0", g0), ("gate 1", g1)]
    for name, s in (("gate 0", g0), ("gate 1", g1)):
        sets += [(f"random, layers as {name}, seed {i}", matched(s, rng)) for i in range(3)]
    # the same number of heads in every layer from either side: the k_l lowest gates against the k_l highest, k_l = the smaller of the
    # layer's streaming and retrieval counts (the two sets then have the same number of heads at every depth)
    lo, hi = np.zeros_like(half), np.zeros_like(half)
    tie = np.random.default_rng(1).random(g.shape) * 1e-6
    for l in range(g.shape[0]):
        k = int(min(half[l].sum(), (~half[l]).sum()))
        order = np.argsort(g[l] + tie[l])
        lo[l, order[:k]] = True; hi[l, order[len(order) - k:]] = True
    sets += [("layer-balanced streaming", lo), ("layer-balanced retrieval", hi)]
    ids_all = windows(tok, a.T, a.n)
    res = json.load(open(a.out)) if os.path.exists(a.out) else {}
    t0 = time.time()
    with torch.no_grad():
        for band, gi in (("fast", 0), ("mid", 1), ("slow", 2)):
            planes = torch.nonzero(grp == gi)[:, 0]
            for name, s in sets:
                key = f"{band} | {name}"
                if key in res or (name == "none" and band != "fast"):
                    continue
                sel = torch.as_tensor(s, device=hm.device)
                nll = []
                for ids in ids_all:
                    h = hm.forward(ids[:-1], attend=Scramble(hm, sel, planes, a.T - 1))
                    tgt = torch.as_tensor(ids[1:], device=hm.device)
                    nll.append(torch.cat([F.cross_entropy(hm.logits(h[i:i + 4096]).float(), tgt[i:i + 4096], reduction="none")
                                          for i in range(0, h.shape[0], 4096)])[a.skip:].mean().item())
                res[key] = dict(heads=int(s.sum()), planes=int(len(planes)), nll=nll, ppl=math.exp(float(np.mean(nll))),
                                overlap_gate0=int((s & g0).sum()), overlap_gate1=int((s & g1).sum()))
                print(f"[scramble] {a.model} {key}: {res[key]['heads']} heads, ppl {res[key]['ppl']:.2f}  ({time.time() - t0:.0f}s)", flush=True)
                json.dump(res, open(a.out, "w"), indent=1)
    print("saved", a.out, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["stats", "scramble"])
    ap.add_argument("--model", default="qwen3-8b")
    ap.add_argument("--out", default=None, help="default: $LOFAR_OUT/stream_static/stats_<model>.npz, scramble_<model>.json")
    ap.add_argument("--T", type=int, default=8192); ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--skip", type=int, default=1024, help="scramble: positions left out of the perplexity")
    a = ap.parse_args()
    a.out = a.out or os.path.join(OUTPUTS, "stream_static", f"{a.cmd}_{a.model}." + ("npz" if a.cmd == "stats" else "json"))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    {"stats": cmd_stats, "scramble": cmd_scramble}[a.cmd](a)
