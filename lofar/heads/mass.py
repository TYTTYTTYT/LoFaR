"""How far each head looks: the share of a head's attention that falls inside a region of keys, per query head, on the native model.

For a query at position i and a key region R (keys within distance d, the first n sink keys, DuoAttention's streaming mask), the mass
is sum_{j in R} p_ij = exp(lse_R(i) - lse_causal(i)), the two FlexAttention log-sum-exps of the same scores (natural logarithms).
A head's number is the mean over the queries for which the region is not the whole causal row (i > d for `within d`, i >= n for
`sink n`, i >= sink + recent for the streaming masks), over the 16 held-out books of pg19_heldout16 (one book per window of T
tokens), T = 32768 by default (Qwen3's trained length).

Output $LOFAR_OUT/heads/<model>/mass.json: regions, per region a (layers, heads) mean mass and the query count.

run_hist(): the same sink mass per query instead of its mean (is a sink-dominated head a switch, on the sink for most queries and
off it for the others, or does it keep a constant share there?), see HistAttend.  Output sink_hist.npz / .json.

report_hist(): that per-query sink mass over sets of heads (all, sink-dominated, the passkey retrieval heads of needle.py): how the
queries spread between on and off the sink, and where the mass goes on the queries that leave it.  Result sink_hist_report.json."""
import json
import os
import time

import numpy as np
import torch

from lofar.heads.model import HeadModel
from lofar.paths import OUTPUTS

DISTANCES = (128, 256, 512, 1024, 2048, 4096, 8192, 16384)
REGIONS = tuple(("within", d) for d in DISTANCES) + (("sink", 128), ("streaming", 128, 256), ("block_streaming", 1, 2))


def out_path(model, root=OUTPUTS):
    return os.path.join(root, "heads", model, "mass.json")


def first_query(region):
    kind, *args = region
    if kind == "within":
        return args[0] + 1
    if kind == "sink":
        return args[0]
    return 128 + 256                       # both streaming masks with sink 128 and recent 256 (block: 1 sink and 2 local blocks)


def name(region):
    return "_".join(str(x) for x in region)


class MassAttend:
    """attend() for HeadModel.forward: plain causal attention (the forward stays the native model's), with the per-head masses of every
    region accumulated on the side."""

    def __init__(self, hm, regions=REGIONS):
        self.hm, self.regions = hm, regions
        a = hm.a
        self.sum = {r: torch.zeros(a.layers, a.H, dtype=torch.float64, device=hm.device) for r in regions}
        self.count = {r: 0 for r in regions}

    def __call__(self, li, q, k, v):
        hm = self.hm
        out, lse = hm.attention(q, k, v, lse=True)
        T = q.shape[2]
        for r in self.regions:
            i0 = first_query(r)
            if i0 >= T:
                continue
            _, lse_r = hm.attention(q, k, v, r[0], *r[1:], lse=True)
            m = torch.exp(lse_r[0, :, i0:].float() - lse[0, :, i0:].float())         # (H, T - i0)
            self.sum[r][li] += m.sum(-1).double()
            if li == 0:
                self.count[r] += T - i0
        return out


def run(model, T=32768, books=16, root=OUTPUTS, device="cuda", log=print):
    from transformers import AutoTokenizer

    from lofar.eval.benchmarks.perplexity import HELDOUT16, stream_ids
    from lofar.model.spec import snapshot
    hm = HeadModel(model, device)
    tok = AutoTokenizer.from_pretrained(snapshot(hm.entry.repo))
    acc = MassAttend(hm)
    t0 = time.time()
    with torch.no_grad():
        for b in range(books):
            hm.forward(stream_ids(tok, T, b, n_books=1, books=HELDOUT16), attend=acc)
            log(f"[mass] {model} book {b + 1}/{books} {time.time() - t0:.0f}s")
    assert all(acc.count[r] > 0 for r in REGIONS), f"no query counted: {acc.count}"
    res = dict(model=model, T=T, books=books, stream="pg19_heldout16", regions=[name(r) for r in REGIONS],
               mass={name(r): (acc.sum[r] / max(acc.count[r], 1)).tolist() for r in REGIONS},
               queries={name(r): acc.count[r] for r in REGIONS}, seconds=round(time.time() - t0))
    p = out_path(model, root)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    json.dump(res, open(p + ".tmp", "w"))
    os.replace(p + ".tmp", p)
    return p


def load(model, root=OUTPUTS):
    return json.load(open(out_path(model, root)))


# ---- the sink mass per query -----------------------------------------------------------------------------------------------------------
HIST_BINS = 20
HIST_FROM = 4096 + 128          # first query: from here the 128 sinks and the keys within 4096 of the query share no key
RELEASE = 0.5                   # a query is "off the sink" when its sink mass is below this
DEST = ("within_128", "129_4096", "beyond_4096")
HIST_KEYS = ("hist", "sum", "sumsq", "count", "dest", "d_count", "d_top", "d_share", "d_lneff", "d_dist")


def hist_path(model, root=OUTPUTS, ext="npz"):
    return os.path.join(root, "heads", model, f"sink_hist.{ext}")


class HistAttend:
    """attend() for HeadModel.forward: plain causal attention; on the side, for every query i >= HIST_FROM and every head, the sink
    mass s_i (first 128 keys), accumulated as
      hist (L, H, HIST_BINS) counts of s_i over [0, 1];  sum, sumsq (L, H) of s_i;
      count (L, H, 2) queries by state (0: s_i >= RELEASE, on the sink; 1: off it);
      dest (L, H, 2, 3) summed mass by state on DEST: the query and the 128 keys before it, keys 129..4096 back, keys farther back
          that are not sinks (s_i and the three add up to one).
    And for `dense` evenly spaced queries of every window the full attention row (float32), for what the non-sink mass looks like:
      d_count (L, H, 2); d_top the largest non-sink probability; d_share that probability over the non-sink mass; d_lneff the
      entropy (nats) of the non-sink distribution, exp = effective number of keys; d_dist (L, H, 2, 3) counts of the largest
      non-sink key's distance class (DEST).  `err`: max |dense sink mass - FlexAttention's| over all of them."""

    def __init__(self, hm, dense=256):
        self.hm, self.dense, self.n, self.err = hm, dense, 0, 0.0
        L, H = hm.a.layers, hm.a.H
        z = lambda *shape: torch.zeros(L, H, *shape, dtype=torch.float64, device=hm.device)
        self.acc = dict(hist=z(HIST_BINS), sum=z(), sumsq=z(), count=z(2), dest=z(2, 3), d_count=z(2), d_top=z(2), d_share=z(2),
                        d_lneff=z(2), d_dist=z(2, 3))

    def __call__(self, li, q, k, v):
        hm, A, i0 = self.hm, self.acc, HIST_FROM
        out, lse = hm.attention(q, k, v, lse=True)
        T = q.shape[2]
        assert T > i0 + self.dense, f"window of {T} tokens is too short"
        base = lse[0, :, i0:].float()
        m = [torch.exp(hm.attention(q, k, v, kind, arg, lse=True)[1][0, :, i0:].float() - base).clamp(0, 1)
             for kind, arg in (("sink", 128), ("within", 128), ("within", 4096))]                    # each (H, T - i0)
        s = m[0]
        A["hist"][li].scatter_add_(1, (s * HIST_BINS).long().clamp(max=HIST_BINS - 1), torch.ones_like(s, dtype=torch.float64))
        A["sum"][li] += s.double().sum(-1)
        A["sumsq"][li] += (s.double() ** 2).sum(-1)
        dest = torch.stack([m[1], (m[2] - m[1]).clamp_min(0), (1 - s - m[2]).clamp_min(0)], -1).double()   # (H, T - i0, 3)
        off = s < RELEASE
        for r, sel in enumerate((~off, off)):
            A["count"][li, :, r] += sel.sum(-1)
            A["dest"][li, :, r] += (dest * sel[..., None]).sum(1)
        if li == 0:
            self.n += T - i0
        # dense rows of a few queries
        idx = torch.linspace(i0, T - 1, self.dense, device=q.device).long()
        Hk, d = k.shape[1], q.shape[-1]
        sc = torch.einsum("kgnd,ktd->kgnt", q[0][:, idx].float().view(Hk, -1, len(idx), d), k[0].float()).flatten(0, 1) * hm.scale
        sc.masked_fill_(torch.arange(T, device=q.device)[None, None] > idx[None, :, None], float("-inf"))       # (H, n, T), causal
        p = torch.softmax(sc, -1)
        del sc
        sd, ns = p[..., :128].sum(-1), p[..., 128:]
        self.err = max(self.err, (sd - s[:, idx - i0]).abs().max().item())
        tot = ns.sum(-1).clamp_min(1e-30)
        top, arg = ns.max(-1)
        lneff = (torch.log(tot) - (ns * torch.log(ns.clamp_min(1e-30))).sum(-1) / tot).clamp_min(0)   # entropy of ns / tot
        dist = idx[None] - (arg + 128)
        cls = (dist > 128).long() + (dist > 4096).long()
        off = sd < RELEASE
        for r, sel in enumerate((~off, off)):
            A["d_count"][li, :, r] += sel.sum(-1)
            for key, val in (("d_top", top), ("d_share", top / tot), ("d_lneff", lneff)):
                A[key][li, :, r] += (val * sel).sum(-1).double()
            for c in range(3):
                A["d_dist"][li, :, r, c] += (sel & (cls == c)).sum(-1)
        return out


def run_hist(model, T=32768, books=16, dense=256, root=OUTPUTS, device="cuda", log=print):
    from transformers import AutoTokenizer

    from lofar.eval.benchmarks.perplexity import HELDOUT16, stream_ids
    from lofar.model.spec import snapshot
    hm = HeadModel(model, device)
    tok = AutoTokenizer.from_pretrained(snapshot(hm.entry.repo))
    acc = HistAttend(hm, dense)
    t0 = time.time()
    with torch.no_grad():
        for b in range(books):
            hm.forward(stream_ids(tok, T, b, n_books=1, books=HELDOUT16), attend=acc)
            log(f"[sink hist] {model} book {b + 1}/{books} {time.time() - t0:.0f}s, dense rows against FlexAttention {acc.err:.1e}")
    p = hist_path(model, root)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    np.savez_compressed(p + ".tmp.npz", **{k: v.cpu().numpy() for k, v in acc.acc.items()})
    os.replace(p + ".tmp.npz", p)
    json.dump(dict(model=model, T=T, books=books, stream="pg19_heldout16", first_query=HIST_FROM, queries=acc.n, dense=dense,
                   dense_queries=dense * books, bins=HIST_BINS, release=RELEASE, dest=list(DEST), dense_err=acc.err,
                   seconds=round(time.time() - t0)), open(hist_path(model, root, "json"), "w"), indent=1)
    return p


def load_hist(model, root=OUTPUTS):
    z = np.load(hist_path(model, root))
    return json.load(open(hist_path(model, root, "json"))), {k: z[k] for k in HIST_KEYS}


# ---- report of the sink mass per query (CPU) -------------------------------------------------------------------------------------------
def hist_heads(A):
    """Per-head numbers (L, H) from the accumulators of HistAttend: mean sink mass; switch = Var(s) / (mean (1 - mean)), 1 for
    a head whose every query is fully on or fully off the sink, 0 for a head that keeps the same share on every query; the share of
    queries off the sink (s < RELEASE)."""
    n = A["count"].sum(-1)
    mean = A["sum"] / n
    var = np.clip(A["sumsq"] / n - mean ** 2, 0, None)
    return dict(mean=mean, switch=var / np.clip(mean * (1 - mean), 1e-12, None), off=A["count"][..., 1] / n)


def hist_set(A, hh, s):
    """Over a boolean set of heads (queries pooled): the shares of queries with sink mass below 0.1, between, above 0.9; per state
    (on / off the sink) the mean mass on each destination and, from the dense rows, the largest non-sink probability, its share of
    the non-sink mass, the effective number of non-sink keys (exp of the mean entropy) and where the largest key lies."""
    if not s.any():
        return dict(n=0)
    h = A["hist"][s].sum(0)
    B = len(h)
    out = dict(n=int(s.sum()), mean=float(hh["mean"][s].mean()), switch_median=float(np.median(hh["switch"][s])),
               switch_quartiles=[float(x) for x in np.quantile(hh["switch"][s], (0.25, 0.75))], off=float(hh["off"][s].mean()),
               below=float(h[:B // 10].sum() / h.sum()), between=float(h[B // 10:B - B // 10].sum() / h.sum()),
               above=float(h[B - B // 10:].sum() / h.sum()), hist=(h / h.sum()).tolist(), states={})
    for r, name in enumerate(("on", "off")):
        c, d = A["count"][s][:, r].sum(), A["d_count"][s][:, r].sum()
        if c == 0 or d == 0:
            continue
        out["states"][name] = dict(queries=float(c / A["count"][s].sum()), dest=(A["dest"][s][:, r].sum(0) / c).tolist(),
                                   top=float(A["d_top"][s][:, r].sum() / d), top_share=float(A["d_share"][s][:, r].sum() / d),
                                   n_eff=float(np.exp(A["d_lneff"][s][:, r].sum() / d)), top_at=(A["d_dist"][s][:, r].sum(0) / d).tolist())
    return out


def report_hist(model, root=OUTPUTS, thr=0.1, top=12, log=print):
    from lofar.heads import needle
    meta, A = load_hist(model, root)
    hh = hist_heads(A)
    L, H = hh["mean"].shape
    dom = hh["mean"] > 0.5
    sets = {"all heads": np.ones((L, H), bool), "sink-dominated (mean > 0.5)": dom, "the other heads": ~dom}
    retr = None
    if os.path.exists(needle.out_path(model, root)):
        t, _ = needle.head_table(*needle.load(model, root))
        retr = t["needle"][0] > thr
        sets[f"passkey retrieval heads (needle > {thr})"] = retr
        sets["passkey retrieval heads, sink-dominated"] = retr & dom
    res = dict(model=model, **{k: meta[k] for k in ("T", "books", "queries", "dense_queries", "release", "dest", "dense_err")},
               sink_dominated=int(dom.sum()), switch_of_sink_dominated={f">{x}": int((hh["switch"][dom] > x).sum()) for x in (0.2, 0.5, 0.8)},
               sets={k: hist_set(A, hh, s) for k, s in sets.items()})
    log(f"{model}: T {meta['T']}, {meta['books']} books, {meta['queries']} queries per head from position {meta['first_query']} "
        f"({meta['dense_queries']} dense rows, against FlexAttention {meta['dense_err']:.1e}); {int(dom.sum())} sink-dominated heads, "
        f"switch index > 0.2 / 0.5 / 0.8 in " + " / ".join(str(v) for v in res["switch_of_sink_dominated"].values()))
    for name, m in res["sets"].items():
        if not m["n"]:
            log(f"  {name:>40}: 0 heads")
            continue
        log(f"  {name:>40}: {m['n']:4d} heads, sink {m['mean']:.3f}, queries below 0.1 / between / above 0.9: {m['below']:.2f} / "
            f"{m['between']:.2f} / {m['above']:.2f}, switch {m['switch_median']:.2f} ({m['switch_quartiles'][0]:.2f}-"
            f"{m['switch_quartiles'][1]:.2f})")
        for st_name, x in m["states"].items():
            log(f"  {'':>40}  {st_name:>3} the sink ({x['queries']:.2f} of queries): within 128 {x['dest'][0]:.2f}, 129-4096 {x['dest'][1]:.2f}, "
                f"beyond {x['dest'][2]:.2f}; top key {x['top']:.3f} = {x['top_share']:.2f} of the non-sink mass, n_eff {x['n_eff']:.0f}, "
                f"top key within 128 / 129-4096 / beyond: " + " / ".join(f"{v:.2f}" for v in x["top_at"]))
    order = [divmod(int(i), H) for i in np.argsort(-np.where(dom, hh["off"], -1), axis=None)[:top]]
    res["top_off"] = []
    for li, h in order:
        one = np.zeros((L, H), bool)
        one[li, h] = True
        m = hist_set(A, hh, one)
        m.update(layer=li, head=h, switch=float(hh["switch"][li, h]), retrieval=bool(retr[li, h]) if retr is not None else None)
        res["top_off"].append(m)
        x = m["states"].get("off")
        log(f"    L{li:02d}H{h:02d} sink {m['mean']:.2f} off {m['off']:.2f} switch {m['switch']:.2f}"
            + (f"  off: within 128 {x['dest'][0]:.2f}, 129-4096 {x['dest'][1]:.2f}, beyond {x['dest'][2]:.2f}, top share "
               f"{x['top_share']:.2f}, n_eff {x['n_eff']:.0f}" if x else ""))
    p = os.path.join(root, "heads", model, "sink_hist_report.json")
    json.dump(res, open(p, "w"), indent=1)
    return p
