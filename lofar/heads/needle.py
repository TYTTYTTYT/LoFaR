"""Where each head looks when there is something to retrieve, and when there is nothing: is the attention sink where a searching
head puts its mass when the search finds nothing?

Prompt: the passkey prompt of eval/benchmarks/passkey.py on the native model (T = 32768 tokens, Qwen3's trained length), once with
the needle and once with the needle's tokens replaced by filler (same length, so every other token keeps its position).  The query is
the position that predicts the first digit of the key (the last prompt token, or the answer tokens before the first digit teacher
forced in both conditions: they carry nothing of the key).  For that one query row every head's attention is split into
  sink_1, sink_128   the first key, the first 128 keys (mass.py's sink region)
  needle             the needle's span (the same positions hold filler in the control)
  recent_128         the last 128 keys (the question)
  rest               everything else (the filler)
over DEPTHS (tokens from the end of the needle to the end of the prompt) x `n` keys, the same keys and filler phases in both
conditions.  Output $LOFAR_OUT/heads/<model>/needle.npz (mass[condition, depth, sample, region, layer, head], condition 0 = needle,
1 = none) and needle.json (prompts, first-digit predictions).

report(): the retrieval heads (needle mass with the needle present) and where their needle mass goes when the needle is removed
(sink, question, filler).  Result needle_report.json."""
import json
import os
import time

import numpy as np
import torch

from lofar.heads.model import HeadModel
from lofar.paths import OUTPUTS

REGIONS = ("sink_1", "sink_128", "needle", "recent_128", "rest")
SINK, RECENT = 128, 128
FAR = 4096                      # depths beyond this count as far (a pin at L_c = 4096 leaves them to the far field)


def depths(T):
    return (1024, T // 4, T // 2, 3 * T // 4, T - 4096)


def out_path(model, root=OUTPUTS, ext="npz"):
    return os.path.join(root, "heads", model, f"needle.{ext}")


def prompts(tok, T, D, key, seed, i):
    """(ids with the needle, ids without, needle span (a, b), id of the key's first digit token).  Both lists have T tokens and end
    on the query position."""
    from lofar.eval.benchmarks import passkey as pk
    ans = tok(f" {key}", add_special_tokens=False)["input_ids"]
    j = next(n for n, t in enumerate(ans) if any(c.isdigit() for c in tok.decode([t])))
    L = T - j
    ids, ans2 = pk.sample(tok, L, D, key, seed, i)
    assert ids is not None and ans2 == ans
    n = len(tok(f" The pass key is {key}. Remember it. {key} is the pass key.", add_special_tokens=False)["input_ids"])
    a, b = L - D - n, L - D
    fill = tok(pk.FILLER, add_special_tokens=False)["input_ids"]
    none = ids[:a] + (fill * (n // len(fill) + 1))[:n] + ids[b:]
    assert len(none) == L and none[:a] == ids[:a] and none[b:] == ids[b:] and SINK <= a and b <= L - RECENT
    return ids + ans[:j], none + ans[:j], (a, b), ans[j]


class RowAttend:
    """attend() for HeadModel.forward: plain causal attention, with the last query's attention summed over key spans on the side
    (dense softmax of that one row in float32)."""

    def __init__(self, hm, spans):
        self.hm, self.spans = hm, spans
        self.mass = torch.zeros(hm.a.layers, hm.a.H, len(spans), device=hm.device)

    def __call__(self, li, q, k, v):
        out = self.hm.attention(q, k, v)
        Hk = k.shape[1]
        s = torch.einsum("kgd,ktd->kgt", q[0, :, -1].float().view(Hk, -1, q.shape[-1]), k[0].float()) * self.hm.scale
        p = torch.softmax(s.flatten(0, 1), -1)                                   # (H, T), query head h reads key head h // g
        self.mass[li] = torch.stack([p[:, a:b].sum(-1) for a, b in self.spans], -1)
        return out


def row_masses(hm, ids, span):
    """(layers, heads, regions) masses of the last query of `ids`, and the logits of that position (float32)."""
    T = len(ids)
    acc = RowAttend(hm, [(0, 1), (0, SINK), span, (T - RECENT, T)])
    h = hm.forward(ids, attend=acc)
    m = acc.mass
    rest = (1 - m[..., 1] - m[..., 2] - m[..., 3]).clamp_min(0)
    return torch.cat([m, rest[..., None]], -1), hm.logits(h[-1:]).float()[0]


def run(model, T=32768, n=10, seed=0, root=OUTPUTS, device="cuda", log=print):
    from transformers import AutoTokenizer

    from lofar.eval.benchmarks import passkey as pk
    from lofar.model.spec import snapshot
    hm = HeadModel(model, device)
    tok = AutoTokenizer.from_pretrained(snapshot(hm.entry.repo))
    Ds, keys = depths(T), pk.keys(seed, n)
    mass = np.zeros((2, len(Ds), n, len(REGIONS), hm.a.layers, hm.a.H), np.float32)
    rows, t0 = [], time.time()
    with torch.no_grad():
        for di, D in enumerate(Ds):
            for i, key in enumerate(keys):
                with_n, none, span, digit = prompts(tok, T, D, key, seed, i)
                row = dict(D=D, key=key, span=list(span), digit=tok.decode([digit]))
                for ci, (name, ids) in enumerate((("needle", with_n), ("none", none))):
                    m, z = row_masses(hm, ids, span)
                    mass[ci, di, i] = m.permute(2, 0, 1).cpu().numpy()
                    p = torch.softmax(z, -1)
                    top = int(p.argmax())
                    row[name] = dict(top=tok.decode([top]), p_top=float(p[top]), p_digit=float(p[digit]), ok=top == digit)
                rows.append(row)
            ok = sum(r["needle"]["ok"] for r in rows[-n:])
            log(f"[needle] {model} D {D}: first digit right {ok}/{n} with the needle, "
                f"{sum(r['none']['ok'] for r in rows[-n:])}/{n} without; {time.time() - t0:.0f}s")
    p = out_path(model, root)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    np.savez_compressed(p + ".tmp.npz", mass=mass)
    os.replace(p + ".tmp.npz", p)
    json.dump(dict(model=model, T=T, n=n, seed=seed, depths=list(Ds), regions=list(REGIONS), conditions=["needle", "none"], samples=rows,
                   seconds=round(time.time() - t0)), open(out_path(model, root, "json"), "w"), indent=1)
    return p


# ---- analysis (CPU) --------------------------------------------------------------------------------------------------------------------
def load(model, root=OUTPUTS):
    meta = json.load(open(out_path(model, root, "json")))
    return meta, np.load(out_path(model, root))["mass"]


def head_table(meta, mass, far=True):
    """Per-head means over the samples (far depths only: needle farther than FAR from the query): {region: (with, without)}, and the
    share of the paired samples in which the sink mass is larger without the needle."""
    sel = [i for i, D in enumerate(meta["depths"]) if D > FAR or not far]
    m = mass[:, sel]                                                    # (2, depths, n, R, L, H)
    mean = m.mean((1, 2))
    r = meta["regions"].index("sink_128")
    return {k: (mean[0, j], mean[1, j]) for j, k in enumerate(meta["regions"])}, (m[1, :, :, r] > m[0, :, :, r]).mean((0, 1))


def moved(t, s):
    """Over a boolean set of heads: the needle mass lost when the needle is removed, and where it went (shares of the lost mass)."""
    lost = float((t["needle"][0] - t["needle"][1])[s].sum())
    out = dict(n=int(s.sum()), needle_with=float(t["needle"][0][s].mean()) if s.any() else None, lost=lost / max(int(s.sum()), 1))
    for k in ("sink_1", "sink_128", "recent_128", "rest"):
        out["to_" + k] = float((t[k][1] - t[k][0])[s].sum()) / lost if lost > 0 else None
        out[k] = [float(t[k][0][s].mean()), float(t[k][1][s].mean())] if s.any() else None
    return out


def report(model, root=OUTPUTS, thr=0.1, top=20, log=print):
    meta, mass = load(model, root)
    t, sign = head_table(meta, mass)
    L, H = t["needle"][0].shape
    need = t["needle"][0]
    retr = need > thr
    acc = {D: [sum(r[c]["ok"] for r in meta["samples"] if r["D"] == D) for c in ("needle", "none")] for D in meta["depths"]}
    res = dict(model=model, T=meta["T"], n=meta["n"], depths=meta["depths"], far_depths=[D for D in meta["depths"] if D > FAR],
               first_digit_right=acc, threshold=thr, all_heads=moved(t, np.ones((L, H), bool)), retrieval=moved(t, retr),
               retrieval_per_layer=retr.sum(1).tolist(), counts={f"needle>{x}": int((need > x).sum()) for x in (0.05, 0.1, 0.3, 0.5)})
    order = np.dstack(np.unravel_index(np.argsort(-need, axis=None), need.shape))[0][:top]
    res["top"] = [dict(layer=int(li), head=int(h), **{k: [float(t[k][0][li, h]), float(t[k][1][li, h])] for k in meta["regions"]},
                       sink_up=float(sign[li, h])) for li, h in order]
    log(f"{model}: T {meta['T']}, {meta['n']} keys x depths {meta['depths']}; first digit right with / without the needle: "
        + ", ".join(f"D {D} {a}/{b}" for D, (a, b) in acc.items()))
    log(f"  heads with needle mass > 0.05 / 0.1 / 0.3 / 0.5 (far depths): " + " / ".join(str(v) for v in res["counts"].values()))

    def line(name, m):
        if not m["n"] or m["to_sink_128"] is None:
            return log(f"  {name:>34}: {m['n']} heads")
        log(f"  {name:>34}: {m['n']:4d} heads, needle {m['needle_with']:.3f}, sink {m['sink_128'][0]:.3f} -> {m['sink_128'][1]:.3f}, "
            f"lost needle mass goes to sink {m['to_sink_128']:.2f} (first key {m['to_sink_1']:.2f}), question {m['to_recent_128']:.2f}, "
            f"filler {m['to_rest']:.2f}")
    line("all heads", res["all_heads"])
    line(f"retrieval heads (needle > {thr})", res["retrieval"])
    for r in res["top"]:
        log(f"    L{r['layer']:02d}H{r['head']:02d} needle {r['needle'][0]:.2f} -> {r['needle'][1]:.2f}  sink {r['sink_128'][0]:.2f} -> "
            f"{r['sink_128'][1]:.2f}  question {r['recent_128'][0]:.2f} -> {r['recent_128'][1]:.2f}  filler {r['rest'][0]:.2f} -> "
            f"{r['rest'][1]:.2f}  sink up in {r['sink_up']:.0%}")
    p = os.path.join(root, "heads", model, "needle_report.json")
    json.dump(res, open(p, "w"), indent=1)
    return p
