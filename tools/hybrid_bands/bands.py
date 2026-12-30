"""Band interventions on a Gated-DeltaNet hybrid with partial RoPE (Qwen3.5 / Qwen3.8): the Hugging Face
model runs unchanged except for its full-attention layers, whose attention is split into a recent field (lag <= L_r, keys at their true
positions), the sinks (first n_s keys, always at their true positions) and a far field (the other keys), merged by log-sum-exp.  One
group of rotary planes is given a random phase (independently per key and plane, or one phase shared by all far keys) in one field, or
removed from the far scores.  Inside the model's window (Qwen3.5: 262k), so every phase is one training saw: no pin.
  python tools/hybrid_bands/bands.py --model Qwen/Qwen3.5-9B --conds all --what ppl,pk
  python tools/hybrid_bands/bands.py --model Qwen/Qwen3.5-9B --conds near_low,far_low,far_low_shared --nope-low     (NoPE dims in the low group)
  python tools/hybrid_bands/bands.py --model google/gemma-4-12B-it --conds none,near_high,near_low,far_high,far_low,far_low_shared,far_high_drop,far_none
Gemma 4: only the global layers are changed, the sliding-window layers run as in HF (they play the part of Qwen3.5's GDN layers).
Its proportional RoPE pairs dim k with k + d/2 over the whole head (d 512) and gives 192 of the 256 planes frequency 0, so the position-free
dims are planes of infinite period: the slowest rotary plane has period 188, every rotary plane is "high", there is no mid group, and the low
group is exactly the position-free planes.  Values are the normed key projection (attention_k_eq_v), one key head, scaling 1, final logit
soft cap 30; head dim 512 runs on the Triton kernel (lofar.kernels.fa2_attn.tri), FA3 stops at 256.
Bands (rotary planes j = 0..P-1, P = rotary dims / 2; inv_freq j = theta^(-j/P)): high = period < 256, low = from the first plane whose
half period exceeds L_r, mid = in between.  Perplexity: the last quarter of one 128k window from each of the 16 held-out PG-19 books;
passkey: 6 depths x 5 keys at 131000 tokens, teacher forced (every answer token the argmax).
Results: <results root>/hybrid_bands/<model>_L<L>[_nopelow]<tag>.json."""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch

R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, R)
from lofar.eval.benchmarks import passkey as pk  # noqa: E402
from lofar.eval.benchmarks import perplexity as pp  # noqa: E402
from lofar.paths import OUTPUTS  # noqa: E402

torch.set_grad_enabled(False)
BF = torch.bfloat16
CONDS = ["none", "near_high", "near_mid", "near_low", "far_high", "far_mid", "far_low", "far_low_shared", "far_high_drop"]
# rot = all rotary planes; nope = the position-free dims taken as planes of infinite wavelength (dim k paired with k + n/2 of that block,
# as rotate_half pairs the rotary dims), each pair rotated by a random phase; all = both; far_none = no far keys at all (each attention
# layer sees the recent field and the sinks only).
EXTRA = ["far_rot", "far_nope", "far_all", "near_rot", "near_nope", "far_none"]


TRI512 = {"bm": 32, "bn": 32, "warps": 4, "stages": 1}            # tiles of the Triton kernel at head dim 512


SOFTCAP = 0.0                  # attention soft cap of the scores (Gemma 2: 50; set by tools/static_attn for that model)


def kattn(q, K, V, scale, causal, window=None):
    """q (c, H, d), K / V (n, Hk, d) bf16 -> o (c, H, d) float32, lse (c, H) float32 (FA3 bottom-right causal; lofar.kernels)."""
    if q.shape[-1] > 256:
        from lofar.kernels.fa2_attn import tri
        o, lse = tri(q[None].contiguous(), K[None].contiguous(), V[None].contiguous(), scale, causal, window=window, tune=TRI512)
        return o[0].float(), lse[0].float().transpose(0, 1)
    from lofar.kernels import attn
    o, lse = attn(q[None].contiguous(), K[None].contiguous(), V[None].contiguous(), scale, causal, window, softcap=SOFTCAP)
    return o[0].float(), lse[0].float().transpose(0, 1)


def merge(parts):
    mx = torch.stack([l for _, l in parts]).amax(0)
    mx = torch.where(torch.isinf(mx), torch.zeros_like(mx), mx)
    ws = [torch.exp(l - mx) for _, l in parts]
    return sum(o * w[..., None] for (o, _), w in zip(parts, ws)) / sum(ws)[..., None]


class Bands:
    def __init__(self, model, L=8192, ns=128, cq=8192, seed=0, nope_low=False):
        self.model = model
        lm = model.model.language_model if hasattr(model.model, "language_model") else model.model
        self.lm, self.cfg = lm, lm.config
        self.gemma4 = self.cfg.model_type.startswith("gemma4")
        self.idx = [i for i, t in enumerate(self.cfg.layer_types) if t == "full_attention"]
        at = lm.layers[self.idx[0]].self_attn
        self.H, self.d = self.cfg.num_attention_heads, at.head_dim
        self.Hk = at.k_proj.out_features // at.head_dim
        self.scale = at.scaling
        inv = (lm.rotary_emb.full_attention_inv_freq if self.gemma4 else lm.rotary_emb.inv_freq).float()
        self.inv, self.P = inv, inv.numel()
        self.rot = 2 * self.P                                       # rotary dims (the first ones; rotate_half pairs j, j + P)
        self.cap = getattr(self.cfg, "final_logit_softcapping", None) or 0.0
        self.nope_low = nope_low                                    # Qwen3.5: the low group also scrambles the position-free dims
        self.L, self.ns, self.cq, self.seed = L, ns, cq, seed
        period = 2 * math.pi / inv
        P = self.P
        hi_end = int((period < 256).sum())                         # planes 0 .. hi_end - 1
        lo0 = next(j for j in range(P) if period[j] / 2 > L)       # planes of frequency 0 (Gemma 4) have period inf: low
        self.groups = {"high": range(0, hi_end), "mid": range(hi_end, lo0), "low": range(lo0, P)}
        self.cond = "none"
        self.K = self.V = None
        self.pos = 0
        for j, li in enumerate(self.idx):
            m = lm.layers[li].self_attn
            m.forward = (lambda m_, j_: (lambda hidden_states, position_embeddings=None, *a, **kw: (self.attend(m_, j_, hidden_states), None)))(m, j)

    def plane_mask(self, group, dev):
        m = torch.zeros(self.P, dtype=torch.bool, device=dev)
        m[list(range(self.P)) if group in ("rot", "all") else list(self.groups.get(group, []))] = True
        return m

    def scramble_nope(self, x, rows, shared=False):
        """The position-free dims of x (n, h, d) as planes of infinite wavelength: pair k with k + half of that block, each pair rotated by a
        random phase of the key's row (independent of the rotary phases), or by one phase per pair for every key (shared)."""
        r, d = self.rot, self.d
        w = (d - r) // 2
        if shared:
            gen = torch.Generator(device="cpu").manual_seed(self.seed + 2)
            ph = (torch.rand(w, generator=gen) * 2 * math.pi).to(x.device)[None].expand(rows.numel(), w)
        else:
            ph = self.phase_nope[rows.long()]                                # (n, w)
        c, s_ = ph.cos()[:, None], ph.sin()[:, None]
        a, b = x[..., r:r + w].float(), x[..., r + w:].float()
        return torch.cat([x[..., :r], (a * c - b * s_).to(x.dtype), (a * s_ + b * c).to(x.dtype)], -1)

    def angles(self, rows, field):
        """(n, P) rotation angles of keys at `rows` for one field ("near" / "far") under the current condition."""
        a = rows.float()[:, None] * self.inv[None]
        c = self.cond
        if c == "none" or c.endswith("_drop") or not c.startswith(field):
            return a
        g = c.split("_")[1]
        if g == "nope":
            return a
        msk = self.plane_mask(g, a.device)
        if c.endswith("_shared"):                                  # one phase per plane for every key of the field
            gen = torch.Generator(device="cpu").manual_seed(self.seed)
            ph = (torch.rand(self.P, generator=gen) * 2 * math.pi).to(a.device)[None].expand_as(a)
        else:                                                      # one phase per key and plane, fixed by the key's row
            ph = self.phase[rows.long()]
        return torch.where(msk[None], ph, a)

    def rotate(self, x, ang):
        """x (n, h, d), angles (n, P): rotate_half rotation of the first 2P dims; the other dims pass."""
        r = self.rot
        cos, sin = torch.cat([ang.cos(), ang.cos()], -1)[:, None], torch.cat([ang.sin(), ang.sin()], -1)[:, None]
        xr, xp = x[..., :r].float(), x[..., r:]
        x1, x2 = xr[..., :r // 2], xr[..., r // 2:]
        out = xr * cos + torch.cat([-x2, x1], -1) * sin
        return torch.cat([out.to(x.dtype), xp], -1)

    def alloc(self, T):
        n = len(self.idx)
        dev = self.inv.device
        self.K = [torch.empty(T, self.Hk, self.d, device=dev, dtype=BF) for _ in range(n)]   # normed, un-rotated keys
        self.V = [torch.empty(T, self.Hk, self.d, device=dev, dtype=BF) for _ in range(n)]
        gen = torch.Generator(device="cpu").manual_seed(self.seed + 1)
        self.phase = (torch.rand(T, self.P, generator=gen) * 2 * math.pi).to(dev)
        self.phase_nope = (torch.rand(T, (self.d - self.rot) // 2, generator=gen) * 2 * math.pi).to(dev)
        self.pos = 0

    def nope_cond(self, field):
        """Whether the current condition scrambles the position-free dims of `field`, and whether with one shared phase."""
        c = self.cond
        if not c.startswith(field):
            return False, False
        if c in (f"{field}_nope", f"{field}_all"):
            return True, False
        if self.nope_low and c in (f"{field}_low", f"{field}_low_shared"):
            return True, c.endswith("_shared")
        return False, False

    def project(self, m, h):
        """Un-rotated, normed q (c, H, d), k (c, Hk, d), the values (c, Hk, d) and the output gate (Qwen3.5) or None of rows h (c, D)."""
        c = h.shape[0]
        gate = None
        if self.gemma4:                                            # values = the key projection, value norm without scale
            q = m.q_norm(m.q_proj(h).view(c, self.H, self.d))
            kr = m.k_proj(h).view(c, self.Hk, self.d)
            v = m.v_norm(m.v_proj(h).view(c, self.Hk, self.d) if m.v_proj is not None else kr)
            k = m.k_norm(kr)
        else:
            qg = m.q_proj(h).view(c, self.H, 2 * self.d)
            q, gate = qg[..., :self.d], qg[..., self.d:]
            q = m.q_norm(q)
            k = m.k_norm(m.k_proj(h).view(c, self.Hk, self.d))
            v = m.v_proj(h).view(c, self.Hk, self.d)
        return q, k, v, gate

    def output(self, m, o, gate, dtype):
        """o (c, H, d) float32 -> the layer's attention output (1, c, D)."""
        c = o.shape[0]
        o = o.reshape(c, self.H * self.d)
        if gate is not None:
            o = o * torch.sigmoid(gate.reshape(c, self.H * self.d).float())
        return m.o_proj(o.to(dtype))[None]

    def attend(self, m, j, x):
        c = x.shape[1]
        q0, q1 = self.pos, self.pos + c
        h = x[0]
        q, k, v, gate = self.project(m, h)
        K, V = self.K[j], self.V[j]
        K[q0:q1], V[q0:q1] = k, v
        dev = h.device
        rows = torch.arange(q0, q1, device=dev)
        qr = self.rotate(q, rows.float()[:, None] * self.inv[None])
        L, ns = self.L, self.ns
        kb = max(0, q0 - L)
        Kn = self.rotate(K[kb:q1], self.angles(torch.arange(kb, q1, device=dev), "near"))
        sc, sh = self.nope_cond("near")
        if sc:
            Kn = self.scramble_nope(Kn, torch.arange(kb, q1, device=dev), sh)
        if self.cond.startswith("near"):                           # sinks inside the recent field keep their true positions
            s1 = min(ns, q1)
            if kb < s1:
                Kn[: s1 - kb] = self.rotate(K[kb:s1], torch.arange(kb, s1, device=dev).float()[:, None] * self.inv[None])
        parts = [kattn(qr, Kn, V[kb:q1], self.scale, True, (L, 0))]
        sk = q1 - L - 1                                            # rows of this chunk see far keys [0, row - L)
        if sk > 0 and self.cond == "far_none":                     # no far content keys: the sinks only
            nsk = min(ns, sk)
            Ks = self.rotate(K[:nsk], torch.arange(nsk, device=dev).float()[:, None] * self.inv[None])
            if q0 >= L + ns:
                parts.append(kattn(qr, Ks, V[:nsk], self.scale, False))
            else:                                                  # row r sees sinks j < r - L only (the others are in its recent field)
                o = torch.zeros(c, self.H, self.d, device=dev)
                l = torch.full((c, self.H), float("-inf"), device=dev)
                r0, r1 = max(q0, L + 1), min(q1, L + ns)           # rows with part of the sinks: bottom-right causal over sinks [0, r1 - 1 - L)
                if r1 > r0:
                    o[r0 - q0:r1 - q0], l[r0 - q0:r1 - q0] = kattn(qr[r0 - q0:r1 - q0], Ks[:r1 - 1 - L], V[:r1 - 1 - L], self.scale, True)
                if q1 > L + ns:                                    # rows with every sink
                    s0 = max(q0, L + ns) - q0
                    o[s0:], l[s0:] = kattn(qr[s0:], Ks, V[:nsk], self.scale, False)
                parts.append((o, l))
            sk = 0
        if sk > 0:
            qf = qr
            if self.cond.endswith("_drop"):
                msk = self.plane_mask(self.cond.split("_")[1], dev)
                dims = torch.cat([msk, msk, torch.zeros(self.d - self.rot, dtype=torch.bool, device=dev)])
                qf = torch.where(dims, torch.zeros_like(qr), qr)
            nsk = min(ns, sk)
            Ks = self.rotate(K[:nsk], torch.arange(nsk, device=dev).float()[:, None] * self.inv[None])   # sinks: true positions
            Kf = self.rotate(K[nsk:sk], self.angles(torch.arange(nsk, sk, device=dev), "far")) if sk > nsk else None
            sc, sh = self.nope_cond("far")
            if Kf is not None and sc:
                Kf = self.scramble_nope(Kf, torch.arange(nsk, sk, device=dev), sh)
            far_k = Ks if Kf is None else torch.cat([Ks, Kf])
            # sinks unchanged by the far condition except the removal, which drops the band from every far score
            qs = qf if self.cond.endswith("_drop") else qr
            if Kf is None:
                o, l = kattn(qs, far_k, V[:sk], self.scale, True)
                has = (rows > L)[:, None]
                parts.append(((o * has[..., None]).nan_to_num(), torch.where(has, l, torch.full_like(l, float("-inf")))))
            else:
                if q0 >= L + ns:                                   # every row sees all sinks
                    parts.append(kattn(qs, Ks, V[:nsk], self.scale, False))
                    o, l = kattn(qf, Kf, V[nsk:sk], self.scale, True)
                    has = (rows > L + ns)[:, None]
                    parts.append(((o * has[..., None]).nan_to_num(), torch.where(has, l, torch.full_like(l, float("-inf")))))
                else:                                              # rows near the start: one causal pass (sinks and far keys alike)
                    Kall = torch.cat([self.rotate(K[:nsk], torch.arange(nsk, device=dev).float()[:, None] * self.inv[None]), Kf])
                    o, l = kattn(qf, Kall, V[:sk], self.scale, True)
                    has = (rows > L)[:, None]
                    parts.append(((o * has[..., None]).nan_to_num(), torch.where(has, l, torch.full_like(l, float("-inf")))))
        o = merge(parts) if len(parts) > 1 else parts[0][0]
        return self.output(m, o, gate, x.dtype)

    def forward(self, ids):
        """Final hidden states (T, D) of ids (T,) by chunks of cq."""
        from transformers.cache_utils import DynamicCache
        T = ids.numel()
        self.alloc(T + 8)
        cache = DynamicCache(config=self.model.config)
        hs = []
        for s in range(0, T, self.cq):
            x = ids[s:s + self.cq]
            pos = torch.arange(s, s + x.numel(), device=ids.device)[None]
            out = self.lm(input_ids=x[None], position_ids=pos, past_key_values=cache, use_cache=True)
            self.pos += x.numel()
            hs.append(out.last_hidden_state[0])
        return torch.cat(hs)

    def logits(self, h):
        z = self.model.lm_head(h).float()
        return self.cap * torch.tanh(z / self.cap) if self.cap else z


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-9B"); ap.add_argument("--conds", default="all"); ap.add_argument("--what", default="ppl,pk")
    ap.add_argument("--L", type=int, default=8192); ap.add_argument("--T", type=int, default=131072); ap.add_argument("--windows", type=int, default=16)
    ap.add_argument("--check", action="store_true", help="plain path against the unpatched model on 8k tokens")
    ap.add_argument("--nope-low", action="store_true", help="the low group also scrambles the position-free dims (results file _nopelow)")
    ap.add_argument("--tag", default="", help="suffix of the results file (parallel runs of one model write apart; merge after)")
    a = ap.parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=BF).to("cuda").eval()
    if a.check:
        ids = torch.tensor(pp.stream_ids(tok, 12000, 0, books=pp.HELDOUT16), device="cuda")
        ref = model(ids[None]).logits[0].float()
        b = Bands(model, L=a.L, cq=4096, nope_low=a.nope_low)
        z = b.logits(b.forward(ids))
        nll = lambda zz: float(torch.nn.functional.cross_entropy(zz[:-1], ids[1:]))
        print(f"check: NLL HF {nll(ref):.4f}, patched {nll(z):.4f}, argmax agreement {(z.argmax(-1) == ref.argmax(-1)).float().mean():.4f}; "
              f"groups {dict((k, (v.start, v.stop)) for k, v in b.groups.items())}", flush=True)
        return
    b = Bands(model, L=a.L, nope_low=a.nope_low)
    print(f"[bands] {a.model}: {len(b.idx)} attention layers, {b.P} rotary planes, groups {dict((k, (v.start, v.stop)) for k, v in b.groups.items())}", flush=True)
    out = f"{OUTPUTS}/hybrid_bands"; os.makedirs(out, exist_ok=True)
    path = f"{out}/{a.model.split('/')[-1]}_L{a.L}{'_nopelow' if a.nope_low else ''}{a.tag}.json"
    res = json.load(open(path)) if os.path.exists(path) else {}
    conds = CONDS if a.conds == "all" else (EXTRA if a.conds == "extra" else a.conds.split(","))
    wins = [torch.tensor(pp.stream_ids(tok, a.T, s, books=pp.HELDOUT16), device="cuda") for s in range(a.windows)] if "ppl" in a.what else []
    depths = [1024, 26000, 52000, 78000, 104000, 129000]
    for cond in conds:
        b.cond = cond
        r = res.setdefault(cond, {})
        t0 = time.time()
        if "ppl" in a.what and "ppl" not in r:
            tot, n = 0.0, 0
            for ids in wins:
                h = b.forward(ids)[3 * a.T // 4 - 1:-1]
                tgt = ids[3 * a.T // 4:]
                for s in range(0, h.shape[0], 4096):                   # logits in slices: 32k rows x 262k vocabulary (Gemma 4) = 32 GB
                    z = b.logits(h[s:s + 4096])
                    tot += float(torch.nn.functional.cross_entropy(z, tgt[s:s + 4096], reduction="sum")); n += z.shape[0]
            r["ppl"] = math.exp(tot / n)
        if "pk" in a.what and "pk" not in r:
            ok = []
            for D in depths:
                for i, key in enumerate(pk.keys(0, 5)):
                    ids, ans = pk.sample(tok, 131000, D, key, 0, i)
                    x = torch.tensor(ids + ans[:-1], device="cuda")
                    z = b.logits(b.forward(x)[len(ids) - 1:])
                    ok.append(pk.score_logits(z.cpu().numpy(), ans)[0])
            r["pk"] = 100.0 * float(np.mean(ok))
            r["pk_by_depth"] = [100.0 * float(np.mean(ok[5 * i:5 * i + 5])) for i in range(len(depths))]
        json.dump(res, open(path, "w"), indent=1)
        print(f"[bands] {cond}: ppl {r.get('ppl', float('nan')):.3f}  passkey {r.get('pk', float('nan')):.0f}%  ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
