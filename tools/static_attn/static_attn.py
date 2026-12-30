"""Static (mean-phase) attention: one group of bands of the query-key product replaced by what position alone gives it.

For a band j (rotary plane: dims j and j + P, rotate_half's pairing) the score of query row m and key row n is
Re(zq_j(m) conj(zk_j(n)) e^{i (m - n) theta_j}), zq / zk the band's un-rotated (normed) query / key as a complex number.  The static
term replaces zq and zk by their means over a calibration text, Q_j and K_j (one per layer, head and band; the key's per key head), so
the band contributes Re(Q_j conj(K_j) e^{i (m - n) theta_j}): a function of the distance only (the closed form of the distance
profile).  It equals the dot product of the means rotated to m and n, so the fast path writes the rotated means into the
band's dims of the rotated query and key and runs FlashAttention as usual.  "drop": the band's query dims are zero (it adds nothing).

Fields as in the band interventions (tools/hybrid_bands/bands.py): sinks (keys 0 .. ns-1, always true), recent field (keys of lag
<= L, from ns on), far field (lag > L, from ns on); one FlashAttention pass each, merged by log-sum-exp.  Conditions:
  none; near_<g>_<static|drop> for g in high, mid, low, highmid, all; far_static (far: high and mid dropped, low static);
  far_drop (far: every band dropped: the far keys' scores are all zero); far_low_<static|drop> (far: the low bands alone);
  far_<g>_drop for g in high, mid, highmid;
  <near|far>_<g>_scramble for g in high, mid, low, highmid: every key of the field gets an independent random phase in each plane of
  the group (fixed seed, the same for every layer; queries keep their true phases); the position-free dims of the low group are
  rotated in pairs (dim k with k + (d - rot) / 2), as the --nope-low runs of tools/hybrid_bands/bands.py;
  <near|far>_<g>_shared: the scramble with one random phase per plane for every key of the field (in --conds all only with --pin).
Bands: high = period < 256, low = from plane js (Llama-3 33, Qwen3 38; the other models: the first plane whose half period
exceeds L), mid in between; on Qwen3.5 the position-free dims count as low, on Gemma 4 they are its
frequency-0 planes (low), it has no mid group.  Only the global / full-attention layers change on the hybrids.

--pin (engine models): beyond the training window, on windows of 131072 tokens (passkey at 131000).  Two fields and no sinks: recent
= keys of lag <= L at their true lag; far = every other key, from key 0, its low bands scored at lag exactly L (the query's low
planes rotated to position L, the key's left un-rotated) and its other bands at the true lag.  --conds all is then the control and
the rows of the band table beyond the window: a random phase per key on the high, mid or low bands of either field, one phase for
all far keys on the low bands, the far high bands dropped; any <near|far>_<g>_<scramble|shared|drop> can be asked for.  No static
condition, so no means.  The pinned passes are checked on CPU by tests/test_band_pin.py.

  python tools/static_attn/static_attn.py --model llama3-8b-instruct --check          # fast path vs the float32 reference
  python tools/static_attn/static_attn.py --model llama3-8b-instruct --conds all
  python tools/static_attn/static_attn.py --model google/gemma-4-12B --conds all --tag _a
  python tools/static_attn/static_attn.py --model qwen3-8b --pin --check              # the pinned passes vs the float32 reference
  python tools/static_attn/static_attn.py --model qwen3-8b --pin                      # the band table beyond the window (128k)
Engine models (Llama-3-8B-Instruct, Qwen3-8B, Gemma-2-9B, Jet-Nemotron-4B; inside their window: 8k, 32k, 8k, 32k): the engine's fused
QKV GEMM, QK norm / rotation kernel, MLP and head, FlashAttention-3.  Hybrids (Qwen/Qwen3.5-9B, google/gemma-4-12B; 128k): Hugging
Face layers, the engine's attention kernels.
Means: 8 windows of the XLONG PG-19 books (disjoint from the 16 held-out evaluation books), rows from ns on, the unmodified model.
Results: <results root>/static_attn/<model>_L<L><tag>.json (--pin: <model>_pin_L<L>_T<T><tag>.json); means cached in
<results root>/static_attn/means_<model>_L<L>.pt; the tables: tools/static_attn/table.py."""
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
sys.path.insert(0, os.path.join(R, "tools", "hybrid_bands"))
from lofar.eval.benchmarks import passkey as pk  # noqa: E402
from lofar.eval.benchmarks import perplexity as pp  # noqa: E402
from lofar.paths import OUTPUTS  # noqa: E402

torch.set_grad_enabled(False)
BF = torch.bfloat16
GROUPS = ("high", "mid", "low", "highmid", "all")
CONDS = ["none"] + [f"near_{g}_{m}" for g in GROUPS for m in ("static", "drop")] + ["far_static", "far_drop"]
SCRAMBLE = [f"{f}_{g}_scramble" for f in ("near", "far") for g in ("high", "mid", "low", "highmid")]
CONDS += SCRAMBLE
# far-field low bands alone replaced by the static term or removed, high and mid bands of the far keys true
CONDS += ["far_low_static", "far_low_drop"]
# each group of bands of the far field removed on its own
CONDS += ["far_high_drop", "far_mid_drop", "far_highmid_drop"]
ENGINE = {"llama3-8b-instruct": dict(L=1536, js=33, T=8192, pk_len=8000, depths=[1024, 2500, 3700, 4900, 6100, 7300]),
          "qwen3-8b": dict(L=8192, js=38, T=32768, pk_len=32000, depths=[1024, 12000, 16500, 21000, 25500, 30500])}
HYBRID = dict(L=8192, T=131072, pk_len=131000, depths=[1024, 26000, 52000, 78000, 104000, 129000])
# Gemma-2-9B inside its 8k window: recent field 1536 as Llama-3-8B (same window), low-frequency bands by the hybrids' rule (js None: the
# first plane whose half period exceeds L); only the global layers change, the sliding-window layers run as the model computes them
# (exact window, soft cap 50)
ENGINE["gemma2-9b-it"] = dict(L=1536, js=None, T=8192, pk_len=8000, depths=[1024, 2500, 3700, 4900, 6100, 7300])
# Jet-Nemotron-4B inside its 32k window as Qwen3-8B (same RoPE); low bands by the hybrids' rule (plane 37 at L 8192); only its 3
# full-attention layers change, the JetBlocks and the 2k sliding-window layers run as the engine computes them
ENGINE["jet-nemotron-4b"] = dict(L=8192, js=None, T=32768, pk_len=32000, depths=[1024, 12000, 16500, 21000, 25500, 30500])
# --pin: windows beyond the training length; the far field starts at key 0 and its low-frequency bands are held at lag L
PIN = dict(T=131072, pk_len=131000, depths=[1024, 16384, 30000, 60000, 90000, 125000])
PIN_CONDS = ["none", "near_high_scramble", "near_mid_scramble", "near_low_scramble", "far_high_scramble", "far_mid_scramble",
             "far_low_scramble", "far_low_shared", "far_high_drop"]


# ---- bands and conditions -------------------------------------------------------------------------------------------------------
class Spec:
    """Dims of each band group of a head: d dims, the first `rot` rotary (P = rot / 2 planes, plane j = dims j, j + P), the rest
    position-free (counted as low)."""

    def __init__(self, d, rot, inv, L, js=None):
        self.d, self.rot, self.P = d, rot, rot // 2
        period = 2 * math.pi / inv.double().cpu()
        hi_end = int((period < 256).sum())
        lo0 = js if js is not None else next(j for j in range(self.P) if period[j] / 2 > L)
        self.planes = {"high": range(0, hi_end), "mid": range(hi_end, lo0), "low": range(lo0, self.P)}
        self.inv = inv.float()

    def dims(self, g, dev):
        m = torch.zeros(self.d, dtype=torch.bool, device=dev)
        if g == "all":
            m[:] = True
            return m
        for gg in (("high", "mid") if g == "highmid" else (g,)):
            for j in self.planes[gg]:
                m[j] = m[j + self.P] = True
            if gg == "low":
                m[self.rot:] = True                          # position-free dims (Qwen3.5), frequency 0
        return m

    def pairs(self, g, dev):
        """Index pairs (a, b) of the dims of group g rotated together by a scramble, and the column of each pair in the phase table:
        rotary plane j = (j, j + P), column j; position-free dims (Qwen3.5) = (rot + k, rot + k + h), h = (d - rot) / 2, column P + k."""
        a, b, col = [], [], []
        for gg in (("high", "mid") if g == "highmid" else (g,)):
            for j in self.planes[gg]:
                a.append(j); b.append(j + self.P); col.append(j)
            if gg == "low" and self.rot < self.d:
                h = (self.d - self.rot) // 2
                for k in range(h):
                    a.append(self.rot + k); b.append(self.rot + k + h); col.append(self.P + k)
        t = lambda x: torch.tensor(x, dtype=torch.long, device=dev)
        return t(a), t(b), t(col)

    def conds(self, pin=False):
        """Conditions that exist for this model (no mid group: no mid / highmid rows); pin: those of the pinned mode."""
        cs = PIN_CONDS if pin else CONDS
        if len(self.planes["mid"]) == 0:
            return [c for c in cs if "_mid_" not in c and "_highmid_" not in c]
        return list(cs)

    def fields(self, cond, dev, heads=None):
        """{field: (static dims, drop dims)} for "near" and "far": (d,) masks, or (H, d) with heads (H,) bool: only those query heads."""
        f = self._fields(cond, dev)
        if heads is not None:
            assert not cond.endswith(("_scramble", "_shared")), "scramble: all heads only"
            f = {k: tuple(heads[:, None] & m[None] for m in v) for k, v in f.items()}
        return f

    def _fields(self, cond, dev):
        z = torch.zeros(self.d, dtype=torch.bool, device=dev)
        f = {"near": (z, z), "far": (z, z)}
        if cond == "none":
            return f
        if cond.endswith("_scramble"):                       # third entry: the pairs to scramble (static and drop dims stay empty)
            fld, g, _ = cond.split("_")
            f[fld] = (z, z, self.pairs(g, dev))
            return f
        if cond.endswith("_shared"):                         # a scramble with one phase per pair for every key: a fourth entry of the pairs
            fld, g, _ = cond.split("_")
            f[fld] = (z, z, self.pairs(g, dev) + (True,))
            return f
        if cond == "far_static":
            f["far"] = (self.dims("low", dev), self.dims("highmid", dev))
        elif cond == "far_drop":
            f["far"] = (z, self.dims("all", dev))
        else:
            fld, g, mode = cond.split("_")
            m = self.dims(g, dev)
            f[fld] = (m, z) if mode == "static" else (z, m)
        return f

    def static(self, cond):
        return cond.endswith("static")


def rot_const(mean, cos, sin, rot):
    """The rotated mean (n, h, d) bf16 of a constant vector mean (h, d) float32 at the rows of cos / sin (n, P) (rotate_half)."""
    P = rot // 2
    n, h = cos.shape[0], mean.shape[0]
    a, b = mean[:, :P], mean[:, P:rot]
    c, s = cos.float()[:, None], sin.float()[:, None]
    out = torch.empty(n, h, mean.shape[1], device=cos.device, dtype=torch.float32)
    out[..., :P] = a * c - b * s
    out[..., P:rot] = b * c + a * s
    out[..., rot:] = mean[:, rot:]
    return out.to(BF)


def head_sets(model, frac=None):
    """Layer-balanced streaming / retrieval query-head sets (layers, H) bool from the per-query DuoAttention gates, exactly as the
    head-band table (tools/stream_static.py cmd_scramble): the retrieval half = duo.sparsify(g, 0.5); in every layer the k lowest gates
    against the k highest, k = the smaller of the layer's two counts, ties broken by fixed noise (seed 1)."""
    from lofar.heads import duo
    from lofar.paths import OUTPUTS
    g = duo.load(os.path.join(OUTPUTS, "heads", model, "duoq"))
    half = duo.sparsify(g, 0.5).astype(bool)
    lo, hi = np.zeros_like(half), np.zeros_like(half)
    tie = np.random.default_rng(1).random(g.shape) * 1e-6
    k50 = np.array([int(min(half[l].sum(), (~half[l]).sum())) for l in range(g.shape[0])])
    ks = k50
    if frac:                                 # the most extreme heads only: frac of all query heads per side, spread over the layers in
        target = round(frac * g.size)        # proportion to the layer-balanced counts (largest remainders), so the sets stay balanced
        raw = k50 * target / k50.sum()
        ks = np.floor(raw).astype(int)
        for l in np.argsort(-(raw - ks), kind="stable")[: target - ks.sum()]:
            ks[l] += 1
    for l in range(g.shape[0]):
        k = int(ks[l])
        order = np.argsort(g[l] + tie[l])
        lo[l, order[:k]] = True; hi[l, order[len(order) - k:]] = True
    return {"streaming": lo, "retrieval": hi}


def keys_for(K, Mk, V, st, H):
    """Keys (and values) of a pass whose static dims are st: (d,) or (H, d).  Per-head masks that differ inside a key head's group need
    keys per query head (the group's other heads keep their true keys): K, Mk, V repeated to H heads."""
    if not st.any():
        return K, V
    Hk = K.shape[1]
    if st.dim() == 1:
        return subst(K, Mk, st, torch.zeros_like(st)), V
    g = st.view(Hk, H // Hk, -1)
    if bool((g == g[:, :1]).all()):
        stk = g[:, 0]
        return subst(K, Mk, stk, torch.zeros_like(stk)), V
    r = H // Hk
    return subst(K.repeat_interleave(r, 1), Mk.repeat_interleave(r, 1), st, torch.zeros_like(st)), V.repeat_interleave(r, 1)


def subst(x, M, static, drop):
    """x (n, h, d) with the static dims taken from M and the dropped dims zero."""
    if static.any():
        x = torch.where(static, M, x)
    if drop.any():
        x = x.masked_fill(drop, 0)
    return x


_PHASE = {}


def phases(n, cols, dev):
    """Random phases (n, cols) float32 in [0, 2 pi): row = key position, column = pair; fixed seed, so every layer, chunk and condition
    sees the same phase for the same key and plane."""
    k = (str(dev), cols)
    t = _PHASE.get(k)
    if t is None or t.shape[0] < n:
        g = torch.Generator(device="cpu").manual_seed(20261127)
        t = (torch.rand(max(n, 1 << 18), cols, generator=g) * (2 * math.pi)).to(dev)
        _PHASE[k] = t
    return t[:n]


def scramble(K, n0, pairs):
    """K (n, Hk, d) keys of positions n0 .. n0 + n - 1 with each pair (a, b) rotated by the key's random phase of its column; with a
    fourth entry in pairs every key gets the phases of position 0 (one phase per pair for all keys)."""
    a, b, col, *shared = pairs
    if a.numel() == 0:
        return K
    ph = phases(n0 + K.shape[0], int(col.max()) + 1, K.device)                    # (n0 + n, columns)
    ph = ph[:1, col] if shared else ph[n0:, col]                                  # (n or 1, pairs)
    c, s = torch.cos(ph)[:, None], torch.sin(ph)[:, None]
    ka, kb = K[..., a].float(), K[..., b].float()
    K = K.clone()
    K[..., a] = (ka * c - kb * s).to(K.dtype)
    K[..., b] = (kb * c + ka * s).to(K.dtype)
    return K


# ---- the fast path: FlashAttention passes ---------------------------------------------------------------------------------------
def kattn(q, K, V, scale, causal, window=None):
    from bands import kattn as k
    return k(q, K, V, scale, causal, window)


def merge(parts):
    from bands import merge as m
    return m(parts) if len(parts) > 1 else parts[0][0]


def _rows_with(o, l, has):
    return (o * has[..., None]).nan_to_num(), torch.where(has, l, torch.full_like(l, float("-inf")))


def attend(qr, Kr, V, Mq, Mk, fields, q0, q1, L, ns, scale):
    """Rows [q0, q1): qr (c, H, d) true rotated queries; Kr, V (>= q1, Hk, d) true rotated keys and values of rows [0, q1); Mq
    (c, H, d), Mk (>= q1, Hk, d) the rotated means (None without a static band).  -> o (c, H, d) float32."""
    c, dev = q1 - q0, qr.device
    rows = torch.arange(q0, q1, device=dev)
    parts = []
    if q0 < ns:                                              # sinks: true queries and keys, causal for the first rows
        assert q0 == 0
        s1 = min(ns, q1)
        o = torch.zeros(c, qr.shape[1], qr.shape[2], device=dev)
        l = torch.full((c, qr.shape[1]), float("-inf"), device=dev)
        o[:s1], l[:s1] = kattn(qr[:s1], Kr[:s1], V[:s1], scale, True)
        if q1 > ns:
            o[s1:], l[s1:] = kattn(qr[s1:], Kr[:ns], V[:ns], scale, False)
        parts.append((o, l))
    else:
        parts.append(kattn(qr, Kr[:ns], V[:ns], scale, False))
    st, dr, *sc = fields["near"]
    kb = max(ns, q0 - L)                                     # recent field: keys max(ns, r - L) .. r
    if q1 > kb:
        qn = subst(qr, Mq, st, dr)
        kn, vn = keys_for(Kr[kb:q1], None if Mk is None else Mk[kb:q1], V[kb:q1], st, qr.shape[1])
        if sc:
            kn = scramble(kn, kb, sc[0])
        parts.append(_rows_with(*kattn(qn, kn, vn, scale, True, (L, 0)), (rows >= ns)[:, None]))
    ske = q1 - L - 1                                         # far field: keys ns .. r - L - 1
    if ske > ns:
        st, dr, *sc = fields["far"]
        qf = subst(qr, Mq, st, dr)
        kf, vf = keys_for(Kr[ns:ske], None if Mk is None else Mk[ns:ske], V[ns:ske], st, qr.shape[1])
        if sc:
            kf = scramble(kf, ns, sc[0])
        parts.append(_rows_with(*kattn(qf, kf, vf, scale, True), (rows > L + ns)[:, None]))
    return merge(parts)


def pin_rows(xr, xu, low, cos=None, sin=None):
    """Rows of the pinned far pass: xr (n, h, d) rotated rows with the dims low ((d,) bool) taken from the un-rotated rows xu, as they
    are (keys: position 0) or rotated by cos / sin (P,) (queries: all at position L).  A far key's low bands then score at lag L."""
    if cos is not None:
        P = cos.shape[0]
        a, b = xu[..., :P].float(), xu[..., P:].float()
        xu = torch.cat([a * cos - b * sin, b * cos + a * sin], -1).to(xr.dtype)
    return torch.where(low, xu, xr)


def attend_pin(qr, Kr, V, qp, Kp, fields, q0, q1, L, scale):
    """Rows [q0, q1) of the pinned mode, two fields and no sinks: recent = keys of lag <= L with the true rotated queries qr (c, H, d)
    and keys Kr (>= q1, Hk, d); far = every key of lag > L with qp (c, H, d; None when no row has far keys) and Kp (>= q1, Hk, d), the
    pin_rows of them.  Drop and scramble of a field as in attend.  -> o (c, H, d) float32."""
    rows = torch.arange(q0, q1, device=qr.device)
    st, dr, *sc = fields["near"]
    kb = max(0, q0 - L)                                      # recent field: keys max(0, r - L) .. r
    kn = scramble(Kr[kb:q1], kb, sc[0]) if sc else Kr[kb:q1]
    parts = [kattn(subst(qr, None, st, dr), kn, V[kb:q1], scale, True, (L, 0))]
    ske = q1 - L - 1                                         # far field: keys 0 .. r - L - 1
    if ske > 0:
        st, dr, *sc = fields["far"]
        kf = scramble(Kp[:ske], 0, sc[0]) if sc else Kp[:ske]
        parts.append(_rows_with(*kattn(subst(qp, None, st, dr), kf, V[:ske], scale, True), (rows > L)[:, None]))
    return merge(parts)


# ---- the reference: every band's logit from the closed form, float32 ------------------------------------------------------------
def attend_ref(qu, ku, v, mq, mk, spec, fields, q0, L, ns, scale, pin=False):
    """Rows q0 .. q0 + c - 1: qu (c, H, d) un-rotated queries, ku, v (q1, Hk, d) un-rotated keys and values of rows [0, q1), mq (H, d),
    mk (Hk, d) the means.  Logits Re(zq conj(zk) e^{i(m-n) theta}) per plane plus the position-free dot products, by field; pin: the
    low planes of the far field at lag L instead of m - n (call it with ns 0).  A scramble rotates the un-rotated keys of its field."""
    c, H, d = qu.shape
    q1, Hk = ku.shape[0], ku.shape[1]
    rep = H // Hk
    dev = qu.device
    P, rot = spec.P, spec.rot
    m_ = torch.arange(q0, q0 + c, device=dev)[:, None]
    n_ = torch.arange(q1, device=dev)[None]
    lag = (m_ - n_).double()
    kk = ku.float().repeat_interleave(rep, 1)
    mkk = mk.float().repeat_interleave(rep, 0)
    vv = v.float().repeat_interleave(rep, 1)

    def logits(field):
        st, dr, *sc = (torch.zeros(d, dtype=torch.bool, device=dev),) * 2 if field == "sink" else fields[field]
        qa = torch.where(st, mq.float()[None], qu.float()).masked_fill(dr, 0)        # content of each dim: true, mean, or zero
        ka = torch.where(st, mkk[None], kk)
        if sc:
            ka = scramble(ka, 0, sc[0])
        held = spec.planes["low"] if pin and field == "far" else ()                  # planes scored at lag L
        s = torch.zeros(H, c, q1, device=dev)
        for j in range(P):
            zq = torch.complex(qa[..., j], qa[..., j + P])                            # (c, H)
            zk = torch.complex(ka[..., j], ka[..., j + P])                            # (q1, H)
            prod = zq.T[:, :, None] * zk.conj().T[:, None, :]                        # (H, c, q1)
            ph = (torch.full_like(lag, L) if j in held else lag) * spec.inv[j].double().item()
            s += prod.real * torch.cos(ph).float()[None] - prod.imag * torch.sin(ph).float()[None]
        if rot < d:
            s += torch.einsum("chd,nhd->hcn", qa[..., rot:], ka[..., rot:])
        return s * scale

    causal = (n_ <= m_)
    sink = (n_ < ns) & causal
    near = (n_ >= ns) & (m_ - n_ <= L) & causal
    far = (n_ >= ns) & (m_ - n_ > L) & causal
    s = torch.full((H, c, q1), float("-inf"), device=dev)
    for name, msk in (("sink", sink), ("near", near), ("far", far)):
        if msk.any():
            s = torch.where(msk[None], logits(name), s)
    p = torch.softmax(s, -1)
    return torch.einsum("hcn,nhd->chd", p, vv)


# ---- engine models -------------------------------------------------------------------------------------------------------------
class EngineRun:
    """Llama-3 / Qwen3 on the engine: per layer the QKV GEMM and the fused QK norm + rotation for all rows (by 8192), attention by
    chunks of cq rows, then the output projection and MLP (after_attention_rows), as the engine's own prefill."""

    def __init__(self, model, L, ns, js, arena_gb=40.0, cq=8192):
        from lofar.engine.bound import Bound
        from lofar.engine.engine import Engine
        from lofar.methods import build
        from lofar.methods.options import resolve
        self.eng = eng = Engine(model, arena_gb=arena_gb)
        a = self.a = eng.a
        self.b = Bound(eng, build("plain", eng, resolve("plain", eng, {})))
        self.spec = Spec(a.d, a.d, eng.inv0, L, js)
        import bands as _b                                  # Gemma 2: the soft cap of its attention scores in every pass
        _b.SOFTCAP = float(a.attn_softcap or 0.0)
        self.L, self.ns, self.cq = L, ns, cq
        self.means = None
        self.heads = None                                    # (layers, H) bool: only these query heads are changed
        self.pin = False                                     # the pinned mode: attend_pin instead of attend
        self.sh = eng.shards[0]
        assert len(eng.shards) == 1

    def run(self, ids, cond="none", mode="fast", collect=False, ref_cq=None):
        """Hidden states h (T, D) after the last layer (before the final norm).  collect: add the layer's un-rotated q / k (rows from
        ns on) to self._sum.  mode "ref": attention from attend_ref (float32, all rows at once)."""
        from lofar.engine.prefill import SUB
        eng, a, sh = self.eng, self.a, self.sh
        T = len(ids)
        ids = torch.as_tensor(ids, device=sh.device)
        tab = self.b.tables(T, T)
        std = self.b.on(sh)["std"] if hasattr(self.b, "on") else tab["std"]
        cos, sin = std
        need_u = collect or mode == "ref" or self.pin
        static = self.spec.static(cond)
        assert not (self.pin and static), "the pinned mode has no static conditions"
        low = self.spec.dims("low", sh.device) if self.pin else None
        with sh.scope():
            mark = sh.arena.mark()
            take = sh.arena.take
            Q, K, V = take(1, T, a.H, a.d), take(1, T, a.Hk, a.d), take(1, T, a.Hk, a.d)
            Qu, Ku = (take(1, T, a.H, a.d), take(1, T, a.Hk, a.d)) if need_u else (None, None)
            h = take(T, a.D)
            torch.index_select(eng.w.embed, 0, ids, out=h)
            rb = eng.rows(SUB)
            slot = torch.zeros(T, dtype=torch.int32, device=sh.device)
            pos = torch.arange(T, dtype=torch.int32, device=sh.device)
            dst, cs, sn = [Q, K, V], [cos, cos, None], [sin, sin, None]
            srcs = [0, 1, 2]
            if need_u:
                dst += [Qu, Ku]; cs += [None, None]; sn += [None, None]; srcs += [0, 1]
            cfg = []
            for s_ in srcs:
                cfg.extend([s_, 0, 0, 1, 0, 0])
            args = (dst, cs, sn, [None] * len(dst), [None] * len(dst), [None] * len(dst), cfg)
            for li in range(a.layers):
                L_ = eng.w.layers[li]
                if a.is_gdn(li):                         # a Gated DeltaNet / JetBlock layer: as the engine computes it, no intervention
                    eng.gdn.rows(li, h, rb, None)
                    continue
                hsel = None if self.heads is None else torch.as_tensor(self.heads[li], device=sh.device)
                fields = self.spec.fields(cond, sh.device, hsel)
                for s in range(0, T, SUB):
                    e = min(s + SUB, T)
                    rs, hs = rb.slice(e - s), h[s:e]
                    if eng.pre:
                        eng.combine(hs, None, rs.x, L_.norm_attn, 0)
                    eng.to_qkv(li, eng.layer_input(hs, rs), rs.P)
                    eng.qkv(rs.P, slot[s:e], pos[s:e], L_, args)
                if collect:
                    self._sum[li][0] += Qu[0, self.ns:].float().sum(0)
                    self._sum[li][1] += Ku[0, self.ns:].float().sum(0)
                    self._cnt[li] += T - self.ns
                mq = mk = Mk = None
                if static or mode == "ref":
                    mq, mk = self.means[li]
                if static and mode == "fast":
                    Mk = rot_const(mk, cos[:T], sin[:T], a.d)
                O = torch.empty(T, a.H, a.d, device=sh.device, dtype=BF)
                if a.is_sliding(li):                     # a sliding-window layer (Gemma 2, Jet-Nemotron): the exact window, no
                    for q0 in range(0, T, self.cq):      # intervention (in the float32 reference too)
                        q1 = min(q0 + self.cq, T)
                        O[q0:q1] = kattn(Q[0, q0:q1], K[0, :q1], V[0, :q1], a.scale, True, (a.sliding_window - 1, 0))[0].to(BF)
                elif mode == "ref":
                    step = ref_cq or T
                    for q0 in range(0, T, step):
                        q1 = min(q0 + step, T)
                        O[q0:q1] = attend_ref(Qu[0, q0:q1], Ku[0, :q1], V[0, :q1], mq, mk, self.spec, fields, q0, self.L,
                                              0 if self.pin else self.ns, a.scale, self.pin).to(BF)
                elif self.pin:                           # far queries at position L (the table's row L), far keys at position 0
                    Kp = pin_rows(K[0], Ku[0], low)
                    for q0 in range(0, T, self.cq):
                        q1 = min(q0 + self.cq, T)
                        qp = pin_rows(Q[0, q0:q1], Qu[0, q0:q1], low, cos[self.L], sin[self.L]) if q1 > self.L + 1 else None
                        O[q0:q1] = attend_pin(Q[0, q0:q1], K[0, :q1], V[0, :q1], qp, Kp, fields, q0, q1, self.L, a.scale).to(BF)
                else:
                    for q0 in range(0, T, self.cq):
                        q1 = min(q0 + self.cq, T)
                        Mq = rot_const(mq, cos[q0:q1], sin[q0:q1], a.d) if static else None
                        O[q0:q1] = attend(Q[0, q0:q1], K[0, :q1], V[0, :q1], Mq, Mk, fields, q0, q1, self.L, self.ns, a.scale).to(BF)
                Of = O.view(T, a.H * a.d)
                for s in range(0, T, SUB):
                    e = min(s + SUB, T)
                    eng.after_attention_rows(li, Of[s:e], h[s:e], rb.slice(e - s))
            out = h.clone()
            sh.arena.release(mark) if hasattr(sh.arena, "release") else eng.release([mark])
        return out

    def logits(self, h):
        """Logits (n, vocab) float32 of hidden states h (n, D), by slices."""
        from lofar.engine.prefill import HEAD_ROWS
        eng, sh = self.eng, self.sh
        out = []
        with sh.scope():
            mark = sh.arena.mark()
            rb = eng.rows(HEAD_ROWS)
            for s in range(0, h.shape[0], HEAD_ROWS):
                e = min(s + HEAD_ROWS, h.shape[0])
                rs = rb.slice(e - s)
                eng.combine(h[s:e].contiguous(), None, rs.x, eng.w.norm, 0)
                out.append(eng.head(rs.x).float())
            sh.arena.release(mark) if hasattr(sh.arena, "release") else eng.release([mark])
        return torch.cat(out)

    def compute_means(self, windows):
        a = self.a
        self._sum = [[torch.zeros(a.H, a.d, device=self.sh.device), torch.zeros(a.Hk, a.d, device=self.sh.device)] for _ in range(a.layers)]
        self._cnt = [0] * a.layers
        for ids in windows:
            self.run(ids, "none", collect=True)
        self.means = [(s[0] / max(n, 1), s[1] / max(n, 1)) for s, n in zip(self._sum, self._cnt)]   # GDN layers: no means (n = 0)


# ---- hybrids (Hugging Face) -----------------------------------------------------------------------------------------------------
def hybrid_class():
    from bands import Bands

    class HybridRun(Bands):
        """Qwen3.5 / Gemma 4: the HF model with its full-attention / global layers replaced by the passes above."""

        def __init__(self, model, L, ns, cq=8192):
            super().__init__(model, L=L, ns=ns, cq=cq)
            self.spec = Spec(self.d, self.rot, self.inv, L)
            self.mode, self.collect, self.means, self.ref_cq = "fast", False, None, None

        def alloc(self, T):
            super().alloc(T)
            n = len(self.idx)
            dev = self.inv.device
            self.Kr = [torch.empty(T, self.Hk, self.d, device=dev, dtype=BF) for _ in range(n)]
            self.Mk = [None] * n
            if self.spec.static(self.cond) and self.mode == "fast":
                ang = torch.arange(T, device=dev).float()[:, None] * self.inv[None]
                cos, sin = ang.cos(), ang.sin()
                self.Mk = [rot_const(self.means[j][1], cos, sin, self.rot) for j in range(n)]

        def attend(self, m, j, x):
            c = x.shape[1]
            q0, q1 = self.pos, self.pos + c
            h = x[0]
            q, k, v, gate = self.project(m, h)
            self.K[j][q0:q1], self.V[j][q0:q1] = k, v
            rows = torch.arange(q0, q1, device=h.device)
            ang = rows.float()[:, None] * self.inv[None]
            self.Kr[j][q0:q1] = self.rotate(k, ang)
            if self.collect:
                lo = max(q0, self.ns)
                if q1 > lo:
                    self._sum[j][0] += q[lo - q0:].float().sum(0)
                    self._sum[j][1] += k[lo - q0:].float().sum(0)
                    self._cnt[j] += q1 - lo
            fields = self.spec.fields(self.cond, h.device)
            if self.mode == "ref":
                mq, mk = self.means[j]
                o = attend_ref(q, self.K[j][:q1], self.V[j][:q1], mq, mk, self.spec, fields, q0, self.L, self.ns, self.scale)
            else:
                qr = self.rotate(q, ang)
                Mq = None
                if self.spec.static(self.cond):
                    Mq = rot_const(self.means[j][0], ang.cos(), ang.sin(), self.rot)
                o = attend(qr, self.Kr[j][:q1], self.V[j][:q1], Mq, self.Mk[j], fields, q0, q1, self.L, self.ns, self.scale)
            return self.output(m, o, gate, x.dtype)

        def run(self, ids, cond="none", mode="fast"):
            self.cond, self.mode = cond, mode
            return self.forward(torch.as_tensor(ids, device="cuda"))

        def compute_means(self, windows):
            n = len(self.idx)
            dev = self.inv.device
            self._sum = [[torch.zeros(self.H, self.d, device=dev), torch.zeros(self.Hk, self.d, device=dev)] for _ in range(n)]
            self._cnt = [0] * n
            self.collect = True
            for ids in windows:
                self.run(ids, "none")
            self.collect = False
            self.means = [(s[0] / k, s[1] / k) for s, k in zip(self._sum, self._cnt)]

    return HybridRun


# ---- driver ---------------------------------------------------------------------------------------------------------------------
def load(a):
    if a.model in ENGINE:
        cfg = dict(ENGINE[a.model], **(PIN if a.pin else {}))
        from transformers import AutoTokenizer
        from lofar.model.registry import entry
        from lofar.model.spec import snapshot
        tok = AutoTokenizer.from_pretrained(snapshot(entry(a.model).repo))
        run = EngineRun(a.model, a.L or cfg["L"], a.ns, cfg["js"], arena_gb=a.arena)
        return tok, run, cfg
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from lofar.sources import MODEL_REVISIONS
    rev = MODEL_REVISIONS.get(a.model)              # the pinned commit of the Hugging Face repo, if it has one
    tok = AutoTokenizer.from_pretrained(a.model, revision=rev)
    model = AutoModelForCausalLM.from_pretrained(a.model, revision=rev, dtype=BF).to("cuda").eval()
    cfg = dict(HYBRID)
    if a.check:                                              # the unmodified model, before its attention layers are replaced
        ids = pp.stream_ids(tok, a.check_T, 0, books=pp.HELDOUT16)[:a.check_T]
        z = model(torch.tensor(ids, device="cuda")[None]).logits[0].float()
        cfg["ref_nll"] = float(torch.nn.functional.cross_entropy(z[:-1], torch.tensor(ids[1:], device="cuda")))
        del z
    run = hybrid_class()(model, a.L or cfg["L"], a.ns)
    run.hf = model
    return tok, run, cfg


def nll_of(run, ids, h, lo):
    """Summed NLL of the targets ids[lo + 1:] from hidden states h[lo:-1]."""
    tgt = torch.as_tensor(ids, device=h.device)
    tot, n = 0.0, 0
    for s in range(lo, len(ids) - 1, 4096):
        e = min(s + 4096, len(ids) - 1)
        z = run.logits(h[s:e])
        tot += float(torch.nn.functional.cross_entropy(z, tgt[s + 1:e + 1], reduction="sum")); n += e - s
    return tot, n


def check(a, tok, run, cfg):
    """(1) The unchanged path against the model's own forward; (2) the fast passes against the float32 reference on a short text with a
    small recent field (every field present), every condition (--pin: those of the pinned mode, pinned)."""
    name = a.model.split("/")[-1]
    ids = pp.stream_ids(tok, a.check_T, 0, books=pp.HELDOUT16)[:a.check_T]
    run.L, run.ns = a.check_L, a.check_ns
    if hasattr(run, "spec"):
        run.spec = Spec(run.spec.d, run.spec.rot, run.spec.inv, run.L, ENGINE.get(a.model, {}).get("js"))
    if isinstance(run, EngineRun):
        from lofar.engine.generate import Generator
        from lofar.methods import build
        from lofar.methods.options import resolve
        g = Generator(run.eng, build("plain", run.eng, resolve("plain", run.eng, {})), tok, ())
        ref_nll = float(g.forward(ids, nll=True).mean())
    else:
        ref_nll = cfg["ref_nll"]
    windows = [pp.stream_ids(tok, a.check_T, s, books=pp.XLONG)[:a.check_T] for s in range(2)]
    run.compute_means(windows)
    h = run.run(ids, "none")
    t, n = nll_of(run, ids, h, 0)
    print(f"[check] {name}: unchanged path NLL {t / n:.5f}, model's own forward {ref_nll:.5f}", flush=True)
    worst = 0.0
    if a.pin:
        run.pin = True
    for cond in (a.conds.split(",") if a.conds not in ("all", "") else run.spec.conds(a.pin)):
        hf_, hr_ = run.run(ids, cond, "fast"), run.run(ids, cond, "ref")
        zf, zr = run.logits(hf_[-256:]), run.logits(hr_[-256:])
        tf, _ = nll_of(run, ids, hf_, 0)
        tr, _ = nll_of(run, ids, hr_, 0)
        lf, lr = torch.log_softmax(zf, -1), torch.log_softmax(zr, -1)
        dl = float((lf - lr).abs().max())
        agree = float((zf.argmax(-1) == zr.argmax(-1)).float().mean())
        worst = max(worst, abs(tf - tr) / n)
        print(f"[check] {cond:16s} NLL fast {tf / n:.5f} ref {tr / n:.5f} | last 256 rows: max |dlogp| {dl:.3f}, argmax agreement {agree:.3f}",
              flush=True)
    print(f"[check] worst NLL difference {worst:.5f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--conds", default="all")
    ap.add_argument("--what", default="ppl,pk")
    ap.add_argument("--L", type=int, default=0, help="recent field (default: the model's band runs)")
    ap.add_argument("--ns", type=int, default=128)
    ap.add_argument("--windows", type=int, default=16)
    ap.add_argument("--mean-windows", type=int, default=8)
    ap.add_argument("--arena", type=float, default=40.0)
    ap.add_argument("--tag", default="")
    ap.add_argument("--heads", default="", choices=["", "streaming", "retrieval", "streaming10", "retrieval10"],
                    help="only the layer-balanced streaming / retrieval query heads (per-query DuoAttention gates; engine models)")
    ap.add_argument("--pin", action="store_true", help="beyond the window (128k): the far field from key 0 with its low-frequency bands "
                    "held at lag L, no sink field; conditions none, <near|far>_<g>_<scramble|shared|drop> (engine models, all heads)")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--means-only", action="store_true", help="compute and save the means, nothing else (one machine per model; copy the file)")
    ap.add_argument("--check-T", type=int, default=1536); ap.add_argument("--check-L", type=int, default=256)
    ap.add_argument("--check-ns", type=int, default=16)
    a = ap.parse_args()
    assert not a.pin or (a.model in ENGINE and not a.heads), "--pin: engine models, all heads"
    tok, run, cfg = load(a)
    if a.heads:
        assert isinstance(run, EngineRun), "head sets: engine models only (gates exist for Llama-3-8B-Instruct, Qwen3-8B, Qwen3-4B)"
        run.heads = head_sets(a.model, 0.1 if a.heads.endswith("10") else None)[a.heads.replace("10", "")]
        print(f"[static] {a.heads} heads: {int(run.heads.sum())} of {run.heads.size} query heads, per layer {run.heads.sum(1).tolist()}", flush=True)
    if a.check:
        return check(a, tok, run, cfg)
    name = a.model.split("/")[-1]
    out = f"{OUTPUTS}/static_attn"; os.makedirs(out, exist_ok=True)
    T = cfg["T"]
    mpath = f"{out}/means_{name}_L{run.L}.pt"
    if a.pin:                                                # no static condition, so no means
        run.pin = True
    elif os.path.exists(mpath):
        run.means = [(q.cuda(), k.cuda()) for q, k in torch.load(mpath)]
    else:
        t0 = time.time()
        run.compute_means([pp.stream_ids(tok, T, s, books=pp.XLONG)[:T] for s in range(a.mean_windows)])
        torch.save([(q.cpu(), k.cpu()) for q, k in run.means], mpath)
        print(f"[static] means from {a.mean_windows} x {T} tokens in {time.time() - t0:.0f}s -> {mpath}", flush=True)
    if a.means_only:
        return
    path = f"{out}/{name}_L{run.L}{'_' + a.heads if a.heads else ''}{a.tag}.json"
    if a.pin:
        path = f"{out}/{name}_pin_L{run.L}_T{T}{a.tag}.json"
    res = json.load(open(path)) if os.path.exists(path) else {}
    conds = run.spec.conds(a.pin) if a.conds == "all" else a.conds.split(",")
    print(f"[static] {name}{' pinned' if a.pin else ''}: T {T}, L {run.L}, "
          f"groups {dict((k, (v.start, v.stop)) for k, v in run.spec.planes.items())}, conditions {conds}", flush=True)
    wins = [pp.stream_ids(tok, T, s, books=pp.HELDOUT16)[:T] for s in range(a.windows)] if "ppl" in a.what else []
    for cond in conds:
        r = res.setdefault(cond, {})
        t0 = time.time()
        if "ppl" in a.what and "ppl" not in r:
            tot, n = 0.0, 0
            for ids in wins:
                h = run.run(ids, cond)
                t, k = nll_of(run, ids, h, 3 * T // 4 - 1)
                tot += t; n += k
            r["ppl"] = math.exp(tot / n)
        if "pk" in a.what and "pk" not in r:
            ok = []
            for D in cfg["depths"]:
                for i, key in enumerate(pk.keys(0, 5)):
                    ids, ans = pk.sample(tok, cfg["pk_len"], D, key, 0, i)
                    x = ids + ans[:-1]
                    h = run.run(x, cond)
                    z = run.logits(h[len(ids) - 1:])
                    ok.append(pk.score_logits(z.cpu().numpy(), ans)[0])
            r["pk"] = 100.0 * float(np.mean(ok))
            r["pk_by_depth"] = [100.0 * float(np.mean(ok[5 * i:5 * i + 5])) for i in range(len(cfg["depths"]))]
        json.dump(res, open(path, "w"), indent=1)
        print(f"[static] {cond}: ppl {r.get('ppl', float('nan')):.3f}  passkey {r.get('pk', float('nan')):.0f}%  "
              f"by depth {[int(x) for x in r.get('pk_by_depth', [])]}  ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
