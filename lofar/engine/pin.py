"""Runtime of LoFaR, one prompt at a time.  Near pass (exact RoPE), sink pass (fast planes at the true lag, slow planes pinned) and
far pass (64-dim compact slow planes) form one softmax; the far pass carries the pivot and, in the Llama recipe, the count-model
gate read from two extra far passes.  Same kernels and layer program as the other methods."""
import math
import os
import types

import numpy as np
import torch

from lofar.engine import farstats as fs
from lofar.engine.prefill import SUB, final_rows
from lofar.kernels import BACKENDS, GRAPHS, PARTS, Eager, attn, attn_meta, lc
from lofar.methods.lofar import FAR_DIM

BF = torch.bfloat16
GATE_T = 32.0
NAMES = ("near", "sink", "far")
STEP_NAMES = NAMES + ("win",)                                                   # "win": the sliding window of a Gemma 2 layer
Q64_OUT = 2                                                                    # index of the far query among the qkv outputs (_outs)
# The fused decode (LOFAR_FUSED_DECODE): a decode step of a pivot-only recipe runs each layer as qkv (which writes the far query
# times lambda), the near and the far attention call, and one kernel for the sink pass (in float32), the sink reference, the pivot
# constant and the merge, instead of three attention calls, merge and nine tensor kernels.  The sink pass sums in another order
# and the passes are merged before any rounding, so the logits differ from those of the plain path by the noise of bf16.
# The default, "auto": on with the FlashAttention-3 or FlashAttention-2 backend and the fused kernels; off with the FA4 and the
# PyTorch backend.  1 asks for it on any backend; 0 is the plain path.
_FUSED = os.environ.get("LOFAR_FUSED_DECODE", "auto")
FUSED_DECODE = _FUSED == "1" or (_FUSED == "auto" and BACKENDS.get("attn") in ("fa3", "fa2") and hasattr(lc, "sink_merge"))
# FA2: the fused decode without the unmerged splits (FA3 only), i.e. the near and far calls and lc.sink_merge.
# With the fused decode a layer's attention is, after qkv, one of (LOFAR_DECODE_PARTS, default 2):
#   0  the far and the recent attention call with their own combine kernels, then lc.sink_merge;
#   1  both calls leave their splits unmerged and share one count kernel per step with the other layers; lc.merge_parts does the
#      sink pass and merges every split with it, in float32 with one rounding;
#   2  as 1 while the far field is small, and from branch_min_bytes() of far keys and values on two branches of the captured
#      graph: the far call on one; the sink pass (lc.near_parts on the sink chunk) and the recent call on the other; then
#      lc.merge_chunks.  A far block takes a whole SM (its registers), so the side branch runs on the SMs the far call leaves free
#      and behind the far call's memory traffic: it has to be launched behind the far call, and it takes several times as long as
#      alone.  That is hidden once the far call is longer.
DECODE_PARTS = int(os.environ.get("LOFAR_DECODE_PARTS", "2"))
BRANCH_MIN_MB = float(os.environ.get("LOFAR_BRANCH_MIN_MB", "0"))    # the far field's size from which the branches are used; 0: branch_min_bytes()
PART_KEYS = 128                                              # kPartKeys of the fused kernels


def branch_min_bytes(Hk):
    """Far keys and values (bytes per layer) from which the two branches beat the calls in a row, for Hk key heads.  Below that the
    side branch, slow beside the far call, is longer than the far call itself."""
    return (160 + 4 * Hk) * 2 ** 20


STEP_WORDS = 7                                               # int64 words of a shard's step-input buffer (Seg.buf)


class PinSegment:
    """What one shard needs for a decode step."""

    def __init__(self, run, sh):
        eng, a, take = run.eng, run.a, sh.arena.take
        dev = sh.device
        self.sh = sh
        self.fast = (torch.arange(a.d // 2, device=dev) < run.cf).to(torch.uint8)      # 1: plane rotated at its true position
        self.tabs = {}
        self.r = eng.rows(1, sh)
        self.h = take(1, a.D)
        self.logits = take(1, a.vocab) if sh is eng.last else None
        self.q = {"std": take(1, 1, a.H, a.d), "qf": take(1, 1, a.H, a.d), "q64": take(1, 1, a.H, FAR_DIM)}
        if run.pinall:                                   # far_pin_all: the full-width far query, every plane at L_c
            self.q["qp"] = take(1, 1, a.H, a.d)
        # The inputs of a decode step live in one buffer, which PinRun.step fills with one copy from the host: the token and the
        # position as int64, then as int32 the position, the key count of every pass and the same counts with a floor of 1 (what the
        # attention calls take).  The tensors below are views of it, at fixed addresses for the captured graph.
        self.buf = torch.zeros(STEP_WORDS, device=dev, dtype=torch.int64)
        i32 = self.buf.view(torch.int32)
        self.tid, self.pos64, self.pos = self.buf[0:1], self.buf[1:2], i32[4:5]
        k = len(STEP_NAMES)
        self.count = {n: i32[5 + i:6 + i] for i, n in enumerate(STEP_NAMES)}
        self.used = {n: i32[5 + k + i:6 + k + i] for i, n in enumerate(STEP_NAMES)}
        self.host = torch.zeros(STEP_WORDS, dtype=torch.int64)
        if dev.type == "cuda":
            self.host = self.host.pin_memory()
        self.host64, self.host32 = self.host.numpy(), self.host.view(torch.int32).numpy()
        self.slot = torch.zeros(1, device=dev, dtype=torch.int32)
        self.o = {n: take(1, 1, a.H, a.d) for n in NAMES}
        self.args = None
        self.lam = torch.ones(1, device=dev, dtype=torch.float32)             # fused decode: the row's lambda, read by qkv
        if run.branch:                                                         # lc.near_parts on the sink chunk
            P = 1
            self.none = torch.empty(0, device=dev, dtype=BF)
            self.po = torch.zeros(P, a.H, a.d, device=dev, dtype=torch.float32)
            self.pl = torch.zeros(P, a.H, device=dev, dtype=torch.float32)
            self.ref = torch.zeros(a.H, device=dev, dtype=torch.float32)


class PinRun:
    shared_window = False      # tests: the one-after-the-other prefill always keeps its standard keys as a window (see prefill)

    def __init__(self, eng, bound, rows, cq=32768, one_layer=False):
        self.eng, self.b, self.rows, self.cq = eng, bound, rows, cq
        self.one_layer = one_layer
        marks = eng.mark()
        self.m = m = bound.m
        a = eng.a
        self.a = a
        self.L, self.ns, self.cf = m.L, m.ns, m.cf
        self.scale = a.scale
        nL = a.layers
        p = min(m.L + 1, rows)
        # Gemma 2: a sliding-window layer keeps plain RoPE over its window (W - 1 rows back) and only a ring of its last W keys and
        # values; the far field, the sinks and the full value store are those of the global layers only.
        self.W = a.sliding_window if a.sliding else 0
        self.sl = [bool(a.sliding) and a.is_sliding(li) for li in range(nL)]
        self.gd = [a.is_gdn(li) for li in range(nL)]                           # Gated DeltaNet layers (Olmo Hybrid): no keys, a state
        self.g0 = next(li for li in range(nL) if not self.sl[li] and not self.gd[li])   # the first global layer (its shapes stand for all)
        pw = min(self.W, rows) if self.W else 0

        def per(glob, slid=None):
            """One tensor per layer: shape glob on a global layer, slid on a sliding-window layer (a stub of one row when None), a stub of
            one row on a Gated DeltaNet layer."""
            shape = {"a": glob, "s": slid or (1, 1) + tuple(glob[2:]), "g": (1, 1) + tuple(glob[2:])}
            kind = lambda li: "s" if self.sl[li] else ("g" if self.gd[li] else "a")      # noqa: E731
            if one_layer:                                                      # no decode follows: one layer's keys at a time
                one = {(sh.index, k): sh.arena.take(*shape[k]) for sh in eng.shards for k in {kind(li) for li in sh.layers} | {"a"}}
                return [one[(eng.shard_of[li].index, kind(li))] for li in range(nL)]
            return [eng.take(li, *shape[kind(li)]) for li in range(nL)]

        self.V = per((1, rows, a.Hk, a.d))
        self.Ks = per((1, rows, a.Hk, FAR_DIM))
        self.Ksink = per((1, m.ns, a.Hk, a.d))
        self.Kn = per((1, p, a.Hk, a.d), (1, pw, a.Hk, a.d))                  # the near ring, or a sliding layer's window ring
        self.Vn = per((1, p, a.Hk, a.d), (1, pw, a.Hk, a.d))
        self.true = bool(getattr(m, "far_true", False))                        # nothing pinned: far slow planes and sinks at the true distance
        self.wide = bool(getattr(m, "far_wide", False))                        # far_true keeping more than 32 planes: full-width far keys,
        self.pinall = bool(getattr(m, "far_pin_all", False))                    # ablation far_pin_all: every far band at L_c (ReRoPE's far field)
        self.full = bool(getattr(m, "far_full", False)) or self.wide or self.pinall   # the dropped planes zeroed in the far query (far_keep)
        self._keep = {}                                                        # ablation far_full: the far field keeps every band
        self.Kfull = per((1, rows, a.Hk, a.d)) if self.full else None            # every key in the sinks' layout (fast planes at the true
                                                                               # position, slow planes un-rotated)
        self.fused = self._fused_ok()
        self.parts = self.fused and DECODE_PARTS >= 1 and PARTS                # the attention of a layer in three launches
        self.branch = (self.parts and DECODE_PARTS >= 2 and hasattr(lc, "near_parts") and a.H // a.Hk <= 8 and a.d <= 128
                       and m.ns <= PART_KEYS)                                  # the sink pass and the recent call beside the far call
        self.branch_min = BRANCH_MIN_MB * 2 ** 20 if BRANCH_MIN_MB else branch_min_bytes(a.Hk)
        self.qkv_scales = self.fused and (eng.norm_mode != 2 or (a.d == 128 and a.H <= 32))   # qkv writes the far query times lambda
                                                                               # (the whole-projection QK norm: qkv_kernel's limits)
        self.gst = eng.gdn.alloc(1) if eng.gdn is not None and not one_layer else None   # the decode's GDN states (one sequence)
        self.seg = [PinSegment(self, sh) for sh in eng.shards]
        if a.gdn:                                                              # see Engine.zero_since
            eng.zero_since(marks)
        self.graphs = {}                                                       # near ring full (fused decode only) -> one graph per shard
        self.Kr = [None] * nL                                                  # the sink keys as the sink reference reads them (_sync_sinks)
        self.sbias = [None] * nL                                               # per layer (1, H, 1): added to the sink pass's lse
        if getattr(m, "sink_bias", None):
            import json
            for li, hd in json.load(open(m.sink_bias_heads)):
                if self.sbias[li] is None:
                    self.sbias[li] = torch.zeros(1, a.H, 1, device=self.V[li].device, dtype=torch.float32)
                self.sbias[li][0, hd, 0] = m.sink_bias
        self.st = [None] * nL                                                  # static_heads: per layer (S, G, qmean, kmean, dims mask, inv)
        if getattr(m, "static_heads", None):
            d = torch.load(m.static_heads, map_location="cpu")
            P = a.d // 2
            plane = torch.arange(a.d) % P                                      # rotate_half layout: plane j at dims j and j + P
            mask = plane < m.cf                                                # the fast and mid planes get the static term
            if d.get("band", "highmid") == "high":                            # the high-frequency planes only: those of a period
                period = 2 * math.pi / eng.inv0.double().cpu()                   # below 256 tokens
                mask = plane < int((period < 256).sum())
            elif d.get("band", "highmid") != "highmid":
                raise ValueError(f"static_heads band {d['band']}: high or highmid")
            for li in range(nL):
                if self.sl[li] or self.gd[li]:
                    continue
                S = torch.nonzero(d["heads"][li]).flatten()
                if len(S) == 0:
                    continue
                dev = self.V[li].device
                G = S // (a.H // a.Hk)
                qm, km = d["qmean"][li][S].float(), d["kmean"][li][G].float()
                if d.get("mode", "static") == "drop":                          # the planes removed, i.e. query and key
                    qm, km = torch.zeros_like(qm), torch.zeros_like(km)        # zero there (the rotated zero means of the static path)
                self.st[li] = (S.to(dev), G.to(dev), qm.to(dev), km.to(dev), mask.to(dev), eng.inv0.float().to(dev))
            self.st_slots = None

    def _sb(self, li, lse):
        """The sink pass's lse with the intervention's bias on the chosen heads (LoFaR sink_bias); unchanged without it."""
        b = self.sbias[li]
        return lse if b is None else lse + b.to(lse.dtype)

    # ---- far pass, shared by prefill and decode -------------------------------------------------------------------------------
    def lam_rows(self, pos):
        W = self.eng.entry.train
        lam = (pos.to(torch.float32).clamp(min=2).log() / math.log(W)).clamp(min=1.0)
        return 1.0 + self.m.c * (lam - 1.0)

    def pivot_off(self, lam, bp):
        """The far lse offset of the pivot at bp (raw dot products, delta applied), the far query being scaled by lam.  Without a soft
        cap: scale (1 - lam) bp, so that s -> p + lam (s - p).  With one (Gemma 2), the kernel scores the far keys as cap tanh(lam s / cap):
        the offset cap tanh(p / cap) - cap tanh(lam p / cap), p = scale bp, keeps the pivot where it was (the same map without a cap)."""
        cap = self.a.attn_softcap
        if not cap:
            return self.scale * (1.0 - lam) * bp
        x = self.scale * bp
        return cap * torch.tanh(x / cap) - cap * torch.tanh(lam * x / cap)

    def pivot_only(self):
        """The calibration is the pivot alone (no far statistics, no row gate, no sink-scale): what a decode step can share across
        its layers is then everything that depends on the row only."""
        m = self.m
        return m.row_adapt is None and m.sink_ref != "auto" and m.sink_delta is None

    def _fused_ok(self):
        """The fused decode is on (FUSED_DECODE) and this run can take it: the pivot alone, no ablation that touches the sink pass."""
        m = self.m
        if not FUSED_DECODE or self.one_layer or self.full or self.true or self.a.attn_softcap or getattr(m, "static_heads", None):
            return False
        if not hasattr(lc, "sink_merge"):
            raise RuntimeError("LOFAR_FUSED_DECODE=1 needs the fused kernels with sink_merge: rebuild with lofar/kernels/build_fused.sh")
        return (self.pivot_only() and m.logn_scope != "all" and not getattr(m, "sink_bias", None) and m.ns <= 256 and self.a.d <= 256 and m.ns * self.a.d <= 16384
                and self.a.H % self.a.Hk == 0)

    def step_consts(self, pos):
        """What far() computes from the row alone, once for all the layers of a decode step: the same operations in the same order
        as in far(), so the far pass is bit for bit the same."""
        m, scale = self.m, self.scale
        lam = self.lam_rows(pos)[:, None]
        shift = None
        if m.pivot_delta:
            d = m.pivot_delta
            if m.delta_cap:
                lc = 1.0 + m.c * max(0.0, math.log(m.delta_cap) / math.log(self.eng.entry.train) - 1.0)
                d = d * ((lc - 1.0) / (lam - 1.0).clamp(min=1e-6)).clamp(max=1.0)
            shift = d / scale
        st = types.SimpleNamespace(lam=lam, lam3=lam[:, :, None], oml=scale * (1.0 - lam), shift=shift)
        if self.fused:                                               # the same numbers as (rows,) float32 for the kernels
            st.lam1, st.oml1 = lam.reshape(-1).contiguous(), st.oml.reshape(-1).contiguous()
            st.shift1 = torch.zeros_like(st.lam1) if shift is None else (torch.zeros_like(lam) + shift).reshape(-1).contiguous()
        return st

    def _sync_sinks(self, li):
        """The layer's sink keys in float32, one per query head: the operand of the sink reference (farstats.sink_ref), kept so that
        a decode step does not convert and repeat them again.  The sinks are written by the prefill (and by the first n_s decode
        steps of a shorter prompt); the tensor keeps its address, so a captured graph stays valid."""
        Kr = self.Ksink[li][0].float().repeat_interleave(self.a.H // self.a.Hk, dim=1)
        if self.Kr[li] is None:
            self.Kr[li] = Kr
        else:
            self.Kr[li].copy_(Kr)

    def far_keep(self, dev):
        """(d,) bf16: 1 on the planes the wide far pass keeps (from cf on), 0 on the dropped ones; real halves, then imaginary halves."""
        if dev not in self._keep:
            P = self.a.d // 2
            k = (torch.arange(P, device=dev) >= self.cf).to(BF)
            self._keep[dev] = torch.cat([k, k])
        return self._keep[dev]

    def far(self, qf, q64, Ksink, Kfar, Vfar, pos, causal, seqused=None, out=None, step=None, Kr=None, qp=None):
        """qf (c, H, d), q64 (c, H, 64) unscaled, Ksink (ns, Hk, d), Kfar (1, n, Hk, 64), Vfar (1, n, Hk, d), pos (c,) rows.
        Returns o (1, c, H, d), lse (1, H, c) of the far pass with every calibration applied.
        step, Kr (decode with the pivot alone): step_consts(pos) and the kept sink keys of _sync_sinks; the result is the same."""
        m, scale = self.m, self.scale
        L, ns = self.L, self.ns
        qs = qf if self.full else q64                                # the far pass's query: full width when the far field keeps every band
        if self.pinall:                                              # ... every plane at L_c (far_pin_all)
            qs = qp
        if self.wide:                                                # ... and without the planes below cf (qf is at the true position)
            qs = qs * self.far_keep(qs.device)
        if step is not None:                                         # the pivot alone, a decode row: nothing but the layer's own part
            bp = torch.einsum("chd,nhd->chn", qf.float(), Kr).amax(-1)        # farstats.sink_ref
            if m.pivot_ref == "zero":
                bp = torch.zeros_like(bp)
            if step.shift is not None:
                bp = bp - step.shift
            pivot = step.oml * bp if not self.a.attn_softcap else self.pivot_off(step.lam, bp)
            o, lse = attn((qs.float() * step.lam3).to(BF)[None], Kfar, Vfar, scale, causal, seqused_k=seqused, out=out)
            return o, lse + pivot.T[None]
        nf_raw = (pos - L - ns).float()
        nf = nf_raw.clamp(min=2.0)
        nv = fs.stat_nvalid(nf_raw if seqused is None else seqused)
        K0 = Kfar[0]

        def lse_at(q):
            return attn(q[None], Kfar, Vfar, scale, causal, seqused_k=seqused, softcap=0.0)[1][0].T   # raw scores: no soft cap

        gate = neff = None
        mu = sd = None
        if m.row_adapt is not None or m.sink_ref == "auto":
            mu, sd = fs.far_stats(q64, K0, nv)
        if m.row_adapt is not None:
            mx = lse_at((q64.float() * GATE_T).to(BF)) / (GATE_T * scale)
            z = (mx - mu) / sd.clamp(min=1e-6)
            thr = (2.0 * nf.log()).sqrt()[:, None] + m.row_adapt
            gate = (z < thr).to(z.dtype)
            if m.pivot_sel == "neff":
                neff = torch.exp(lse_at(q64) - scale * mx)
        if m.sink_ref == "auto":
            bref = mu + ((2.0 * nf.log()).sqrt() - m.sink_ref_k)[:, None] * sd
        else:
            bref = fs.sink_ref(qf, Ksink)
        lam = self.lam_rows(pos)[:, None]
        if neff is not None:
            lam = 1.0 + (lam - 1.0) * (neff < m.neff_thr).to(lam.dtype)
        if m.pivot_ref == "zero":                                    # ablation: the far logits scaled around 0 (lambda s)
            bp = torch.zeros_like(bref)
        else:
            bp = fs.sink_ref(qf, Ksink) if m.pivot_ref == "sink" else bref
        if m.pivot_delta:
            d = m.pivot_delta
            if m.delta_cap:                  # lift (lam - 1) d frozen at its value at delta_cap rows
                lc = 1.0 + m.c * max(0.0, math.log(m.delta_cap) / math.log(self.eng.entry.train) - 1.0)
                d = d * ((lc - 1.0) / (lam - 1.0).clamp(min=1e-6)).clamp(max=1.0)
            bp = bp - d / scale
        pivot = scale * (1.0 - lam) * bp if not self.a.attn_softcap else self.pivot_off(lam, bp)
        q64s = (qs.float() * lam[:, :, None]).to(BF)
        sink = None
        if m.sink_delta is not None:
            b = (bref * lam - m.sink_delta / scale).T[None].contiguous()
            dl = (torch.log(nf_raw.clamp(min=1.0)[:, None] / m.n_ref).clamp(min=0.0) / scale).expand_as(bref)
            if gate is not None:
                dl = dl * gate
            sink = (b, dl.T[None].contiguous(), m.sink_tau / scale)
        o, lse = attn(q64s[None], Kfar, Vfar, scale, causal, seqused_k=seqused, out=out, sink=sink)
        return o, lse + pivot.T[None]

    def _st_rot(self, mean, pos, inv):
        """(n, h, d) bf16: the means (h, d) float32 rotated to positions pos (n,) (rotate_half layout, every plane)."""
        f = pos.float()[:, None] * inv[None]
        c, s = f.cos()[:, None], f.sin()[:, None]
        P = mean.shape[1] // 2
        x, y = mean[None, :, :P], mean[None, :, P:]
        return torch.cat([x * c - y * s, y * c + x * s], -1).to(BF)

    def _st_near(self, li, q, K, V, qpos, kpos, **kw):
        """The recent-field call of the static heads of layer li: their fast and mid planes replaced by the rotated means (queries and keys
        alike, keys per query head), every other plane as is.  q (1, c, H, d), K, V (1, n, Hk, d); returns o (1, c, h, d), lse (1, h, c)."""
        S, G, qm, km, mask, inv = self.st[li]
        qs = torch.where(mask, self._st_rot(qm, qpos, inv)[None], q.index_select(2, S))
        ks = torch.where(mask, self._st_rot(km, kpos, inv)[None], K.index_select(2, G))
        return attn(qs.contiguous(), ks.contiguous(), V.index_select(2, G).contiguous(), self.a.scale, **kw)

    # ---- prefill ------------------------------------------------------------------------------------------------------------
    def _attend(self, li, Q, K, q0, q1, O, koff=0):
        """koff: the key row at row 0 of K (a window of the standard keys); 0 when K holds every row."""
        L, ns = self.L, self.ns
        if q0 < L + ns < q1:
            b = L + ns
            self._attend(li, Q, K, q0, b, O, koff)
            self._attend(li, Q, K, b, q1, O, koff)
            return
        a = self.a
        s0, s1 = q0 - self.q0, q1 - self.q0
        c = q1 - q0
        V, Ks, Ksink = self.V[li], (self.Kfull if self.full else self.Ks)[li], self.Ksink[li]
        kb = max(0, q0 - L)
        Oc = O[:, s0:s1]
        qr, qf, q64 = Q["std"][:, s0:s1], Q["qf"][:, s0:s1], Q["q64"][:, s0:s1]
        qfs = qf                                                              # the sink pass's query
        if self.m.logn_scope == "all":                                        # ablation: plain LogN, the recent field and the sinks scaled too
            lq = self.lam_rows(torch.arange(q0, q1, device=O.device))[None, :, None, None]
            qr, qfs = (qr.float() * lq).to(qr.dtype), (qf.float() * lq).to(qf.dtype)
        sk = q1 - L - 1
        st = self.st[li]
        if st is not None:
            qpos, kpos = torch.arange(q0, q1, device=O.device), torch.arange(kb, q1, device=O.device)
        if sk <= 0:
            attn(qr, K[:, kb - koff:q1 - koff], V[:, kb:q1], a.scale, True, (L, 0), out=Oc)
            if st is not None:
                Oc[:, :, st[0]] = self._st_near(li, qr, K[:, kb - koff:q1 - koff], V[:, kb:q1], qpos, kpos, causal=True, window=(L, 0))[0]
            return
        o_n, lse_n = attn(qr, K[:, kb - koff:q1 - koff], V[:, kb:q1], a.scale, True, (L, 0))
        if st is not None:
            o_s, l_s = self._st_near(li, qr, K[:, kb - koff:q1 - koff], V[:, kb:q1], qpos, kpos, causal=True, window=(L, 0))
            o_n[:, :, st[0]] = o_s
            lse_n[:, st[0]] = l_s
        os, ls = [o_n], [lse_n]
        dev = O.device
        rows = torch.arange(q0, q1, device=dev)
        has = (rows > L)[None, None]
        if q0 < L + ns:                                                        # the far keys of these rows are sinks only
            o_f, lse_f = attn(qfs, Ksink[:, :sk], V[:, :sk], a.scale, True)
            lse_f = self._sb(li, lse_f)
            ls.append(torch.where(has, lse_f, torch.full_like(lse_f, float("-inf"))))
            os.append(o_f.nan_to_num())
        else:
            o_s, lse_s = attn(qfs, Ksink, V[:, :ns], a.scale, False)
            os.append(o_s); ls.append(self._sb(li, lse_s))
            if sk > ns:
                o_f, lse_f = self.far(qf[0], q64[0], Ksink[0], Ks[:, ns:sk], V[:, ns:sk], rows, True,
                                      qp=Q["qp"][:, s0:s1][0] if self.pinall else None)
                has = (rows > L + ns)[None, None]
                ls.append(torch.where(has, lse_f, torch.full_like(lse_f, float("-inf"))))
                os.append(o_f.nan_to_num())
        lc.merge([x.view(c, a.H, a.d) for x in os], ls, [None] * len(os), Oc.reshape(c, a.H * a.d), a.H, a.d, c)

    def _outs(self, seg, li, Q, K, row_off, koff=0, Vw=None):
        """lc.qkv arguments for prefill rows (row_off >= 0) or the decode step (row_off < 0).  koff: K's first key row.  Vw: a sliding
        layer's value window in the prefill (same rows as K)."""
        a, tab = self.a, seg.tabs if row_off < 0 else self.b.on(seg.sh)
        std, pin = tab["std"], tab["pin"]
        dst, cos, sin, cos2, sin2, mask, cfg = [], [], [], [], [], [], []

        def add(t, src, period, off, tb=None, tb2=None, msk=None, plane0=0, row_max=0):
            dst.append(t); cos.append(tb[0] if tb else None); sin.append(tb[1] if tb else None)
            cos2.append(tb2[0] if tb2 else None); sin2.append(tb2[1] if tb2 else None); mask.append(msk)
            cfg.extend([src, period, off, 1, plane0, row_max])

        if self.gd[li]:                             # Gated DeltaNet layer: no attention
            return None
        add(Q["std"], 0, 0, row_off, std)
        if self.sl[li]:                             # sliding-window layer: the query, and keys and values of its window (ring at decode)
            if K is not None:
                add(K, 1, 0, koff, std)
                add(Vw, 2, 0, koff)
            else:
                add(self.Kn[li], 1, self.W, 0, std)
                add(self.Vn[li], 2, self.W, 0)
            return dst, cos, sin, cos2, sin2, mask, cfg
        if self.true:                               # far_true: every plane in use sits at its true position, queries and keys alike
            p0 = max(self.cf, 32)                   # (the compact buffers are not read when the far pass is wide)
            add(Q["qf"], 0, 0, row_off, std, std, seg.fast)
            add(Q["q64"], 0, 0, row_off, std, plane0=p0)
            add(self.Ks[li], 1, 0, 0, std, plane0=p0)
            add(self.Ksink[li], 1, 0, 0, std, std, seg.fast, row_max=self.ns)
        else:
            add(Q["qf"], 0, 0, row_off, std, pin, seg.fast)
            add(Q["q64"], 0, 0, row_off, tab.get("pin_far", pin), plane0=self.cf)   # pin_far, ks_rot: the band analysis (LoFaR far_lag,
            add(self.Ks[li], 1, 0, 0, tab.get("ks_rot"), plane0=self.cf)            # far_rand); otherwise un-rotated, position-free
            add(self.Ksink[li], 1, 0, 0, std, None, seg.fast, row_max=self.ns)
        add(self.V[li], 2, 0, 0)
        if self.pinall:                             # far_pin_all: query at L_c on every plane, far keys un-rotated (position 0)
            add(Q["qp"], 0, 0, row_off, pin)
            add(self.Kfull[li], 1, 0, 0)
        elif self.full:
            add(self.Kfull[li], 1, 0, 0, std, std if self.true else None, seg.fast)
        if K is not None:
            add(K, 1, 0, koff, std)
        else:
            add(self.Kn[li], 1, self.L + 1, 0, std)
            add(self.Vn[li], 2, self.L + 1, 0)
        return dst, cos, sin, cos2, sin2, mask, cfg

    @torch.no_grad()
    def prefill(self, ids, max_new, final=None):
        """The prompt's rows through every layer.  A spread model runs as a pipeline (the shards take the chunks in a wavefront, as in
        engine/prefill.py) when a decode follows and every layer can hold a window of its standard keys (the near field reads L rows
        back); otherwise the shards run one after the other, sharing one standard-key buffer per shard: all T rows, or, when those do
        not fit the arena next to the hidden state and the layer's store (OLMo-2 at 4M: one key head per query head), one window of
        them.  Same steps, same results."""
        from lofar.engine import prefill as pf
        from lofar.engine.generate import pipeline_room
        eng, a = self.eng, self.a
        T = len(ids)
        self.b.tables(T, T + max_new)
        self._load_tables(T + max_new)
        x = torch.as_tensor(np.asarray(ids), device=eng.device, dtype=torch.int64)
        chunks = list(range(0, T, self.cq))
        win = self.window_rows()
        if (not self.one_layer and len(chunks) > 1 and win < T
                and pipeline_room(eng, T, self.cq, lambda sh: sum(1 + self.sl[li] for li in sh.layers if not self.gd[li]) * win * a.Hk * a.d * 2)):
            return self._pipeline(x, T, chunks, final)
        out, prev = None, None
        for sh in eng.shards:
            with sh.scope():
                mark = sh.arena.mark()
                h = sh.arena.take(T, a.D)
                if prev is None:
                    torch.index_select(eng.w.embed, 0, x, out=h)
                else:
                    h.copy_(prev[2])
                    prev[0].arena.release(prev[1])
                m2 = sh.arena.mark()
                try:
                    ctx = self._context(self.seg[sh.index], h, chunks, window="shared" if self.shared_window and win < T else False)
                except MemoryError:
                    if win >= T:
                        raise
                    sh.arena.release(m2)
                    ctx = self._context(self.seg[sh.index], h, chunks, window="shared")
                for li in sh.layers:
                    for q0 in chunks:
                        self._step(ctx, li, q0)
                    self._end_layer(ctx, li)
                out = self._result(ctx, x, final)
            prev = (sh, mark, h)
        prev[0].arena.release(prev[1])
        return out

    def _pipeline(self, x, T, chunks, final):
        eng, a = self.eng, self.a
        marks, ctxs = [], []
        for sh in eng.shards:
            with sh.scope():
                marks.append(sh.arena.mark())
                ctxs.append(self._context(self.seg[sh.index], sh.arena.take(T, a.D), chunks, window=True))
        with eng.shards[0].scope():
            torch.index_select(eng.w.embed, 0, x, out=ctxs[0].h)
        S, C = len(ctxs), len(chunks)
        for t in range(C + S - 1):                       # wave t: shard s takes chunk t - s, issued layer by layer across the shards
            wave = [(s, t - s) for s in reversed(range(S)) if 0 <= t - s < C]      # (see engine/prefill.py)
            for j in range(max(len(ctxs[s].sh.layers) for s, _ in wave)):
                for s, c in wave:
                    ctx = ctxs[s]
                    layers = ctx.sh.layers
                    if j >= len(layers):
                        continue
                    q0, q1 = chunks[c], min(chunks[c] + self.cq, T)
                    with ctx.sh.scope():
                        if j == 0 and s > 0:
                            ctx.h[q0:q1].copy_(ctxs[s - 1].h[q0:q1])
                        self._step(ctx, layers[j], q0)
                        if c == C - 1:
                            self._end_layer(ctx, layers[j])
        with eng.last.scope():
            out = self._result(ctxs[-1], x, final)
        for sh, m in zip(eng.shards, marks):
            sh.arena.release(m)
        return out

    def back(self, li):
        """(rows read back, ring period) of layer li: (L, L + 1) for the near field, (W - 1, W) on a sliding-window layer."""
        return (self.W - 1, self.W) if self.sl[li] else (self.L, self.L + 1)

    def window_rows(self):
        """Rows of a layer's standard-key window: the chunk, the rows the attention reads back, and up to a ring period more because the
        window starts at a multiple of the ring period (copy_rows places a row in the decoder's ring at its row % period, so the
        window's rows must be congruent to the positions they hold).  The largest of the model's layer kinds."""
        return max(b + P for b, P in {self.back(li) for li in range(self.a.layers)}) + self.cq

    def window_start(self, q0, li=None):
        b, P = self.back(self.g0 if li is None else li)
        return max(0, q0 - b) // P * P

    def _context(self, seg, h, chunks, window):
        """What one shard holds over the prompt's rows: query and output chunks, row buffers, positions, the standard keys (one buffer
        of T rows shared by the shard's layers, or, window=True, L + cq rows per layer, or, window="shared", one such window for the
        layers of a shard that run one after the other: a layer starts at row 0 again and overwrites it), the rows of the near-field copy."""
        eng, a, sh = self.eng, self.a, seg.sh
        T = h.shape[0]
        take, dev = sh.arena.take, sh.device
        c = types.SimpleNamespace(seg=seg, sh=sh, h=h, T=T, window=bool(window))
        sliding = [li for li in sh.layers if self.sl[li]]
        if window == "shared":
            K = take(1, self.window_rows(), a.Hk, a.d)
            c.K = {li: K for li in sh.layers}
            Vw = take(1, self.window_rows(), a.Hk, a.d) if sliding else None
            c.Vw = {li: Vw for li in sliding}
        elif window:
            c.K = {li: take(1, self.window_rows(), a.Hk, a.d) for li in sh.layers if not self.gd[li]}
            c.Vw = {li: take(1, self.window_rows(), a.Hk, a.d) for li in sliding}
        else:
            K = take(1, T, a.Hk, a.d)
            c.K = {li: K for li in sh.layers}
            Vw = take(1, T, a.Hk, a.d) if sliding else None                   # a sliding layer's values: its own buffer, no store
            c.Vw = {li: Vw for li in sliding}
        c.off = {li: 0 for li in sh.layers}
        c.gst = {}                                       # Gated DeltaNet layers: the state after the rows done so far
        cmax = min(self.cq, T)
        c.Q = {"std": take(1, cmax, a.H, a.d), "qf": take(1, cmax, a.H, a.d), "q64": take(1, cmax, a.H, FAR_DIM)}
        if self.pinall:
            c.Q["qp"] = take(1, cmax, a.H, a.d)
        c.O = take(1, cmax, a.H, a.d)
        c.rb = eng.rows(min(SUB, T), sh)
        c.pos_all = torch.arange(T, device=dev, dtype=torch.int32)
        c.slot_all = torch.zeros(T, device=dev, dtype=torch.int32)
        c.one = torch.zeros(1, device=dev, dtype=torch.int32)
        c.near = {}
        for kind in {self.sl[li] for li in sh.layers}:   # the rows [f, T) the decoder keeps in its ring; device tensors made once
            li = next(x for x in sh.layers if self.sl[x] == kind)
            f = max(0, T - self.back(li)[1])
            o = self.window_start(chunks[-1], li) if window else 0   # the key window's first row at the last chunk
            c.near[kind] = (T - f, (torch.tensor([f - o], device=dev, dtype=torch.int32), torch.tensor([T - o], device=dev, dtype=torch.int32)),
                            (torch.tensor([f], device=dev, dtype=torch.int32), torch.tensor([T], device=dev, dtype=torch.int32)))
        return c

    def _step(self, c, li, q0):
        """Layer li over the rows [q0, q0 + cq)."""
        eng, a = self.eng, self.a
        if self.gd[li]:                                  # Gated DeltaNet layer: its state carried from chunk to chunk
            q1 = min(q0 + self.cq, c.T)
            c.gst[li] = eng.gdn.rows(li, c.h[q0:q1], c.rb, c.gst.get(li))
            return
        L_ = eng.w.layers[li]
        T, h, rb = c.T, c.h, c.rb
        q1 = min(q0 + self.cq, T)
        n = q1 - q0
        K = c.K[li]
        Vw = c.Vw.get(li)
        if c.window:                                     # keep the rows read back before the chunk at the front of the window
            o = self.window_start(q0, li)
            if o > c.off[li]:
                K[:, :q0 - o] = K[:, o - c.off[li]:q0 - c.off[li]].clone()
                if Vw is not None:
                    Vw[:, :q0 - o] = Vw[:, o - c.off[li]:q0 - c.off[li]].clone()
                c.off[li] = o
        koff = c.off[li]
        args = self._outs(c.seg, li, c.Q, K, q0, koff, Vw)
        for s in range(0, n, SUB):
            e = min(s + SUB, n)
            rs = rb.slice(e - s)
            hs = h[q0 + s:q0 + e]
            if eng.pre:
                eng.combine(hs, None, rs.x, L_.norm_attn, 0)
            eng.to_qkv(li, eng.layer_input(hs, rs), rs.P)
            eng.qkv(rs.P, c.slot_all[q0 + s:q0 + e], c.pos_all[q0 + s:q0 + e], L_, args)
        self.q0 = q0
        if self.sl[li]:                                  # sliding-window layer: plain RoPE over the window
            kb = max(0, q0 - self.W + 1)
            attn(c.Q["std"][:, :n], K[:, kb - koff:q1 - koff], Vw[:, kb - koff:q1 - koff], a.scale, True, (self.W - 1, 0), out=c.O[:, :n])
        else:
            self._attend(li, c.Q, K, q0, q1, c.O, koff)
        Of = c.O[:, :n].reshape(n, a.H * a.d)
        for s in range(0, n, SUB):
            e = min(s + SUB, n)
            eng.after_attention_rows(li, Of[s:e], h[q0 + s:q0 + e], rb.slice(e - s))

    def _end_layer(self, c, li):
        """The decoder's near-field ring from the last L + 1 rows: keys from the key buffer (window rows), values from the store."""
        if self.gd[li]:                                  # Gated DeltaNet layer: the decode starts from the state after the last row
            st = c.gst.pop(li, None)
            if self.gst is not None and st is not None:
                self.eng.gdn.store(self.gst, li, 0, st)
            return
        rows, nk, nv = c.near[self.sl[li]]
        P = self.back(li)[1]
        lc.copy_rows(c.K[li], self.Kn[li], c.one, nk[0], nk[1], rows, P, False)
        if self.sl[li]:                                  # a sliding layer's values sit in its window buffer, like its keys
            lc.copy_rows(c.Vw[li], self.Vn[li], c.one, nk[0], nk[1], rows, P, False)
        else:
            lc.copy_rows(self.V[li], self.Vn[li], c.one, nv[0], nv[1], rows, P, False)
        if not self.one_layer and self.Kr[li] is not None and not self.sl[li]:   # a run that already decoded: its graph reads the kept sink keys
            self._sync_sinks(li)

    def _result(self, c, x, final):
        eng, a = self.eng, self.a
        if c.sh is not eng.last:
            return None
        if final is not None:
            return final_rows(eng, c.h, x, c.rb, *final)
        xl = c.sh.arena.take(1, a.D)
        eng.combine(c.h[-1:], None, xl, eng.w.norm, 0)
        return eng.head(xl)[0]

    def _load_tables(self, n):
        for seg in self.seg:
            dev = seg.sh.device
            for name, (c, s) in self.b.dec.items():
                if name not in seg.tabs:
                    shape = (self.rows, c.shape[-1]) if c.dim() == 2 else c.shape
                    seg.tabs[name] = (torch.empty(shape, device=dev, dtype=torch.float32), torch.empty(shape, device=dev, dtype=torch.float32))
                if c.dim() == 2:
                    seg.tabs[name][0][:n].copy_(c[:n]); seg.tabs[name][1][:n].copy_(s[:n])
                else:
                    seg.tabs[name][0].copy_(c); seg.tabs[name][1].copy_(s)

    # ---- decode ---------------------------------------------------------------------------------------------------------------
    def _run(self, seg, mode=(False, False)):
        """This shard's part of a decode step.  mode (fused decode) = (the near ring is full: its attention call needs no key count,
        the recent field and the sinks run on a branch beside the far call: DECODE_PARTS)."""
        near_full, branch = mode
        eng, a, r, h = self.eng, self.a, seg.r, seg.h
        ns = self.ns
        layers = seg.sh.layers
        if layers[0] == 0:
            torch.index_select(eng.w.embed, 0, seg.tid, out=h)
        eng.first_norm(h, r, layers[0])
        st = self.step_consts(seg.pos64) if self.pivot_only() else None      # the row's part of the far calibration, once per step
        if self.qkv_scales:
            seg.lam.copy_(st.lam1)
        # the calls of a field have one shape and one key count in every layer: one count kernel per field and step
        meta_f = meta_n = None
        l0 = next((li for li in layers if not self.sl[li] and not self.gd[li]), None)   # a shard of sliding / GDN layers only: no far / near calls
        if self.parts and l0 is not None:
            meta_f = attn_meta(seg.q["q64"], self.Ks[l0][:, ns:], self.V[l0][:, ns:], seg.used["far"])
            meta_n = None if near_full else attn_meta(seg.q["std"], self.Kn[l0], self.Vn[l0], seg.used["near"])
            if branch:
                main, side = torch.cuda.current_stream(seg.sh.device), seg.sh.branch_stream()
        for li in layers:
            if self.gd[li]:                                                  # Gated DeltaNet layer: its state, in place
                eng.gdn.step(li, h, r, self.gst)
                continue
            L_ = eng.w.layers[li]
            eng.to_qkv(li, eng.layer_input(h, r), r.P)
            eng.qkv(r.P, seg.slot, seg.pos, L_, seg.args[li - layers[0]], oscale=(seg.lam, Q64_OUT) if self.qkv_scales and not self.sl[li] else None)
            V = self.V[li]
            q = seg.q
            qs, qfs = q["std"], q["qf"]
            if self.sl[li]:                                                  # sliding-window layer: plain RoPE over its ring
                attn(qs, self.Kn[li], self.Vn[li], a.scale, seqused_k=seg.used["win"], out=r.O.view(1, 1, a.H, a.d))
                eng.after_attention(li, r.O, h, r)
                continue
            if self.parts and branch:
                qfar = q["q64"] if self.qkv_scales else (q["q64"].float() * st.lam3).to(BF)
                side.wait_stream(main)                                       # fork: the second branch starts behind qkv
                # the far call first: each of its blocks takes an SM, and what is launched before it takes SMs from it
                o_f, lse_f, fo, fl = attn(qfar, self.Ks[li][:, ns:], V[:, ns:], a.scale, False, seqused_k=seg.used["far"], out=seg.o["far"],
                                          meta=meta_f, parts=True)
                with torch.cuda.stream(side):
                    lc.near_parts(qs, qfs, seg.none, seg.none, self.Ksink[li], V, seg.count["near"], seg.count["sink"], seg.po, seg.pl, seg.ref,
                                  a.H, a.Hk, a.d, ns, a.scale)                # no recent keys: the sink chunk alone
                    o_n, lse_n, no, nl = attn(qs, self.Kn[li], self.Vn[li], a.scale, seqused_k=None if near_full else seg.used["near"],
                                              out=seg.o["near"], meta=meta_n, parts=True)
                main.wait_stream(side)                                       # join
                lc.merge_chunks(o_f, lse_f, fo, fl, meta_f, o_n, lse_n, no, nl, meta_n, seg.po, seg.pl, seg.ref, [seg.count[n] for n in NAMES],
                                st.oml1, st.shift1, r.O, a.H, a.d, self.m.pivot_ref == "zero")
                eng.after_attention(li, r.O, h, r)
                continue
            if self.parts:
                qfar = q["q64"] if self.qkv_scales else (q["q64"].float() * st.lam3).to(BF)
                o_n, lse_n, no, nl = attn(qs, self.Kn[li], self.Vn[li], a.scale, seqused_k=None if near_full else seg.used["near"], out=seg.o["near"],
                                          meta=meta_n, parts=True)
                o_f, lse_f, fo, fl = attn(qfar, self.Ks[li][:, ns:], V[:, ns:], a.scale, False, seqused_k=seg.used["far"], out=seg.o["far"],
                                          meta=meta_f, parts=True)
                lc.merge_parts(qfs, self.Ksink[li], V, o_f, lse_f, fo, fl, meta_f, o_n, lse_n, no, nl, meta_n, [seg.count[n] for n in NAMES],
                               st.oml1, st.shift1, r.O, a.H, a.Hk, a.d, ns, a.scale, self.m.pivot_ref == "zero")
                eng.after_attention(li, r.O, h, r)
                continue
            if self.m.logn_scope == "all":                                    # ablation: plain LogN (see _attend)
                lq = self.lam_rows(seg.pos64)[None, :, None, None]
                qs, qfs = (qs.float() * lq).to(qs.dtype), (qfs.float() * lq).to(qfs.dtype)
            o_n, lse_n = attn(qs, self.Kn[li], self.Vn[li], a.scale, seqused_k=None if near_full else seg.used["near"], out=seg.o["near"])
            if self.st[li] is not None:                                       # static heads: ring slot j holds the key at m - ((m - j) mod (L + 1))
                slot = torch.arange(self.L + 1, device=seg.pos64.device)
                kpos = (seg.pos64 - torch.remainder(seg.pos64 - slot, self.L + 1)).clamp(min=0)
                o_x, l_x = self._st_near(li, qs, self.Kn[li], self.Vn[li], seg.pos64, kpos, seqused_k=None if near_full else seg.used["near"])
                o_n[:, :, self.st[li][0]] = o_x
                lse_n[:, self.st[li][0]] = l_x
            if self.fused:                                           # q["q64"] is the far query times lambda already (qkv_scales)
                qfar = q["q64"] if self.qkv_scales else (q["q64"].float() * st.lam3).to(BF)
                o_f, lse_f = attn(qfar, self.Ks[li][:, ns:], V[:, ns:], a.scale, False, seqused_k=seg.used["far"], out=seg.o["far"])
                lc.sink_merge(qfs, self.Ksink[li], V, [seg.count[n] for n in NAMES], st.oml1, st.shift1, o_n, lse_n, o_f, lse_f, r.O,
                              a.H, a.Hk, a.d, ns, a.scale, self.m.pivot_ref == "zero")
                eng.after_attention(li, r.O, h, r)
                continue
            o_s, lse_s = attn(qfs, self.Ksink[li], V[:, :ns], a.scale, seqused_k=seg.used["sink"], out=seg.o["sink"])
            o_f, lse_f = self.far(q["qf"][0], q["q64"][0], self.Ksink[li][0], (self.Kfull if self.full else self.Ks)[li][:, ns:], V[:, ns:], seg.pos64, False,
                                  seqused=seg.used["far"], out=seg.o["far"], step=st, Kr=self.Kr[li] if st is not None else None,
                                  qp=q["qp"][0] if self.pinall else None)
            lc.merge([x.view(1, a.H, a.d) for x in (o_n, o_s, o_f)], [lse_n, self._sb(li, lse_s), lse_f], [seg.count[n] for n in NAMES], r.O, a.H, a.d, 1)
            eng.after_attention(li, r.O, h, r)
        if seg.logits is not None:
            eng.head(eng.final_norm(h, r), out=seg.logits)

    def _capture(self, mode=(False, False)):
        if self.gst is not None:                       # Gated DeltaNet layers: the warm-up runs must not move the state
            with self.eng.gdn.hold(self.gst):
                return self._capture_all(mode)
        return self._capture_all(mode)

    def _capture_all(self, mode):
        out = []
        for seg in self.seg:
            with seg.sh.scope():
                if seg.args is None:               # once: a captured graph holds the addresses of these tensors
                    seg.args = [self._outs(seg, li, seg.q, None, -1) for li in seg.sh.layers]
                if not GRAPHS:                     # a PyTorch fallback backend: no capture, the step runs each time
                    out.append(Eager(lambda seg=seg: self._run(seg, mode)))
                    continue
                s = seg.sh.capture_stream()
                s.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(s):
                    for _ in range(2):
                        self._run(seg, mode)
                torch.cuda.current_stream().wait_stream(s)
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, stream=s):
                    self._run(seg, mode)
                out.append(g)
        return out

    @torch.no_grad()
    def step(self, token, m):
        L, ns = self.L, self.ns
        sk = m - L
        counts = {"near": min(m + 1, L + 1), "sink": max(0, min(sk, ns)), "far": max(0, sk - ns), "win": min(m + 1, max(self.W, 1))}
        c = [counts[n] for n in STEP_NAMES]
        for seg in self.seg:                                     # one copy per shard instead of a fill per input; the host buffer is
            seg.host64[0], seg.host64[1] = token, m              # pinned and not written again before the caller has read this
            seg.host32[4:5 + 2 * len(c)] = [m] + c + [max(x, 1) for x in c]   # step's logits, so the copy need not wait
            seg.buf.copy_(seg.host, non_blocking=True)
        if not self.fused and (self.Kr[self.g0] is None or m <= ns):   # the sinks are still being written (a prompt shorter than n_s), or first use
            for li in range(len(self.Kr)):
                if self.sl[li] or self.gd[li]:
                    continue
                with self.eng.shard_of[li].scope():
                    self._sync_sinks(li)
        full = self.fused and counts["near"] == self.Kn[self.g0].shape[1]     # every key of the near ring in use: no count for that call
        # a far call long enough to run the recent field and the sinks beside it
        full = (full, self.branch and counts["far"] * self.a.Hk * (FAR_DIM + self.a.d) * 2 >= self.branch_min)
        if full not in self.graphs:
            self.graphs[full] = self._capture(full)
        prev = None
        for seg, g in zip(self.seg, self.graphs[full]):
            if prev is not None:
                seg.h.copy_(prev.h)
            with seg.sh.scope():
                g.replay()
            prev = seg
        return prev.logits[0]
