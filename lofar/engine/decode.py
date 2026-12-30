"""Decode: one captured graph per GPU for a whole step of all slots.

Every position-dependent quantity reaches the graph through device tensors (rows, tokens, key counts) that the host updates before
each replay.  Keys of a pass are the first `count` rows of a static buffer (Scheme.graph_plan), so nothing in the graph depends on
Python values.  A slot where a pass has no key leaves that pass's merge.  On a spread model the hidden state moves to the next GPU
between replays."""
import os

import types

import numpy as np
import torch
import torch.nn.functional as F  # noqa: F401

from lofar.kernels import GRAPHS, META, Eager, attn, attn_meta, lc

BF = torch.bfloat16
DECODE_PIPELINE = os.environ.get("LOFAR_DECODE_PIPELINE", "auto")   # auto: when the cost model says it pays; 1: always; 0: never


class Segment:
    """The part of a decode step on one shard: its row and attention buffers, tables and counters.  It holds no reference to the decoder:
    a decoder must die with its last reference, because its graphs must be gone before the next capture starts."""

    def __init__(self, dec, sh, lo=0, hi=None, logits=None):
        """Slots [lo, hi) of the decoder (all by default).  logits: a view of the decoder's logits to write, for a micro-batch."""
        a, take = dec.a, sh.arena.take
        hi = dec.B if hi is None else hi
        B = hi - lo
        self.lo, self.hi, self.B = lo, hi, B
        self.sh = sh
        dev = sh.device
        self.r = dec.eng.rows(B, sh)
        self.h = take(B, a.D)
        self.logits = (logits if logits is not None else take(B, a.vocab)) if sh is dec.eng.last else None
        self.q = {}                                   # queries at the decoder's slot numbers (the qkv kernel writes every output at
        for p in dec.plan:                            # slot[r]): a micro-batch reads its rows [lo, hi)
            self.q.setdefault(p.q, take(dec.B, 1, a.H, a.d))
        self.o = {p.name: take(B, 1, a.H, a.d) for p in dec.plan}
        self.O4 = self.r.O.view(B, 1, a.H, a.d)
        self.tabs = {}
        self.pos = torch.zeros(B, device=dev, dtype=torch.int32)
        self.tid = torch.zeros(B, device=dev, dtype=torch.int64)
        self.slot = torch.arange(lo, hi, device=dev, dtype=torch.int32)     # the decoder's slots: keys and values are written there
        self.count = {p.name: torch.zeros(B, device=dev, dtype=torch.int32) for p in dec.plan}
        self.used = {p.name: torch.ones(B, device=dev, dtype=torch.int32) for p in dec.plan}
        if dec.local is not None:                      # sliding-window layers: their query, the key count of their ring, their tables
            self.lq = take(dec.B, 1, a.H, a.d)
            self.lcount = torch.zeros(B, device=dev, dtype=torch.int32)
            self.lused = torch.ones(B, device=dev, dtype=torch.int32)
            self.ltab = None
        self.args = None

    def load_tables(self, dec, n):
        """Copy the bound method's decode tables into the static tables; the first call creates them."""
        dev = self.sh.device
        for name in dec.names:
            c, s = dec.b.dec[name]
            if name not in self.tabs:
                shape = (dec.rows, c.shape[-1]) if c.dim() == 2 else c.shape
                self.tabs[name] = (torch.empty(shape, device=dev, dtype=torch.float32), torch.empty(shape, device=dev, dtype=torch.float32))
            if c.dim() == 2:
                self.tabs[name][0][:n].copy_(c[:n]); self.tabs[name][1][:n].copy_(s[:n])
            else:
                self.tabs[name][0].copy_(c); self.tabs[name][1].copy_(s)
        if dec.local is not None:
            c, s = dec.b.local.dec["std"]
            if self.ltab is None:
                self.ltab = (torch.empty(dec.rows, c.shape[-1], device=dev, dtype=torch.float32), torch.empty(dec.rows, c.shape[-1], device=dev, dtype=torch.float32))
            self.ltab[0][:n].copy_(c[:n]); self.ltab[1][:n].copy_(s[:n])

    def outs(self, dec, li):
        """Argument lists of lc.qkv for layer li."""
        if dec.b.is_gdn(li):                           # Gated DeltaNet layer: no attention
            return None
        if dec.b.is_local(li):                         # sliding-window layer: its query, and keys and values into its ring
            lo = dec.local
            dst, cfg = [self.lq, lo.K[li], lo.V[li]], [0, 0, -1, 1, 0, 0, 1, lo.P, 0, 1, 0, 0, 2, lo.P, 0, 1, 0, 0]
            return dst, [self.ltab[0], self.ltab[0], None], [self.ltab[1], self.ltab[1], None], [None] * 3, [None] * 3, [None] * 3, cfg
        m = dec.b.m
        std = self.tabs["std"]
        dst, cos, sin, cos2, sin2, mask, cfg = [], [], [], [], [], [], []

        def add(t, src, period, row_off, rep, tab=None, tab2=None, msk=None):
            dst.append(t); cos.append(tab[0] if tab else None); sin.append(tab[1] if tab else None)
            cos2.append(tab2[0] if tab2 else None); sin2.append(tab2[1] if tab2 else None); mask.append(msk)
            cfg.extend([src, period, row_off, rep, 0, 0])

        def table(name):
            return None if name == "unrot" else self.tabs[name]

        for name, buf in self.q.items():
            if dec.ph is not None and name == dec.ph.q and not dec.b.mask(li)[2]:
                add(buf, 0, 0, -1, 1, self.tabs[name], std, dec.b.mask(li)[0])
            else:
                add(buf, 0, 0, -1, 1, self.tabs[name])
        if dec.need_store:
            add(dec.K[li], 1, 0, 0, 1, table(m.stored))
        add(dec.V[li], 2, 0, 0, 1)
        for r in dec.rings:
            if r.write:
                add(dec.R[r.name][0][li], 1, r.period, 0, 1, table(r.layout))
                add(dec.R[r.name][1][li], 2, r.period, 0, 1)
        if dec.ph is not None:
            Mm, uni, ones = dec.b.mask(li)
            if ones:
                add(dec.Kp[li], 1, 0, 0, dec.ph_rep, self.tabs[dec.ph.k])
            elif uni and dec.ph_rep == 1:
                add(dec.Kp[li], 1, 0, 0, 1, self.tabs[dec.ph.k], std, Mm[0])
            else:
                add(dec.Kp[li], 1, 0, 0, dec.ph_rep, self.tabs[dec.ph.k], std, Mm)
        return dst, cos, sin, cos2, sin2, mask, cfg

    def keys(self, dec, li, p):
        """The keys and values pass p reads in layer li: this segment's slots (all of them: the same tensors)."""
        if p.per_head:
            K, V = dec.Kp[li], dec.V[li]
        elif p.seg == "store":
            K, V = dec.K[li], dec.V[li]
        else:
            K, V = dec.R[p.seg][0][li], dec.R[p.seg][1][li]
        return K[self.lo:self.hi], V[self.lo:self.hi]

    def metas(self, dec, active):
        """The attention scheduler's metadata of every pass of this step (kernels.attn_meta): a pass has the same shapes and key
        counts in every layer, so its calls share one count kernel per step instead of launching one each.  The calls' results
        do not change.  FlashAttention-3 only."""
        if not META:
            return {}
        li = next((x for x in self.sh.layers if not dec.b.keyless(x)), None)
        if li is None:
            return {}
        return {p.name: attn_meta(self.q[p.q][self.lo:self.hi], *self.keys(dec, li, p), self.used[p.name], **dec.fa3)
                for p, on in zip(dec.plan, active) if on}

    def attend(self, dec, li, active, metas):
        a = dec.a
        if dec.b.is_local(li):                         # sliding-window layer: every key of its ring (the last W rows)
            lo = dec.local
            attn(self.lq[self.lo:self.hi], lo.K[li][self.lo:self.hi], lo.V[li][self.lo:self.hi], a.scale, seqused_k=self.lused, out=self.O4, **dec.fa3)
            return self.r.O
        plan = [p for p, on in zip(dec.plan, active) if on]
        os, ls, cs = [], [], []
        lo, hi = self.lo, self.hi
        for p in plan:
            K, V = self.keys(dec, li, p)
            out = self.O4 if len(plan) == 1 else self.o[p.name]
            o, lse = attn(self.q[p.q][lo:hi], K, V, a.scale, seqused_k=self.used[p.name], out=out, v_head_div=dec.ph_rep if p.per_head else 1,
                          meta=metas.get(p.name), **dec.fa3)
            os.append(o.view(self.B, a.H, a.d)); ls.append(lse); cs.append(self.count[p.name])
        if len(plan) > 1:
            lc.merge(os, ls, cs, self.r.O, a.H, a.d, 1)
        return self.r.O

    def run(self, dec, active):
        """This shard's layers.  The first shard starts from the tokens, the last ends with the logits."""
        eng, r, h = dec.eng, self.r, self.h
        layers = self.sh.layers
        if layers[0] == 0:
            torch.index_select(eng.w.embed, 0, self.tid, out=h)
        for name in self.count:
            self.used[name].copy_(self.count[name].clamp(min=1))
        if dec.local is not None:
            self.lused.copy_(self.lcount.clamp(min=1))
        lam = dec.b.m.prescale_pos(self.pos)                    # ReRoPE log-n: per slot, in bf16 as the reference casts it
        lam = None if lam is None else lam.to(torch.bfloat16).float().contiguous()
        eng.first_norm(h, r, layers[0])
        metas = self.metas(dec, active)
        for li in layers:
            if dec.gst is not None and li in dec.gst.rec:       # Gated DeltaNet layer: its slots' states, in place
                eng.gdn.step(li, h, r, dec.gst, self.lo, self.hi)
                continue
            L = eng.w.layers[li]
            eng.to_qkv(li, eng.layer_input(h, r), r.P)
            eng.qkv(r.P, self.slot, self.pos, L, self.args[li - layers[0]], None if dec.b.is_local(li) else lam)   # sliding: plain, as prefill
            O = self.attend(dec, li, active, metas)
            eng.after_attention(li, O, h, r)
        if self.logits is not None:
            eng.head(eng.final_norm(h, r), out=self.logits)


class Decoder:
    def __init__(self, eng, bound, B, rows, store=None):
        """store: optional (K, V) per-layer tensors (B, rows, ...) to use instead of carving (a long prompt written by the prefill)."""
        self.eng, self.b, self.B, self.rows = eng, bound, B, rows
        self.a = a = eng.a
        marks = eng.mark()
        m = bound.m
        self.rings, self.plan = m.graph_plan()
        self.ph = next((p for p in self.plan if p.per_head), None)
        self.need_store = any(p.seg == "store" and not p.per_head for p in self.plan)
        nL = a.layers
        shape = (B, rows, a.Hk, a.d)
        take = eng.take
        self.local = None
        if bound.local is not None:                        # sliding-window layers: a ring of their last W keys and values, no store
            P = min(a.sliding_window, rows)
            loc = [bound.is_local(li) for li in range(nL)]
            self.local = types.SimpleNamespace(P=P, K=[take(li, B, P, a.Hk, a.d) if loc[li] else None for li in range(nL)],
                                               V=[take(li, B, P, a.Hk, a.d) if loc[li] else None for li in range(nL)])
        stub = lambda li: (bound.is_local(li) and not store) or bound.is_gdn(li)  # noqa: E731
        self.gst = eng.gdn.alloc(B) if eng.gdn is not None else None   # Gated DeltaNet layers: a recurrent and conv state per slot
        self.V = store[1] if store else [take(li, *((1, 1, a.Hk, a.d) if stub(li) else shape)) for li in range(nL)]
        self.K = store[0] if store else ([take(li, *((1, 1, a.Hk, a.d) if stub(li) else shape)) for li in range(nL)] if self.need_store else [None] * nL)
        self.Kp, self.ph_rep = None, 1
        if self.ph is not None:
            uni = all(bound.mask(li)[1] for li in range(nL) if not bound.keyless(li))
            self.ph_rep = 1 if uni else a.rep
            self.Kp = [take(li, *((1, 1, a.Hk * self.ph_rep, a.d) if bound.keyless(li) else (B, rows, a.Hk * self.ph_rep, a.d))) for li in range(nL)]
        self.R = {r.name: ([take(li, *((1, 1, a.Hk, a.d) if bound.keyless(li) else (B, min(r.period, rows), a.Hk, a.d))) for li in range(nL)],
                           [take(li, *((1, 1, a.Hk, a.d) if bound.keyless(li) else (B, min(r.period, rows), a.Hk, a.d))) for li in range(nL)])
                  for r in self.rings}
        self.names = sorted(self.layouts())
        self.seg = [Segment(self, sh) for sh in eng.shards]
        if a.gdn:                                          # see Engine.zero_since
            eng.zero_since(marks)
        S = len(eng.shards)
        self.micro, self.mgraphs, self.pipe_steps = None, {}, 0
        if S > 1 and B >= S and DECODE_PIPELINE != "0" and bound.local is None:   # sliding layers: step() never pipelines   # micro-batches of the slots, one row of segments each, for a pipelined step
            bounds = [(i * B // S, (i + 1) * B // S) for i in range(S)]
            logits = self.seg[-1].logits
            self.micro = [[Segment(self, sh, lo, hi, logits[lo:hi] if sh is eng.last else None) for sh in eng.shards] for lo, hi in bounds]
            self._cost = self._cost_model()
        self.start = np.zeros(B, dtype=np.int64)
        self.graphs = {}                                   # active passes -> one graph per shard
        # One slot needs split-KV; from 8 slots on the batch alone fills the SMs, and one split with GQA packing replaces FA3's own
        # choice.
        self.fa3 = dict(splits=1, pack=True if a.rep > 1 else None) if B >= 8 else {}

    def layouts(self):
        s = {"std"} | {p.q for p in self.plan} | {r.layout for r in self.rings}
        if self.need_store:
            s.add(self.b.m.stored)
        if self.ph is not None:
            s.add(self.ph.k)
        return s - {"unrot"}

    def load_tables(self, n):
        for s in self.seg + [x for row in (self.micro or []) for x in row]:
            s.load_tables(self, n)

    def _cost_model(self):
        """Bytes one shard reads in a decode step of b slots holding `keys` keys in all: its weights (for MoE, the experts the slots'
        tokens hit) and its layers' keys and values.  A pipelined step reads the weights once per micro-batch."""
        from lofar.engine.capacity import layer_bytes
        a = self.a
        S = len(self.eng.shards)
        per_layer = layer_bytes(a)
        expert = 3 * a.M * a.D * 2 if a.moe else 0
        dense = per_layer - a.experts * expert if a.moe else per_layer
        kv = a.layers / S * a.Hk * a.d * 2 * 2

        def shard_bytes(b, keys):
            hit = a.experts * (1.0 - (1.0 - a.top_k / a.experts) ** b) if a.moe else 0.0
            return a.layers / S * (dense + hit * expert) + keys * kv
        return shard_bytes

    def pipeline_pays(self, rows):
        """Whether micro-batches through the shards in a wavefront beat all slots through one shard after the other: S shards,
        S micro-batches, (2 S - 1) wavefront slots of a micro-batch's step against S steps of the whole batch."""
        if self.micro is None or DECODE_PIPELINE == "0":
            return False
        if DECODE_PIPELINE == "1":
            return True
        S = len(self.eng.shards)
        keys = [max(m, 0) + 1 for m in rows]
        seq = S * self._cost(self.B, sum(keys))
        pipe = (2 * S - 1) * max(self._cost(hi - lo, sum(keys[lo:hi])) for lo, hi in ((r[0].lo, r[0].hi) for r in self.micro))
        return pipe < 0.8 * seq

    def capture(self, active, segs=None):
        if self.gst is not None:                       # Gated DeltaNet layers: the warm-up runs must not move the slots' states
            with self.eng.gdn.hold(self.gst):
                return self._capture(active, segs)
        return self._capture(active, segs)

    def _capture(self, active, segs=None):
        out = []
        for s in (self.seg if segs is None else segs):
            with s.sh.scope():
                if s.args is None:
                    s.args = [s.outs(self, li) for li in s.sh.layers]
                if not GRAPHS:                     # a PyTorch fallback backend: no capture, the step runs each time
                    out.append(Eager(lambda s=s: s.run(self, active)))
                    continue
                st = s.sh.capture_stream()
                st.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(st):
                    for _ in range(2):             # warm-up; the step is idempotent, it rewrites the same rows
                        s.run(self, active)
                torch.cuda.current_stream().wait_stream(st)
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, stream=st):
                    s.run(self, active)
                out.append(g)
        return out

    @torch.no_grad()
    def step(self, tokens, rows):
        """Logits (B, vocab) bf16 after tokens[b] placed at row rows[b] of slot b; rows[b] < 0: idle slot."""
        sc = self.b.m
        B = self.B
        cnt = {n: np.zeros(B, dtype=np.int32) for n in self.seg[0].count}
        pos = np.zeros(B, dtype=np.int32)
        for b, m in enumerate(rows):
            if m < 0:
                cnt[self.plan[0].name][b] = 1
                continue
            pos[b] = m
            for p in sc.decode_passes(m):
                cnt[p.name][b] = p.ke - p.kb
            if m > self.start[b]:
                for src, dst in sc.graph_roll(m):
                    self.roll(b, src, dst)
        active = tuple(bool(cnt[p.name].any()) for p in self.plan)
        lcnt = None
        if self.local is not None:
            lcnt = np.array([min(m + 1, self.local.P) if m >= 0 else 1 for m in rows], dtype=np.int32)
        if self.pipeline_pays(rows) and self.local is None:
            return self._step_pipelined(tokens, pos, cnt, active)
        pos = torch.from_numpy(pos)
        cnt = {n: torch.from_numpy(c) for n, c in cnt.items()}
        self.seg[0].tid.copy_(torch.as_tensor(tokens, dtype=torch.int64))
        for s in self.seg:
            s.pos.copy_(pos)
            for n, c in cnt.items():
                s.count[n].copy_(c)
            if lcnt is not None:
                s.lcount.copy_(torch.from_numpy(lcnt))
        gs = self.graphs.get(active)
        if gs is None:
            gs = self.graphs[active] = self.capture(active)
        prev = None
        for s, g in zip(self.seg, gs):
            if prev is not None:
                s.h.copy_(prev.h)
            with s.sh.scope():
                g.replay()
            prev = s
        return prev.logits

    def _step_pipelined(self, tokens, pos, cnt, active):
        """The step as micro-batches of slots through the shards in a wavefront: shard s takes micro-batch t - s at wave t, so the
        GPUs work at once.  The matrix products then run on fewer rows, which rounds a few values differently from one batch."""
        self.pipe_steps += 1
        self.seg[0].tid.copy_(torch.as_tensor(tokens, dtype=torch.int64))     # one host copy per shard into the whole-batch segment,
        for s in self.seg:                                                    # then device copies of the slices: a copy from host
            s.pos.copy_(torch.from_numpy(pos))                                # memory waits for the GPU, one per micro-batch would
            for n, c in cnt.items():                                          # each wait
                s.count[n].copy_(torch.from_numpy(c))
        for row in self.micro:
            lo, hi = row[0].lo, row[0].hi
            row[0].tid.copy_(self.seg[0].tid[lo:hi])
            for j, s in enumerate(row):
                s.pos.copy_(self.seg[j].pos[lo:hi])
                for n in cnt:
                    s.count[n].copy_(self.seg[j].count[n][lo:hi])
        gs = self.mgraphs.get(active)
        if gs is None:
            gs = self.mgraphs[active] = [self.capture(active, row) for row in self.micro]
        M, S = len(self.micro), len(self.eng.shards)
        for t in range(M + S - 1):
            for j in reversed(range(S)):
                m = t - j
                if not 0 <= m < M:
                    continue
                seg = self.micro[m][j]
                with seg.sh.scope():
                    if j > 0:
                        seg.h.copy_(self.micro[m][j - 1].h)
                    gs[m][j].replay()
        return self.seg[-1].logits

    def roll(self, b, src, dst):
        for li in range(self.a.layers):
            if self.b.keyless(li):
                continue
            self.R[dst][0][li][b].copy_(self.R[src][0][li][b])
            self.R[dst][1][li][b].copy_(self.R[src][1][li][b])
