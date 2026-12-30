"""Prefill: k prompts of a common start row through the layers, FlashAttention-3 passes on fused row kernels.

Keys are written while the rows go through a layer, so a chunk only needs what its own attention reads.  One prompt: chunks of up to
`cq` rows, keys written directly into the decoder's store; without a decoder a layout read at bounded lag is kept as a window, which is
what makes 4M rows of a model without key-head sharing fit.  Several prompts: right-padded and one chunk; every pass is causal or
reads strictly earlier rows, so real rows never read padded ones.  Keys then live in a scratch buffer and go to the slots with
one copy kernel per layer.  start > 0 continues from rows the caller already holds (a shared prefix)."""
import os
import types

import numpy as np
import torch

from lofar.kernels import attn, lc

BF = torch.bfloat16
PIPELINE = os.environ.get("LOFAR_PIPELINE", "1") != "0"        # 0: a spread model always runs its shards one after the other
SUB = 8192                  # rows of one matrix product
HEAD_ROWS = 1024            # rows of one product with the output head: rows x vocabulary is what a stream of any length costs on the heap


def final_rows(eng, h, ids, rb, nll, keep_last):
    """After the last layer of a one-prompt run: NLL per position (float64, position t predicts t + 1), or logits of the last rows."""
    T = h.shape[0]
    ids = ids.to(h.device)
    if nll:
        out = torch.zeros(T - 1, dtype=torch.float64, device=h.device)
        for s in range(0, T - 1, HEAD_ROWS):
            e = min(s + HEAD_ROWS, T - 1)
            rs = rb.slice(e - s)
            eng.combine(h[s:e], None, rs.x, eng.w.norm, 0)
            z = eng.head(rs.x).float()
            out[s:e] = torch.nn.functional.cross_entropy(z, ids[s + 1:e + 1], reduction="none").double()
        return out
    out = []
    for s in range(T - keep_last, T, HEAD_ROWS):
        e = min(s + HEAD_ROWS, T)
        rs = rb.slice(e - s)
        eng.combine(h[s:e], None, rs.x, eng.w.norm, 0)
        out.append(eng.head(rs.x).float())
    return torch.cat(out)


def key_lags(passes):
    """{layout: largest lag read} of the key layouts every pass reads at bounded lag; the others have no entry."""
    lag = {}
    for p in passes:
        if not p.per_head:
            lag[p.k] = max(lag.get(p.k, 0), p.hi) if p.kind == "band" and p.hi is not None and lag.get(p.k, 0) is not None else None
    return {k: v for k, v in lag.items() if v is not None}


class Prefill:
    def __init__(self, eng, bound, dec=None, cq=32768):
        self.eng, self.b, self.dec, self.cq = eng, bound, dec, cq
        self.a = eng.a

    def layouts(self, passes):
        q = {p.q for p in passes}
        k = {p.k for p in passes if not p.per_head}
        ph = next((p for p in passes if p.per_head), None)
        return q, k, ph

    def _outs(self, li, tab, Q, K, Kp, ph, V, q0, off):
        a = self.a
        std = tab["std"]
        dst, cos, sin, cos2, sin2, mask, cfg = [], [], [], [], [], [], []

        def add(t, src, row_off, rep, tb=None, tb2=None, msk=None):
            dst.append(t); cos.append(tb[0] if tb else None); sin.append(tb[1] if tb else None)
            cos2.append(tb2[0] if tb2 else None); sin2.append(tb2[1] if tb2 else None); mask.append(msk)
            cfg.extend([src, 0, row_off, rep, 0, 0])

        for name, buf in Q.items():
            if ph is not None and name == ph.q and not self.b.mask(li)[2]:
                add(buf, 0, q0, 1, tab[name], std, self.b.mask(li)[0])
            else:
                add(buf, 0, q0, 1, tab[name])
        for name, buf in K.items():
            add(buf, 1, off.get(name, 0), 1, None if name == "unrot" else tab[name])
        add(V, 2, 0, 1)
        if ph is not None:
            Mm, uni, ones = self.b.mask(li)
            rep = Kp.shape[2] // a.Hk
            if ones:
                add(Kp, 1, 0, rep, tab[ph.k])
            elif uni and rep == 1:
                add(Kp, 1, 0, 1, tab[ph.k], std, Mm[0])
            else:
                add(Kp, 1, 0, rep, tab[ph.k], std, Mm)
        return dst, cos, sin, cos2, sin2, mask, cfg

    def _attend(self, li, Q, K, Kp, V, q0, q1, k, O, rep, off):
        """Attention of rows [q0, q1) of k prompts into O (k, S, H, d), by the method's passes."""
        a, sc = self.a, self.b.m
        S = q1 - q0
        groups = sc.row_groups(q0, q1)
        for r0, r1, passes in groups:
            s0, s1 = r0 - q0, r1 - q0
            os, ls = [], []
            live = [p for p in passes if p.fa3_range(r0, r1)[1] > p.fa3_range(r0, r1)[0]]
            single = len(live) == 1
            for p in live:
                kb, ke, left, causal = p.fa3_range(r0, r1)
                ws = (left, 0) if left >= 0 else None
                out = O[:, s0:s1] if single else None
                if p.per_head:
                    o, lse = attn(Q[p.q][:, s0:s1], Kp[:, kb:ke], V[:, kb:ke], a.scale, causal, ws, out=out, v_head_div=rep)
                else:
                    r = off.get(p.k, 0)
                    o, lse = attn(Q[p.q][:, s0:s1], K[p.k][:, kb - r:ke - r], V[:, kb:ke], a.scale, causal, ws, out=out)
                os.append(o); ls.append(lse)
            if not single:
                c = s1 - s0
                tmp = O[:, s0:s1]
                if tmp.is_contiguous():
                    lc.merge([x.view(k * c, a.H, a.d) for x in os], ls, [None] * len(os), tmp.reshape(k * c, a.H * a.d), a.H, a.d, c)
                else:
                    t = torch.empty(k * c, a.H * a.d, device=O.device, dtype=BF)
                    lc.merge([x.view(k * c, a.H, a.d) for x in os], ls, [None] * len(os), t, a.H, a.d, c)
                    O[:, s0:s1] = t.view(k, c, a.H, a.d)

    @torch.no_grad()
    def run(self, ids, lens, targets, start=0, logits=True, final=None):
        """ids (k, Tm) int64 on the first GPU.  targets(li) -> (K {layout: tensor (k, rows, Hk, d)}, Kp or None, V (k, rows, Hk, d)); after
        each layer targets.done(li) is called.  Returns logits (k, vocab) at each prompt's last row (rows >= start), on the last GPU.

        A spread model runs as a pipeline when it can: one prompt of several chunks whose key buffers belong to their layer
        (targets.per_layer).  The shards then take the chunks in a wavefront, shard s chunk c - s while shard 0 takes chunk c, so all
        GPUs work at once; every (layer, chunk) step is the very step of the sequential order, so the results are bit-identical.
        Otherwise the shards run one after the other, each giving its working rows back as soon as the next one has them."""
        eng, a = self.eng, self.a
        k, Tm = ids.shape
        R = k * (Tm - start)
        cq = self.cq if k == 1 else Tm - start
        chunks = list(range(start, Tm, cq))
        if PIPELINE and len(eng.shards) > 1 and k == 1 and len(chunks) > 1 and getattr(targets, "per_layer", False) and self.b.local is None:
            return self._pipeline(ids, lens, targets, start, logits, final, chunks)
        out, prev = None, None
        for sh in eng.shards:
            with sh.scope():
                mark = sh.arena.mark()
                h = sh.arena.take(R, a.D)
                if prev is None:
                    torch.index_select(eng.w.embed, 0, ids[:, start:].reshape(-1), out=h)
                else:
                    h.copy_(prev[2])
                    prev[0].arena.release(prev[1])
                ctx = self._context(sh, h, ids, targets, start)
                ctx.lens = lens.tolist() if torch.is_tensor(lens) else list(lens)
                for li in sh.layers:
                    lay = self._layer(ctx, li)
                    for q0 in chunks:
                        self._step(ctx, lay, q0)
                    if lay.local:
                        self._local_done(ctx, li, lens)
                    elif lay.gdn:
                        self._gdn_done(ctx, lay)
                    else:
                        targets.done(li)
                out = self._result(ctx, ids, lens, logits, final)
            prev = (sh, mark, h)
        prev[0].arena.release(prev[1])
        return out

    def _pipeline(self, ids, lens, targets, start, logits, final, chunks):
        eng, a = self.eng, self.a
        R = ids.shape[1] - start
        marks, ctxs = [], []
        for sh in eng.shards:
            with sh.scope():
                marks.append(sh.arena.mark())
                h = sh.arena.take(R, a.D)
                ctxs.append(self._context(sh, h, ids, targets, start))
                ctxs[-1].lens = lens.tolist() if torch.is_tensor(lens) else list(lens)
        with eng.shards[0].scope():
            torch.index_select(eng.w.embed, 0, ids[:, start:].reshape(-1), out=ctxs[0].h)
        lays = [{li: self._layer(c, li) for li in c.sh.layers} for c in ctxs]
        S, C = len(ctxs), len(chunks)
        for t in range(C + S - 1):                       # wave t: shard s takes chunk t - s
            wave = [(s, t - s) for s in reversed(range(S)) if 0 <= t - s < C]
            for j in range(max(len(ctxs[s].sh.layers) for s, _ in wave)):
                for s, c in wave:                        # layer by layer across the shards: a stream's launch queue (about 1024
                    ctx = ctxs[s]                        # kernels) fills on a large layer stack, and the host, blocked on it,
                    layers = ctx.sh.layers               # must not leave the other GPUs without work
                    if j >= len(layers):
                        continue
                    q0, q1 = chunks[c], min(chunks[c] + self.cq, ids.shape[1])
                    with ctx.sh.scope():
                        if j == 0 and s > 0:
                            ctx.h[q0 - start:q1 - start].copy_(ctxs[s - 1].h[q0 - start:q1 - start])
                        li = layers[j]
                        self._step(ctx, lays[s][li], q0)
                        if c == C - 1:
                            if lays[s][li].gdn:
                                self._gdn_done(ctx, lays[s][li])
                            else:
                                targets.done(li)
        with eng.last.scope():
            out = self._result(ctxs[-1], ids, lens, logits, final)
        for sh, m in zip(eng.shards, marks):
            sh.arena.release(m)
        return out

    def _context(self, sh, h, ids, targets, start):
        """What one shard holds while its layers run over the rows h: query and output buffers, row buffers, positions, tables."""
        eng, a, sc = self.eng, self.a, self.b.m
        k, Tm = ids.shape
        S = Tm - start
        take, dev = sh.arena.take, sh.device
        c = types.SimpleNamespace(sh=sh, h=h, k=k, Tm=Tm, S=S, start=start, targets=targets)
        c.cq = self.cq if k == 1 else S
        passes = sum((g[2] for g in sc.row_groups(start, max(start + 1, Tm))), [])
        qn, _, c.ph = self.layouts(passes)
        cmax = min(c.cq, S)
        c.Q = {n: take(k, cmax, a.H, a.d) for n in qn}
        c.O = take(k, cmax, a.H, a.d)
        c.rb = eng.rows(min(SUB, k * S), sh)
        c.slot_all = torch.arange(k, device=dev, dtype=torch.int32).repeat_interleave(S)
        c.pos_all = torch.arange(start, Tm, device=dev, dtype=torch.int32).repeat(k)
        lam = sc.prescale_pos(c.pos_all)                        # ReRoPE log-n: per row, in bf16 as the reference casts it
        c.lam = None if lam is None else lam.to(BF).float().contiguous()
        c.tab = self.b.on(sh)
        c.lag = targets.lag                     # layouts held as a window: row 0 of the buffer is key row off[name]
        if self.b.local is not None and any(self.b.is_local(li) for li in sh.layers):
            # sliding-window layers: the query, keys and values of plain RoPE with the model's own frequencies; one buffer of the prompt's
            # rows shared by the shard's sliding layers (they run one after the other); the decoder's ring takes the last window rows
            c.lQ = take(k, cmax, a.H, a.d)
            c.lK, c.lV = take(k, S, a.Hk, a.d), take(k, S, a.Hk, a.d)
            c.ltab = self.b.local.on(sh)["std"]
        return c

    def _layer(self, c, li):
        """Per layer: its key and value buffers, the key copies per query head, the window offsets of the lag layouts."""
        if self.b.is_local(li):
            return types.SimpleNamespace(li=li, local=True, gdn=False)
        if self.b.is_gdn(li):                   # Gated DeltaNet layer: no keys; a state per prompt, carried from chunk to chunk
            return types.SimpleNamespace(li=li, local=False, gdn=True, st=[None] * c.k)
        K, Kp, V = c.targets(li)
        rep = Kp.shape[2] // self.a.Hk if c.ph is not None else 1
        return types.SimpleNamespace(li=li, K=K, Kp=Kp, V=V, rep=rep, off={n: 0 for n in c.lag}, local=False, gdn=False)

    def _gdn_step(self, c, lay, q0):
        """A Gated DeltaNet layer over the rows [q0, q0 + cq) of each prompt: its real rows only (a prompt's padding after its last row is
        never read by a real row)."""
        q1 = min(q0 + c.cq, c.Tm)
        for i in range(c.k):
            e = min(q1, c.lens[i])
            if e <= q0:
                continue
            b = i * c.S + q0 - c.start
            lay.st[i] = self.eng.gdn.rows(lay.li, c.h[b:b + e - q0], c.rb, lay.st[i])

    def _gdn_done(self, c, lay):
        """The decoder's state of each prompt's slot from the layer's state after the prompt's last row."""
        dec = self.dec
        if dec is not None and getattr(dec, "gst", None) is not None:
            slots = getattr(c.targets, "slots", None) or list(range(c.k))
            for i, slot in enumerate(slots):
                if lay.st[i] is not None:
                    self.eng.gdn.store(dec.gst, lay.li, slot, lay.st[i])
        lay.st = None

    def _local_outs(self, c, q0):
        """lc.qkv arguments of a sliding-window layer: the query of rows [q0, ...), keys and values at their rows (from the start row)."""
        dst, cos, sin, cos2, sin2, mask, cfg = [], [], [], [], [], [], []
        for t, src, off, tb in ((c.lQ, 0, q0, c.ltab), (c.lK, 1, c.start, c.ltab), (c.lV, 2, c.start, None)):
            dst.append(t); cos.append(tb[0] if tb else None); sin.append(tb[1] if tb else None)
            cos2.append(None); sin2.append(None); mask.append(None)
            cfg.extend([src, 0, off, 1, 0, 0])
        return dst, cos, sin, cos2, sin2, mask, cfg

    def _local_step(self, c, li, q0):
        """A sliding-window layer over the rows [q0, q0 + cq): plain RoPE, keys [r - W + 1, r] (FA3 / FA2 window)."""
        eng, a = self.eng, self.a
        L = eng.w.layers[li]
        k, h, rb = c.k, c.h, c.rb
        q1 = min(q0 + c.cq, c.Tm)
        base = (q0 - c.start) * k
        n = (q1 - q0) * k
        args = self._local_outs(c, q0)
        for s in range(0, n, SUB):
            e = min(s + SUB, n)
            rs = rb.slice(e - s)
            hs = h[base + s:base + e]
            if eng.pre:
                eng.combine(hs, None, rs.x, L.norm_attn, 0)
            eng.to_qkv(li, eng.layer_input(hs, rs), rs.P)
            eng.qkv(rs.P, c.slot_all[base + s:base + e], c.pos_all[base + s:base + e], L, args, None)
        W = a.sliding_window
        kb = max(c.start, q0 - W + 1)
        attn(c.lQ[:, :q1 - q0], c.lK[:, kb - c.start:q1 - c.start], c.lV[:, kb - c.start:q1 - c.start], a.scale, True, (W - 1, 0),
             out=c.O[:, :q1 - q0])
        Of = c.O[:, :q1 - q0].reshape(n, a.H * a.d)
        for s in range(0, n, SUB):
            e = min(s + SUB, n)
            eng.after_attention_rows(li, Of[s:e], h[base + s:base + e], rb.slice(e - s))

    def _local_done(self, c, li, lens):
        """The decoder's ring of a sliding-window layer from the last window rows of each prompt."""
        dec = self.dec
        if dec is None or dec.local is None:
            return
        lo = dec.local
        if not hasattr(c, "lring"):
            dev = c.sh.device
            L = lens.tolist() if torch.is_tensor(lens) else list(lens)
            first = [max(0, t - lo.P) - c.start for t in L]
            c.lring = (torch.tensor(getattr(c.targets, "slots", None) or list(range(c.k)), device=dev, dtype=torch.int32),
                       torch.tensor(first, device=dev, dtype=torch.int32), torch.tensor([t - c.start for t in L], device=dev, dtype=torch.int32),
                       max(t - c.start - f for t, f in zip(L, first)))
        slot, first, n, w = c.lring
        lc.copy_rows(c.lK, lo.K[li], slot, first, n, w, lo.P, False)
        lc.copy_rows(c.lV, lo.V[li], slot, first, n, w, lo.P, False)

    def _step(self, c, lay, q0):
        """Layer lay.li over the rows [q0, q0 + cq) of the shard's prompts."""
        if lay.local:
            return self._local_step(c, lay.li, q0)
        if lay.gdn:
            return self._gdn_step(c, lay, q0)
        eng, a = self.eng, self.a
        li, K, Kp, V, off = lay.li, lay.K, lay.Kp, lay.V, lay.off
        L = eng.w.layers[li]
        k, h, rb = c.k, c.h, c.rb
        q1 = min(q0 + c.cq, c.Tm)
        base = (q0 - c.start) * k
        n = (q1 - q0) * k
        for name, w in c.lag.items():
            o = max(0, q0 - w)
            if o > off[name]:
                K[name][:, :q0 - o] = K[name][:, o - off[name]:q0 - off[name]].clone()
                off[name] = o
        args = self._outs(li, c.tab, c.Q, K, Kp, c.ph, V, q0, off)
        for s in range(0, n, SUB):
            e = min(s + SUB, n)
            rs = rb.slice(e - s)
            hs = h[base + s:base + e]
            if eng.pre:
                eng.combine(hs, None, rs.x, L.norm_attn, 0)
            eng.to_qkv(li, eng.layer_input(hs, rs), rs.P)
            eng.qkv(rs.P, c.slot_all[base + s:base + e], c.pos_all[base + s:base + e], L, args, None if c.lam is None else c.lam[base + s:base + e])
        self._attend(li, c.Q, K, Kp, V, q0, q1, k, c.O, lay.rep, off)
        Of = c.O[:, :q1 - q0].reshape(n, a.H * a.d)
        for s in range(0, n, SUB):
            e = min(s + SUB, n)
            rs = rb.slice(e - s)
            hs = h[base + s:base + e]
            eng.after_attention_rows(li, Of[s:e], hs, rs)

    def _result(self, c, ids, lens, logits, final):
        """On the last shard: NLL or logits of the last rows; None elsewhere."""
        eng, a = self.eng, self.a
        if c.sh is not eng.last:
            return None
        out = None
        k, S, start, dev = c.k, c.S, c.start, c.sh.device
        if final is not None:
            out = final_rows(eng, c.h, ids[0], c.rb, *final)
        if logits:
            last = (lens - 1 - start) + torch.arange(k, device=dev) * S if torch.is_tensor(lens) else (torch.tensor(lens, device=dev) - 1 - start) + torch.arange(k, device=dev) * S
            x = c.sh.arena.take(k, a.D)
            eng.combine(c.h[last], None, x, eng.w.norm, 0)
            out = eng.head(x)
        return out
