"""Gated DeltaNet layers of a hybrid model (Olmo Hybrid), computed as Hugging Face computes them on its fast path: fla's short
convolutions, chunked gated delta rule for rows of a prompt and its fused recurrent form for a decode step, fla's gated RMSNorm.

A Gated DeltaNet layer is pre-norm whatever the attention layers do (Olmo Hybrid's attention layers are post-norm):
    h += o_proj(mixer(input_layernorm(h)));  h += mlp(post_attention_layernorm(h)).
It holds no keys.  Each sequence carries a state per layer: the recurrent state (Hv, Kd, Vd) in float32 and the last kernel - 1 inputs of
each of the three convolutions (q, k, v).  A prompt's rows run in chunks with the state carried from one chunk to the next; a decode step
reads and writes the state of its slots in place, so that a captured graph keeps its addresses.  Methods change the attention layers
only; these layers see no position."""
import types

import torch
import torch.nn.functional as F

from lofar.kernels import lc

BF = torch.bfloat16
SUB = 8192                     # rows of one matrix product


class GDN:
    def __init__(self, eng):
        from fla.modules import FusedRMSNormGated, ShortConvolution
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule, fused_recurrent_gated_delta_rule
        self.chunk, self.recurrent = chunk_gated_delta_rule, fused_recurrent_gated_delta_rule
        self.eng = eng
        a = eng.a
        self.Hk, self.Hv, self.Kd, self.Vd, self.W, self.neg = a.gdn_dims
        self.sizes = (self.Hk * self.Kd, self.Hk * self.Kd, self.Hv * self.Vd, self.Hv * self.Vd, self.Hv, self.Hv)   # q k v g a b
        self.width = sum(self.sizes)
        self.mods = {}
        for li in a.gdn:
            g = eng.w.layers[li].gdn
            dev = g.proj.device
            convs = []
            for w in g.conv:                          # as Hugging Face builds them: backend triton unless FLA_CONV_BACKEND says otherwise
                c = ShortConvolution(w.shape[0], self.W, bias=False, activation="silu", device=dev, dtype=BF)
                c.weight = torch.nn.Parameter(w, requires_grad=False)
                convs.append(c)
            nm = FusedRMSNormGated(self.Vd, eps=1e-5, device=dev, dtype=BF)
            nm.weight = torch.nn.Parameter(g.o_norm, requires_grad=False)
            self.mods[li] = (convs, nm)
            g.proj_t, g.o_t = g.proj.t(), g.o.t()
            g.A = -g.A_log.float().exp()              # -exp(A_log) in float32, as the reference computes it in every call

    def alloc(self, B):
        """States of B sequences, per Gated DeltaNet layer from its GPU's arena (zeroed): rec (B, Hv, Kd, Vd) float32, conv [q, k, v]
        (B, dim, kernel) bf16."""
        eng = self.eng
        st = types.SimpleNamespace(rec={}, conv={})
        for li in eng.a.gdn:
            st.rec[li] = eng.take(li, B, self.Hv, self.Kd, 2 * self.Vd).view(torch.float32).zero_()
            st.conv[li] = [eng.take(li, B, n, self.W).zero_() for n in self.sizes[:3]]
        return st

    def _mix(self, li, proj, rec, conv, decode):
        """The mixer on projected rows proj (T, width) of one sequence (prefill) or of B slots (decode, T = B).  rec / conv: the state to
        continue from (None: a sequence's first rows), updated in place."""
        g = self.eng.w.layers[li].gdn
        convs, nm = self.mods[li]
        T = proj.shape[0]
        q, k, v, gt, a, b = proj.split(self.sizes, -1)
        out = []
        for j, (x, c) in enumerate(zip((q, k, v), convs)):
            if decode:                                # B slots of one row each: fla's step, the cache updated in place
                y, _ = c(x.contiguous()[:, None], cache=conv[j], output_final_state=True)
            else:
                y, fin = c(x.contiguous()[None], cache=conv[j] if rec is not None else None, output_final_state=True)
                conv[j].copy_(fin) if rec is not None else None
                out.append((y, fin))
                continue
            out.append((y, None))
        (q, fq), (k, fk), (v, fv) = out
        shape = (T, 1) if decode else (1, T)
        q, k = q.view(*shape, self.Hk, self.Kd), k.view(*shape, self.Hk, self.Kd)
        v = v.view(*shape, self.Hv, self.Vd)
        if self.Hv > self.Hk:
            q, k = q.repeat_interleave(self.Hv // self.Hk, 2), k.repeat_interleave(self.Hv // self.Hk, 2)
        beta = b.sigmoid()
        if self.neg:
            beta = beta * 2.0
        gg = g.A * F.softplus(a.float() + g.dt_bias)
        beta, gg = beta.reshape(*shape, self.Hv), gg.reshape(*shape, self.Hv)
        if decode:
            o, s = self.recurrent(q, k, v, g=gg, beta=beta, initial_state=rec, output_final_state=True, use_qk_l2norm_in_kernel=True)
            rec.copy_(s)
        else:
            o, s = self.chunk(q, k, v, g=gg, beta=beta, initial_state=rec, output_final_state=True, use_qk_l2norm_in_kernel=True)
        o = nm(o.reshape(-1, self.Vd), gt.reshape(-1, self.Vd)).reshape(T, self.Hv * self.Vd)
        return o, (None if decode else (s, [fq, fk, fv]))

    def _rest(self, li, o, h, r):
        """h += o_proj(o); h += mlp(post_attention_layernorm(h)) on rows h (R, D) with row buffers r."""
        eng = self.eng
        L = eng.w.layers[li]
        eng.mv(o, L.gdn.o, L.gdn.o_t, r.y)
        eng.combine(h, r.y, r.x, L.norm_mlp, 0)
        torch.mm(r.x, L.gu_t, out=r.gu)
        lc.gate(r.gu, r.m, eng.act)
        eng.mv(r.m, L.down, L.down_t, r.y)
        eng.combine(h, r.y, None, None, 0)

    def rows(self, li, h, rb, state=None):
        """Rows h (T, D) of one sequence through layer li, in place.  state: (rec (1, Hv, Kd, Vd), conv [3 x (1, dim, kernel)]) of the
        rows before them, or None for a sequence's first rows.  Returns the state after the last row (new tensors when state is None,
        else state itself, updated)."""
        eng = self.eng
        L = eng.w.layers[li]
        T = h.shape[0]
        for s in range(0, T, SUB):                    # in pieces of SUB rows (a multiple of fla's 64-row chunks), the state carried: what a
            e = min(s + SUB, T)                       # piece holds outside the arena (projections, convolution outputs, fla's per-chunk
            rs = rb.slice(e - s)                      # states) does not grow with the prefill's chunk
            proj = torch.empty(e - s, self.width, device=h.device, dtype=BF)
            eng.combine(h[s:e], None, rs.x, L.norm_attn, 0)
            torch.mm(rs.x, L.gdn.proj_t, out=proj)
            rec, conv = state if state is not None else (None, [None, None, None])
            o, (s_rec, fins) = self._mix(li, proj, rec, conv, False)
            del proj
            if state is None:
                state = (s_rec, fins)
            else:
                rec.copy_(s_rec)
            self._rest(li, o, h[s:e], rs)
        return state

    def step(self, li, h, r, st, lo=0, hi=None):
        """One decode row per slot: rows h (B, D) of slots [lo, hi) of the states st (alloc), in place; captured in a graph."""
        eng = self.eng
        L = eng.w.layers[li]
        hi = st.rec[li].shape[0] if hi is None else hi
        eng.combine(h, None, r.x, L.norm_attn, 0)
        proj = torch.mm(r.x, L.gdn.proj_t)
        o, _ = self._mix(li, proj, st.rec[li][lo:hi], [c[lo:hi] for c in st.conv[li]], True)
        self._rest(li, o, h, r)

    def hold(self, st):
        """Context manager around the warm-up runs and the capture of a decode step: those run the step without a token to decode, and a
        Gated DeltaNet step (unlike attention, which rewrites the same rows) moves the states it reads, as does the autotuning of fla's
        kernels on their first call.  The states are kept on the host meanwhile and put back."""
        import contextlib

        @contextlib.contextmanager
        def ctx():
            if st is None:
                yield
                return
            keep = {li: (st.rec[li].cpu(), [c.cpu() for c in st.conv[li]]) for li in st.rec}
            try:
                yield
            finally:
                for li, (r, cs) in keep.items():
                    st.rec[li].copy_(r)
                    for dst, src in zip(st.conv[li], cs):
                        dst.copy_(src)
        return ctx()

    def store(self, st, li, slot, state):
        """A prefilled sequence's state (rows) into slot `slot` of the decode states st."""
        rec, conv = state
        st.rec[li][slot].copy_(rec[0])
        for dst, src in zip(st.conv[li], conv):
            dst[slot].copy_(src[0])
