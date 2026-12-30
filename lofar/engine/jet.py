"""JetBlocks of Jet-Nemotron (NVIDIA, arXiv 2508.15884), computed as its released code computes them with an attention mask:
    q, k = silu(q_proj(x)), silu(k_proj(x));  v = dynamic_conv(v_proj(x), kernels generated from x);  beta = sigmoid(b_proj(x));
    g = -exp(A_log) softplus(a_proj(x) + dt_bias);  o = gated_delta_rule(q, k, v, g, beta) with q, k l2-normed in the kernel;
    o = gated_rmsnorm(o, g_proj(x));  h += o_proj(o);  h += mlp(post_attention_layernorm(h))
with x = input_layernorm(h).  The released code is wrong without an attention mask; with one (as generate() passes) it calls the gated
delta rule with cu_seqlens, which this module always does for the rows of a prompt (the kernel's output is the same either way; what
breaks without the mask lies elsewhere in the released model).  The dynamic convolution is the model's own module (its Triton kernels,
imported from the snapshot), with its cache of the last kernel inputs; decode steps use fla's fused recurrent form, as generate() does.

Same interface as lofar/engine/gdn.py (alloc, rows, step, hold, store): the engine's prefill, decode and capacity code treat a JetBlock as
a keyless layer with a state per sequence.  The state: the recurrent state (Hv, Kd, Vd) in float32 and the dynamic convolution's cache
(Hv Vd, kernel) in bf16."""
import importlib.util
import sys
import types

import torch
import torch.nn.functional as F

from lofar.kernels import lc

BF = torch.bfloat16
SUB = 8192                     # rows of one matrix product (a multiple of fla's 64-row chunks)
PKG = "lofar_jet_remote"


def remote_module(root, name):
    """The module `name` of the model snapshot `root` (with its relative imports), loaded as a package under a private name."""
    if PKG not in sys.modules:
        spec = importlib.util.spec_from_file_location(PKG, f"{root}/__init__.py", submodule_search_locations=[root])
        pkg = importlib.util.module_from_spec(spec)
        sys.modules[PKG] = pkg                    # no __init__.py in the snapshot: an empty package that only sets the search path
    full = f"{PKG}.{name}"
    if full not in sys.modules:
        spec = importlib.util.spec_from_file_location(full, f"{root}/{name}.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[full] = mod
        spec.loader.exec_module(mod)
    return sys.modules[full]


class JetMixer:
    def __init__(self, eng):
        from fla.modules import FusedRMSNormGated
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule, fused_recurrent_gated_delta_rule
        from lofar.model.spec import snapshot
        self.chunk, self.recurrent = chunk_gated_delta_rule, fused_recurrent_gated_delta_rule
        self.eng = eng
        a = eng.a
        self.Hk, self.Hv, self.Kd, self.Vd, self.W, _ = a.gdn_dims
        self.Dv = self.Hv * self.Vd
        self.sizes = (self.Hk * self.Kd, self.Hk * self.Kd, self.Dv, self.Dv, self.Hv, self.Hv)     # q k v g a b
        self.width = sum(self.sizes)
        root = snapshot(eng.entry.repo).rstrip("/")
        DConv = remote_module(root, "dynamic_conv").DynamicShortConvolution
        self.mods = {}
        for li in a.gdn:
            g = eng.w.layers[li].gdn
            dev = g.proj.device
            with torch.device(dev):
                c = DConv(hidden_size=self.Dv, kernel_size=self.W, generator_input_size=a.D,
                          generator_reduction=a.D // g.gen_w1.shape[0], implementation="triton").to(BF).eval()
            c.kernel_generator.w1.weight = torch.nn.Parameter(g.gen_w1, requires_grad=False)
            c.kernel_generator.w2.weight = torch.nn.Parameter(g.gen_w2, requires_grad=False)
            c.kernel_generator.w2.bias = torch.nn.Parameter(g.gen_b2, requires_grad=False)
            for p in c.parameters():
                p.requires_grad_(False)
            nm = FusedRMSNormGated(self.Vd, eps=1e-5, device=dev, dtype=BF)
            nm.weight = torch.nn.Parameter(g.o_norm, requires_grad=False)
            self.mods[li] = (c, nm)
            g.proj_t, g.o_t = g.proj.t(), g.o.t()
            g.A = -g.A_log.float().exp()              # -exp(A_log) in float32, as the reference computes it in every call

    def alloc(self, B):
        """States of B sequences per JetBlock, from its GPU's arena (zeroed): rec (B, Hv, Kd, Vd) float32, conv [v] (B, Hv Vd, kernel) bf16."""
        eng = self.eng
        st = types.SimpleNamespace(rec={}, conv={})
        for li in eng.a.gdn:
            st.rec[li] = eng.take(li, B, self.Hv, self.Kd, 2 * self.Vd).view(torch.float32).zero_()
            st.conv[li] = [eng.take(li, B, self.Dv, self.W).zero_()]
        return st

    def _mix(self, li, proj, x, rec, conv, decode):
        """The mixer on projected rows proj (T, width) and their normed inputs x (T, D) of one sequence (prefill) or of B slots (decode,
        T = B).  rec / conv: the state to continue from (None: a sequence's first rows), updated in place on decode."""
        g = self.eng.w.layers[li].gdn
        dconv, nm = self.mods[li]
        T = proj.shape[0]
        q, k, v, gt, a, b = proj.split(self.sizes, -1)
        q, k = F.silu(q), F.silu(k)
        if decode:                                    # B slots of one row each: the convolution's step, its cache updated in place
            vv, _ = dconv(x=v.contiguous()[:, None], generator_input=x[:, None], cache=conv[0], output_final_state=True)
            vv = vv[:, 0]
            fin = None
        else:
            vv, fin = dconv(x=v.contiguous()[None], generator_input=x[None], cache=conv[0] if rec is not None else None, output_final_state=True)
            vv = vv[0]
        shape = (T, 1) if decode else (1, T)
        q, k = q.reshape(*shape, self.Hk, self.Kd), k.reshape(*shape, self.Hk, self.Kd)
        vv = vv.reshape(*shape, self.Hv, self.Vd)
        if self.Hv > self.Hk:
            q, k = q.repeat_interleave(self.Hv // self.Hk, 2), k.repeat_interleave(self.Hv // self.Hk, 2)
        beta = b.sigmoid().reshape(*shape, self.Hv)
        gg = (g.A * F.softplus(a.float() + g.dt_bias)).reshape(*shape, self.Hv)
        if decode:
            o, s = self.recurrent(q, k, vv, g=gg, beta=beta, initial_state=rec, output_final_state=True, use_qk_l2norm_in_kernel=True)
            rec.copy_(s)
        else:
            cu = torch.tensor([0, T], dtype=torch.long, device=proj.device)
            o, s = self.chunk(q, k, vv, g=gg, beta=beta, initial_state=rec, output_final_state=True, cu_seqlens=cu,
                              use_qk_l2norm_in_kernel=True)
        o = nm(o.reshape(-1, self.Vd), gt.reshape(-1, self.Vd)).reshape(T, self.Dv)
        return o, (None if decode else (s, [fin]))

    def _rest(self, li, o, h, r):
        """h += o_proj(o); h += mlp(post_attention_layernorm(h)) on rows h (R, D) with row buffers r; then, as Engine.after_attention
        does on this pre-norm model, r.x = the next layer's input norm (or the final norm after the last layer, which is a JetBlock in
        Jet-Nemotron-4B): a decode step's next attention layer and the head read it there.  Unlike Olmo Hybrid (post-norm attention
        layers, an attention layer last), a JetBlock must leave it."""
        eng, w = self.eng, self.eng.w
        L = w.layers[li]
        eng.mv(o, L.gdn.o, L.gdn.o_t, r.y)
        eng.combine(h, r.y, r.x, L.norm_mlp, 0)
        torch.mm(r.x, L.gu_t, out=r.gu)
        lc.gate(r.gu, r.m, eng.act)
        eng.mv(r.m, L.down, L.down_t, r.y)
        last = li + 1 == eng.a.layers
        cut = not last and eng.shard_of[li + 1] is not eng.shard_of[li]
        nxt = None if cut else (w.norm if last else w.layers[li + 1].norm_attn)
        eng.combine(h, r.y, r.x if nxt is not None else None, nxt, 0)

    def rows(self, li, h, rb, state=None):
        """Rows h (T, D) of one sequence through layer li, in place.  state: (rec (1, Hv, Kd, Vd), conv [(1, Hv Vd, kernel)]) of the rows
        before them, or None for a sequence's first rows.  Returns the state after the last row (new tensors when state is None, else
        state itself, updated)."""
        eng = self.eng
        L = eng.w.layers[li]
        T = h.shape[0]
        for s in range(0, T, SUB):
            e = min(s + SUB, T)
            rs = rb.slice(e - s)
            proj = torch.empty(e - s, self.width, device=h.device, dtype=BF)
            eng.combine(h[s:e], None, rs.x, L.norm_attn, 0)
            torch.mm(rs.x, L.gdn.proj_t, out=proj)
            rec, conv = state if state is not None else (None, [None])
            o, (s_rec, fins) = self._mix(li, proj, rs.x, rec, conv, False)
            del proj
            if state is None:
                state = (s_rec, fins)
            else:
                rec.copy_(s_rec)                      # the convolution's cache was updated in place
            self._rest(li, o, h[s:e], rs)
        return state

    def step(self, li, h, r, st, lo=0, hi=None):
        """One decode row per slot: rows h (B, D) of slots [lo, hi) of the states st (alloc), in place; captured in a graph."""
        eng = self.eng
        L = eng.w.layers[li]
        hi = st.rec[li].shape[0] if hi is None else hi
        eng.combine(h, None, r.x, L.norm_attn, 0)
        proj = torch.mm(r.x, L.gdn.proj_t)
        o, _ = self._mix(li, proj, r.x, st.rec[li][lo:hi], [c[lo:hi] for c in st.conv[li]], True)
        self._rest(li, o, h, r)

    def hold(self, st):
        """As GDN.hold: the states kept on the host during warm-up and capture, then put back."""
        from lofar.engine.gdn import GDN
        return GDN.hold(self, st)

    def store(self, st, li, slot, state):
        """A prefilled sequence's state into slot `slot` of the decode states st."""
        rec, conv = state
        st.rec[li][slot].copy_(rec[0])
        for dst, src in zip(st.conv[li], conv):
            dst[slot].copy_(src[0])
